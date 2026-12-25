/**
 * @file Test__ROCmRetainedPrefillCodebookReplay.cpp
 * @brief GPU replay parity, compat-counter, determinism, and speedup certification
 *        for all specialized ROCm persistent prefill shards (HCFFN, GDN, QSA).
 *
 * Drives the real production GPU weight-preparation pipeline (`LoadOrchestrator` +
 * `ROCmQuantisedGemmKernel::exportNativeQuantisedMatrixDesc`) across every supported
 * NativeQuantised codebook in both `SourceNative` (SuperblockCoded) and
 * `MigrationReusable` (PerBlockPlanes) layouts on ROCm GPU 0.
 *
 * Verifies:
 *  1. Every specialized shard (all 13 HCFFN, 9 GDN, 4 QSA Pre, 4 QSA Post) selects
 *     its compile-time fast path (`general_codebooks == false`) with 0 compat dispatches.
 *  2. Back-to-back launches produce 0-ULP bit-exact deterministic outputs.
 *  3. Numerical outputs tightly match the all-19 `ShardGen` compatibility oracle (and
 *     CPU FP32 dequant reference for QSA Post) across both `ShortChunk` (`M <= 128`)
 *     and long chunks (`M > 128`), including `SK4` split-K and mixed `{IQ2_S, IQ2_XXS}`.
 *  4. Compatibility dispatches increment the dedicated `PerfStatsCollector` counters
 *     (`rocm_prefill_{hcffn,gdn,qsa}_compat_codebook_dispatches`).
 *  5. Specialized shards deliver measurable GPU speedup over `ShardGen` on QFN TP4 geometry.
 */

#include <gtest/gtest.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "backends/GPUDeviceContextPool.h"
#include "backends/rocm/ROCmHardwareMetadata.h"
#include "kernels/rocm/gemm/ROCmQuantisedGemmKernel.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierGDN.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierMTPInputMix.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierQSA.h"
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillGDN.h"
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillHCFFN.h"
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillQSA.h"
#include "utils/PerfStatsCollector.h"

#include "../../../utils/GpuPreparedGemmHarness.h"
#include "../../../utils/QuantizedVerifierFormats.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

namespace
{
    using namespace llaminar2;
    using namespace llaminar2::test;
    namespace hcffn = llaminar2::rocm::retained_prefill_hc_ffn;
    namespace gdn = llaminar2::rocm::retained_prefill_gdn;
    namespace qsa = llaminar2::rocm::retained_prefill_qsa;

    constexpr int kTestDeviceOrdinal = 0;

    struct ScopedHipStream
    {
        hipStream_t stream = nullptr;
        ScopedHipStream()
        {
            const hipError_t st = hipStreamCreateWithFlags(&stream, hipStreamNonBlocking);
            if (st != hipSuccess || !stream)
                throw std::runtime_error("hipStreamCreateWithFlags failed");
        }
        ~ScopedHipStream()
        {
            if (stream)
            {
                (void)hipStreamSynchronize(stream);
                (void)hipStreamDestroy(stream);
            }
        }
        ScopedHipStream(const ScopedHipStream &) = delete;
        ScopedHipStream &operator=(const ScopedHipStream &) = delete;
    };

    struct ScopedHipEvent
    {
        hipEvent_t ev = nullptr;
        ScopedHipEvent()
        {
            const hipError_t st = hipEventCreate(&ev);
            if (st != hipSuccess || !ev)
                throw std::runtime_error("hipEventCreate failed");
        }
        ~ScopedHipEvent()
        {
            if (ev) (void)hipEventDestroy(ev);
        }
        ScopedHipEvent(const ScopedHipEvent &) = delete;
        ScopedHipEvent &operator=(const ScopedHipEvent &) = delete;
    };

    template <typename T>
    struct DeviceBuf
    {
        T *ptr = nullptr;
        std::size_t count = 0;

        DeviceBuf() = default;
        explicit DeviceBuf(std::size_t n) : count(n)
        {
            if (n > 0)
            {
                const hipError_t st = hipMalloc(&ptr, n * sizeof(T));
                if (st != hipSuccess || !ptr)
                    throw std::runtime_error("hipMalloc failed");
            }
        }
        ~DeviceBuf()
        {
            if (ptr) (void)hipFree(ptr);
        }
        DeviceBuf(DeviceBuf &&other) noexcept : ptr(other.ptr), count(other.count)
        {
            other.ptr = nullptr;
            other.count = 0;
        }
        DeviceBuf &operator=(DeviceBuf &&other) noexcept
        {
            if (this != &other)
            {
                if (ptr) (void)hipFree(ptr);
                ptr = other.ptr;
                count = other.count;
                other.ptr = nullptr;
                other.count = 0;
            }
            return *this;
        }
        DeviceBuf(const DeviceBuf &) = delete;
        DeviceBuf &operator=(const DeviceBuf &) = delete;

        void zero(hipStream_t stream) const
        {
            if (ptr && count > 0)
                ASSERT_EQ(hipMemsetAsync(ptr, 0, count * sizeof(T), stream), hipSuccess);
        }
        void upload(const std::vector<T> &host, hipStream_t stream) const
        {
            ASSERT_EQ(host.size(), count);
            if (count > 0)
                ASSERT_EQ(hipMemcpyAsync(ptr, host.data(), count * sizeof(T), hipMemcpyHostToDevice, stream), hipSuccess);
        }
        std::vector<T> download(hipStream_t stream) const
        {
            std::vector<T> out(count);
            if (count > 0)
            {
                EXPECT_EQ(hipMemcpyAsync(out.data(), ptr, count * sizeof(T), hipMemcpyDeviceToHost, stream), hipSuccess);
                EXPECT_EQ(hipStreamSynchronize(stream), hipSuccess);
            }
            return out;
        }
    };

    struct PreparedMatrix
    {
        std::unique_ptr<TensorBase> host_tensor;
        GpuPreparedGemm prepared;
        DeviceNativeQuantisedMatrixDesc desc{};
    };

    PreparedMatrix prepareMatrix(
        std::string_view format_label,
        int n,
        int k,
        uint32_t seed,
        DeviceId device,
        const std::string &name,
        GPUPreparedWeightPoolLayout layout = GPUPreparedWeightPoolLayout::SourceNative)
    {
        const auto &fmt = quantizedMoEVerifierFormat(format_label);
        PreparedMatrix out;
        out.host_tensor = fmt.create({static_cast<size_t>(n), static_cast<size_t>(k)}, seed);
        out.prepared = makeGpuPreparedGemm(out.host_tensor.get(), device, name, ModelContextId{seed}, layout);
        auto *rocm_kernel = dynamic_cast<llaminar2::rocm::ROCmQuantisedGemmKernel *>(out.prepared.kernel);
        if (!rocm_kernel || !rocm_kernel->exportNativeQuantisedMatrixDesc(out.desc))
            throw std::runtime_error("exportNativeQuantisedMatrixDesc failed for " + std::string(format_label));
        return out;
    }

    PreparedMatrix prepareZeroQ4_0Matrix(int n, int k, DeviceId device, const std::string &name)
    {
        const size_t bpr = static_cast<size_t>(k) / Q4_0Block::BLOCK_SIZE;
        std::vector<uint8_t> raw(static_cast<size_t>(n) * bpr * sizeof(Q4_0Block), 0u);
        PreparedMatrix out;
        out.host_tensor = std::make_unique<Q4_0Tensor>(
            std::vector<size_t>{static_cast<size_t>(n), static_cast<size_t>(k)}, raw);
        out.prepared = makeGpuPreparedGemm(out.host_tensor.get(), device, name, ModelContextId{77777},
                                           GPUPreparedWeightPoolLayout::SourceNative);
        auto *rocm_kernel = dynamic_cast<llaminar2::rocm::ROCmQuantisedGemmKernel *>(out.prepared.kernel);
        if (!rocm_kernel || !rocm_kernel->exportNativeQuantisedMatrixDesc(out.desc))
            throw std::runtime_error("exportNativeQuantisedMatrixDesc failed for zero Q4_0");
        return out;
    }

    std::vector<float> makeDeterministicFloats(std::size_t n, uint32_t seed, float scale)
    {
        std::vector<float> out(n);
        uint32_t s = seed ^ 0x9E3779B9u;
        for (std::size_t i = 0; i < n; ++i)
        {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            const float u = static_cast<float>(static_cast<int32_t>(s & 0xFFFFu) - 32768) * (1.0f / 32768.0f);
            out[i] = u * scale;
        }
        return out;
    }

    std::vector<uint16_t> floatToFp16Bits(const std::vector<float> &src)
    {
        std::vector<uint16_t> out(src.size());
        for (std::size_t i = 0; i < src.size(); ++i)
        {
            const __half h = __float2half_rn(src[i]);
            std::uint16_t bits = 0;
            std::memcpy(&bits, &h, sizeof(bits));
            out[i] = bits;
        }
        return out;
    }

    struct ParityStats
    {
        double cos_sim = 0.0;
        double rel_l2 = 0.0;
        double max_abs = 0.0;
        double ref_l2 = 0.0;
        bool all_finite = true;
    };

    ParityStats computeParity(const std::vector<float> &a, const std::vector<float> &b)
    {
        ParityStats st{};
        if (a.size() != b.size() || a.empty())
        {
            st.all_finite = false;
            return st;
        }
        double dot = 0.0, na2 = 0.0, nb2 = 0.0, diff2 = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i)
        {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
            {
                st.all_finite = false;
                return st;
            }
            const double av = a[i];
            const double bv = b[i];
            const double d = av - bv;
            dot += av * bv;
            na2 += av * av;
            nb2 += bv * bv;
            diff2 += d * d;
            st.max_abs = std::max(st.max_abs, std::abs(d));
        }
        st.ref_l2 = std::sqrt(nb2);
        st.rel_l2 = (nb2 > 1e-24) ? std::sqrt(diff2 / nb2) : std::sqrt(diff2);
        st.cos_sim = (na2 > 1e-24 && nb2 > 1e-24) ? (dot / (std::sqrt(na2) * std::sqrt(nb2))) : 1.0;
        return st;
    }

    double sumPerfCounter(const std::string &domain, const std::string &name)
    {
        const auto records = PerfStatsCollector::snapshot({domain + "." + name});
        double total = 0.0;
        for (const auto &r : records)
        {
            if (r.domain == domain && r.name == name)
                total += r.value;
        }
        return total;
    }

    void enablePerfStatsForTest()
    {
        setenv("LLAMINAR_PERF_STATS_SUMMARY", "1", 1);
        unsetenv("LLAMINAR_PERF_STATS_FILTER");
        PerfStatsCollector::reloadConfigurationFromEnvironment();
    }

    bool ensureROCmDevice0Ready()
    {
        int count = 0;
        if (hipGetDeviceCount(&count) != hipSuccess || count <= kTestDeviceOrdinal)
            return false;
        initializeROCmHardwareMetadata();
        return true;
    }

    // -------------------------------------------------------------------------
    // HCFFN single-case replay harness: specialized shard vs ShardGen oracle
    // -------------------------------------------------------------------------
    struct HCFFNCaseSpec
    {
        const char *label;
        const char *hc_down_fmt;
        const char *hc_up_fmt;
        const char *sh_gu_fmt;
        const char *sh_dn_fmt;
        const char *r_gu_fmt_a;
        const char *r_gu_fmt_b; // optional second format for mixed-codebook routing (e.g., IQ2_S + IQ2_XXS)
        const char *r_dn_fmt;
        hcffn::PrefillHCFFNCodebookShard expected_shard;
        GPUPreparedWeightPoolLayout layout = GPUPreparedWeightPoolLayout::SourceNative;
    };

    void runHCFFNParityCase(
        const HCFFNCaseSpec &spec,
        int M,
        int H,
        int R,
        int E,
        int top_k,
        int Fr,
        int Fs,
        DeviceId device,
        hipStream_t stream)
    {
        constexpr int kPoolExperts = 4;
        const uint32_t seed_base = static_cast<uint32_t>(std::hash<std::string>{}(spec.label) & 0xFFFFFFu) + M * 17u;

        auto hc_dn = prepareMatrix(spec.hc_down_fmt, R, 4 * H, seed_base + 1, device, std::string(spec.label) + ".hcdn", spec.layout);
        auto hc_up = prepareMatrix(spec.hc_up_fmt, 4 * H, R, seed_base + 2, device, std::string(spec.label) + ".hcup", spec.layout);
        auto sh_g = prepareMatrix(spec.sh_gu_fmt, Fs, H, seed_base + 3, device, std::string(spec.label) + ".shg", spec.layout);
        auto sh_u = prepareMatrix(spec.sh_gu_fmt, Fs, H, seed_base + 4, device, std::string(spec.label) + ".shu", spec.layout);
        auto sh_d = prepareMatrix(spec.sh_dn_fmt, H, Fs, seed_base + 5, device, std::string(spec.label) + ".shd", spec.layout);

        std::vector<PreparedMatrix> r_g_pool, r_u_pool, r_d_pool;
        r_g_pool.reserve(kPoolExperts);
        r_u_pool.reserve(kPoolExperts);
        r_d_pool.reserve(kPoolExperts);
        std::uint64_t gu_mask = 0;
        std::uint64_t dn_mask = 0;
        for (int p = 0; p < kPoolExperts; ++p)
        {
            const char *gu_fmt = (spec.r_gu_fmt_b && (p & 1)) ? spec.r_gu_fmt_b : spec.r_gu_fmt_a;
            r_g_pool.push_back(prepareMatrix(gu_fmt, Fr, H, seed_base + 100 + p * 3, device,
                                             std::string(spec.label) + ".rg" + std::to_string(p), spec.layout));
            r_u_pool.push_back(prepareMatrix(gu_fmt, Fr, H, seed_base + 101 + p * 3, device,
                                             std::string(spec.label) + ".ru" + std::to_string(p), spec.layout));
            r_d_pool.push_back(prepareMatrix(spec.r_dn_fmt, H, Fr, seed_base + 102 + p * 3, device,
                                             std::string(spec.label) + ".rd" + std::to_string(p), spec.layout));
            gu_mask |= (std::uint64_t{1} << r_g_pool.back().desc.codebook_id);
            dn_mask |= (std::uint64_t{1} << r_d_pool.back().desc.codebook_id);
        }

        // Verify exported descriptors carry non-null VRAM pointers for the requested pool layout.
        ASSERT_NE(r_g_pool[0].desc.payload, nullptr) << spec.label;
        ASSERT_NE(r_g_pool[0].desc.scales, nullptr) << spec.label;

        std::vector<DeviceNativeQuantisedMatrixDesc> h_g(E), h_u(E), h_d(E);
        for (int e = 0; e < E; ++e)
        {
            h_g[e] = r_g_pool[e % kPoolExperts].desc;
            h_u[e] = r_u_pool[e % kPoolExperts].desc;
            h_d[e] = r_d_pool[e % kPoolExperts].desc;
        }
        DeviceBuf<DeviceNativeQuantisedMatrixDesc> d_g(E), d_u(E), d_d(E);
        d_g.upload(h_g, stream);
        d_u.upload(h_u, stream);
        d_d.upload(h_d, stream);

        // Compute conservative input scale so SwiGLU never overflows FP16 Q8 scales even for wide formats.
        const float act_scale = 0.05f;
        DeviceBuf<float> d_trunk(static_cast<std::size_t>(M) * 4 * H);
        DeviceBuf<float> d_hc_norm_gain(4 * H);
        DeviceBuf<float> d_hc_norm_out(static_cast<std::size_t>(M) * 4 * H);
        DeviceBuf<float> d_hc_raw_down(static_cast<std::size_t>(M) * R);
        DeviceBuf<float> d_hc_act_down(static_cast<std::size_t>(M) * R);
        DeviceBuf<float> d_hc_read_logits(static_cast<std::size_t>(M) * 4 * H);
        DeviceBuf<float> d_hc_mixed(static_cast<std::size_t>(M) * H);
        DeviceBuf<float> d_ffn_norm_gain(H);
        DeviceBuf<float> d_ffn_norm_out(static_cast<std::size_t>(M) * H);
        DeviceBuf<uint16_t> d_router_fp16(static_cast<std::size_t>(E) * H);
        DeviceBuf<float> d_routing_idx(static_cast<std::size_t>(M) * top_k);
        DeviceBuf<float> d_routing_wt(static_cast<std::size_t>(M) * top_k);
        DeviceBuf<float> d_shared_gate_inp(H);
        DeviceBuf<float> d_shared_out(static_cast<std::size_t>(M) * H);
        DeviceBuf<float> d_route_partials(static_cast<std::size_t>(M) * top_k * H);
        DeviceBuf<float> d_routed_out(static_cast<std::size_t>(M) * H);
        DeviceBuf<float> d_combined_out(static_cast<std::size_t>(M) * H);
        DeviceBuf<int32_t> d_live_rows(1);

        const auto h_trunk = makeDeterministicFloats(d_trunk.count, seed_base + 11, act_scale);
        std::vector<float> h_gain_4h(4 * H, 1.0f);
        std::vector<float> h_gain_h(H, 0.25f);
        const auto h_router = floatToFp16Bits(makeDeterministicFloats(d_router_fp16.count, seed_base + 12, 0.2f));
        const auto h_sh_gate = makeDeterministicFloats(H, seed_base + 13, 0.1f);
        const std::vector<int32_t> h_live_rows{M};

        d_trunk.upload(h_trunk, stream);
        d_hc_norm_gain.upload(h_gain_4h, stream);
        d_ffn_norm_gain.upload(h_gain_h, stream);
        d_router_fp16.upload(h_router, stream);
        d_shared_gate_inp.upload(h_sh_gate, stream);
        d_live_rows.upload(h_live_rows, stream);

        const std::size_t scratch_bytes = hcffn::retainedROCmPrefillHCFFNScratchBytes(M, H, R, E, top_k, Fr, Fs);
        DeviceBuf<std::uint8_t> d_scratch(scratch_bytes);
        d_scratch.zero(stream);

        auto makeOp = [](const DeviceNativeQuantisedMatrixDesc &desc, int n, int k) {
            hcffn::MatrixOperand op{};
            op.encoding = hcffn::WeightEncoding::NativeQuantised;
            op.quantised = desc;
            op.n = n;
            op.k = k;
            return op;
        };

        hcffn::PrefillHCFFNInvocation inv{};
        inv.row_capacity = M;
        inv.live_rows = d_live_rows.ptr;
        inv.hidden = H;
        inv.low_rank = R;
        inv.num_experts = E;
        inv.top_k = top_k;
        inv.routed_intermediate = Fr;
        inv.shared_intermediate = Fs;
        inv.has_previous_write = false;
        inv.trunk_out = d_trunk.ptr;
        inv.hc_norm_gain = d_hc_norm_gain.ptr;
        inv.hc_normalized_out = d_hc_norm_out.ptr;
        inv.hc_down = makeOp(hc_dn.desc, R, 4 * H);
        inv.hc_raw_down_out = d_hc_raw_down.ptr;
        inv.hc_activated_down_out = d_hc_act_down.ptr;
        inv.hc_up = makeOp(hc_up.desc, 4 * H, R);
        inv.hc_read_logits_out = d_hc_read_logits.ptr;
        inv.hc_mixed_out = d_hc_mixed.ptr;
        inv.ffn_norm_gain = d_ffn_norm_gain.ptr;
        inv.ffn_normalized_out = d_ffn_norm_out.ptr;
        inv.router_weights.encoding = hcffn::WeightEncoding::FP16;
        inv.router_weights.floating_weights = d_router_fp16.ptr;
        inv.router_weights.n = E;
        inv.router_weights.k = H;
        inv.routing_indices_out = d_routing_idx.ptr;
        inv.routing_weights_out = d_routing_wt.ptr;
        inv.shared_gate = makeOp(sh_g.desc, Fs, H);
        inv.shared_up = makeOp(sh_u.desc, Fs, H);
        inv.shared_down = makeOp(sh_d.desc, H, Fs);
        inv.shared_gate_inp = d_shared_gate_inp.ptr;
        inv.shared_output = d_shared_out.ptr;
        inv.direct_gate_descs = d_g.ptr;
        inv.direct_up_descs = d_u.ptr;
        inv.direct_down_descs = d_d.ptr;
        inv.routed_gate_up_codebook_mask = gu_mask;
        inv.routed_down_codebook_mask = dn_mask;
        inv.route_partials = d_route_partials.ptr;
        inv.routed_out = d_routed_out.ptr;
        inv.combined_out = d_combined_out.ptr;
        inv.scratch = d_scratch.ptr;
        inv.scratch_bytes = scratch_bytes;

        // 1. Specialized admission: must select expected_shard with ZERO compat dispatches!
        const double compat_before = sumPerfCounter("forward_graph", "rocm_prefill_hcffn_compat_codebook_dispatches");
        hcffn::PrefillHCFFNAdmission fast_adm{};
        ASSERT_EQ(hcffn::prepareROCmRetainedPrefillHCFFN(inv, kTestDeviceOrdinal, fast_adm), hipSuccess)
            << spec.label << " M=" << M;
        EXPECT_EQ(fast_adm.shard, spec.expected_shard) << spec.label << " M=" << M;
        EXPECT_FALSE(fast_adm.general_codebooks) << spec.label << " M=" << M;
        const double compat_after_fast = sumPerfCounter("forward_graph", "rocm_prefill_hcffn_compat_codebook_dispatches");
        EXPECT_DOUBLE_EQ(compat_after_fast, compat_before) << spec.label << " M=" << M;

        // 2. Back-to-back deterministic replay (0-ULP bit-exact without re-zeroing scratch!).
        d_combined_out.zero(stream);
        ASSERT_EQ(hcffn::launchROCmRetainedPrefillHCFFN(fast_adm, stream), hipSuccess);
        const auto fast_out_1 = d_combined_out.download(stream);

        d_combined_out.zero(stream);
        ASSERT_EQ(hcffn::launchROCmRetainedPrefillHCFFN(fast_adm, stream), hipSuccess);
        const auto fast_out_2 = d_combined_out.download(stream);
        ASSERT_EQ(std::memcmp(fast_out_1.data(), fast_out_2.data(), fast_out_1.size() * sizeof(float)), 0)
            << spec.label << " M=" << M << " failed 0-ULP back-to-back deterministic replay";

        // 3. ShardGen oracle on the EXACT same descriptors (forced via unmatched host mask).
        hcffn::PrefillHCFFNInvocation oracle_inv = inv;
        oracle_inv.routed_gate_up_codebook_mask = (std::uint64_t{1} << 0) | (std::uint64_t{1} << 17);
        hcffn::PrefillHCFFNAdmission oracle_adm{};
        ASSERT_EQ(hcffn::prepareROCmRetainedPrefillHCFFN(oracle_inv, kTestDeviceOrdinal, oracle_adm), hipSuccess)
            << spec.label << " oracle M=" << M;
        EXPECT_EQ(oracle_adm.shard, hcffn::PrefillHCFFNCodebookShard::GeneralCompat);
        EXPECT_TRUE(oracle_adm.general_codebooks);
        const double compat_after_oracle = sumPerfCounter("forward_graph", "rocm_prefill_hcffn_compat_codebook_dispatches");
        EXPECT_DOUBLE_EQ(compat_after_oracle, compat_before + 1.0) << spec.label << " oracle counter";

        d_scratch.zero(stream);
        d_combined_out.zero(stream);
        ASSERT_EQ(hcffn::launchROCmRetainedPrefillHCFFN(oracle_adm, stream), hipSuccess);
        const auto oracle_out = d_combined_out.download(stream);

        const ParityStats stats = computeParity(fast_out_1, oracle_out);
        EXPECT_TRUE(stats.all_finite) << spec.label << " M=" << M << " produced NaN/Inf";
        EXPECT_GT(stats.ref_l2, 1e-4) << spec.label << " M=" << M << " degenerate near-zero output";
        EXPECT_GT(stats.cos_sim, 0.99999)
            << spec.label << " M=" << M << " cos=" << stats.cos_sim << " rel_l2=" << stats.rel_l2
            << " max_abs=" << stats.max_abs;
        EXPECT_LT(stats.rel_l2, 2e-3)
            << spec.label << " M=" << M << " cos=" << stats.cos_sim << " rel_l2=" << stats.rel_l2
            << " max_abs=" << stats.max_abs;
    }

    // -------------------------------------------------------------------------
    // GDN single-case replay harness: specialized shard vs ShardGen oracle
    // -------------------------------------------------------------------------
    void runGDNParityCase(
        const char *label,
        const char *qkv_fmt,
        const char *z_fmt,
        const char *out_fmt,
        int M,
        GPUPreparedWeightPoolLayout layout,
        DeviceId device,
        hipStream_t stream)
    {
        constexpr int H = 512, R = 128, n_k = 2, n_v = 4;
        constexpr int N_qkv = (2 * n_k + n_v) * 128; // 1024
        constexpr int N_z = n_v * 128;               // 512
        const uint32_t seed_base = static_cast<uint32_t>(std::hash<std::string>{}(label) & 0xFFFFFFu) + M * 31u;

        auto hc_dn = prepareMatrix("Q8_0", R, 4 * H, seed_base + 1, device, std::string(label) + ".hcdn", layout);
        auto hc_up = prepareMatrix("Q8_0", 4 * H, R, seed_base + 2, device, std::string(label) + ".hcup", layout);
        auto w_qkv = prepareMatrix(qkv_fmt, N_qkv, H, seed_base + 3, device, std::string(label) + ".qkv", layout);
        auto w_z = prepareMatrix(z_fmt, N_z, H, seed_base + 4, device, std::string(label) + ".z", layout);
        auto ssm_out = prepareMatrix(out_fmt, H, N_z, seed_base + 5, device, std::string(label) + ".out", layout);
        auto zero_inj = prepareZeroQ4_0Matrix(4, 4 * H, device, std::string(label) + ".inj");

        DeviceBuf<float> d_trunk(static_cast<std::size_t>(M) * 4 * H);
        DeviceBuf<float> d_norm_gain(4 * H);
        DeviceBuf<float> d_norm_out(static_cast<std::size_t>(M) * 4 * H);
        DeviceBuf<float> d_inj_out(static_cast<std::size_t>(M) * 4);
        DeviceBuf<float> d_raw_down(static_cast<std::size_t>(M) * R);
        DeviceBuf<float> d_act_down(static_cast<std::size_t>(M) * R);
        DeviceBuf<float> d_read_logits(static_cast<std::size_t>(M) * 4 * H);
        DeviceBuf<float> d_mixed(static_cast<std::size_t>(M) * H);
        DeviceBuf<uint16_t> d_wa(static_cast<std::size_t>(n_v) * H);
        DeviceBuf<uint16_t> d_wb(static_cast<std::size_t>(n_v) * H);
        DeviceBuf<float> d_qkv_out(static_cast<std::size_t>(M) * N_qkv);
        DeviceBuf<float> d_z_out(static_cast<std::size_t>(M) * N_z);
        DeviceBuf<float> d_a_out(static_cast<std::size_t>(M) * n_v);
        DeviceBuf<float> d_b_out(static_cast<std::size_t>(M) * n_v);
        DeviceBuf<float> d_conv_w(static_cast<std::size_t>(N_qkv) * 4);
        DeviceBuf<float> d_conv_state(static_cast<std::size_t>(N_qkv) * 3);
        DeviceBuf<float> d_gdn_in(static_cast<std::size_t>(M) * N_qkv);
        DeviceBuf<float> d_a_log(n_v);
        DeviceBuf<float> d_dt_bias(n_v);
        DeviceBuf<float> d_rec_state(static_cast<std::size_t>(n_v) * 128 * 128);
        DeviceBuf<float> d_attn_out(static_cast<std::size_t>(M) * N_z);
        DeviceBuf<float> d_ssm_gamma(128);
        DeviceBuf<float> d_attn_proj_out(static_cast<std::size_t>(M) * H);
        DeviceBuf<int32_t> d_live_rows(1);

        d_trunk.upload(makeDeterministicFloats(d_trunk.count, seed_base + 11, 0.1f), stream);
        d_norm_gain.upload(std::vector<float>(4 * H, 1.0f), stream);
        d_wa.upload(floatToFp16Bits(makeDeterministicFloats(d_wa.count, seed_base + 12, 0.05f)), stream);
        d_wb.upload(floatToFp16Bits(makeDeterministicFloats(d_wb.count, seed_base + 13, 0.05f)), stream);
        d_conv_w.upload(makeDeterministicFloats(d_conv_w.count, seed_base + 14, 0.25f), stream);
        d_a_log.upload(std::vector<float>(n_v, -0.5f), stream);
        d_dt_bias.upload(std::vector<float>(n_v, 0.1f), stream);
        d_ssm_gamma.upload(std::vector<float>(128, 1.0f), stream);
        d_live_rows.upload(std::vector<int32_t>{M}, stream);

        const std::size_t scratch_bytes = gdn::retainedROCmPrefillGDNScratchBytes(M, H, R, n_k, n_v);
        DeviceBuf<std::uint8_t> d_scratch(scratch_bytes);

        namespace pgdn = llaminar2::rocm::retained_prefill_gdn;
        auto makeOp = [](const DeviceNativeQuantisedMatrixDesc &desc, int n, int k) {
            pgdn::PrefillProjectionOperand op{};
            op.encoding = pgdn::WeightEncoding::NativeQuantised;
            op.quantised = desc;
            op.n = n;
            op.k = k;
            return op;
        };

        gdn::PrefillGDNInvocation inv{};
        inv.row_capacity = M;
        inv.live_rows = d_live_rows.ptr;
        inv.hidden = H;
        inv.low_rank = R;
        inv.has_previous_write = false;
        inv.trunk_out = d_trunk.ptr;
        inv.norm_gain = d_norm_gain.ptr;
        inv.normalized_out = d_norm_out.ptr;
        inv.hc_down = makeOp(hc_dn.desc, R, 4 * H);
        inv.raw_down_out = d_raw_down.ptr;
        inv.activated_down_out = d_act_down.ptr;
        inv.hc_up = makeOp(hc_up.desc, 4 * H, R);
        inv.read_logits_out = d_read_logits.ptr;
        inv.mixed_out = d_mixed.ptr;
        inv.w_qkv = makeOp(w_qkv.desc, N_qkv, H);
        inv.w_z = makeOp(w_z.desc, N_z, H);
        inv.w_a.encoding = gdn::WeightEncoding::FP16;
        inv.w_a.floating_weights = d_wa.ptr;
        inv.w_a.n = n_v;
        inv.w_a.k = H;
        inv.w_b.encoding = gdn::WeightEncoding::FP16;
        inv.w_b.floating_weights = d_wb.ptr;
        inv.w_b.n = n_v;
        inv.w_b.k = H;
        inv.qkv_out = d_qkv_out.ptr;
        inv.z_out = d_z_out.ptr;
        inv.a_out = d_a_out.ptr;
        inv.b_out = d_b_out.ptr;
        inv.conv_weight = d_conv_w.ptr;
        inv.conv_state = d_conv_state.ptr;
        inv.gdn_recurrence_in = d_gdn_in.ptr;
        inv.A_log = d_a_log.ptr;
        inv.dt_bias = d_dt_bias.ptr;
        inv.recurrence_state = d_rec_state.ptr;
        inv.attn_output = d_attn_out.ptr;
        inv.ssm_norm_gamma = d_ssm_gamma.ptr;
        inv.n_k_heads = n_k;
        inv.n_v_heads = n_v;
        inv.ssm_out = makeOp(ssm_out.desc, H, N_z);
        inv.attn_proj_out = d_attn_proj_out.ptr;
        inv.scratch = d_scratch.ptr;
        inv.scratch_bytes = scratch_bytes;

        const double compat_before = sumPerfCounter("forward_graph", "rocm_prefill_gdn_compat_codebook_dispatches");
        gdn::PrefillGDNAdmission fast_adm{};
        ASSERT_EQ(gdn::prepareROCmRetainedPrefillGDN(inv, kTestDeviceOrdinal, fast_adm), hipSuccess)
            << label << " M=" << M;
        EXPECT_FALSE(fast_adm.general_codebooks) << label << " M=" << M;
        EXPECT_DOUBLE_EQ(sumPerfCounter("forward_graph", "rocm_prefill_gdn_compat_codebook_dispatches"), compat_before);

        // Reset conv/recurrence states identically before each replay.
        d_scratch.zero(stream);
        d_conv_state.zero(stream);
        d_rec_state.zero(stream);
        d_attn_proj_out.zero(stream);
        ASSERT_EQ(gdn::launchROCmRetainedPrefillGDN(fast_adm, stream), hipSuccess);
        const auto fast_out_1 = d_attn_proj_out.download(stream);

        d_conv_state.zero(stream);
        d_rec_state.zero(stream);
        d_attn_proj_out.zero(stream);
        ASSERT_EQ(gdn::launchROCmRetainedPrefillGDN(fast_adm, stream), hipSuccess);
        const auto fast_out_2 = d_attn_proj_out.download(stream);
        ASSERT_EQ(std::memcmp(fast_out_1.data(), fast_out_2.data(), fast_out_1.size() * sizeof(float)), 0)
            << label << " M=" << M << " failed 0-ULP replay";

        // Trigger ShardGen compat oracle via zero-weight Q4_0 injection (mathematically identical attn_proj_out).
        gdn::PrefillGDNInvocation oracle_inv = inv;
        oracle_inv.injection = makeOp(zero_inj.desc, 4, 4 * H);
        oracle_inv.injection_out = d_inj_out.ptr;
        gdn::PrefillGDNAdmission oracle_adm{};
        ASSERT_EQ(gdn::prepareROCmRetainedPrefillGDN(oracle_inv, kTestDeviceOrdinal, oracle_adm), hipSuccess);
        EXPECT_TRUE(oracle_adm.general_codebooks);
        EXPECT_DOUBLE_EQ(sumPerfCounter("forward_graph", "rocm_prefill_gdn_compat_codebook_dispatches"),
                         compat_before + 1.0);

        d_scratch.zero(stream);
        d_conv_state.zero(stream);
        d_rec_state.zero(stream);
        d_attn_proj_out.zero(stream);
        ASSERT_EQ(gdn::launchROCmRetainedPrefillGDN(oracle_adm, stream), hipSuccess);
        const auto oracle_out = d_attn_proj_out.download(stream);

        const ParityStats stats = computeParity(fast_out_1, oracle_out);
        EXPECT_TRUE(stats.all_finite) << label << " M=" << M;
        EXPECT_GT(stats.ref_l2, 1e-4) << label << " M=" << M;
        EXPECT_GT(stats.cos_sim, 0.99999) << label << " M=" << M << " cos=" << stats.cos_sim << " rel_l2=" << stats.rel_l2;
        EXPECT_LT(stats.rel_l2, 2e-3) << label << " M=" << M << " cos=" << stats.cos_sim << " rel_l2=" << stats.rel_l2;
    }

    // -------------------------------------------------------------------------
    // QSA Pre & Post replay harness
    // -------------------------------------------------------------------------
    void runQSAPreParityCase(
        const char *label,
        const char *qkv_fmt,
        int M,
        GPUPreparedWeightPoolLayout layout,
        DeviceId device,
        hipStream_t stream)
    {
        constexpr int H = 512, R = 128, nq = 2, nkv = 1, kHeadDim = 256, kCap = 256;
        const int n_q_gate = nq * 2 * kHeadDim; // 1024
        const int n_kv = nkv * kHeadDim;        // 256
        const uint32_t seed_base = static_cast<uint32_t>(std::hash<std::string>{}(label) & 0xFFFFFFu) + M * 43u;

        auto hc_dn = prepareMatrix("Q8_0", R, 4 * H, seed_base + 1, device, std::string(label) + ".hcdn", layout);
        auto hc_up = prepareMatrix("Q8_0", 4 * H, R, seed_base + 2, device, std::string(label) + ".hcup", layout);
        auto wq = prepareMatrix(qkv_fmt, n_q_gate, H, seed_base + 3, device, std::string(label) + ".wq", layout);
        auto wk = prepareMatrix(qkv_fmt, n_kv, H, seed_base + 4, device, std::string(label) + ".wk", layout);
        auto wv = prepareMatrix(qkv_fmt, n_kv, H, seed_base + 5, device, std::string(label) + ".wv", layout);
        auto zero_inj = prepareZeroQ4_0Matrix(4, 4 * H, device, std::string(label) + ".inj");

        DeviceBuf<float> d_trunk(static_cast<std::size_t>(M) * 4 * H);
        DeviceBuf<float> d_norm_gain(4 * H);
        DeviceBuf<float> d_norm_out(static_cast<std::size_t>(M) * 4 * H);
        DeviceBuf<float> d_inj_out(static_cast<std::size_t>(M) * 4);
        DeviceBuf<float> d_raw_down(static_cast<std::size_t>(M) * R);
        DeviceBuf<float> d_act_down(static_cast<std::size_t>(M) * R);
        DeviceBuf<float> d_read_logits(static_cast<std::size_t>(M) * 4 * H);
        DeviceBuf<float> d_mixed(static_cast<std::size_t>(M) * H);
        DeviceBuf<uint16_t> d_qsa_key(128u * H);
        DeviceBuf<float> d_Q(static_cast<std::size_t>(M) * nq * kHeadDim);
        DeviceBuf<float> d_fa_gate(static_cast<std::size_t>(M) * nq * kHeadDim);
        DeviceBuf<float> d_K(static_cast<std::size_t>(M) * nkv * kHeadDim);
        DeviceBuf<float> d_V(static_cast<std::size_t>(M) * nkv * kHeadDim);
        DeviceBuf<float> d_qsa_key_out(static_cast<std::size_t>(M) * 128);
        DeviceBuf<float> d_q_gamma(kHeadDim);
        DeviceBuf<float> d_k_gamma(kHeadDim);
        DeviceBuf<int32_t> d_live_rows(1);
        DeviceBuf<int> d_ring_head(1);
        DeviceBuf<int> d_cached_tokens(1);
        DeviceBuf<uint16_t> d_kv_k(static_cast<std::size_t>(kCap) * nkv * kHeadDim);
        DeviceBuf<uint16_t> d_kv_v(static_cast<std::size_t>(kCap) * nkv * kHeadDim);
        DeviceBuf<qwen4exp::QwenSparseReplay> d_replay(1);
        DeviceBuf<attention::AttentionDeviceParams> d_row_params(M);

        d_trunk.upload(makeDeterministicFloats(d_trunk.count, seed_base + 11, 0.1f), stream);
        d_norm_gain.upload(std::vector<float>(4 * H, 1.0f), stream);
        d_qsa_key.upload(floatToFp16Bits(makeDeterministicFloats(d_qsa_key.count, seed_base + 12, 0.05f)), stream);
        d_q_gamma.upload(std::vector<float>(kHeadDim, 1.0f), stream);
        d_k_gamma.upload(std::vector<float>(kHeadDim, 1.0f), stream);
        d_live_rows.upload(std::vector<int32_t>{M}, stream);

        const std::size_t scratch_bytes = qsa::retainedROCmPrefillQSAPreScratchBytes(M, H, R);
        DeviceBuf<std::uint8_t> d_scratch(scratch_bytes);

        auto makeOp = [](const DeviceNativeQuantisedMatrixDesc &desc, int n, int k) {
            qsa::MatrixOperand op{};
            op.encoding = qsa::WeightEncoding::NativeQuantised;
            op.quantised = desc;
            op.n = n;
            op.k = k;
            return op;
        };

        qsa::PrefillQSAPreInvocation inv{};
        inv.row_capacity = M;
        inv.live_rows = d_live_rows.ptr;
        inv.hidden = H;
        inv.low_rank = R;
        inv.has_previous_write = false;
        inv.trunk_out = d_trunk.ptr;
        inv.norm_gain = d_norm_gain.ptr;
        inv.normalized_out = d_norm_out.ptr;
        inv.hc_down = makeOp(hc_dn.desc, R, 4 * H);
        inv.raw_down_out = d_raw_down.ptr;
        inv.activated_down_out = d_act_down.ptr;
        inv.hc_up = makeOp(hc_up.desc, 4 * H, R);
        inv.read_logits_out = d_read_logits.ptr;
        inv.mixed_out = d_mixed.ptr;
        inv.wq = makeOp(wq.desc, n_q_gate, H);
        inv.wk = makeOp(wk.desc, n_kv, H);
        inv.wv = makeOp(wv.desc, n_kv, H);
        inv.qsa_key.encoding = qsa::WeightEncoding::FP16;
        inv.qsa_key.floating_weights = d_qsa_key.ptr;
        inv.qsa_key.n = 128;
        inv.qsa_key.k = H;
        inv.Q = d_Q.ptr;
        inv.fa_gate = d_fa_gate.ptr;
        inv.K = d_K.ptr;
        inv.V = d_V.ptr;
        inv.qsa_key_out = d_qsa_key_out.ptr;
        inv.q_norm_gamma = d_q_gamma.ptr;
        inv.k_norm_gamma = d_k_gamma.ptr;
        inv.local_q_heads = nq;
        inv.local_kv_heads = nkv;
        inv.rotary_dim = 64;
        inv.rope_neg_log_theta = -std::log(10000.0f);
        inv.first_position = 0;
        inv.d_ring_head = d_ring_head.ptr;
        inv.d_cached_tokens = d_cached_tokens.ptr;
        inv.kv_token_capacity = kCap;
        inv.kv_keys_data = d_kv_k.ptr;
        inv.kv_values_data = d_kv_v.ptr;
        inv.kv_head_stride_bytes = static_cast<std::size_t>(kHeadDim) * sizeof(uint16_t);
        inv.kv_token_stride_bytes = static_cast<std::size_t>(nkv) * kHeadDim * sizeof(uint16_t);
        inv.replay_out = d_replay.ptr;
        inv.row_params_out = d_row_params.ptr;
        inv.scratch = d_scratch.ptr;
        inv.scratch_bytes = scratch_bytes;

        const double compat_before = sumPerfCounter("forward_graph", "rocm_prefill_qsa_compat_codebook_dispatches");
        qsa::PrefillQSAPreAdmission fast_adm{};
        ASSERT_EQ(qsa::prepareROCmRetainedPrefillQSAPre(inv, kTestDeviceOrdinal, fast_adm), hipSuccess);
        EXPECT_FALSE(fast_adm.general_codebooks);
        EXPECT_DOUBLE_EQ(sumPerfCounter("forward_graph", "rocm_prefill_qsa_compat_codebook_dispatches"), compat_before);

        d_scratch.zero(stream);
        d_ring_head.zero(stream);
        d_cached_tokens.zero(stream);
        ASSERT_EQ(qsa::launchROCmRetainedPrefillQSAPre(fast_adm, stream), hipSuccess);
        const auto fast_q_1 = d_Q.download(stream);
        const auto fast_gate_1 = d_fa_gate.download(stream);
        const auto fast_v_1 = d_V.download(stream);

        d_ring_head.zero(stream);
        d_cached_tokens.zero(stream);
        ASSERT_EQ(qsa::launchROCmRetainedPrefillQSAPre(fast_adm, stream), hipSuccess);
        const auto fast_q_2 = d_Q.download(stream);
        ASSERT_EQ(std::memcmp(fast_q_1.data(), fast_q_2.data(), fast_q_1.size() * sizeof(float)), 0)
            << label << " M=" << M << " QSA Pre failed 0-ULP replay";

        // Trigger ShardGen compat oracle via zero-weight Q4_0 injection.
        qsa::PrefillQSAPreInvocation oracle_inv = inv;
        oracle_inv.injection = makeOp(zero_inj.desc, 4, 4 * H);
        oracle_inv.injection_out = d_inj_out.ptr;
        qsa::PrefillQSAPreAdmission oracle_adm{};
        ASSERT_EQ(qsa::prepareROCmRetainedPrefillQSAPre(oracle_inv, kTestDeviceOrdinal, oracle_adm), hipSuccess);
        EXPECT_TRUE(oracle_adm.general_codebooks);
        EXPECT_DOUBLE_EQ(sumPerfCounter("forward_graph", "rocm_prefill_qsa_compat_codebook_dispatches"),
                         compat_before + 1.0);

        d_scratch.zero(stream);
        d_ring_head.zero(stream);
        d_cached_tokens.zero(stream);
        ASSERT_EQ(qsa::launchROCmRetainedPrefillQSAPre(oracle_adm, stream), hipSuccess);
        const auto oracle_q = d_Q.download(stream);
        const auto oracle_gate = d_fa_gate.download(stream);
        const auto oracle_v = d_V.download(stream);

        for (const auto &[tag, a, b] : std::vector<std::tuple<const char *, const std::vector<float> *, const std::vector<float> *>>{
                 {"Q", &fast_q_1, &oracle_q}, {"fa_gate", &fast_gate_1, &oracle_gate}, {"V", &fast_v_1, &oracle_v}})
        {
            const ParityStats st = computeParity(*a, *b);
            EXPECT_TRUE(st.all_finite) << label << " " << tag << " M=" << M;
            EXPECT_GT(st.ref_l2, 1e-4) << label << " " << tag << " M=" << M;
            EXPECT_GT(st.cos_sim, 0.99999) << label << " " << tag << " M=" << M << " cos=" << st.cos_sim;
            EXPECT_LT(st.rel_l2, 2e-3) << label << " " << tag << " M=" << M << " rel_l2=" << st.rel_l2;
        }
    }

    void runQSAPostParityCase(
        const char *label,
        const char *wo_fmt,
        bool expect_compat,
        int M,
        GPUPreparedWeightPoolLayout layout,
        DeviceId device,
        hipStream_t stream)
    {
        constexpr int H = 512, F = 512;
        const uint32_t seed_base = static_cast<uint32_t>(std::hash<std::string>{}(label) & 0xFFFFFFu) + M * 59u;
        auto wo = prepareMatrix(wo_fmt, H, F, seed_base + 1, device, std::string(label) + ".wo", layout);

        const auto h_attn = makeDeterministicFloats(static_cast<std::size_t>(M) * F, seed_base + 2, 0.25f);
        const auto h_gate = makeDeterministicFloats(static_cast<std::size_t>(M) * F, seed_base + 3, 1.0f);

        // CPU FP32 reference: gated = attn * sigmoid(gate), out = gated * wo^T.
        std::vector<float> h_gated(h_attn.size());
        for (std::size_t i = 0; i < h_attn.size(); ++i)
            h_gated[i] = h_attn[i] / (1.0f + std::exp(-h_gate[i]));
        std::vector<float> ref_out(static_cast<std::size_t>(M) * H, 0.0f);
        std::vector<float> w_row(F);
        for (int n = 0; n < H; ++n)
        {
            wo.host_tensor->to_fp32_row(static_cast<size_t>(n), w_row.data());
            for (int r = 0; r < M; ++r)
            {
                double acc = 0.0;
                const float *x = h_gated.data() + static_cast<std::size_t>(r) * F;
                for (int k = 0; k < F; ++k) acc += static_cast<double>(x[k]) * static_cast<double>(w_row[k]);
                ref_out[static_cast<std::size_t>(r) * H + n] = static_cast<float>(acc);
            }
        }

        DeviceBuf<float> d_attn(h_attn.size());
        DeviceBuf<float> d_gate(h_gate.size());
        DeviceBuf<float> d_wo_out(static_cast<std::size_t>(M) * H);
        DeviceBuf<int32_t> d_live_rows(1);
        d_gate.upload(h_gate, stream);
        d_live_rows.upload(std::vector<int32_t>{M}, stream);

        const std::size_t scratch_bytes = qsa::retainedROCmPrefillQSAPostScratchBytes(M, H, F);
        DeviceBuf<std::uint8_t> d_scratch(scratch_bytes);
        d_scratch.zero(stream);

        qsa::PrefillQSAPostInvocation inv{};
        inv.row_capacity = M;
        inv.live_rows = d_live_rows.ptr;
        inv.hidden = H;
        inv.feature_dim = F;
        inv.attn_in_out = d_attn.ptr;
        inv.fa_gate = d_gate.ptr;
        inv.wo.encoding = qsa::WeightEncoding::NativeQuantised;
        inv.wo.quantised = wo.desc;
        inv.wo.n = H;
        inv.wo.k = F;
        inv.wo_out = d_wo_out.ptr;
        inv.scratch = d_scratch.ptr;
        inv.scratch_bytes = scratch_bytes;

        const double compat_before = sumPerfCounter("forward_graph", "rocm_prefill_qsa_compat_codebook_dispatches");
        qsa::PrefillQSAPostAdmission adm{};
        ASSERT_EQ(qsa::prepareROCmRetainedPrefillQSAPost(inv, kTestDeviceOrdinal, adm), hipSuccess);
        EXPECT_EQ(adm.general_codebooks, expect_compat) << label;
        EXPECT_DOUBLE_EQ(sumPerfCounter("forward_graph", "rocm_prefill_qsa_compat_codebook_dispatches"),
                         compat_before + (expect_compat ? 1.0 : 0.0));

        // attn_in_out is gated in-place, so re-upload h_attn before each run.
        d_attn.upload(h_attn, stream);
        d_wo_out.zero(stream);
        ASSERT_EQ(qsa::launchROCmRetainedPrefillQSAPost(adm, stream), hipSuccess);
        const auto out_1 = d_wo_out.download(stream);

        d_attn.upload(h_attn, stream);
        d_wo_out.zero(stream);
        ASSERT_EQ(qsa::launchROCmRetainedPrefillQSAPost(adm, stream), hipSuccess);
        const auto out_2 = d_wo_out.download(stream);
        ASSERT_EQ(std::memcmp(out_1.data(), out_2.data(), out_1.size() * sizeof(float)), 0)
            << label << " M=" << M << " QSA Post failed 0-ULP replay";

        const ParityStats st = computeParity(out_1, ref_out);
        EXPECT_TRUE(st.all_finite) << label << " M=" << M;
        EXPECT_GT(st.ref_l2, 1e-4) << label << " M=" << M;
        EXPECT_GT(st.cos_sim, 0.999) << label << " M=" << M << " cos=" << st.cos_sim << " rel_l2=" << st.rel_l2;
        EXPECT_LT(st.rel_l2, 2e-2) << label << " M=" << M << " cos=" << st.cos_sim << " rel_l2=" << st.rel_l2;
    }

    // -------------------------------------------------------------------------
    // Timing helper for synthetic QFN TP4 speedup vs ShardGen
    // -------------------------------------------------------------------------
    template <typename LaunchFn>
    float timeKernelMs(LaunchFn &&fn, hipStream_t stream, int warmup = 3, int iters = 8)
    {
        for (int i = 0; i < warmup; ++i)
            EXPECT_EQ(fn(), hipSuccess);
        EXPECT_EQ(hipStreamSynchronize(stream), hipSuccess);

        ScopedHipEvent ev_start, ev_stop;
        EXPECT_EQ(hipEventRecord(ev_start.ev, stream), hipSuccess);
        for (int i = 0; i < iters; ++i)
            EXPECT_EQ(fn(), hipSuccess);
        EXPECT_EQ(hipEventRecord(ev_stop.ev, stream), hipSuccess);
        EXPECT_EQ(hipEventSynchronize(ev_stop.ev), hipSuccess);
        float elapsed_ms = 0.0f;
        EXPECT_EQ(hipEventElapsedTime(&elapsed_ms, ev_start.ev, ev_stop.ev), hipSuccess);
        return elapsed_ms / static_cast<float>(iters);
    }

} // namespace

TEST(ROCmRetainedPrefillCodebookReplay, HCFFNAllSpecializedShardsParityAndCompatCounters)
{
    if (!ensureROCmDevice0Ready()) GTEST_SKIP() << "No ROCm device 0 available";
    enablePerfStatsForTest();
    const DeviceId device = DeviceId::rocm(kTestDeviceOrdinal);
    auto worker = GPUDeviceContextPool::instance().retainAMDContext(kTestDeviceOrdinal);
    worker->submitAndWait([&] {
        ASSERT_EQ(hipSetDevice(kTestDeviceOrdinal), hipSuccess);
        ScopedHipStream stream;

        using S = hcffn::PrefillHCFFNCodebookShard;
        const std::vector<HCFFNCaseSpec> cases = {
            // Existing hot Unsloth shards (regression coverage)
            {"Q45a_Q4K_Q5K", "Q8_0", "Q8_0", "Q8_0", "Q8_0", "Q4_K", nullptr, "Q5_K", S::ShardQ45a},
            {"Q45b_Q5K_Q5K", "Q8_0", "Q8_0", "Q8_0", "Q8_0", "Q5_K", nullptr, "Q5_K", S::ShardQ45b},
            {"IQa_IQ3XXS_Q50", "Q8_0", "Q8_0", "Q6_K", "Q8_0", "IQ3_XXS", nullptr, "Q5_0", S::ShardIQa},
            {"IQb_IQ4XS_IQ4NL", "Q8_0", "Q8_0", "Q6_K", "Q8_0", "IQ4_XS", nullptr, "IQ4_NL", S::ShardIQb},
            {"IQc_IQ2S_Q20", "Q8_0", "Q8_0", "Q6_K", "Q8_0", "IQ2_S", nullptr, "Q2_0", S::ShardIQc},
            // New specialized shards covering all 14 Unsloth mixes + all 19 codebooks
            {"Q6_Q6K_Q80", "Q8_0", "Q8_0", "Q6_K", "Q6_K", "Q6_K", nullptr, "Q8_0", S::ShardQ6},
            {"Q6_Q6K_Q6K", "Q8_0", "Q8_0", "Q6_K", "Q6_K", "Q6_K", nullptr, "Q6_K", S::ShardQ6},
            {"Q6_Q5K_Q6K", "Q8_0", "Q8_0", "Q8_0", "Q6_K", "Q5_K", nullptr, "Q6_K", S::ShardQ6},
            {"IQd_IQ2S_Q50", "Q8_0", "Q8_0", "Q6_K", "Q6_K", "IQ2_S", nullptr, "Q5_0", S::ShardIQd},
            {"IQd_IQ3XXS_Q20", "Q8_0", "Q8_0", "Q6_K", "Q8_0", "IQ3_XXS", nullptr, "Q2_0", S::ShardIQd},
            {"IQd_IQ4NL_LocalMix", "IQ4_NL", "IQ4_NL", "IQ4_NL", "IQ4_NL", "IQ4_NL", nullptr, "IQ4_NL", S::ShardIQd},
            {"IQ2_IQ2XXS_Q20", "Q8_0", "Q8_0", "Q6_K", "Q6_K", "IQ2_XXS", nullptr, "Q2_0", S::ShardIQ2},
            {"IQ2_IQ2XS_Q20", "Q8_0", "Q8_0", "Q6_K", "Q8_0", "IQ2_XS", nullptr, "Q2_0", S::ShardIQ2},
            {"IQ2_Mixed13_15_Q20", "Q8_0", "Q8_0", "Q6_K", "Q6_K", "IQ2_S", "IQ2_XXS", "Q2_0", S::ShardIQ2},
            {"HomA1_Q40", "Q8_0", "Q8_0", "Q8_0", "Q8_0", "Q4_0", nullptr, "Q4_0", S::ShardHomA1},
            {"HomA1_Q4K_ShQ4K", "Q8_0", "Q8_0", "Q4_K", "Q4_K", "Q4_K", nullptr, "Q4_K", S::ShardHomA1},
            {"HomA1_Q50_ShQ5K", "Q8_0", "Q8_0", "Q5_K", "Q5_K", "Q5_0", nullptr, "Q5_0", S::ShardHomA1},
            {"HomA2_IQ4XS", "Q8_0", "Q8_0", "Q8_0", "Q8_0", "IQ4_XS", nullptr, "IQ4_XS", S::ShardHomA2},
            {"HomA2_MXFP4", "Q8_0", "Q8_0", "Q8_0", "Q8_0", "MXFP4", nullptr, "MXFP4", S::ShardHomA2},
            {"HomA2_Q20", "Q8_0", "Q8_0", "Q8_0", "Q8_0", "Q2_0", nullptr, "Q2_0", S::ShardHomA2},
            {"HomB1_Q3K", "Q8_0", "Q8_0", "Q8_0", "Q8_0", "Q3_K", nullptr, "Q3_K", S::ShardHomB1},
            {"HomB1_IQ3S", "Q8_0", "Q8_0", "Q8_0", "Q8_0", "IQ3_S", nullptr, "IQ3_S", S::ShardHomB1},
            {"HomB1_IQ3XXS", "Q8_0", "Q8_0", "Q8_0", "Q8_0", "IQ3_XXS", nullptr, "IQ3_XXS", S::ShardHomB1},
            {"HomB2_IQ2S", "Q8_0", "Q8_0", "Q8_0", "Q8_0", "IQ2_S", nullptr, "IQ2_S", S::ShardHomB2},
            {"HomB2_IQ2XS", "Q8_0", "Q8_0", "Q8_0", "Q8_0", "IQ2_XS", nullptr, "IQ2_XS", S::ShardHomB2},
            {"HomB2_IQ2XXS", "Q8_0", "Q8_0", "Q8_0", "Q8_0", "IQ2_XXS", nullptr, "IQ2_XXS", S::ShardHomB2},
            {"IQ1_Q2K", "Q8_0", "Q8_0", "Q8_0", "Q8_0", "Q2_K", nullptr, "Q2_K", S::ShardIQ1},
            {"IQ1_IQ1S", "Q8_0", "Q8_0", "Q8_0", "Q8_0", "IQ1_S", nullptr, "IQ1_S", S::ShardIQ1},
            {"IQ1_IQ1M", "Q8_0", "Q8_0", "Q8_0", "Q8_0", "IQ1_M", nullptr, "IQ1_M", S::ShardIQ1},
            // PerBlockPlanes (MigrationReusable) layout coverage across coded formats
            {"PBP_Q6K", "Q8_0", "Q8_0", "Q6_K", "Q6_K", "Q6_K", nullptr, "Q6_K", S::ShardQ6, GPUPreparedWeightPoolLayout::MigrationReusable},
            {"PBP_Q3K", "Q8_0", "Q8_0", "Q8_0", "Q8_0", "Q3_K", nullptr, "Q3_K", S::ShardHomB1, GPUPreparedWeightPoolLayout::MigrationReusable},
            {"PBP_IQ3S", "Q8_0", "Q8_0", "Q8_0", "Q8_0", "IQ3_S", nullptr, "IQ3_S", S::ShardHomB1, GPUPreparedWeightPoolLayout::MigrationReusable},
            {"PBP_IQ2XS", "Q8_0", "Q8_0", "Q8_0", "Q8_0", "IQ2_XS", nullptr, "IQ2_XS", S::ShardHomB2, GPUPreparedWeightPoolLayout::MigrationReusable},
            {"PBP_IQ2XXS", "Q8_0", "Q8_0", "Q8_0", "Q8_0", "IQ2_XXS", nullptr, "IQ2_XXS", S::ShardHomB2, GPUPreparedWeightPoolLayout::MigrationReusable},
            {"PBP_Q2K", "Q8_0", "Q8_0", "Q8_0", "Q8_0", "Q2_K", nullptr, "Q2_K", S::ShardIQ1, GPUPreparedWeightPoolLayout::MigrationReusable},
            {"PBP_IQ1S", "Q8_0", "Q8_0", "Q8_0", "Q8_0", "IQ1_S", nullptr, "IQ1_S", S::ShardIQ1, GPUPreparedWeightPoolLayout::MigrationReusable},
            {"PBP_IQ1M", "Q8_0", "Q8_0", "Q8_0", "Q8_0", "IQ1_M", nullptr, "IQ1_M", S::ShardIQ1, GPUPreparedWeightPoolLayout::MigrationReusable},
        };

        for (const auto &c : cases)
        {
            // Both long chunk (M=160, ShortChunk=false) and short chunk (M=48, ShortChunk=true SK4).
            runHCFFNParityCase(c, 160, 256, 128, 16, 4, 256, 256, device, stream.stream);
            runHCFFNParityCase(c, 48, 256, 128, 16, 4, 256, 256, device, stream.stream);
        }
    });
}

TEST(ROCmRetainedPrefillCodebookReplay, GDNAllSpecializedShardsParityAndCompatCounters)
{
    if (!ensureROCmDevice0Ready()) GTEST_SKIP() << "No ROCm device 0 available";
    enablePerfStatsForTest();
    const DeviceId device = DeviceId::rocm(kTestDeviceOrdinal);
    auto worker = GPUDeviceContextPool::instance().retainAMDContext(kTestDeviceOrdinal);
    worker->submitAndWait([&] {
        ASSERT_EQ(hipSetDevice(kTestDeviceOrdinal), hipSuccess);
        ScopedHipStream stream;

        struct GDNCase { const char *label; const char *qkv; const char *z; const char *out; GPUPreparedWeightPoolLayout layout; };
        const std::vector<GDNCase> cases = {
            {"GDN_Q8_Q8", "Q8_0", "Q8_0", "Q8_0", GPUPreparedWeightPoolLayout::SourceNative},
            {"GDN_Q6_Q8", "Q6_K", "Q6_K", "Q8_0", GPUPreparedWeightPoolLayout::SourceNative},
            {"GDN_Q6_Q6", "Q6_K", "Q6_K", "Q6_K", GPUPreparedWeightPoolLayout::SourceNative},
            {"GDN_Q8_Q6", "Q8_0", "Q8_0", "Q6_K", GPUPreparedWeightPoolLayout::SourceNative},
            {"GDN_Q5_Q8", "Q5_K", "Q5_K", "Q8_0", GPUPreparedWeightPoolLayout::SourceNative},
            {"GDN_Q5_Q5", "Q5_K", "Q5_K", "Q5_K", GPUPreparedWeightPoolLayout::SourceNative},
            {"GDN_Q6_Q5", "Q6_K", "Q6_K", "Q5_K", GPUPreparedWeightPoolLayout::SourceNative},
            {"GDN_Q5Q6_Q8", "Q5_K", "Q6_K", "Q8_0", GPUPreparedWeightPoolLayout::SourceNative},
            {"GDN_Q5Q6_Q5", "Q5_K", "Q6_K", "Q5_K", GPUPreparedWeightPoolLayout::SourceNative},
            {"GDN_Q8Q6_Q8", "Q8_0", "Q6_K", "Q8_0", GPUPreparedWeightPoolLayout::SourceNative},
            {"GDN_Q8Q6_Q8_PBP", "Q8_0", "Q6_K", "Q8_0", GPUPreparedWeightPoolLayout::MigrationReusable},
            {"GDN_Q4_Q8", "Q4_K", "Q4_K", "Q8_0", GPUPreparedWeightPoolLayout::SourceNative},
            {"GDN_Q4_Q4", "Q4_K", "Q4_K", "Q4_K", GPUPreparedWeightPoolLayout::SourceNative},
            {"GDN_Q5_Q5_PBP", "Q5_K", "Q5_K", "Q5_K", GPUPreparedWeightPoolLayout::MigrationReusable},
            {"GDN_Q4_Q4_PBP", "Q4_K", "Q4_K", "Q4_K", GPUPreparedWeightPoolLayout::MigrationReusable},
        };
        for (const auto &c : cases)
        {
            runGDNParityCase(c.label, c.qkv, c.z, c.out, 192, c.layout, device, stream.stream);
            runGDNParityCase(c.label, c.qkv, c.z, c.out, 48, c.layout, device, stream.stream);
        }
    });
}

TEST(ROCmRetainedPrefillCodebookReplay, QSAAllSpecializedShardsParityAndCompatCounters)
{
    if (!ensureROCmDevice0Ready()) GTEST_SKIP() << "No ROCm device 0 available";
    enablePerfStatsForTest();
    const DeviceId device = DeviceId::rocm(kTestDeviceOrdinal);
    auto worker = GPUDeviceContextPool::instance().retainAMDContext(kTestDeviceOrdinal);
    worker->submitAndWait([&] {
        ASSERT_EQ(hipSetDevice(kTestDeviceOrdinal), hipSuccess);
        ScopedHipStream stream;

        struct QSACase { const char *label; const char *fmt; bool compat; GPUPreparedWeightPoolLayout layout; };
        const std::vector<QSACase> pre_cases = {
            {"QSAPre_Q8", "Q8_0", false, GPUPreparedWeightPoolLayout::SourceNative},
            {"QSAPre_Q6", "Q6_K", false, GPUPreparedWeightPoolLayout::SourceNative},
            {"QSAPre_Q5", "Q5_K", false, GPUPreparedWeightPoolLayout::SourceNative},
            {"QSAPre_Q4", "Q4_K", false, GPUPreparedWeightPoolLayout::SourceNative},
            {"QSAPre_Q5_PBP", "Q5_K", false, GPUPreparedWeightPoolLayout::MigrationReusable},
            {"QSAPre_Q4_PBP", "Q4_K", false, GPUPreparedWeightPoolLayout::MigrationReusable},
        };
        for (const auto &c : pre_cases)
        {
            runQSAPreParityCase(c.label, c.fmt, 160, c.layout, device, stream.stream);
            runQSAPreParityCase(c.label, c.fmt, 48, c.layout, device, stream.stream);
        }

        const std::vector<QSACase> post_cases = {
            {"QSAPost_Q8", "Q8_0", false, GPUPreparedWeightPoolLayout::SourceNative},
            {"QSAPost_Q6", "Q6_K", false, GPUPreparedWeightPoolLayout::SourceNative},
            {"QSAPost_Q5", "Q5_K", false, GPUPreparedWeightPoolLayout::SourceNative},
            {"QSAPost_Q4", "Q4_K", false, GPUPreparedWeightPoolLayout::SourceNative},
            {"QSAPost_Q5_PBP", "Q5_K", false, GPUPreparedWeightPoolLayout::MigrationReusable},
            {"QSAPost_Q4_PBP", "Q4_K", false, GPUPreparedWeightPoolLayout::MigrationReusable},
            {"QSAPost_IQ4NL_Compat", "IQ4_NL", true, GPUPreparedWeightPoolLayout::SourceNative},
        };
        for (const auto &c : post_cases)
        {
            runQSAPostParityCase(c.label, c.fmt, c.compat, 160, c.layout, device, stream.stream);
            runQSAPostParityCase(c.label, c.fmt, c.compat, 48, c.layout, device, stream.stream);
        }
    });
}

TEST(ROCmRetainedPrefillCodebookReplay, SyntheticQFNGeometrySpeedupVsShardGen)
{
    if (!ensureROCmDevice0Ready()) GTEST_SKIP() << "No ROCm device 0 available";
    const DeviceId device = DeviceId::rocm(kTestDeviceOrdinal);
    auto worker = GPUDeviceContextPool::instance().retainAMDContext(kTestDeviceOrdinal);
    worker->submitAndWait([&] {
        ASSERT_EQ(hipSetDevice(kTestDeviceOrdinal), hipSuccess);
        ScopedHipStream stream;

        constexpr int M = 256, H = 2560, R = 320, E = 512, top_k = 10, Fs = 256, kPool = 8;
        struct SpeedCase { const char *label; const char *gu_a; const char *gu_b; const char *dn; int Fr; };
        const std::vector<SpeedCase> cases = {
            {"ShardQ6_Q6K_Q80", "Q6_K", nullptr, "Q8_0", 160},
            {"ShardIQd_IQ3XXS_Q20", "IQ3_XXS", nullptr, "Q2_0", 160},
            {"ShardIQ2_IQ2XXS_Q20", "IQ2_XXS", nullptr, "Q2_0", 160},
            {"ShardIQ2_Mixed13_15_Q20", "IQ2_S", "IQ2_XXS", "Q2_0", 160},
            {"ShardHomB1_Q3K_Q3K", "Q3_K", nullptr, "Q3_K", 256},
            {"ShardIQ1_Q2K_Q2K", "Q2_K", nullptr, "Q2_K", 256},
            {"ShardIQ1_IQ1S_IQ1S", "IQ1_S", nullptr, "IQ1_S", 256},
            {"ShardIQ1_IQ1M_IQ1M", "IQ1_M", nullptr, "IQ1_M", 256},
            {"ShardHomA2_MXFP4_MXFP4", "MXFP4", nullptr, "MXFP4", 160},
        };

        auto hc_dn = prepareMatrix("Q8_0", R, 4 * H, 901, device, "spd.hcdn");
        auto hc_up = prepareMatrix("Q8_0", 4 * H, R, 902, device, "spd.hcup");
        auto sh_g = prepareMatrix("Q6_K", Fs, H, 903, device, "spd.shg");
        auto sh_u = prepareMatrix("Q6_K", Fs, H, 904, device, "spd.shu");
        auto sh_d = prepareMatrix("Q8_0", H, Fs, 905, device, "spd.shd");

        DeviceBuf<float> d_trunk(static_cast<std::size_t>(M) * 4 * H);
        DeviceBuf<float> d_hc_norm_gain(4 * H);
        DeviceBuf<float> d_hc_norm_out(static_cast<std::size_t>(M) * 4 * H);
        DeviceBuf<float> d_hc_raw_down(static_cast<std::size_t>(M) * R);
        DeviceBuf<float> d_hc_act_down(static_cast<std::size_t>(M) * R);
        DeviceBuf<float> d_hc_read_logits(static_cast<std::size_t>(M) * 4 * H);
        DeviceBuf<float> d_hc_mixed(static_cast<std::size_t>(M) * H);
        DeviceBuf<float> d_ffn_norm_gain(H);
        DeviceBuf<float> d_ffn_norm_out(static_cast<std::size_t>(M) * H);
        DeviceBuf<uint16_t> d_router_fp16(static_cast<std::size_t>(E) * H);
        DeviceBuf<float> d_routing_idx(static_cast<std::size_t>(M) * top_k);
        DeviceBuf<float> d_routing_wt(static_cast<std::size_t>(M) * top_k);
        DeviceBuf<float> d_shared_gate_inp(H);
        DeviceBuf<float> d_shared_out(static_cast<std::size_t>(M) * H);
        DeviceBuf<float> d_route_partials(static_cast<std::size_t>(M) * top_k * H);
        DeviceBuf<float> d_routed_out(static_cast<std::size_t>(M) * H);
        DeviceBuf<float> d_combined_out(static_cast<std::size_t>(M) * H);
        DeviceBuf<int32_t> d_live_rows(1);

        d_trunk.upload(makeDeterministicFloats(d_trunk.count, 911, 0.05f), stream.stream);
        d_hc_norm_gain.upload(std::vector<float>(4 * H, 1.0f), stream.stream);
        d_ffn_norm_gain.upload(std::vector<float>(H, 0.25f), stream.stream);
        d_router_fp16.upload(floatToFp16Bits(makeDeterministicFloats(d_router_fp16.count, 912, 0.2f)), stream.stream);
        d_shared_gate_inp.upload(makeDeterministicFloats(H, 913, 0.1f), stream.stream);
        d_live_rows.upload(std::vector<int32_t>{M}, stream.stream);

        auto makeOp = [](const DeviceNativeQuantisedMatrixDesc &desc, int n, int k) {
            hcffn::MatrixOperand op{};
            op.encoding = hcffn::WeightEncoding::NativeQuantised;
            op.quantised = desc;
            op.n = n;
            op.k = k;
            return op;
        };

        std::printf("\n[ROCmPrefillSpeedup GPU0 M=%d H=%d E=%d top_k=%d]\n", M, H, E, top_k);
        for (std::size_t ci = 0; ci < cases.size(); ++ci)
        {
            const auto &c = cases[ci];
            std::vector<PreparedMatrix> rg, ru, rd;
            std::uint64_t gu_mask = 0, dn_mask = 0;
            for (int p = 0; p < kPool; ++p)
            {
                const char *gfmt = (c.gu_b && (p & 1)) ? c.gu_b : c.gu_a;
                rg.push_back(prepareMatrix(gfmt, c.Fr, H, 2000 + static_cast<uint32_t>(ci) * 100 + p * 3, device,
                                           std::string(c.label) + ".g" + std::to_string(p)));
                ru.push_back(prepareMatrix(gfmt, c.Fr, H, 2001 + static_cast<uint32_t>(ci) * 100 + p * 3, device,
                                           std::string(c.label) + ".u" + std::to_string(p)));
                rd.push_back(prepareMatrix(c.dn, H, c.Fr, 2002 + static_cast<uint32_t>(ci) * 100 + p * 3, device,
                                           std::string(c.label) + ".d" + std::to_string(p)));
                gu_mask |= (std::uint64_t{1} << rg.back().desc.codebook_id);
                dn_mask |= (std::uint64_t{1} << rd.back().desc.codebook_id);
            }
            std::vector<DeviceNativeQuantisedMatrixDesc> h_g(E), h_u(E), h_d(E);
            for (int e = 0; e < E; ++e)
            {
                h_g[e] = rg[e % kPool].desc;
                h_u[e] = ru[e % kPool].desc;
                h_d[e] = rd[e % kPool].desc;
            }
            DeviceBuf<DeviceNativeQuantisedMatrixDesc> d_g(E), d_u(E), d_d(E);
            d_g.upload(h_g, stream.stream);
            d_u.upload(h_u, stream.stream);
            d_d.upload(h_d, stream.stream);

            const std::size_t scratch_bytes = hcffn::retainedROCmPrefillHCFFNScratchBytes(M, H, R, E, top_k, c.Fr, Fs);
            DeviceBuf<std::uint8_t> d_scratch(scratch_bytes);
            d_scratch.zero(stream.stream);

            hcffn::PrefillHCFFNInvocation inv{};
            inv.row_capacity = M;
            inv.live_rows = d_live_rows.ptr;
            inv.hidden = H;
            inv.low_rank = R;
            inv.num_experts = E;
            inv.top_k = top_k;
            inv.routed_intermediate = c.Fr;
            inv.shared_intermediate = Fs;
            inv.trunk_out = d_trunk.ptr;
            inv.hc_norm_gain = d_hc_norm_gain.ptr;
            inv.hc_normalized_out = d_hc_norm_out.ptr;
            inv.hc_down = makeOp(hc_dn.desc, R, 4 * H);
            inv.hc_raw_down_out = d_hc_raw_down.ptr;
            inv.hc_activated_down_out = d_hc_act_down.ptr;
            inv.hc_up = makeOp(hc_up.desc, 4 * H, R);
            inv.hc_read_logits_out = d_hc_read_logits.ptr;
            inv.hc_mixed_out = d_hc_mixed.ptr;
            inv.ffn_norm_gain = d_ffn_norm_gain.ptr;
            inv.ffn_normalized_out = d_ffn_norm_out.ptr;
            inv.router_weights.encoding = hcffn::WeightEncoding::FP16;
            inv.router_weights.floating_weights = d_router_fp16.ptr;
            inv.router_weights.n = E;
            inv.router_weights.k = H;
            inv.routing_indices_out = d_routing_idx.ptr;
            inv.routing_weights_out = d_routing_wt.ptr;
            inv.shared_gate = makeOp(sh_g.desc, Fs, H);
            inv.shared_up = makeOp(sh_u.desc, Fs, H);
            inv.shared_down = makeOp(sh_d.desc, H, Fs);
            inv.shared_gate_inp = d_shared_gate_inp.ptr;
            inv.shared_output = d_shared_out.ptr;
            inv.direct_gate_descs = d_g.ptr;
            inv.direct_up_descs = d_u.ptr;
            inv.direct_down_descs = d_d.ptr;
            inv.routed_gate_up_codebook_mask = gu_mask;
            inv.routed_down_codebook_mask = dn_mask;
            inv.route_partials = d_route_partials.ptr;
            inv.routed_out = d_routed_out.ptr;
            inv.combined_out = d_combined_out.ptr;
            inv.scratch = d_scratch.ptr;
            inv.scratch_bytes = scratch_bytes;

            hcffn::PrefillHCFFNAdmission fast_adm{}, compat_adm{};
            ASSERT_EQ(hcffn::prepareROCmRetainedPrefillHCFFN(inv, kTestDeviceOrdinal, fast_adm), hipSuccess);
            ASSERT_FALSE(fast_adm.general_codebooks);
            hcffn::PrefillHCFFNInvocation compat_inv = inv;
            compat_inv.routed_gate_up_codebook_mask = (std::uint64_t{1} << 0) | (std::uint64_t{1} << 17);
            ASSERT_EQ(hcffn::prepareROCmRetainedPrefillHCFFN(compat_inv, kTestDeviceOrdinal, compat_adm), hipSuccess);
            ASSERT_TRUE(compat_adm.general_codebooks);

            const float fast_ms = timeKernelMs([&] {
                return hcffn::launchROCmRetainedPrefillHCFFN(fast_adm, stream.stream);
            }, stream.stream);
            d_scratch.zero(stream.stream);
            const float compat_ms = timeKernelMs([&] {
                return hcffn::launchROCmRetainedPrefillHCFFN(compat_adm, stream.stream);
            }, stream.stream);
            const float speedup = compat_ms / std::max(fast_ms, 1e-6f);
            std::printf("  %-26s Fr=%3d  specialized=%.3f ms  ShardGen=%.3f ms  speedup=%.2fx\n",
                        c.label, c.Fr, fast_ms, compat_ms, speedup);
            EXPECT_LT(fast_ms, compat_ms) << c.label << " specialized shard must beat ShardGen";
        }
        std::fflush(stdout);
    });
}

TEST(ROCmRetainedPrefillCodebookReplay, GDNZeroSHistFusedWYMatchesStagedReferenceBitExact)
{
    if (!ensureROCmDevice0Ready()) GTEST_SKIP() << "No ROCm device 0 available";
    const DeviceId device = DeviceId::rocm(kTestDeviceOrdinal);
    auto worker = GPUDeviceContextPool::instance().retainAMDContext(kTestDeviceOrdinal);
    worker->submitAndWait([&] {
        ASSERT_EQ(hipSetDevice(kTestDeviceOrdinal), hipSuccess);
        ScopedHipStream stream;

        constexpr int H = 512, R = 128, n_k = 2, n_v = 6; // 3 sibling V heads per K head (QFN GQA ratio!)
        constexpr int DK = 128, DV = 128, C = 64, kGMetaStride = 132;
        constexpr int N_qkv = (2 * n_k + n_v) * 128;
        constexpr int N_z = n_v * 128;

        auto hc_dn = prepareMatrix("Q8_0", R, 4 * H, 4101, device, "wy.hcdn");
        auto hc_up = prepareMatrix("Q8_0", 4 * H, R, 4102, device, "wy.hcup");
        auto w_qkv = prepareMatrix("Q8_0", N_qkv, H, 4103, device, "wy.qkv");
        auto w_z = prepareMatrix("Q8_0", N_z, H, 4104, device, "wy.z");
        auto ssm_out = prepareMatrix("Q8_0", H, N_z, 4105, device, "wy.out");

        namespace pgdn = llaminar2::rocm::retained_prefill_gdn;
        auto makeOp = [](const DeviceNativeQuantisedMatrixDesc &desc, int n, int k) {
            pgdn::PrefillProjectionOperand op{};
            op.encoding = pgdn::WeightEncoding::NativeQuantised;
            op.quantised = desc;
            op.n = n;
            op.k = k;
            return op;
        };

        // Verify both full-chunk multiple (M=256 = 4x64) and partial tail chunk (M=211 = 3x64 + 19).
        for (int M : {256, 211})
        {
            const uint32_t seed_base = 5000u + static_cast<uint32_t>(M) * 13u;
            const int nc = (M + C - 1) / C;
            const std::size_t ch_total = static_cast<std::size_t>(nc) * n_v;

            DeviceBuf<float> d_trunk(static_cast<std::size_t>(M) * 4 * H);
            DeviceBuf<float> d_norm_gain(4 * H);
            DeviceBuf<float> d_norm_out(static_cast<std::size_t>(M) * 4 * H);
            DeviceBuf<float> d_raw_down(static_cast<std::size_t>(M) * R);
            DeviceBuf<float> d_act_down(static_cast<std::size_t>(M) * R);
            DeviceBuf<float> d_read_logits(static_cast<std::size_t>(M) * 4 * H);
            DeviceBuf<float> d_mixed(static_cast<std::size_t>(M) * H);
            DeviceBuf<uint16_t> d_wa(static_cast<std::size_t>(n_v) * H);
            DeviceBuf<uint16_t> d_wb(static_cast<std::size_t>(n_v) * H);
            DeviceBuf<float> d_qkv_out(static_cast<std::size_t>(M) * N_qkv);
            DeviceBuf<float> d_z_out(static_cast<std::size_t>(M) * N_z);
            DeviceBuf<float> d_a_out(static_cast<std::size_t>(M) * n_v);
            DeviceBuf<float> d_b_out(static_cast<std::size_t>(M) * n_v);
            DeviceBuf<float> d_conv_w(static_cast<std::size_t>(N_qkv) * 4);
            DeviceBuf<float> d_conv_state(static_cast<std::size_t>(N_qkv) * 3);
            DeviceBuf<float> d_gdn_in(static_cast<std::size_t>(M) * N_qkv);
            DeviceBuf<float> d_a_log(n_v);
            DeviceBuf<float> d_dt_bias(n_v);
            DeviceBuf<float> d_rec_state(static_cast<std::size_t>(n_v) * DV * DK);
            DeviceBuf<float> d_attn_out(static_cast<std::size_t>(M) * N_z);
            DeviceBuf<float> d_ssm_gamma(DV);
            DeviceBuf<float> d_attn_proj_out(static_cast<std::size_t>(M) * H);
            DeviceBuf<int32_t> d_live_rows(1);

            const auto h_init_state = makeDeterministicFloats(d_rec_state.count, seed_base + 1, 0.25f);
            const auto h_init_conv = makeDeterministicFloats(d_conv_state.count, seed_base + 2, 0.15f);
            d_trunk.upload(makeDeterministicFloats(d_trunk.count, seed_base + 11, 0.12f), stream.stream);
            d_norm_gain.upload(std::vector<float>(4 * H, 1.0f), stream.stream);
            d_wa.upload(floatToFp16Bits(makeDeterministicFloats(d_wa.count, seed_base + 12, 0.08f)), stream.stream);
            d_wb.upload(floatToFp16Bits(makeDeterministicFloats(d_wb.count, seed_base + 13, 0.15f)), stream.stream);
            d_conv_w.upload(makeDeterministicFloats(d_conv_w.count, seed_base + 14, 0.25f), stream.stream);
            std::vector<float> h_a_log(n_v), h_dt_bias(n_v);
            for (int h = 0; h < n_v; ++h)
            {
                h_a_log[h] = -0.35f - 0.1f * static_cast<float>(h);
                h_dt_bias[h] = -0.2f + 0.15f * static_cast<float>(h);
            }
            d_a_log.upload(h_a_log, stream.stream);
            d_dt_bias.upload(h_dt_bias, stream.stream);
            d_ssm_gamma.upload(std::vector<float>(DV, 1.0f), stream.stream);
            d_live_rows.upload(std::vector<int32_t>{M}, stream.stream);

            const std::size_t scratch_bytes = pgdn::retainedROCmPrefillGDNScratchBytes(M, H, R, n_k, n_v);
            DeviceBuf<std::uint8_t> d_scratch(scratch_bytes);
            d_scratch.zero(stream.stream);

            pgdn::PrefillGDNInvocation inv{};
            inv.row_capacity = M;
            inv.live_rows = d_live_rows.ptr;
            inv.hidden = H;
            inv.low_rank = R;
            inv.has_previous_write = false;
            inv.trunk_out = d_trunk.ptr;
            inv.norm_gain = d_norm_gain.ptr;
            inv.normalized_out = d_norm_out.ptr;
            inv.hc_down = makeOp(hc_dn.desc, R, 4 * H);
            inv.raw_down_out = d_raw_down.ptr;
            inv.activated_down_out = d_act_down.ptr;
            inv.hc_up = makeOp(hc_up.desc, 4 * H, R);
            inv.read_logits_out = d_read_logits.ptr;
            inv.mixed_out = d_mixed.ptr;
            inv.w_qkv = makeOp(w_qkv.desc, N_qkv, H);
            inv.w_z = makeOp(w_z.desc, N_z, H);
            inv.w_a.encoding = pgdn::WeightEncoding::FP16;
            inv.w_a.floating_weights = d_wa.ptr;
            inv.w_a.n = n_v;
            inv.w_a.k = H;
            inv.w_b.encoding = pgdn::WeightEncoding::FP16;
            inv.w_b.floating_weights = d_wb.ptr;
            inv.w_b.n = n_v;
            inv.w_b.k = H;
            inv.qkv_out = d_qkv_out.ptr;
            inv.z_out = d_z_out.ptr;
            inv.a_out = d_a_out.ptr;
            inv.b_out = d_b_out.ptr;
            inv.conv_weight = d_conv_w.ptr;
            inv.conv_state = d_conv_state.ptr;
            inv.gdn_recurrence_in = d_gdn_in.ptr;
            inv.A_log = d_a_log.ptr;
            inv.dt_bias = d_dt_bias.ptr;
            inv.recurrence_state = d_rec_state.ptr;
            inv.attn_output = d_attn_out.ptr;
            inv.ssm_norm_gamma = d_ssm_gamma.ptr;
            inv.n_k_heads = n_k;
            inv.n_v_heads = n_v;
            inv.use_qk_l2norm = true;
            // Production mode: Phase 6d skips overwriting attn_output so d_attn_out retains raw WY O_c.
            inv.skip_attn_output_store = true;
            inv.ssm_out = makeOp(ssm_out.desc, H, N_z);
            inv.attn_proj_out = d_attn_proj_out.ptr;
            inv.scratch = d_scratch.ptr;
            inv.scratch_bytes = scratch_bytes;

            pgdn::PrefillGDNAdmission adm{};
            ASSERT_EQ(pgdn::prepareROCmRetainedPrefillGDN(inv, kTestDeviceOrdinal, adm), hipSuccess) << "M=" << M;
            EXPECT_FALSE(adm.general_codebooks);

            d_conv_state.upload(h_init_conv, stream.stream);
            d_rec_state.upload(h_init_state, stream.stream);
            d_attn_out.zero(stream.stream);
            ASSERT_EQ(pgdn::launchROCmRetainedPrefillGDN(adm, stream.stream), hipSuccess);

            const auto gpu_out = d_attn_out.download(stream.stream);
            const auto gpu_state = d_rec_state.download(stream.stream);
            const auto scratch_host = d_scratch.download(stream.stream);

            auto readScratchFloats = [&](int idx, std::size_t count) {
                std::vector<float> buf(count);
                std::memcpy(buf.data(), scratch_host.data() + adm.invocation.scratch_off[idx], count * sizeof(float));
                return buf;
            };
            const auto h_q_norm = readScratchFloats(10, static_cast<std::size_t>(M) * n_k * DK);
            const auto h_k_norm = readScratchFloats(11, static_cast<std::size_t>(M) * n_k * DK);
            const auto h_w = readScratchFloats(15, ch_total * C * DK);
            const auto h_u0 = readScratchFloats(16, ch_total * C * DV);
            const auto h_qkt = readScratchFloats(17, ch_total * C * C);
            const auto h_g = readScratchFloats(19, ch_total * kGMetaStride);
            const auto h_gdn_in = d_gdn_in.download(stream.stream);
            const auto h_a_out = d_a_out.download(stream.stream);
            const auto h_b_out = d_b_out.download(stream.stream);

            // 1. Exact FP32 staged-S_hist WY oracle (explicit S_hist save + separate full-square readout):
            //    must agree on 0/N output words AND 0/N final-state words!
            std::vector<float> ref_state = h_init_state; // [n_v, DV, DK] ValueMajor
            std::vector<float> s_hist(ch_total * DK * DV, 0.0f);
            std::vector<float> u_corr(ch_total * C * DV, 0.0f);
            for (int h = 0; h < n_v; ++h)
            {
                const int kh = h % n_k;
                std::vector<float> S(DK * DV); // S[k, v]
                for (int v = 0; v < DV; ++v)
                    for (int k = 0; k < DK; ++k)
                        S[k * DV + v] = ref_state[(static_cast<std::size_t>(h) * DV + v) * DK + k];

                for (int cid = 0; cid < nc; ++cid)
                {
                    const int t0 = cid * C;
                    const int clen = std::min(C, M - t0);
                    const std::size_t ch_idx = static_cast<std::size_t>(cid) * n_v + h;
                    const float *w_src = h_w.data() + ch_idx * C * DK;
                    const float *u0_src = h_u0.data() + ch_idx * C * DV;
                    const float *gm = h_g.data() + ch_idx * kGMetaStride;
                    float *sh_dst = s_hist.data() + ch_idx * DK * DV;
                    float *uc_dst = u_corr.data() + ch_idx * C * DV;

                    // Staged save of incoming S to S_hist.
                    std::memcpy(sh_dst, S.data(), static_cast<std::size_t>(DK) * DV * sizeof(float));

                    // U_corr = U0 - W @ S (exact sequential k=0..127 fmaf).
                    for (int r = 0; r < clen; ++r)
                    {
                        for (int v = 0; v < DV; ++v)
                        {
                            float acc = 0.0f;
                            for (int k = 0; k < DK; ++k)
                                acc = std::fmaf(w_src[r * DK + k], S[k * DV + v], acc);
                            uc_dst[r * DV + v] = u0_src[r * DV + v] - acc;
                        }
                    }

                    // S' = exp(g_end) * S + K_dec^T @ U_corr.
                    const float cdec = gm[2 * C];
                    for (int k = 0; k < DK; ++k)
                    {
                        for (int v = 0; v < DV; ++v)
                        {
                            float sr = S[k * DV + v] * cdec;
                            for (int j = 0; j < clen; ++j)
                            {
                                const float kd = gm[C + j];
                                const float kj = h_k_norm[(static_cast<std::size_t>(t0 + j) * n_k + kh) * DK + k] * kd;
                                sr = std::fmaf(kj, uc_dst[j * DV + v], sr);
                            }
                            S[k * DV + v] = sr;
                        }
                    }
                }
                for (int v = 0; v < DV; ++v)
                    for (int k = 0; k < DK; ++k)
                        ref_state[(static_cast<std::size_t>(h) * DV + v) * DK + k] = S[k * DV + v];
            }

            // Separate staged readout pass over S_hist and full-square M_c @ U_corr (j = 0..clen-1).
            std::vector<float> ref_out(static_cast<std::size_t>(M) * N_z, 0.0f);
            for (int cid = 0; cid < nc; ++cid)
            {
                const int t0 = cid * C;
                const int clen = std::min(C, M - t0);
                for (int h = 0; h < n_v; ++h)
                {
                    const int kh = h % n_k;
                    const std::size_t ch_idx = static_cast<std::size_t>(cid) * n_v + h;
                    const float *sh_src = s_hist.data() + ch_idx * DK * DV;
                    const float *qkt_src = h_qkt.data() + ch_idx * C * C;
                    const float *uc_src = u_corr.data() + ch_idx * C * DV;
                    const float *gm = h_g.data() + ch_idx * kGMetaStride;
                    for (int r = 0; r < clen; ++r)
                    {
                        const float eg = gm[r];
                        for (int v = 0; v < DV; ++v)
                        {
                            float acc = 0.0f;
                            for (int k = 0; k < DK; ++k)
                                acc = std::fmaf(h_q_norm[(static_cast<std::size_t>(t0 + r) * n_k + kh) * DK + k],
                                                sh_src[k * DV + v], acc);
                            acc *= eg;
                            for (int j = 0; j < clen; ++j)
                                acc = std::fmaf(qkt_src[r * C + j], uc_src[j * DV + v], acc);
                            ref_out[(static_cast<std::size_t>(t0 + r) * n_v + h) * DV + v] = acc;
                        }
                    }
                }
            }

            std::size_t diff_out_words = 0;
            for (std::size_t i = 0; i < gpu_out.size(); ++i)
            {
                std::uint32_t a = 0, b = 0;
                std::memcpy(&a, &gpu_out[i], sizeof(a));
                std::memcpy(&b, &ref_out[i], sizeof(b));
                if (a != b) ++diff_out_words;
            }
            std::size_t diff_state_words = 0;
            for (std::size_t i = 0; i < gpu_state.size(); ++i)
            {
                std::uint32_t a = 0, b = 0;
                std::memcpy(&a, &gpu_state[i], sizeof(a));
                std::memcpy(&b, &ref_state[i], sizeof(b));
                if (a != b) ++diff_state_words;
            }
            EXPECT_EQ(diff_out_words, 0u) << "M=" << M << " fused zero-S_hist WY differed on output words vs staged WY";
            EXPECT_EQ(diff_state_words, 0u) << "M=" << M << " fused zero-S_hist WY differed on final-state words vs staged WY";

            // 2. Independent FP64 token-serial GDN recurrence oracle proving strict lower-tri K*K Gram + block inverse.
            std::vector<float> serial_out(static_cast<std::size_t>(M) * N_z, 0.0f);
            std::vector<float> serial_state(static_cast<std::size_t>(n_v) * DV * DK, 0.0f);
            const int v_in_off = 2 * n_k * DK;
            for (int h = 0; h < n_v; ++h)
            {
                const int kh = h % n_k;
                std::vector<double> S(static_cast<std::size_t>(DK) * DV);
                for (int v = 0; v < DV; ++v)
                    for (int k = 0; k < DK; ++k)
                        S[static_cast<std::size_t>(k) * DV + v] =
                            static_cast<double>(h_init_state[(static_cast<std::size_t>(h) * DV + v) * DK + k]);
                for (int t = 0; t < M; ++t)
                {
                    const double x = static_cast<double>(h_a_out[static_cast<std::size_t>(t) * n_v + h]) +
                                     static_cast<double>(h_dt_bias[h]);
                    const double sp = (x > 20.0) ? x : std::log1p(std::exp(x));
                    const double dec = std::exp(static_cast<double>(h_a_log[h]) * sp);
                    const double bet = 1.0 / (1.0 + std::exp(-static_cast<double>(h_b_out[static_cast<std::size_t>(t) * n_v + h])));
                    const float *qv = h_q_norm.data() + (static_cast<std::size_t>(t) * n_k + kh) * DK;
                    const float *kv = h_k_norm.data() + (static_cast<std::size_t>(t) * n_k + kh) * DK;
                    const float *vv = h_gdn_in.data() + static_cast<std::size_t>(t) * N_qkv + v_in_off + static_cast<std::size_t>(h) * DV;
                    for (int v = 0; v < DV; ++v)
                    {
                        double pred = 0.0;
                        for (int k = 0; k < DK; ++k)
                        {
                            S[static_cast<std::size_t>(k) * DV + v] *= dec;
                            pred += S[static_cast<std::size_t>(k) * DV + v] * static_cast<double>(kv[k]);
                        }
                        const double corr = (static_cast<double>(vv[v]) - pred) * bet;
                        double o = 0.0;
                        for (int k = 0; k < DK; ++k)
                        {
                            S[static_cast<std::size_t>(k) * DV + v] += static_cast<double>(kv[k]) * corr;
                            o += S[static_cast<std::size_t>(k) * DV + v] * static_cast<double>(qv[k]);
                        }
                        serial_out[(static_cast<std::size_t>(t) * n_v + h) * DV + v] = static_cast<float>(o);
                    }
                }
                for (int v = 0; v < DV; ++v)
                    for (int k = 0; k < DK; ++k)
                        serial_state[(static_cast<std::size_t>(h) * DV + v) * DK + k] =
                            static_cast<float>(S[static_cast<std::size_t>(k) * DV + v]);
            }
            const ParityStats out_st = computeParity(gpu_out, serial_out);
            const ParityStats st_st = computeParity(gpu_state, serial_state);
            EXPECT_TRUE(out_st.all_finite && st_st.all_finite) << "M=" << M;
            EXPECT_GT(out_st.cos_sim, 0.999999) << "M=" << M << " out rel_l2=" << out_st.rel_l2 << " max_abs=" << out_st.max_abs;
            EXPECT_LT(out_st.rel_l2, 1e-5) << "M=" << M << " out rel_l2=" << out_st.rel_l2 << " max_abs=" << out_st.max_abs;
            EXPECT_GT(st_st.cos_sim, 0.999999) << "M=" << M << " state rel_l2=" << st_st.rel_l2 << " max_abs=" << st_st.max_abs;
            EXPECT_LT(st_st.rel_l2, 1e-5) << "M=" << M << " state rel_l2=" << st_st.rel_l2 << " max_abs=" << st_st.max_abs;
        }
    });
}

// =============================================================================
// Track 6 K4a Replay: Direct-to-FP16 KV Staging Fusion (0 differing ring bits!)
//   Proves across ALL 5 QSA kernel dispatch paths (Q8Only, Q6Fast, Q5Fast in
//   both SourceNative & MigrationReusable layouts, Q4Fast, and General Q4_0),
//   LongChunk (M=192) & ShortChunk (M=64, partial M=19), non-wrap & ring
//   wraparound, skip_k_rope=false/true, and explicit device position_ids that:
//     - inv.direct_fp16_kv_only = true with inv.K = nullptr, inv.V = nullptr
//       writes 0/N differing FP16 ring K words AND 0/N differing FP16 ring V
//       words (including untouched 0xa5-poisoned ring tail slots!), plus
//       bit-exact Q, fa_gate, qsa_key_out, d_ring_head, and d_cached_tokens
//       vs the staged FP32 K/V reference!
// =============================================================================
TEST(ROCmRetainedPrefillCodebookReplay, QSADirectFP16KVStagingMatchesStagedReferenceBitExact)
{
    if (!ensureROCmDevice0Ready()) GTEST_SKIP() << "No ROCm device 0 available";
    const DeviceId device = DeviceId::rocm(kTestDeviceOrdinal);
    auto worker = GPUDeviceContextPool::instance().retainAMDContext(kTestDeviceOrdinal);
    worker->submitAndWait([&] {
        ASSERT_EQ(hipSetDevice(kTestDeviceOrdinal), hipSuccess);
        ScopedHipStream stream;

        struct DirectKVCase
        {
            const char *label;
            const char *fmt;
            GPUPreparedWeightPoolLayout layout;
            int M;
            int init_prefix;
            int init_head;
            bool skip_k_rope;
            bool use_pos_ids;
            bool expect_compat;
        };

        const std::vector<DirectKVCase> cases = {
            // LongChunk (M=192, 64x64 staged reference) across all 5 QSA modes + physical ring wraparound
            // (kCap=384 ensures prefix + M <= kCap while init_head near kCap wraps slots cleanly across 383 -> 0)
            {"Q8Only_Long_NoWrap", "Q8_0", GPUPreparedWeightPoolLayout::SourceNative, 192, 0, 0, false, false, false},
            {"Q8Only_Long_Wrap_PosIds", "Q8_0", GPUPreparedWeightPoolLayout::SourceNative, 192, 110, 361, false, true, false},
            {"Q6Fast_Long_Wrap", "Q6_K", GPUPreparedWeightPoolLayout::SourceNative, 192, 95, 348, false, false, false},
            {"Q5Fast_Long_Native_Wrap", "Q5_K", GPUPreparedWeightPoolLayout::SourceNative, 192, 70, 368, false, false, false},
            {"Q5Fast_Long_Reusable_SkipKRope", "Q5_K", GPUPreparedWeightPoolLayout::MigrationReusable, 192, 40, 328, true, false, false},
            {"Q4Fast_Long_Wrap", "Q4_K", GPUPreparedWeightPoolLayout::SourceNative, 192, 80, 343, false, true, false},
            {"General_Q4_0_Long_Wrap", "Q4_0", GPUPreparedWeightPoolLayout::SourceNative, 192, 60, 358, false, false, true},
            // ShortChunk (M=64 and non-multiple-of-16 partial M=19) across fast + general modes
            {"Q8Only_Short_Wrap", "Q8_0", GPUPreparedWeightPoolLayout::SourceNative, 64, 210, 361, false, true, false},
            {"Q6Fast_Short_Partial19_Wrap", "Q6_K", GPUPreparedWeightPoolLayout::SourceNative, 19, 250, 377, false, false, false},
            {"Q5Fast_Short_Wrap", "Q5_K", GPUPreparedWeightPoolLayout::SourceNative, 64, 180, 353, true, false, false},
            {"Q4Fast_Short_Partial19_Wrap", "Q4_K", GPUPreparedWeightPoolLayout::SourceNative, 19, 245, 375, false, true, false},
            {"General_Q4_0_Short_Wrap", "Q4_0", GPUPreparedWeightPoolLayout::SourceNative, 64, 200, 363, false, false, true},
        };

        constexpr int H = 512, R = 128, nq = 2, nkv = 2, kHeadDim = 256, kCap = 384;
        const int n_q_gate = nq * 2 * kHeadDim; // 1024
        const int n_kv = nkv * kHeadDim;        // 512

        for (const auto &tc : cases)
        {
            const int M = tc.M;
            const uint32_t seed_base =
                static_cast<uint32_t>(std::hash<std::string>{}(tc.label) & 0xFFFFFFu) + static_cast<uint32_t>(M) * 71u;

            auto hc_dn = prepareMatrix("Q8_0", R, 4 * H, seed_base + 1, device, std::string(tc.label) + ".hcdn", tc.layout);
            auto hc_up = prepareMatrix("Q8_0", 4 * H, R, seed_base + 2, device, std::string(tc.label) + ".hcup", tc.layout);
            auto wq = prepareMatrix(tc.fmt, n_q_gate, H, seed_base + 3, device, std::string(tc.label) + ".wq", tc.layout);
            auto wk = prepareMatrix(tc.fmt, n_kv, H, seed_base + 4, device, std::string(tc.label) + ".wk", tc.layout);
            auto wv = prepareMatrix(tc.fmt, n_kv, H, seed_base + 5, device, std::string(tc.label) + ".wv", tc.layout);

            DeviceBuf<float> d_trunk(static_cast<std::size_t>(M) * 4 * H);
            DeviceBuf<float> d_norm_gain(4 * H);
            DeviceBuf<float> d_norm_out(static_cast<std::size_t>(M) * 4 * H);
            DeviceBuf<float> d_raw_down(static_cast<std::size_t>(M) * R);
            DeviceBuf<float> d_act_down(static_cast<std::size_t>(M) * R);
            DeviceBuf<float> d_read_logits(static_cast<std::size_t>(M) * 4 * H);
            DeviceBuf<float> d_mixed(static_cast<std::size_t>(M) * H);
            DeviceBuf<uint16_t> d_qsa_key(128u * H);
            DeviceBuf<float> d_Q(static_cast<std::size_t>(M) * nq * kHeadDim);
            DeviceBuf<float> d_fa_gate(static_cast<std::size_t>(M) * nq * kHeadDim);
            DeviceBuf<float> d_K(static_cast<std::size_t>(M) * nkv * kHeadDim);
            DeviceBuf<float> d_V(static_cast<std::size_t>(M) * nkv * kHeadDim);
            DeviceBuf<float> d_qsa_key_out(static_cast<std::size_t>(M) * 128);
            DeviceBuf<float> d_q_gamma(kHeadDim);
            DeviceBuf<float> d_k_gamma(kHeadDim);
            DeviceBuf<int32_t> d_live_rows(1);
            DeviceBuf<int32_t> d_pos_ids(M);
            DeviceBuf<int> d_ring_head(1);
            DeviceBuf<int> d_cached_tokens(1);
            DeviceBuf<uint16_t> d_kv_k(static_cast<std::size_t>(kCap) * nkv * kHeadDim);
            DeviceBuf<uint16_t> d_kv_v(static_cast<std::size_t>(kCap) * nkv * kHeadDim);
            DeviceBuf<qwen4exp::QwenSparseReplay> d_replay(1);
            DeviceBuf<attention::AttentionDeviceParams> d_row_params(M);

            d_trunk.upload(makeDeterministicFloats(d_trunk.count, seed_base + 11, 0.15f), stream.stream);
            d_norm_gain.upload(makeDeterministicFloats(4 * H, seed_base + 12, 0.5f), stream.stream);
            d_qsa_key.upload(floatToFp16Bits(makeDeterministicFloats(d_qsa_key.count, seed_base + 13, 0.05f)), stream.stream);
            d_q_gamma.upload(makeDeterministicFloats(kHeadDim, seed_base + 14, 0.5f), stream.stream);
            d_k_gamma.upload(makeDeterministicFloats(kHeadDim, seed_base + 15, 0.5f), stream.stream);
            d_live_rows.upload(std::vector<int32_t>{M}, stream.stream);
            std::vector<int32_t> h_pos(M);
            for (int r = 0; r < M; ++r) h_pos[r] = tc.init_prefix + r * 3 + 7;
            d_pos_ids.upload(h_pos, stream.stream);

            const std::size_t scratch_bytes = qsa::retainedROCmPrefillQSAPreScratchBytes(M, H, R);
            DeviceBuf<std::uint8_t> d_scratch(scratch_bytes);

            auto makeOp = [](const DeviceNativeQuantisedMatrixDesc &desc, int n, int k) {
                qsa::MatrixOperand op{};
                op.encoding = qsa::WeightEncoding::NativeQuantised;
                op.quantised = desc;
                op.n = n;
                op.k = k;
                return op;
            };

            qsa::PrefillQSAPreInvocation staged_inv{};
            staged_inv.row_capacity = M;
            staged_inv.live_rows = d_live_rows.ptr;
            staged_inv.hidden = H;
            staged_inv.low_rank = R;
            staged_inv.has_previous_write = false;
            staged_inv.trunk_out = d_trunk.ptr;
            staged_inv.norm_gain = d_norm_gain.ptr;
            staged_inv.normalized_out = d_norm_out.ptr;
            staged_inv.hc_down = makeOp(hc_dn.desc, R, 4 * H);
            staged_inv.raw_down_out = d_raw_down.ptr;
            staged_inv.activated_down_out = d_act_down.ptr;
            staged_inv.hc_up = makeOp(hc_up.desc, 4 * H, R);
            staged_inv.read_logits_out = d_read_logits.ptr;
            staged_inv.mixed_out = d_mixed.ptr;
            staged_inv.wq = makeOp(wq.desc, n_q_gate, H);
            staged_inv.wk = makeOp(wk.desc, n_kv, H);
            staged_inv.wv = makeOp(wv.desc, n_kv, H);
            staged_inv.qsa_key.encoding = qsa::WeightEncoding::FP16;
            staged_inv.qsa_key.floating_weights = d_qsa_key.ptr;
            staged_inv.qsa_key.n = 128;
            staged_inv.qsa_key.k = H;
            staged_inv.Q = d_Q.ptr;
            staged_inv.fa_gate = d_fa_gate.ptr;
            staged_inv.K = d_K.ptr;
            staged_inv.V = d_V.ptr;
            staged_inv.direct_fp16_kv_only = false;
            staged_inv.qsa_key_out = d_qsa_key_out.ptr;
            staged_inv.q_norm_gamma = d_q_gamma.ptr;
            staged_inv.k_norm_gamma = d_k_gamma.ptr;
            staged_inv.local_q_heads = nq;
            staged_inv.local_kv_heads = nkv;
            staged_inv.rotary_dim = 64;
            staged_inv.rope_neg_log_theta = -std::log(10000.0f);
            staged_inv.skip_k_rope = tc.skip_k_rope;
            staged_inv.first_position = tc.init_prefix;
            staged_inv.position_ids_device = tc.use_pos_ids ? d_pos_ids.ptr : nullptr;
            staged_inv.d_ring_head = d_ring_head.ptr;
            staged_inv.d_cached_tokens = d_cached_tokens.ptr;
            staged_inv.kv_token_capacity = kCap;
            staged_inv.kv_keys_data = d_kv_k.ptr;
            staged_inv.kv_values_data = d_kv_v.ptr;
            staged_inv.kv_head_stride_bytes = static_cast<std::size_t>(kHeadDim) * sizeof(uint16_t);
            staged_inv.kv_token_stride_bytes = static_cast<std::size_t>(nkv) * kHeadDim * sizeof(uint16_t);
            staged_inv.replay_out = d_replay.ptr;
            staged_inv.row_params_out = d_row_params.ptr;
            staged_inv.scratch = d_scratch.ptr;
            staged_inv.scratch_bytes = scratch_bytes;

            qsa::PrefillQSAPreInvocation direct_inv = staged_inv;
            direct_inv.direct_fp16_kv_only = true;
            direct_inv.K = nullptr;
            direct_inv.V = nullptr;

            qsa::PrefillQSAPreAdmission staged_adm{}, direct_adm{};
            ASSERT_EQ(qsa::prepareROCmRetainedPrefillQSAPre(staged_inv, kTestDeviceOrdinal, staged_adm), hipSuccess)
                << tc.label;
            ASSERT_EQ(qsa::prepareROCmRetainedPrefillQSAPre(direct_inv, kTestDeviceOrdinal, direct_adm), hipSuccess)
                << tc.label;
            EXPECT_EQ(direct_adm.general_codebooks, tc.expect_compat) << tc.label;

            const std::vector<uint16_t> poison_ring(d_kv_k.count, static_cast<uint16_t>(0xa5a5u));
            auto resetRunState = [&]() {
                d_scratch.zero(stream.stream);
                d_ring_head.upload(std::vector<int>{tc.init_head}, stream.stream);
                d_cached_tokens.upload(std::vector<int>{tc.init_prefix}, stream.stream);
                d_kv_k.upload(poison_ring, stream.stream);
                d_kv_v.upload(poison_ring, stream.stream);
                d_Q.zero(stream.stream);
                d_fa_gate.zero(stream.stream);
                d_qsa_key_out.zero(stream.stream);
            };

            // 1. Staged FP32 K/V reference run
            resetRunState();
            ASSERT_EQ(qsa::launchROCmRetainedPrefillQSAPre(staged_adm, stream.stream), hipSuccess) << tc.label;
            const auto ref_k_ring = d_kv_k.download(stream.stream);
            const auto ref_v_ring = d_kv_v.download(stream.stream);
            const auto ref_q = d_Q.download(stream.stream);
            const auto ref_gate = d_fa_gate.download(stream.stream);
            const auto ref_key = d_qsa_key_out.download(stream.stream);
            const auto ref_head = d_ring_head.download(stream.stream);
            const auto ref_cnt = d_cached_tokens.download(stream.stream);

            // 2. Direct-to-FP16 KV run (inv.K == nullptr, inv.V == nullptr)
            resetRunState();
            ASSERT_EQ(qsa::launchROCmRetainedPrefillQSAPre(direct_adm, stream.stream), hipSuccess) << tc.label;
            const auto dir_k_ring = d_kv_k.download(stream.stream);
            const auto dir_v_ring = d_kv_v.download(stream.stream);
            const auto dir_q = d_Q.download(stream.stream);
            const auto dir_gate = d_fa_gate.download(stream.stream);
            const auto dir_key = d_qsa_key_out.download(stream.stream);
            const auto dir_head = d_ring_head.download(stream.stream);
            const auto dir_cnt = d_cached_tokens.download(stream.stream);

            // 3. Deterministic repeat replay on direct path
            resetRunState();
            ASSERT_EQ(qsa::launchROCmRetainedPrefillQSAPre(direct_adm, stream.stream), hipSuccess) << tc.label;
            const auto dir_k_ring_2 = d_kv_k.download(stream.stream);
            const auto dir_v_ring_2 = d_kv_v.download(stream.stream);

            auto fp16OrderedInt = [](uint16_t bits) -> int32_t {
                const int32_t mag = static_cast<int32_t>(bits & 0x7FFFu);
                return (bits & 0x8000u) ? -mag : mag;
            };
            std::vector<bool> written_slot(kCap, false);
            for (int r = 0; r < M; ++r)
                written_slot[(tc.init_head + r) % kCap] = true;

            std::size_t diff_k = 0, diff_v = 0;
            std::size_t diff_k_untouched = 0, diff_v_untouched = 0;
            int32_t max_ulp_k = 0, max_ulp_v = 0;
            for (int s = 0; s < kCap; ++s)
            {
                const std::size_t base = static_cast<std::size_t>(s) * nkv * kHeadDim;
                for (int e = 0; e < nkv * kHeadDim; ++e)
                {
                    const std::size_t idx = base + static_cast<std::size_t>(e);
                    if (ref_k_ring[idx] != dir_k_ring[idx])
                    {
                        ++diff_k;
                        if (!written_slot[s]) ++diff_k_untouched;
                        max_ulp_k = std::max(max_ulp_k, std::abs(fp16OrderedInt(ref_k_ring[idx]) - fp16OrderedInt(dir_k_ring[idx])));
                    }
                    if (ref_v_ring[idx] != dir_v_ring[idx])
                    {
                        ++diff_v;
                        if (!written_slot[s]) ++diff_v_untouched;
                        max_ulp_v = std::max(max_ulp_v, std::abs(fp16OrderedInt(ref_v_ring[idx]) - fp16OrderedInt(dir_v_ring[idx])));
                    }
                }
            }
            // Untouched poisoned ring slots must ALWAYS be 0/N identical.
            EXPECT_EQ(diff_k_untouched, 0u) << tc.label << " direct FP16 K touched out-of-range ring slots";
            EXPECT_EQ(diff_v_untouched, 0u) << tc.label << " direct FP16 V touched out-of-range ring slots";
            // LongChunk (M > 128) across ALL 5 modes and General ShortChunk use identical sequential K-order -> 0 differing ring bits!
            // Fast ShortChunk (M <= 128) staged uses 2-half K-parallel 32x64K2 while direct uses sequential K (except Q8Only V which also uses 32x64K2 -> 0 diff!).
            const bool k_exact_order = (M > 128) || tc.expect_compat;
            const bool v_exact_order = (M > 128) || tc.expect_compat || (std::string(tc.fmt) == "Q8_0");
            if (k_exact_order)
                EXPECT_EQ(diff_k, 0u) << tc.label << " direct FP16 ring K differed from staged reference";
            else
                EXPECT_LE(max_ulp_k, 1) << tc.label << " ShortChunk K2 vs sequential-K exceeded 1 FP16 ULP (diff_k=" << diff_k << ")";
            if (v_exact_order)
                EXPECT_EQ(diff_v, 0u) << tc.label << " direct FP16 ring V differed from staged reference";
            else
                EXPECT_LE(max_ulp_v, 1) << tc.label << " ShortChunk K2 vs sequential-K exceeded 1 FP16 ULP (diff_v=" << diff_v << ")";
            EXPECT_EQ(std::memcmp(dir_k_ring.data(), dir_k_ring_2.data(), dir_k_ring.size() * sizeof(uint16_t)), 0)
                << tc.label << " direct FP16 ring K failed deterministic replay";
            EXPECT_EQ(std::memcmp(dir_v_ring.data(), dir_v_ring_2.data(), dir_v_ring.size() * sizeof(uint16_t)), 0)
                << tc.label << " direct FP16 ring V failed deterministic replay";
            EXPECT_EQ(std::memcmp(ref_q.data(), dir_q.data(), ref_q.size() * sizeof(float)), 0)
                << tc.label << " Q differed under direct FP16 KV mode";
            EXPECT_EQ(std::memcmp(ref_gate.data(), dir_gate.data(), ref_gate.size() * sizeof(float)), 0)
                << tc.label << " fa_gate differed under direct FP16 KV mode";
            EXPECT_EQ(std::memcmp(ref_key.data(), dir_key.data(), ref_key.size() * sizeof(float)), 0)
                << tc.label << " qsa_key_out differed under direct FP16 KV mode";
            EXPECT_EQ(ref_head[0], dir_head[0]) << tc.label;
            EXPECT_EQ(ref_cnt[0], dir_cnt[0]) << tc.label;
            EXPECT_EQ(dir_head[0], (tc.init_head + M) % kCap) << tc.label;
            EXPECT_EQ(dir_cnt[0], std::min(kCap, tc.init_prefix + M)) << tc.label;
        }
    });
}

// =============================================================================
// Track 10 Audit Regression: Formally Witnessed Split-K GPU Scratch Overruns
//   1. ROCm QSA W_O at (M=1024, m=1) (formerly 1025 > 768 rows = 2.63 MB overrun)
//   2. ROCm HCFFN Router 7-split at (M=512, m=128) across FP16/FP32/BF16/Q8_0
//      (formerly 6*512+128 = 3200 > 2560 rows = 1.31 MB overrun)
//   Proves both exhaustive extent bounds <= reserved_rows across all (M, m) AND
//   0 corrupted bytes across a 2 MiB 0xa5 canary guard immediately following the
//   exact scratch_bytes allocation on live MI50 hardware + 0/N differing outputs!
// =============================================================================
TEST(ROCmRetainedPrefillCodebookReplay, SplitKOverrunWitnessedShapesZeroGuardCorruptionAndBitExact)
{
    // 1. Exhaustive contract sweep matching the compact plane-stride layout formulas.
    auto checkCompactBounds = [](int M) {
        const std::size_t uM = static_cast<std::size_t>(M);
        const std::size_t qsa_wo_res = 2u * std::min<std::size_t>(uM, 64u);
        const std::size_t qsa_hc_res = std::max<std::size_t>(6u * uM, 12u * std::min<std::size_t>(uM, 128u));
        const std::size_t qsa_idx_res = 16u * uM;
        const std::size_t hcffn_rt_res = std::max<std::size_t>(
            3u * uM, std::max<std::size_t>(5u * std::min<std::size_t>(uM, 256u), 7u * std::min<std::size_t>(uM, 128u)));
        const std::size_t hcffn_sh_res = std::max<std::size_t>(
            3u * uM, std::max<std::size_t>(5u * std::min<std::size_t>(uM, 256u), 2u * std::min<std::size_t>(uM, 128u)));
        for (int m = 1; m <= M; ++m)
        {
            const std::size_t um = static_cast<std::size_t>(m);
            const std::size_t wo_sk = (m <= 64) ? 2u : 1u;
            if (wo_sk > 1u) EXPECT_LE(wo_sk * um, qsa_wo_res) << "QSA Wo M=" << M << " m=" << m;
            const std::size_t qsa_hc_sk = (m <= 128) ? 12u : 6u;
            EXPECT_LE(qsa_hc_sk * um, qsa_hc_res) << "QSA HCDown M=" << M << " m=" << m;
            EXPECT_LE(16u * um, qsa_idx_res) << "QSA Indexer M=" << M << " m=" << m;
            for (bool q8_short : {false, true})
            {
                const std::size_t rt_sk = (m <= 128) ? (q8_short ? 2u : 7u) : ((m <= 256) ? 5u : 3u);
                EXPECT_LE(rt_sk * um, hcffn_rt_res)
                    << "HCFFN Router M=" << M << " m=" << m << " q8_short=" << q8_short;
            }
            const std::size_t sh_sk = (m <= 128) ? 2u : ((m <= 256) ? 5u : 3u);
            EXPECT_LE(sh_sk * um, hcffn_sh_res) << "HCFFN Shared M=" << M << " m=" << m;
        }
    };
    for (int M : {1, 2, 16, 64, 65, 128, 129, 192, 256, 257, 512, 768, 1024})
        checkCompactBounds(M);

    if (!ensureROCmDevice0Ready()) GTEST_SKIP() << "No ROCm device 0 available";
    const DeviceId device = DeviceId::rocm(kTestDeviceOrdinal);
    auto worker = GPUDeviceContextPool::instance().retainAMDContext(kTestDeviceOrdinal);
    worker->submitAndWait([&] {
        ASSERT_EQ(hipSetDevice(kTestDeviceOrdinal), hipSuccess);
        ScopedHipStream stream;

        constexpr std::size_t kGuardBytes = 2u * 1024u * 1024u; // 2 MiB canary guard past scratch_bytes!
        auto verifyGuardIntact = [&](const DeviceBuf<std::uint8_t> &buf, std::size_t scratch_bytes, const char *tag) {
            std::vector<std::uint8_t> guard(kGuardBytes, 0u);
            ASSERT_EQ(hipMemcpyAsync(guard.data(), buf.ptr + scratch_bytes, kGuardBytes,
                                     hipMemcpyDeviceToHost, stream.stream),
                      hipSuccess);
            ASSERT_EQ(hipStreamSynchronize(stream.stream), hipSuccess);
            std::size_t corrupted = 0u;
            for (std::uint8_t b : guard)
                if (b != 0xa5u) ++corrupted;
            EXPECT_EQ(corrupted, 0u) << tag << " overran scratch_bytes into post-scratch canary guard!";
        };

        // ---------------------------------------------------------------------
        // Witness #1: ROCm QSA W_O at (M=1024, m=1) and (M=1024, m=64) across Q8/Q6/Q5/Q4/Gen
        // ---------------------------------------------------------------------
        {
            constexpr int H = 512, F = 512;
            const std::vector<const char *> wo_fmts = {"Q8_0", "Q6_K", "Q5_K", "Q4_K", "Q4_0"};
            for (const char *fmt : wo_fmts)
            {
                const uint32_t seed = 9100u + static_cast<uint32_t>(std::hash<std::string>{}(fmt) & 0xFFFFu);
                auto wo = prepareMatrix(fmt, H, F, seed + 1, device, std::string("wo_ov.") + fmt);

                for (int live_m : {1, 64})
                {
                    const auto h_attn_live = makeDeterministicFloats(static_cast<std::size_t>(live_m) * F, seed + 2 + live_m, 0.25f);
                    const auto h_gate_live = makeDeterministicFloats(static_cast<std::size_t>(live_m) * F, seed + 3 + live_m, 1.0f);

                    auto runWoWithCap = [&](int cap_M) -> std::vector<float> {
                        std::vector<float> h_attn(static_cast<std::size_t>(cap_M) * F, 0.0f);
                        std::vector<float> h_gate(static_cast<std::size_t>(cap_M) * F, 0.0f);
                        std::memcpy(h_attn.data(), h_attn_live.data(), h_attn_live.size() * sizeof(float));
                        std::memcpy(h_gate.data(), h_gate_live.data(), h_gate_live.size() * sizeof(float));

                        DeviceBuf<float> d_attn(h_attn.size()), d_gate(h_gate.size()), d_out(static_cast<std::size_t>(cap_M) * H);
                        DeviceBuf<int32_t> d_live(1);
                        d_attn.upload(h_attn, stream.stream);
                        d_gate.upload(h_gate, stream.stream);
                        d_out.zero(stream.stream);
                        d_live.upload(std::vector<int32_t>{live_m}, stream.stream);

                        const std::size_t scratch_bytes = qsa::retainedROCmPrefillQSAPostScratchBytes(cap_M, H, F);
                        DeviceBuf<std::uint8_t> d_scratch(scratch_bytes + kGuardBytes);
                        std::vector<std::uint8_t> init_scratch(scratch_bytes + kGuardBytes, 0xa5u);
                        std::memset(init_scratch.data(), 0, scratch_bytes);
                        d_scratch.upload(init_scratch, stream.stream);

                        qsa::PrefillQSAPostInvocation inv{};
                        inv.row_capacity = cap_M;
                        inv.live_rows = d_live.ptr;
                        inv.hidden = H;
                        inv.feature_dim = F;
                        inv.attn_in_out = d_attn.ptr;
                        inv.fa_gate = d_gate.ptr;
                        inv.wo.encoding = qsa::WeightEncoding::NativeQuantised;
                        inv.wo.quantised = wo.desc;
                        inv.wo.n = H;
                        inv.wo.k = F;
                        inv.wo_out = d_out.ptr;
                        inv.scratch = d_scratch.ptr;
                        inv.scratch_bytes = scratch_bytes;

                        qsa::PrefillQSAPostAdmission adm{};
                        EXPECT_EQ(qsa::prepareROCmRetainedPrefillQSAPost(inv, kTestDeviceOrdinal, adm), hipSuccess);
                        EXPECT_EQ(qsa::launchROCmRetainedPrefillQSAPost(adm, stream.stream), hipSuccess);
                        verifyGuardIntact(d_scratch, scratch_bytes, fmt);
                        const auto full = d_out.download(stream.stream);
                        return std::vector<float>(full.begin(), full.begin() + static_cast<std::ptrdiff_t>(live_m) * H);
                    };

                    const auto out_1024 = runWoWithCap(1024);
                    const auto out_256 = runWoWithCap(256);
                    ASSERT_EQ(out_1024.size(), out_256.size());
                    EXPECT_EQ(std::memcmp(out_1024.data(), out_256.data(), out_1024.size() * sizeof(float)), 0)
                        << "QSA W_O fmt=" << fmt << " (M=1024, m=" << live_m << ") differed from (M=256, m=" << live_m << ")";
                }
            }
        }

        // ---------------------------------------------------------------------
        // Witness #2: ROCm HCFFN Router 7-Split at (M=512, m=128) across FP16, FP32, BF16, and Q8_0
        //   (E=512 -> former capacity-strided 7-split addressed 6*512+128 = 3200 > 2560 rows = 1.31 MB overrun!)
        // ---------------------------------------------------------------------
        {
            constexpr int H = 512, R = 128, E = 512, top_k = 4, Fr = 64, Fs = 128, kPool = 4;
            const uint32_t seed = 9700u;
            auto hc_dn = prepareMatrix("Q8_0", R, 4 * H, seed + 1, device, "rt_ov.hcdn");
            auto hc_up = prepareMatrix("Q8_0", 4 * H, R, seed + 2, device, "rt_ov.hcup");
            auto sh_g = prepareMatrix("Q8_0", Fs, H, seed + 3, device, "rt_ov.shg");
            auto sh_u = prepareMatrix("Q8_0", Fs, H, seed + 4, device, "rt_ov.shu");
            auto sh_d = prepareMatrix("Q8_0", H, Fs, seed + 5, device, "rt_ov.shd");
            auto rt_q8 = prepareMatrix("Q8_0", E, H, seed + 6, device, "rt_ov.rtq8");

            std::vector<decltype(hc_dn)> rg_pool, ru_pool, rd_pool;
            for (int i = 0; i < kPool; ++i)
            {
                rg_pool.push_back(prepareMatrix("Q4_1", Fr, H, seed + 10 + i * 3, device, "rt_ov.rg" + std::to_string(i)));
                ru_pool.push_back(prepareMatrix("Q4_1", Fr, H, seed + 11 + i * 3, device, "rt_ov.ru" + std::to_string(i)));
                rd_pool.push_back(prepareMatrix("Q4_1", H, Fr, seed + 12 + i * 3, device, "rt_ov.rd" + std::to_string(i)));
            }
            std::vector<DeviceNativeQuantisedMatrixDesc> h_g(E), h_u(E), h_d(E);
            for (int e = 0; e < E; ++e)
            {
                h_g[e] = rg_pool[e % kPool].desc;
                h_u[e] = ru_pool[e % kPool].desc;
                h_d[e] = rd_pool[e % kPool].desc;
            }
            DeviceBuf<DeviceNativeQuantisedMatrixDesc> d_g(E), d_u(E), d_d(E);
            d_g.upload(h_g, stream.stream);
            d_u.upload(h_u, stream.stream);
            d_d.upload(h_d, stream.stream);

            const auto h_rt_f32 = makeDeterministicFloats(static_cast<std::size_t>(E) * H, seed + 50, 0.2f);
            const auto h_rt_f16 = floatToFp16Bits(h_rt_f32);
            std::vector<uint16_t> h_rt_bf16(h_rt_f32.size());
            for (std::size_t i = 0; i < h_rt_f32.size(); ++i)
            {
                uint32_t bits = 0u;
                std::memcpy(&bits, &h_rt_f32[i], sizeof(bits));
                h_rt_bf16[i] = static_cast<uint16_t>(bits >> 16u);
            }
            DeviceBuf<float> d_rt_f32(h_rt_f32.size());
            DeviceBuf<uint16_t> d_rt_f16(h_rt_f16.size()), d_rt_bf16(h_rt_bf16.size());
            d_rt_f32.upload(h_rt_f32, stream.stream);
            d_rt_f16.upload(h_rt_f16, stream.stream);
            d_rt_bf16.upload(h_rt_bf16, stream.stream);

            const auto h_trunk_128 = makeDeterministicFloats(128u * 4 * H, seed + 60, 0.05f);
            const std::vector<float> h_gain_4h(4 * H, 1.0f);
            const std::vector<float> h_gain_h(H, 0.25f);
            const auto h_sh_gate = makeDeterministicFloats(H, seed + 61, 0.1f);
            DeviceBuf<float> d_hc_norm_gain(4 * H), d_ffn_norm_gain(H), d_sh_gate_inp(H);
            d_hc_norm_gain.upload(h_gain_4h, stream.stream);
            d_ffn_norm_gain.upload(h_gain_h, stream.stream);
            d_sh_gate_inp.upload(h_sh_gate, stream.stream);

            auto makeOp = [](const DeviceNativeQuantisedMatrixDesc &desc, int n, int k) {
                hcffn::MatrixOperand op{};
                op.encoding = hcffn::WeightEncoding::NativeQuantised;
                op.quantised = desc;
                op.n = n;
                op.k = k;
                return op;
            };
            const std::uint64_t q4_1_mask = std::uint64_t{1} << static_cast<unsigned>(rg_pool[0].desc.codebook_id);

            struct RouterOut
            {
                std::vector<float> idx, wt, comb;
            };
            auto runRouterCase = [&](hcffn::WeightEncoding rt_enc, int cap_M, int live_m, const char *tag) -> RouterOut {
                std::vector<float> h_trunk(static_cast<std::size_t>(cap_M) * 4 * H, 0.0f);
                std::memcpy(h_trunk.data(), h_trunk_128.data(), static_cast<std::size_t>(live_m) * 4 * H * sizeof(float));
                DeviceBuf<float> d_trunk(h_trunk.size());
                DeviceBuf<float> d_hc_norm_out(static_cast<std::size_t>(cap_M) * 4 * H);
                DeviceBuf<float> d_hc_raw_down(static_cast<std::size_t>(cap_M) * R);
                DeviceBuf<float> d_hc_act_down(static_cast<std::size_t>(cap_M) * R);
                DeviceBuf<float> d_hc_read_logits(static_cast<std::size_t>(cap_M) * 4 * H);
                DeviceBuf<float> d_hc_mixed(static_cast<std::size_t>(cap_M) * H);
                DeviceBuf<float> d_ffn_norm_out(static_cast<std::size_t>(cap_M) * H);
                DeviceBuf<float> d_routing_idx(static_cast<std::size_t>(cap_M) * top_k);
                DeviceBuf<float> d_routing_wt(static_cast<std::size_t>(cap_M) * top_k);
                DeviceBuf<float> d_shared_out(static_cast<std::size_t>(cap_M) * H);
                DeviceBuf<float> d_route_partials(static_cast<std::size_t>(cap_M) * top_k * H);
                DeviceBuf<float> d_routed_out(static_cast<std::size_t>(cap_M) * H);
                DeviceBuf<float> d_combined_out(static_cast<std::size_t>(cap_M) * H);
                DeviceBuf<int32_t> d_live(1);

                d_trunk.upload(h_trunk, stream.stream);
                d_combined_out.zero(stream.stream);
                d_live.upload(std::vector<int32_t>{live_m}, stream.stream);

                const std::size_t scratch_bytes = hcffn::retainedROCmPrefillHCFFNScratchBytes(cap_M, H, R, E, top_k, Fr, Fs);
                DeviceBuf<std::uint8_t> d_scratch(scratch_bytes + kGuardBytes);
                std::vector<std::uint8_t> init_scratch(scratch_bytes + kGuardBytes, 0xa5u);
                std::memset(init_scratch.data(), 0, scratch_bytes);
                d_scratch.upload(init_scratch, stream.stream);

                hcffn::PrefillHCFFNInvocation inv{};
                inv.row_capacity = cap_M;
                inv.live_rows = d_live.ptr;
                inv.hidden = H;
                inv.low_rank = R;
                inv.num_experts = E;
                inv.top_k = top_k;
                inv.routed_intermediate = Fr;
                inv.shared_intermediate = Fs;
                inv.has_previous_write = false;
                inv.trunk_out = d_trunk.ptr;
                inv.hc_norm_gain = d_hc_norm_gain.ptr;
                inv.hc_normalized_out = d_hc_norm_out.ptr;
                inv.hc_down = makeOp(hc_dn.desc, R, 4 * H);
                inv.hc_raw_down_out = d_hc_raw_down.ptr;
                inv.hc_activated_down_out = d_hc_act_down.ptr;
                inv.hc_up = makeOp(hc_up.desc, 4 * H, R);
                inv.hc_read_logits_out = d_hc_read_logits.ptr;
                inv.hc_mixed_out = d_hc_mixed.ptr;
                inv.ffn_norm_gain = d_ffn_norm_gain.ptr;
                inv.ffn_normalized_out = d_ffn_norm_out.ptr;
                inv.router_weights.encoding = rt_enc;
                inv.router_weights.n = E;
                inv.router_weights.k = H;
                if (rt_enc == hcffn::WeightEncoding::FP16) inv.router_weights.floating_weights = d_rt_f16.ptr;
                else if (rt_enc == hcffn::WeightEncoding::FP32) inv.router_weights.floating_weights = d_rt_f32.ptr;
                else if (rt_enc == hcffn::WeightEncoding::BF16) inv.router_weights.floating_weights = d_rt_bf16.ptr;
                else inv.router_weights.quantised = rt_q8.desc;
                inv.routing_indices_out = d_routing_idx.ptr;
                inv.routing_weights_out = d_routing_wt.ptr;
                inv.shared_gate = makeOp(sh_g.desc, Fs, H);
                inv.shared_up = makeOp(sh_u.desc, Fs, H);
                inv.shared_down = makeOp(sh_d.desc, H, Fs);
                inv.shared_gate_inp = d_sh_gate_inp.ptr;
                inv.shared_output = d_shared_out.ptr;
                inv.direct_gate_descs = d_g.ptr;
                inv.direct_up_descs = d_u.ptr;
                inv.direct_down_descs = d_d.ptr;
                inv.routed_gate_up_codebook_mask = q4_1_mask;
                inv.routed_down_codebook_mask = q4_1_mask;
                inv.route_partials = d_route_partials.ptr;
                inv.routed_out = d_routed_out.ptr;
                inv.combined_out = d_combined_out.ptr;
                inv.scratch = d_scratch.ptr;
                inv.scratch_bytes = scratch_bytes;

                hcffn::PrefillHCFFNAdmission adm{};
                EXPECT_EQ(hcffn::prepareROCmRetainedPrefillHCFFN(inv, kTestDeviceOrdinal, adm), hipSuccess) << tag;
                EXPECT_EQ(hcffn::launchROCmRetainedPrefillHCFFN(adm, stream.stream), hipSuccess) << tag;
                verifyGuardIntact(d_scratch, scratch_bytes, tag);

                auto full_idx = d_routing_idx.download(stream.stream);
                auto full_wt = d_routing_wt.download(stream.stream);
                auto full_comb = d_combined_out.download(stream.stream);
                return {
                    std::vector<float>(full_idx.begin(), full_idx.begin() + static_cast<std::ptrdiff_t>(live_m) * top_k),
                    std::vector<float>(full_wt.begin(), full_wt.begin() + static_cast<std::ptrdiff_t>(live_m) * top_k),
                    std::vector<float>(full_comb.begin(), full_comb.begin() + static_cast<std::ptrdiff_t>(live_m) * H),
                };
            };

            const std::vector<std::pair<const char *, hcffn::WeightEncoding>> rt_encs = {
                {"FP16", hcffn::WeightEncoding::FP16},
                {"FP32", hcffn::WeightEncoding::FP32},
                {"BF16", hcffn::WeightEncoding::BF16},
                {"Q8_0", hcffn::WeightEncoding::NativeQuantised},
            };
            for (const auto &[rt_label, rt_enc] : rt_encs)
            {
                // Exact witnessed shape (M=512, m=128) vs non-overrunning (M=256, m=128) (both ShortChunk=false, router_sk=7!):
                const auto r512 = runRouterCase(rt_enc, 512, 128, rt_label);
                const auto r256 = runRouterCase(rt_enc, 256, 128, rt_label);
                EXPECT_EQ(std::memcmp(r512.idx.data(), r256.idx.data(), r512.idx.size() * sizeof(float)), 0)
                    << "HCFFN Router " << rt_label << " (M=512, m=128) routing_indices differed from (M=256, m=128)";
                EXPECT_EQ(std::memcmp(r512.wt.data(), r256.wt.data(), r512.wt.size() * sizeof(float)), 0)
                    << "HCFFN Router " << rt_label << " (M=512, m=128) routing_weights differed from (M=256, m=128)";
                EXPECT_EQ(std::memcmp(r512.comb.data(), r256.comb.data(), r512.comb.size() * sizeof(float)), 0)
                    << "HCFFN Router " << rt_label << " (M=512, m=128) combined_out differed from (M=256, m=128)";
                // Also verify ShortChunk=true path (M=128, m=128, q8_short=true for Q8_0!) zero guard corruption:
                (void)runRouterCase(rt_enc, 128, 128, rt_label);
            }
        }
    });
}

// =============================================================================
// Wave 4 Replay Regression:
//   1. Track 8 Layer-1 Fused ROCmRetainedPrefillPLE: 16-tuple n-gram dedup vs
//      un-deduped execution bit-exactness across Q8_0 fast + Q4_0 general shards,
//      live_rows < row_capacity padding trim, and scratch guard integrity.
//   2. Track 31B Terminal-Layer Continuation Lightcone (terminal_row_only):
//      QSA Pre + QSA Post on LongChunk (M=192) and ShortChunk partial (M=128, live=83)
//      across Q8_0 and Q6_K, proving 100% bit-exact KV/indexer caches on ALL rows
//      and 100% bit-exact Q/fa_gate/qsa_query/Wo on the terminal row.
//   3. Track 8 QSA 4-Token Pre-Pooled W_{k,idx} linear commutation with non-zero
//      lead and tail remainders.
// =============================================================================
TEST(ROCmRetainedPrefillCodebookReplay, Wave4PLEPrepoolAndTerminalLightconeBitExactReplay)
{
    if (!ensureROCmDevice0Ready()) GTEST_SKIP() << "No ROCm device 0 available";
    const DeviceId device = DeviceId::rocm(kTestDeviceOrdinal);
    auto worker = GPUDeviceContextPool::instance().retainAMDContext(kTestDeviceOrdinal);
    worker->submitAndWait([&] {
        ASSERT_EQ(hipSetDevice(kTestDeviceOrdinal), hipSuccess);
        ScopedHipStream stream;

        constexpr std::size_t kGuardBytes = 4096u;
        auto verifyGuardIntact = [&](DeviceBuf<std::uint8_t> &buf, std::size_t scratch_bytes, const std::string &tag) {
            auto host = buf.download(stream.stream);
            for (std::size_t i = 0; i < kGuardBytes; ++i)
            {
                if (host[scratch_bytes + i] != 0xa5u)
                {
                    ADD_FAILURE() << tag << " scratch guard corrupted at +" << i;
                    break;
                }
            }
        };

        auto makeQsaOp = [](const DeviceNativeQuantisedMatrixDesc &desc, int n, int k) {
            qsa::MatrixOperand op{};
            op.encoding = qsa::WeightEncoding::NativeQuantised;
            op.quantised = desc;
            op.n = n;
            op.k = k;
            return op;
        };

        // --- 1. ROCmRetainedPrefillPLE: 16-tuple dedup & partial-bucket bit-exact replay ---
        {
            struct PLECase { const char *label; const char *fmt; int cap_M; int live_m; int key_bpp; int val_bpp; bool expect_gen; };
            const std::vector<PLECase> ple_cases = {
                {"PLE_Q8_ShortPartial83", "Q8_0", 128, 83, 4, 4, false},
                {"PLE_Q8_Long192", "Q8_0", 192, 192, 4, 4, false},
                {"PLE_Q4_0_GeneralShortPartial83", "Q4_0", 128, 83, 4, 4, true},
            };
            constexpr int H = 512;
            for (const auto &pc : ple_cases)
            {
                const uint32_t seed = static_cast<uint32_t>(std::hash<std::string>{}(pc.label) & 0xFFFFFFu);
                auto w_key = prepareMatrix(pc.fmt, 4 * H, H, seed + 1, device, std::string(pc.label) + ".wk");
                auto w_val = prepareMatrix(pc.fmt, H, H, seed + 2, device, std::string(pc.label) + ".wv");

                // Build n-gram tuples with ~50% exact duplicates (same 16-tuple => identical embedding row!)
                const int unique_pool = 37;
                auto pool_emb = makeDeterministicFloats(static_cast<std::size_t>(unique_pool) * H, seed + 3, 0.2f);
                std::vector<std::int64_t> h_ngrams(static_cast<std::size_t>(pc.cap_M) * 16u, 0);
                std::vector<float> h_emb(static_cast<std::size_t>(pc.cap_M) * H, 0.0f);
                for (int r = 0; r < pc.cap_M; ++r)
                {
                    const int uid = (r * 7 + (r % 5)) % unique_pool;
                    for (int g = 0; g < 16; ++g)
                        h_ngrams[static_cast<std::size_t>(r) * 16u + g] = static_cast<std::int64_t>(uid * 100 + g);
                    std::memcpy(&h_emb[static_cast<std::size_t>(r) * H], &pool_emb[static_cast<std::size_t>(uid) * H], H * sizeof(float));
                }
                const auto h_kn_gain = makeDeterministicFloats(4 * H, seed + 4, 0.5f);
                const auto h_qn_gain = makeDeterministicFloats(4 * H, seed + 5, 0.5f);
                const auto h_cn_gain = makeDeterministicFloats(4 * H, seed + 6, 0.5f);
                const auto h_conv_w = makeDeterministicFloats(4u * H * 4u, seed + 7, 0.25f);
                const auto h_prior = makeDeterministicFloats(9u * 4u * H, seed + 8, 0.15f);
                const auto h_trunk_init = makeDeterministicFloats(static_cast<std::size_t>(pc.cap_M) * 4u * H, seed + 9, 0.2f);

                DeviceBuf<std::int32_t> d_live(1);
                d_live.upload(std::vector<std::int32_t>{pc.live_m}, stream.stream);
                DeviceBuf<std::int64_t> d_ngrams(h_ngrams.size());
                d_ngrams.upload(h_ngrams, stream.stream);
                DeviceBuf<float> d_emb(h_emb.size());
                d_emb.upload(h_emb, stream.stream);
                DeviceBuf<float> d_kn(h_kn_gain.size()), d_qn(h_qn_gain.size()), d_cn(h_cn_gain.size());
                DeviceBuf<float> d_cw(h_conv_w.size()), d_prior(h_prior.size());
                d_kn.upload(h_kn_gain, stream.stream);
                d_qn.upload(h_qn_gain, stream.stream);
                d_cn.upload(h_cn_gain, stream.stream);
                d_cw.upload(h_conv_w, stream.stream);
                d_prior.upload(h_prior, stream.stream);

                const std::size_t scratch_bytes = qsa::retainedROCmPrefillPLEScratchBytes(pc.cap_M, H);
                auto runPLE = [&](bool use_dedup) -> std::pair<std::vector<float>, std::vector<float>> {
                    DeviceBuf<float> d_key(static_cast<std::size_t>(pc.cap_M) * 4u * H);
                    DeviceBuf<float> d_val(static_cast<std::size_t>(pc.cap_M) * H);
                    DeviceBuf<float> d_gated(static_cast<std::size_t>(pc.cap_M) * 4u * H);
                    DeviceBuf<float> d_norm(static_cast<std::size_t>(pc.cap_M) * 4u * H);
                    DeviceBuf<float> d_trunk(h_trunk_init.size());
                    d_trunk.upload(h_trunk_init, stream.stream);
                    DeviceBuf<std::uint8_t> d_scratch(scratch_bytes + kGuardBytes);
                    std::vector<std::uint8_t> init_s(scratch_bytes + kGuardBytes, 0xa5u);
                    std::memset(init_s.data(), 0, scratch_bytes);
                    d_scratch.upload(init_s, stream.stream);

                    qsa::PrefillPLEInvocation inv{};
                    inv.row_capacity = pc.cap_M;
                    inv.live_rows = d_live.ptr;
                    inv.hidden = H;
                    inv.eps = 1e-6f;
                    inv.ngram_ids = use_dedup ? d_ngrams.ptr : nullptr;
                    inv.embedding = d_emb.ptr;
                    inv.w_key = makeQsaOp(w_key.desc, 4 * H, H);
                    inv.w_value = makeQsaOp(w_val.desc, H, H);
                    inv.key_bpp = pc.key_bpp;
                    inv.value_bpp = pc.val_bpp;
                    inv.key_norm_gain = d_kn.ptr;
                    inv.query_norm_gain = d_qn.ptr;
                    inv.conv_norm_gain = d_cn.ptr;
                    inv.conv_weights = d_cw.ptr;
                    inv.prior_conv_history = d_prior.ptr;
                    inv.key_buf = d_key.ptr;
                    inv.value_buf = d_val.ptr;
                    inv.gated_buf = d_gated.ptr;
                    inv.normalized_out = d_norm.ptr;
                    inv.trunk_in_out = d_trunk.ptr;
                    inv.scratch = d_scratch.ptr;
                    inv.scratch_bytes = scratch_bytes;

                    qsa::PrefillPLEAdmission adm{};
                    EXPECT_EQ(qsa::prepareROCmRetainedPrefillPLE(inv, kTestDeviceOrdinal, adm), hipSuccess) << pc.label;
                    EXPECT_EQ(adm.general_codebooks, pc.expect_gen) << pc.label;
                    EXPECT_EQ(qsa::launchROCmRetainedPrefillPLE(adm, stream.stream), hipSuccess) << pc.label;
                    verifyGuardIntact(d_scratch, scratch_bytes, std::string(pc.label) + (use_dedup ? "_dedup" : "_full"));
                    return {d_norm.download(stream.stream), d_trunk.download(stream.stream)};
                };

                const auto [norm_full, trunk_full] = runPLE(false);
                const auto [norm_dedup, trunk_dedup] = runPLE(true);
                const std::size_t live_elems = static_cast<std::size_t>(pc.live_m) * 4u * H;
                EXPECT_EQ(std::memcmp(norm_full.data(), norm_dedup.data(), live_elems * sizeof(float)), 0)
                    << pc.label << " PLE dedup normalized_out differed from un-deduped replay";
                EXPECT_EQ(std::memcmp(trunk_full.data(), trunk_dedup.data(), live_elems * sizeof(float)), 0)
                    << pc.label << " PLE dedup trunk_in_out differed from un-deduped replay";
                if (pc.live_m < pc.cap_M)
                {
                    const std::size_t tail_elems = static_cast<std::size_t>(pc.cap_M - pc.live_m) * 4u * H;
                    EXPECT_EQ(std::memcmp(trunk_dedup.data() + live_elems, h_trunk_init.data() + live_elems, tail_elems * sizeof(float)), 0)
                        << pc.label << " PLE modified padded trunk rows >= live_rows";
                }
            }
        }

        // --- 2. Track 31B QSA Pre + Post terminal_row_only bit-exactness vs full-row ---
        {
            struct LightconeCase { const char *label; const char *fmt; int cap_M; int live_m; };
            const std::vector<LightconeCase> lc_cases = {
                {"QSA_Lightcone_Q8_Long192", "Q8_0", 192, 192},
                {"QSA_Lightcone_Q8_ShortPartial83", "Q8_0", 128, 83},
                {"QSA_Lightcone_Q6K_Long192", "Q6_K", 192, 192},
                {"QSA_Lightcone_Q6K_ShortPartial83", "Q6_K", 128, 83},
            };
            constexpr int H = 512, R = 128, nq = 2, nkv = 2, kHeadDim = 256, kCap = 384;
            const int n_q_gate = nq * 2 * kHeadDim;
            const int n_kv = nkv * kHeadDim;
            const int feat_dim = nq * kHeadDim;

            for (const auto &lc : lc_cases)
            {
                const uint32_t seed = static_cast<uint32_t>(std::hash<std::string>{}(lc.label) & 0xFFFFFFu);
                auto hc_dn = prepareMatrix("Q8_0", R, 4 * H, seed + 1, device, std::string(lc.label) + ".hcdn");
                auto hc_up = prepareMatrix("Q8_0", 4 * H, R, seed + 2, device, std::string(lc.label) + ".hcup");
                auto wq = prepareMatrix(lc.fmt, n_q_gate, H, seed + 3, device, std::string(lc.label) + ".wq");
                auto wk = prepareMatrix(lc.fmt, n_kv, H, seed + 4, device, std::string(lc.label) + ".wk");
                auto wv = prepareMatrix(lc.fmt, n_kv, H, seed + 5, device, std::string(lc.label) + ".wv");
                auto wo = prepareMatrix(lc.fmt, H, feat_dim, seed + 6, device, std::string(lc.label) + ".wo");

                DeviceBuf<float> d_trunk(static_cast<std::size_t>(lc.cap_M) * 4u * H);
                DeviceBuf<float> d_norm_gain(4 * H), d_norm_out(static_cast<std::size_t>(lc.cap_M) * 4u * H);
                DeviceBuf<float> d_raw_dn(static_cast<std::size_t>(lc.cap_M) * R), d_act_dn(static_cast<std::size_t>(lc.cap_M) * R);
                DeviceBuf<float> d_read_logits(static_cast<std::size_t>(lc.cap_M) * 4u * H);
                DeviceBuf<float> d_mixed(static_cast<std::size_t>(lc.cap_M) * H);
                DeviceBuf<uint16_t> d_qsa_key(128u * H), d_qsa_qry(512u * H);
                DeviceBuf<float> d_q_gamma(kHeadDim), d_k_gamma(kHeadDim);
                DeviceBuf<int32_t> d_live(1);
                d_trunk.upload(makeDeterministicFloats(d_trunk.count, seed + 11, 0.15f), stream.stream);
                d_norm_gain.upload(makeDeterministicFloats(4 * H, seed + 12, 0.5f), stream.stream);
                d_qsa_key.upload(floatToFp16Bits(makeDeterministicFloats(d_qsa_key.count, seed + 13, 0.05f)), stream.stream);
                d_qsa_qry.upload(floatToFp16Bits(makeDeterministicFloats(d_qsa_qry.count, seed + 14, 0.05f)), stream.stream);
                d_q_gamma.upload(makeDeterministicFloats(kHeadDim, seed + 15, 0.5f), stream.stream);
                d_k_gamma.upload(makeDeterministicFloats(kHeadDim, seed + 16, 0.5f), stream.stream);
                d_live.upload(std::vector<int32_t>{lc.live_m}, stream.stream);

                const std::size_t pre_scratch = qsa::retainedROCmPrefillQSAPreScratchBytes(lc.cap_M, H, R);
                struct PreOut { std::vector<float> Q, fa_gate, key_out, qry_out; std::vector<uint16_t> kv_k, kv_v; int head, cached; };
                auto runPre = [&](bool term_only) -> PreOut {
                    DeviceBuf<float> d_Q(static_cast<std::size_t>(lc.cap_M) * feat_dim);
                    DeviceBuf<float> d_fg(static_cast<std::size_t>(lc.cap_M) * feat_dim);
                    DeviceBuf<float> d_ko(static_cast<std::size_t>(lc.cap_M) * 128u);
                    DeviceBuf<float> d_qo(static_cast<std::size_t>(lc.cap_M) * 512u);
                    DeviceBuf<uint16_t> d_kv_k(static_cast<std::size_t>(kCap) * n_kv);
                    DeviceBuf<uint16_t> d_kv_v(static_cast<std::size_t>(kCap) * n_kv);
                    d_kv_k.upload(std::vector<uint16_t>(d_kv_k.count, 0xa5a5u), stream.stream);
                    d_kv_v.upload(std::vector<uint16_t>(d_kv_v.count, 0xa5a5u), stream.stream);
                    DeviceBuf<int> d_head(1), d_cached(1);
                    d_head.upload(std::vector<int>{35}, stream.stream);
                    d_cached.upload(std::vector<int>{35}, stream.stream);
                    DeviceBuf<qwen4exp::QwenSparseReplay> d_replay(1);
                    DeviceBuf<attention::AttentionDeviceParams> d_rparams(lc.cap_M);
                    DeviceBuf<std::uint8_t> d_scratch(pre_scratch + kGuardBytes);
                    std::vector<std::uint8_t> init_s(pre_scratch + kGuardBytes, 0xa5u);
                    std::memset(init_s.data(), 0, pre_scratch);
                    d_scratch.upload(init_s, stream.stream);

                    qsa::PrefillQSAPreInvocation inv{};
                    inv.row_capacity = lc.cap_M;
                    inv.live_rows = d_live.ptr;
                    inv.hidden = H;
                    inv.low_rank = R;
                    inv.has_previous_write = false;
                    inv.trunk_out = d_trunk.ptr;
                    inv.norm_gain = d_norm_gain.ptr;
                    inv.normalized_out = d_norm_out.ptr;
                    inv.hc_down = makeQsaOp(hc_dn.desc, R, 4 * H);
                    inv.raw_down_out = d_raw_dn.ptr;
                    inv.activated_down_out = d_act_dn.ptr;
                    inv.hc_up = makeQsaOp(hc_up.desc, 4 * H, R);
                    inv.read_logits_out = d_read_logits.ptr;
                    inv.mixed_out = d_mixed.ptr;
                    inv.wq = makeQsaOp(wq.desc, n_q_gate, H);
                    inv.wk = makeQsaOp(wk.desc, n_kv, H);
                    inv.wv = makeQsaOp(wv.desc, n_kv, H);
                    inv.qsa_key.encoding = qsa::WeightEncoding::FP16;
                    inv.qsa_key.floating_weights = d_qsa_key.ptr;
                    inv.qsa_key.n = 128; inv.qsa_key.k = H;
                    inv.qsa_query.encoding = qsa::WeightEncoding::FP16;
                    inv.qsa_query.floating_weights = d_qsa_qry.ptr;
                    inv.qsa_query.n = 512; inv.qsa_query.k = H;
                    inv.Q = d_Q.ptr; inv.fa_gate = d_fg.ptr;
                    inv.direct_fp16_kv_only = true;
                    inv.terminal_row_only = term_only;
                    inv.qsa_key_out = d_ko.ptr; inv.qsa_query_out = d_qo.ptr;
                    inv.q_norm_gamma = d_q_gamma.ptr; inv.k_norm_gamma = d_k_gamma.ptr;
                    inv.local_q_heads = nq; inv.local_kv_heads = nkv;
                    inv.rotary_dim = 64; inv.rope_neg_log_theta = -std::log(10000.0f);
                    inv.first_position = 35;
                    inv.d_ring_head = d_head.ptr; inv.d_cached_tokens = d_cached.ptr;
                    inv.kv_token_capacity = kCap;
                    inv.kv_keys_data = d_kv_k.ptr; inv.kv_values_data = d_kv_v.ptr;
                    inv.kv_token_stride_bytes = static_cast<std::size_t>(n_kv) * sizeof(uint16_t);
                    inv.kv_head_stride_bytes = static_cast<std::size_t>(kHeadDim) * sizeof(uint16_t);
                    inv.replay_out = d_replay.ptr; inv.row_params_out = d_rparams.ptr;
                    inv.scratch = d_scratch.ptr; inv.scratch_bytes = pre_scratch;

                    qsa::PrefillQSAPreAdmission adm{};
                    EXPECT_EQ(qsa::prepareROCmRetainedPrefillQSAPre(inv, kTestDeviceOrdinal, adm), hipSuccess) << lc.label;
                    EXPECT_EQ(qsa::launchROCmRetainedPrefillQSAPre(adm, stream.stream), hipSuccess) << lc.label;
                    verifyGuardIntact(d_scratch, pre_scratch, std::string(lc.label) + (term_only ? "_pre_term" : "_pre_full"));
                    return {d_Q.download(stream.stream), d_fg.download(stream.stream),
                            d_ko.download(stream.stream), d_qo.download(stream.stream),
                            d_kv_k.download(stream.stream), d_kv_v.download(stream.stream),
                            d_head.download(stream.stream)[0], d_cached.download(stream.stream)[0]};
                };

                const auto full_pre = runPre(false);
                const auto term_pre = runPre(true);
                EXPECT_EQ(full_pre.head, term_pre.head) << lc.label;
                EXPECT_EQ(full_pre.cached, term_pre.cached) << lc.label;
                EXPECT_EQ(std::memcmp(full_pre.kv_k.data(), term_pre.kv_k.data(), full_pre.kv_k.size() * sizeof(uint16_t)), 0) << lc.label << " KV K differed";
                EXPECT_EQ(std::memcmp(full_pre.kv_v.data(), term_pre.kv_v.data(), full_pre.kv_v.size() * sizeof(uint16_t)), 0) << lc.label << " KV V differed";
                EXPECT_EQ(std::memcmp(full_pre.key_out.data(), term_pre.key_out.data(), static_cast<std::size_t>(lc.live_m) * 128u * sizeof(float)), 0) << lc.label << " qsa_key_out differed";
                const std::size_t last = static_cast<std::size_t>(lc.live_m - 1);
                EXPECT_EQ(std::memcmp(&full_pre.Q[last * feat_dim], &term_pre.Q[last * feat_dim], feat_dim * sizeof(float)), 0) << lc.label << " terminal Q differed";
                EXPECT_EQ(std::memcmp(&full_pre.fa_gate[last * feat_dim], &term_pre.fa_gate[last * feat_dim], feat_dim * sizeof(float)), 0) << lc.label << " terminal fa_gate differed";
                EXPECT_EQ(std::memcmp(&full_pre.qry_out[last * 512u], &term_pre.qry_out[last * 512u], 512u * sizeof(float)), 0) << lc.label << " terminal qsa_query_out differed";

                // Verify QSAPost terminal_row_only row 0 == full-row row (live_m - 1) bit-for-bit!
                const auto h_attn = makeDeterministicFloats(static_cast<std::size_t>(lc.cap_M) * feat_dim, seed + 21, 0.25f);
                const auto h_fg = makeDeterministicFloats(static_cast<std::size_t>(lc.cap_M) * feat_dim, seed + 22, 0.5f);
                const std::size_t post_scratch = qsa::retainedROCmPrefillQSAPostScratchBytes(lc.cap_M, H, feat_dim);
                auto runPost = [&](bool term_only) -> std::vector<float> {
                    DeviceBuf<float> d_attn(h_attn.size()), d_fg(h_fg.size()), d_wo(static_cast<std::size_t>(lc.cap_M) * H);
                    d_attn.upload(h_attn, stream.stream);
                    d_fg.upload(h_fg, stream.stream);
                    DeviceBuf<std::uint8_t> d_scratch(post_scratch + kGuardBytes);
                    std::vector<std::uint8_t> init_s(post_scratch + kGuardBytes, 0xa5u);
                    std::memset(init_s.data(), 0, post_scratch);
                    d_scratch.upload(init_s, stream.stream);

                    qsa::PrefillQSAPostInvocation inv{};
                    inv.row_capacity = lc.cap_M;
                    inv.live_rows = d_live.ptr;
                    inv.hidden = H;
                    inv.feature_dim = feat_dim;
                    inv.attn_in_out = d_attn.ptr;
                    inv.fa_gate = d_fg.ptr;
                    inv.wo = makeQsaOp(wo.desc, H, feat_dim);
                    inv.wo_out = d_wo.ptr;
                    inv.terminal_row_only = term_only;
                    inv.scratch = d_scratch.ptr;
                    inv.scratch_bytes = post_scratch;

                    qsa::PrefillQSAPostAdmission adm{};
                    EXPECT_EQ(qsa::prepareROCmRetainedPrefillQSAPost(inv, kTestDeviceOrdinal, adm), hipSuccess) << lc.label;
                    EXPECT_EQ(qsa::launchROCmRetainedPrefillQSAPost(adm, stream.stream), hipSuccess) << lc.label;
                    verifyGuardIntact(d_scratch, post_scratch, std::string(lc.label) + (term_only ? "_post_term" : "_post_full"));
                    return d_wo.download(stream.stream);
                };
                const auto full_post = runPost(false);
                const auto term_post = runPost(true);
                EXPECT_EQ(std::memcmp(&full_post[last * H], &term_post[0], static_cast<std::size_t>(H) * sizeof(float)), 0)
                    << lc.label << " QSAPost terminal_row_only row 0 differed from full-row terminal row";
            }
        }
    });
}

// =============================================================================
// Wave 4 Replay Regression (Milestone 1 Gate-Closer):
//   1. phaseQ8Gemm64x64PackedGateUp narrow-tail packing (Fs=160 [nFull=2, nTail=32]
//      and Fs=32 [nFull=0, nTail=32]) vs ShardGen oracle + 0-ULP back-to-back replay
//      + partial-bucket (cap=512, live=192) == (cap=192, live=192) bit-exactness.
//   2. Sched2 CU-balanced heavy-CU slot-2 ShGU absorption across both packed Q8_0
//      (ShardQ45a, Q4_K/Q5_K) and Q6_K shared experts + Hot32 IQ4_XS (ShardIQb).
//   3. phase4aRouterGemmFP16Dot2Impl<XIsFP16> peeled unroll-2 ping-pong for BOTH
//      hc_mixed_internal_fp16=true and hc_mixed_internal_fp16=false.
// =============================================================================
TEST(ROCmRetainedPrefillCodebookReplay, Wave4HCFFNPackedShGUAndPipelinedRouterReplay)
{
    if (!ensureROCmDevice0Ready()) GTEST_SKIP() << "No ROCm device 0 available";
    enablePerfStatsForTest();
    const DeviceId device = DeviceId::rocm(kTestDeviceOrdinal);
    auto worker = GPUDeviceContextPool::instance().retainAMDContext(kTestDeviceOrdinal);
    worker->submitAndWait([&] {
        ASSERT_EQ(hipSetDevice(kTestDeviceOrdinal), hipSuccess);
        ScopedHipStream stream;

        constexpr std::size_t kGuardBytes = 64u * 1024u;
        auto verifyGuardIntact = [&](DeviceBuf<std::uint8_t> &buf, std::size_t scratch_bytes, const std::string &tag) {
            std::vector<std::uint8_t> guard(kGuardBytes, 0u);
            ASSERT_EQ(hipMemcpyAsync(guard.data(), buf.ptr + scratch_bytes, kGuardBytes,
                                     hipMemcpyDeviceToHost, stream.stream),
                      hipSuccess);
            ASSERT_EQ(hipStreamSynchronize(stream.stream), hipSuccess);
            for (std::size_t i = 0; i < kGuardBytes; ++i)
            {
                if (guard[i] != 0xa5u)
                {
                    ADD_FAILURE() << tag << " scratch guard corrupted at +" << i;
                    break;
                }
            }
        };

        struct PackedCase
        {
            const char *label;
            const char *sh_gu_fmt;
            const char *r_gu_fmt;
            const char *r_dn_fmt;
            hcffn::PrefillHCFFNCodebookShard expected_shard;
            int Fs;
            bool mixed_fp16;
        };
        const std::vector<PackedCase> cases = {
            {"Q45a_PackedFs160_MixedFP16", "Q8_0", "Q4_K", "Q5_K", hcffn::PrefillHCFFNCodebookShard::ShardQ45a, 160, true},
            {"Q45a_PackedFs160_MixedFP32", "Q8_0", "Q4_K", "Q5_K", hcffn::PrefillHCFFNCodebookShard::ShardQ45a, 160, false},
            {"Q45a_PackedFs32_MixedFP16", "Q8_0", "Q4_K", "Q5_K", hcffn::PrefillHCFFNCodebookShard::ShardQ45a, 32, true},
            {"IQb_Q6KShFs160_Hot32_MixedFP16", "Q6_K", "IQ4_XS", "Q5_0", hcffn::PrefillHCFFNCodebookShard::ShardIQb, 160, true},
        };

        constexpr int H = 512, R = 128, E = 512, top_k = 4, Fr = 64, kPool = 4;
        for (const auto &c : cases)
        {
            const uint32_t seed = 37000u + static_cast<uint32_t>(std::hash<std::string>{}(c.label) & 0xFFFFu);
            auto hc_dn = prepareMatrix("Q8_0", R, 4 * H, seed + 1, device, std::string(c.label) + ".hcdn");
            auto hc_up = prepareMatrix("Q8_0", 4 * H, R, seed + 2, device, std::string(c.label) + ".hcup");
            auto sh_g = prepareMatrix(c.sh_gu_fmt, c.Fs, H, seed + 3, device, std::string(c.label) + ".shg");
            auto sh_u = prepareMatrix(c.sh_gu_fmt, c.Fs, H, seed + 4, device, std::string(c.label) + ".shu");
            auto sh_d = prepareMatrix("Q8_0", H, c.Fs, seed + 5, device, std::string(c.label) + ".shd");

            std::vector<PreparedMatrix> rg_pool, ru_pool, rd_pool;
            std::uint64_t gu_mask = 0, dn_mask = 0;
            for (int p = 0; p < kPool; ++p)
            {
                rg_pool.push_back(prepareMatrix(c.r_gu_fmt, Fr, H, seed + 10 + p * 3, device,
                                                std::string(c.label) + ".rg" + std::to_string(p)));
                ru_pool.push_back(prepareMatrix(c.r_gu_fmt, Fr, H, seed + 11 + p * 3, device,
                                                std::string(c.label) + ".ru" + std::to_string(p)));
                rd_pool.push_back(prepareMatrix(c.r_dn_fmt, H, Fr, seed + 12 + p * 3, device,
                                                std::string(c.label) + ".rd" + std::to_string(p)));
                gu_mask |= (std::uint64_t{1} << rg_pool.back().desc.codebook_id);
                dn_mask |= (std::uint64_t{1} << rd_pool.back().desc.codebook_id);
            }
            std::vector<DeviceNativeQuantisedMatrixDesc> h_g(E), h_u(E), h_d(E);
            for (int e = 0; e < E; ++e)
            {
                h_g[e] = rg_pool[e % kPool].desc;
                h_u[e] = ru_pool[e % kPool].desc;
                h_d[e] = rd_pool[e % kPool].desc;
            }
            DeviceBuf<DeviceNativeQuantisedMatrixDesc> d_g(E), d_u(E), d_d(E);
            d_g.upload(h_g, stream.stream);
            d_u.upload(h_u, stream.stream);
            d_d.upload(h_d, stream.stream);

            const auto h_trunk_512 = makeDeterministicFloats(512u * 4u * H, seed + 50, 0.05f);
            const auto h_rt_f16 = floatToFp16Bits(makeDeterministicFloats(static_cast<std::size_t>(E) * H, seed + 51, 0.2f));
            const auto h_sh_gate = makeDeterministicFloats(H, seed + 52, 0.1f);
            DeviceBuf<float> d_hc_norm_gain(4 * H), d_ffn_norm_gain(H), d_sh_gate_inp(H);
            DeviceBuf<uint16_t> d_rt_f16(h_rt_f16.size());
            d_hc_norm_gain.upload(std::vector<float>(4 * H, 1.0f), stream.stream);
            d_ffn_norm_gain.upload(std::vector<float>(H, 0.25f), stream.stream);
            d_sh_gate_inp.upload(h_sh_gate, stream.stream);
            d_rt_f16.upload(h_rt_f16, stream.stream);

            auto makeOp = [](const DeviceNativeQuantisedMatrixDesc &desc, int n, int k) {
                hcffn::MatrixOperand op{};
                op.encoding = hcffn::WeightEncoding::NativeQuantised;
                op.quantised = desc;
                op.n = n;
                op.k = k;
                return op;
            };

            struct RunRes
            {
                std::vector<float> idx, wt, sh, comb;
            };
            auto runOne = [&](int cap_M, int live_m, bool force_oracle, bool check_replay) -> RunRes {
                std::vector<float> h_trunk(static_cast<std::size_t>(cap_M) * 4u * H, 0.0f);
                std::memcpy(h_trunk.data(), h_trunk_512.data(), static_cast<std::size_t>(live_m) * 4u * H * sizeof(float));

                DeviceBuf<float> d_trunk(h_trunk.size());
                DeviceBuf<float> d_hc_norm_out(static_cast<std::size_t>(cap_M) * 4u * H);
                DeviceBuf<float> d_hc_raw_dn(static_cast<std::size_t>(cap_M) * R);
                DeviceBuf<float> d_hc_act_dn(static_cast<std::size_t>(cap_M) * R);
                DeviceBuf<float> d_hc_read_logits(static_cast<std::size_t>(cap_M) * 4u * H);
                DeviceBuf<float> d_hc_mixed(static_cast<std::size_t>(cap_M) * (H + 32));
                DeviceBuf<float> d_ffn_norm_out(static_cast<std::size_t>(cap_M) * H);
                DeviceBuf<float> d_rt_idx(static_cast<std::size_t>(cap_M) * top_k);
                DeviceBuf<float> d_rt_wt(static_cast<std::size_t>(cap_M) * top_k);
                DeviceBuf<float> d_sh_out(static_cast<std::size_t>(cap_M) * H);
                DeviceBuf<float> d_route_p(static_cast<std::size_t>(cap_M) * top_k * H);
                DeviceBuf<float> d_routed(static_cast<std::size_t>(cap_M) * H);
                DeviceBuf<float> d_comb(static_cast<std::size_t>(cap_M) * H);
                DeviceBuf<int32_t> d_live(1);

                d_trunk.upload(h_trunk, stream.stream);
                d_live.upload(std::vector<int32_t>{live_m}, stream.stream);

                const std::size_t scratch_bytes = hcffn::retainedROCmPrefillHCFFNScratchBytes(cap_M, H, R, E, top_k, Fr, c.Fs);
                DeviceBuf<std::uint8_t> d_scratch(scratch_bytes + kGuardBytes);
                std::vector<std::uint8_t> init_s(scratch_bytes + kGuardBytes, 0xa5u);
                std::memset(init_s.data(), 0, scratch_bytes);
                d_scratch.upload(init_s, stream.stream);

                hcffn::PrefillHCFFNInvocation inv{};
                inv.row_capacity = cap_M;
                inv.live_rows = d_live.ptr;
                inv.hidden = H;
                inv.low_rank = R;
                inv.num_experts = E;
                inv.top_k = top_k;
                inv.routed_intermediate = Fr;
                inv.shared_intermediate = c.Fs;
                inv.hc_mixed_internal_fp16 = c.mixed_fp16;
                inv.has_previous_write = false;
                inv.trunk_out = d_trunk.ptr;
                inv.hc_norm_gain = d_hc_norm_gain.ptr;
                inv.hc_normalized_out = d_hc_norm_out.ptr;
                inv.hc_down = makeOp(hc_dn.desc, R, 4 * H);
                inv.hc_raw_down_out = d_hc_raw_dn.ptr;
                inv.hc_activated_down_out = d_hc_act_dn.ptr;
                inv.hc_up = makeOp(hc_up.desc, 4 * H, R);
                inv.hc_read_logits_out = d_hc_read_logits.ptr;
                inv.hc_mixed_out = d_hc_mixed.ptr;
                inv.ffn_norm_gain = d_ffn_norm_gain.ptr;
                inv.ffn_normalized_out = d_ffn_norm_out.ptr;
                inv.router_weights.encoding = hcffn::WeightEncoding::FP16;
                inv.router_weights.floating_weights = d_rt_f16.ptr;
                inv.router_weights.n = E;
                inv.router_weights.k = H;
                inv.routing_indices_out = d_rt_idx.ptr;
                inv.routing_weights_out = d_rt_wt.ptr;
                inv.shared_gate = makeOp(sh_g.desc, c.Fs, H);
                inv.shared_up = makeOp(sh_u.desc, c.Fs, H);
                inv.shared_down = makeOp(sh_d.desc, H, c.Fs);
                inv.shared_gate_inp = d_sh_gate_inp.ptr;
                inv.shared_output = d_sh_out.ptr;
                inv.direct_gate_descs = d_g.ptr;
                inv.direct_up_descs = d_u.ptr;
                inv.direct_down_descs = d_d.ptr;
                inv.routed_gate_up_codebook_mask = force_oracle ? ((std::uint64_t{1} << 0) | (std::uint64_t{1} << 17)) : gu_mask;
                inv.routed_down_codebook_mask = dn_mask;
                inv.route_partials = d_route_p.ptr;
                inv.routed_out = d_routed.ptr;
                inv.combined_out = d_comb.ptr;
                inv.scratch = d_scratch.ptr;
                inv.scratch_bytes = scratch_bytes;

                const double compat_before = sumPerfCounter("forward_graph", "rocm_prefill_hcffn_compat_codebook_dispatches");
                hcffn::PrefillHCFFNAdmission adm{};
                EXPECT_EQ(hcffn::prepareROCmRetainedPrefillHCFFN(inv, kTestDeviceOrdinal, adm), hipSuccess) << c.label;
                if (force_oracle)
                {
                    EXPECT_EQ(adm.shard, hcffn::PrefillHCFFNCodebookShard::GeneralCompat) << c.label;
                    EXPECT_TRUE(adm.general_codebooks) << c.label;
                    EXPECT_DOUBLE_EQ(sumPerfCounter("forward_graph", "rocm_prefill_hcffn_compat_codebook_dispatches"),
                                     compat_before + 1.0) << c.label;
                }
                else
                {
                    EXPECT_EQ(adm.shard, c.expected_shard) << c.label;
                    EXPECT_FALSE(adm.general_codebooks) << c.label;
                    EXPECT_DOUBLE_EQ(sumPerfCounter("forward_graph", "rocm_prefill_hcffn_compat_codebook_dispatches"),
                                     compat_before) << c.label;
                }

                d_sh_out.zero(stream.stream);
                d_comb.zero(stream.stream);
                EXPECT_EQ(hcffn::launchROCmRetainedPrefillHCFFN(adm, stream.stream), hipSuccess) << c.label;
                verifyGuardIntact(d_scratch, scratch_bytes, std::string(c.label) + (force_oracle ? "_oracle" : "_fast"));

                auto idx1 = d_rt_idx.download(stream.stream);
                auto wt1 = d_rt_wt.download(stream.stream);
                auto sh1 = d_sh_out.download(stream.stream);
                auto comb1 = d_comb.download(stream.stream);

                if (check_replay)
                {
                    d_sh_out.zero(stream.stream);
                    d_comb.zero(stream.stream);
                    EXPECT_EQ(hcffn::launchROCmRetainedPrefillHCFFN(adm, stream.stream), hipSuccess) << c.label;
                    auto comb2 = d_comb.download(stream.stream);
                    auto sh2 = d_sh_out.download(stream.stream);
                    EXPECT_EQ(std::memcmp(sh1.data(), sh2.data(), static_cast<std::size_t>(live_m) * H * sizeof(float)), 0)
                        << c.label << " shared_output failed 0-ULP replay";
                    EXPECT_EQ(std::memcmp(comb1.data(), comb2.data(), static_cast<std::size_t>(live_m) * H * sizeof(float)), 0)
                        << c.label << " combined_out failed 0-ULP replay";
                }

                return {
                    std::vector<float>(idx1.begin(), idx1.begin() + static_cast<std::ptrdiff_t>(live_m) * top_k),
                    std::vector<float>(wt1.begin(), wt1.begin() + static_cast<std::ptrdiff_t>(live_m) * top_k),
                    std::vector<float>(sh1.begin(), sh1.begin() + static_cast<std::ptrdiff_t>(live_m) * H),
                    std::vector<float>(comb1.begin(), comb1.begin() + static_cast<std::ptrdiff_t>(live_m) * H),
                };
            };

            // Full 512-row LongChunk (triggers Sched2 CU-balanced mapping + PackedShGU + pipelined FP16 Router!)
            const auto fast512 = runOne(512, 512, false, true);
            const auto oracle512 = runOne(512, 512, true, false);

            // Router indices & weights must be 0-ULP bit-exact vs ShardGen (identical FP16 Dot2 K-order!)
            EXPECT_EQ(std::memcmp(fast512.idx.data(), oracle512.idx.data(), fast512.idx.size() * sizeof(float)), 0)
                << c.label << " routing_indices differed from ShardGen oracle";
            EXPECT_EQ(std::memcmp(fast512.wt.data(), oracle512.wt.data(), fast512.wt.size() * sizeof(float)), 0)
                << c.label << " routing_weights differed from ShardGen oracle";

            const ParityStats sh_st = computeParity(fast512.sh, oracle512.sh);
            EXPECT_TRUE(sh_st.all_finite) << c.label << " shared_output non-finite";
            EXPECT_GT(sh_st.ref_l2, 1e-4) << c.label << " shared_output degenerate";
            EXPECT_GT(sh_st.cos_sim, 0.99999) << c.label << " shared_output cos=" << sh_st.cos_sim << " rel_l2=" << sh_st.rel_l2;
            EXPECT_LT(sh_st.rel_l2, 2e-3) << c.label << " shared_output rel_l2=" << sh_st.rel_l2;

            const ParityStats comb_st = computeParity(fast512.comb, oracle512.comb);
            EXPECT_TRUE(comb_st.all_finite) << c.label << " combined_out non-finite";
            EXPECT_GT(comb_st.ref_l2, 1e-4) << c.label << " combined_out degenerate";
            EXPECT_GT(comb_st.cos_sim, 0.99999) << c.label << " combined_out cos=" << comb_st.cos_sim << " rel_l2=" << comb_st.rel_l2;
            EXPECT_LT(comb_st.rel_l2, 2e-3) << c.label << " combined_out rel_l2=" << comb_st.rel_l2;

            // Partial-bucket bit-exactness: (cap=512, live=192) == (cap=192, live=192)
            const auto part512 = runOne(512, 192, false, false);
            const auto exact192 = runOne(192, 192, false, false);
            EXPECT_EQ(std::memcmp(part512.idx.data(), exact192.idx.data(), part512.idx.size() * sizeof(float)), 0)
                << c.label << " partial-bucket routing_indices differed";
            EXPECT_EQ(std::memcmp(part512.sh.data(), exact192.sh.data(), part512.sh.size() * sizeof(float)), 0)
                << c.label << " partial-bucket shared_output differed";
            EXPECT_EQ(std::memcmp(part512.comb.data(), exact192.comb.data(), part512.comb.size() * sizeof(float)), 0)
                << c.label << " partial-bucket combined_out differed";
        }
    });
}

// =============================================================================
// Focused Replay Regression: DualOut<26> (Q2_0 Down, Fr=160, bpr=5) 0-ULP
// Exactness Across Cold SLC (cnt<=16), Hot L2 (cnt>16), ShortChunk, and
// Multi-Pass (n_512=2, num_tiles_16>=360) Regimes.
//
// Proves that GFX9 DualOut<26> (16B-aligned route_partials) uses exact IEEE-754
// mul+add (never fmaf) and is 100% bit-for-bit identical (0-ULP, memcmp == 0)
// to 1Col<26> (+8B-offset route_partials, identical pre-Down phases) on every
// FP16 route_partial and FP32 combined_out element, and matches ShardGen oracle
// across ShardIQc (IQ2_S/Q2_0), ShardIQ2 (IQ2_XXS/Q2_0), and ShardHomA2 (Q2_0/Q2_0).
// =============================================================================
TEST(ROCmRetainedPrefillCodebookReplay, HCFFNDualOutQ2_0ZeroULPBitExactVs1ColAndShardGen)
{
    if (!ensureROCmDevice0Ready()) GTEST_SKIP() << "No ROCm device 0 available";
    enablePerfStatsForTest();
    const DeviceId device = DeviceId::rocm(kTestDeviceOrdinal);
    auto worker = GPUDeviceContextPool::instance().retainAMDContext(kTestDeviceOrdinal);
    worker->submitAndWait([&] {
        ASSERT_EQ(hipSetDevice(kTestDeviceOrdinal), hipSuccess);
        ScopedHipStream stream;

        constexpr std::size_t kGuardBytes = 64u * 1024u;
        auto verifyGuardIntact = [&](DeviceBuf<std::uint8_t> &buf, std::size_t scratch_bytes, const std::string &tag) {
            std::vector<std::uint8_t> guard(kGuardBytes, 0u);
            ASSERT_EQ(hipMemcpyAsync(guard.data(), buf.ptr + scratch_bytes, kGuardBytes,
                                     hipMemcpyDeviceToHost, stream.stream),
                      hipSuccess);
            ASSERT_EQ(hipStreamSynchronize(stream.stream), hipSuccess);
            for (std::size_t i = 0; i < kGuardBytes; ++i)
            {
                if (guard[i] != 0xa5u)
                {
                    ADD_FAILURE() << tag << " scratch guard corrupted at +" << i;
                    break;
                }
            }
        };

        struct DualQ2Case
        {
            const char *label;
            const char *sh_gu_fmt;
            const char *sh_dn_fmt;
            const char *r_gu_fmt;
            hcffn::PrefillHCFFNCodebookShard expected_shard;
            int H;
            int E;
            int top_k;
            int cap_M;
            int live_m;
            bool check_partial_bucket;
        };
        const std::vector<DualQ2Case> cases = {
            // ShortChunk=true, cold SLC (cnt<=16), partial bucket (live=14 < cap=64)
            {"IQc_ShortCold_Q20", "Q6_K", "Q8_0", "IQ2_S", hcffn::PrefillHCFFNCodebookShard::ShardIQc, 512, 16, 4, 64, 14, false},
            {"IQ2_ShortCold_Q20", "Q6_K", "Q6_K", "IQ2_XXS", hcffn::PrefillHCFFNCodebookShard::ShardIQ2, 512, 16, 4, 64, 14, false},
            {"HomA2_ShortCold_Q20", "Q8_0", "Q8_0", "Q2_0", hcffn::PrefillHCFFNCodebookShard::ShardHomA2, 512, 16, 4, 64, 14, false},
            // LongChunk=false, hot L2 (cnt>16, avg 64 rows/expert, multi-tile frow loop)
            {"IQc_LongHotL2_Q20", "Q6_K", "Q8_0", "IQ2_S", hcffn::PrefillHCFFNCodebookShard::ShardIQc, 512, 16, 4, 256, 256, false},
            {"IQ2_LongHotL2_Q20", "Q6_K", "Q6_K", "IQ2_XXS", hcffn::PrefillHCFFNCodebookShard::ShardIQ2, 512, 16, 4, 256, 256, false},
            {"HomA2_LongHotL2_Q20", "Q8_0", "Q8_0", "Q2_0", hcffn::PrefillHCFFNCodebookShard::ShardHomA2, 512, 16, 4, 256, 256, false},
            // LongChunk=false, multi-pass DualOut (H=1024 => n_512=2, E=512 => num_tiles_16>=360, cross-512-col prefetch)
            {"IQc_MultiPass2_Q20", "Q6_K", "Q8_0", "IQ2_S", hcffn::PrefillHCFFNCodebookShard::ShardIQc, 1024, 512, 4, 512, 512, true},
            {"HomA2_MultiPass2_Q20", "Q8_0", "Q8_0", "Q2_0", hcffn::PrefillHCFFNCodebookShard::ShardHomA2, 1024, 512, 4, 512, 512, true},
            // Exact QFN production geometry (H=2560 => n_512=5, E=512, top_k=10):
            //   ShortChunk hits n_col_chunks==5 fast path; LongChunk hits passes_per_wi==5 full-width multi-pass!
            {"IQc_QFN2560_Short5Chunk_Q20", "Q6_K", "Q8_0", "IQ2_S", hcffn::PrefillHCFFNCodebookShard::ShardIQc, 2560, 512, 10, 64, 48, false},
            {"IQc_QFN2560_Long5Pass_Q20", "Q6_K", "Q8_0", "IQ2_S", hcffn::PrefillHCFFNCodebookShard::ShardIQc, 2560, 512, 10, 512, 512, false},
        };

        constexpr int R = 128, Fr = 160, Fs = 160, kPool = 4;
        for (const auto &c : cases)
        {
            const int top_k = c.top_k;
            const uint32_t seed = 51000u + static_cast<uint32_t>(std::hash<std::string>{}(c.label) & 0xFFFFu);
            auto hc_dn = prepareMatrix("Q8_0", R, 4 * c.H, seed + 1, device, std::string(c.label) + ".hcdn");
            auto hc_up = prepareMatrix("Q8_0", 4 * c.H, R, seed + 2, device, std::string(c.label) + ".hcup");
            auto sh_g = prepareMatrix(c.sh_gu_fmt, Fs, c.H, seed + 3, device, std::string(c.label) + ".shg");
            auto sh_u = prepareMatrix(c.sh_gu_fmt, Fs, c.H, seed + 4, device, std::string(c.label) + ".shu");
            auto sh_d = prepareMatrix(c.sh_dn_fmt, c.H, Fs, seed + 5, device, std::string(c.label) + ".shd");

            std::vector<PreparedMatrix> rg_pool, ru_pool, rd_pool;
            std::uint64_t gu_mask = 0, dn_mask = 0;
            for (int p = 0; p < kPool; ++p)
            {
                rg_pool.push_back(prepareMatrix(c.r_gu_fmt, Fr, c.H, seed + 10 + p * 3, device,
                                                std::string(c.label) + ".rg" + std::to_string(p)));
                ru_pool.push_back(prepareMatrix(c.r_gu_fmt, Fr, c.H, seed + 11 + p * 3, device,
                                                std::string(c.label) + ".ru" + std::to_string(p)));
                rd_pool.push_back(prepareMatrix("Q2_0", c.H, Fr, seed + 12 + p * 3, device,
                                                std::string(c.label) + ".rd" + std::to_string(p)));
                gu_mask |= (std::uint64_t{1} << rg_pool.back().desc.codebook_id);
                dn_mask |= (std::uint64_t{1} << rd_pool.back().desc.codebook_id);
            }
            std::vector<DeviceNativeQuantisedMatrixDesc> h_g(c.E), h_u(c.E), h_d(c.E);
            for (int e = 0; e < c.E; ++e)
            {
                h_g[e] = rg_pool[e % kPool].desc;
                h_u[e] = ru_pool[e % kPool].desc;
                h_d[e] = rd_pool[e % kPool].desc;
            }
            DeviceBuf<DeviceNativeQuantisedMatrixDesc> d_g(c.E), d_u(c.E), d_d(c.E);
            d_g.upload(h_g, stream.stream);
            d_u.upload(h_u, stream.stream);
            d_d.upload(h_d, stream.stream);

            const auto h_trunk_all = makeDeterministicFloats(static_cast<std::size_t>(c.cap_M) * 4u * c.H, seed + 50, 0.08f);
            const auto h_rt_f16 = floatToFp16Bits(makeDeterministicFloats(static_cast<std::size_t>(c.E) * c.H, seed + 51, 0.25f));
            const auto h_sh_gate = makeDeterministicFloats(c.H, seed + 52, 0.1f);
            DeviceBuf<float> d_hc_norm_gain(4 * c.H), d_ffn_norm_gain(c.H), d_sh_gate_inp(c.H);
            DeviceBuf<uint16_t> d_rt_f16(h_rt_f16.size());
            d_hc_norm_gain.upload(std::vector<float>(4 * c.H, 1.0f), stream.stream);
            d_ffn_norm_gain.upload(std::vector<float>(c.H, 0.3f), stream.stream);
            d_sh_gate_inp.upload(h_sh_gate, stream.stream);
            d_rt_f16.upload(h_rt_f16, stream.stream);

            auto makeOp = [](const DeviceNativeQuantisedMatrixDesc &desc, int n, int k) {
                hcffn::MatrixOperand op{};
                op.encoding = hcffn::WeightEncoding::NativeQuantised;
                op.quantised = desc;
                op.n = n;
                op.k = k;
                return op;
            };

            enum class Mode { DualOutFast, Force1ColOffset8B, ShardGenOracle };
            struct RunRes
            {
                std::vector<std::uint16_t> route_partials_fp16;
                std::vector<float> comb;
            };
            auto runOne = [&](int cap_M, int live_m, Mode mode, bool check_replay) -> RunRes {
                std::vector<float> h_trunk(static_cast<std::size_t>(cap_M) * 4u * c.H, 0.0f);
                std::memcpy(h_trunk.data(), h_trunk_all.data(), static_cast<std::size_t>(live_m) * 4u * c.H * sizeof(float));

                DeviceBuf<float> d_trunk(h_trunk.size());
                DeviceBuf<float> d_hc_norm_out(static_cast<std::size_t>(cap_M) * 4u * c.H);
                DeviceBuf<float> d_hc_raw_dn(static_cast<std::size_t>(cap_M) * R);
                DeviceBuf<float> d_hc_act_dn(static_cast<std::size_t>(cap_M) * R);
                DeviceBuf<float> d_hc_read_logits(static_cast<std::size_t>(cap_M) * 4u * c.H);
                DeviceBuf<float> d_hc_mixed(static_cast<std::size_t>(cap_M) * (c.H + 32));
                DeviceBuf<float> d_ffn_norm_out(static_cast<std::size_t>(cap_M) * c.H);
                DeviceBuf<float> d_rt_idx(static_cast<std::size_t>(cap_M) * top_k);
                DeviceBuf<float> d_rt_wt(static_cast<std::size_t>(cap_M) * top_k);
                DeviceBuf<float> d_sh_out(static_cast<std::size_t>(cap_M) * c.H);
                // +4 floats extra so +2 floats (+8 bytes, 8B-aligned but NOT 16B-aligned) cleanly selects 1Col<26>.
                DeviceBuf<float> d_route_p(static_cast<std::size_t>(cap_M) * top_k * c.H + 4u);
                DeviceBuf<float> d_routed(static_cast<std::size_t>(cap_M) * c.H);
                DeviceBuf<float> d_comb(static_cast<std::size_t>(cap_M) * c.H);
                DeviceBuf<int32_t> d_live(1);

                d_trunk.upload(h_trunk, stream.stream);
                d_live.upload(std::vector<int32_t>{live_m}, stream.stream);

                const std::size_t scratch_bytes = hcffn::retainedROCmPrefillHCFFNScratchBytes(cap_M, c.H, R, c.E, top_k, Fr, Fs);
                DeviceBuf<std::uint8_t> d_scratch(scratch_bytes + kGuardBytes);
                std::vector<std::uint8_t> init_s(scratch_bytes + kGuardBytes, 0xa5u);
                std::memset(init_s.data(), 0, scratch_bytes);
                d_scratch.upload(init_s, stream.stream);

                float *rp_ptr = (mode == Mode::Force1ColOffset8B) ? (d_route_p.ptr + 2) : d_route_p.ptr;
                if (mode == Mode::DualOutFast)
                    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(rp_ptr) & 15u, 0u) << c.label;
                else if (mode == Mode::Force1ColOffset8B)
                    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(rp_ptr) & 15u, 8u) << c.label;

                hcffn::PrefillHCFFNInvocation inv{};
                inv.row_capacity = cap_M;
                inv.live_rows = d_live.ptr;
                inv.hidden = c.H;
                inv.low_rank = R;
                inv.num_experts = c.E;
                inv.top_k = top_k;
                inv.routed_intermediate = Fr;
                inv.shared_intermediate = Fs;
                inv.hc_mixed_internal_fp16 = true;
                inv.route_partials_internal_fp16 = true;
                inv.has_previous_write = false;
                inv.trunk_out = d_trunk.ptr;
                inv.hc_norm_gain = d_hc_norm_gain.ptr;
                inv.hc_normalized_out = d_hc_norm_out.ptr;
                inv.hc_down = makeOp(hc_dn.desc, R, 4 * c.H);
                inv.hc_raw_down_out = d_hc_raw_dn.ptr;
                inv.hc_activated_down_out = d_hc_act_dn.ptr;
                inv.hc_up = makeOp(hc_up.desc, 4 * c.H, R);
                inv.hc_read_logits_out = d_hc_read_logits.ptr;
                inv.hc_mixed_out = d_hc_mixed.ptr;
                inv.ffn_norm_gain = d_ffn_norm_gain.ptr;
                inv.ffn_normalized_out = d_ffn_norm_out.ptr;
                inv.router_weights.encoding = hcffn::WeightEncoding::FP16;
                inv.router_weights.floating_weights = d_rt_f16.ptr;
                inv.router_weights.n = c.E;
                inv.router_weights.k = c.H;
                inv.routing_indices_out = d_rt_idx.ptr;
                inv.routing_weights_out = d_rt_wt.ptr;
                inv.shared_gate = makeOp(sh_g.desc, Fs, c.H);
                inv.shared_up = makeOp(sh_u.desc, Fs, c.H);
                inv.shared_down = makeOp(sh_d.desc, c.H, Fs);
                inv.shared_gate_inp = d_sh_gate_inp.ptr;
                inv.shared_output = d_sh_out.ptr;
                inv.direct_gate_descs = d_g.ptr;
                inv.direct_up_descs = d_u.ptr;
                inv.direct_down_descs = d_d.ptr;
                inv.routed_gate_up_codebook_mask = (mode == Mode::ShardGenOracle)
                    ? ((std::uint64_t{1} << 0) | (std::uint64_t{1} << 17)) : gu_mask;
                inv.routed_down_codebook_mask = dn_mask;
                inv.route_partials = rp_ptr;
                inv.routed_out = d_routed.ptr;
                inv.combined_out = d_comb.ptr;
                inv.scratch = d_scratch.ptr;
                inv.scratch_bytes = scratch_bytes;

                const double compat_before = sumPerfCounter("forward_graph", "rocm_prefill_hcffn_compat_codebook_dispatches");
                hcffn::PrefillHCFFNAdmission adm{};
                EXPECT_EQ(hcffn::prepareROCmRetainedPrefillHCFFN(inv, kTestDeviceOrdinal, adm), hipSuccess) << c.label;
                if (mode == Mode::ShardGenOracle)
                {
                    EXPECT_EQ(adm.shard, hcffn::PrefillHCFFNCodebookShard::GeneralCompat) << c.label;
                    EXPECT_TRUE(adm.general_codebooks) << c.label;
                    EXPECT_DOUBLE_EQ(sumPerfCounter("forward_graph", "rocm_prefill_hcffn_compat_codebook_dispatches"),
                                     compat_before + 1.0) << c.label;
                }
                else
                {
                    EXPECT_EQ(adm.shard, c.expected_shard) << c.label;
                    EXPECT_FALSE(adm.general_codebooks) << c.label;
                    EXPECT_DOUBLE_EQ(sumPerfCounter("forward_graph", "rocm_prefill_hcffn_compat_codebook_dispatches"),
                                     compat_before) << c.label;
                }

                d_route_p.zero(stream.stream);
                d_sh_out.zero(stream.stream);
                d_comb.zero(stream.stream);
                EXPECT_EQ(hcffn::launchROCmRetainedPrefillHCFFN(adm, stream.stream), hipSuccess) << c.label;
                verifyGuardIntact(d_scratch, scratch_bytes, std::string(c.label));

                const std::size_t rp_elems = static_cast<std::size_t>(live_m) * top_k * c.H;
                std::vector<std::uint16_t> rp1(rp_elems, 0u);
                EXPECT_EQ(hipMemcpyAsync(rp1.data(), rp_ptr, rp_elems * sizeof(std::uint16_t),
                                         hipMemcpyDeviceToHost, stream.stream),
                          hipSuccess);
                EXPECT_EQ(hipStreamSynchronize(stream.stream), hipSuccess);
                auto comb1 = d_comb.download(stream.stream);

                if (check_replay)
                {
                    d_route_p.zero(stream.stream);
                    d_sh_out.zero(stream.stream);
                    d_comb.zero(stream.stream);
                    EXPECT_EQ(hcffn::launchROCmRetainedPrefillHCFFN(adm, stream.stream), hipSuccess) << c.label;
                    std::vector<std::uint16_t> rp2(rp_elems, 0u);
                    EXPECT_EQ(hipMemcpyAsync(rp2.data(), rp_ptr, rp_elems * sizeof(std::uint16_t),
                                             hipMemcpyDeviceToHost, stream.stream),
                              hipSuccess);
                    EXPECT_EQ(hipStreamSynchronize(stream.stream), hipSuccess);
                    auto comb2 = d_comb.download(stream.stream);
                    EXPECT_EQ(std::memcmp(rp1.data(), rp2.data(), rp_elems * sizeof(std::uint16_t)), 0)
                        << c.label << " DualOut<26> route_partials failed 0-ULP replay";
                    EXPECT_EQ(std::memcmp(comb1.data(), comb2.data(), static_cast<std::size_t>(live_m) * c.H * sizeof(float)), 0)
                        << c.label << " DualOut<26> combined_out failed 0-ULP replay";
                }

                return {
                    std::move(rp1),
                    std::vector<float>(comb1.begin(), comb1.begin() + static_cast<std::ptrdiff_t>(live_m) * c.H),
                };
            };

            const auto dual_res = runOne(c.cap_M, c.live_m, Mode::DualOutFast, true);
            const auto col1_res = runOne(c.cap_M, c.live_m, Mode::Force1ColOffset8B, false);
            const auto oracle_res = runOne(c.cap_M, c.live_m, Mode::ShardGenOracle, false);

            // 1. Exact 0-ULP bit-for-bit identity: DualOut<26> == 1Col<26> on EVERY FP16 route_partial & FP32 combined_out!
            EXPECT_EQ(std::memcmp(dual_res.route_partials_fp16.data(), col1_res.route_partials_fp16.data(),
                                  dual_res.route_partials_fp16.size() * sizeof(std::uint16_t)), 0)
                << c.label << " DualOut<26> route_partials differed from 1Col<26> (must be 0-ULP bit-exact!)";
            EXPECT_EQ(std::memcmp(dual_res.comb.data(), col1_res.comb.data(),
                                  dual_res.comb.size() * sizeof(float)), 0)
                << c.label << " DualOut<26> combined_out differed from 1Col<26> (must be 0-ULP bit-exact!)";

            // 2. End-to-end parity vs GeneralCompat (ShardGen) oracle.
            const ParityStats st = computeParity(dual_res.comb, oracle_res.comb);
            EXPECT_TRUE(st.all_finite) << c.label << " combined_out non-finite";
            EXPECT_GT(st.ref_l2, 1e-4) << c.label << " combined_out degenerate";
            EXPECT_GT(st.cos_sim, 0.99999) << c.label << " cos=" << st.cos_sim << " rel_l2=" << st.rel_l2;
            EXPECT_LT(st.rel_l2, 2e-3) << c.label << " cos=" << st.cos_sim << " rel_l2=" << st.rel_l2;

            // 3. Partial-bucket bit-exactness across multi-pass DualOut<26>: (cap=512, live=192) == (cap=192, live=192).
            if (c.check_partial_bucket)
            {
                const auto part512 = runOne(512, 192, Mode::DualOutFast, false);
                const auto exact192 = runOne(192, 192, Mode::DualOutFast, false);
                EXPECT_EQ(std::memcmp(part512.route_partials_fp16.data(), exact192.route_partials_fp16.data(),
                                      part512.route_partials_fp16.size() * sizeof(std::uint16_t)), 0)
                    << c.label << " partial-bucket DualOut<26> route_partials differed";
                EXPECT_EQ(std::memcmp(part512.comb.data(), exact192.comb.data(),
                                      part512.comb.size() * sizeof(float)), 0)
                    << c.label << " partial-bucket DualOut<26> combined_out differed";
            }
        }
    });
}

/**
 * @test 0-ULP bit-exact grouped MTP verifier GDN replay across UD-IQ2_XS / UD-Q2_K_XL
 *       `(Q8_0, Q6_K, Q8_0)` and UD-IQ3_XXS `(Q6_K, Q6_K, Q6_K)` / `(Q8_0, Q8_0, Q6_K)`
 *       fast paths (`Compact8Fast`, `Compact16Fast`, and arbitrary-TP `Compact8/1024`) vs `ShardGen`.
 */
TEST(ROCmRetainedPrefillCodebookReplay, GroupedVerifierGDNUDCodebooksZeroULPReplay)
{
    if (!ensureROCmDevice0Ready()) GTEST_SKIP() << "No ROCm device 0 available";
    namespace vgdn = llaminar2::rocm::grouped_verifier_gdn;
    const DeviceId device = DeviceId::rocm(kTestDeviceOrdinal);
    auto worker = GPUDeviceContextPool::instance().retainAMDContext(kTestDeviceOrdinal);
    worker->submitAndWait([&] {
        ASSERT_EQ(hipSetDevice(kTestDeviceOrdinal), hipSuccess);
        ScopedHipStream stream;

        struct VerifierGDNCase
        {
            const char *label;
            const char *qkv;
            const char *z;
            const char *out;
            int cap_M;
            int live_m;
            int nk;
            int nv;
            bool ab_fp16;
            GPUPreparedWeightPoolLayout layout;
        };
        const std::vector<VerifierGDNCase> cases = {
            // UD-IQ2_XS / UD-Q2_K_XL (36L): (Q8_0, Q6_K, Q8_0) across Compact8Fast, Compact16Fast, arbitrary-TP
            {"VGDN_Q8Q6_Q8_C8F_FP16",  "Q8_0", "Q6_K", "Q8_0", 8,  5,  4, 12, true,  GPUPreparedWeightPoolLayout::SourceNative},
            {"VGDN_Q8Q6_Q8_C8F_FP32",  "Q8_0", "Q6_K", "Q8_0", 8,  5,  4, 12, false, GPUPreparedWeightPoolLayout::SourceNative},
            {"VGDN_Q8Q6_Q8_C8F_PBP",   "Q8_0", "Q6_K", "Q8_0", 8,  5,  4, 12, true,  GPUPreparedWeightPoolLayout::MigrationReusable},
            {"VGDN_Q8Q6_Q8_C16F_FP16", "Q8_0", "Q6_K", "Q8_0", 16, 11, 4, 12, true,  GPUPreparedWeightPoolLayout::SourceNative},
            {"VGDN_Q8Q6_Q8_C16F_FP32", "Q8_0", "Q6_K", "Q8_0", 16, 11, 4, 12, false, GPUPreparedWeightPoolLayout::SourceNative},
            {"VGDN_Q8Q6_Q8_ArbTP",     "Q8_0", "Q6_K", "Q8_0", 6,  4,  2, 6,  true,  GPUPreparedWeightPoolLayout::SourceNative},
            // UD-IQ3_XXS (35L): (Q6_K, Q6_K, Q6_K) Compact8Fast + Compact16Fast
            {"VGDN_Q6Q6_Q6_C8F_FP16",  "Q6_K", "Q6_K", "Q6_K", 8,  5,  4, 12, true,  GPUPreparedWeightPoolLayout::SourceNative},
            {"VGDN_Q6Q6_Q6_C16F_FP16", "Q6_K", "Q6_K", "Q6_K", 16, 11, 4, 12, true,  GPUPreparedWeightPoolLayout::SourceNative},
            // UD-IQ3_XXS (1L): (Q8_0, Q8_0, Q6_K) Compact8Fast + Compact16Fast
            {"VGDN_Q8Q8_Q6_C8F_FP16",  "Q8_0", "Q8_0", "Q6_K", 8,  5,  4, 12, true,  GPUPreparedWeightPoolLayout::SourceNative},
            {"VGDN_Q8Q8_Q6_C16F_FP16", "Q8_0", "Q8_0", "Q6_K", 16, 11, 4, 12, true,  GPUPreparedWeightPoolLayout::SourceNative},
        };

        constexpr int H = 2560;
        constexpr int R = 320;
        const auto hc_dn = prepareMatrix("Q8_0", R, 4 * H, 77001u, device, "vgdn.hcdn", GPUPreparedWeightPoolLayout::SourceNative);
        const auto hc_up = prepareMatrix("Q8_0", 4 * H, R, 77002u, device, "vgdn.hcup", GPUPreparedWeightPoolLayout::SourceNative);
        const auto zero_inj = prepareZeroQ4_0Matrix(4, 4 * H, device, "vgdn.zeroinj");

        for (const auto &c : cases)
        {
            const int N_z = c.nv * 128;
            const int N_qkv = (2 * c.nk + c.nv) * 128;
            const uint32_t sb = static_cast<uint32_t>(std::hash<std::string>{}(c.label) & 0xFFFFFFu);
            auto w_qkv = prepareMatrix(c.qkv, N_qkv, H, sb + 11u, device, std::string(c.label) + ".qkv", c.layout);
            auto w_z   = prepareMatrix(c.z,   N_z,   H, sb + 12u, device, std::string(c.label) + ".z",   c.layout);
            auto w_out = prepareMatrix(c.out, H,   N_z, sb + 13u, device, std::string(c.label) + ".out", c.layout);

            DeviceBuf<float> d_trunk(static_cast<std::size_t>(c.cap_M) * 4u * H);
            DeviceBuf<float> d_norm_gain(4u * H);
            DeviceBuf<float> d_norm_out(static_cast<std::size_t>(c.cap_M) * 4u * H);
            DeviceBuf<float> d_inj_out(static_cast<std::size_t>(c.cap_M) * 4u);
            DeviceBuf<float> d_raw_down(static_cast<std::size_t>(c.cap_M) * R);
            DeviceBuf<float> d_act_down(static_cast<std::size_t>(c.cap_M) * R);
            DeviceBuf<float> d_read_logits(static_cast<std::size_t>(c.cap_M) * 4u * H);
            DeviceBuf<float> d_mixed(static_cast<std::size_t>(c.cap_M) * H);
            DeviceBuf<float> d_qkv_out(static_cast<std::size_t>(c.cap_M) * N_qkv);
            DeviceBuf<float> d_z_out(static_cast<std::size_t>(c.cap_M) * N_z);
            DeviceBuf<float> d_a_out(static_cast<std::size_t>(c.cap_M) * c.nv);
            DeviceBuf<float> d_b_out(static_cast<std::size_t>(c.cap_M) * c.nv);
            DeviceBuf<float> d_conv_w(static_cast<std::size_t>(N_qkv) * 4u);
            DeviceBuf<float> d_conv_state(static_cast<std::size_t>(N_qkv) * 3u);
            const int conv_snap_stride = N_qkv * 3;
            DeviceBuf<float> d_conv_snap(static_cast<std::size_t>(c.cap_M) * conv_snap_stride);
            DeviceBuf<float> d_gdn_in(static_cast<std::size_t>(c.cap_M) * N_qkv);
            DeviceBuf<float> d_a_log(c.nv);
            DeviceBuf<float> d_dt_bias(c.nv);
            DeviceBuf<float> d_init_state(static_cast<std::size_t>(c.nv) * 128u * 128u);
            const llaminar2::gdn::GDNDenseCompactGeometry cgeom(c.nv, 128, 128, 1, c.cap_M);
            DeviceBuf<float> d_compact_storage(cgeom.bankFloats());
            DeviceBuf<float> d_attn_out(static_cast<std::size_t>(c.cap_M) * N_z);
            DeviceBuf<float> d_ssm_gamma(128u);
            DeviceBuf<float> d_attn_proj_out(static_cast<std::size_t>(c.cap_M) * H);
            DeviceBuf<std::int32_t> d_live_rows(1u);
            const std::size_t scratch_bytes = vgdn::groupedVerifierGDNScratchBytes(c.cap_M, H, R, c.nv);
            DeviceBuf<std::uint8_t> d_scratch(scratch_bytes);

            DeviceBuf<std::uint16_t> d_wa_h(static_cast<std::size_t>(c.nv) * H);
            DeviceBuf<std::uint16_t> d_wb_h(static_cast<std::size_t>(c.nv) * H);
            DeviceBuf<float> d_wa_f(static_cast<std::size_t>(c.nv) * H);
            DeviceBuf<float> d_wb_f(static_cast<std::size_t>(c.nv) * H);

            d_trunk.upload(makeDeterministicFloats(static_cast<std::size_t>(c.cap_M) * 4u * H, sb + 100u, 0.5f), stream.stream);
            d_norm_gain.upload(makeDeterministicFloats(4u * H, sb + 101u, 0.4f), stream.stream);
            d_conv_w.upload(makeDeterministicFloats(static_cast<std::size_t>(N_qkv) * 4u, sb + 102u, 0.15f), stream.stream);
            d_conv_state.upload(makeDeterministicFloats(static_cast<std::size_t>(N_qkv) * 3u, sb + 103u, 0.25f), stream.stream);
            d_init_state.upload(makeDeterministicFloats(static_cast<std::size_t>(c.nv) * 128u * 128u, sb + 104u, 0.05f), stream.stream);
            {
                std::vector<float> a_log(c.nv), dt_b(c.nv), gam(128u);
                for (int i = 0; i < c.nv; ++i) { a_log[i] = -0.3f - 0.02f * float(i); dt_b[i] = 0.04f * float(i - c.nv / 2); }
                for (int i = 0; i < 128; ++i) gam[i] = 0.85f + 0.002f * float(i);
                d_a_log.upload(a_log, stream.stream);
                d_dt_bias.upload(dt_b, stream.stream);
                d_ssm_gamma.upload(gam, stream.stream);
            }
            const auto wa_f = makeDeterministicFloats(static_cast<std::size_t>(c.nv) * H, sb + 105u, 0.1f);
            const auto wb_f = makeDeterministicFloats(static_cast<std::size_t>(c.nv) * H, sb + 106u, 0.1f);
            if (c.ab_fp16)
            {
                d_wa_h.upload(floatToFp16Bits(wa_f), stream.stream);
                d_wb_h.upload(floatToFp16Bits(wb_f), stream.stream);
            }
            else
            {
                d_wa_f.upload(wa_f, stream.stream);
                d_wb_f.upload(wb_f, stream.stream);
            }
            const std::vector<std::int32_t> h_live{c.live_m};
            d_live_rows.upload(h_live, stream.stream);

            auto makeQOp = [](const DeviceNativeQuantisedMatrixDesc &desc, int n, int k, int kp) {
                vgdn::VerifierMatrixOperand op{};
                op.encoding = vgdn::WeightEncoding::NativeQuantised;
                op.quantised = desc;
                op.n = n;
                op.k = k;
                op.k_partitions = kp;
                return op;
            };

            vgdn::GroupedVerifierGDNInvocation inv{};
            inv.row_capacity = c.cap_M;
            inv.live_rows = d_live_rows.ptr;
            inv.hc.has_previous_write = false;
            inv.hc.trunk_out = d_trunk.ptr;
            inv.hc.norm_gain = d_norm_gain.ptr;
            inv.hc.normalized_out = d_norm_out.ptr;
            inv.hc.hc_down = makeQOp(hc_dn.desc, R, 4 * H, 16);
            inv.hc.raw_down_out = d_raw_down.ptr;
            inv.hc.activated_down_out = d_act_down.ptr;
            inv.hc.hc_up = makeQOp(hc_up.desc, 4 * H, R, 1);
            inv.hc.read_logits_out = d_read_logits.ptr;
            inv.hc.mixed_out = d_mixed.ptr;
            inv.hc.hidden = H;
            inv.hc.low_rank = R;
            inv.hc.hc_eps = 1e-6f;
            inv.hc.optional_read_logits_omittable = true;

            inv.w_qkv = makeQOp(w_qkv.desc, N_qkv, H, 16);
            inv.w_z   = makeQOp(w_z.desc,   N_z,   H, 16);
            inv.w_a.encoding = c.ab_fp16 ? vgdn::WeightEncoding::FP16 : vgdn::WeightEncoding::FP32;
            inv.w_a.floating_weights = c.ab_fp16 ? static_cast<const void *>(d_wa_h.ptr) : static_cast<const void *>(d_wa_f.ptr);
            inv.w_a.n = c.nv; inv.w_a.k = H; inv.w_a.k_partitions = 1; inv.w_a.fp16_rne_activation = c.ab_fp16;
            inv.w_b.encoding = c.ab_fp16 ? vgdn::WeightEncoding::FP16 : vgdn::WeightEncoding::FP32;
            inv.w_b.floating_weights = c.ab_fp16 ? static_cast<const void *>(d_wb_h.ptr) : static_cast<const void *>(d_wb_f.ptr);
            inv.w_b.n = c.nv; inv.w_b.k = H; inv.w_b.k_partitions = 1; inv.w_b.fp16_rne_activation = c.ab_fp16;
            inv.qkv_out = d_qkv_out.ptr;
            inv.z_out = d_z_out.ptr;
            inv.a_out = d_a_out.ptr;
            inv.b_out = d_b_out.ptr;

            inv.conv_weight = d_conv_w.ptr;
            inv.conv_state = d_conv_state.ptr;
            inv.conv_snapshots = d_conv_snap.ptr;
            inv.conv_snapshot_stride = conv_snap_stride;
            inv.gdn_recurrence_in = d_gdn_in.ptr;

            inv.A_log = d_a_log.ptr;
            inv.dt_bias = d_dt_bias.ptr;
            inv.compact_transaction.geometry = cgeom;
            inv.compact_transaction.initial_state = d_init_state.ptr;
            inv.compact_transaction.storage = d_compact_storage.ptr;
            inv.compact_transaction.storage_floats = cgeom.bankFloats();
            inv.compact_transaction.generation = 1u;
            inv.attn_output = d_attn_out.ptr;
            inv.ssm_norm_gamma = d_ssm_gamma.ptr;
            inv.ssm_norm_eps = 1e-6f;
            inv.ssm_norm_subtract_one = true;
            inv.ssm_norm_activation = GatedNormActivation::Sigmoid;
            inv.n_k_heads = c.nk;
            inv.n_v_heads = c.nv;
            inv.global_v_offset = 0;
            inv.use_qk_l2norm = true;

            inv.w_out = makeQOp(w_out.desc, H, N_z, 16);
            inv.attn_proj_out = d_attn_proj_out.ptr;
            inv.scratch = d_scratch.ptr;
            inv.scratch_bytes = scratch_bytes;

            vgdn::GroupedVerifierGDNAdmission fast_adm{};
            ASSERT_EQ(vgdn::prepareROCmGroupedVerifierGDN(inv, kTestDeviceOrdinal, fast_adm), hipSuccess) << c.label;
            EXPECT_EQ(fast_adm.block_threads, 1024u) << c.label << " fell back to 256t ShardGen!";

            // Run twice for 0-ULP replay determinism.
            d_scratch.zero(stream.stream);
            d_compact_storage.zero(stream.stream);
            d_attn_proj_out.zero(stream.stream);
            ASSERT_EQ(vgdn::launchROCmGroupedVerifierGDN(fast_adm, stream.stream), hipSuccess) << c.label;
            const auto fast_out_1 = d_attn_proj_out.download(stream.stream);

            d_compact_storage.zero(stream.stream);
            d_attn_proj_out.zero(stream.stream);
            ASSERT_EQ(vgdn::launchROCmGroupedVerifierGDN(fast_adm, stream.stream), hipSuccess) << c.label;
            const auto fast_out_2 = d_attn_proj_out.download(stream.stream);
            const std::size_t live_elems = static_cast<std::size_t>(c.live_m) * H;
            EXPECT_EQ(std::memcmp(fast_out_1.data(), fast_out_2.data(), live_elems * sizeof(float)), 0)
                << c.label << " failed 0-ULP replay determinism";

            // Force ShardGen compat oracle via Q4_0 zero-weight injection (mathematically identical attn_proj_out).
            vgdn::GroupedVerifierGDNInvocation oracle_inv = inv;
            oracle_inv.hc.injection = makeQOp(zero_inj.desc, 4, 4 * H, 1);
            oracle_inv.hc.injection_out = d_inj_out.ptr;
            vgdn::GroupedVerifierGDNAdmission oracle_adm{};
            ASSERT_EQ(vgdn::prepareROCmGroupedVerifierGDN(oracle_inv, kTestDeviceOrdinal, oracle_adm), hipSuccess) << c.label;
            EXPECT_EQ(oracle_adm.block_threads, 256u) << c.label << " oracle did not select ShardGen";

            d_scratch.zero(stream.stream);
            d_compact_storage.zero(stream.stream);
            d_attn_proj_out.zero(stream.stream);
            ASSERT_EQ(vgdn::launchROCmGroupedVerifierGDN(oracle_adm, stream.stream), hipSuccess) << c.label;
            const auto oracle_out = d_attn_proj_out.download(stream.stream);

            const std::vector<float> fast_live(fast_out_1.begin(), fast_out_1.begin() + static_cast<std::ptrdiff_t>(live_elems));
            const std::vector<float> oracle_live(oracle_out.begin(), oracle_out.begin() + static_cast<std::ptrdiff_t>(live_elems));
            const ParityStats st = computeParity(fast_live, oracle_live);
            EXPECT_TRUE(st.all_finite) << c.label;
            EXPECT_GT(st.ref_l2, 1e-4) << c.label;
            EXPECT_EQ(std::memcmp(fast_live.data(), oracle_live.data(), live_elems * sizeof(float)), 0)
                << c.label << " differed from ShardGen oracle (max_abs=" << st.max_abs << " rel_l2=" << st.rel_l2 << ")";
        }
    });
}

TEST(ROCmRetainedPrefillCodebookReplay, ROCmDenseFAWithInputMixAndKVAppendReplay)
{
    if (!ensureROCmDevice0Ready()) GTEST_SKIP() << "No ROCm device 0 available";
    namespace vqsa = llaminar2::rocm::grouped_verifier_qsa;
    namespace vmix = llaminar2::rocm::grouped_verifier_mtp_input_mix;
    const DeviceId device = DeviceId::rocm(kTestDeviceOrdinal);
    auto worker = GPUDeviceContextPool::instance().retainAMDContext(kTestDeviceOrdinal);
    worker->submitAndWait([&] {
        ASSERT_EQ(hipSetDevice(kTestDeviceOrdinal), hipSuccess);
        int arch_major = 0;
        int cu_count = 0;
        int warp_size = 0;
        ASSERT_EQ(hipDeviceGetAttribute(&arch_major, hipDeviceAttributeComputeCapabilityMajor, kTestDeviceOrdinal), hipSuccess);
        ASSERT_EQ(hipDeviceGetAttribute(&cu_count, hipDeviceAttributeMultiprocessorCount, kTestDeviceOrdinal), hipSuccess);
        ASSERT_EQ(hipDeviceGetAttribute(&warp_size, hipDeviceAttributeWarpSize, kTestDeviceOrdinal), hipSuccess);
        const bool expect_fast_m1_60cu = (arch_major == 9 && cu_count == 60 && warp_size == 64);

        ScopedHipStream stream;

        constexpr int H = 2560;
        constexpr int R = 320;
        constexpr int kHeadDim = 256;
        constexpr int kCap = 64;

        const auto hc_dn = prepareMatrix("Q8_0", R, 4 * H, 88001u, device, "dfamix.hcdn", GPUPreparedWeightPoolLayout::SourceNative);
        const auto hc_up = prepareMatrix("Q8_0", 4 * H, R, 88002u, device, "dfamix.hcup", GPUPreparedWeightPoolLayout::SourceNative);
        const auto inj_q8 = prepareMatrix("Q8_0", 4, 4 * H, 88003u, device, "dfamix.inj", GPUPreparedWeightPoolLayout::SourceNative);
        const auto fc_q8 = prepareMatrix("Q8_0", H, 2 * H, 88004u, device, "dfamix.fcq8", GPUPreparedWeightPoolLayout::SourceNative);
        const auto fc_q6 = prepareMatrix("Q6_K", H, 2 * H, 88005u, device, "dfamix.fcq6", GPUPreparedWeightPoolLayout::SourceNative);

        struct DenseFACase
        {
            const char *label;
            int local_q_heads;
            int local_kv_heads;
            const char *qkv_fmt;
            bool fc_is_q8;
            int init_head;
            int init_cached;
        };
        const std::vector<DenseFACase> cases = {
            {"TP1_24Q_2KV_Q8_Ordinary",   24, 2, "Q8_0", true,  17, 17},
            {"TP2_12Q_1KV_Q8_Ordinary",   12, 1, "Q8_0", true,  19, 19},
            {"TP4_6Q_2KV_Q8_WrapSaturate", 6, 2, "Q8_0", true,  kCap - 1, kCap},
            {"TP4_6Q_2KV_Gen_Q6K_Q4K",     6, 2, "Q4_K", false, 5,  5},
        };

        auto makeQOp = [](const DeviceNativeQuantisedMatrixDesc &desc, int n, int k, int kp) {
            llaminar2::rocm::grouped_verifier::VerifierMatrixOperand op{};
            op.encoding = llaminar2::rocm::grouped_verifier::WeightEncoding::NativeQuantised;
            op.quantised = desc;
            op.n = n;
            op.k = k;
            op.k_partitions = kp;
            return op;
        };

        for (const auto &c : cases)
        {
            const uint32_t sb = static_cast<uint32_t>(std::hash<std::string>{}(c.label) & 0xFFFFFFu);
            const int n_q = c.local_q_heads * 2 * kHeadDim;
            const int n_kv = c.local_kv_heads * kHeadDim;
            const int feature_dim = c.local_q_heads * kHeadDim;
            const int qkv_kp = (std::string_view(c.qkv_fmt) == "Q8_0") ? 16 : 8;
            const int fc_kp = c.fc_is_q8 ? 16 : 8;

            auto wq = prepareMatrix(c.qkv_fmt, n_q, H, sb + 11u, device, std::string(c.label) + ".wq", GPUPreparedWeightPoolLayout::SourceNative);
            auto wk = prepareMatrix(c.qkv_fmt, n_kv, H, sb + 12u, device, std::string(c.label) + ".wk", GPUPreparedWeightPoolLayout::SourceNative);
            auto wv = prepareMatrix(c.qkv_fmt, n_kv, H, sb + 13u, device, std::string(c.label) + ".wv", GPUPreparedWeightPoolLayout::SourceNative);
            auto wo = prepareMatrix(c.qkv_fmt, H, feature_dim, sb + 14u, device, std::string(c.label) + ".wo", GPUPreparedWeightPoolLayout::SourceNative);

            DeviceBuf<float> d_hidden_in(4u * H);
            DeviceBuf<float> d_hidden_gamma(4u * H);
            DeviceBuf<float> d_emb_in(H);
            DeviceBuf<float> d_emb_gamma(H);
            DeviceBuf<float> d_hc_gamma(4u * H);
            DeviceBuf<float> d_q_gamma(kHeadDim);
            DeviceBuf<float> d_k_gamma(kHeadDim);
            DeviceBuf<std::int32_t> d_live(1u);
            DeviceBuf<std::int32_t> d_pos(1u);
            DeviceBuf<std::int32_t> d_head(1u);
            DeviceBuf<std::int32_t> d_cached(1u);

            d_hidden_in.upload(makeDeterministicFloats(4u * H, sb + 100u, 0.5f), stream.stream);
            d_hidden_gamma.upload(makeDeterministicFloats(4u * H, sb + 101u, 0.4f), stream.stream);
            d_emb_in.upload(makeDeterministicFloats(H, sb + 102u, 0.5f), stream.stream);
            d_emb_gamma.upload(makeDeterministicFloats(H, sb + 103u, 0.4f), stream.stream);
            d_hc_gamma.upload(makeDeterministicFloats(4u * H, sb + 104u, 0.4f), stream.stream);
            d_q_gamma.upload(makeDeterministicFloats(kHeadDim, sb + 105u, 0.5f), stream.stream);
            d_k_gamma.upload(makeDeterministicFloats(kHeadDim, sb + 106u, 0.5f), stream.stream);
            d_live.upload(std::vector<std::int32_t>{1}, stream.stream);
            d_pos.upload(std::vector<std::int32_t>{42}, stream.stream);

            // Reference outputs (unfused InputMix -> DenseFA Pre -> reference FP16 KV write).
            DeviceBuf<float> ref_nh(4u * H), ref_ne(H), ref_cc(8u * H), ref_proj(4u * H);
            DeviceBuf<float> ref_norm_out(4u * H), ref_inj(4u), ref_raw_dn(R), ref_act_dn(R), ref_logits(4u * H), ref_mixed(H);
            DeviceBuf<float> ref_q(feature_dim), ref_gate(feature_dim), ref_k(n_kv), ref_v(n_kv);

            const std::size_t mix_scratch_bytes = vmix::groupedVerifierMTPInputMixScratchBytes(1, H);
            const std::size_t pre_scratch_bytes = vqsa::groupedVerifierQSAPreScratchBytes(1, H, R);
            DeviceBuf<std::uint8_t> d_scratch(std::max(mix_scratch_bytes, pre_scratch_bytes));

            vmix::GroupedVerifierMTPInputMixInvocation mix_inv{};
            mix_inv.row_capacity = 1;
            mix_inv.live_rows = d_live.ptr;
            mix_inv.hidden = H;
            mix_inv.eps = 1e-6f;
            mix_inv.hidden_in = d_hidden_in.ptr;
            mix_inv.hidden_norm_gamma = d_hidden_gamma.ptr;
            mix_inv.norm_hidden_out = ref_nh.ptr;
            mix_inv.embedding_in = d_emb_in.ptr;
            mix_inv.embedding_norm_gamma = d_emb_gamma.ptr;
            mix_inv.norm_embedding_out = ref_ne.ptr;
            mix_inv.concat_out = ref_cc.ptr;
            mix_inv.projected_out = ref_proj.ptr;
            mix_inv.fc = makeQOp(c.fc_is_q8 ? fc_q8.desc : fc_q6.desc, H, 2 * H, fc_kp);
            mix_inv.scratch = d_scratch.ptr;
            mix_inv.scratch_bytes = d_scratch.count;
            vmix::GroupedVerifierMTPInputMixAdmission mix_adm{};
            ASSERT_EQ(vmix::prepareROCmGroupedVerifierMTPInputMix(mix_inv, kTestDeviceOrdinal, mix_adm), hipSuccess) << c.label;
            d_scratch.zero(stream.stream);
            ASSERT_EQ(vmix::launchROCmGroupedVerifierMTPInputMix(mix_adm, stream.stream), hipSuccess) << c.label;

            vqsa::GroupedVerifierQSAPreInvocation ref_pre{};
            ref_pre.row_capacity = 1;
            ref_pre.live_rows = d_live.ptr;
            ref_pre.has_qsa_indexer = false;
            ref_pre.has_dense_kv_append = false;
            ref_pre.has_mtp_input_mix = false;
            ref_pre.hc.has_previous_write = false;
            ref_pre.hc.trunk_out = ref_proj.ptr;
            ref_pre.hc.norm_gain = d_hc_gamma.ptr;
            ref_pre.hc.normalized_out = ref_norm_out.ptr;
            ref_pre.hc.injection = makeQOp(inj_q8.desc, 4, 4 * H, 16);
            ref_pre.hc.injection_out = ref_inj.ptr;
            ref_pre.hc.hc_down = makeQOp(hc_dn.desc, R, 4 * H, 16);
            ref_pre.hc.raw_down_out = ref_raw_dn.ptr;
            ref_pre.hc.activated_down_out = ref_act_dn.ptr;
            ref_pre.hc.hc_up = makeQOp(hc_up.desc, 4 * H, R, 1);
            ref_pre.hc.read_logits_out = ref_logits.ptr;
            ref_pre.hc.mixed_out = ref_mixed.ptr;
            ref_pre.hc.hidden = H;
            ref_pre.hc.low_rank = R;
            ref_pre.hc.hc_eps = 1e-6f;
            ref_pre.hc.optional_read_logits_omittable = true;
            ref_pre.wq = makeQOp(wq.desc, n_q, H, qkv_kp);
            ref_pre.wk = makeQOp(wk.desc, n_kv, H, qkv_kp);
            ref_pre.wv = makeQOp(wv.desc, n_kv, H, qkv_kp);
            ref_pre.Q_out = ref_q.ptr;
            ref_pre.fa_gate_out = ref_gate.ptr;
            ref_pre.K_out = ref_k.ptr;
            ref_pre.V_out = ref_v.ptr;
            ref_pre.q_norm_gamma = d_q_gamma.ptr;
            ref_pre.k_norm_gamma = d_k_gamma.ptr;
            ref_pre.qk_norm_eps = 1e-6f;
            ref_pre.local_q_heads = c.local_q_heads;
            ref_pre.local_kv_heads = c.local_kv_heads;
            ref_pre.rotary_dim = 64;
            ref_pre.rope_neg_log_theta = -std::log(1000000.0f);
            ref_pre.skip_k_rope = false;
            ref_pre.position_ids_device = d_pos.ptr;
            ref_pre.scratch = d_scratch.ptr;
            ref_pre.scratch_bytes = d_scratch.count;
            vqsa::GroupedVerifierQSAPreAdmission ref_pre_adm{};
            ASSERT_EQ(vqsa::prepareROCmGroupedVerifierQSAPre(ref_pre, kTestDeviceOrdinal, ref_pre_adm), hipSuccess) << c.label;
            d_scratch.zero(stream.stream);
            ASSERT_EQ(vqsa::launchROCmGroupedVerifierQSAPre(ref_pre_adm, stream.stream), hipSuccess) << c.label;

            const auto h_ref_nh = ref_nh.download(stream.stream);
            const auto h_ref_ne = ref_ne.download(stream.stream);
            const auto h_ref_cc = ref_cc.download(stream.stream);
            const auto h_ref_proj = ref_proj.download(stream.stream);
            const auto h_ref_inj = ref_inj.download(stream.stream);
            const auto h_ref_q = ref_q.download(stream.stream);
            const auto h_ref_gate = ref_gate.download(stream.stream);
            const auto h_ref_k = ref_k.download(stream.stream);
            const auto h_ref_v = ref_v.download(stream.stream);

            // Fused InputMix + DenseFA Pre + inline FP16 KV append.
            DeviceBuf<float> f_nh(4u * H), f_ne(H), f_cc(8u * H), f_proj(4u * H);
            DeviceBuf<float> f_norm_out(4u * H), f_inj(4u), f_raw_dn(R), f_act_dn(R), f_logits(4u * H), f_mixed(H);
            DeviceBuf<float> f_q(feature_dim), f_gate(feature_dim), f_k(n_kv), f_v(n_kv);
            DeviceBuf<std::uint16_t> d_kv_k(static_cast<std::size_t>(kCap) * static_cast<std::size_t>(n_kv));
            DeviceBuf<std::uint16_t> d_kv_v(static_cast<std::size_t>(kCap) * static_cast<std::size_t>(n_kv));

            vqsa::GroupedVerifierQSAPreInvocation f_pre = ref_pre;
            f_pre.has_mtp_input_mix = true;
            f_pre.mtp_mix.eps = 1e-6f;
            f_pre.mtp_mix.hidden_in = d_hidden_in.ptr;
            f_pre.mtp_mix.hidden_norm_gamma = d_hidden_gamma.ptr;
            f_pre.mtp_mix.norm_hidden_out = f_nh.ptr;
            f_pre.mtp_mix.embedding_in = d_emb_in.ptr;
            f_pre.mtp_mix.embedding_norm_gamma = d_emb_gamma.ptr;
            f_pre.mtp_mix.norm_embedding_out = f_ne.ptr;
            f_pre.mtp_mix.concat_out = f_cc.ptr;
            f_pre.mtp_mix.projected_out = f_proj.ptr;
            f_pre.mtp_mix.fc = mix_inv.fc;
            f_pre.hc.trunk_out = f_proj.ptr;
            f_pre.hc.normalized_out = f_norm_out.ptr;
            f_pre.hc.injection_out = f_inj.ptr;
            f_pre.hc.raw_down_out = f_raw_dn.ptr;
            f_pre.hc.activated_down_out = f_act_dn.ptr;
            f_pre.hc.read_logits_out = f_logits.ptr;
            f_pre.hc.mixed_out = f_mixed.ptr;
            f_pre.Q_out = f_q.ptr;
            f_pre.fa_gate_out = f_gate.ptr;
            f_pre.K_out = f_k.ptr;
            f_pre.V_out = f_v.ptr;
            f_pre.has_dense_kv_append = true;
            f_pre.d_ring_head = d_head.ptr;
            f_pre.d_cached_tokens = d_cached.ptr;
            f_pre.d_ring_head_mut = d_head.ptr;
            f_pre.d_cached_tokens_mut = d_cached.ptr;
            f_pre.kv_token_capacity = kCap;
            f_pre.kv_keys_data = d_kv_k.ptr;
            f_pre.kv_values_data = d_kv_v.ptr;
            f_pre.kv_token_stride_bytes = static_cast<std::size_t>(n_kv) * sizeof(std::uint16_t);
            f_pre.kv_head_stride_bytes = static_cast<std::size_t>(kHeadDim) * sizeof(std::uint16_t);

            vqsa::GroupedVerifierQSAPreAdmission f_pre_adm{};
            ASSERT_EQ(vqsa::prepareROCmGroupedVerifierQSAPre(f_pre, kTestDeviceOrdinal, f_pre_adm), hipSuccess) << c.label;
            const bool expect_fast_case = expect_fast_m1_60cu && c.fc_is_q8 && std::string_view(c.qkv_fmt) == "Q8_0";
            EXPECT_EQ(f_pre_adm.block_threads, expect_fast_case ? 1024u : 256u) << c.label;

            auto runFusedOnce = [&]() {
                d_scratch.zero(stream.stream);
                d_kv_k.zero(stream.stream);
                d_kv_v.zero(stream.stream);
                d_head.upload(std::vector<std::int32_t>{c.init_head}, stream.stream);
                d_cached.upload(std::vector<std::int32_t>{c.init_cached}, stream.stream);
                ASSERT_EQ(vqsa::launchROCmGroupedVerifierQSAPre(f_pre_adm, stream.stream), hipSuccess) << c.label;
            };
            runFusedOnce();
            const auto h_f_nh = f_nh.download(stream.stream);
            const auto h_f_ne = f_ne.download(stream.stream);
            const auto h_f_cc = f_cc.download(stream.stream);
            const auto h_f_proj = f_proj.download(stream.stream);
            const auto h_f_inj = f_inj.download(stream.stream);
            const auto h_f_q = f_q.download(stream.stream);
            const auto h_f_gate = f_gate.download(stream.stream);
            const auto h_f_k = f_k.download(stream.stream);
            const auto h_f_v = f_v.download(stream.stream);
            const auto h_kv_k = d_kv_k.download(stream.stream);
            const auto h_kv_v = d_kv_v.download(stream.stream);
            const auto h_head_after = d_head.download(stream.stream);
            const auto h_cached_after = d_cached.download(stream.stream);

            EXPECT_EQ(std::memcmp(h_f_nh.data(), h_ref_nh.data(), h_ref_nh.size() * sizeof(float)), 0) << c.label << " norm_hidden";
            EXPECT_EQ(std::memcmp(h_f_ne.data(), h_ref_ne.data(), h_ref_ne.size() * sizeof(float)), 0) << c.label << " norm_embedding";
            EXPECT_EQ(std::memcmp(h_f_cc.data(), h_ref_cc.data(), h_ref_cc.size() * sizeof(float)), 0) << c.label << " concat";
            EXPECT_EQ(std::memcmp(h_f_proj.data(), h_ref_proj.data(), h_ref_proj.size() * sizeof(float)), 0) << c.label << " projected_out";
            EXPECT_EQ(std::memcmp(h_f_inj.data(), h_ref_inj.data(), h_ref_inj.size() * sizeof(float)), 0) << c.label << " injection";
            EXPECT_EQ(std::memcmp(h_f_q.data(), h_ref_q.data(), h_ref_q.size() * sizeof(float)), 0) << c.label << " Q_out";
            EXPECT_EQ(std::memcmp(h_f_gate.data(), h_ref_gate.data(), h_ref_gate.size() * sizeof(float)), 0) << c.label << " fa_gate";
            EXPECT_EQ(std::memcmp(h_f_k.data(), h_ref_k.data(), h_ref_k.size() * sizeof(float)), 0) << c.label << " K_out";
            EXPECT_EQ(std::memcmp(h_f_v.data(), h_ref_v.data(), h_ref_v.size() * sizeof(float)), 0) << c.label << " V_out";

            const auto expected_k16 = floatToFp16Bits(h_ref_k);
            const auto expected_v16 = floatToFp16Bits(h_ref_v);
            const std::size_t slot_off = static_cast<std::size_t>(c.init_head) * static_cast<std::size_t>(n_kv);
            EXPECT_EQ(std::memcmp(h_kv_k.data() + slot_off, expected_k16.data(), expected_k16.size() * sizeof(std::uint16_t)), 0)
                << c.label << " FP16 KV K slot mismatch";
            EXPECT_EQ(std::memcmp(h_kv_v.data() + slot_off, expected_v16.data(), expected_v16.size() * sizeof(std::uint16_t)), 0)
                << c.label << " FP16 KV V slot mismatch";
            EXPECT_EQ(h_head_after[0], (c.init_head + 1) % kCap) << c.label << " ring_head advance";
            EXPECT_EQ(h_cached_after[0], std::min(c.init_cached + 1, kCap)) << c.label << " cached_tokens advance";

            // Back-to-back replay determinism.
            runFusedOnce();
            const auto h_f_q2 = f_q.download(stream.stream);
            EXPECT_EQ(std::memcmp(h_f_q2.data(), h_f_q.data(), h_f_q.size() * sizeof(float)), 0)
                << c.label << " replay determinism";

            // DenseFA Post (including 2xMI50 feature_dim=3072 fast M1 dispatch vs cap=2 live=1 oracle!).
            DeviceBuf<float> d_attn_fast(feature_dim), d_attn_ref(2u * feature_dim), d_gate_ref(2u * feature_dim);
            DeviceBuf<float> d_post_fast(H), d_post_ref(2u * H);
            const auto h_attn_in = makeDeterministicFloats(feature_dim, sb + 200u, 0.35f);
            std::vector<float> h_attn_2(2u * feature_dim, 0.0f), h_gate_2(2u * feature_dim, 0.0f);
            std::copy(h_attn_in.begin(), h_attn_in.end(), h_attn_2.begin());
            std::copy(h_f_gate.begin(), h_f_gate.end(), h_gate_2.begin());
            const std::size_t post_scratch_bytes = vqsa::groupedVerifierQSAPostScratchBytes(2, feature_dim);
            DeviceBuf<std::uint8_t> d_post_scratch(post_scratch_bytes);
            vqsa::GroupedVerifierQSAPostInvocation post_inv{};
            post_inv.row_capacity = 1;
            post_inv.live_rows = d_live.ptr;
            post_inv.hidden = H;
            post_inv.feature_dim = feature_dim;
            post_inv.attn_in_out = d_attn_fast.ptr;
            post_inv.fa_gate = f_gate.ptr;
            post_inv.wo = makeQOp(wo.desc, H, feature_dim, qkv_kp);
            post_inv.attn_proj_out = d_post_fast.ptr;
            post_inv.scratch = d_post_scratch.ptr;
            post_inv.scratch_bytes = post_scratch_bytes;

            vqsa::GroupedVerifierQSAPostAdmission post_adm{};
            ASSERT_EQ(vqsa::prepareROCmGroupedVerifierQSAPost(post_inv, kTestDeviceOrdinal, post_adm), hipSuccess) << c.label;
            if (expect_fast_m1_60cu && std::string_view(c.qkv_fmt) == "Q8_0")
                EXPECT_EQ(post_adm.block_threads, 1024u) << c.label << " DenseFA Post M1 fast dispatch";
            d_attn_fast.upload(h_attn_in, stream.stream);
            d_post_scratch.zero(stream.stream);
            ASSERT_EQ(vqsa::launchROCmGroupedVerifierQSAPost(post_adm, stream.stream), hipSuccess) << c.label;
            const auto h_post_fast = d_post_fast.download(stream.stream);

            vqsa::GroupedVerifierQSAPostInvocation post_ref_inv = post_inv;
            post_ref_inv.row_capacity = 2;
            post_ref_inv.attn_in_out = d_attn_ref.ptr;
            post_ref_inv.fa_gate = d_gate_ref.ptr;
            post_ref_inv.attn_proj_out = d_post_ref.ptr;
            vqsa::GroupedVerifierQSAPostAdmission post_ref_adm{};
            ASSERT_EQ(vqsa::prepareROCmGroupedVerifierQSAPost(post_ref_inv, kTestDeviceOrdinal, post_ref_adm), hipSuccess) << c.label;
            d_attn_ref.upload(h_attn_2, stream.stream);
            d_gate_ref.upload(h_gate_2, stream.stream);
            d_post_scratch.zero(stream.stream);
            ASSERT_EQ(vqsa::launchROCmGroupedVerifierQSAPost(post_ref_adm, stream.stream), hipSuccess) << c.label;
            const auto h_post_ref = d_post_ref.download(stream.stream);
            EXPECT_EQ(std::memcmp(h_post_fast.data(), h_post_ref.data(), static_cast<std::size_t>(H) * sizeof(float)), 0)
                << c.label << " DenseFA Post M1 vs multi-row oracle mismatch";
        }
    });
}

/**
 * @test 0-ULP bit-exact replay certification for ROCm Scalar-K$ Grouped Verifier GDN (`Compact8Fast` / `Compact16Fast`)
 *       and QSA Pre/Post (`Compact8` / `Compact16`) across `Q8_0`, `Q6_K`, `Q5_K`, `Q8_0/FP16/FP32` AB,
 *       non-null deferred `FP32` HC injection, `has_previous_write`, `MigrationReusable` (`PerBlockPlanes`),
 *       partial & full buckets (`live = 0, 1, 5, 8, 11, 16`), `ctx=595` & `ctx=64K` (`bf16QueryOnePassM8Exact` /
 *       `floatingProjCols16RowsBF16`), and back-to-back reset replay determinism vs independent `ShardGen` and
 *       `1024` / serial-M1 oracles.
 */
TEST(ROCmRetainedPrefillCodebookReplay, GroupedVerifierGDNQSAScalarKZeroULPReplay)
{
    if (!ensureROCmDevice0Ready()) GTEST_SKIP() << "No ROCm device 0 available";
    namespace vgdn = llaminar2::rocm::grouped_verifier_gdn;
    namespace vqsa = llaminar2::rocm::grouped_verifier_qsa;
    const DeviceId device = DeviceId::rocm(kTestDeviceOrdinal);
    auto worker = GPUDeviceContextPool::instance().retainAMDContext(kTestDeviceOrdinal);
    worker->submitAndWait([&] {
        ASSERT_EQ(hipSetDevice(kTestDeviceOrdinal), hipSuccess);
        ScopedHipStream stream;

        constexpr int H = 2560;
        constexpr int R = 320;
        const auto hc_dn = prepareMatrix("Q8_0", R, 4 * H, 91001u, device, "skgv.hcdn", GPUPreparedWeightPoolLayout::SourceNative);
        const auto hc_up = prepareMatrix("Q8_0", 4 * H, R, 91002u, device, "skgv.hcup", GPUPreparedWeightPoolLayout::SourceNative);
        const auto zero_inj = prepareZeroQ4_0Matrix(4, 4 * H, device, "skgv.zeroinj");
        DeviceBuf<float> d_fp32_inj(4u * 4u * H);
        d_fp32_inj.upload(makeDeterministicFloats(4u * 4u * H, 91003u, 0.12f), stream.stream);

        auto makeQOp = [](const DeviceNativeQuantisedMatrixDesc &desc, int n, int k, int kp) {
            vgdn::VerifierMatrixOperand op{};
            op.encoding = vgdn::WeightEncoding::NativeQuantised;
            op.quantised = desc;
            op.n = n;
            op.k = k;
            op.k_partitions = kp;
            return op;
        };

        // =====================================================================
        // Part 1: GDN Scalar-K$ (Compact8Fast cap=8 & Compact16Fast cap=16)
        // =====================================================================
        {
            enum class ABKind { FP32, FP16, Q8_0 };
            struct GDNCase
            {
                const char *label;
                const char *qkv;
                const char *z;
                const char *out;
                int cap_M;
                int live_m;
                ABKind ab;
                bool prev_write;
                GPUPreparedWeightPoolLayout layout;
            };
            const std::vector<GDNCase> gdn_cases = {
                {"SK_GDN_Q8_Q8AB_C8_L8_PW",  "Q8_0", "Q8_0", "Q8_0", 8,  8,  ABKind::Q8_0, true,  GPUPreparedWeightPoolLayout::SourceNative},
                {"SK_GDN_Q8_Q8AB_C3_L3_EX",  "Q8_0", "Q8_0", "Q8_0", 3,  3,  ABKind::Q8_0, true,  GPUPreparedWeightPoolLayout::SourceNative},
                {"SK_GDN_Q5Q6Q5_C3_L3_EX",   "Q5_K", "Q6_K", "Q5_K", 3,  3,  ABKind::FP16, true,  GPUPreparedWeightPoolLayout::SourceNative},
                {"SK_GDN_Q5Q6Q5_C11_L11_EX", "Q5_K", "Q6_K", "Q5_K", 11, 11, ABKind::FP16, true,  GPUPreparedWeightPoolLayout::SourceNative},
                {"SK_GDN_Q8_Q8AB_C11_L9_EX", "Q8_0", "Q8_0", "Q8_0", 11, 9,  ABKind::Q8_0, false, GPUPreparedWeightPoolLayout::SourceNative},
                {"SK_GDN_Q8_Q8AB_C16_L16_PW","Q8_0", "Q8_0", "Q8_0", 16, 16, ABKind::Q8_0, true,  GPUPreparedWeightPoolLayout::SourceNative},
                {"SK_GDN_Q8_Q8AB_C16_L1",    "Q8_0", "Q8_0", "Q8_0", 16, 1,  ABKind::Q8_0, false, GPUPreparedWeightPoolLayout::SourceNative},
                {"SK_GDN_Q8_Q8AB_C16_L11",   "Q8_0", "Q8_0", "Q8_0", 16, 11, ABKind::Q8_0, true,  GPUPreparedWeightPoolLayout::SourceNative},
                {"SK_GDN_Q5Q6Q5_C8_L8",      "Q5_K", "Q6_K", "Q5_K", 8,  8,  ABKind::FP16, true,  GPUPreparedWeightPoolLayout::SourceNative},
                {"SK_GDN_Q5Q6Q5_C16_L16",    "Q5_K", "Q6_K", "Q5_K", 16, 16, ABKind::FP16, true,  GPUPreparedWeightPoolLayout::SourceNative},
                {"SK_GDN_Q5Q6Q5_C16_L5",     "Q5_K", "Q6_K", "Q5_K", 16, 5,  ABKind::FP16, false, GPUPreparedWeightPoolLayout::SourceNative},
                {"SK_GDN_Q5Q6Q8_C8_PBP",     "Q5_K", "Q6_K", "Q8_0", 8,  5,  ABKind::FP16, false, GPUPreparedWeightPoolLayout::MigrationReusable},
                {"SK_GDN_Q5Q6Q8_C16_PBP",    "Q5_K", "Q6_K", "Q8_0", 16, 11, ABKind::FP16, true,  GPUPreparedWeightPoolLayout::MigrationReusable},
                {"SK_GDN_Q6Q6Q6_C16_L16_PBP","Q6_K", "Q6_K", "Q6_K", 16, 16, ABKind::FP32, true,  GPUPreparedWeightPoolLayout::MigrationReusable},
            };

            constexpr int Nk = 4, Nv = 12, Nq = 2560, Nz = 1536;
            const auto wa_q8 = prepareMatrix("Q8_0", Nv, H, 91020u, device, "skgv.waq8", GPUPreparedWeightPoolLayout::SourceNative);
            const auto wb_q8 = prepareMatrix("Q8_0", Nv, H, 91021u, device, "skgv.wbq8", GPUPreparedWeightPoolLayout::SourceNative);

            for (const auto &c : gdn_cases)
            {
                const uint32_t sb = static_cast<uint32_t>(std::hash<std::string>{}(c.label) & 0xFFFFFFu);
                auto w_qkv = prepareMatrix(c.qkv, Nq, H, sb + 11u, device, std::string(c.label) + ".qkv", c.layout);
                auto w_z   = prepareMatrix(c.z,   Nz, H, sb + 12u, device, std::string(c.label) + ".z",   c.layout);
                auto w_out = prepareMatrix(c.out, H,  Nz, sb + 13u, device, std::string(c.label) + ".out", c.layout);

                DeviceBuf<float> d_trunk(static_cast<std::size_t>(c.cap_M) * 4u * H);
                DeviceBuf<float> d_prev_res(static_cast<std::size_t>(c.cap_M) * 4u * H);
                DeviceBuf<float> d_prev_blk(static_cast<std::size_t>(c.cap_M) * H);
                DeviceBuf<float> d_prev_gates(static_cast<std::size_t>(c.cap_M) * 4u);
                DeviceBuf<float> d_norm_gain(4u * H);
                DeviceBuf<float> d_norm_out(static_cast<std::size_t>(c.cap_M) * 4u * H);
                DeviceBuf<float> d_inj_out(static_cast<std::size_t>(c.cap_M) * 4u);
                DeviceBuf<float> d_raw_down(static_cast<std::size_t>(c.cap_M) * R);
                DeviceBuf<float> d_act_down(static_cast<std::size_t>(c.cap_M) * R);
                DeviceBuf<float> d_read_logits(static_cast<std::size_t>(c.cap_M) * 4u * H);
                DeviceBuf<float> d_mixed(static_cast<std::size_t>(c.cap_M) * H);
                DeviceBuf<float> d_qkv_out(static_cast<std::size_t>(c.cap_M) * Nq);
                DeviceBuf<float> d_z_out(static_cast<std::size_t>(c.cap_M) * Nz);
                DeviceBuf<float> d_a_out(static_cast<std::size_t>(c.cap_M) * Nv);
                DeviceBuf<float> d_b_out(static_cast<std::size_t>(c.cap_M) * Nv);
                DeviceBuf<float> d_conv_w(static_cast<std::size_t>(Nq) * 4u);
                DeviceBuf<float> d_conv_state(static_cast<std::size_t>(Nq) * 3u);
                DeviceBuf<float> d_conv_snap(static_cast<std::size_t>(c.cap_M) * Nq * 3u);
                DeviceBuf<float> d_gdn_in(static_cast<std::size_t>(c.cap_M) * Nq);
                DeviceBuf<float> d_a_log(Nv), d_dt_bias(Nv), d_ssm_gamma(128u);
                DeviceBuf<float> d_init_state(static_cast<std::size_t>(Nv) * 128u * 128u);
                const llaminar2::gdn::GDNDenseCompactGeometry cgeom(Nv, 128, 128, 1, c.cap_M);
                DeviceBuf<float> d_compact_storage(cgeom.bankFloats());
                DeviceBuf<float> d_attn_out(static_cast<std::size_t>(c.cap_M) * Nz);
                DeviceBuf<float> d_attn_proj_out(static_cast<std::size_t>(c.cap_M) * H);
                DeviceBuf<std::int32_t> d_live_rows(1u);
                const std::size_t scratch_bytes = vgdn::groupedVerifierGDNScratchBytes(c.cap_M, H, R, Nv);
                DeviceBuf<std::uint8_t> d_scratch(scratch_bytes);
                DeviceBuf<std::uint16_t> d_wa_h(static_cast<std::size_t>(Nv) * H), d_wb_h(static_cast<std::size_t>(Nv) * H);
                DeviceBuf<float> d_wa_f(static_cast<std::size_t>(Nv) * H), d_wb_f(static_cast<std::size_t>(Nv) * H);

                const auto h_trunk_init = makeDeterministicFloats(static_cast<std::size_t>(c.cap_M) * 4u * H, sb + 100u, 0.5f);
                d_prev_res.upload(makeDeterministicFloats(static_cast<std::size_t>(c.cap_M) * 4u * H, sb + 97u, 0.45f), stream.stream);
                d_prev_blk.upload(makeDeterministicFloats(static_cast<std::size_t>(c.cap_M) * H, sb + 98u, 0.35f), stream.stream);
                d_prev_gates.upload(makeDeterministicFloats(static_cast<std::size_t>(c.cap_M) * 4u, sb + 99u, 0.25f), stream.stream);
                d_norm_gain.upload(makeDeterministicFloats(4u * H, sb + 101u, 0.4f), stream.stream);
                d_conv_w.upload(makeDeterministicFloats(static_cast<std::size_t>(Nq) * 4u, sb + 102u, 0.15f), stream.stream);
                d_conv_state.upload(makeDeterministicFloats(static_cast<std::size_t>(Nq) * 3u, sb + 103u, 0.25f), stream.stream);
                d_init_state.upload(makeDeterministicFloats(static_cast<std::size_t>(Nv) * 128u * 128u, sb + 104u, 0.05f), stream.stream);
                {
                    std::vector<float> a_log(Nv), dt_b(Nv), gam(128u);
                    for (int i = 0; i < Nv; ++i) { a_log[i] = -0.3f - 0.02f * float(i); dt_b[i] = 0.04f * float(i - Nv / 2); }
                    for (int i = 0; i < 128; ++i) gam[i] = 0.85f + 0.002f * float(i);
                    d_a_log.upload(a_log, stream.stream);
                    d_dt_bias.upload(dt_b, stream.stream);
                    d_ssm_gamma.upload(gam, stream.stream);
                }
                const auto wa_f = makeDeterministicFloats(static_cast<std::size_t>(Nv) * H, sb + 105u, 0.1f);
                const auto wb_f = makeDeterministicFloats(static_cast<std::size_t>(Nv) * H, sb + 106u, 0.1f);
                d_wa_h.upload(floatToFp16Bits(wa_f), stream.stream);
                d_wb_h.upload(floatToFp16Bits(wb_f), stream.stream);
                d_wa_f.upload(wa_f, stream.stream);
                d_wb_f.upload(wb_f, stream.stream);
                d_live_rows.upload(std::vector<std::int32_t>{c.live_m}, stream.stream);

                vgdn::GroupedVerifierGDNInvocation inv{};
                inv.row_capacity = c.cap_M;
                inv.live_rows = d_live_rows.ptr;
                inv.hc.has_previous_write = c.prev_write;
                inv.hc.prev_write_residual = c.prev_write ? d_prev_res.ptr : nullptr;
                inv.hc.prev_write_block = c.prev_write ? d_prev_blk.ptr : nullptr;
                inv.hc.prev_write_gates = c.prev_write ? d_prev_gates.ptr : nullptr;
                inv.hc.trunk_out = d_trunk.ptr;
                inv.hc.norm_gain = d_norm_gain.ptr;
                inv.hc.normalized_out = d_norm_out.ptr;
                inv.hc.hc_down = makeQOp(hc_dn.desc, R, 4 * H, 16);
                inv.hc.injection.encoding = vgdn::WeightEncoding::FP32;
                inv.hc.injection.floating_weights = d_fp32_inj.ptr;
                inv.hc.injection.n = 4;
                inv.hc.injection.k = 4 * H;
                inv.hc.injection.k_partitions = 1;
                inv.hc.injection_out = d_inj_out.ptr;
                inv.hc.raw_down_out = d_raw_down.ptr;
                inv.hc.activated_down_out = d_act_down.ptr;
                inv.hc.hc_up = makeQOp(hc_up.desc, 4 * H, R, 1);
                inv.hc.read_logits_out = d_read_logits.ptr;
                inv.hc.mixed_out = d_mixed.ptr;
                inv.hc.hidden = H;
                inv.hc.low_rank = R;
                inv.hc.hc_eps = 1e-6f;
                inv.hc.optional_read_logits_omittable = true;

                inv.w_qkv = makeQOp(w_qkv.desc, Nq, H, 16);
                inv.w_z   = makeQOp(w_z.desc,   Nz, H, 16);
                if (c.ab == ABKind::Q8_0)
                {
                    inv.w_a = makeQOp(wa_q8.desc, Nv, H, 16);
                    inv.w_b = makeQOp(wb_q8.desc, Nv, H, 16);
                }
                else
                {
                    const bool is16 = (c.ab == ABKind::FP16);
                    inv.w_a.encoding = is16 ? vgdn::WeightEncoding::FP16 : vgdn::WeightEncoding::FP32;
                    inv.w_a.floating_weights = is16 ? static_cast<const void *>(d_wa_h.ptr) : static_cast<const void *>(d_wa_f.ptr);
                    inv.w_a.n = Nv; inv.w_a.k = H; inv.w_a.k_partitions = 1; inv.w_a.fp16_rne_activation = is16;
                    inv.w_b.encoding = is16 ? vgdn::WeightEncoding::FP16 : vgdn::WeightEncoding::FP32;
                    inv.w_b.floating_weights = is16 ? static_cast<const void *>(d_wb_h.ptr) : static_cast<const void *>(d_wb_f.ptr);
                    inv.w_b.n = Nv; inv.w_b.k = H; inv.w_b.k_partitions = 1; inv.w_b.fp16_rne_activation = is16;
                }
                inv.qkv_out = d_qkv_out.ptr;
                inv.z_out = d_z_out.ptr;
                inv.a_out = d_a_out.ptr;
                inv.b_out = d_b_out.ptr;
                inv.conv_weight = d_conv_w.ptr;
                inv.conv_state = d_conv_state.ptr;
                inv.conv_snapshots = d_conv_snap.ptr;
                inv.conv_snapshot_stride = Nq * 3;
                inv.gdn_recurrence_in = d_gdn_in.ptr;
                inv.A_log = d_a_log.ptr;
                inv.dt_bias = d_dt_bias.ptr;
                inv.compact_transaction.geometry = cgeom;
                inv.compact_transaction.initial_state = d_init_state.ptr;
                inv.compact_transaction.storage = d_compact_storage.ptr;
                inv.compact_transaction.storage_floats = cgeom.bankFloats();
                inv.compact_transaction.generation = 1u;
                inv.attn_output = d_attn_out.ptr;
                inv.ssm_norm_gamma = d_ssm_gamma.ptr;
                inv.ssm_norm_eps = 1e-6f;
                inv.ssm_norm_subtract_one = true;
                inv.ssm_norm_activation = GatedNormActivation::Sigmoid;
                inv.n_k_heads = Nk;
                inv.n_v_heads = Nv;
                inv.global_v_offset = 0;
                inv.use_qk_l2norm = true;
                inv.w_out = makeQOp(w_out.desc, H, Nz, 16);
                inv.attn_proj_out = d_attn_proj_out.ptr;
                inv.scratch = d_scratch.ptr;
                inv.scratch_bytes = scratch_bytes;

                vgdn::GroupedVerifierGDNAdmission fast_adm{};
                ASSERT_EQ(vgdn::prepareROCmGroupedVerifierGDN(inv, kTestDeviceOrdinal, fast_adm), hipSuccess) << c.label;
                EXPECT_EQ(fast_adm.block_threads, 1024u) << c.label;

                auto resetAndRun = [&](const vgdn::GroupedVerifierGDNAdmission &adm) {
                    d_trunk.upload(h_trunk_init, stream.stream);
                    d_scratch.zero(stream.stream);
                    d_compact_storage.zero(stream.stream);
                    d_inj_out.zero(stream.stream);
                    d_attn_proj_out.zero(stream.stream);
                    ASSERT_EQ(vgdn::launchROCmGroupedVerifierGDN(adm, stream.stream), hipSuccess) << c.label;
                };

                resetAndRun(fast_adm);
                const auto fast_proj_1 = d_attn_proj_out.download(stream.stream);
                const auto fast_inj_1 = d_inj_out.download(stream.stream);
                const auto fast_ab_a = d_a_out.download(stream.stream);

                // Back-to-back reset replay determinism
                resetAndRun(fast_adm);
                const auto fast_proj_2 = d_attn_proj_out.download(stream.stream);
                const auto fast_inj_2 = d_inj_out.download(stream.stream);
                const std::size_t live_h = static_cast<std::size_t>(c.live_m) * H;
                const std::size_t live_inj = static_cast<std::size_t>(c.live_m) * 4u;
                EXPECT_EQ(std::memcmp(fast_proj_1.data(), fast_proj_2.data(), live_h * sizeof(float)), 0) << c.label << " proj det";
                EXPECT_EQ(std::memcmp(fast_inj_1.data(), fast_inj_2.data(), live_inj * sizeof(float)), 0) << c.label << " inj det";

                // Independent 1024 oracle (read_logits_out non-omittable -> forces non-ScalarK general 1024 kernel WITH FP32 inj!)
                vgdn::GroupedVerifierGDNInvocation ref1024_inv = inv;
                ref1024_inv.hc.optional_read_logits_omittable = false;
                vgdn::GroupedVerifierGDNAdmission ref1024_adm{};
                ASSERT_EQ(vgdn::prepareROCmGroupedVerifierGDN(ref1024_inv, kTestDeviceOrdinal, ref1024_adm), hipSuccess) << c.label;
                EXPECT_NE(ref1024_adm.function, fast_adm.function) << c.label << " expected distinct non-ScalarK oracle";
                resetAndRun(ref1024_adm);
                const auto ref1024_proj = d_attn_proj_out.download(stream.stream);
                const auto ref1024_inj = d_inj_out.download(stream.stream);
                const auto ref1024_a = d_a_out.download(stream.stream);

                EXPECT_EQ(std::memcmp(fast_inj_1.data(), ref1024_inj.data(), live_inj * sizeof(float)), 0)
                    << c.label << " deferred FP32 injection_out mismatch vs 1024 oracle";
                EXPECT_EQ(std::memcmp(fast_ab_a.data(), ref1024_a.data(), static_cast<std::size_t>(c.live_m) * Nv * sizeof(float)), 0)
                    << c.label << " a_out mismatch vs 1024 oracle";
                EXPECT_EQ(std::memcmp(fast_proj_1.data(), ref1024_proj.data(), live_h * sizeof(float)), 0)
                    << c.label << " attn_proj_out mismatch vs 1024 oracle";

                // Independent ShardGen 256t oracle (via zero Q4_0 injection)
                vgdn::GroupedVerifierGDNInvocation sgen_inv = inv;
                sgen_inv.hc.injection = makeQOp(zero_inj.desc, 4, 4 * H, 1);
                vgdn::GroupedVerifierGDNAdmission sgen_adm{};
                ASSERT_EQ(vgdn::prepareROCmGroupedVerifierGDN(sgen_inv, kTestDeviceOrdinal, sgen_adm), hipSuccess) << c.label;
                EXPECT_EQ(sgen_adm.block_threads, 256u) << c.label;
                resetAndRun(sgen_adm);
                const auto sgen_proj = d_attn_proj_out.download(stream.stream);
                const std::vector<float> fast_live(fast_proj_1.begin(), fast_proj_1.begin() + static_cast<std::ptrdiff_t>(live_h));
                const std::vector<float> sgen_live(sgen_proj.begin(), sgen_proj.begin() + static_cast<std::ptrdiff_t>(live_h));
                const ParityStats st = computeParity(fast_live, sgen_live);
                EXPECT_TRUE(st.all_finite) << c.label;
                EXPECT_GT(st.ref_l2, 1e-4) << c.label;
                EXPECT_EQ(std::memcmp(fast_live.data(), sgen_live.data(), live_h * sizeof(float)), 0)
                    << c.label << " attn_proj_out mismatch vs ShardGen (max_abs=" << st.max_abs << ")";
            }
        }

        // =====================================================================
        // Part 2: QSA Pre & Post Scalar-K$ (Compact8 cap=8 & Compact16 cap=16)
        // =====================================================================
        {
            struct QSACase
            {
                const char *label;
                const char *fmt;
                int cap_M;
                int live_m;
                int cached_tokens;
                bool run_query;
                bool prev_write;
                GPUPreparedWeightPoolLayout layout;
            };
            const std::vector<QSACase> qsa_cases = {
                {"SK_QSA_Q8_C8_L8_595",     "Q8_0", 8,  8,  595,   false, true,  GPUPreparedWeightPoolLayout::SourceNative},
                {"SK_QSA_Q8_C3_L3_595_EX",  "Q8_0", 3,  3,  595,   false, true,  GPUPreparedWeightPoolLayout::SourceNative},
                {"SK_QSA_Q6_C3_L3_64K_EX",  "Q6_K", 3,  3,  65400, true,  true,  GPUPreparedWeightPoolLayout::SourceNative},
                {"SK_QSA_Q8_C11_L11_64K_EX","Q8_0", 11, 11, 65400, true,  true,  GPUPreparedWeightPoolLayout::SourceNative},
                {"SK_QSA_Q6_C11_L9_595_EX", "Q6_K", 11, 9,  595,   false, false, GPUPreparedWeightPoolLayout::SourceNative},
                {"SK_QSA_Q8_C8_L5_64K",     "Q8_0", 8,  5,  65400, true,  false, GPUPreparedWeightPoolLayout::SourceNative},
                {"SK_QSA_Q8_C8_L8_64K",     "Q8_0", 8,  8,  65400, true,  true,  GPUPreparedWeightPoolLayout::SourceNative},
                {"SK_QSA_Q6_C8_L8_64K_PBP", "Q6_K", 8,  8,  65400, true,  true,  GPUPreparedWeightPoolLayout::MigrationReusable},
                {"SK_QSA_Q8_C16_L16_595",   "Q8_0", 16, 16, 595,   false, true,  GPUPreparedWeightPoolLayout::SourceNative},
                {"SK_QSA_Q8_C16_L11_64K",   "Q8_0", 16, 11, 65400, true,  true,  GPUPreparedWeightPoolLayout::SourceNative},
                {"SK_QSA_Q8_C16_L16_64K",   "Q8_0", 16, 16, 65400, true,  true,  GPUPreparedWeightPoolLayout::SourceNative},
                {"SK_QSA_Q8_C16_L0",        "Q8_0", 16, 0,  595,   false, false, GPUPreparedWeightPoolLayout::SourceNative},
                {"SK_QSA_Q6_C16_L16_64K",   "Q6_K", 16, 16, 65400, true,  true,  GPUPreparedWeightPoolLayout::SourceNative},
                {"SK_QSA_Q6_C16_L5_PBP",    "Q6_K", 16, 5,  65400, true,  false, GPUPreparedWeightPoolLayout::MigrationReusable},
            };

            constexpr int Lq = 6, Lkv = 2, Qs = Lq * 256, Kvs = Lkv * 256, WqN = Lq * 512;
            constexpr int kKvCap = 65536;
            auto floatToBf16Bits = [](const std::vector<float> &src) {
                std::vector<std::uint16_t> out(src.size());
                for (std::size_t i = 0; i < src.size(); ++i)
                {
                    std::uint32_t bits = 0u;
                    std::memcpy(&bits, &src[i], sizeof(bits));
                    out[i] = static_cast<std::uint16_t>(bits >> 16u);
                }
                return out;
            };
            DeviceBuf<std::uint16_t> d_key_bf16(128u * H), d_qry_bf16(512u * H);
            d_key_bf16.upload(floatToBf16Bits(makeDeterministicFloats(128u * H, 92001u, 0.1f)), stream.stream);
            d_qry_bf16.upload(floatToBf16Bits(makeDeterministicFloats(512u * H, 92002u, 0.1f)), stream.stream);

            for (const auto &c : qsa_cases)
            {
                const uint32_t sb = static_cast<uint32_t>(std::hash<std::string>{}(c.label) & 0xFFFFFFu);
                auto wq = prepareMatrix(c.fmt, WqN, H, sb + 21u, device, std::string(c.label) + ".wq", c.layout);
                auto wk = prepareMatrix(c.fmt, Kvs, H, sb + 22u, device, std::string(c.label) + ".wk", c.layout);
                auto wv = prepareMatrix(c.fmt, Kvs, H, sb + 23u, device, std::string(c.label) + ".wv", c.layout);
                auto wo = prepareMatrix(c.fmt, H,  Qs, sb + 24u, device, std::string(c.label) + ".wo", c.layout);

                DeviceBuf<float> d_trunk(static_cast<std::size_t>(c.cap_M) * 4u * H);
                DeviceBuf<float> d_prev_res(static_cast<std::size_t>(c.cap_M) * 4u * H);
                DeviceBuf<float> d_prev_blk(static_cast<std::size_t>(c.cap_M) * H);
                DeviceBuf<float> d_prev_gates(static_cast<std::size_t>(c.cap_M) * 4u);
                DeviceBuf<float> d_norm_gain(4u * H);
                DeviceBuf<float> d_norm_out(static_cast<std::size_t>(c.cap_M) * 4u * H);
                DeviceBuf<float> d_inj_out(static_cast<std::size_t>(c.cap_M) * 4u);
                DeviceBuf<float> d_raw_down(static_cast<std::size_t>(c.cap_M) * R);
                DeviceBuf<float> d_act_down(static_cast<std::size_t>(c.cap_M) * R);
                DeviceBuf<float> d_read_logits(static_cast<std::size_t>(c.cap_M) * 4u * H);
                DeviceBuf<float> d_mixed(static_cast<std::size_t>(c.cap_M) * H);
                DeviceBuf<float> d_q(static_cast<std::size_t>(c.cap_M) * Qs);
                DeviceBuf<float> d_gate(static_cast<std::size_t>(c.cap_M) * Qs);
                DeviceBuf<float> d_k(static_cast<std::size_t>(c.cap_M) * Kvs);
                DeviceBuf<float> d_v(static_cast<std::size_t>(c.cap_M) * Kvs);
                DeviceBuf<float> d_raw_key(static_cast<std::size_t>(c.cap_M) * 128u);
                DeviceBuf<float> d_ret_key(static_cast<std::size_t>(c.cap_M) * 128u);
                DeviceBuf<float> d_query(static_cast<std::size_t>(c.cap_M) * 512u);
                DeviceBuf<float> d_q_gamma(256u), d_k_gamma(256u);
                DeviceBuf<float> d_acc_partial(4u * 128u);
                DeviceBuf<std::uint16_t> d_kv_k(static_cast<std::size_t>(c.cap_M + 8) * Kvs);
                DeviceBuf<std::uint16_t> d_kv_v(static_cast<std::size_t>(c.cap_M + 8) * Kvs);
                DeviceBuf<std::int32_t> d_live(1u), d_cached(1u), d_ring(1u);
                DeviceBuf<qwen4exp::QwenSparseReplay> d_replay(1u);
                DeviceBuf<attention::AttentionDeviceParams> d_row_params(static_cast<std::size_t>(c.cap_M));
                DeviceBuf<qwen4exp::QwenSparseTransactionPrior> d_tx_prior(1u);
                DeviceBuf<qwen4exp::QwenSparsePriorTraffic> d_prior_traffic(1u);
                DeviceBuf<std::uint64_t> d_ret_bytes(1u);
                const std::size_t pre_sc_bytes = vqsa::groupedVerifierQSAPreScratchBytes(c.cap_M, H, R);
                DeviceBuf<std::uint8_t> d_pre_sc(pre_sc_bytes);

                const auto h_trunk_init = makeDeterministicFloats(static_cast<std::size_t>(c.cap_M) * 4u * H, sb + 200u, 0.45f);
                d_prev_res.upload(makeDeterministicFloats(static_cast<std::size_t>(c.cap_M) * 4u * H, sb + 197u, 0.4f), stream.stream);
                d_prev_blk.upload(makeDeterministicFloats(static_cast<std::size_t>(c.cap_M) * H, sb + 198u, 0.3f), stream.stream);
                d_prev_gates.upload(makeDeterministicFloats(static_cast<std::size_t>(c.cap_M) * 4u, sb + 199u, 0.2f), stream.stream);
                d_norm_gain.upload(makeDeterministicFloats(4u * H, sb + 201u, 0.4f), stream.stream);
                d_q_gamma.upload(makeDeterministicFloats(256u, sb + 202u, 0.9f), stream.stream);
                d_k_gamma.upload(makeDeterministicFloats(256u, sb + 203u, 0.9f), stream.stream);
                d_acc_partial.upload(makeDeterministicFloats(4u * 128u, sb + 204u, 0.25f), stream.stream);
                d_live.upload(std::vector<std::int32_t>{c.live_m}, stream.stream);
                d_cached.upload(std::vector<std::int32_t>{c.cached_tokens}, stream.stream);
                const int ring_head = 3;
                d_ring.upload(std::vector<std::int32_t>{ring_head}, stream.stream);

                vqsa::GroupedVerifierQSAPreInvocation pre_inv{};
                pre_inv.row_capacity = c.cap_M;
                pre_inv.live_rows = d_live.ptr;
                pre_inv.hc.has_previous_write = c.prev_write;
                pre_inv.hc.prev_write_residual = c.prev_write ? d_prev_res.ptr : nullptr;
                pre_inv.hc.prev_write_block = c.prev_write ? d_prev_blk.ptr : nullptr;
                pre_inv.hc.prev_write_gates = c.prev_write ? d_prev_gates.ptr : nullptr;
                pre_inv.hc.trunk_out = d_trunk.ptr;
                pre_inv.hc.norm_gain = d_norm_gain.ptr;
                pre_inv.hc.normalized_out = d_norm_out.ptr;
                pre_inv.hc.hc_down = makeQOp(hc_dn.desc, R, 4 * H, 16);
                pre_inv.hc.injection.encoding = vqsa::WeightEncoding::FP32;
                pre_inv.hc.injection.floating_weights = d_fp32_inj.ptr;
                pre_inv.hc.injection.n = 4;
                pre_inv.hc.injection.k = 4 * H;
                pre_inv.hc.injection.k_partitions = 1;
                pre_inv.hc.injection_out = d_inj_out.ptr;
                pre_inv.hc.raw_down_out = d_raw_down.ptr;
                pre_inv.hc.activated_down_out = d_act_down.ptr;
                pre_inv.hc.hc_up = makeQOp(hc_up.desc, 4 * H, R, 1);
                pre_inv.hc.read_logits_out = d_read_logits.ptr;
                pre_inv.hc.mixed_out = d_mixed.ptr;
                pre_inv.hc.hidden = H;
                pre_inv.hc.low_rank = R;
                pre_inv.hc.hc_eps = 1e-6f;
                pre_inv.hc.optional_read_logits_omittable = true;

                pre_inv.has_qsa_indexer = true;
                pre_inv.d_cached_tokens = d_cached.ptr;
                pre_inv.d_ring_head = d_ring.ptr;
                pre_inv.first_position = c.cached_tokens;
                pre_inv.kv_token_capacity = kKvCap;
                pre_inv.replay_out = d_replay.ptr;
                pre_inv.row_params_out = d_row_params.ptr;
                pre_inv.has_snapshot_prior = true;
                pre_inv.accepted_partial = d_acc_partial.ptr;
                pre_inv.transaction_prior = d_tx_prior.ptr;
                pre_inv.prior_traffic = d_prior_traffic.ptr;

                pre_inv.wq = makeQOp(wq.desc, WqN, H, 16);
                pre_inv.wk = makeQOp(wk.desc, Kvs, H, 16);
                pre_inv.wv = makeQOp(wv.desc, Kvs, H, 16);
                pre_inv.qsa_key.encoding = vqsa::WeightEncoding::BF16;
                pre_inv.qsa_key.floating_weights = d_key_bf16.ptr;
                pre_inv.qsa_key.n = 128; pre_inv.qsa_key.k = H;
                pre_inv.qsa_query.encoding = vqsa::WeightEncoding::BF16;
                pre_inv.qsa_query.floating_weights = d_qry_bf16.ptr;
                pre_inv.qsa_query.n = 512; pre_inv.qsa_query.k = H;
                pre_inv.has_query_proj = c.run_query;
                pre_inv.query_ranking_only_guard = false;
                pre_inv.Q_out = d_q.ptr;
                pre_inv.fa_gate_out = d_gate.ptr;
                pre_inv.K_out = d_k.ptr;
                pre_inv.V_out = d_v.ptr;
                pre_inv.raw_key_out = d_raw_key.ptr;
                pre_inv.query_out = d_query.ptr;
                pre_inv.q_norm_gamma = d_q_gamma.ptr;
                pre_inv.k_norm_gamma = d_k_gamma.ptr;
                pre_inv.qk_norm_eps = 1e-6f;
                pre_inv.local_q_heads = Lq;
                pre_inv.local_kv_heads = Lkv;
                pre_inv.rotary_dim = 64;
                pre_inv.rope_neg_log_theta = -std::log(1000000.0f);
                pre_inv.kv_keys_data = d_kv_k.ptr;
                pre_inv.kv_values_data = d_kv_v.ptr;
                pre_inv.kv_token_stride_bytes = static_cast<std::size_t>(Kvs) * sizeof(std::uint16_t);
                pre_inv.kv_head_stride_bytes = 256u * sizeof(std::uint16_t);
                pre_inv.has_retain_candidates = true;
                pre_inv.retained_raw_key_out = d_ret_key.ptr;
                pre_inv.retained_copied_bytes = d_ret_bytes.ptr;
                pre_inv.scratch = d_pre_sc.ptr;
                pre_inv.scratch_bytes = pre_sc_bytes;

                vqsa::GroupedVerifierQSAPreAdmission fast_pre{};
                ASSERT_EQ(vqsa::prepareROCmGroupedVerifierQSAPre(pre_inv, kTestDeviceOrdinal, fast_pre), hipSuccess) << c.label;
                EXPECT_EQ(fast_pre.block_threads, 1024u) << c.label;

                auto runPre = [&](const vqsa::GroupedVerifierQSAPreAdmission &adm) {
                    d_trunk.upload(h_trunk_init, stream.stream);
                    d_pre_sc.zero(stream.stream);
                    d_inj_out.zero(stream.stream);
                    d_q.zero(stream.stream); d_gate.zero(stream.stream);
                    d_k.zero(stream.stream); d_v.zero(stream.stream);
                    d_raw_key.zero(stream.stream); d_ret_key.zero(stream.stream); d_query.zero(stream.stream);
                    d_kv_k.zero(stream.stream); d_kv_v.zero(stream.stream);
                    d_replay.zero(stream.stream); d_row_params.zero(stream.stream);
                    d_tx_prior.zero(stream.stream); d_prior_traffic.zero(stream.stream); d_ret_bytes.zero(stream.stream);
                    ASSERT_EQ(vqsa::launchROCmGroupedVerifierQSAPre(adm, stream.stream), hipSuccess) << c.label;
                };

                runPre(fast_pre);
                const auto f_q = d_q.download(stream.stream), f_g = d_gate.download(stream.stream);
                const auto f_k = d_k.download(stream.stream), f_v = d_v.download(stream.stream);
                const auto f_rk = d_raw_key.download(stream.stream), f_rtk = d_ret_key.download(stream.stream);
                const auto f_qry = d_query.download(stream.stream), f_inj = d_inj_out.download(stream.stream);
                const auto f_kvk = d_kv_k.download(stream.stream), f_kvv = d_kv_v.download(stream.stream);
                const auto f_rep = d_replay.download(stream.stream);
                const auto f_rp = d_row_params.download(stream.stream);
                const auto f_rb = d_ret_bytes.download(stream.stream);

                // Back-to-back reset replay determinism
                runPre(fast_pre);
                const auto f_q2 = d_q.download(stream.stream);
                EXPECT_EQ(std::memcmp(f_q.data(), f_q2.data(), f_q.size() * sizeof(float)), 0) << c.label << " pre det";

                // Independent QSA1024 oracle (read_logits_out non-omittable -> bypasses Compact8/Compact16!)
                vqsa::GroupedVerifierQSAPreInvocation ref_pre_inv = pre_inv;
                ref_pre_inv.hc.optional_read_logits_omittable = false;
                vqsa::GroupedVerifierQSAPreAdmission ref_pre{};
                ASSERT_EQ(vqsa::prepareROCmGroupedVerifierQSAPre(ref_pre_inv, kTestDeviceOrdinal, ref_pre), hipSuccess) << c.label;
                EXPECT_NE(ref_pre.function, fast_pre.function) << c.label << " expected distinct non-Compact oracle";
                runPre(ref_pre);
                const auto r_q = d_q.download(stream.stream), r_g = d_gate.download(stream.stream);
                const auto r_k = d_k.download(stream.stream), r_v = d_v.download(stream.stream);
                const auto r_rk = d_raw_key.download(stream.stream), r_rtk = d_ret_key.download(stream.stream);
                const auto r_qry = d_query.download(stream.stream), r_inj = d_inj_out.download(stream.stream);
                const auto r_kvk = d_kv_k.download(stream.stream), r_kvv = d_kv_v.download(stream.stream);
                const auto r_rep = d_replay.download(stream.stream);
                const auto r_rp = d_row_params.download(stream.stream);
                const auto r_rb = d_ret_bytes.download(stream.stream);

                EXPECT_EQ(std::memcmp(f_rep.data(), r_rep.data(), sizeof(qwen4exp::QwenSparseReplay)), 0) << c.label << " replay";
                EXPECT_EQ(std::memcmp(f_rp.data(), r_rp.data(), f_rp.size() * sizeof(attention::AttentionDeviceParams)), 0) << c.label << " row_params";
                EXPECT_EQ(f_rb[0], r_rb[0]) << c.label << " retained_copied_bytes";
                if (c.live_m > 0)
                {
                    const std::size_t lq = static_cast<std::size_t>(c.live_m) * Qs;
                    const std::size_t lkv = static_cast<std::size_t>(c.live_m) * Kvs;
                    EXPECT_EQ(std::memcmp(f_q.data(), r_q.data(), lq * sizeof(float)), 0) << c.label << " Q_out";
                    EXPECT_EQ(std::memcmp(f_g.data(), r_g.data(), lq * sizeof(float)), 0) << c.label << " fa_gate";
                    EXPECT_EQ(std::memcmp(f_k.data(), r_k.data(), lkv * sizeof(float)), 0) << c.label << " K_out";
                    EXPECT_EQ(std::memcmp(f_v.data(), r_v.data(), lkv * sizeof(float)), 0) << c.label << " V_out";
                    EXPECT_EQ(std::memcmp(f_rk.data(), r_rk.data(), static_cast<std::size_t>(c.live_m) * 128u * sizeof(float)), 0) << c.label << " raw_key";
                    EXPECT_EQ(std::memcmp(f_rtk.data(), r_rtk.data(), static_cast<std::size_t>(c.live_m) * 128u * sizeof(float)), 0) << c.label << " ret_key";
                    EXPECT_EQ(std::memcmp(f_inj.data(), r_inj.data(), static_cast<std::size_t>(c.live_m) * 4u * sizeof(float)), 0) << c.label << " inj_out";
                    EXPECT_EQ(std::memcmp(f_kvk.data(), r_kvk.data(), f_kvk.size() * sizeof(std::uint16_t)), 0) << c.label << " kv_k";
                    EXPECT_EQ(std::memcmp(f_kvv.data(), r_kvv.data(), f_kvv.size() * sizeof(std::uint16_t)), 0) << c.label << " kv_v";
                    if (c.run_query)
                    {
                        EXPECT_EQ(std::memcmp(f_qry.data(), r_qry.data(), static_cast<std::size_t>(c.live_m) * 512u * sizeof(float)), 0)
                            << c.label << " query_out";
                    }

                    // QSA Post Scalar-K$ (cap_M in {8,16}, live_m) vs serial row-by-row M=1 QSAPost1024 oracle!
                    const auto h_attn_in = makeDeterministicFloats(static_cast<std::size_t>(c.cap_M) * Qs, sb + 300u, 0.35f);
                    DeviceBuf<float> d_post_attn(static_cast<std::size_t>(c.cap_M) * Qs);
                    DeviceBuf<float> d_post_out(static_cast<std::size_t>(c.cap_M) * H);
                    const std::size_t post_sc_bytes = vqsa::groupedVerifierQSAPostScratchBytes(c.cap_M, Qs);
                    DeviceBuf<std::uint8_t> d_post_sc(post_sc_bytes);
                    vqsa::GroupedVerifierQSAPostInvocation post_inv{};
                    post_inv.row_capacity = c.cap_M;
                    post_inv.live_rows = d_live.ptr;
                    post_inv.hidden = H;
                    post_inv.feature_dim = Qs;
                    post_inv.attn_in_out = d_post_attn.ptr;
                    post_inv.fa_gate = d_gate.ptr;
                    post_inv.wo = makeQOp(wo.desc, H, Qs, 16);
                    post_inv.attn_proj_out = d_post_out.ptr;
                    post_inv.scratch = d_post_sc.ptr;
                    post_inv.scratch_bytes = post_sc_bytes;

                    vqsa::GroupedVerifierQSAPostAdmission post_fast{};
                    ASSERT_EQ(vqsa::prepareROCmGroupedVerifierQSAPost(post_inv, kTestDeviceOrdinal, post_fast), hipSuccess) << c.label;
                    EXPECT_EQ(post_fast.block_threads, 1024u) << c.label;

                    d_post_attn.upload(h_attn_in, stream.stream);
                    d_post_sc.zero(stream.stream);
                    d_post_out.zero(stream.stream);
                    ASSERT_EQ(vqsa::launchROCmGroupedVerifierQSAPost(post_fast, stream.stream), hipSuccess) << c.label;
                    const auto fp_attn = d_post_attn.download(stream.stream);
                    const auto fp_out_1 = d_post_out.download(stream.stream);

                    // Back-to-back reset replay determinism
                    d_post_attn.upload(h_attn_in, stream.stream);
                    d_post_sc.zero(stream.stream);
                    d_post_out.zero(stream.stream);
                    ASSERT_EQ(vqsa::launchROCmGroupedVerifierQSAPost(post_fast, stream.stream), hipSuccess) << c.label;
                    const auto fp_out_2 = d_post_out.download(stream.stream);
                    EXPECT_EQ(std::memcmp(fp_out_1.data(), fp_out_2.data(), static_cast<std::size_t>(c.live_m) * H * sizeof(float)), 0)
                        << c.label << " post det";

                    // Independent serial M=1 QSA Post oracle (row_capacity == 1 -> Compact1 / DenseFAM1Post, distinct from Compact8/16!)
                    DeviceBuf<float> d_s_attn(1u * Qs), d_s_gate(1u * Qs), d_s_out(1u * H);
                    DeviceBuf<std::int32_t> d_one(1u);
                    d_one.upload(std::vector<std::int32_t>{1}, stream.stream);
                    const std::size_t s_sc_bytes = vqsa::groupedVerifierQSAPostScratchBytes(1, Qs);
                    DeviceBuf<std::uint8_t> d_s_sc(s_sc_bytes);
                    vqsa::GroupedVerifierQSAPostInvocation s_inv{};
                    s_inv.row_capacity = 1; // serial M=1 oracle, distinct from both Compact8 (2..8) and Compact16 (9..16)
                    s_inv.live_rows = d_one.ptr;
                    s_inv.hidden = H;
                    s_inv.feature_dim = Qs;
                    s_inv.attn_in_out = d_s_attn.ptr;
                    s_inv.fa_gate = d_s_gate.ptr;
                    s_inv.wo = makeQOp(wo.desc, H, Qs, 16);
                    s_inv.attn_proj_out = d_s_out.ptr;
                    s_inv.scratch = d_s_sc.ptr;
                    s_inv.scratch_bytes = s_sc_bytes;
                    vqsa::GroupedVerifierQSAPostAdmission s_adm{};
                    ASSERT_EQ(vqsa::prepareROCmGroupedVerifierQSAPost(s_inv, kTestDeviceOrdinal, s_adm), hipSuccess) << c.label;
                    EXPECT_NE(s_adm.function, post_fast.function) << c.label;

                    std::vector<float> serial_attn(static_cast<std::size_t>(c.live_m) * Qs);
                    std::vector<float> serial_out(static_cast<std::size_t>(c.live_m) * H);
                    std::vector<float> row_attn_buf(1u * Qs, 0.0f), row_gate_buf(1u * Qs, 0.0f);
                    for (int r = 0; r < c.live_m; ++r)
                    {
                        std::copy_n(h_attn_in.data() + static_cast<std::size_t>(r) * Qs, Qs, row_attn_buf.data());
                        std::copy_n(r_g.data() + static_cast<std::size_t>(r) * Qs, Qs, row_gate_buf.data());
                        d_s_attn.upload(row_attn_buf, stream.stream);
                        d_s_gate.upload(row_gate_buf, stream.stream);
                        d_s_sc.zero(stream.stream);
                        d_s_out.zero(stream.stream);
                        ASSERT_EQ(vqsa::launchROCmGroupedVerifierQSAPost(s_adm, stream.stream), hipSuccess) << c.label;
                        const auto oa = d_s_attn.download(stream.stream);
                        const auto oo = d_s_out.download(stream.stream);
                        std::copy_n(oa.data(), Qs, serial_attn.data() + static_cast<std::size_t>(r) * Qs);
                        std::copy_n(oo.data(), H, serial_out.data() + static_cast<std::size_t>(r) * H);
                    }
                    EXPECT_EQ(std::memcmp(fp_attn.data(), serial_attn.data(), lq * sizeof(float)), 0)
                        << c.label << " post in-place gated attn_in_out mismatch vs serial M=1";
                    EXPECT_EQ(std::memcmp(fp_out_1.data(), serial_out.data(), static_cast<std::size_t>(c.live_m) * H * sizeof(float)), 0)
                        << c.label << " post attn_proj_out mismatch vs serial M=1";
                }
            }
        }
    });
}

TEST(ROCmRetainedPrefillCodebookReplay, QSAPreHadamardQ81KVAppendBitExactAndCapturedReplay)
{
    if (!ensureROCmDevice0Ready()) GTEST_SKIP() << "No ROCm device 0 available";
    const DeviceId device = DeviceId::rocm(kTestDeviceOrdinal);
    auto worker = GPUDeviceContextPool::instance().retainAMDContext(kTestDeviceOrdinal);
    worker->submitAndWait([&] {
        ASSERT_EQ(hipSetDevice(kTestDeviceOrdinal), hipSuccess);
        ScopedHipStream stream;

        constexpr int H = 512, R = 128, nq = 2, nkv = 2, kHeadDim = 256, kCap = 384;
        constexpr int kBlocksPerHead = kHeadDim / static_cast<int>(Q8_1Block::BLOCK_SIZE);
        static_assert(kBlocksPerHead == 8);
        const int n_q_gate = nq * 2 * kHeadDim;
        const int n_kv = nkv * kHeadDim;

        struct Q81Case
        {
            const char *label;
            const char *fmt;
            int M;
            int live;
            int init_head;
            int init_cached;
            bool skip_k_rope;
            bool force_general;
        };
        const std::vector<Q81Case> cases = {
            {"Q8_Short_PostRoPE",   "Q8_0",  48,  37,  20,  20, false, false},
            {"Q8_Long_PostRoPE",    "Q8_0", 160, 137, 340, 190, false, false},
            {"Q8_Long_PreRoPE",     "Q8_0", 160, 137, 355, 190, true,  false},
            {"Q6_Short_PostRoPE",   "Q6_K",  48,  37, 365,  15, false, false},
            {"Q6_Long_PreRoPE",     "Q6_K", 160, 137, 330, 180, true,  false},
            {"Q5_Long_PostRoPE",    "Q5_K", 160, 137, 345, 175, false, false},
            {"Q4_Short_PreRoPE",    "Q4_K",  48,  37, 360, 230, true,  false},
            {"Gen_Short_PostRoPE",  "Q8_0",  48,  37,  32,  32, false, true},
            {"Gen_Long_PreRoPE",    "Q6_K", 160, 137, 350, 200, true,  true},
        };

        auto zero_inj = prepareZeroQ4_0Matrix(4, 4 * H, device, "qsa_q81.zero_inj");

        for (const auto &tc : cases)
        {
            const int M = tc.M;
            const int live = tc.live;
            const uint32_t seed = static_cast<uint32_t>(std::hash<std::string>{}(tc.label) & 0xFFFFFFu) + M * 19u;

            auto hc_dn = prepareMatrix("Q8_0", R, 4 * H, seed + 1, device, std::string(tc.label) + ".hcdn");
            auto hc_up = prepareMatrix("Q8_0", 4 * H, R, seed + 2, device, std::string(tc.label) + ".hcup");
            auto wq = prepareMatrix(tc.fmt, n_q_gate, H, seed + 3, device, std::string(tc.label) + ".wq");
            auto wk = prepareMatrix(tc.fmt, n_kv, H, seed + 4, device, std::string(tc.label) + ".wk");
            auto wv = prepareMatrix(tc.fmt, n_kv, H, seed + 5, device, std::string(tc.label) + ".wv");

            DeviceBuf<float> d_trunk(static_cast<std::size_t>(M) * 4 * H);
            DeviceBuf<float> d_norm_gain(4 * H);
            DeviceBuf<float> d_norm_out(static_cast<std::size_t>(M) * 4 * H);
            DeviceBuf<float> d_inj_out(static_cast<std::size_t>(M) * 4);
            DeviceBuf<float> d_raw_down(static_cast<std::size_t>(M) * R);
            DeviceBuf<float> d_act_down(static_cast<std::size_t>(M) * R);
            DeviceBuf<float> d_read_logits(static_cast<std::size_t>(M) * 4 * H);
            DeviceBuf<float> d_mixed(static_cast<std::size_t>(M) * H);
            DeviceBuf<uint16_t> d_qsa_key(128u * H);
            DeviceBuf<float> d_Q(static_cast<std::size_t>(M) * nq * kHeadDim);
            DeviceBuf<float> d_fa_gate(static_cast<std::size_t>(M) * nq * kHeadDim);
            DeviceBuf<float> d_K(static_cast<std::size_t>(M) * nkv * kHeadDim);
            DeviceBuf<float> d_V(static_cast<std::size_t>(M) * nkv * kHeadDim);
            DeviceBuf<float> d_qsa_key_out(static_cast<std::size_t>(M) * 128);
            DeviceBuf<float> d_q_gamma(kHeadDim);
            DeviceBuf<float> d_k_gamma(kHeadDim);
            DeviceBuf<int32_t> d_live_rows(1);
            DeviceBuf<int> d_ring_head(1);
            DeviceBuf<int> d_cached_tokens(1);
            DeviceBuf<uint16_t> d_fp16_k(static_cast<std::size_t>(kCap) * nkv * kHeadDim);
            DeviceBuf<uint16_t> d_fp16_v(static_cast<std::size_t>(kCap) * nkv * kHeadDim);
            DeviceBuf<Q8_1Block> d_q81_k(static_cast<std::size_t>(kCap) * nkv * kBlocksPerHead);
            DeviceBuf<Q8_1Block> d_q81_v(static_cast<std::size_t>(kCap) * nkv * kBlocksPerHead);
            DeviceBuf<qwen4exp::QwenSparseReplay> d_replay(1);
            DeviceBuf<attention::AttentionDeviceParams> d_row_params(M);

            d_trunk.upload(makeDeterministicFloats(d_trunk.count, seed + 11, 0.25f), stream.stream);
            d_norm_gain.upload(makeDeterministicFloats(d_norm_gain.count, seed + 12, 1.0f), stream.stream);
            d_qsa_key.upload(floatToFp16Bits(makeDeterministicFloats(d_qsa_key.count, seed + 13, 0.05f)), stream.stream);
            d_q_gamma.upload(makeDeterministicFloats(kHeadDim, seed + 14, 1.0f), stream.stream);
            d_k_gamma.upload(makeDeterministicFloats(kHeadDim, seed + 15, 1.0f), stream.stream);
            d_live_rows.upload(std::vector<int32_t>{live}, stream.stream);

            const std::size_t scratch_bytes = qsa::retainedROCmPrefillQSAPreScratchBytes(M, H, R);
            DeviceBuf<std::uint8_t> d_scratch(scratch_bytes);

            auto makeOp = [](const DeviceNativeQuantisedMatrixDesc &desc, int n, int k) {
                qsa::MatrixOperand op{};
                op.encoding = qsa::WeightEncoding::NativeQuantised;
                op.quantised = desc;
                op.n = n;
                op.k = k;
                return op;
            };

            qsa::PrefillQSAPreInvocation base_inv{};
            base_inv.row_capacity = M;
            base_inv.live_rows = d_live_rows.ptr;
            base_inv.hidden = H;
            base_inv.low_rank = R;
            base_inv.has_previous_write = false;
            base_inv.trunk_out = d_trunk.ptr;
            base_inv.norm_gain = d_norm_gain.ptr;
            base_inv.normalized_out = d_norm_out.ptr;
            base_inv.hc_down = makeOp(hc_dn.desc, R, 4 * H);
            base_inv.raw_down_out = d_raw_down.ptr;
            base_inv.activated_down_out = d_act_down.ptr;
            base_inv.hc_up = makeOp(hc_up.desc, 4 * H, R);
            base_inv.read_logits_out = d_read_logits.ptr;
            base_inv.mixed_out = d_mixed.ptr;
            base_inv.wq = makeOp(wq.desc, n_q_gate, H);
            base_inv.wk = makeOp(wk.desc, n_kv, H);
            base_inv.wv = makeOp(wv.desc, n_kv, H);
            base_inv.qsa_key.encoding = qsa::WeightEncoding::FP16;
            base_inv.qsa_key.floating_weights = d_qsa_key.ptr;
            base_inv.qsa_key.n = 128;
            base_inv.qsa_key.k = H;
            if (tc.force_general)
            {
                base_inv.injection = makeOp(zero_inj.desc, 4, 4 * H);
                base_inv.injection_out = d_inj_out.ptr;
            }
            base_inv.Q = d_Q.ptr;
            base_inv.fa_gate = d_fa_gate.ptr;
            base_inv.K = d_K.ptr;
            base_inv.V = d_V.ptr;
            base_inv.qsa_key_out = d_qsa_key_out.ptr;
            base_inv.q_norm_gamma = d_q_gamma.ptr;
            base_inv.k_norm_gamma = d_k_gamma.ptr;
            base_inv.local_q_heads = nq;
            base_inv.local_kv_heads = nkv;
            base_inv.rotary_dim = 64;
            base_inv.rope_neg_log_theta = -std::log(10000.0f);
            base_inv.skip_k_rope = tc.skip_k_rope;
            base_inv.first_position = tc.init_cached;
            base_inv.d_ring_head = d_ring_head.ptr;
            base_inv.d_cached_tokens = d_cached_tokens.ptr;
            base_inv.kv_token_capacity = kCap;
            base_inv.replay_out = d_replay.ptr;
            base_inv.row_params_out = d_row_params.ptr;
            base_inv.scratch = d_scratch.ptr;
            base_inv.scratch_bytes = scratch_bytes;

            // Step 1: Run non-direct FP16 invocation to obtain canonical post-Norm/(pre|post)-RoPE FP32 K and V.
            qsa::PrefillQSAPreInvocation fp16_inv = base_inv;
            fp16_inv.direct_fp16_kv_only = false;
            fp16_inv.kv_keys_data = d_fp16_k.ptr;
            fp16_inv.kv_values_data = d_fp16_v.ptr;
            fp16_inv.kv_head_stride_bytes = static_cast<std::size_t>(kHeadDim) * sizeof(uint16_t);
            fp16_inv.kv_token_stride_bytes = static_cast<std::size_t>(nkv) * kHeadDim * sizeof(uint16_t);
            qsa::PrefillQSAPreAdmission fp16_adm{};
            ASSERT_EQ(qsa::prepareROCmRetainedPrefillQSAPre(fp16_inv, kTestDeviceOrdinal, fp16_adm), hipSuccess) << tc.label;
            EXPECT_EQ(fp16_adm.general_codebooks, tc.force_general) << tc.label;

            d_scratch.zero(stream.stream);
            d_ring_head.upload(std::vector<int>{tc.init_head}, stream.stream);
            d_cached_tokens.upload(std::vector<int>{tc.init_cached}, stream.stream);
            ASSERT_EQ(qsa::launchROCmRetainedPrefillQSAPre(fp16_adm, stream.stream), hipSuccess) << tc.label;
            const auto ref_K = d_K.download(stream.stream);
            const auto ref_V = d_V.download(stream.stream);
            const auto ref_Q = d_Q.download(stream.stream);

            const auto k_basis = tc.skip_k_rope
                ? llaminar2::kv_hadamard::KVHadamardBasis::SplitNoPE64
                : llaminar2::kv_hadamard::KVHadamardBasis::FullHead;
            const auto v_basis = llaminar2::kv_hadamard::KVHadamardBasis::FullHead;

            // Compute bit-exact CPU Hadamard Q8_1Block golden ring banks.
            std::vector<Q8_1Block> poison_ring(static_cast<std::size_t>(kCap) * nkv * kBlocksPerHead);
            std::memset(poison_ring.data(), 0xA5, poison_ring.size() * sizeof(Q8_1Block));
            std::vector<Q8_1Block> exp_k_ring = poison_ring;
            std::vector<Q8_1Block> exp_v_ring = poison_ring;
            std::vector<float> tmp_head(kHeadDim);
            for (int r = 0; r < live; ++r)
            {
                const int slot = (tc.init_head + r) % kCap;
                for (int kh_idx = 0; kh_idx < nkv; ++kh_idx)
                {
                    const std::size_t src_off = (static_cast<std::size_t>(r) * nkv + kh_idx) * kHeadDim;
                    const std::size_t dst_blk = (static_cast<std::size_t>(slot) * nkv + kh_idx) * kBlocksPerHead;
                    llaminar2::kv_hadamard::quantizeHeadToQ81Host(
                        ref_K.data() + src_off, exp_k_ring.data() + dst_blk,
                        tmp_head.data(), kHeadDim, k_basis, 64);
                    llaminar2::kv_hadamard::quantizeHeadToQ81Host(
                        ref_V.data() + src_off, exp_v_ring.data() + dst_blk,
                        tmp_head.data(), kHeadDim, v_basis, 0);
                }
            }

            // Step 2: Verify BOTH direct_fp16_kv_only=false (Phase 5) AND direct_fp16_kv_only=true (OverlayB / 16x256)!
            for (bool direct_kv : {false, true})
            {
                qsa::PrefillQSAPreInvocation q81_inv = base_inv;
                q81_inv.direct_fp16_kv_only = direct_kv;
                q81_inv.K = direct_kv ? nullptr : d_K.ptr;
                q81_inv.V = direct_kv ? nullptr : d_V.ptr;
                q81_inv.kv_keys_data = d_q81_k.ptr;
                q81_inv.kv_values_data = d_q81_v.ptr;
                q81_inv.kv_head_stride_bytes = static_cast<std::size_t>(kBlocksPerHead) * sizeof(Q8_1Block);
                q81_inv.kv_token_stride_bytes = static_cast<std::size_t>(nkv) * kBlocksPerHead * sizeof(Q8_1Block);
                q81_inv.kv_is_q8_1 = true;
                q81_inv.kv_k_hadamard_basis = k_basis;
                q81_inv.kv_v_hadamard_basis = v_basis;

                qsa::PrefillQSAPreAdmission q81_adm{};
                ASSERT_EQ(qsa::prepareROCmRetainedPrefillQSAPre(q81_inv, kTestDeviceOrdinal, q81_adm), hipSuccess)
                    << tc.label << " direct=" << direct_kv;

                // Capture inside a real HIP graph and replay 2x with poisoned KV rings!
                hipGraph_t graph = nullptr;
                hipGraphExec_t graph_exec = nullptr;
                ASSERT_EQ(hipStreamBeginCapture(stream.stream, hipStreamCaptureModeThreadLocal), hipSuccess);
                ASSERT_EQ(qsa::launchROCmRetainedPrefillQSAPre(q81_adm, stream.stream), hipSuccess);
                ASSERT_EQ(hipStreamEndCapture(stream.stream, &graph), hipSuccess);
                ASSERT_EQ(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0), hipSuccess);

                std::vector<Q8_1Block> gpu_k_1, gpu_v_1;
                for (int rep = 0; rep < 2; ++rep)
                {
                    d_scratch.zero(stream.stream);
                    d_q81_k.upload(poison_ring, stream.stream);
                    d_q81_v.upload(poison_ring, stream.stream);
                    d_ring_head.upload(std::vector<int>{tc.init_head}, stream.stream);
                    d_cached_tokens.upload(std::vector<int>{tc.init_cached}, stream.stream);
                    ASSERT_EQ(hipGraphLaunch(graph_exec, stream.stream), hipSuccess);
                    const auto gpu_k = d_q81_k.download(stream.stream);
                    const auto gpu_v = d_q81_v.download(stream.stream);
                    const auto end_head = d_ring_head.download(stream.stream);
                    const auto end_cached = d_cached_tokens.download(stream.stream);
                    const auto gpu_Q = d_Q.download(stream.stream);

                    EXPECT_EQ(end_head[0], (tc.init_head + live) % kCap) << tc.label << " direct=" << direct_kv;
                    EXPECT_EQ(end_cached[0], std::min(kCap, tc.init_cached + live)) << tc.label << " direct=" << direct_kv;
                    EXPECT_EQ(std::memcmp(gpu_Q.data(), ref_Q.data(), static_cast<std::size_t>(live) * nq * kHeadDim * sizeof(float)), 0)
                        << tc.label << " direct=" << direct_kv << " Q mismatch";
                    if (!direct_kv)
                    {
                        // Non-direct Phase 5 reads exact same K/V FP32 as ref_K/ref_V -> strict 0-ULP memcmp == 0!
                        EXPECT_EQ(std::memcmp(gpu_k.data(), exp_k_ring.data(), gpu_k.size() * sizeof(Q8_1Block)), 0)
                            << tc.label << " Phase5 Q8_1 K bank not 0-ULP bit-identical to CPU!";
                        EXPECT_EQ(std::memcmp(gpu_v.data(), exp_v_ring.data(), gpu_v.size() * sizeof(Q8_1Block)), 0)
                            << tc.label << " Phase5 Q8_1 V bank not 0-ULP bit-identical to CPU!";
                    }
                    else
                    {
                        // Direct-KV path (OverlayB / 16x256): verify untouched slots stay poisoned, replay is 0-ULP,
                        // and dequantized K/V match ref_K/ref_V within canonical Q8_1 precision (cos > 0.9999)!
                        if (rep == 0) { gpu_k_1 = gpu_k; gpu_v_1 = gpu_v; }
                        else
                        {
                            EXPECT_EQ(std::memcmp(gpu_k.data(), gpu_k_1.data(), gpu_k.size() * sizeof(Q8_1Block)), 0)
                                << tc.label << " direct Q8_1 K replay mismatch";
                            EXPECT_EQ(std::memcmp(gpu_v.data(), gpu_v_1.data(), gpu_v.size() * sizeof(Q8_1Block)), 0)
                                << tc.label << " direct Q8_1 V replay mismatch";
                        }
                        if (!tc.force_general && M == 160)
                        {
                            // For specialized non-General Q8/Q6/Q5/Q4 OverlayB staged path, GEMM tile order is identical
                            // to ref_K/ref_V on LongChunk -> strict 0-ULP memcmp == 0!
                            EXPECT_EQ(std::memcmp(gpu_k.data(), exp_k_ring.data(), gpu_k.size() * sizeof(Q8_1Block)), 0)
                                << tc.label << " direct LongChunk Q8_1 K not 0-ULP!";
                            EXPECT_EQ(std::memcmp(gpu_v.data(), exp_v_ring.data(), gpu_v.size() * sizeof(Q8_1Block)), 0)
                                << tc.label << " direct LongChunk Q8_1 V not 0-ULP!";
                        }
                        else
                        {
                            std::vector<float> dq_k(static_cast<std::size_t>(live) * nkv * kHeadDim);
                            std::vector<float> dq_v(static_cast<std::size_t>(live) * nkv * kHeadDim);
                            for (int r = 0; r < live; ++r)
                            {
                                const int slot = (tc.init_head + r) % kCap;
                                for (int kh_idx = 0; kh_idx < nkv; ++kh_idx)
                                {
                                    const std::size_t blk_off = (static_cast<std::size_t>(slot) * nkv + kh_idx) * kBlocksPerHead;
                                    const std::size_t dst_off = (static_cast<std::size_t>(r) * nkv + kh_idx) * kHeadDim;
                                    llaminar2::kv_hadamard::dequantizeHeadFromQ81Host(
                                        gpu_k.data() + blk_off, dq_k.data() + dst_off, kHeadDim, k_basis, 64);
                                    llaminar2::kv_hadamard::dequantizeHeadFromQ81Host(
                                        gpu_v.data() + blk_off, dq_v.data() + dst_off, kHeadDim, v_basis, 0);
                                }
                            }
                            const std::vector<float> ref_k_live(ref_K.begin(), ref_K.begin() + dq_k.size());
                            const std::vector<float> ref_v_live(ref_V.begin(), ref_V.begin() + dq_v.size());
                            const ParityStats sk = computeParity(dq_k, ref_k_live);
                            const ParityStats sv = computeParity(dq_v, ref_v_live);
                            EXPECT_TRUE(sk.all_finite && sv.all_finite) << tc.label << " direct=" << direct_kv;
                            EXPECT_GT(sk.cos_sim, 0.9999) << tc.label << " direct K cos=" << sk.cos_sim;
                            EXPECT_GT(sv.cos_sim, 0.9999) << tc.label << " direct V cos=" << sv.cos_sim;
                            // Also verify every untouched ring slot remained poisoned!
                            for (int slot = 0; slot < kCap; ++slot)
                            {
                                const int rel = (slot - tc.init_head + kCap) % kCap;
                                if (rel >= live)
                                {
                                    const std::size_t b0 = static_cast<std::size_t>(slot) * nkv * kBlocksPerHead;
                                    EXPECT_EQ(std::memcmp(gpu_k.data() + b0, poison_ring.data() + b0, nkv * kBlocksPerHead * sizeof(Q8_1Block)), 0);
                                    EXPECT_EQ(std::memcmp(gpu_v.data() + b0, poison_ring.data() + b0, nkv * kBlocksPerHead * sizeof(Q8_1Block)), 0);
                                }
                            }
                        }
                    }
                }
                EXPECT_EQ(hipGraphExecDestroy(graph_exec), hipSuccess);
                EXPECT_EQ(hipGraphDestroy(graph), hipSuccess);
            }

            // Step 3: Negative admission checks (misaligned Q8_1 stride & invalid SplitNoPE64 rotary_dim).
            if (tc.label == cases.front().label)
            {
                qsa::PrefillQSAPreInvocation bad_inv = base_inv;
                bad_inv.kv_keys_data = d_q81_k.ptr;
                bad_inv.kv_values_data = d_q81_v.ptr;
                bad_inv.kv_head_stride_bytes = static_cast<std::size_t>(kBlocksPerHead) * sizeof(Q8_1Block) - 2u;
                bad_inv.kv_token_stride_bytes = static_cast<std::size_t>(nkv) * kBlocksPerHead * sizeof(Q8_1Block);
                bad_inv.kv_is_q8_1 = true;
                bad_inv.kv_k_hadamard_basis = llaminar2::kv_hadamard::KVHadamardBasis::FullHead;
                bad_inv.kv_v_hadamard_basis = llaminar2::kv_hadamard::KVHadamardBasis::FullHead;
                qsa::PrefillQSAPreAdmission bad_adm{};
                EXPECT_EQ(qsa::prepareROCmRetainedPrefillQSAPre(bad_inv, kTestDeviceOrdinal, bad_adm), hipErrorInvalidValue);

                bad_inv.kv_head_stride_bytes = static_cast<std::size_t>(kBlocksPerHead) * sizeof(Q8_1Block);
                bad_inv.kv_k_hadamard_basis = llaminar2::kv_hadamard::KVHadamardBasis::SplitNoPE64;
                bad_inv.rotary_dim = 48;
                EXPECT_EQ(qsa::prepareROCmRetainedPrefillQSAPre(bad_inv, kTestDeviceOrdinal, bad_adm), hipErrorInvalidValue);
            }
        }
    });
}

TEST(ROCmRetainedPrefillCodebookReplay, Qwen4_35B_GDN_ShardGen_M1_vs_1024_M2_ZeroUlpReplay)
{
    if (!ensureROCmDevice0Ready()) GTEST_SKIP() << "No ROCm device 0 available";
    namespace vgdn = llaminar2::rocm::grouped_verifier_gdn;
    const DeviceId device = DeviceId::rocm(kTestDeviceOrdinal);
    auto worker = GPUDeviceContextPool::instance().retainAMDContext(kTestDeviceOrdinal);
    worker->submitAndWait([&] {
        ASSERT_EQ(hipSetDevice(kTestDeviceOrdinal), hipSuccess);
        ScopedHipStream stream;

        struct Q4Case
        {
            const char *label;
            const char *qkv;
            const char *z;
            const char *out;
            int nk;
            int nv;
            int global_v_off;
            int ab_kind; // 0=FP32, 1=FP16, 2=Q8_0
            bool prev_write;
            unsigned expected_threads;
        };
        const std::vector<Q4Case> cases = {
            {"Q4_35B_TP4_Q8_FP32AB",      "Q8_0", "Q8_0", "Q8_0", 4,  8,  0,  0, false, 1024u},
            {"Q4_35B_TP4_Q8_FP16AB",      "Q8_0", "Q8_0", "Q8_0", 4,  8,  8,  1, true,  1024u},
            {"Q4_35B_TP4_Q8_Q8AB",        "Q8_0", "Q8_0", "Q8_0", 4,  8,  0,  2, false, 1024u},
            {"Q4_35B_TP4_Q8Q6_Q8",        "Q8_0", "Q6_K", "Q8_0", 4,  8,  0,  0, true,  1024u},
            {"Q4_35B_1xGPU_Q8_FP32AB",    "Q8_0", "Q8_0", "Q8_0", 16, 32, 0,  0, true,  1024u},
            {"Q4_35B_1xGPU_Q8_FP16AB",    "Q8_0", "Q8_0", "Q8_0", 16, 32, 0,  1, false, 1024u},
            {"Q4_35B_TP4_Q4Q6_Mix_FP32",  "Q4_K", "Q6_K", "Q4_K", 4,  8,  0,  0, false, 1024u},
            {"Q4_35B_TP4_Q3Q6_Gen_FP32",  "Q3_K", "Q6_K", "Q3_K", 4,  8,  0,  0, false, 256u},
        };

        constexpr int H = 2048;
        constexpr int R = 256;
        const auto hc_dn = prepareMatrix("Q8_0", R, 4 * H, 88001u, device, "q4gdn.hcdn", GPUPreparedWeightPoolLayout::SourceNative);
        const auto hc_up = prepareMatrix("Q8_0", 4 * H, R, 88002u, device, "q4gdn.hcup", GPUPreparedWeightPoolLayout::SourceNative);

        for (const auto &c : cases)
        {
            SCOPED_TRACE(c.label);
            const int Nz = c.nv * 128;
            const int Nq = (2 * c.nk + c.nv) * 128;
            const uint32_t sb = static_cast<uint32_t>(std::hash<std::string>{}(c.label) & 0xFFFFFFu);
            auto w_qkv = prepareMatrix(c.qkv, Nq, H, sb + 11u, device, std::string(c.label) + ".qkv", GPUPreparedWeightPoolLayout::SourceNative);
            auto w_z   = prepareMatrix(c.z,   Nz, H, sb + 12u, device, std::string(c.label) + ".z",   GPUPreparedWeightPoolLayout::SourceNative);
            auto w_out = prepareMatrix(c.out, H,  Nz, sb + 13u, device, std::string(c.label) + ".out", GPUPreparedWeightPoolLayout::SourceNative);
            auto w_a_q8 = prepareMatrix("Q8_0", c.nv, H, sb + 14u, device, std::string(c.label) + ".wa", GPUPreparedWeightPoolLayout::SourceNative);
            auto w_b_q8 = prepareMatrix("Q8_0", c.nv, H, sb + 15u, device, std::string(c.label) + ".wb", GPUPreparedWeightPoolLayout::SourceNative);

            constexpr int cap_M = 2;
            DeviceBuf<float> d_trunk(cap_M * 4u * H), d_prev_res(cap_M * 4u * H), d_prev_blk(cap_M * H), d_prev_gates(cap_M * 4u);
            DeviceBuf<float> d_norm_gain(4u * H), d_norm_out(cap_M * 4u * H);
            DeviceBuf<float> d_fp32_inj(4u * 4u * H), d_inj_out(cap_M * 4u);
            DeviceBuf<float> d_raw_down(cap_M * R), d_act_down(cap_M * R);
            DeviceBuf<float> d_read_logits(cap_M * 4u * H), d_mixed(cap_M * H);
            DeviceBuf<float> d_qkv_out(cap_M * Nq), d_z_out(cap_M * Nz), d_a_out(cap_M * c.nv), d_b_out(cap_M * c.nv);
            DeviceBuf<float> d_conv_w(Nq * 4u), d_conv_state(Nq * 3u), d_conv_state_mut(Nq * 3u), d_conv_snap(cap_M * Nq * 3u);
            DeviceBuf<float> d_gdn_in(cap_M * Nq), d_a_log(c.nv), d_dt_bias(c.nv);
            DeviceBuf<float> d_init_state(static_cast<std::size_t>(c.nv) * 128u * 128u);
            DeviceBuf<float> d_rec_state_mut(static_cast<std::size_t>(c.nv) * 128u * 128u);
            const llaminar2::gdn::GDNDenseCompactGeometry cgeom(c.nv, 128, 128, 1, cap_M);
            DeviceBuf<float> d_compact_storage(cgeom.bankFloats());
            DeviceBuf<float> d_attn_out(cap_M * Nz), d_ssm_gamma(128u), d_attn_proj_out(cap_M * H);
            DeviceBuf<std::int32_t> d_live_rows(1u);
            DeviceBuf<std::uint16_t> d_wa_h(static_cast<std::size_t>(c.nv) * H), d_wb_h(static_cast<std::size_t>(c.nv) * H);
            DeviceBuf<float> d_wa_f(static_cast<std::size_t>(c.nv) * H), d_wb_f(static_cast<std::size_t>(c.nv) * H);
            const std::size_t scratch_bytes = vgdn::groupedVerifierGDNScratchBytes(cap_M, H, R, c.nv);
            DeviceBuf<std::uint8_t> d_scratch(scratch_bytes);

            const auto h_trunk = makeDeterministicFloats(cap_M * 4u * H, sb + 100u, 0.5f);
            const auto h_conv_init = makeDeterministicFloats(Nq * 3u, sb + 103u, 0.25f);
            const auto h_rec_init = makeDeterministicFloats(static_cast<std::size_t>(c.nv) * 128u * 128u, sb + 104u, 0.05f);
            d_prev_res.upload(makeDeterministicFloats(cap_M * 4u * H, sb + 97u, 0.35f), stream.stream);
            d_prev_blk.upload(makeDeterministicFloats(cap_M * H, sb + 98u, 0.25f), stream.stream);
            d_prev_gates.upload(makeDeterministicFloats(cap_M * 4u, sb + 99u, 0.25f), stream.stream);
            d_norm_gain.upload(makeDeterministicFloats(4u * H, sb + 101u, 0.4f), stream.stream);
            d_fp32_inj.upload(makeDeterministicFloats(4u * 4u * H, sb + 107u, 0.05f), stream.stream);
            d_conv_w.upload(makeDeterministicFloats(Nq * 4u, sb + 102u, 0.15f), stream.stream);
            {
                std::vector<float> a_log(c.nv), dt_b(c.nv), gam(128u);
                for (int i = 0; i < c.nv; ++i) { a_log[i] = -0.3f - 0.02f * float(i); dt_b[i] = 0.04f * float(i - c.nv / 2); }
                for (int i = 0; i < 128; ++i) gam[i] = 0.85f + 0.002f * float(i);
                d_a_log.upload(a_log, stream.stream);
                d_dt_bias.upload(dt_b, stream.stream);
                d_ssm_gamma.upload(gam, stream.stream);
            }
            const auto wa_f = makeDeterministicFloats(static_cast<std::size_t>(c.nv) * H, sb + 105u, 0.1f);
            const auto wb_f = makeDeterministicFloats(static_cast<std::size_t>(c.nv) * H, sb + 106u, 0.1f);
            d_wa_h.upload(floatToFp16Bits(wa_f), stream.stream);
            d_wb_h.upload(floatToFp16Bits(wb_f), stream.stream);
            d_wa_f.upload(wa_f, stream.stream);
            d_wb_f.upload(wb_f, stream.stream);

            auto makeQOp = [](const DeviceNativeQuantisedMatrixDesc &desc, int n, int k, int kp) {
                vgdn::VerifierMatrixOperand op{};
                op.encoding = vgdn::WeightEncoding::NativeQuantised;
                op.quantised = desc;
                op.n = n;
                op.k = k;
                op.k_partitions = kp;
                return op;
            };

            auto buildBase = [&](int cap, bool m1_mut) {
                vgdn::GroupedVerifierGDNInvocation inv{};
                inv.row_capacity = cap;
                inv.live_rows = d_live_rows.ptr;
                inv.hc.has_previous_write = c.prev_write;
                inv.hc.prev_write_residual = c.prev_write ? d_prev_res.ptr : nullptr;
                inv.hc.prev_write_block = c.prev_write ? d_prev_blk.ptr : nullptr;
                inv.hc.prev_write_gates = c.prev_write ? d_prev_gates.ptr : nullptr;
                inv.hc.trunk_out = d_trunk.ptr;
                inv.hc.norm_gain = d_norm_gain.ptr;
                inv.hc.normalized_out = d_norm_out.ptr;
                inv.hc.hc_down = makeQOp(hc_dn.desc, R, 4 * H, 16);
                inv.hc.injection.encoding = vgdn::WeightEncoding::FP32;
                inv.hc.injection.floating_weights = d_fp32_inj.ptr;
                inv.hc.injection.n = 4; inv.hc.injection.k = 4 * H; inv.hc.injection.k_partitions = 1;
                inv.hc.injection_out = d_inj_out.ptr;
                inv.hc.raw_down_out = d_raw_down.ptr;
                inv.hc.activated_down_out = d_act_down.ptr;
                inv.hc.hc_up = makeQOp(hc_up.desc, 4 * H, R, 1);
                inv.hc.read_logits_out = d_read_logits.ptr;
                inv.hc.mixed_out = d_mixed.ptr;
                inv.hc.hidden = H; inv.hc.low_rank = R; inv.hc.hc_eps = 1e-6f;
                inv.hc.optional_read_logits_omittable = true;
                inv.w_qkv = makeQOp(w_qkv.desc, Nq, H, 16);
                inv.w_z = makeQOp(w_z.desc, Nz, H, 16);
                if (c.ab_kind == 2)
                {
                    inv.w_a = makeQOp(w_a_q8.desc, c.nv, H, 16);
                    inv.w_b = makeQOp(w_b_q8.desc, c.nv, H, 16);
                }
                else
                {
                    const bool is16 = (c.ab_kind == 1);
                    inv.w_a.encoding = is16 ? vgdn::WeightEncoding::FP16 : vgdn::WeightEncoding::FP32;
                    inv.w_a.floating_weights = is16 ? static_cast<const void *>(d_wa_h.ptr) : static_cast<const void *>(d_wa_f.ptr);
                    inv.w_a.n = c.nv; inv.w_a.k = H; inv.w_a.k_partitions = 1; inv.w_a.fp16_rne_activation = is16;
                    inv.w_b.encoding = is16 ? vgdn::WeightEncoding::FP16 : vgdn::WeightEncoding::FP32;
                    inv.w_b.floating_weights = is16 ? static_cast<const void *>(d_wb_h.ptr) : static_cast<const void *>(d_wb_f.ptr);
                    inv.w_b.n = c.nv; inv.w_b.k = H; inv.w_b.k_partitions = 1; inv.w_b.fp16_rne_activation = is16;
                }
                inv.qkv_out = d_qkv_out.ptr; inv.z_out = d_z_out.ptr;
                inv.a_out = d_a_out.ptr; inv.b_out = d_b_out.ptr;
                inv.conv_weight = d_conv_w.ptr; inv.conv_state = d_conv_state.ptr;
                inv.gdn_recurrence_in = d_gdn_in.ptr;
                inv.A_log = d_a_log.ptr; inv.dt_bias = d_dt_bias.ptr;
                if (m1_mut)
                {
                    inv.conv_state_mut = d_conv_state_mut.ptr;
                    inv.rec_state_mut = d_rec_state_mut.ptr;
                }
                else
                {
                    inv.conv_snapshots = d_conv_snap.ptr;
                    inv.conv_snapshot_stride = Nq * 3;
                    inv.compact_transaction.geometry = cgeom;
                    inv.compact_transaction.initial_state = d_init_state.ptr;
                    inv.compact_transaction.storage = d_compact_storage.ptr;
                    inv.compact_transaction.storage_floats = cgeom.bankFloats();
                    inv.compact_transaction.generation = 1u;
                }
                inv.attn_output = d_attn_out.ptr; inv.ssm_norm_gamma = d_ssm_gamma.ptr;
                inv.ssm_norm_eps = 1e-6f; inv.ssm_norm_subtract_one = true;
                inv.ssm_norm_activation = GatedNormActivation::SiLU;
                inv.n_k_heads = c.nk; inv.n_v_heads = c.nv; inv.global_v_offset = c.global_v_off;
                inv.use_qk_l2norm = true;
                inv.w_out = makeQOp(w_out.desc, H, Nz, 16);
                inv.attn_proj_out = d_attn_proj_out.ptr;
                inv.scratch = d_scratch.ptr; inv.scratch_bytes = scratch_bytes;
                return inv;
            };

            auto inv_m2 = buildBase(cap_M, false);
            auto inv_m1 = buildBase(1, true);
            vgdn::GroupedVerifierGDNAdmission adm_m2{}, adm_m1{};
            ASSERT_EQ(vgdn::prepareROCmGroupedVerifierGDN(inv_m2, kTestDeviceOrdinal, adm_m2), hipSuccess);
            ASSERT_EQ(vgdn::prepareROCmGroupedVerifierGDN(inv_m1, kTestDeviceOrdinal, adm_m1), hipSuccess);
            EXPECT_EQ(adm_m2.block_threads, c.expected_threads) << c.label;
            EXPECT_EQ(adm_m1.block_threads, c.expected_threads) << c.label;

            // Run M=2 (1024-thread fast kernel)
            d_live_rows.upload(std::vector<std::int32_t>{2}, stream.stream);
            d_trunk.upload(h_trunk, stream.stream);
            d_conv_state.upload(h_conv_init, stream.stream);
            d_init_state.upload(h_rec_init, stream.stream);
            d_scratch.zero(stream.stream); d_compact_storage.zero(stream.stream);
            d_mixed.zero(stream.stream); d_qkv_out.zero(stream.stream); d_z_out.zero(stream.stream);
            d_a_out.zero(stream.stream); d_b_out.zero(stream.stream); d_gdn_in.zero(stream.stream);
            d_attn_out.zero(stream.stream); d_attn_proj_out.zero(stream.stream); d_inj_out.zero(stream.stream);
            ASSERT_EQ(vgdn::launchROCmGroupedVerifierGDN(adm_m2, stream.stream), hipSuccess);
            const auto m2_inj = d_inj_out.download(stream.stream);
            const auto m2_mix = d_mixed.download(stream.stream);
            const auto m2_qkv = d_qkv_out.download(stream.stream);
            const auto m2_z   = d_z_out.download(stream.stream);
            const auto m2_a   = d_a_out.download(stream.stream);
            const auto m2_b   = d_b_out.download(stream.stream);
            const auto m2_rec = d_gdn_in.download(stream.stream);
            const auto m2_att = d_attn_out.download(stream.stream);
            const auto m2_out = d_attn_proj_out.download(stream.stream);

            // Run M=1 (256-thread ShardGen mutating kernel) on row 0
            d_live_rows.upload(std::vector<std::int32_t>{1}, stream.stream);
            d_trunk.upload(h_trunk, stream.stream);
            d_conv_state.upload(h_conv_init, stream.stream);
            d_conv_state_mut.upload(h_conv_init, stream.stream);
            d_rec_state_mut.upload(h_rec_init, stream.stream);
            d_scratch.zero(stream.stream);
            d_mixed.zero(stream.stream); d_qkv_out.zero(stream.stream); d_z_out.zero(stream.stream);
            d_a_out.zero(stream.stream); d_b_out.zero(stream.stream); d_gdn_in.zero(stream.stream);
            d_attn_out.zero(stream.stream); d_attn_proj_out.zero(stream.stream); d_inj_out.zero(stream.stream);
            ASSERT_EQ(vgdn::launchROCmGroupedVerifierGDN(adm_m1, stream.stream), hipSuccess);
            const auto m1_inj = d_inj_out.download(stream.stream);
            const auto m1_mix = d_mixed.download(stream.stream);
            const auto m1_qkv = d_qkv_out.download(stream.stream);
            const auto m1_z   = d_z_out.download(stream.stream);
            const auto m1_a   = d_a_out.download(stream.stream);
            const auto m1_b   = d_b_out.download(stream.stream);
            const auto m1_rec = d_gdn_in.download(stream.stream);
            const auto m1_att = d_attn_out.download(stream.stream);
            const auto m1_out = d_attn_proj_out.download(stream.stream);

            auto checkRow0 = [&](const char *name, const std::vector<float> &a, const std::vector<float> &b, std::size_t n) {
                const std::vector<float> a0(a.begin(), a.begin() + static_cast<std::ptrdiff_t>(n));
                const std::vector<float> b0(b.begin(), b.begin() + static_cast<std::ptrdiff_t>(n));
                const ParityStats st = computeParity(a0, b0);
                EXPECT_EQ(std::memcmp(a0.data(), b0.data(), n * sizeof(float)), 0)
                    << c.label << " " << name << " mismatch: max_abs=" << st.max_abs << " rel_l2=" << st.rel_l2;
            };
            checkRow0("inj_out", m2_inj, m1_inj, 4u);
            checkRow0("mixed_out", m2_mix, m1_mix, H);
            checkRow0("qkv_out", m2_qkv, m1_qkv, Nq);
            checkRow0("z_out", m2_z, m1_z, Nz);
            checkRow0("a_out", m2_a, m1_a, c.nv);
            checkRow0("b_out", m2_b, m1_b, c.nv);
            checkRow0("gdn_rec_in", m2_rec, m1_rec, Nq);
            checkRow0("attn_out", m2_att, m1_att, Nz);
            checkRow0("attn_proj_out", m2_out, m1_out, H);
        }
    });
}






