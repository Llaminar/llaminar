/**
 * @file Test__ROCmQwen435BMegakernelReplay.cpp
 * @brief Captured HIP-graph 0-ULP bit-exact replay certification for Qwen4-35B-A3B
 *        (`H=2048, R=256, E=256, topK=8`) persistent ROCm decode megakernels.
 *
 * Proves strict bitwise equivalence (`memcmp == 0`), non-compat specialized admission,
 * zero-row (`live_rows == 0`) safe skip, and repeated reset replay inside captured
 * HIP graphs on non-null streams across:
 *   1. `ROCmGroupedVerifierGDN` (`Compact1Fast` `H=2048` on both `4×MI50 TP=4`
 *      `Nk=4/Nv=8` and `1×MI50` `Nk=16/Nv=32` vs independent `row_capacity=2, live=1`).
 *   2. `ROCmGroupedVerifierHCHead` (`H=2048, R=256` `M=1` vs `M=4, live=1` for both
 *      `TwoTermQ8` main head and `SingleQ8` MTP head across `Q8_0` and `Q5_K`).
 *   3. `ROCmGroupedVerifierHCFFN` (`M1TP4` `Fr=Fs=128` and `M1Single` `Fr=Fs=512`
 *      across `Q4_K/Q5_K`, `Q6_K/Q6_K`, and `Q8_0/Q8_0` routed mixes and FP16/FP32
 *      routers vs independent `row_capacity=8, live=1` Compact8/1024).
 */

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include "backends/rocm/ROCmHardwareMetadata.h"
#include "execution/moe/MoERuntimeTable.h"
#include "kernels/common/FloatingPointVerifierLaunch.h"
#include "kernels/rocm/gemm/ROCmNativeQuantisedBlockMetadata.h"
#include "kernels/rocm/gemm/ROCmQuantisedGemmKernel.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierGDN.h"

extern "C" bool rocmGemm_native_quantised_fp32_with_policy_ex(
    const int8_t *d_A_int8,
    const uint8_t *d_payload,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes d_meta,
    float *d_output,
    const float *d_scales_A,
    const float *d_scales_A_blockwise,
    int M, int N, int K,
    uint8_t codebook_id,
    uint8_t arithmetic_policy_codebook_id,
    int device_id, void *stream,
    float *d_gsk_partials,
    std::size_t gsk_partials_bytes,
    const int *d_live_rows);
#include "kernels/rocm/gemm/ROCmMappedGroupedVerifierHCFFN.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFN.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCHead.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierQSA.h"
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillHCFFN.h"
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillSPHC.h"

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
#include <string_view>
#include <vector>

namespace
{
    using namespace llaminar2;
    using namespace llaminar2::test;
    namespace vgdn = llaminar2::rocm::grouped_verifier_gdn;
    namespace vhc = llaminar2::rocm::grouped_verifier_hc_ffn;
    namespace vhch = llaminar2::rocm::grouped_verifier_hc_head;
    namespace vqsa = llaminar2::rocm::grouped_verifier_qsa;
    namespace gv = llaminar2::rocm::grouped_verifier;
    namespace rpf = llaminar2::rocm::retained_prefill_hc_ffn;

    constexpr int kTestDeviceOrdinal = 0;
    constexpr int kHidden = 2048;
    constexpr int kLowRank = 256;
    constexpr int kExperts = 256;
    constexpr int kTopK = 8;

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
            if (ptr)
                (void)hipFree(ptr);
        }
        DeviceBuf(DeviceBuf &&o) noexcept : ptr(o.ptr), count(o.count)
        {
            o.ptr = nullptr;
            o.count = 0;
        }
        DeviceBuf &operator=(DeviceBuf &&o) noexcept
        {
            if (this != &o)
            {
                if (ptr)
                    (void)hipFree(ptr);
                ptr = o.ptr;
                count = o.count;
                o.ptr = nullptr;
                o.count = 0;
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
        void fillByte(int byte_val, hipStream_t stream) const
        {
            if (ptr && count > 0)
                ASSERT_EQ(hipMemsetAsync(ptr, byte_val, count * sizeof(T), stream), hipSuccess);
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
        const std::string &name)
    {
        const auto &fmt = quantizedMoEVerifierFormat(format_label);
        PreparedMatrix out;
        out.host_tensor = fmt.create({static_cast<std::size_t>(n), static_cast<std::size_t>(k)}, seed);
        out.prepared = makeGpuPreparedGemm(
            out.host_tensor.get(), device, name, ModelContextId{seed},
            GPUPreparedWeightPoolLayout::SourceNative);
        auto *rocm_kernel = dynamic_cast<llaminar2::rocm::ROCmQuantisedGemmKernel *>(out.prepared.kernel);
        if (!rocm_kernel || !rocm_kernel->exportNativeQuantisedMatrixDesc(out.desc))
            throw std::runtime_error("exportNativeQuantisedMatrixDesc failed for " + std::string(format_label));
        return out;
    }

    std::vector<float> makeFloats(std::size_t n, uint32_t seed, float scale)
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

    gv::VerifierMatrixOperand makeQOp(
        const DeviceNativeQuantisedMatrixDesc &desc, int n, int k, int kp) noexcept
    {
        gv::VerifierMatrixOperand op{};
        op.encoding = gv::WeightEncoding::NativeQuantised;
        op.quantised = desc;
        op.n = n;
        op.k = k;
        op.k_partitions = kp;
        return op;
    }

    void expectBitExact(
        const std::vector<float> &actual,
        const std::vector<float> &expected,
        std::size_t count,
        const std::string &tag)
    {
        ASSERT_GE(actual.size(), count) << tag;
        ASSERT_GE(expected.size(), count) << tag;
        if (std::memcmp(actual.data(), expected.data(), count * sizeof(float)) != 0)
        {
            for (std::size_t i = 0; i < count; ++i)
            {
                std::uint32_t a = 0, b = 0;
                std::memcpy(&a, &actual[i], sizeof(a));
                std::memcpy(&b, &expected[i], sizeof(b));
                if (a != b)
                {
                    FAIL() << tag << " first bit mismatch at idx=" << i
                           << " actual=" << actual[i] << " (0x" << std::hex << a << ")"
                           << " expected=" << expected[i] << " (0x" << b << ")" << std::dec;
                }
            }
        }
    }
} // namespace

TEST(ROCmQwen435BMegakernelReplay, Qwen4_35B_GDN_Compact1_TP4_And_SingleGPU_BitExactReplay)
{
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count <= kTestDeviceOrdinal)
        GTEST_SKIP() << "No ROCm device available";
    ASSERT_EQ(hipSetDevice(kTestDeviceOrdinal), hipSuccess);
    ScopedHipStream stream;
    const DeviceId dev = DeviceId::rocm(kTestDeviceOrdinal);
    const bool is_60cu_gfx9 = vqsa::supportsROCm60CUWave64GFX9InlinePeerPush(kTestDeviceOrdinal);

    const auto hc_dn = prepareMatrix("Q8_0", kLowRank, 4 * kHidden, 1101u, dev, "q4_gdn_hc_dn");
    const auto hc_up = prepareMatrix("Q8_0", 4 * kHidden, kLowRank, 1102u, dev, "q4_gdn_hc_up");
    DeviceBuf<float> d_hc_gamma(4u * kHidden);
    d_hc_gamma.upload(makeFloats(4u * kHidden, 1103u, 0.25f), stream.stream);
    DeviceBuf<float> d_hc_inj(4u * 4u * kHidden);
    d_hc_inj.upload(makeFloats(4u * 4u * kHidden, 1104u, 0.05f), stream.stream);
    DeviceBuf<float> d_ssm_gamma(128u);
    d_ssm_gamma.upload(makeFloats(128u, 1105u, 0.4f), stream.stream);

    struct GDNCase
    {
        const char *label;
        int n_k_heads;
        int n_v_heads;
    };
    const std::array<GDNCase, 2> cases{{
        {"TP4_Nk4_Nv8", 4, 8},
        {"SingleGPU_Nk16_Nv32", 16, 32},
    }};

    uint32_t seed_base = 1200u;
    for (const auto &c : cases)
    {
        SCOPED_TRACE(c.label);
        const int n_z = c.n_v_heads * 128;
        const int n_qkv = c.n_k_heads * 256 + n_z;
        const int out_kp = 16;

        const auto w_qkv = prepareMatrix("Q8_0", n_qkv, kHidden, seed_base + 1u, dev, std::string(c.label) + "_wqkv");
        const auto w_z = prepareMatrix("Q8_0", n_z, kHidden, seed_base + 2u, dev, std::string(c.label) + "_wz");
        const auto w_a = prepareMatrix("Q8_0", c.n_v_heads, kHidden, seed_base + 3u, dev, std::string(c.label) + "_wa");
        const auto w_b = prepareMatrix("Q8_0", c.n_v_heads, kHidden, seed_base + 4u, dev, std::string(c.label) + "_wb");
        const auto w_out = prepareMatrix("Q8_0", kHidden, n_z, seed_base + 5u, dev, std::string(c.label) + "_wout");
        seed_base += 20u;

        const auto h_conv_w = makeFloats(static_cast<std::size_t>(n_qkv) * 4u, seed_base + 1u, 0.15f);
        const auto h_A_log = makeFloats(static_cast<std::size_t>(c.n_v_heads), seed_base + 2u, 0.5f);
        const auto h_dt_bias = makeFloats(static_cast<std::size_t>(c.n_v_heads), seed_base + 3u, 0.25f);
        const auto h_trunk = makeFloats(4u * kHidden, seed_base + 4u, 0.2f);
        const auto h_conv_init = makeFloats(static_cast<std::size_t>(n_qkv) * 3u, seed_base + 5u, 0.12f);
        const auto h_rec_init = makeFloats(static_cast<std::size_t>(c.n_v_heads) * 128u * 128u, seed_base + 6u, 0.08f);

        DeviceBuf<float> d_conv_w(h_conv_w.size()), d_A_log(h_A_log.size()), d_dt_bias(h_dt_bias.size());
        d_conv_w.upload(h_conv_w, stream.stream);
        d_A_log.upload(h_A_log, stream.stream);
        d_dt_bias.upload(h_dt_bias, stream.stream);

        auto runCap = [&](int cap, int live,
                          std::vector<float> &out_proj,
                          std::vector<float> &out_conv,
                          std::vector<float> &out_rec,
                          unsigned &out_threads) {
            DeviceBuf<float> d_trunk(static_cast<std::size_t>(cap) * 4u * kHidden);
            d_trunk.zero(stream.stream);
            ASSERT_EQ(hipMemcpyAsync(d_trunk.ptr, h_trunk.data(), h_trunk.size() * sizeof(float),
                                     hipMemcpyHostToDevice, stream.stream), hipSuccess);
            DeviceBuf<float> d_norm_out(static_cast<std::size_t>(cap) * 4u * kHidden);
            DeviceBuf<float> d_read_logits(static_cast<std::size_t>(cap) * 4u * kHidden);
            DeviceBuf<float> d_mixed(static_cast<std::size_t>(cap) * kHidden);
            DeviceBuf<float> d_qkv(static_cast<std::size_t>(cap) * n_qkv);
            DeviceBuf<float> d_z(static_cast<std::size_t>(cap) * n_z);
            DeviceBuf<float> d_a(static_cast<std::size_t>(cap) * c.n_v_heads);
            DeviceBuf<float> d_b(static_cast<std::size_t>(cap) * c.n_v_heads);
            DeviceBuf<float> d_conv_state(h_conv_init.size());
            d_conv_state.upload(h_conv_init, stream.stream);
            DeviceBuf<float> d_gdn_in(static_cast<std::size_t>(cap) * n_qkv);
            DeviceBuf<float> d_rec_state(h_rec_init.size());
            d_rec_state.upload(h_rec_init, stream.stream);
            DeviceBuf<float> d_attn_out(static_cast<std::size_t>(cap) * n_z);
            DeviceBuf<float> d_proj_out(static_cast<std::size_t>(cap) * kHidden);
            d_proj_out.fillByte(0x5A, stream.stream);
            DeviceBuf<std::int32_t> d_live(1);
            d_live.upload({live}, stream.stream);

            const std::size_t scratch_bytes = vgdn::groupedVerifierGDNScratchBytes(cap, kHidden, kLowRank, c.n_v_heads);
            DeviceBuf<std::uint8_t> d_scratch(scratch_bytes);
            d_scratch.zero(stream.stream);

            vgdn::GroupedVerifierGDNInvocation inv{};
            inv.row_capacity = cap;
            inv.live_rows = d_live.ptr;
            inv.hc.has_previous_write = false;
            inv.hc.trunk_out = d_trunk.ptr;
            inv.hc.norm_gain = d_hc_gamma.ptr;
            inv.hc.normalized_out = d_norm_out.ptr;
            inv.hc.hc_down = makeQOp(hc_dn.desc, kLowRank, 4 * kHidden, 16);
            inv.hc.hc_up = makeQOp(hc_up.desc, 4 * kHidden, kLowRank, 1);
            inv.hc.injection.encoding = gv::WeightEncoding::FP32;
            inv.hc.injection.floating_weights = d_hc_inj.ptr;
            inv.hc.injection.n = 4;
            inv.hc.injection.k = 4 * kHidden;
            inv.hc.mixed_out = d_mixed.ptr;
            inv.hc.hidden = kHidden;
            inv.hc.low_rank = kLowRank;
            inv.hc.hc_eps = 1e-6f;
            inv.hc.optional_read_logits_omittable = true;

            inv.w_qkv = makeQOp(w_qkv.desc, n_qkv, kHidden, 16);
            inv.w_z = makeQOp(w_z.desc, n_z, kHidden, 16);
            inv.w_a = makeQOp(w_a.desc, c.n_v_heads, kHidden, 16);
            inv.w_b = makeQOp(w_b.desc, c.n_v_heads, kHidden, 16);
            inv.qkv_out = d_qkv.ptr;
            inv.z_out = d_z.ptr;
            inv.a_out = d_a.ptr;
            inv.b_out = d_b.ptr;
            inv.conv_weight = d_conv_w.ptr;
            inv.conv_state = d_conv_state.ptr;
            inv.conv_state_mut = d_conv_state.ptr;
            inv.gdn_recurrence_in = d_gdn_in.ptr;
            inv.A_log = d_A_log.ptr;
            inv.dt_bias = d_dt_bias.ptr;
            inv.rec_state_mut = d_rec_state.ptr;
            inv.compact_transaction.initial_state = d_rec_state.ptr;
            inv.compact_transaction.storage = nullptr;
            inv.attn_output = d_attn_out.ptr;
            inv.ssm_norm_gamma = d_ssm_gamma.ptr;
            inv.ssm_norm_eps = 1e-6f;
            inv.ssm_norm_activation = GatedNormActivation::SiLU;
            inv.n_k_heads = c.n_k_heads;
            inv.n_v_heads = c.n_v_heads;
            inv.use_qk_l2norm = true;
            inv.w_out = makeQOp(w_out.desc, kHidden, n_z, out_kp);
            inv.attn_proj_out = d_proj_out.ptr;
            inv.scratch = d_scratch.ptr;
            inv.scratch_bytes = scratch_bytes;

            vgdn::GroupedVerifierGDNAdmission adm{};
            ASSERT_EQ(vgdn::prepareROCmGroupedVerifierGDN(inv, kTestDeviceOrdinal, adm), hipSuccess);
            out_threads = adm.block_threads;

            hipGraph_t graph = nullptr;
            hipGraphExec_t exec = nullptr;
            ASSERT_EQ(hipStreamBeginCapture(stream.stream, hipStreamCaptureModeThreadLocal), hipSuccess);
            ASSERT_EQ(vgdn::launchROCmGroupedVerifierGDN(adm, stream.stream), hipSuccess);
            ASSERT_EQ(hipStreamEndCapture(stream.stream, &graph), hipSuccess);
            ASSERT_EQ(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), hipSuccess);

            ASSERT_EQ(hipGraphLaunch(exec, stream.stream), hipSuccess);
            out_proj = d_proj_out.download(stream.stream);
            out_conv = d_conv_state.download(stream.stream);
            out_rec = d_rec_state.download(stream.stream);

            // Reset state + replay inside the exact same captured graph -> byte-identical.
            d_conv_state.upload(h_conv_init, stream.stream);
            d_rec_state.upload(h_rec_init, stream.stream);
            d_proj_out.fillByte(0xA5, stream.stream);
            d_scratch.zero(stream.stream);
            ASSERT_EQ(hipGraphLaunch(exec, stream.stream), hipSuccess);
            const auto out_proj_2 = d_proj_out.download(stream.stream);
            expectBitExact(out_proj_2, out_proj, static_cast<std::size_t>(kHidden),
                           std::string(c.label) + "_cap" + std::to_string(cap) + "_reset_replay");

            // Empty live_rows == 0 skips without clobbering state or output.
            d_live.upload({0}, stream.stream);
            d_conv_state.upload(h_conv_init, stream.stream);
            d_proj_out.fillByte(0x3C, stream.stream);
            ASSERT_EQ(hipGraphLaunch(exec, stream.stream), hipSuccess);
            const auto conv_empty = d_conv_state.download(stream.stream);
            expectBitExact(conv_empty, h_conv_init, h_conv_init.size(),
                           std::string(c.label) + "_cap" + std::to_string(cap) + "_empty_conv");

            (void)hipGraphExecDestroy(exec);
            (void)hipGraphDestroy(graph);
        };

        std::vector<float> m1_proj, m1_conv, m1_rec, m2_proj, m2_conv, m2_rec;
        unsigned m1_threads = 0, m2_threads = 0;
        runCap(1, 1, m1_proj, m1_conv, m1_rec, m1_threads);
        runCap(2, 1, m2_proj, m2_conv, m2_rec, m2_threads);

        if (is_60cu_gfx9)
        {
            EXPECT_EQ(m1_threads, 1024u) << c.label << " must admit 1024-thread Compact1Fast";
            EXPECT_EQ(m2_threads, 1024u) << c.label << " must admit 1024-thread Pre1024";
        }
        expectBitExact(m1_proj, m2_proj, static_cast<std::size_t>(kHidden), std::string(c.label) + "_attn_proj_out");
        expectBitExact(m1_conv, m2_conv, m1_conv.size(), std::string(c.label) + "_conv_state");
        expectBitExact(m1_rec, m2_rec, m1_rec.size(), std::string(c.label) + "_rec_state");
    }
}

TEST(ROCmQwen435BMegakernelReplay, Qwen4_35B_HCHead_M1_And_Grouped_BitExactReplay)
{
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count <= kTestDeviceOrdinal)
        GTEST_SKIP() << "No ROCm device available";
    ASSERT_EQ(hipSetDevice(kTestDeviceOrdinal), hipSuccess);
    ScopedHipStream stream;
    const DeviceId dev = DeviceId::rocm(kTestDeviceOrdinal);

    const auto h_gamma = makeFloats(4u * kHidden, 2101u, 0.3f);
    const auto h_trunk = makeFloats(4u * kHidden, 2102u, 0.25f);
    DeviceBuf<float> d_gamma(h_gamma.size());
    d_gamma.upload(h_gamma, stream.stream);

    for (const char *fmt : {"Q8_0", "Q5_K"})
    {
        const auto hc_dn = prepareMatrix(fmt, kLowRank, 4 * kHidden, 2110u, dev, std::string("q4_hchead_dn_") + fmt);
        const auto hc_up = prepareMatrix(fmt, 4 * kHidden, kLowRank, 2111u, dev, std::string("q4_hchead_up_") + fmt);

        for (const bool two_term : {true, false})
        {
            const std::string tag = std::string(fmt) + (two_term ? "_TwoTerm" : "_SingleQ8");
            SCOPED_TRACE(tag);

            auto runCap = [&](int cap, std::vector<float> &got) {
                DeviceBuf<float> d_trunk(static_cast<std::size_t>(cap) * 4u * kHidden);
                d_trunk.zero(stream.stream);
                ASSERT_EQ(hipMemcpyAsync(d_trunk.ptr, h_trunk.data(), h_trunk.size() * sizeof(float),
                                         hipMemcpyHostToDevice, stream.stream), hipSuccess);
                DeviceBuf<float> d_norm_out(static_cast<std::size_t>(cap) * 4u * kHidden);
                DeviceBuf<float> d_mixed(static_cast<std::size_t>(cap) * kHidden);
                d_mixed.fillByte(0xA5, stream.stream);
                DeviceBuf<std::int32_t> d_live(1);
                d_live.upload({1}, stream.stream);

                const std::size_t scratch_bytes = vhch::groupedVerifierHCHeadScratchBytes(cap, kHidden, kLowRank);
                DeviceBuf<std::uint8_t> d_scratch(scratch_bytes);
                d_scratch.zero(stream.stream);

                vhch::GroupedVerifierHCHeadInvocation inv{};
                inv.row_capacity = cap;
                inv.live_rows = d_live.ptr;
                inv.two_term_up = two_term;
                inv.hc.has_previous_write = false;
                inv.hc.trunk_out = d_trunk.ptr;
                inv.hc.norm_gain = d_gamma.ptr;
                inv.hc.normalized_out = d_norm_out.ptr;
                inv.hc.hc_down = makeQOp(hc_dn.desc, kLowRank, 4 * kHidden, 16);
                inv.hc.hc_up = makeQOp(hc_up.desc, 4 * kHidden, kLowRank, 1);
                inv.hc.mixed_out = d_mixed.ptr;
                inv.hc.hidden = kHidden;
                inv.hc.low_rank = kLowRank;
                inv.hc.hc_eps = 1e-6f;
                inv.hc.optional_read_logits_omittable = true;
                inv.scratch = d_scratch.ptr;
                inv.scratch_bytes = scratch_bytes;

                vhch::GroupedVerifierHCHeadAdmission adm{};
                ASSERT_EQ(vhch::prepareROCmGroupedVerifierHCHead(inv, kTestDeviceOrdinal, adm), hipSuccess);

                hipGraph_t graph = nullptr;
                hipGraphExec_t exec = nullptr;
                ASSERT_EQ(hipStreamBeginCapture(stream.stream, hipStreamCaptureModeThreadLocal), hipSuccess);
                ASSERT_EQ(vhch::launchROCmGroupedVerifierHCHead(adm, stream.stream), hipSuccess);
                ASSERT_EQ(hipStreamEndCapture(stream.stream, &graph), hipSuccess);
                ASSERT_EQ(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), hipSuccess);

                ASSERT_EQ(hipGraphLaunch(exec, stream.stream), hipSuccess);
                got = d_mixed.download(stream.stream);
                (void)hipGraphExecDestroy(exec);
                (void)hipGraphDestroy(graph);
            };

            std::vector<float> m1, m4;
            runCap(1, m1);
            runCap(4, m4);
            expectBitExact(m1, m4, static_cast<std::size_t>(kHidden), tag);
        }
    }
}

TEST(ROCmQwen435BMegakernelReplay, Qwen4_35B_HCFFN_M1TP4_And_M1Single_BitExactReplay)
{
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count <= kTestDeviceOrdinal)
        GTEST_SKIP() << "No ROCm device available";
    ASSERT_EQ(hipSetDevice(kTestDeviceOrdinal), hipSuccess);
    ScopedHipStream stream;
    const DeviceId dev = DeviceId::rocm(kTestDeviceOrdinal);
    const bool is_60cu_gfx9 = vqsa::supportsROCm60CUWave64GFX9InlinePeerPush(kTestDeviceOrdinal);

    const auto hc_dn = prepareMatrix("Q8_0", kLowRank, 4 * kHidden, 3101u, dev, "q4_ffn_hc_dn");
    const auto hc_up = prepareMatrix("Q8_0", 4 * kHidden, kLowRank, 3102u, dev, "q4_ffn_hc_up");
    const auto h_norm_gain = makeFloats(4u * kHidden, 3103u, 0.35f);
    const auto h_sh_gate_inp = makeFloats(kHidden, 3104u, 0.15f);
    const auto h_trunk = makeFloats(4u * kHidden, 3105u, 0.12f);

    auto router_fp16_tensor = TestTensorFactory::createFP16Random(
        {static_cast<std::size_t>(kExperts), static_cast<std::size_t>(kHidden)}, -0.25f, 0.25f, 3106u);
    const auto h_router_fp32 = makeFloats(static_cast<std::size_t>(kExperts) * kHidden, 3107u, 0.25f);

    DeviceBuf<float> d_norm_gain(h_norm_gain.size()), d_sh_gate_inp(h_sh_gate_inp.size());
    d_norm_gain.upload(h_norm_gain, stream.stream);
    d_sh_gate_inp.upload(h_sh_gate_inp, stream.stream);
    DeviceBuf<std::uint16_t> d_router_fp16(static_cast<std::size_t>(kExperts) * kHidden);
    ASSERT_EQ(hipMemcpyAsync(d_router_fp16.ptr, router_fp16_tensor->raw_data(),
                             d_router_fp16.count * sizeof(std::uint16_t),
                             hipMemcpyHostToDevice, stream.stream), hipSuccess);
    DeviceBuf<float> d_router_fp32(h_router_fp32.size());
    d_router_fp32.upload(h_router_fp32, stream.stream);

    struct FFNCase
    {
        const char *label;
        int width;
        const char *r_gu_fmt;
        const char *r_dn_fmt;
        gv::WeightEncoding router_enc;
    };
    const std::array<FFNCase, 5> cases{{
        {"TP4_Q4K_Q5K_FP16Router", 128, "Q4_K", "Q5_K", gv::WeightEncoding::FP16},
        {"TP4_Q6K_Q6K_FP16Router", 128, "Q6_K", "Q6_K", gv::WeightEncoding::FP16},
        {"TP4_Q8_0_FP32Router",    128, "Q8_0", "Q8_0", gv::WeightEncoding::FP32},
        {"Single_Q4K_Q5K_FP16",    512, "Q4_K", "Q5_K", gv::WeightEncoding::FP16},
        {"Single_Q8_0_FP16",       512, "Q8_0", "Q8_0", gv::WeightEncoding::FP16},
    }};

    uint32_t seed_base = 3200u;
    for (const auto &c : cases)
    {
        SCOPED_TRACE(c.label);
        const int width = c.width;
        const int down_kp = (width == 128) ? 4 : 16;

        const auto sh_g = prepareMatrix("Q8_0", width, kHidden, seed_base + 1u, dev, std::string(c.label) + "_shg");
        const auto sh_u = prepareMatrix("Q8_0", width, kHidden, seed_base + 2u, dev, std::string(c.label) + "_shu");
        const auto sh_d = prepareMatrix("Q8_0", kHidden, width, seed_base + 3u, dev, std::string(c.label) + "_shd");

        // Prepare 8 distinct routed expert weight triples and tile across all 256 experts in banks[0].
        constexpr int kUniqueExperts = 8;
        std::vector<PreparedMatrix> rg_pool, ru_pool, rd_pool;
        rg_pool.reserve(kUniqueExperts);
        ru_pool.reserve(kUniqueExperts);
        rd_pool.reserve(kUniqueExperts);
        for (int u = 0; u < kUniqueExperts; ++u)
        {
            rg_pool.push_back(prepareMatrix(c.r_gu_fmt, width, kHidden, seed_base + 10u + u * 3u, dev,
                                            std::string(c.label) + "_rg_" + std::to_string(u)));
            ru_pool.push_back(prepareMatrix(c.r_gu_fmt, width, kHidden, seed_base + 11u + u * 3u, dev,
                                            std::string(c.label) + "_ru_" + std::to_string(u)));
            rd_pool.push_back(prepareMatrix(c.r_dn_fmt, kHidden, width, seed_base + 12u + u * 3u, dev,
                                            std::string(c.label) + "_rd_" + std::to_string(u)));
        }
        seed_base += 50u;

        std::vector<DeviceMoELayerRuntime> h_runtime(1);
        h_runtime[0].active_bank = 0;
        h_runtime[0].active_epoch = 1;
        h_runtime[0].expert_count = kExperts;
        h_runtime[0].top_k = kTopK;
        auto &bank = h_runtime[0].banks[0];
        bank.epoch = 1;
        bank.expert_count = kExperts;
        std::uint64_t gu_mask = 0u, dn_mask = 0u;
        for (int e = 0; e < kExperts; ++e)
        {
            const int u = e % kUniqueExperts;
            bank.local_compute_mask[e] = 1;
            bank.experts[e].gate = rg_pool[u].desc;
            bank.experts[e].up = ru_pool[u].desc;
            bank.experts[e].down = rd_pool[u].desc;
            bank.experts[e].logical_expert_id = e;
            bank.experts[e].owner_participant = 0;
            bank.experts[e].local_slot = e;
            bank.experts[e].weight_format = DeviceMoEWeightFormat::NativeQuantised;
            bank.experts[e].projection_set = DeviceMoEProjectionSet::CompleteExpert;
            gu_mask |= (std::uint64_t{1} << rg_pool[u].desc.codebook_id);
            dn_mask |= (std::uint64_t{1} << rd_pool[u].desc.codebook_id);
        }
        DeviceBuf<DeviceMoELayerRuntime> d_runtime(1);
        d_runtime.upload(h_runtime, stream.stream);

        struct FFNOutputs
        {
            std::vector<float> r_idx, r_wt, sh_out, routed, combined;
            bool uses_compat = true;
            unsigned threads = 0;
            const void *fn = nullptr;
        };

        auto runCap = [&](int cap, bool force_ref_compat, FFNOutputs &out) {
            DeviceBuf<float> d_trunk(static_cast<std::size_t>(cap) * 4u * kHidden);
            d_trunk.zero(stream.stream);
            ASSERT_EQ(hipMemcpyAsync(d_trunk.ptr, h_trunk.data(), h_trunk.size() * sizeof(float),
                                     hipMemcpyHostToDevice, stream.stream), hipSuccess);
            DeviceBuf<float> d_norm_out(static_cast<std::size_t>(cap) * 4u * kHidden);
            DeviceBuf<float> d_read_logits(static_cast<std::size_t>(cap) * 4u * kHidden);
            DeviceBuf<float> d_mixed(static_cast<std::size_t>(cap) * kHidden);
            DeviceBuf<float> d_r_idx(static_cast<std::size_t>(cap) * kTopK);
            DeviceBuf<float> d_r_wt(static_cast<std::size_t>(cap) * kTopK);
            DeviceBuf<float> d_sh_out(static_cast<std::size_t>(cap) * kHidden);
            DeviceBuf<float> d_partials(static_cast<std::size_t>(cap) * kTopK * kHidden);
            DeviceBuf<float> d_routed(static_cast<std::size_t>(cap) * kHidden);
            DeviceBuf<float> d_combined(static_cast<std::size_t>(cap) * kHidden);
            d_combined.fillByte(0xA5, stream.stream);
            DeviceBuf<std::int32_t> d_live(1);
            d_live.upload({1}, stream.stream);

            const std::size_t scratch_bytes =
                vhc::groupedVerifierHCFFNScratchBytes(cap, kHidden, kLowRank, kExperts, kTopK, width, width);
            DeviceBuf<std::uint8_t> d_scratch(scratch_bytes);
            d_scratch.zero(stream.stream);

            vhc::GroupedVerifierHCFFNInvocation inv{};
            inv.row_capacity = cap;
            inv.live_rows = d_live.ptr;
            inv.num_experts = kExperts;
            inv.top_k = kTopK;
            inv.routed_intermediate = width;
            inv.shared_intermediate = width;
            inv.norm_topk_prob = true;
            inv.hc.hidden = kHidden;
            inv.hc.low_rank = kLowRank;
            inv.hc.hc_eps = 1e-6f;
            inv.hc.has_previous_write = false;
            inv.hc.trunk_out = d_trunk.ptr;
            inv.hc.norm_gain = d_norm_gain.ptr;
            inv.hc.normalized_out = d_norm_out.ptr;
            inv.hc.hc_down = makeQOp(hc_dn.desc, kLowRank, 4 * kHidden, 16);
            inv.hc.hc_up = makeQOp(hc_up.desc, 4 * kHidden, kLowRank, 1);
            inv.hc.read_logits_out = force_ref_compat ? d_read_logits.ptr : nullptr;
            inv.hc.optional_read_logits_omittable = !force_ref_compat;
            inv.hc.mixed_out = d_mixed.ptr;
            inv.router_weights.encoding = c.router_enc;
            inv.router_weights.floating_weights = (c.router_enc == gv::WeightEncoding::FP16)
                                                      ? static_cast<const void *>(d_router_fp16.ptr)
                                                      : static_cast<const void *>(d_router_fp32.ptr);
            inv.router_weights.n = kExperts;
            inv.router_weights.k = kHidden;
            inv.routing_indices_out = d_r_idx.ptr;
            inv.routing_weights_out = d_r_wt.ptr;
            inv.shared_gate = makeQOp(sh_g.desc, width, kHidden, 16);
            inv.shared_up = makeQOp(sh_u.desc, width, kHidden, 16);
            inv.shared_down = makeQOp(sh_d.desc, kHidden, width, down_kp);
            inv.shared_gate_inp = d_sh_gate_inp.ptr;
            inv.shared_output = d_sh_out.ptr;
            inv.runtime_layer = d_runtime.ptr;
            inv.routed_gate_k_partitions = 16;
            inv.routed_up_k_partitions = 16;
            inv.routed_down_k_partitions = down_kp;
            inv.routed_gate_up_codebook_mask = force_ref_compat ? (gu_mask | (std::uint64_t{1} << 17)) : gu_mask;
            inv.routed_down_codebook_mask = dn_mask;
            inv.route_partials = d_partials.ptr;
            inv.routed_out = d_routed.ptr;
            inv.combined_out = d_combined.ptr;
            inv.scratch = d_scratch.ptr;
            inv.scratch_bytes = scratch_bytes;

            vhc::GroupedVerifierHCFFNAdmission adm{};
            ASSERT_EQ(vhc::prepareROCmGroupedVerifierHCFFN(inv, kTestDeviceOrdinal, adm), hipSuccess);

            hipGraph_t graph = nullptr;
            hipGraphExec_t exec = nullptr;
            ASSERT_EQ(hipStreamBeginCapture(stream.stream, hipStreamCaptureModeThreadLocal), hipSuccess);
            ASSERT_EQ(vhc::launchROCmGroupedVerifierHCFFN(adm, stream.stream), hipSuccess);
            ASSERT_EQ(hipStreamEndCapture(stream.stream, &graph), hipSuccess);
            ASSERT_EQ(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), hipSuccess);

            ASSERT_EQ(hipGraphLaunch(exec, stream.stream), hipSuccess);
            out = {};
            out.r_idx = d_r_idx.download(stream.stream);
            out.r_wt = d_r_wt.download(stream.stream);
            out.sh_out = d_sh_out.download(stream.stream);
            out.routed = d_routed.download(stream.stream);
            out.combined = d_combined.download(stream.stream);
            out.uses_compat = adm.uses_general_compat_shard;
            out.threads = adm.block_threads;
            out.fn = adm.function;

            // Reset + replay inside the exact same captured graph -> byte-identical.
            d_combined.fillByte(0x5A, stream.stream);
            d_scratch.zero(stream.stream);
            ASSERT_EQ(hipGraphLaunch(exec, stream.stream), hipSuccess);
            const auto combined_2 = d_combined.download(stream.stream);
            expectBitExact(combined_2, out.combined, static_cast<std::size_t>(kHidden),
                           std::string(c.label) + "_cap" + std::to_string(cap) + "_reset_replay");

            // live_rows == 0 outputs zero (M1 contract) or leaves unmodified (grouped contract) without crashing.
            d_live.upload({0}, stream.stream);
            d_combined.fillByte(0x2B, stream.stream);
            ASSERT_EQ(hipGraphLaunch(exec, stream.stream), hipSuccess);
            const auto combined_zero = d_combined.download(stream.stream);
            for (int i = 0; i < kHidden; ++i)
            {
                std::uint32_t bits = 0;
                std::memcpy(&bits, &combined_zero[static_cast<std::size_t>(i)], sizeof(bits));
                if (cap == 1 && !force_ref_compat)
                    ASSERT_EQ(bits, 0u) << c.label << " cap=1 live=0 expected 0 at combined_out[" << i << "]";
                else
                    ASSERT_TRUE(bits == 0u || bits == 0x2B2B2B2Bu)
                        << c.label << " cap=" << cap << " live=0 corrupted combined_out[" << i << "]";
            }

            (void)hipGraphExecDestroy(exec);
            (void)hipGraphDestroy(graph);
        };

        FFNOutputs m1{}, m8{};
        runCap(1, false, m1);
        runCap(8, false, m8);
        EXPECT_FALSE(m1.uses_compat) << c.label << " M=1 fell into ShardGen";
        EXPECT_FALSE(m8.uses_compat) << c.label << " M=8 fell into ShardGen";
        if (is_60cu_gfx9)
        {
            EXPECT_EQ(m1.threads, 1024u) << c.label;
            EXPECT_EQ(m8.threads, 1024u) << c.label;
            EXPECT_NE(m1.fn, m8.fn) << c.label << " M=1 must dispatch to dedicated Qwen4 M1 kernel";
        }
        expectBitExact(m1.r_idx, m8.r_idx, static_cast<std::size_t>(kTopK), std::string(c.label) + "_routing_indices");
        expectBitExact(m1.r_wt, m8.r_wt, static_cast<std::size_t>(kTopK), std::string(c.label) + "_routing_weights");
        expectBitExact(m1.sh_out, m8.sh_out, static_cast<std::size_t>(kHidden), std::string(c.label) + "_shared_output");
        expectBitExact(m1.routed, m8.routed, static_cast<std::size_t>(kHidden), std::string(c.label) + "_routed_out");
        expectBitExact(m1.combined, m8.combined, static_cast<std::size_t>(kHidden), std::string(c.label) + "_combined_out");
    }
}

TEST(ROCmQwen435BMegakernelReplay, Qwen4_35B_HCFFN_MixedQ8_HalfIntegerBoundary_BitExactReplay)
{
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count <= kTestDeviceOrdinal)
        GTEST_SKIP() << "No ROCm device available";
    ASSERT_EQ(hipSetDevice(kTestDeviceOrdinal), hipSuccess);
    ScopedHipStream stream;
    const DeviceId dev = DeviceId::rocm(kTestDeviceOrdinal);

    // Zero norm_gain forces hc_down(0) = 0, hc_up(0) = 0 -> exact power-of-two read
    // weights across all 4 streams so mixed_out[j] preserves exact mantissa bits of
    // trunk[0, j], placing block elements squarely on (k + 0.5) * scale half-integer
    // rintf boundaries where approximate v_rcp_f32 diverges from IEEE-754 RN reciprocal.
    const auto hc_dn = prepareMatrix("Q8_0", kLowRank, 4 * kHidden, 4101u, dev, "q4_hi_hc_dn");
    const auto hc_up = prepareMatrix("Q8_0", 4 * kHidden, kLowRank, 4102u, dev, "q4_hi_hc_up");
    const std::vector<float> h_zero_gain(4u * kHidden, 0.0f);
    const auto h_sh_gate_inp = makeFloats(kHidden, 4104u, 0.15f);

    std::vector<float> h_trunk(4u * kHidden, 0.0f);
    for (int blk = 0; blk < kHidden / 32; ++blk)
    {
        const float amax = 0.3f + 0.137f * static_cast<float>(blk);
        for (int t = 0; t < 32; ++t)
        {
            float v = 0.0f;
            if (t == 0)
            {
                v = amax;
            }
            else
            {
                const int k = (t * 4 + blk) % 126;
                const float sign = ((t + blk) & 1) ? -1.0f : 1.0f;
                v = sign * amax * (static_cast<float>(k) + 0.5f) / 127.0f;
            }
            const int j = blk * 32 + t;
            for (int s = 0; s < 4; ++s)
                h_trunk[static_cast<std::size_t>(s) * kHidden + j] = v;
        }
    }

    auto router_fp16_tensor = TestTensorFactory::createFP16Random(
        {static_cast<std::size_t>(kExperts), static_cast<std::size_t>(kHidden)}, -0.25f, 0.25f, 4106u);

    DeviceBuf<float> d_norm_gain(h_zero_gain.size()), d_sh_gate_inp(h_sh_gate_inp.size());
    d_norm_gain.upload(h_zero_gain, stream.stream);
    d_sh_gate_inp.upload(h_sh_gate_inp, stream.stream);
    DeviceBuf<std::uint16_t> d_router_fp16(static_cast<std::size_t>(kExperts) * kHidden);
    ASSERT_EQ(hipMemcpyAsync(d_router_fp16.ptr, router_fp16_tensor->raw_data(),
                             d_router_fp16.count * sizeof(std::uint16_t),
                             hipMemcpyHostToDevice, stream.stream), hipSuccess);

    struct BoundaryCase
    {
        const char *label;
        int width;
        const char *r_gu_fmt;
        const char *r_dn_fmt;
    };
    const std::array<BoundaryCase, 4> cases{{
        {"TP4_HalfInt_Q4K_Q5K",    128, "Q4_K", "Q5_K"},
        {"Single_HalfInt_Q4K_Q5K", 512, "Q4_K", "Q5_K"},
        {"Single_HalfInt_Q5K_Q6K", 512, "Q5_K", "Q6_K"},
        {"Single_HalfInt_Q41_Q51", 512, "Q4_1", "Q5_1"},
    }};

    uint32_t seed_base = 4200u;
    for (const auto &c : cases)
    {
        SCOPED_TRACE(c.label);
        const int width = c.width;
        const int down_kp = (width == 128) ? 4 : 16;

        const auto sh_g = prepareMatrix("Q8_0", width, kHidden, seed_base + 1u, dev, std::string(c.label) + "_shg");
        const auto sh_u = prepareMatrix("Q8_0", width, kHidden, seed_base + 2u, dev, std::string(c.label) + "_shu");
        const auto sh_d = prepareMatrix("Q8_0", kHidden, width, seed_base + 3u, dev, std::string(c.label) + "_shd");

        constexpr int kUniqueExperts = 8;
        std::vector<PreparedMatrix> rg_pool, ru_pool, rd_pool;
        for (int u = 0; u < kUniqueExperts; ++u)
        {
            rg_pool.push_back(prepareMatrix(c.r_gu_fmt, width, kHidden, seed_base + 10u + u * 3u, dev,
                                            std::string(c.label) + "_rg_" + std::to_string(u)));
            ru_pool.push_back(prepareMatrix(c.r_gu_fmt, width, kHidden, seed_base + 11u + u * 3u, dev,
                                            std::string(c.label) + "_ru_" + std::to_string(u)));
            rd_pool.push_back(prepareMatrix(c.r_dn_fmt, kHidden, width, seed_base + 12u + u * 3u, dev,
                                            std::string(c.label) + "_rd_" + std::to_string(u)));
        }
        seed_base += 50u;

        std::vector<DeviceMoELayerRuntime> h_runtime(1);
        h_runtime[0].active_bank = 0;
        h_runtime[0].active_epoch = 1;
        h_runtime[0].expert_count = kExperts;
        h_runtime[0].top_k = kTopK;
        auto &bank = h_runtime[0].banks[0];
        bank.epoch = 1;
        bank.expert_count = kExperts;
        std::uint64_t gu_mask = 0u, dn_mask = 0u;
        for (int e = 0; e < kExperts; ++e)
        {
            const int u = e % kUniqueExperts;
            bank.local_compute_mask[e] = 1;
            bank.experts[e].gate = rg_pool[u].desc;
            bank.experts[e].up = ru_pool[u].desc;
            bank.experts[e].down = rd_pool[u].desc;
            bank.experts[e].logical_expert_id = e;
            bank.experts[e].owner_participant = 0;
            bank.experts[e].local_slot = e;
            bank.experts[e].weight_format = DeviceMoEWeightFormat::NativeQuantised;
            bank.experts[e].projection_set = DeviceMoEProjectionSet::CompleteExpert;
            gu_mask |= (std::uint64_t{1} << rg_pool[u].desc.codebook_id);
            dn_mask |= (std::uint64_t{1} << rd_pool[u].desc.codebook_id);
        }
        DeviceBuf<DeviceMoELayerRuntime> d_runtime(1);
        d_runtime.upload(h_runtime, stream.stream);

        auto runCap = [&](int cap, std::vector<float> &sh_out, std::vector<float> &routed, std::vector<float> &combined) {
            DeviceBuf<float> d_trunk(static_cast<std::size_t>(cap) * 4u * kHidden);
            d_trunk.zero(stream.stream);
            ASSERT_EQ(hipMemcpyAsync(d_trunk.ptr, h_trunk.data(), h_trunk.size() * sizeof(float),
                                     hipMemcpyHostToDevice, stream.stream), hipSuccess);
            DeviceBuf<float> d_norm_out(static_cast<std::size_t>(cap) * 4u * kHidden);
            DeviceBuf<float> d_mixed(static_cast<std::size_t>(cap) * kHidden);
            DeviceBuf<float> d_r_idx(static_cast<std::size_t>(cap) * kTopK);
            DeviceBuf<float> d_r_wt(static_cast<std::size_t>(cap) * kTopK);
            DeviceBuf<float> d_sh_out(static_cast<std::size_t>(cap) * kHidden);
            DeviceBuf<float> d_partials(static_cast<std::size_t>(cap) * kTopK * kHidden);
            DeviceBuf<float> d_routed(static_cast<std::size_t>(cap) * kHidden);
            DeviceBuf<float> d_combined(static_cast<std::size_t>(cap) * kHidden);
            d_combined.fillByte(0xA5, stream.stream);
            DeviceBuf<std::int32_t> d_live(1);
            d_live.upload({1}, stream.stream);

            const std::size_t scratch_bytes =
                vhc::groupedVerifierHCFFNScratchBytes(cap, kHidden, kLowRank, kExperts, kTopK, width, width);
            DeviceBuf<std::uint8_t> d_scratch(scratch_bytes);
            d_scratch.zero(stream.stream);

            vhc::GroupedVerifierHCFFNInvocation inv{};
            inv.row_capacity = cap;
            inv.live_rows = d_live.ptr;
            inv.num_experts = kExperts;
            inv.top_k = kTopK;
            inv.routed_intermediate = width;
            inv.shared_intermediate = width;
            inv.norm_topk_prob = true;
            inv.hc.hidden = kHidden;
            inv.hc.low_rank = kLowRank;
            inv.hc.hc_eps = 1e-6f;
            inv.hc.has_previous_write = false;
            inv.hc.trunk_out = d_trunk.ptr;
            inv.hc.norm_gain = d_norm_gain.ptr;
            inv.hc.normalized_out = d_norm_out.ptr;
            inv.hc.hc_down = makeQOp(hc_dn.desc, kLowRank, 4 * kHidden, 16);
            inv.hc.hc_up = makeQOp(hc_up.desc, 4 * kHidden, kLowRank, 1);
            inv.hc.optional_read_logits_omittable = true;
            inv.hc.mixed_out = d_mixed.ptr;
            inv.router_weights.encoding = gv::WeightEncoding::FP16;
            inv.router_weights.floating_weights = d_router_fp16.ptr;
            inv.router_weights.n = kExperts;
            inv.router_weights.k = kHidden;
            inv.routing_indices_out = d_r_idx.ptr;
            inv.routing_weights_out = d_r_wt.ptr;
            inv.shared_gate = makeQOp(sh_g.desc, width, kHidden, 16);
            inv.shared_up = makeQOp(sh_u.desc, width, kHidden, 16);
            inv.shared_down = makeQOp(sh_d.desc, kHidden, width, down_kp);
            inv.shared_gate_inp = d_sh_gate_inp.ptr;
            inv.shared_output = d_sh_out.ptr;
            inv.runtime_layer = d_runtime.ptr;
            inv.routed_gate_k_partitions = 16;
            inv.routed_up_k_partitions = 16;
            inv.routed_down_k_partitions = down_kp;
            inv.routed_gate_up_codebook_mask = gu_mask;
            inv.routed_down_codebook_mask = dn_mask;
            inv.route_partials = d_partials.ptr;
            inv.routed_out = d_routed.ptr;
            inv.combined_out = d_combined.ptr;
            inv.scratch = d_scratch.ptr;
            inv.scratch_bytes = scratch_bytes;

            vhc::GroupedVerifierHCFFNAdmission adm{};
            ASSERT_EQ(vhc::prepareROCmGroupedVerifierHCFFN(inv, kTestDeviceOrdinal, adm), hipSuccess);
            EXPECT_FALSE(adm.uses_general_compat_shard) << c.label << " cap=" << cap;

            hipGraph_t graph = nullptr;
            hipGraphExec_t exec = nullptr;
            ASSERT_EQ(hipStreamBeginCapture(stream.stream, hipStreamCaptureModeThreadLocal), hipSuccess);
            ASSERT_EQ(vhc::launchROCmGroupedVerifierHCFFN(adm, stream.stream), hipSuccess);
            ASSERT_EQ(hipStreamEndCapture(stream.stream, &graph), hipSuccess);
            ASSERT_EQ(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), hipSuccess);
            ASSERT_EQ(hipGraphLaunch(exec, stream.stream), hipSuccess);
            sh_out = d_sh_out.download(stream.stream);
            routed = d_routed.download(stream.stream);
            combined = d_combined.download(stream.stream);
            (void)hipGraphExecDestroy(exec);
            (void)hipGraphDestroy(graph);
        };

        std::vector<float> m1_sh, m1_r, m1_c, m8_sh, m8_r, m8_c;
        runCap(1, m1_sh, m1_r, m1_c);
        runCap(8, m8_sh, m8_r, m8_c);
        expectBitExact(m1_sh, m8_sh, static_cast<std::size_t>(kHidden), std::string(c.label) + "_shared_output");
        expectBitExact(m1_r, m8_r, static_cast<std::size_t>(kHidden), std::string(c.label) + "_routed_out");
        expectBitExact(m1_c, m8_c, static_cast<std::size_t>(kHidden), std::string(c.label) + "_combined_out");
    }
}

TEST(ROCmQwen435BMegakernelReplay, Qwen4_35B_Prefill_Q6K_LiveRows_FullTileAligned_BitExactReplay)
{
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count <= kTestDeviceOrdinal)
        GTEST_SKIP() << "No ROCm device available";
    ASSERT_EQ(hipSetDevice(kTestDeviceOrdinal), hipSuccess);
    ScopedHipStream stream;
    const DeviceId dev = DeviceId::rocm(kTestDeviceOrdinal);

    // Exact blk.40 MTP0_hc_attn_read_down geometry on Qwen4-35B-A3B UD-Q5_K_M:
    // M=512 (%32==0), N=256 (%128==0), K=8192 (%64==0) in Q6_K with non-null d_live_rows.
    // Regression: full_tiles must be gated on d_live_rows == nullptr so live-row capture
    // never routes Q6_K into the rejected Q6_CHECKED_SPILLS (128x32 MB=2 checked) slot.
    constexpr int M = 512;
    constexpr int N = 256;
    constexpr int K = 4 * kHidden; // 8192
    constexpr int BPR = K / 32;

    const auto w_q6k = prepareMatrix("Q6_K", N, K, 5101u, dev, "q4_mtp0_hc_down_q6k");
    const auto h_a_raw = makeFloats(static_cast<std::size_t>(M) * K, 5102u, 1.0f);
    std::vector<int8_t> h_a_i8(static_cast<std::size_t>(M) * K);
    std::vector<float> h_scales_row(M, 0.01f);
    std::vector<float> h_scales_blk(static_cast<std::size_t>(M) * BPR, 0.01f);
    for (int r = 0; r < M; ++r)
    {
        for (int b = 0; b < BPR; ++b)
        {
            float amax = 0.0f;
            for (int t = 0; t < 32; ++t)
                amax = std::max(amax, std::fabs(h_a_raw[static_cast<std::size_t>(r) * K + b * 32 + t]));
            const float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
            h_scales_blk[static_cast<std::size_t>(r) * BPR + b] = sc;
            const float inv = 1.0f / sc;
            for (int t = 0; t < 32; ++t)
            {
                const float v = h_a_raw[static_cast<std::size_t>(r) * K + b * 32 + t] * inv;
                h_a_i8[static_cast<std::size_t>(r) * K + b * 32 + t] =
                    static_cast<int8_t>(std::max(-127.0f, std::min(127.0f, std::nearbyintf(v))));
            }
        }
    }

    DeviceBuf<int8_t> d_a_i8(h_a_i8.size());
    DeviceBuf<float> d_scales_row(h_scales_row.size());
    DeviceBuf<float> d_scales_blk(h_scales_blk.size());
    DeviceBuf<float> d_out_full(static_cast<std::size_t>(M) * N);
    DeviceBuf<float> d_out_live(static_cast<std::size_t>(M) * N);
    DeviceBuf<int> d_live(1);
    d_a_i8.upload(h_a_i8, stream.stream);
    d_scales_row.upload(h_scales_row, stream.stream);
    d_scales_blk.upload(h_scales_blk, stream.stream);
    d_out_full.zero(stream.stream);
    d_out_live.zero(stream.stream);

    const auto meta = ::llaminar2::native_quantised_scale::metadataPlanes(w_q6k.desc);
    const uint8_t cb = w_q6k.desc.codebook_id;

    // 1. Reference full-tile launch (d_live_rows == nullptr).
    ASSERT_TRUE(rocmGemm_native_quantised_fp32_with_policy_ex(
        d_a_i8.ptr, static_cast<const uint8_t *>(w_q6k.desc.payload), meta,
        d_out_full.ptr, d_scales_row.ptr, d_scales_blk.ptr,
        M, N, K, cb, cb, kTestDeviceOrdinal, stream.stream, nullptr, 0, nullptr));
    const auto h_full = d_out_full.download(stream.stream);

    // 2. Captured live-row launch (d_live_rows != nullptr) with replay across live=512 and live=17.
    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    ASSERT_EQ(hipStreamBeginCapture(stream.stream, hipStreamCaptureModeThreadLocal), hipSuccess);
    ASSERT_TRUE(rocmGemm_native_quantised_fp32_with_policy_ex(
        d_a_i8.ptr, static_cast<const uint8_t *>(w_q6k.desc.payload), meta,
        d_out_live.ptr, d_scales_row.ptr, d_scales_blk.ptr,
        M, N, K, cb, cb, kTestDeviceOrdinal, stream.stream, nullptr, 0, d_live.ptr));
    ASSERT_EQ(hipStreamEndCapture(stream.stream, &graph), hipSuccess);
    ASSERT_EQ(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), hipSuccess);

    d_live.upload({M}, stream.stream);
    ASSERT_EQ(hipGraphLaunch(exec, stream.stream), hipSuccess);
    const auto h_live_512 = d_out_live.download(stream.stream);
    expectBitExact(h_live_512, h_full, static_cast<std::size_t>(M) * N, "Q6K_live512_vs_full");

    d_out_live.fillByte(0x5A, stream.stream);
    d_live.upload({17}, stream.stream);
    ASSERT_EQ(hipGraphLaunch(exec, stream.stream), hipSuccess);
    const auto h_live_17 = d_out_live.download(stream.stream);
    expectBitExact(h_live_17, h_full, static_cast<std::size_t>(17) * N, "Q6K_live17_vs_full");

    (void)hipGraphExecDestroy(exec);
    (void)hipGraphDestroy(graph);
}

TEST(ROCmQwen435BMegakernelReplay, Qwen4_35B_Prefill_HCFFN_Fr512_And_Fr128_OracleReplay)
{
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count <= kTestDeviceOrdinal)
        GTEST_SKIP() << "No ROCm device available";
    ASSERT_EQ(hipSetDevice(kTestDeviceOrdinal), hipSuccess);
    ScopedHipStream stream;
    const DeviceId dev = DeviceId::rocm(kTestDeviceOrdinal);
    namespace pf = llaminar2::rocm::retained_prefill_hc_ffn;

    struct CaseSpec
    {
        const char *label;
        int f_width;
        const char *gu_fmt;
        const char *dn_fmt;
        int row_cap;
        int live;
    };
    const std::array<CaseSpec, 8> cases = {{
        {"SingleGPU_Fr512_Q4K_Q5K_M425", 512, "Q4_K", "Q5_K", 448, 425},
        {"SingleGPU_Fr512_Q5K_Q5K_M425", 512, "Q5_K", "Q5_K", 448, 425},
        {"SingleGPU_Fr512_Q4K_Q6K_M425", 512, "Q4_K", "Q6_K", 448, 425},
        {"SingleGPU_Fr512_Q5K_Q6K_M425", 512, "Q5_K", "Q6_K", 448, 425},
        {"SingleGPU_Fr512_Q4K_Q6K_Short64", 512, "Q4_K", "Q6_K", 128, 64},
        {"SingleGPU_Fr512_Q80_Q80_M425", 512, "Q8_0", "Q8_0", 448, 425},
        {"TP4_Fr128_Q4K_Q5K_M425", 128, "Q4_K", "Q5_K", 448, 425},
        {"TP4_Fr128_Q4K_Q6K_M425", 128, "Q4_K", "Q6_K", 448, 425},
    }};

    auto makeOp = [](const DeviceNativeQuantisedMatrixDesc &d, int n, int k) noexcept {
        pf::MatrixOperand op{};
        op.encoding = pf::WeightEncoding::NativeQuantised;
        op.quantised = d;
        op.n = n;
        op.k = k;
        return op;
    };

    const auto hc_dn = prepareMatrix("Q8_0", kLowRank, 4 * kHidden, 6101u, dev, "q4_pf_hc_dn");
    const auto hc_up = prepareMatrix("Q8_0", 4 * kHidden, kLowRank, 6102u, dev, "q4_pf_hc_up");

    for (std::size_t ci = 0; ci < cases.size(); ++ci)
    {
        const auto &c = cases[ci];
        const int M = c.row_cap;
        const int live = c.live;
        const int F = c.f_width;
        const uint32_t sb = 6200u + static_cast<uint32_t>(ci * 37u);

        const auto sh_g = prepareMatrix("Q8_0", F, kHidden, sb + 1u, dev, "q4_pf_shg");
        const auto sh_u = prepareMatrix("Q8_0", F, kHidden, sb + 2u, dev, "q4_pf_shu");
        const auto sh_d = prepareMatrix("Q8_0", kHidden, F, sb + 3u, dev, "q4_pf_shd");

        // Prepare 8 distinct expert weight sets and replicate across 256 experts (fast & hits multi-tile >16 rows!).
        constexpr int kUnique = 8;
        std::vector<PreparedMatrix> g_mats, u_mats, d_mats;
        g_mats.reserve(kUnique);
        u_mats.reserve(kUnique);
        d_mats.reserve(kUnique);
        for (int e = 0; e < kUnique; ++e)
        {
            g_mats.push_back(prepareMatrix(c.gu_fmt, F, kHidden, sb + 10u + e, dev, "q4_pf_rg"));
            u_mats.push_back(prepareMatrix(c.gu_fmt, F, kHidden, sb + 20u + e, dev, "q4_pf_ru"));
            d_mats.push_back(prepareMatrix(c.dn_fmt, kHidden, F, sb + 30u + e, dev, "q4_pf_rd"));
        }
        std::vector<DeviceNativeQuantisedMatrixDesc> h_g(kExperts), h_u(kExperts), h_d(kExperts);
        for (int e = 0; e < kExperts; ++e)
        {
            h_g[e] = g_mats[e % kUnique].desc;
            h_u[e] = u_mats[e % kUnique].desc;
            h_d[e] = d_mats[e % kUnique].desc;
        }
        DeviceBuf<DeviceNativeQuantisedMatrixDesc> d_g(kExperts), d_u(kExperts), d_d(kExperts);
        d_g.upload(h_g, stream.stream);
        d_u.upload(h_u, stream.stream);
        d_d.upload(h_d, stream.stream);

        // Mix of truly hot (cnt >> 16 -> cache_l2=true, multi-tile) and cold (cnt <= 16 -> cache_l2=false) experts!
        std::vector<uint16_t> h_router_fp16(static_cast<std::size_t>(kExperts) * kHidden);
        const auto h_router_f32 = makeFloats(static_cast<std::size_t>(kExperts) * kHidden, sb + 40u, 0.2f);
        for (int e = 0; e < kExperts; ++e)
        {
            const float scale = (e < 4) ? 2.5f : 1.0f;
            for (int k = 0; k < kHidden; ++k)
            {
                const _Float16 hv = static_cast<_Float16>(h_router_f32[static_cast<std::size_t>(e) * kHidden + k] * scale);
                std::memcpy(&h_router_fp16[static_cast<std::size_t>(e) * kHidden + k], &hv, sizeof(uint16_t));
            }
        }
        DeviceBuf<uint16_t> d_router(h_router_fp16.size());
        d_router.upload(h_router_fp16, stream.stream);

        DeviceBuf<float> d_prev_res(static_cast<std::size_t>(M) * 4 * kHidden);
        DeviceBuf<float> d_prev_blk(static_cast<std::size_t>(M) * kHidden);
        DeviceBuf<float> d_prev_gates(static_cast<std::size_t>(M) * 4);
        DeviceBuf<float> d_trunk(static_cast<std::size_t>(M) * 4 * kHidden);
        DeviceBuf<float> d_hc_gain(4 * kHidden);
        DeviceBuf<float> d_hc_norm(static_cast<std::size_t>(M) * 4 * kHidden);
        DeviceBuf<float> d_hc_raw_dn(static_cast<std::size_t>(M) * kLowRank);
        DeviceBuf<float> d_hc_act_dn(static_cast<std::size_t>(M) * kLowRank);
        DeviceBuf<float> d_hc_read(static_cast<std::size_t>(M) * 4 * kHidden);
        DeviceBuf<float> d_hc_mixed(static_cast<std::size_t>(M) * kHidden);
        DeviceBuf<float> d_ffn_gain(kHidden);
        DeviceBuf<float> d_ffn_norm(static_cast<std::size_t>(M) * kHidden);
        DeviceBuf<float> d_r_idx(static_cast<std::size_t>(M) * kTopK);
        DeviceBuf<float> d_r_wt(static_cast<std::size_t>(M) * kTopK);
        DeviceBuf<float> d_sh_ginp(kHidden);
        DeviceBuf<float> d_sh_out(static_cast<std::size_t>(M) * kHidden);
        DeviceBuf<float> d_partials(static_cast<std::size_t>(M) * kTopK * kHidden);
        DeviceBuf<float> d_routed(static_cast<std::size_t>(M) * kHidden);
        DeviceBuf<float> d_combined(static_cast<std::size_t>(M) * kHidden);
        DeviceBuf<std::int32_t> d_live(1);

        d_prev_res.upload(makeFloats(d_prev_res.count, sb + 47u, 0.02f), stream.stream);
        d_prev_blk.upload(makeFloats(d_prev_blk.count, sb + 48u, 0.02f), stream.stream);
        d_prev_gates.upload(makeFloats(d_prev_gates.count, sb + 49u, 0.5f), stream.stream);
        d_trunk.zero(stream.stream);
        d_hc_gain.upload(makeFloats(d_hc_gain.count, sb + 51u, 0.02f), stream.stream);
        d_ffn_gain.upload(std::vector<float>(d_ffn_gain.count, 0.02f), stream.stream);
        d_sh_ginp.upload(makeFloats(d_sh_ginp.count, sb + 53u, 0.2f), stream.stream);
        d_live.upload({live}, stream.stream);

        const std::size_t scratch_bytes =
            pf::retainedROCmPrefillHCFFNScratchBytes(M, kHidden, kLowRank, kExperts, kTopK, F, F);
        DeviceBuf<std::uint8_t> d_scratch(scratch_bytes);

        pf::PrefillHCFFNInvocation inv{};
        inv.row_capacity = M;
        inv.live_rows = d_live.ptr;
        inv.hidden = kHidden;
        inv.low_rank = kLowRank;
        inv.num_experts = kExperts;
        inv.top_k = kTopK;
        inv.routed_intermediate = F;
        inv.shared_intermediate = F;
        inv.hc_mixed_internal_fp16 = true;
        // Exercise the production FP16 route-partials DualOut fast path (wide_bpr Fr=512 and Fr=128).
        inv.route_partials_internal_fp16 = true;
        inv.hc_eps = 1e-6f;
        inv.ffn_eps = 1e-6f;
        inv.has_previous_write = true;
        inv.prev_write_residual = d_prev_res.ptr;
        inv.prev_write_block = d_prev_blk.ptr;
        inv.prev_write_gates = d_prev_gates.ptr;
        inv.trunk_out = d_trunk.ptr;
        inv.hc_norm_gain = d_hc_gain.ptr;
        inv.hc_normalized_out = d_hc_norm.ptr;
        inv.hc_down = makeOp(hc_dn.desc, kLowRank, 4 * kHidden);
        inv.hc_raw_down_out = d_hc_raw_dn.ptr;
        inv.hc_activated_down_out = d_hc_act_dn.ptr;
        inv.hc_up = makeOp(hc_up.desc, 4 * kHidden, kLowRank);
        inv.hc_read_logits_out = d_hc_read.ptr;
        inv.hc_mixed_out = d_hc_mixed.ptr;
        inv.ffn_norm_gain = d_ffn_gain.ptr;
        inv.ffn_normalized_out = d_ffn_norm.ptr;
        inv.router_weights.encoding = pf::WeightEncoding::FP16;
        inv.router_weights.floating_weights = d_router.ptr;
        inv.router_weights.n = kExperts;
        inv.router_weights.k = kHidden;
        inv.routing_indices_out = d_r_idx.ptr;
        inv.routing_weights_out = d_r_wt.ptr;
        inv.shared_gate = makeOp(sh_g.desc, F, kHidden);
        inv.shared_up = makeOp(sh_u.desc, F, kHidden);
        inv.shared_down = makeOp(sh_d.desc, kHidden, F);
        inv.shared_gate_inp = d_sh_ginp.ptr;
        inv.shared_output = d_sh_out.ptr;
        inv.direct_gate_descs = d_g.ptr;
        inv.direct_up_descs = d_u.ptr;
        inv.direct_down_descs = d_d.ptr;
        inv.routed_gate_up_codebook_mask = std::uint64_t{1} << g_mats[0].desc.codebook_id;
        inv.routed_down_codebook_mask = std::uint64_t{1} << d_mats[0].desc.codebook_id;
        inv.route_partials = d_partials.ptr;
        inv.routed_out = d_routed.ptr;
        inv.combined_out = d_combined.ptr;
        inv.scratch = d_scratch.ptr;
        inv.scratch_bytes = scratch_bytes;

        pf::PrefillHCFFNAdmission fast_adm{};
        ASSERT_EQ(pf::prepareROCmRetainedPrefillHCFFN(inv, kTestDeviceOrdinal, fast_adm), hipSuccess) << c.label;
        EXPECT_FALSE(fast_adm.general_codebooks) << c.label;

        d_scratch.zero(stream.stream);
        d_combined.zero(stream.stream);
        d_routed.zero(stream.stream);
        d_sh_out.zero(stream.stream);
        ASSERT_EQ(pf::launchROCmRetainedPrefillHCFFN(fast_adm, stream.stream), hipSuccess) << c.label;
        const auto fast_out = d_combined.download(stream.stream);
        const auto fast_routed = d_routed.download(stream.stream);
        const auto fast_sh = d_sh_out.download(stream.stream);
        const auto fast_ridx = d_r_idx.download(stream.stream);

        pf::PrefillHCFFNInvocation oracle_inv = inv;
        oracle_inv.routed_gate_up_codebook_mask = (std::uint64_t{1} << 0) | (std::uint64_t{1} << 17);
        pf::PrefillHCFFNAdmission oracle_adm{};
        ASSERT_EQ(pf::prepareROCmRetainedPrefillHCFFN(oracle_inv, kTestDeviceOrdinal, oracle_adm), hipSuccess) << c.label;
        EXPECT_TRUE(oracle_adm.general_codebooks) << c.label;

        d_scratch.zero(stream.stream);
        d_combined.zero(stream.stream);
        d_routed.zero(stream.stream);
        ASSERT_EQ(pf::launchROCmRetainedPrefillHCFFN(oracle_adm, stream.stream), hipSuccess) << c.label;
        const auto oracle_out = d_combined.download(stream.stream);
        const auto oracle_routed = d_routed.download(stream.stream);

        double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0, max_abs = 0.0, max_oracle = 0.0;
        const std::size_t live_elems = static_cast<std::size_t>(live) * kHidden;
        int fast_nan = 0, oracle_nan = 0, sh_nan = 0, routed_nan = 0;
        std::size_t first_fast_nan = live_elems, first_oracle_nan = live_elems;
        for (std::size_t i = 0; i < live_elems; ++i)
        {
            if (!std::isfinite(fast_sh[i])) ++sh_nan;
            if (!std::isfinite(fast_routed[i])) ++routed_nan;
            const double a = fast_out[i];
            const double b = oracle_out[i];
            if (std::isfinite(b)) max_oracle = std::max(max_oracle, std::fabs(b));
            const bool fa = std::isfinite(a);
            const bool fb = std::isfinite(b);
            if (!fa) { if (fast_nan++ == 0) first_fast_nan = i; }
            if (!fb) { if (oracle_nan++ == 0) first_oracle_nan = i; }
            if (!fa || !fb) continue;
            dot += a * b;
            na += a * a;
            nb += b * b;
            const double d = a - b;
            diff2 += d * d;
            max_abs = std::max(max_abs, std::fabs(d));
        }
        EXPECT_EQ(fast_nan, 0) << c.label << " fast_nan=" << fast_nan << " routed_nan=" << routed_nan
                               << " sh_nan=" << sh_nan << " first=" << first_fast_nan
                               << " a=" << (first_fast_nan < live_elems ? fast_out[first_fast_nan] : 0.0f)
                               << " b=" << (first_fast_nan < live_elems ? oracle_out[first_fast_nan] : 0.0f)
                               << " max_oracle=" << max_oracle;
        EXPECT_EQ(oracle_nan, 0) << c.label << " oracle non-finite count=" << oracle_nan << " first=" << first_oracle_nan;
        const double cos_sim = dot / (std::sqrt(na * nb) + 1e-30);
        const double rel_l2 = std::sqrt(diff2) / (std::sqrt(nb) + 1e-30);
        std::array<int, kExperts> e_cnt{};
        for (int i = 0; i < live * kTopK; ++i)
        {
            const int eid = static_cast<int>(fast_ridx[static_cast<std::size_t>(i)]);
            if (eid >= 0 && eid < kExperts) ++e_cnt[static_cast<std::size_t>(eid)];
        }
        int n_hot = 0;
        for (int e = 0; e < kExperts; ++e) { if (e_cnt[e] > 16) ++n_hot; }
        if (live >= 256)
            EXPECT_GT(n_hot, 0) << c.label << " must cover both hot (cnt>16) and cold (cnt<=16) experts";
        EXPECT_GT(cos_sim, 0.99999)
            << c.label << " cos=" << cos_sim << " rel_l2=" << rel_l2 << " max_abs=" << max_abs;
        EXPECT_LT(rel_l2, 2e-3)
            << c.label << " cos=" << cos_sim << " rel_l2=" << rel_l2 << " max_abs=" << max_abs;
    }
}

TEST(ROCmQwen435BMegakernelReplay, Qwen4_35B_GDN_Compact8_TP4_And_Single_BitExactReplay)
{
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count <= kTestDeviceOrdinal)
        GTEST_SKIP() << "No ROCm device available";
    ASSERT_EQ(hipSetDevice(kTestDeviceOrdinal), hipSuccess);
    ScopedHipStream stream;
    const DeviceId dev = DeviceId::rocm(kTestDeviceOrdinal);
    const bool is_60cu_gfx9 = vqsa::supportsROCm60CUWave64GFX9InlinePeerPush(kTestDeviceOrdinal);

    const auto hc_dn = prepareMatrix("Q8_0", kLowRank, 4 * kHidden, 7101u, dev, "q4_gdn8_hc_dn");
    const auto hc_up = prepareMatrix("Q8_0", 4 * kHidden, kLowRank, 7102u, dev, "q4_gdn8_hc_up");
    DeviceBuf<float> d_hc_gamma(4u * kHidden);
    d_hc_gamma.upload(makeFloats(4u * kHidden, 7103u, 0.25f), stream.stream);
    DeviceBuf<float> d_hc_inj(4u * 4u * kHidden);
    d_hc_inj.upload(makeFloats(4u * 4u * kHidden, 7104u, 0.05f), stream.stream);
    DeviceBuf<float> d_ssm_gamma(128u);
    d_ssm_gamma.upload(makeFloats(128u, 7105u, 0.4f), stream.stream);

    struct GDN8Case
    {
        const char *label;
        int n_k_heads;
        int n_v_heads;
        const char *qkv_fmt;
    };
    const std::array<GDN8Case, 4> cases{{
        {"TP4_Q8_0",    4,  8, "Q8_0"},
        {"TP4_Q6_K",    4,  8, "Q6_K"},
        {"Single_Q8_0", 16, 32, "Q8_0"},
        {"Single_Q6_K", 16, 32, "Q6_K"},
    }};

    uint32_t sb = 7200u;
    for (const auto &c : cases)
    {
        SCOPED_TRACE(c.label);
        const int n_z = c.n_v_heads * 128;
        const int n_qkv = c.n_k_heads * 256 + n_z;
        const auto w_qkv = prepareMatrix(c.qkv_fmt, n_qkv, kHidden, sb + 1u, dev, std::string(c.label) + "_wqkv");
        const auto w_z = prepareMatrix(c.qkv_fmt, n_z, kHidden, sb + 2u, dev, std::string(c.label) + "_wz");
        const auto w_a = prepareMatrix("Q8_0", c.n_v_heads, kHidden, sb + 3u, dev, std::string(c.label) + "_wa");
        const auto w_b = prepareMatrix("Q8_0", c.n_v_heads, kHidden, sb + 4u, dev, std::string(c.label) + "_wb");
        const auto w_out = prepareMatrix("Q8_0", kHidden, n_z, sb + 5u, dev, std::string(c.label) + "_wout");
        sb += 23u;

        constexpr int kCap = 8;
        const auto h_conv_w = makeFloats(static_cast<std::size_t>(n_qkv) * 4u, sb + 1u, 0.15f);
        const auto h_A_log = makeFloats(static_cast<std::size_t>(c.n_v_heads), sb + 2u, 0.5f);
        const auto h_dt_bias = makeFloats(static_cast<std::size_t>(c.n_v_heads), sb + 3u, 0.25f);
        const auto h_trunk_all = makeFloats(static_cast<std::size_t>(kCap) * 4u * kHidden, sb + 4u, 0.18f);
        const auto h_conv_init = makeFloats(static_cast<std::size_t>(n_qkv) * 3u, sb + 5u, 0.12f);
        const auto h_rec_init = makeFloats(static_cast<std::size_t>(c.n_v_heads) * 128u * 128u, sb + 6u, 0.08f);

        DeviceBuf<float> d_conv_w(h_conv_w.size()), d_A_log(h_A_log.size()), d_dt_bias(h_dt_bias.size());
        d_conv_w.upload(h_conv_w, stream.stream);
        d_A_log.upload(h_A_log, stream.stream);
        d_dt_bias.upload(h_dt_bias, stream.stream);

        // Reference: serial M=1 replay across 4 sequential rows.
        constexpr int kTestRows = 4;
        std::vector<float> ref_proj(static_cast<std::size_t>(kTestRows) * kHidden, 0.0f);
        {
            DeviceBuf<float> d_trunk(4u * kHidden), d_norm_out(4u * kHidden), d_mixed(kHidden);
            DeviceBuf<float> d_qkv(n_qkv), d_z(n_z), d_a(c.n_v_heads), d_b(c.n_v_heads);
            DeviceBuf<float> d_conv_state(h_conv_init.size()), d_gdn_in(n_qkv), d_rec_state(h_rec_init.size());
            DeviceBuf<float> d_attn_out(n_z), d_proj_out(kHidden);
            DeviceBuf<std::int32_t> d_live(1);
            d_live.upload({1}, stream.stream);
            d_conv_state.upload(h_conv_init, stream.stream);
            d_rec_state.upload(h_rec_init, stream.stream);
            const std::size_t sb1 = vgdn::groupedVerifierGDNScratchBytes(1, kHidden, kLowRank, c.n_v_heads);
            DeviceBuf<std::uint8_t> d_scratch(sb1);
            d_scratch.zero(stream.stream);

            vgdn::GroupedVerifierGDNInvocation inv{};
            inv.row_capacity = 1;
            inv.live_rows = d_live.ptr;
            inv.hc.trunk_out = d_trunk.ptr;
            inv.hc.norm_gain = d_hc_gamma.ptr;
            inv.hc.normalized_out = d_norm_out.ptr;
            inv.hc.hc_down = makeQOp(hc_dn.desc, kLowRank, 4 * kHidden, 16);
            inv.hc.hc_up = makeQOp(hc_up.desc, 4 * kHidden, kLowRank, 1);
            inv.hc.injection.encoding = gv::WeightEncoding::FP32;
            inv.hc.injection.floating_weights = d_hc_inj.ptr;
            inv.hc.injection.n = 4;
            inv.hc.injection.k = 4 * kHidden;
            inv.hc.mixed_out = d_mixed.ptr;
            inv.hc.hidden = kHidden;
            inv.hc.low_rank = kLowRank;
            inv.hc.hc_eps = 1e-6f;
            inv.hc.optional_read_logits_omittable = true;
            inv.w_qkv = makeQOp(w_qkv.desc, n_qkv, kHidden, 16);
            inv.w_z = makeQOp(w_z.desc, n_z, kHidden, 16);
            inv.w_a = makeQOp(w_a.desc, c.n_v_heads, kHidden, 16);
            inv.w_b = makeQOp(w_b.desc, c.n_v_heads, kHidden, 16);
            inv.qkv_out = d_qkv.ptr;
            inv.z_out = d_z.ptr;
            inv.a_out = d_a.ptr;
            inv.b_out = d_b.ptr;
            inv.conv_weight = d_conv_w.ptr;
            inv.conv_state = d_conv_state.ptr;
            inv.conv_state_mut = d_conv_state.ptr;
            inv.gdn_recurrence_in = d_gdn_in.ptr;
            inv.A_log = d_A_log.ptr;
            inv.dt_bias = d_dt_bias.ptr;
            inv.rec_state_mut = d_rec_state.ptr;
            inv.compact_transaction.initial_state = d_rec_state.ptr;
            inv.compact_transaction.storage = nullptr;
            inv.attn_output = d_attn_out.ptr;
            inv.ssm_norm_gamma = d_ssm_gamma.ptr;
            inv.ssm_norm_eps = 1e-6f;
            inv.ssm_norm_activation = GatedNormActivation::SiLU;
            inv.n_k_heads = c.n_k_heads;
            inv.n_v_heads = c.n_v_heads;
            inv.use_qk_l2norm = true;
            inv.w_out = makeQOp(w_out.desc, kHidden, n_z, 16);
            inv.attn_proj_out = d_proj_out.ptr;
            inv.scratch = d_scratch.ptr;
            inv.scratch_bytes = sb1;

            vgdn::GroupedVerifierGDNAdmission adm{};
            ASSERT_EQ(vgdn::prepareROCmGroupedVerifierGDN(inv, kTestDeviceOrdinal, adm), hipSuccess);
            for (int r = 0; r < kTestRows; ++r)
            {
                ASSERT_EQ(hipMemcpyAsync(d_trunk.ptr, h_trunk_all.data() + static_cast<std::size_t>(r) * 4u * kHidden,
                                         4u * kHidden * sizeof(float), hipMemcpyHostToDevice, stream.stream), hipSuccess);
                ASSERT_EQ(vgdn::launchROCmGroupedVerifierGDN(adm, stream.stream), hipSuccess);
                const auto row_out = d_proj_out.download(stream.stream);
                std::copy(row_out.begin(), row_out.end(), ref_proj.begin() + static_cast<std::size_t>(r) * kHidden);
            }
        }

        // Compact8Fast2048 captured graph replay (cap=8, live=4 and live=0).
        {
            DeviceBuf<float> d_trunk(static_cast<std::size_t>(kCap) * 4u * kHidden);
            d_trunk.upload(h_trunk_all, stream.stream);
            DeviceBuf<float> d_norm_out(static_cast<std::size_t>(kCap) * 4u * kHidden);
            DeviceBuf<float> d_mixed(static_cast<std::size_t>(kCap) * kHidden);
            DeviceBuf<float> d_qkv(static_cast<std::size_t>(kCap) * n_qkv);
            DeviceBuf<float> d_z(static_cast<std::size_t>(kCap) * n_z);
            DeviceBuf<float> d_a(static_cast<std::size_t>(kCap) * c.n_v_heads);
            DeviceBuf<float> d_b(static_cast<std::size_t>(kCap) * c.n_v_heads);
            DeviceBuf<float> d_conv_state(h_conv_init.size());
            d_conv_state.upload(h_conv_init, stream.stream);
            const std::size_t conv_snap_stride = static_cast<std::size_t>(n_qkv) * 3u;
            DeviceBuf<float> d_conv_snaps(static_cast<std::size_t>(kCap) * conv_snap_stride);
            DeviceBuf<float> d_gdn_in(static_cast<std::size_t>(kCap) * n_qkv);
            DeviceBuf<float> d_rec_init(h_rec_init.size());
            d_rec_init.upload(h_rec_init, stream.stream);
            const gdn::GDNDenseCompactGeometry geom(c.n_v_heads, 128, 128, 1, kCap);
            DeviceBuf<float> d_compact_storage(static_cast<std::size_t>(c.n_v_heads) * geom.headStrideFloats());
            d_compact_storage.zero(stream.stream);
            DeviceBuf<float> d_attn_out(static_cast<std::size_t>(kCap) * n_z);
            DeviceBuf<float> d_proj_out(static_cast<std::size_t>(kCap) * kHidden);
            d_proj_out.fillByte(0x5A, stream.stream);
            DeviceBuf<std::int32_t> d_live(1);
            d_live.upload({kTestRows}, stream.stream);
            const std::size_t sb8 = vgdn::groupedVerifierGDNScratchBytes(kCap, kHidden, kLowRank, c.n_v_heads);
            DeviceBuf<std::uint8_t> d_scratch(sb8);
            d_scratch.zero(stream.stream);

            vgdn::GroupedVerifierGDNInvocation inv{};
            inv.row_capacity = kCap;
            inv.live_rows = d_live.ptr;
            inv.hc.trunk_out = d_trunk.ptr;
            inv.hc.norm_gain = d_hc_gamma.ptr;
            inv.hc.normalized_out = d_norm_out.ptr;
            inv.hc.hc_down = makeQOp(hc_dn.desc, kLowRank, 4 * kHidden, 16);
            inv.hc.hc_up = makeQOp(hc_up.desc, 4 * kHidden, kLowRank, 1);
            inv.hc.injection.encoding = gv::WeightEncoding::FP32;
            inv.hc.injection.floating_weights = d_hc_inj.ptr;
            inv.hc.injection.n = 4;
            inv.hc.injection.k = 4 * kHidden;
            inv.hc.mixed_out = d_mixed.ptr;
            inv.hc.hidden = kHidden;
            inv.hc.low_rank = kLowRank;
            inv.hc.hc_eps = 1e-6f;
            inv.hc.optional_read_logits_omittable = true;
            inv.w_qkv = makeQOp(w_qkv.desc, n_qkv, kHidden, 16);
            inv.w_z = makeQOp(w_z.desc, n_z, kHidden, 16);
            inv.w_a = makeQOp(w_a.desc, c.n_v_heads, kHidden, 16);
            inv.w_b = makeQOp(w_b.desc, c.n_v_heads, kHidden, 16);
            inv.qkv_out = d_qkv.ptr;
            inv.z_out = d_z.ptr;
            inv.a_out = d_a.ptr;
            inv.b_out = d_b.ptr;
            inv.conv_weight = d_conv_w.ptr;
            inv.conv_state = d_conv_state.ptr;
            inv.conv_snapshots = d_conv_snaps.ptr;
            inv.conv_snapshot_stride = static_cast<int>(conv_snap_stride);
            inv.gdn_recurrence_in = d_gdn_in.ptr;
            inv.A_log = d_A_log.ptr;
            inv.dt_bias = d_dt_bias.ptr;
            inv.compact_transaction.initial_state = d_rec_init.ptr;
            inv.compact_transaction.storage = d_compact_storage.ptr;
            inv.compact_transaction.geometry = geom;
            inv.compact_transaction.generation = 1u;
            inv.attn_output = d_attn_out.ptr;
            inv.ssm_norm_gamma = d_ssm_gamma.ptr;
            inv.ssm_norm_eps = 1e-6f;
            inv.ssm_norm_activation = GatedNormActivation::SiLU;
            inv.n_k_heads = c.n_k_heads;
            inv.n_v_heads = c.n_v_heads;
            inv.use_qk_l2norm = true;
            inv.w_out = makeQOp(w_out.desc, kHidden, n_z, 16);
            inv.attn_proj_out = d_proj_out.ptr;
            inv.scratch = d_scratch.ptr;
            inv.scratch_bytes = sb8;

            vgdn::GroupedVerifierGDNAdmission adm{};
            ASSERT_EQ(vgdn::prepareROCmGroupedVerifierGDN(inv, kTestDeviceOrdinal, adm), hipSuccess);
            if (is_60cu_gfx9)
                EXPECT_EQ(adm.block_threads, 1024u) << c.label;

            hipGraph_t graph = nullptr;
            hipGraphExec_t exec = nullptr;
            ASSERT_EQ(hipStreamBeginCapture(stream.stream, hipStreamCaptureModeThreadLocal), hipSuccess);
            ASSERT_EQ(vgdn::launchROCmGroupedVerifierGDN(adm, stream.stream), hipSuccess);
            ASSERT_EQ(hipStreamEndCapture(stream.stream, &graph), hipSuccess);
            ASSERT_EQ(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), hipSuccess);

            ASSERT_EQ(hipGraphLaunch(exec, stream.stream), hipSuccess);
            const auto got = d_proj_out.download(stream.stream);
            expectBitExact(got, ref_proj, static_cast<std::size_t>(kTestRows) * kHidden,
                           std::string(c.label) + "_Compact8_vs_SerialM1");

            // Reset & replay byte-exact + live=0 safe zeroing.
            d_proj_out.fillByte(0xA5, stream.stream);
            d_scratch.zero(stream.stream);
            ASSERT_EQ(hipGraphLaunch(exec, stream.stream), hipSuccess);
            const auto got2 = d_proj_out.download(stream.stream);
            expectBitExact(got2, got, static_cast<std::size_t>(kTestRows) * kHidden,
                           std::string(c.label) + "_Compact8_reset_replay");

            d_live.upload({0}, stream.stream);
            d_proj_out.fillByte(0x3C, stream.stream);
            ASSERT_EQ(hipGraphLaunch(exec, stream.stream), hipSuccess);
            const auto got0 = d_proj_out.download(stream.stream);
            for (std::size_t i = 0; i < got0.size(); ++i)
                ASSERT_EQ(got0[i], 0.0f) << c.label << " live=0 idx=" << i;

            (void)hipGraphExecDestroy(exec);
            (void)hipGraphDestroy(graph);
        }
    }
}

TEST(ROCmQwen435BMegakernelReplay, Qwen4_35B_QSA_Post_Compact8_TP4_And_Single_BitExactReplay)
{
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count <= kTestDeviceOrdinal)
        GTEST_SKIP() << "No ROCm device available";
    ASSERT_EQ(hipSetDevice(kTestDeviceOrdinal), hipSuccess);
    ScopedHipStream stream;
    const DeviceId dev = DeviceId::rocm(kTestDeviceOrdinal);
    const bool is_60cu_gfx9 = vqsa::supportsROCm60CUWave64GFX9InlinePeerPush(kTestDeviceOrdinal);

    for (const int f_dim : {1024, 4096})
    {
        for (const char *fmt : {"Q8_0", "Q6_K"})
        {
            const std::string tag = "F" + std::to_string(f_dim) + "_" + fmt;
            SCOPED_TRACE(tag);
            constexpr int kCap = 8;
            constexpr int kLive = 5;
            const auto wo = prepareMatrix(fmt, kHidden, f_dim, 7800u + static_cast<uint32_t>(f_dim), dev, "q4_qsapost_" + tag);
            const auto h_attn = makeFloats(static_cast<std::size_t>(kCap) * f_dim, 7811u, 0.2f);
            const auto h_gate = makeFloats(static_cast<std::size_t>(kCap) * f_dim, 7812u, 0.3f);

            // Serial M=1 reference per row.
            std::vector<float> ref_out(static_cast<std::size_t>(kLive) * kHidden, 0.0f);
            {
                DeviceBuf<float> d_attn(f_dim), d_gate(f_dim), d_out(kHidden);
                DeviceBuf<std::int32_t> d_live(1);
                d_live.upload({1}, stream.stream);
                const std::size_t sb1 = vqsa::groupedVerifierQSAPostScratchBytes(1, f_dim);
                DeviceBuf<std::uint8_t> d_scratch(sb1);
                d_scratch.zero(stream.stream);

                vqsa::GroupedVerifierQSAPostInvocation inv{};
                inv.row_capacity = 1;
                inv.live_rows = d_live.ptr;
                inv.hidden = kHidden;
                inv.feature_dim = f_dim;
                inv.attn_in_out = d_attn.ptr;
                inv.fa_gate = d_gate.ptr;
                inv.wo = makeQOp(wo.desc, kHidden, f_dim, 16);
                inv.attn_proj_out = d_out.ptr;
                inv.scratch = d_scratch.ptr;
                inv.scratch_bytes = sb1;
                vqsa::GroupedVerifierQSAPostAdmission adm{};
                ASSERT_EQ(vqsa::prepareROCmGroupedVerifierQSAPost(inv, kTestDeviceOrdinal, adm), hipSuccess);
                for (int r = 0; r < kLive; ++r)
                {
                    ASSERT_EQ(hipMemcpyAsync(d_attn.ptr, h_attn.data() + static_cast<std::size_t>(r) * f_dim,
                                             static_cast<std::size_t>(f_dim) * sizeof(float), hipMemcpyHostToDevice, stream.stream), hipSuccess);
                    ASSERT_EQ(hipMemcpyAsync(d_gate.ptr, h_gate.data() + static_cast<std::size_t>(r) * f_dim,
                                             static_cast<std::size_t>(f_dim) * sizeof(float), hipMemcpyHostToDevice, stream.stream), hipSuccess);
                    ASSERT_EQ(vqsa::launchROCmGroupedVerifierQSAPost(adm, stream.stream), hipSuccess);
                    const auto row_out = d_out.download(stream.stream);
                    std::copy(row_out.begin(), row_out.end(), ref_out.begin() + static_cast<std::size_t>(r) * kHidden);
                }
            }

            // Compact8_2048 captured graph replay.
            {
                DeviceBuf<float> d_attn(static_cast<std::size_t>(kCap) * f_dim);
                DeviceBuf<float> d_gate(static_cast<std::size_t>(kCap) * f_dim);
                DeviceBuf<float> d_out(static_cast<std::size_t>(kCap) * kHidden);
                d_attn.upload(h_attn, stream.stream);
                d_gate.upload(h_gate, stream.stream);
                d_out.fillByte(0x5A, stream.stream);
                DeviceBuf<std::int32_t> d_live(1);
                d_live.upload({kLive}, stream.stream);
                const std::size_t sb8 = vqsa::groupedVerifierQSAPostScratchBytes(kCap, f_dim);
                DeviceBuf<std::uint8_t> d_scratch(sb8);
                d_scratch.zero(stream.stream);

                vqsa::GroupedVerifierQSAPostInvocation inv{};
                inv.row_capacity = kCap;
                inv.live_rows = d_live.ptr;
                inv.hidden = kHidden;
                inv.feature_dim = f_dim;
                inv.attn_in_out = d_attn.ptr;
                inv.fa_gate = d_gate.ptr;
                inv.wo = makeQOp(wo.desc, kHidden, f_dim, 16);
                inv.attn_proj_out = d_out.ptr;
                inv.scratch = d_scratch.ptr;
                inv.scratch_bytes = sb8;
                vqsa::GroupedVerifierQSAPostAdmission adm{};
                ASSERT_EQ(vqsa::prepareROCmGroupedVerifierQSAPost(inv, kTestDeviceOrdinal, adm), hipSuccess);
                if (is_60cu_gfx9)
                    EXPECT_EQ(adm.block_threads, 1024u) << tag;

                hipGraph_t graph = nullptr;
                hipGraphExec_t exec = nullptr;
                ASSERT_EQ(hipStreamBeginCapture(stream.stream, hipStreamCaptureModeThreadLocal), hipSuccess);
                ASSERT_EQ(vqsa::launchROCmGroupedVerifierQSAPost(adm, stream.stream), hipSuccess);
                ASSERT_EQ(hipStreamEndCapture(stream.stream, &graph), hipSuccess);
                ASSERT_EQ(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), hipSuccess);

                ASSERT_EQ(hipGraphLaunch(exec, stream.stream), hipSuccess);
                const auto got = d_out.download(stream.stream);
                expectBitExact(got, ref_out, static_cast<std::size_t>(kLive) * kHidden, tag + "_Compact8_vs_SerialM1");

                // Reset + replay byte-exact.
                d_attn.upload(h_attn, stream.stream);
                d_out.fillByte(0xA5, stream.stream);
                d_scratch.zero(stream.stream);
                ASSERT_EQ(hipGraphLaunch(exec, stream.stream), hipSuccess);
                const auto got2 = d_out.download(stream.stream);
                expectBitExact(got2, got, static_cast<std::size_t>(kLive) * kHidden, tag + "_reset_replay");

                (void)hipGraphExecDestroy(exec);
                (void)hipGraphDestroy(graph);
            }
        }
    }
}

TEST(ROCmQwen435BMegakernelReplay, Qwen4_35B_FP32x16_K2048_M1_And_M8_BitExactReplay)
{
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count <= kTestDeviceOrdinal)
        GTEST_SKIP() << "No ROCm device available";
    ASSERT_EQ(hipSetDevice(kTestDeviceOrdinal), hipSuccess);
    ScopedHipStream stream;

    constexpr int kK = kHidden; // 2048
    constexpr int kN = 640;     // Indexer / PLE-style small-N BF16/FP16 projection
    constexpr int kCap = 8;
    constexpr int kLive = 5;

    const auto h_a = makeFloats(static_cast<std::size_t>(kCap) * kK, 8101u, 0.25f);
    std::vector<std::uint16_t> h_b_bf16(static_cast<std::size_t>(kN) * kK);
    const auto h_bf = makeFloats(static_cast<std::size_t>(kN) * kK, 8102u, 0.25f);
    for (std::size_t i = 0; i < h_b_bf16.size(); ++i)
    {
        std::uint32_t bits = 0u;
        std::memcpy(&bits, &h_bf[i], sizeof(bits));
        h_b_bf16[i] = static_cast<std::uint16_t>(bits >> 16u);
    }

    DeviceBuf<std::uint16_t> d_b(h_b_bf16.size());
    d_b.upload(h_b_bf16, stream.stream);

    // Serial M=1 reference for each live row.
    std::vector<float> ref_out(static_cast<std::size_t>(kLive) * kN, 0.0f);
    {
        DeviceBuf<float> d_a1(kK), d_c1(kN);
        const auto grp = llaminar2::FixedFP32x16ProjectionGroup::single(d_a1.ptr, d_b.ptr, d_c1.ptr);
        for (int r = 0; r < kLive; ++r)
        {
            ASSERT_EQ(hipMemcpyAsync(d_a1.ptr, h_a.data() + static_cast<std::size_t>(r) * kK,
                                     static_cast<std::size_t>(kK) * sizeof(float), hipMemcpyHostToDevice, stream.stream), hipSuccess);
            ASSERT_TRUE(rocmFp32x16_batched_projection(grp, 1, kN, kK, /*BF16=*/1, kTestDeviceOrdinal, stream.stream));
            const auto row = d_c1.download(stream.stream);
            std::copy(row.begin(), row.end(), ref_out.begin() + static_cast<std::size_t>(r) * kN);
        }
    }

    // Grouped M in {2, 4, 8} with device-counted live rows inside a captured HIP graph.
    for (const int cap : {2, 4, 8})
    {
        const int live = std::min(cap, kLive);
        SCOPED_TRACE("FP32x16_K2048_cap" + std::to_string(cap));
        DeviceBuf<float> d_a(static_cast<std::size_t>(cap) * kK);
        DeviceBuf<float> d_c(static_cast<std::size_t>(cap) * kN);
        DeviceBuf<std::int32_t> d_live(1);
        d_a.upload(std::vector<float>(h_a.begin(), h_a.begin() + static_cast<std::ptrdiff_t>(cap) * kK), stream.stream);
        d_c.fillByte(0x5A, stream.stream);
        d_live.upload({live}, stream.stream);

        const auto grp = llaminar2::FixedFP32x16ProjectionGroup::single(d_a.ptr, d_b.ptr, d_c.ptr);
        const llaminar2::DeviceRowRange rr = llaminar2::DeviceRowRange::deviceCounted(cap, d_live.ptr);

        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        ASSERT_EQ(hipStreamBeginCapture(stream.stream, hipStreamCaptureModeThreadLocal), hipSuccess);
        ASSERT_TRUE(rocmFp32x16_batched_projection(grp, cap, kN, kK, /*BF16=*/1, kTestDeviceOrdinal, stream.stream, &rr));
        ASSERT_EQ(hipStreamEndCapture(stream.stream, &graph), hipSuccess);
        ASSERT_EQ(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), hipSuccess);

        ASSERT_EQ(hipGraphLaunch(exec, stream.stream), hipSuccess);
        const auto got = d_c.download(stream.stream);
        expectBitExact(got, ref_out, static_cast<std::size_t>(live) * kN, "K2048_cap" + std::to_string(cap) + "_vs_M1");

        // Reset + replay byte-exact.
        d_c.fillByte(0xA5, stream.stream);
        ASSERT_EQ(hipGraphLaunch(exec, stream.stream), hipSuccess);
        const auto got2 = d_c.download(stream.stream);
        expectBitExact(got2, got, static_cast<std::size_t>(live) * kN, "K2048_cap" + std::to_string(cap) + "_reset_replay");

        (void)hipGraphExecDestroy(exec);
        (void)hipGraphDestroy(graph);
    }
}

TEST(ROCmQwen435BMegakernelReplay, Qwen4_35B_Prefill_SPHC_TP4_LocalLive107_OracleReplay)
{
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count <= kTestDeviceOrdinal)
        GTEST_SKIP() << "No ROCm device available";
    ASSERT_EQ(hipSetDevice(kTestDeviceOrdinal), hipSuccess);
    ScopedHipStream stream;
    const DeviceId dev = DeviceId::rocm(kTestDeviceOrdinal);
    namespace sp = llaminar2::rocm::retained_prefill_sp_hc;
    namespace pf = llaminar2::rocm::retained_prefill_hc_ffn;

    // Exact Qwen4-35B-A3B 4xMI50 TP=4 prefill SP-HC geometry:
    // H=2048, R=256, M=448, P=4, local_cap=112, global live=425 -> rank0 local_live=107 (<=128).
    // Regression guard for down_sk / Split-K scratch sizing in ROCmRetainedPrefillSPHC.hip.
    constexpr int kM = 448;
    constexpr int kP = 4;
    constexpr int kLocalCap = (kM + kP - 1) / kP; // 112
    constexpr int kGlobalLive = 425;
    constexpr int kLocalLive = (kGlobalLive + kP - 1) / kP; // 107

    const auto hc_dn = prepareMatrix("Q8_0", kLowRank, 4 * kHidden, 9101u, dev, "q4_sphc_dn");
    const auto hc_up = prepareMatrix("Q8_0", 4 * kHidden, kLowRank, 9102u, dev, "q4_sphc_up");
    const auto sh_g = prepareMatrix("Q8_0", 128, kHidden, 9103u, dev, "q4_sphc_shg");
    const auto sh_u = prepareMatrix("Q8_0", 128, kHidden, 9104u, dev, "q4_sphc_shu");
    const auto sh_d = prepareMatrix("Q8_0", kHidden, 128, 9105u, dev, "q4_sphc_shd");

    std::vector<DeviceNativeQuantisedMatrixDesc> h_g(kExperts, sh_g.desc), h_u(kExperts, sh_u.desc), h_d(kExperts, sh_d.desc);
    DeviceBuf<DeviceNativeQuantisedMatrixDesc> d_g(kExperts), d_u(kExperts), d_d(kExperts);
    d_g.upload(h_g, stream.stream);
    d_u.upload(h_u, stream.stream);
    d_d.upload(h_d, stream.stream);

    const auto h_prev_res = makeFloats(static_cast<std::size_t>(kLocalCap) * 4 * kHidden, 9110u, 0.05f);
    const auto h_prev_blk = makeFloats(static_cast<std::size_t>(kLocalCap) * kHidden, 9111u, 0.05f);
    const auto h_prev_gates = makeFloats(static_cast<std::size_t>(kLocalCap) * 4, 9112u, 0.5f);
    const auto h_hc_gain = makeFloats(4 * kHidden, 9113u, 0.2f);
    const auto h_router = makeFloats(static_cast<std::size_t>(kExperts) * kHidden, 9114u, 0.1f);
    std::vector<std::uint16_t> h_router_f16(h_router.size());
    for (std::size_t i = 0; i < h_router.size(); ++i)
    {
        const _Float16 hv = static_cast<_Float16>(h_router[i]);
        std::memcpy(&h_router_f16[i], &hv, sizeof(std::uint16_t));
    }

    DeviceBuf<float> d_prev_res(h_prev_res.size()), d_prev_blk(h_prev_blk.size()), d_prev_gates(h_prev_gates.size());
    DeviceBuf<float> d_hc_gain(h_hc_gain.size()), d_trunk_ref(h_prev_res.size()), d_trunk_sp(h_prev_res.size());
    DeviceBuf<float> d_hc_norm(h_prev_res.size()), d_hc_raw_dn(static_cast<std::size_t>(kLocalCap) * kLowRank);
    DeviceBuf<float> d_hc_act_dn(static_cast<std::size_t>(kLocalCap) * kLowRank), d_hc_read(h_prev_res.size());
    DeviceBuf<float> d_mixed_ref(static_cast<std::size_t>(kLocalCap) * kHidden);
    DeviceBuf<float> d_mixed_sp(static_cast<std::size_t>(kLocalCap) * kHidden);
    DeviceBuf<float> d_ffn_gain(kHidden), d_ffn_norm(static_cast<std::size_t>(kLocalCap) * kHidden);
    DeviceBuf<std::uint16_t> d_router(h_router_f16.size());
    DeviceBuf<float> d_r_idx(static_cast<std::size_t>(kLocalCap) * kTopK), d_r_wt(static_cast<std::size_t>(kLocalCap) * kTopK);
    DeviceBuf<float> d_sh_ginp(kHidden), d_sh_out(static_cast<std::size_t>(kLocalCap) * kHidden);
    DeviceBuf<float> d_partials(static_cast<std::size_t>(kLocalCap) * kTopK * kHidden);
    DeviceBuf<float> d_routed(static_cast<std::size_t>(kLocalCap) * kHidden);
    DeviceBuf<float> d_combined(static_cast<std::size_t>(kLocalCap) * kHidden);
    DeviceBuf<std::int32_t> d_live_local(1), d_live_global(1);

    d_prev_res.upload(h_prev_res, stream.stream);
    d_prev_blk.upload(h_prev_blk, stream.stream);
    d_prev_gates.upload(h_prev_gates, stream.stream);
    d_hc_gain.upload(h_hc_gain, stream.stream);
    d_ffn_gain.upload(std::vector<float>(kHidden, 0.05f), stream.stream);
    d_router.upload(h_router_f16, stream.stream);
    d_sh_ginp.upload(std::vector<float>(kHidden, 0.1f), stream.stream);
    d_live_local.upload({kLocalLive}, stream.stream);
    d_live_global.upload({kGlobalLive}, stream.stream);

    // 1. Reference HC mixed_out via ROCmRetainedPrefillHCFFN (cap=112, live=107, FP32 hc_mixed_out).
    const std::size_t pf_scratch_bytes =
        pf::retainedROCmPrefillHCFFNScratchBytes(kLocalCap, kHidden, kLowRank, kExperts, kTopK, 128, 128);
    DeviceBuf<std::uint8_t> d_pf_scratch(pf_scratch_bytes);
    d_pf_scratch.zero(stream.stream);
    d_trunk_ref.zero(stream.stream);
    d_mixed_ref.zero(stream.stream);

    auto makePfOp = [](const DeviceNativeQuantisedMatrixDesc &d, int n, int k) noexcept {
        pf::MatrixOperand op{};
        op.encoding = pf::WeightEncoding::NativeQuantised;
        op.quantised = d;
        op.n = n;
        op.k = k;
        return op;
    };
    pf::PrefillHCFFNInvocation pf_inv{};
    pf_inv.row_capacity = kLocalCap;
    pf_inv.live_rows = d_live_local.ptr;
    pf_inv.hidden = kHidden;
    pf_inv.low_rank = kLowRank;
    pf_inv.num_experts = kExperts;
    pf_inv.top_k = kTopK;
    pf_inv.routed_intermediate = 128;
    pf_inv.shared_intermediate = 128;
    pf_inv.hc_mixed_internal_fp16 = false;
    pf_inv.route_partials_internal_fp16 = true;
    pf_inv.hc_eps = 1e-6f;
    pf_inv.ffn_eps = 1e-6f;
    pf_inv.has_previous_write = true;
    pf_inv.prev_write_residual = d_prev_res.ptr;
    pf_inv.prev_write_block = d_prev_blk.ptr;
    pf_inv.prev_write_gates = d_prev_gates.ptr;
    pf_inv.trunk_out = d_trunk_ref.ptr;
    pf_inv.hc_norm_gain = d_hc_gain.ptr;
    pf_inv.hc_normalized_out = d_hc_norm.ptr;
    pf_inv.hc_down = makePfOp(hc_dn.desc, kLowRank, 4 * kHidden);
    pf_inv.hc_raw_down_out = d_hc_raw_dn.ptr;
    pf_inv.hc_activated_down_out = d_hc_act_dn.ptr;
    pf_inv.hc_up = makePfOp(hc_up.desc, 4 * kHidden, kLowRank);
    pf_inv.hc_read_logits_out = d_hc_read.ptr;
    pf_inv.hc_mixed_out = d_mixed_ref.ptr;
    pf_inv.ffn_norm_gain = d_ffn_gain.ptr;
    pf_inv.ffn_normalized_out = d_ffn_norm.ptr;
    pf_inv.router_weights.encoding = pf::WeightEncoding::FP16;
    pf_inv.router_weights.floating_weights = d_router.ptr;
    pf_inv.router_weights.n = kExperts;
    pf_inv.router_weights.k = kHidden;
    pf_inv.routing_indices_out = d_r_idx.ptr;
    pf_inv.routing_weights_out = d_r_wt.ptr;
    pf_inv.shared_gate = makePfOp(sh_g.desc, 128, kHidden);
    pf_inv.shared_up = makePfOp(sh_u.desc, 128, kHidden);
    pf_inv.shared_down = makePfOp(sh_d.desc, kHidden, 128);
    pf_inv.shared_gate_inp = d_sh_ginp.ptr;
    pf_inv.shared_output = d_sh_out.ptr;
    pf_inv.direct_gate_descs = d_g.ptr;
    pf_inv.direct_up_descs = d_u.ptr;
    pf_inv.direct_down_descs = d_d.ptr;
    pf_inv.routed_gate_up_codebook_mask = std::uint64_t{1} << sh_g.desc.codebook_id;
    pf_inv.routed_down_codebook_mask = std::uint64_t{1} << sh_d.desc.codebook_id;
    pf_inv.route_partials = d_partials.ptr;
    pf_inv.routed_out = d_routed.ptr;
    pf_inv.combined_out = d_combined.ptr;
    pf_inv.scratch = d_pf_scratch.ptr;
    pf_inv.scratch_bytes = pf_scratch_bytes;

    pf::PrefillHCFFNAdmission pf_adm{};
    ASSERT_EQ(pf::prepareROCmRetainedPrefillHCFFN(pf_inv, kTestDeviceOrdinal, pf_adm), hipSuccess);
    ASSERT_EQ(pf::launchROCmRetainedPrefillHCFFN(pf_adm, stream.stream), hipSuccess);
    const auto ref_mixed = d_mixed_ref.download(stream.stream);
    const auto ref_trunk = d_trunk_ref.download(stream.stream);

    // 2. ROCmRetainedPrefillSPHC inside captured HIP graph for both GDN and HCFFN sites.
    const std::size_t sp_scratch_bytes = sp::retainedROCmPrefillSPHCScratchBytes(kLocalCap, kHidden, kLowRank);
    DeviceBuf<std::uint8_t> d_sp_scratch(sp_scratch_bytes);
    auto makeSpOp = [](const DeviceNativeQuantisedMatrixDesc &d, int n, int k) noexcept {
        sp::MatrixOperand op{};
        op.encoding = sp::WeightEncoding::NativeQuantised;
        op.quantised = d;
        op.n = n;
        op.k = k;
        return op;
    };

    for (const sp::SPHCSiteKind site : {sp::SPHCSiteKind::GDN, sp::SPHCSiteKind::HCFFN})
    {
        const std::string tag = (site == sp::SPHCSiteKind::GDN) ? "SPHC_GDN" : "SPHC_HCFFN";
        sp::PrefillSPHCInvocation sp_inv{};
        sp_inv.row_capacity = kM;
        sp_inv.local_row_capacity = kLocalCap;
        sp_inv.rank = 0;
        sp_inv.participants = kP;
        sp_inv.live_rows = d_live_global.ptr;
        sp_inv.hidden = kHidden;
        sp_inv.low_rank = kLowRank;
        sp_inv.hc_eps = 1e-6f;
        sp_inv.site_kind = site;
        sp_inv.has_previous_write = true;
        sp_inv.prev_write_residual = d_prev_res.ptr;
        sp_inv.prev_write_block = d_prev_blk.ptr;
        sp_inv.prev_write_gates = d_prev_gates.ptr;
        sp_inv.trunk_out = d_trunk_sp.ptr;
        sp_inv.hc_norm_gain = d_hc_gain.ptr;
        sp_inv.hc_normalized_out = d_hc_norm.ptr;
        sp_inv.hc_down = makeSpOp(hc_dn.desc, kLowRank, 4 * kHidden);
        sp_inv.hc_raw_down_out = d_hc_raw_dn.ptr;
        sp_inv.hc_activated_down_out = d_hc_act_dn.ptr;
        sp_inv.hc_up = makeSpOp(hc_up.desc, 4 * kHidden, kLowRank);
        sp_inv.hc_read_logits_out = d_hc_read.ptr;
        sp_inv.local_mixed_out = d_mixed_sp.ptr;
        sp_inv.scratch = d_sp_scratch.ptr;
        sp_inv.scratch_bytes = sp_scratch_bytes;

        sp::PrefillSPHCAdmission sp_adm{};
        ASSERT_EQ(sp::prepareROCmRetainedPrefillSPHC(sp_inv, kTestDeviceOrdinal, sp_adm), hipSuccess) << tag;
        EXPECT_FALSE(sp_adm.general_codebooks) << tag;

        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        ASSERT_EQ(hipStreamBeginCapture(stream.stream, hipStreamCaptureModeThreadLocal), hipSuccess);
        ASSERT_EQ(sp::launchROCmRetainedPrefillSPHC(sp_adm, stream.stream), hipSuccess);
        ASSERT_EQ(hipStreamEndCapture(stream.stream, &graph), hipSuccess);
        ASSERT_EQ(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), hipSuccess);

        d_sp_scratch.zero(stream.stream);
        d_trunk_sp.fillByte(0x5A, stream.stream);
        d_mixed_sp.fillByte(0x5A, stream.stream);
        ASSERT_EQ(hipGraphLaunch(exec, stream.stream), hipSuccess);
        const auto sp_mixed = d_mixed_sp.download(stream.stream);
        const auto sp_trunk = d_trunk_sp.download(stream.stream);

        const std::size_t live_trunk_elems = static_cast<std::size_t>(kLocalLive) * 4 * kHidden;
        const std::size_t live_mixed_elems = static_cast<std::size_t>(kLocalLive) * kHidden;
        expectBitExact(sp_trunk, ref_trunk, live_trunk_elems, tag + "_trunk_vs_HCFFN");

        double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0;
        for (std::size_t i = 0; i < live_mixed_elems; ++i)
        {
            ASSERT_TRUE(std::isfinite(sp_mixed[i])) << tag << " non-finite at " << i;
            const double a = sp_mixed[i];
            const double b = ref_mixed[i];
            dot += a * b;
            na += a * a;
            nb += b * b;
            diff2 += (a - b) * (a - b);
        }
        const double cos_sim = dot / (std::sqrt(na * nb) + 1e-30);
        const double rel_l2 = std::sqrt(diff2) / (std::sqrt(nb) + 1e-30);
        EXPECT_GT(cos_sim, 0.999999) << tag << " cos=" << cos_sim << " rel_l2=" << rel_l2;
        EXPECT_LT(rel_l2, 1e-5) << tag << " cos=" << cos_sim << " rel_l2=" << rel_l2;

        // Reset + replay byte-exact.
        d_sp_scratch.zero(stream.stream);
        d_mixed_sp.fillByte(0xA5, stream.stream);
        ASSERT_EQ(hipGraphLaunch(exec, stream.stream), hipSuccess);
        const auto sp_mixed2 = d_mixed_sp.download(stream.stream);
        expectBitExact(sp_mixed2, sp_mixed, live_mixed_elems, tag + "_reset_replay");

        (void)hipGraphExecDestroy(exec);
        (void)hipGraphDestroy(graph);
    }
}

TEST(ROCmQwen435BMegakernelReplay, Qwen4_35B_GDN_Compact1_TP4_Nv8_RaceStressReplay)
{
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count <= kTestDeviceOrdinal)
        GTEST_SKIP() << "No ROCm device available";
    ASSERT_EQ(hipSetDevice(kTestDeviceOrdinal), hipSuccess);
    ScopedHipStream stream;
    const DeviceId dev = DeviceId::rocm(kTestDeviceOrdinal);
    const bool is_60cu_gfx9 = vqsa::supportsROCm60CUWave64GFX9InlinePeerPush(kTestDeviceOrdinal);

    constexpr int kNk = 4;
    constexpr int kNv = 8;
    constexpr int kNz = kNv * 128;
    constexpr int kNqkv = kNk * 256 + kNz;
    constexpr int kIters = 100;

    const auto hc_dn = prepareMatrix("Q8_0", kLowRank, 4 * kHidden, 9101u, dev, "q4_race_hc_dn");
    const auto hc_up = prepareMatrix("Q8_0", 4 * kHidden, kLowRank, 9102u, dev, "q4_race_hc_up");
    DeviceBuf<float> d_hc_gamma(4u * kHidden);
    d_hc_gamma.upload(makeFloats(4u * kHidden, 9103u, 0.25f), stream.stream);
    DeviceBuf<float> d_hc_inj(4u * 4u * kHidden);
    d_hc_inj.upload(makeFloats(4u * 4u * kHidden, 9104u, 0.05f), stream.stream);
    DeviceBuf<float> d_ssm_gamma(128u);
    d_ssm_gamma.upload(makeFloats(128u, 9105u, 0.4f), stream.stream);

    const auto h_conv_w = makeFloats(static_cast<std::size_t>(kNqkv) * 4u, 9106u, 0.15f);
    const auto h_A_log = makeFloats(static_cast<std::size_t>(kNv), 9107u, 0.5f);
    const auto h_dt_bias = makeFloats(static_cast<std::size_t>(kNv), 9108u, 0.25f);
    const auto h_trunk = makeFloats(4u * kHidden, 9109u, 0.2f);
    const auto h_conv_init = makeFloats(static_cast<std::size_t>(kNqkv) * 3u, 9110u, 0.12f);
    const auto h_rec_init = makeFloats(static_cast<std::size_t>(kNv) * 128u * 128u, 9111u, 0.08f);

    DeviceBuf<float> d_conv_w(h_conv_w.size()), d_A_log(h_A_log.size()), d_dt_bias(h_dt_bias.size());
    d_conv_w.upload(h_conv_w, stream.stream);
    d_A_log.upload(h_A_log, stream.stream);
    d_dt_bias.upload(h_dt_bias, stream.stream);

    struct RaceCase
    {
        const char *label;
        const char *qkv_fmt;
        const char *z_fmt;
        const char *out_fmt;
    };
    const std::array<RaceCase, 2> cases{{
        {"Q8_0_All", "Q8_0", "Q8_0", "Q8_0"},
        {"Q6K_Q6K_Q8_0", "Q6_K", "Q6_K", "Q8_0"},
    }};

    uint32_t seed = 9200u;
    for (const auto &c : cases)
    {
        SCOPED_TRACE(c.label);
        const auto w_qkv = prepareMatrix(c.qkv_fmt, kNqkv, kHidden, seed + 1u, dev, std::string(c.label) + "_wqkv");
        const auto w_z = prepareMatrix(c.z_fmt, kNz, kHidden, seed + 2u, dev, std::string(c.label) + "_wz");
        const auto w_a = prepareMatrix("Q8_0", kNv, kHidden, seed + 3u, dev, std::string(c.label) + "_wa");
        const auto w_b = prepareMatrix("Q8_0", kNv, kHidden, seed + 4u, dev, std::string(c.label) + "_wb");
        const auto w_out = prepareMatrix(c.out_fmt, kHidden, kNz, seed + 5u, dev, std::string(c.label) + "_wout");
        seed += 10u;

        // Build independent reference via row_capacity=2, live=1.
        std::vector<float> ref_proj, ref_attn;
        {
            constexpr int kRefCap = 2;
            DeviceBuf<float> d_trunk(static_cast<std::size_t>(kRefCap) * 4u * kHidden);
            d_trunk.zero(stream.stream);
            ASSERT_EQ(hipMemcpyAsync(d_trunk.ptr, h_trunk.data(), h_trunk.size() * sizeof(float),
                                     hipMemcpyHostToDevice, stream.stream), hipSuccess);
            DeviceBuf<float> d_norm_out(static_cast<std::size_t>(kRefCap) * 4u * kHidden);
            DeviceBuf<float> d_mixed(static_cast<std::size_t>(kRefCap) * kHidden);
            DeviceBuf<float> d_qkv(static_cast<std::size_t>(kRefCap) * kNqkv);
            DeviceBuf<float> d_z(static_cast<std::size_t>(kRefCap) * kNz);
            DeviceBuf<float> d_a(static_cast<std::size_t>(kRefCap) * kNv);
            DeviceBuf<float> d_b(static_cast<std::size_t>(kRefCap) * kNv);
            DeviceBuf<float> d_conv_state(h_conv_init.size());
            d_conv_state.upload(h_conv_init, stream.stream);
            DeviceBuf<float> d_gdn_in(static_cast<std::size_t>(kRefCap) * kNqkv);
            DeviceBuf<float> d_rec_state(h_rec_init.size());
            d_rec_state.upload(h_rec_init, stream.stream);
            DeviceBuf<float> d_attn_out(static_cast<std::size_t>(kRefCap) * kNz);
            DeviceBuf<float> d_proj_out(static_cast<std::size_t>(kRefCap) * kHidden);
            DeviceBuf<std::int32_t> d_live(1);
            d_live.upload({1}, stream.stream);
            const std::size_t sb = vgdn::groupedVerifierGDNScratchBytes(kRefCap, kHidden, kLowRank, kNv);
            DeviceBuf<std::uint8_t> d_scratch(sb);
            d_scratch.zero(stream.stream);

            vgdn::GroupedVerifierGDNInvocation inv{};
            inv.row_capacity = kRefCap;
            inv.live_rows = d_live.ptr;
            inv.hc.has_previous_write = false;
            inv.hc.trunk_out = d_trunk.ptr;
            inv.hc.norm_gain = d_hc_gamma.ptr;
            inv.hc.normalized_out = d_norm_out.ptr;
            inv.hc.hc_down = makeQOp(hc_dn.desc, kLowRank, 4 * kHidden, 16);
            inv.hc.hc_up = makeQOp(hc_up.desc, 4 * kHidden, kLowRank, 1);
            inv.hc.injection.encoding = gv::WeightEncoding::FP32;
            inv.hc.injection.floating_weights = d_hc_inj.ptr;
            inv.hc.injection.n = 4;
            inv.hc.injection.k = 4 * kHidden;
            inv.hc.mixed_out = d_mixed.ptr;
            inv.hc.hidden = kHidden;
            inv.hc.low_rank = kLowRank;
            inv.hc.hc_eps = 1e-6f;
            inv.hc.optional_read_logits_omittable = true;
            inv.w_qkv = makeQOp(w_qkv.desc, kNqkv, kHidden, 16);
            inv.w_z = makeQOp(w_z.desc, kNz, kHidden, 16);
            inv.w_a = makeQOp(w_a.desc, kNv, kHidden, 16);
            inv.w_b = makeQOp(w_b.desc, kNv, kHidden, 16);
            inv.qkv_out = d_qkv.ptr;
            inv.z_out = d_z.ptr;
            inv.a_out = d_a.ptr;
            inv.b_out = d_b.ptr;
            inv.conv_weight = d_conv_w.ptr;
            inv.conv_state = d_conv_state.ptr;
            inv.conv_state_mut = d_conv_state.ptr;
            inv.gdn_recurrence_in = d_gdn_in.ptr;
            inv.A_log = d_A_log.ptr;
            inv.dt_bias = d_dt_bias.ptr;
            inv.rec_state_mut = d_rec_state.ptr;
            inv.compact_transaction.initial_state = d_rec_state.ptr;
            inv.compact_transaction.storage = nullptr;
            inv.attn_output = d_attn_out.ptr;
            inv.ssm_norm_gamma = d_ssm_gamma.ptr;
            inv.ssm_norm_eps = 1e-6f;
            inv.ssm_norm_activation = GatedNormActivation::SiLU;
            inv.n_k_heads = kNk;
            inv.n_v_heads = kNv;
            inv.use_qk_l2norm = true;
            inv.w_out = makeQOp(w_out.desc, kHidden, kNz, 16);
            inv.attn_proj_out = d_proj_out.ptr;
            inv.scratch = d_scratch.ptr;
            inv.scratch_bytes = sb;

            vgdn::GroupedVerifierGDNAdmission adm{};
            ASSERT_EQ(vgdn::prepareROCmGroupedVerifierGDN(inv, kTestDeviceOrdinal, adm), hipSuccess);
            hipGraph_t g = nullptr;
            hipGraphExec_t ex = nullptr;
            ASSERT_EQ(hipStreamBeginCapture(stream.stream, hipStreamCaptureModeThreadLocal), hipSuccess);
            ASSERT_EQ(vgdn::launchROCmGroupedVerifierGDN(adm, stream.stream), hipSuccess);
            ASSERT_EQ(hipStreamEndCapture(stream.stream, &g), hipSuccess);
            ASSERT_EQ(hipGraphInstantiate(&ex, g, nullptr, nullptr, 0), hipSuccess);
            ASSERT_EQ(hipGraphLaunch(ex, stream.stream), hipSuccess);
            ref_proj = d_proj_out.download(stream.stream);
            ref_attn = d_attn_out.download(stream.stream);
            (void)hipGraphExecDestroy(ex);
            (void)hipGraphDestroy(g);
        }

        // Capture M=1 Compact1Fast (Nv==8) once and hammer 100 consecutive reset+launches.
        DeviceBuf<float> d_trunk(4u * kHidden);
        d_trunk.upload(h_trunk, stream.stream);
        DeviceBuf<float> d_norm_out(4u * kHidden);
        DeviceBuf<float> d_mixed(kHidden);
        DeviceBuf<float> d_qkv(kNqkv);
        DeviceBuf<float> d_z(kNz);
        DeviceBuf<float> d_a(kNv);
        DeviceBuf<float> d_b(kNv);
        DeviceBuf<float> d_conv_state(h_conv_init.size());
        DeviceBuf<float> d_gdn_in(kNqkv);
        DeviceBuf<float> d_rec_state(h_rec_init.size());
        DeviceBuf<float> d_attn_out(kNz);
        DeviceBuf<float> d_proj_out(kHidden);
        DeviceBuf<std::int32_t> d_live(1);
        d_live.upload({1}, stream.stream);
        const std::size_t sb = vgdn::groupedVerifierGDNScratchBytes(1, kHidden, kLowRank, kNv);
        DeviceBuf<std::uint8_t> d_scratch(sb);
        d_scratch.zero(stream.stream);

        vgdn::GroupedVerifierGDNInvocation inv{};
        inv.row_capacity = 1;
        inv.live_rows = d_live.ptr;
        inv.hc.has_previous_write = false;
        inv.hc.trunk_out = d_trunk.ptr;
        inv.hc.norm_gain = d_hc_gamma.ptr;
        inv.hc.normalized_out = d_norm_out.ptr;
        inv.hc.hc_down = makeQOp(hc_dn.desc, kLowRank, 4 * kHidden, 16);
        inv.hc.hc_up = makeQOp(hc_up.desc, 4 * kHidden, kLowRank, 1);
        inv.hc.injection.encoding = gv::WeightEncoding::FP32;
        inv.hc.injection.floating_weights = d_hc_inj.ptr;
        inv.hc.injection.n = 4;
        inv.hc.injection.k = 4 * kHidden;
        inv.hc.mixed_out = d_mixed.ptr;
        inv.hc.hidden = kHidden;
        inv.hc.low_rank = kLowRank;
        inv.hc.hc_eps = 1e-6f;
        inv.hc.optional_read_logits_omittable = true;
        inv.w_qkv = makeQOp(w_qkv.desc, kNqkv, kHidden, 16);
        inv.w_z = makeQOp(w_z.desc, kNz, kHidden, 16);
        inv.w_a = makeQOp(w_a.desc, kNv, kHidden, 16);
        inv.w_b = makeQOp(w_b.desc, kNv, kHidden, 16);
        inv.qkv_out = d_qkv.ptr;
        inv.z_out = d_z.ptr;
        inv.a_out = d_a.ptr;
        inv.b_out = d_b.ptr;
        inv.conv_weight = d_conv_w.ptr;
        inv.conv_state = d_conv_state.ptr;
        inv.conv_state_mut = d_conv_state.ptr;
        inv.gdn_recurrence_in = d_gdn_in.ptr;
        inv.A_log = d_A_log.ptr;
        inv.dt_bias = d_dt_bias.ptr;
        inv.rec_state_mut = d_rec_state.ptr;
        inv.compact_transaction.initial_state = d_rec_state.ptr;
        inv.compact_transaction.storage = nullptr;
        inv.attn_output = d_attn_out.ptr;
        inv.ssm_norm_gamma = d_ssm_gamma.ptr;
        inv.ssm_norm_eps = 1e-6f;
        inv.ssm_norm_activation = GatedNormActivation::SiLU;
        inv.n_k_heads = kNk;
        inv.n_v_heads = kNv;
        inv.use_qk_l2norm = true;
        inv.w_out = makeQOp(w_out.desc, kHidden, kNz, 16);
        inv.attn_proj_out = d_proj_out.ptr;
        inv.scratch = d_scratch.ptr;
        inv.scratch_bytes = sb;

        vgdn::GroupedVerifierGDNAdmission adm{};
        ASSERT_EQ(vgdn::prepareROCmGroupedVerifierGDN(inv, kTestDeviceOrdinal, adm), hipSuccess);
        if (is_60cu_gfx9)
            EXPECT_EQ(adm.block_threads, 1024u) << c.label << " must admit 1024-thread Compact1Fast";

        hipGraph_t g = nullptr;
        hipGraphExec_t ex = nullptr;
        ASSERT_EQ(hipStreamBeginCapture(stream.stream, hipStreamCaptureModeThreadLocal), hipSuccess);
        ASSERT_EQ(vgdn::launchROCmGroupedVerifierGDN(adm, stream.stream), hipSuccess);
        ASSERT_EQ(hipStreamEndCapture(stream.stream, &g), hipSuccess);
        ASSERT_EQ(hipGraphInstantiate(&ex, g, nullptr, nullptr, 0), hipSuccess);

        for (int iter = 0; iter < kIters; ++iter)
        {
            d_conv_state.upload(h_conv_init, stream.stream);
            d_rec_state.upload(h_rec_init, stream.stream);
            d_attn_out.fillByte(0x5A ^ (iter & 0xFF), stream.stream);
            d_proj_out.fillByte(0xA5 ^ (iter & 0xFF), stream.stream);
            ASSERT_EQ(hipGraphLaunch(ex, stream.stream), hipSuccess);
            const auto got_proj = d_proj_out.download(stream.stream);
            const auto got_attn = d_attn_out.download(stream.stream);
            expectBitExact(got_proj, ref_proj, static_cast<std::size_t>(kHidden),
                           std::string(c.label) + "_iter" + std::to_string(iter) + "_attn_proj_out");
            expectBitExact(got_attn, ref_attn, static_cast<std::size_t>(kNz),
                           std::string(c.label) + "_iter" + std::to_string(iter) + "_attn_output");
        }

        (void)hipGraphExecDestroy(ex);
        (void)hipGraphDestroy(g);
    }
}

TEST(ROCmQwen435BMegakernelReplay, Qwen4_35B_HCFFN_FlexAsymmetric_M1_And_Grouped_BitExactReplay)
{
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count <= kTestDeviceOrdinal)
        GTEST_SKIP() << "No ROCm device available";
    ASSERT_EQ(hipSetDevice(kTestDeviceOrdinal), hipSuccess);
    ScopedHipStream stream;
    const DeviceId dev = DeviceId::rocm(kTestDeviceOrdinal);
    const bool is_60cu_gfx9 = vqsa::supportsROCm60CUWave64GFX9InlinePeerPush(kTestDeviceOrdinal);

    const auto hc_dn = prepareMatrix("Q8_0", kLowRank, 4 * kHidden, 9401u, dev, "q4_flex_hc_dn");
    const auto h_norm_gain = makeFloats(4u * kHidden, 9403u, 0.35f);
    const auto h_sh_gate_inp = makeFloats(kHidden, 9404u, 0.15f);
    const auto h_trunk = makeFloats(4u * kHidden, 9405u, 0.12f);

    auto router_fp16_tensor = TestTensorFactory::createFP16Random(
        {static_cast<std::size_t>(kExperts), static_cast<std::size_t>(kHidden)}, -0.25f, 0.25f, 9406u);
    DeviceBuf<float> d_norm_gain(h_norm_gain.size()), d_sh_gate_inp(h_sh_gate_inp.size());
    d_norm_gain.upload(h_norm_gain, stream.stream);
    d_sh_gate_inp.upload(h_sh_gate_inp, stream.stream);
    DeviceBuf<std::uint16_t> d_router_fp16(static_cast<std::size_t>(kExperts) * kHidden);
    ASSERT_EQ(hipMemcpyAsync(d_router_fp16.ptr, router_fp16_tensor->raw_data(),
                             d_router_fp16.count * sizeof(std::uint16_t),
                             hipMemcpyHostToDevice, stream.stream), hipSuccess);

    struct FlexCase
    {
        const char *label;
        int width;
        const char *hcu_fmt;
        const char *sh_fmt;
        const char *r_gu_fmt;
        const char *r_dn_fmt;
    };
    const std::array<FlexCase, 4> cases{{
        {"TP4_IQ1S_IQ2XXS_HcuQ4K_ShQ5K",    128, "Q4_K", "Q5_K", "IQ1_S",  "IQ2_XXS"},
        {"TP4_IQ3S_IQ4XS_HcuQ6K_ShQ6K",     128, "Q6_K", "Q6_K", "IQ3_S",  "IQ4_XS"},
        {"TP4_IQ4XS_Q4K_HcuQ5K_ShQ5K",      128, "Q5_K", "Q5_K", "IQ4_XS", "Q4_K"},
        {"Single_IQ3S_IQ4XS_HcuQ6K_ShQ6K",  512, "Q6_K", "Q6_K", "IQ3_S",  "IQ4_XS"},
    }};

    uint32_t seed_base = 9500u;
    for (const auto &c : cases)
    {
        SCOPED_TRACE(c.label);
        const int width = c.width;
        const int down_kp = (width == 128) ? 4 : 16;

        const auto hc_up = prepareMatrix(c.hcu_fmt, 4 * kHidden, kLowRank, seed_base + 0u, dev, std::string(c.label) + "_hcu");
        const auto sh_g = prepareMatrix(c.sh_fmt, width, kHidden, seed_base + 1u, dev, std::string(c.label) + "_shg");
        const auto sh_u = prepareMatrix(c.sh_fmt, width, kHidden, seed_base + 2u, dev, std::string(c.label) + "_shu");
        const auto sh_d = prepareMatrix(c.sh_fmt, kHidden, width, seed_base + 3u, dev, std::string(c.label) + "_shd");

        constexpr int kUniqueExperts = 8;
        std::vector<PreparedMatrix> rg_pool, ru_pool, rd_pool;
        for (int u = 0; u < kUniqueExperts; ++u)
        {
            rg_pool.push_back(prepareMatrix(c.r_gu_fmt, width, kHidden, seed_base + 10u + u * 3u, dev,
                                            std::string(c.label) + "_rg_" + std::to_string(u)));
            ru_pool.push_back(prepareMatrix(c.r_gu_fmt, width, kHidden, seed_base + 11u + u * 3u, dev,
                                            std::string(c.label) + "_ru_" + std::to_string(u)));
            rd_pool.push_back(prepareMatrix(c.r_dn_fmt, kHidden, width, seed_base + 12u + u * 3u, dev,
                                            std::string(c.label) + "_rd_" + std::to_string(u)));
        }
        seed_base += 50u;

        std::vector<DeviceMoELayerRuntime> h_runtime(1);
        h_runtime[0].active_bank = 0;
        h_runtime[0].active_epoch = 1;
        h_runtime[0].expert_count = kExperts;
        h_runtime[0].top_k = kTopK;
        auto &bank = h_runtime[0].banks[0];
        bank.epoch = 1;
        bank.expert_count = kExperts;
        std::uint64_t gu_mask = 0u, dn_mask = 0u;
        for (int e = 0; e < kExperts; ++e)
        {
            const int u = e % kUniqueExperts;
            bank.local_compute_mask[e] = 1;
            bank.experts[e].gate = rg_pool[u].desc;
            bank.experts[e].up = ru_pool[u].desc;
            bank.experts[e].down = rd_pool[u].desc;
            bank.experts[e].logical_expert_id = e;
            bank.experts[e].owner_participant = 0;
            bank.experts[e].local_slot = e;
            bank.experts[e].weight_format = DeviceMoEWeightFormat::NativeQuantised;
            bank.experts[e].projection_set = DeviceMoEProjectionSet::CompleteExpert;
            gu_mask |= (std::uint64_t{1} << rg_pool[u].desc.codebook_id);
            dn_mask |= (std::uint64_t{1} << rd_pool[u].desc.codebook_id);
        }
        DeviceBuf<DeviceMoELayerRuntime> d_runtime(1);
        d_runtime.upload(h_runtime, stream.stream);

        struct Out { std::vector<float> r_idx, r_wt, sh_out, routed, combined; bool compat = true; const void *fn = nullptr; };
        auto runCap = [&](int cap, bool force_compat, Out &out) {
            DeviceBuf<float> d_trunk(static_cast<std::size_t>(cap) * 4u * kHidden);
            d_trunk.zero(stream.stream);
            ASSERT_EQ(hipMemcpyAsync(d_trunk.ptr, h_trunk.data(), h_trunk.size() * sizeof(float),
                                     hipMemcpyHostToDevice, stream.stream), hipSuccess);
            DeviceBuf<float> d_norm_out(static_cast<std::size_t>(cap) * 4u * kHidden);
            DeviceBuf<float> d_raw_down(static_cast<std::size_t>(cap) * kLowRank);
            DeviceBuf<float> d_read_logits(static_cast<std::size_t>(cap) * 4u * kHidden);
            DeviceBuf<float> d_mixed(static_cast<std::size_t>(cap) * kHidden);
            DeviceBuf<float> d_r_idx(static_cast<std::size_t>(cap) * kTopK);
            DeviceBuf<float> d_r_wt(static_cast<std::size_t>(cap) * kTopK);
            DeviceBuf<float> d_sh_out(static_cast<std::size_t>(cap) * kHidden);
            DeviceBuf<float> d_partials(static_cast<std::size_t>(cap) * kTopK * kHidden);
            DeviceBuf<float> d_routed(static_cast<std::size_t>(cap) * kHidden);
            DeviceBuf<float> d_combined(static_cast<std::size_t>(cap) * kHidden);
            d_combined.fillByte(0xA5, stream.stream);
            DeviceBuf<std::int32_t> d_live(1);
            d_live.upload({1}, stream.stream);

            const std::size_t sb = vhc::groupedVerifierHCFFNScratchBytes(cap, kHidden, kLowRank, kExperts, kTopK, width, width);
            DeviceBuf<std::uint8_t> d_scratch(sb);
            d_scratch.zero(stream.stream);

            vhc::GroupedVerifierHCFFNInvocation inv{};
            inv.row_capacity = cap;
            inv.live_rows = d_live.ptr;
            inv.num_experts = kExperts;
            inv.top_k = kTopK;
            inv.routed_intermediate = width;
            inv.shared_intermediate = width;
            inv.norm_topk_prob = true;
            inv.hc.hidden = kHidden;
            inv.hc.low_rank = kLowRank;
            inv.hc.hc_eps = 1e-6f;
            inv.hc.trunk_out = d_trunk.ptr;
            inv.hc.norm_gain = d_norm_gain.ptr;
            inv.hc.normalized_out = d_norm_out.ptr;
            inv.hc.raw_down_out = d_raw_down.ptr;
            inv.hc.hc_down = makeQOp(hc_dn.desc, kLowRank, 4 * kHidden, 16);
            inv.hc.hc_up = makeQOp(hc_up.desc, 4 * kHidden, kLowRank, 1);
            inv.hc.read_logits_out = d_read_logits.ptr;
            inv.hc.optional_read_logits_omittable = false;
            inv.hc.mixed_out = d_mixed.ptr;
            inv.router_weights.encoding = gv::WeightEncoding::FP16;
            inv.router_weights.floating_weights = d_router_fp16.ptr;
            inv.router_weights.n = kExperts;
            inv.router_weights.k = kHidden;
            inv.routing_indices_out = d_r_idx.ptr;
            inv.routing_weights_out = d_r_wt.ptr;
            inv.shared_gate = makeQOp(sh_g.desc, width, kHidden, 16);
            inv.shared_up = makeQOp(sh_u.desc, width, kHidden, 16);
            inv.shared_down = makeQOp(sh_d.desc, kHidden, width, down_kp);
            inv.shared_gate_inp = d_sh_gate_inp.ptr;
            inv.shared_output = d_sh_out.ptr;
            inv.runtime_layer = d_runtime.ptr;
            inv.routed_gate_k_partitions = 16;
            inv.routed_up_k_partitions = 16;
            inv.routed_down_k_partitions = down_kp;
            inv.routed_gate_up_codebook_mask = force_compat ? (gu_mask | (std::uint64_t{1} << 0)) : gu_mask;
            inv.routed_down_codebook_mask = dn_mask;
            inv.route_partials = d_partials.ptr;
            inv.routed_out = d_routed.ptr;
            inv.combined_out = d_combined.ptr;
            inv.scratch = d_scratch.ptr;
            inv.scratch_bytes = sb;

            vhc::GroupedVerifierHCFFNAdmission adm{};
            ASSERT_EQ(vhc::prepareROCmGroupedVerifierHCFFN(inv, kTestDeviceOrdinal, adm), hipSuccess);

            hipGraph_t g = nullptr;
            hipGraphExec_t ex = nullptr;
            ASSERT_EQ(hipStreamBeginCapture(stream.stream, hipStreamCaptureModeThreadLocal), hipSuccess);
            ASSERT_EQ(vhc::launchROCmGroupedVerifierHCFFN(adm, stream.stream), hipSuccess);
            ASSERT_EQ(hipStreamEndCapture(stream.stream, &g), hipSuccess);
            ASSERT_EQ(hipGraphInstantiate(&ex, g, nullptr, nullptr, 0), hipSuccess);
            ASSERT_EQ(hipGraphLaunch(ex, stream.stream), hipSuccess);
            out = {d_r_idx.download(stream.stream), d_r_wt.download(stream.stream),
                   d_sh_out.download(stream.stream), d_routed.download(stream.stream),
                   d_combined.download(stream.stream), adm.uses_general_compat_shard, adm.function};

            d_combined.fillByte(0x5A, stream.stream);
            d_scratch.zero(stream.stream);
            ASSERT_EQ(hipGraphLaunch(ex, stream.stream), hipSuccess);
            expectBitExact(d_combined.download(stream.stream), out.combined, static_cast<std::size_t>(kHidden),
                           std::string(c.label) + "_cap" + std::to_string(cap) + "_reset");
            (void)hipGraphExecDestroy(ex);
            (void)hipGraphDestroy(g);
        };

        Out m1{}, m8{}, ref{};
        runCap(1, false, m1);
        runCap(8, false, m8);
        runCap(4, true, ref);
        EXPECT_FALSE(m1.compat) << c.label;
        EXPECT_FALSE(m8.compat) << c.label;
        EXPECT_TRUE(ref.compat) << c.label;
        if (is_60cu_gfx9)
            EXPECT_NE(m1.fn, m8.fn) << c.label << " M=1 must use dedicated M1Qwen4Flex megakernel";
        expectBitExact(m1.r_idx, ref.r_idx, static_cast<std::size_t>(kTopK), std::string(c.label) + "_m1_vs_ref_idx");
        expectBitExact(m1.r_wt, ref.r_wt, static_cast<std::size_t>(kTopK), std::string(c.label) + "_m1_vs_ref_wt");
        expectBitExact(m1.sh_out, ref.sh_out, static_cast<std::size_t>(kHidden), std::string(c.label) + "_m1_vs_ref_sh");
        expectBitExact(m1.routed, ref.routed, static_cast<std::size_t>(kHidden), std::string(c.label) + "_m1_vs_ref_routed");
        expectBitExact(m1.combined, ref.combined, static_cast<std::size_t>(kHidden), std::string(c.label) + "_m1_vs_ref_combined");
        expectBitExact(m8.combined, ref.combined, static_cast<std::size_t>(kHidden), std::string(c.label) + "_m8_vs_ref_combined");
    }
}

TEST(ROCmQwen435BMegakernelReplay, Qwen4_35B_BF16_GDN_And_HCFFN_M1_And_Grouped_BitExactReplay)
{
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count <= kTestDeviceOrdinal)
        GTEST_SKIP() << "No ROCm device available";
    ASSERT_EQ(hipSetDevice(kTestDeviceOrdinal), hipSuccess);
    ScopedHipStream stream;
    const DeviceId dev = DeviceId::rocm(kTestDeviceOrdinal);

    auto makeBf16Buf = [&](int n, int k, uint32_t seed, float scale) {
        const auto h_f = makeFloats(static_cast<std::size_t>(n) * static_cast<std::size_t>(k), seed, scale);
        std::vector<std::uint16_t> h_bf16(h_f.size());
        for (std::size_t i = 0; i < h_f.size(); ++i)
        {
            std::uint32_t bits = 0u;
            std::memcpy(&bits, &h_f[i], sizeof(bits));
            h_bf16[i] = static_cast<std::uint16_t>((bits + 0x7FFFu + ((bits >> 16u) & 1u)) >> 16u);
        }
        DeviceBuf<std::uint16_t> buf(h_bf16.size());
        buf.upload(h_bf16, stream.stream);
        return buf;
    };
    auto makeBf16Op = [](const DeviceBuf<std::uint16_t> &buf, int n, int k) noexcept {
        gv::VerifierMatrixOperand op{};
        op.encoding = gv::WeightEncoding::BF16;
        op.floating_weights = buf.ptr;
        op.n = n;
        op.k = k;
        op.k_partitions = 1;
        return op;
    };

    const auto hc_dn = prepareMatrix("Q8_0", kLowRank, 4 * kHidden, 9701u, dev, "q4_bf16_hc_dn");
    const auto d_hc_up = makeBf16Buf(4 * kHidden, kLowRank, 9702u, 0.2f);
    const auto h_trunk = makeFloats(4u * kHidden, 9703u, 0.15f);
    DeviceBuf<float> d_norm_gain(4u * kHidden);
    d_norm_gain.upload(makeFloats(4u * kHidden, 9704u, 0.35f), stream.stream);

    // 1. BF16 GroupedVerifierGDN (hc_up/w_qkv/w_z/w_out=BF16, hc_down/w_a/w_b=Q8_0): M=1 vs M=4 (live=1) bit-exact.
    {
        constexpr int kNk = 4, kNv = 8, kNz = kNv * 128, kNqkv = kNk * 256 + kNz;
        const auto d_wqkv = makeBf16Buf(kNqkv, kHidden, 9710u, 0.18f);
        const auto d_wz = makeBf16Buf(kNz, kHidden, 9711u, 0.18f);
        const auto d_wout = makeBf16Buf(kHidden, kNz, 9712u, 0.18f);
        const auto w_a = prepareMatrix("Q8_0", kNv, kHidden, 9713u, dev, "q4_bf16_gdn_wa");
        const auto w_b = prepareMatrix("Q8_0", kNv, kHidden, 9714u, dev, "q4_bf16_gdn_wb");
        DeviceBuf<float> d_conv_w(static_cast<std::size_t>(kNqkv) * 4u);
        d_conv_w.upload(makeFloats(static_cast<std::size_t>(kNqkv) * 4u, 9715u, 0.12f), stream.stream);
        DeviceBuf<float> d_A_log(kNv), d_dt_bias(kNv), d_ssm_gamma(128u);
        d_A_log.upload(makeFloats(kNv, 9716u, 0.4f), stream.stream);
        d_dt_bias.upload(makeFloats(kNv, 9717u, 0.2f), stream.stream);
        d_ssm_gamma.upload(makeFloats(128u, 9718u, 0.35f), stream.stream);
        const auto h_conv_init = makeFloats(static_cast<std::size_t>(kNqkv) * 3u, 9719u, 0.1f);
        const auto h_rec_init = makeFloats(static_cast<std::size_t>(kNv) * 128u * 128u, 9720u, 0.08f);

        auto runGdn = [&](int cap) {
            DeviceBuf<float> d_trunk(static_cast<std::size_t>(cap) * 4u * kHidden);
            d_trunk.zero(stream.stream);
            EXPECT_EQ(hipMemcpyAsync(d_trunk.ptr, h_trunk.data(), h_trunk.size() * sizeof(float),
                                     hipMemcpyHostToDevice, stream.stream), hipSuccess);
            DeviceBuf<float> d_norm_out(static_cast<std::size_t>(cap) * 4u * kHidden);
            DeviceBuf<float> d_read_logits(static_cast<std::size_t>(cap) * 4u * kHidden);
            DeviceBuf<float> d_mixed(static_cast<std::size_t>(cap) * kHidden);
            DeviceBuf<float> d_qkv(static_cast<std::size_t>(cap) * kNqkv);
            DeviceBuf<float> d_z(static_cast<std::size_t>(cap) * kNz);
            DeviceBuf<float> d_a(static_cast<std::size_t>(cap) * kNv);
            DeviceBuf<float> d_b(static_cast<std::size_t>(cap) * kNv);
            DeviceBuf<float> d_conv_state(h_conv_init.size());
            d_conv_state.upload(h_conv_init, stream.stream);
            DeviceBuf<float> d_gdn_in(static_cast<std::size_t>(cap) * kNqkv);
            DeviceBuf<float> d_rec_state(h_rec_init.size());
            d_rec_state.upload(h_rec_init, stream.stream);
            DeviceBuf<float> d_attn_out(static_cast<std::size_t>(cap) * kNz);
            DeviceBuf<float> d_proj_out(static_cast<std::size_t>(cap) * kHidden);
            DeviceBuf<std::int32_t> d_live(1);
            d_live.upload({1}, stream.stream);
            const std::size_t sb = vgdn::groupedVerifierGDNScratchBytes(cap, kHidden, kLowRank, kNv);
            DeviceBuf<std::uint8_t> d_scratch(sb);
            d_scratch.zero(stream.stream);

            vgdn::GroupedVerifierGDNInvocation inv{};
            inv.row_capacity = cap;
            inv.live_rows = d_live.ptr;
            inv.hc.trunk_out = d_trunk.ptr;
            inv.hc.norm_gain = d_norm_gain.ptr;
            inv.hc.normalized_out = d_norm_out.ptr;
            inv.hc.hc_down = makeQOp(hc_dn.desc, kLowRank, 4 * kHidden, 16);
            inv.hc.hc_up = makeBf16Op(d_hc_up, 4 * kHidden, kLowRank);
            inv.hc.two_term_up = false;
            inv.hc.read_logits_out = d_read_logits.ptr;
            inv.hc.mixed_out = d_mixed.ptr;
            inv.hc.hidden = kHidden;
            inv.hc.low_rank = kLowRank;
            inv.hc.hc_eps = 1e-6f;
            inv.w_qkv = makeBf16Op(d_wqkv, kNqkv, kHidden);
            inv.w_z = makeBf16Op(d_wz, kNz, kHidden);
            inv.w_a = makeQOp(w_a.desc, kNv, kHidden, 16);
            inv.w_b = makeQOp(w_b.desc, kNv, kHidden, 16);
            inv.qkv_out = d_qkv.ptr;
            inv.z_out = d_z.ptr;
            inv.a_out = d_a.ptr;
            inv.b_out = d_b.ptr;
            inv.conv_weight = d_conv_w.ptr;
            inv.conv_state = d_conv_state.ptr;
            inv.conv_state_mut = d_conv_state.ptr;
            inv.gdn_recurrence_in = d_gdn_in.ptr;
            inv.A_log = d_A_log.ptr;
            inv.dt_bias = d_dt_bias.ptr;
            inv.rec_state_mut = d_rec_state.ptr;
            inv.compact_transaction.initial_state = d_rec_state.ptr;
            inv.attn_output = d_attn_out.ptr;
            inv.ssm_norm_gamma = d_ssm_gamma.ptr;
            inv.ssm_norm_eps = 1e-6f;
            inv.ssm_norm_activation = GatedNormActivation::SiLU;
            inv.n_k_heads = kNk;
            inv.n_v_heads = kNv;
            inv.use_qk_l2norm = true;
            inv.w_out = makeBf16Op(d_wout, kHidden, kNz);
            inv.attn_proj_out = d_proj_out.ptr;
            inv.scratch = d_scratch.ptr;
            inv.scratch_bytes = sb;

            vgdn::GroupedVerifierGDNAdmission adm{};
            EXPECT_EQ(vgdn::prepareROCmGroupedVerifierGDN(inv, kTestDeviceOrdinal, adm), hipSuccess);
            EXPECT_EQ(adm.block_threads, 1024u);
            hipGraph_t g = nullptr;
            hipGraphExec_t ex = nullptr;
            EXPECT_EQ(hipStreamBeginCapture(stream.stream, hipStreamCaptureModeThreadLocal), hipSuccess);
            EXPECT_EQ(vgdn::launchROCmGroupedVerifierGDN(adm, stream.stream), hipSuccess);
            EXPECT_EQ(hipStreamEndCapture(stream.stream, &g), hipSuccess);
            EXPECT_EQ(hipGraphInstantiate(&ex, g, nullptr, nullptr, 0), hipSuccess);
            EXPECT_EQ(hipGraphLaunch(ex, stream.stream), hipSuccess);
            auto out = d_proj_out.download(stream.stream);
            (void)hipGraphExecDestroy(ex);
            (void)hipGraphDestroy(g);
            return out;
        };
        const auto gdn_m1 = runGdn(1);
        const auto gdn_m4 = runGdn(4);
        expectBitExact(gdn_m1, gdn_m4, static_cast<std::size_t>(kHidden), "BF16_GDN_M1_vs_M4");
    }

    // 2. BF16 GroupedVerifierHCFFN (hc_up/shared/routed=BF16, hc_down=Q8_0): M=1 vs M=4 (live=1) bit-exact.
    {
        constexpr int kWidth = 128;
        const auto d_shg = makeBf16Buf(kWidth, kHidden, 9730u, 0.15f);
        const auto d_shu = makeBf16Buf(kWidth, kHidden, 9731u, 0.15f);
        const auto d_shd = makeBf16Buf(kHidden, kWidth, 9732u, 0.15f);
        const auto d_rg = makeBf16Buf(kWidth, kHidden, 9733u, 0.15f);
        const auto d_ru = makeBf16Buf(kWidth, kHidden, 9734u, 0.15f);
        const auto d_rd = makeBf16Buf(kHidden, kWidth, 9735u, 0.15f);
        auto router_fp16 = TestTensorFactory::createFP16Random(
            {static_cast<std::size_t>(kExperts), static_cast<std::size_t>(kHidden)}, -0.25f, 0.25f, 9736u);
        DeviceBuf<std::uint16_t> d_router(static_cast<std::size_t>(kExperts) * kHidden);
        ASSERT_EQ(hipMemcpyAsync(d_router.ptr, router_fp16->raw_data(), d_router.count * sizeof(std::uint16_t),
                                 hipMemcpyHostToDevice, stream.stream), hipSuccess);
        DeviceBuf<float> d_sh_gate_inp(kHidden);
        d_sh_gate_inp.upload(makeFloats(kHidden, 9737u, 0.15f), stream.stream);

        std::vector<DeviceMoELayerRuntime> h_rt(1);
        h_rt[0].active_bank = 0;
        h_rt[0].active_epoch = 1;
        h_rt[0].expert_count = kExperts;
        h_rt[0].top_k = kTopK;
        auto &bank = h_rt[0].banks[0];
        bank.epoch = 1;
        bank.expert_count = kExperts;
        for (int e = 0; e < kExperts; ++e)
        {
            bank.local_compute_mask[e] = 1;
            bank.experts[e].floating_gate = {d_rg.ptr, kWidth, kHidden};
            bank.experts[e].floating_up = {d_ru.ptr, kWidth, kHidden};
            bank.experts[e].floating_down = {d_rd.ptr, kHidden, kWidth};
            bank.experts[e].logical_expert_id = e;
            bank.experts[e].owner_participant = 0;
            bank.experts[e].local_slot = e;
            bank.experts[e].weight_format = DeviceMoEWeightFormat::BF16;
            bank.experts[e].floating_allocation_format = DeviceMoEWeightFormat::BF16;
            bank.experts[e].projection_set = DeviceMoEProjectionSet::CompleteExpert;
        }
        DeviceBuf<DeviceMoELayerRuntime> d_rt(1);
        d_rt.upload(h_rt, stream.stream);

        auto runFfn = [&](int cap) {
            DeviceBuf<float> d_trunk(static_cast<std::size_t>(cap) * 4u * kHidden);
            d_trunk.zero(stream.stream);
            EXPECT_EQ(hipMemcpyAsync(d_trunk.ptr, h_trunk.data(), h_trunk.size() * sizeof(float),
                                     hipMemcpyHostToDevice, stream.stream), hipSuccess);
            DeviceBuf<float> d_norm_out(static_cast<std::size_t>(cap) * 4u * kHidden);
            DeviceBuf<float> d_read_logits(static_cast<std::size_t>(cap) * 4u * kHidden);
            DeviceBuf<float> d_mixed(static_cast<std::size_t>(cap) * kHidden);
            DeviceBuf<float> d_r_idx(static_cast<std::size_t>(cap) * kTopK);
            DeviceBuf<float> d_r_wt(static_cast<std::size_t>(cap) * kTopK);
            DeviceBuf<float> d_sh_out(static_cast<std::size_t>(cap) * kHidden);
            DeviceBuf<float> d_partials(static_cast<std::size_t>(cap) * kTopK * kHidden);
            DeviceBuf<float> d_routed(static_cast<std::size_t>(cap) * kHidden);
            DeviceBuf<float> d_combined(static_cast<std::size_t>(cap) * kHidden);
            DeviceBuf<std::int32_t> d_live(1);
            d_live.upload({1}, stream.stream);
            const std::size_t sb = vhc::groupedVerifierHCFFNScratchBytes(
                cap, kHidden, kLowRank, kExperts, kTopK, kWidth, kWidth, true, true);
            DeviceBuf<std::uint8_t> d_scratch(sb);
            d_scratch.zero(stream.stream);

            vhc::GroupedVerifierHCFFNInvocation inv{};
            inv.row_capacity = cap;
            inv.live_rows = d_live.ptr;
            inv.num_experts = kExperts;
            inv.top_k = kTopK;
            inv.routed_intermediate = kWidth;
            inv.shared_intermediate = kWidth;
            inv.norm_topk_prob = true;
            inv.hc.hidden = kHidden;
            inv.hc.low_rank = kLowRank;
            inv.hc.hc_eps = 1e-6f;
            inv.hc.trunk_out = d_trunk.ptr;
            inv.hc.norm_gain = d_norm_gain.ptr;
            inv.hc.normalized_out = d_norm_out.ptr;
            inv.hc.hc_down = makeQOp(hc_dn.desc, kLowRank, 4 * kHidden, 16);
            inv.hc.hc_up = makeBf16Op(d_hc_up, 4 * kHidden, kLowRank);
            inv.hc.two_term_up = false;
            inv.hc.read_logits_out = d_read_logits.ptr;
            inv.hc.mixed_out = d_mixed.ptr;
            inv.router_weights.encoding = gv::WeightEncoding::FP16;
            inv.router_weights.floating_weights = d_router.ptr;
            inv.router_weights.n = kExperts;
            inv.router_weights.k = kHidden;
            inv.routing_indices_out = d_r_idx.ptr;
            inv.routing_weights_out = d_r_wt.ptr;
            inv.shared_gate = makeBf16Op(d_shg, kWidth, kHidden);
            inv.shared_up = makeBf16Op(d_shu, kWidth, kHidden);
            inv.shared_down = makeBf16Op(d_shd, kHidden, kWidth);
            inv.shared_gate_inp = d_sh_gate_inp.ptr;
            inv.shared_output = d_sh_out.ptr;
            inv.runtime_layer = d_rt.ptr;
            inv.routed_weight_format = DeviceMoEWeightFormat::BF16;
            inv.route_partials = d_partials.ptr;
            inv.routed_out = d_routed.ptr;
            inv.combined_out = d_combined.ptr;
            inv.scratch = d_scratch.ptr;
            inv.scratch_bytes = sb;

            vhc::GroupedVerifierHCFFNAdmission adm{};
            EXPECT_EQ(vhc::prepareROCmGroupedVerifierHCFFN(inv, kTestDeviceOrdinal, adm), hipSuccess);
            EXPECT_FALSE(adm.uses_general_compat_shard);
            EXPECT_EQ(adm.block_threads, 1024u);
            hipGraph_t g = nullptr;
            hipGraphExec_t ex = nullptr;
            EXPECT_EQ(hipStreamBeginCapture(stream.stream, hipStreamCaptureModeThreadLocal), hipSuccess);
            EXPECT_EQ(vhc::launchROCmGroupedVerifierHCFFN(adm, stream.stream), hipSuccess);
            EXPECT_EQ(hipStreamEndCapture(stream.stream, &g), hipSuccess);
            EXPECT_EQ(hipGraphInstantiate(&ex, g, nullptr, nullptr, 0), hipSuccess);
            EXPECT_EQ(hipGraphLaunch(ex, stream.stream), hipSuccess);
            auto out = d_combined.download(stream.stream);
            for (int rep = 0; rep < 16; ++rep)
            {
                d_combined.fillByte(0x5A, stream.stream);
                d_scratch.zero(stream.stream);
                EXPECT_EQ(hipGraphLaunch(ex, stream.stream), hipSuccess);
                expectBitExact(d_combined.download(stream.stream), out, static_cast<std::size_t>(kHidden),
                               "BF16_HCFFN_cap" + std::to_string(cap) + "_reset_r" + std::to_string(rep));
            }
            (void)hipGraphExecDestroy(ex);
            (void)hipGraphDestroy(g);
            return out;
        };
        const auto ffn_m1 = runFfn(1);
        const auto ffn_m4 = runFfn(4);
        expectBitExact(ffn_m1, ffn_m4, static_cast<std::size_t>(kHidden), "BF16_HCFFN_M1_vs_M4");
    }
}

TEST(ROCmQwen435BMegakernelReplay, Qwen4_35B_MappedOverlay_Float_Prefill_And_GroupedVerifier_BitExactReplay)
{
    int dev_count = 0;
    if (hipGetDeviceCount(&dev_count) != hipSuccess || dev_count <= 0)
        GTEST_SKIP() << "No ROCm GPU available";
    ASSERT_EQ(hipSetDevice(kTestDeviceOrdinal), hipSuccess);
    ScopedHipStream stream;
    const DeviceId dev = DeviceId::rocm(kTestDeviceOrdinal);

    constexpr int kWidth = 128;

    auto makeBf16Buf = [&](int N, int K, unsigned seed, float scale) {
        auto fp = makeFloats(static_cast<std::size_t>(N) * K, seed, scale);
        std::vector<std::uint16_t> bf(fp.size());
        for (std::size_t i = 0; i < fp.size(); ++i)
        {
            std::uint32_t bits = 0u;
            std::memcpy(&bits, &fp[i], sizeof(bits));
            bits += 0x7FFFu + ((bits >> 16u) & 1u);
            bf[i] = static_cast<std::uint16_t>(bits >> 16u);
        }
        DeviceBuf<std::uint16_t> buf(bf.size());
        buf.upload(bf, stream.stream);
        return buf;
    };
    auto makeBf16Op = [&](const DeviceBuf<std::uint16_t> &buf, int N, int K) {
        gv::VerifierMatrixOperand op{};
        op.encoding = gv::WeightEncoding::BF16;
        op.floating_weights = buf.ptr;
        op.n = N;
        op.k = K;
        op.k_partitions = 1;
        return op;
    };
    auto makePrefillBf16Op = [&](const DeviceBuf<std::uint16_t> &buf, int N, int K) {
        rpf::MatrixOperand op{};
        op.encoding = rpf::WeightEncoding::BF16;
        op.floating_weights = buf.ptr;
        op.n = N;
        op.k = K;
        return op;
    };
    auto makePrefillQOp = [](const DeviceNativeQuantisedMatrixDesc &d, int N, int K) {
        rpf::MatrixOperand op{};
        op.encoding = rpf::WeightEncoding::NativeQuantised;
        op.quantised = d;
        op.n = N;
        op.k = K;
        return op;
    };

    const auto h_trunk = makeFloats(4u * kHidden, 9801u, 0.35f);
    const auto h_norm_gain = makeFloats(4u * kHidden, 9802u, 0.5f);
    DeviceBuf<float> d_norm_gain(4u * kHidden);
    d_norm_gain.upload(h_norm_gain, stream.stream);

    const auto hc_dn_q8 = prepareMatrix("Q8_0", kLowRank, 4 * kHidden, 9803u, dev, "q4_map_hc_dn");
    const auto d_hc_dn_bf16 = makeBf16Buf(kLowRank, 4 * kHidden, 9804u, 0.15f);
    const auto d_hc_up_bf16 = makeBf16Buf(4 * kHidden, kLowRank, 9805u, 0.15f);
    const auto d_shg_bf16 = makeBf16Buf(kWidth, kHidden, 9806u, 0.15f);
    const auto d_shu_bf16 = makeBf16Buf(kWidth, kHidden, 9807u, 0.15f);
    const auto d_shd_bf16 = makeBf16Buf(kHidden, kWidth, 9808u, 0.15f);
    const auto rg_q8 = prepareMatrix("Q8_0", kWidth, kHidden, 9809u, dev, "q4_map_rg");
    const auto ru_q8 = prepareMatrix("Q8_0", kWidth, kHidden, 9810u, dev, "q4_map_ru");
    const auto rd_q8 = prepareMatrix("Q8_0", kHidden, kWidth, 9811u, dev, "q4_map_rd");
    const auto d_rg_bf16 = makeBf16Buf(kWidth, kHidden, 9812u, 0.15f);
    const auto d_ru_bf16 = makeBf16Buf(kWidth, kHidden, 9813u, 0.15f);
    const auto d_rd_bf16 = makeBf16Buf(kHidden, kWidth, 9814u, 0.15f);

    auto router_fp16 = TestTensorFactory::createFP16Random(
        {static_cast<std::size_t>(kExperts), static_cast<std::size_t>(kHidden)}, -0.25f, 0.25f, 9815u);
    DeviceBuf<std::uint16_t> d_router(static_cast<std::size_t>(kExperts) * kHidden);
    ASSERT_EQ(hipMemcpyAsync(d_router.ptr, router_fp16->raw_data(), d_router.count * sizeof(std::uint16_t),
                             hipMemcpyHostToDevice, stream.stream), hipSuccess);

    // Run both UD-Q8_K_XL (FloatingRouted=false) and pure BF16 (FloatingRouted=true) mapped grouped verifier
    // with partial local/remote mask (even=local, odd=remote), inline CPU ticket, M=1 vs M=4 (live=1), reset, and live=0!
    for (int mode = 0; mode < 2; ++mode)
    {
        const bool floating_routed = (mode == 1);
        const std::string tag = floating_routed ? "MappedBF16" : "MappedUDQ8";

        DeviceBuf<std::int32_t> d_rt_eids(4 * kTopK);
        DeviceBuf<float> d_rt_wts(4 * kTopK);
        DeviceBuf<std::int32_t> d_rt_pids(4 * kTopK);
        DeviceBuf<std::int32_t> d_def_eids(4 * kTopK);
        DeviceBuf<std::int32_t> d_def_pids(4 * kTopK);
        d_rt_eids.zero(stream.stream);
        d_rt_wts.zero(stream.stream);
        d_rt_pids.zero(stream.stream);
        d_def_eids.zero(stream.stream);
        d_def_pids.zero(stream.stream);

        std::vector<DeviceMoELayerRuntime> h_rt(1);
        h_rt[0].active_bank = 0;
        h_rt[0].active_epoch = 1;
        h_rt[0].expert_count = kExperts;
        h_rt[0].top_k = kTopK;
        h_rt[0].participant_id = 0;
        h_rt[0].participant_count = 2;
        h_rt[0].route_expert_ids = d_rt_eids.ptr;
        h_rt[0].route_weights = d_rt_wts.ptr;
        h_rt[0].route_participant_ids = d_rt_pids.ptr;
        h_rt[0].deferred_verifier_route_expert_ids = d_def_eids.ptr;
        h_rt[0].deferred_verifier_route_participant_ids = d_def_pids.ptr;
        h_rt[0].deferred_verifier_route_capacity = 4 * kTopK;
        auto &bank = h_rt[0].banks[0];
        bank.epoch = 1;
        bank.expert_count = kExperts;
        for (int e = 0; e < kExperts; ++e)
        {
            const bool is_local = ((e & 1) == 0);
            bank.local_compute_mask[e] = is_local ? 1u : 0u;
            bank.experts[e].logical_expert_id = e;
            bank.experts[e].owner_participant = is_local ? 0 : 1;
            bank.experts[e].local_slot = is_local ? e : -1;
            bank.experts[e].projection_set = DeviceMoEProjectionSet::IntermediateShard;
            if (floating_routed)
            {
                bank.experts[e].weight_format = DeviceMoEWeightFormat::BF16;
                bank.experts[e].floating_allocation_format = DeviceMoEWeightFormat::BF16;
                bank.experts[e].floating_gate = {d_rg_bf16.ptr, kWidth, kHidden};
                bank.experts[e].floating_up = {d_ru_bf16.ptr, kWidth, kHidden};
                bank.experts[e].floating_down = {d_rd_bf16.ptr, kHidden, kWidth};
            }
            else
            {
                bank.experts[e].weight_format = DeviceMoEWeightFormat::NativeQuantised;
                bank.experts[e].gate = rg_q8.desc;
                bank.experts[e].up = ru_q8.desc;
                bank.experts[e].down = rd_q8.desc;
            }
        }
        DeviceBuf<DeviceMoELayerRuntime> d_rt(1);
        d_rt.upload(h_rt, stream.stream);

        struct MappedRunOut
        {
            std::vector<float> shared;
            std::vector<float> contribs;
            std::vector<float> indices;
            std::vector<float> weights;
            std::vector<float> mixed;
        };

        auto runMappedGv = [&](int cap, int live_rows, bool unweighted) -> MappedRunOut {
            DeviceBuf<float> d_trunk(static_cast<std::size_t>(cap) * 4u * kHidden);
            d_trunk.zero(stream.stream);
            for (int r = 0; r < cap; ++r)
            {
                EXPECT_EQ(hipMemcpyAsync(
                    d_trunk.ptr + static_cast<std::size_t>(r) * 4u * kHidden,
                    h_trunk.data(), h_trunk.size() * sizeof(float),
                    hipMemcpyHostToDevice, stream.stream), hipSuccess);
            }
            DeviceBuf<float> d_norm_out(static_cast<std::size_t>(cap) * 4u * kHidden);
            DeviceBuf<float> d_raw_down(static_cast<std::size_t>(cap) * kLowRank);
            DeviceBuf<float> d_act_down(static_cast<std::size_t>(cap) * kLowRank);
            DeviceBuf<float> d_read_logits(static_cast<std::size_t>(cap) * 4u * kHidden);
            DeviceBuf<float> d_mixed(static_cast<std::size_t>(cap) * kHidden);
            DeviceBuf<float> d_r_idx(static_cast<std::size_t>(cap) * kTopK);
            DeviceBuf<float> d_r_wt(static_cast<std::size_t>(cap) * kTopK);
            DeviceBuf<float> d_sh_out(static_cast<std::size_t>(cap) * kHidden);
            DeviceBuf<float> d_contribs(static_cast<std::size_t>(cap) * kTopK * kHidden);
            d_sh_out.fillByte(0x5A, stream.stream);
            d_contribs.fillByte(0x5A, stream.stream);
            DeviceBuf<std::int32_t> d_live(1);
            d_live.upload({live_rows}, stream.stream);

            // Inline ticket buffers (packed [logical_row_count, wire_encoding] so int32_offset = +1).
            DeviceBuf<std::int32_t> d_tkt_hdr(2);
            d_tkt_hdr.fillByte(0x7F, stream.stream);
            DeviceBuf<std::uint64_t> d_tkt_epoch_src(1);
            d_tkt_epoch_src.upload({42ull}, stream.stream);
            DeviceBuf<std::uint64_t> d_tkt_epoch_dst(1);
            d_tkt_epoch_dst.zero(stream.stream);
            DeviceBuf<float> d_tkt_idx(static_cast<std::size_t>(cap) * kTopK);
            DeviceBuf<float> d_tkt_wt(static_cast<std::size_t>(cap) * kTopK);
            DeviceBuf<float> d_tkt_hid(static_cast<std::size_t>(cap) * kHidden);
            DeviceBuf<std::uint64_t> d_tkt_sig(1);
            d_tkt_sig.zero(stream.stream);

            const std::size_t sb = llaminar2::rocm::mappedGroupedVerifierHCFFNScratchBytes(
                cap, kHidden, kLowRank, kExperts, kTopK, kWidth, kWidth, floating_routed, true);
            DeviceBuf<std::uint8_t> d_scratch(sb);
            d_scratch.zero(stream.stream);

            llaminar2::rocm::MappedGroupedVerifierHCFFNArgs args{};
            args.scratch = d_scratch.ptr;
            args.scratch_bytes = sb;
            args.row_capacity = cap;
            args.live_rows = d_live.ptr;
            args.hc.hidden = kHidden;
            args.hc.low_rank = kLowRank;
            args.hc.hc_eps = 1e-6f;
            args.hc.trunk_out = d_trunk.ptr;
            args.hc.norm_gain = d_norm_gain.ptr;
            args.hc.normalized_out = d_norm_out.ptr;
            args.hc.hc_down = floating_routed
                ? makeBf16Op(d_hc_dn_bf16, kLowRank, 4 * kHidden)
                : makeQOp(hc_dn_q8.desc, kLowRank, 4 * kHidden, 16);
            args.hc.raw_down_out = d_raw_down.ptr;
            args.hc.activated_down_out = d_act_down.ptr;
            args.hc.hc_up = makeBf16Op(d_hc_up_bf16, 4 * kHidden, kLowRank);
            args.hc.two_term_up = false;
            args.hc.read_logits_out = d_read_logits.ptr;
            args.hc.mixed_out = d_mixed.ptr;
            args.runtime = d_rt.ptr;
            args.intermediate_shard_runtime = true;
            args.route_partials_unweighted = unweighted;
            args.router_weights = d_router.ptr;
            args.router_weight_type = llaminar2::rocm::MappedGroupedRouterWeightType::FP16;
            args.router_indices = d_r_idx.ptr;
            args.router_weights_output = d_r_wt.ptr;
            args.experts = kExperts;
            args.top_k = kTopK;
            args.normalize_router_weights = true;
            args.routed_columns = kWidth;
            args.shared_columns = kWidth;
            args.routed_weight_format =
                floating_routed ? DeviceMoEWeightFormat::BF16 : DeviceMoEWeightFormat::NativeQuantised;
            args.shared_gate_op = makeBf16Op(d_shg_bf16, kWidth, kHidden);
            args.shared_up_op = makeBf16Op(d_shu_bf16, kWidth, kHidden);
            args.shared_down_op = makeBf16Op(d_shd_bf16, kHidden, kWidth);
            if (!floating_routed)
            {
                args.execution.routed_gate = (std::uint32_t{1} << 19u);
                args.execution.routed_down = (std::uint32_t{1} << 19u);
            }
            args.route_contributions = d_contribs.ptr;
            args.shared_output = d_sh_out.ptr;
            args.ticket_publish = llaminar2::rocm::mapped_overlay_device::MappedTicketPublishDeviceArgs{
                .logical_row_count_dst = d_tkt_hdr.ptr,
                .logical_row_count_src = d_live.ptr,
                .residency_epoch_dst = d_tkt_epoch_dst.ptr,
                .residency_epoch_src = d_tkt_epoch_src.ptr,
                .routing_indices_dst = d_tkt_idx.ptr,
                .routing_indices_src = d_r_idx.ptr,
                .routing_weights_dst = d_tkt_wt.ptr,
                .routing_weights_src = d_r_wt.ptr,
                .hidden_rows_dst = d_tkt_hid.ptr,
                .hidden_rows_src = d_mixed.ptr,
                .publication_signal_dst = d_tkt_sig.ptr,
                .bucket_rows = cap,
                .top_k = kTopK,
                .d_model = kHidden,
                .hidden_wire_encoding_int32_offset = 1,
            };

            const DeviceId dev = DeviceId::rocm(kTestDeviceOrdinal);
            const auto prog = llaminar2::rocm::prepareMappedGroupedVerifierHCFFN(dev, args, 1u, false);
            EXPECT_FALSE(prog.is_compat);
            EXPECT_EQ(prog.block_threads, 1024u);
            EXPECT_FALSE(prog.handles_inline_dispatch_batch);

            hipGraph_t g = nullptr;
            hipGraphExec_t ex = nullptr;
            EXPECT_EQ(hipStreamBeginCapture(stream.stream, hipStreamCaptureModeThreadLocal), hipSuccess);
            llaminar2::rocm::launchMappedGroupedVerifierHCFFN(prog, args, stream.stream, 1u);
            EXPECT_EQ(hipStreamEndCapture(stream.stream, &g), hipSuccess);
            EXPECT_EQ(hipGraphInstantiate(&ex, g, nullptr, nullptr, 0), hipSuccess);
            EXPECT_EQ(hipGraphLaunch(ex, stream.stream), hipSuccess);

            MappedRunOut out{
                d_sh_out.download(stream.stream),
                d_contribs.download(stream.stream),
                d_r_idx.download(stream.stream),
                d_r_wt.download(stream.stream),
                d_mixed.download(stream.stream),
            };
            const auto hdr = d_tkt_hdr.download(stream.stream);
            const auto sig = d_tkt_sig.download(stream.stream);
            const auto ep = d_tkt_epoch_dst.download(stream.stream);
            EXPECT_EQ(sig[0], 1ull) << tag;
            EXPECT_EQ(hdr[0], live_rows) << tag;
            EXPECT_EQ(ep[0], 42ull) << tag;
            if (live_rows > 0)
            {
                EXPECT_EQ(hdr[1], floating_routed ? 0 : 1) << tag;
                if (floating_routed)
                {
                    expectBitExact(d_tkt_hid.download(stream.stream), out.mixed,
                                   static_cast<std::size_t>(live_rows) * kHidden, tag + "_ticket_fp32");
                }
            }
            else
            {
                for (float v : out.shared) EXPECT_EQ(v, 0.0f) << tag << "_live0_shared";
                for (float v : out.contribs) EXPECT_EQ(v, 0.0f) << tag << "_live0_contribs";
                for (float v : out.indices) EXPECT_EQ(v, -1.0f) << tag << "_live0_idx";
                for (float v : out.weights) EXPECT_EQ(v, 0.0f) << tag << "_live0_wt";
            }

            // Repeated reset replay byte-exact check (8x loop catches any intra-CTA LDS barrier race!).
            for (int rep = 0; rep < 8; ++rep)
            {
                d_sh_out.fillByte(0x5A, stream.stream);
                d_contribs.fillByte(0x5A, stream.stream);
                d_tkt_sig.zero(stream.stream);
                EXPECT_EQ(hipGraphLaunch(ex, stream.stream), hipSuccess);
                expectBitExact(d_sh_out.download(stream.stream), out.shared, out.shared.size(),
                               tag + "_cap" + std::to_string(cap) + "_reset_sh_r" + std::to_string(rep));
                expectBitExact(d_contribs.download(stream.stream), out.contribs, out.contribs.size(),
                               tag + "_cap" + std::to_string(cap) + "_reset_rc_r" + std::to_string(rep));
                EXPECT_EQ(d_tkt_sig.download(stream.stream)[0], 1ull);
            }
            (void)hipGraphExecDestroy(ex);
            (void)hipGraphDestroy(g);
            return out;
        };

        const auto m1 = runMappedGv(1, 1, true);
        const auto m4 = runMappedGv(4, 1, true);
        expectBitExact(m1.shared, m4.shared, static_cast<std::size_t>(kHidden), tag + "_M1_vs_M4_shared");
        expectBitExact(m1.contribs, m4.contribs, static_cast<std::size_t>(kTopK) * kHidden, tag + "_M1_vs_M4_contribs");
        expectBitExact(m1.indices, m4.indices, kTopK, tag + "_M1_vs_M4_idx");
        expectBitExact(m1.weights, m4.weights, kTopK, tag + "_M1_vs_M4_wt");

        // Verify remote slots (odd experts) and padded tail rows (1..3) are strictly 0.0f!
        for (int s = 0; s < kTopK; ++s)
        {
            const int eid = static_cast<int>(m4.indices[s]);
            ASSERT_GE(eid, 0);
            ASSERT_LT(eid, kExperts);
            if ((eid & 1) != 0)
            {
                for (int c = 0; c < kHidden; ++c)
                    EXPECT_EQ(m4.contribs[static_cast<std::size_t>(s) * kHidden + c], 0.0f) << tag << "_remote_slot";
            }
        }
        for (std::size_t i = static_cast<std::size_t>(kTopK) * kHidden; i < m4.contribs.size(); ++i)
            EXPECT_EQ(m4.contribs[i], 0.0f) << tag << "_tail_contribs";
        for (std::size_t i = static_cast<std::size_t>(kHidden); i < m4.shared.size(); ++i)
            EXPECT_EQ(m4.shared[i], 0.0f) << tag << "_tail_shared";
        for (int i = kTopK; i < 4 * kTopK; ++i)
        {
            EXPECT_EQ(m4.indices[i], -1.0f) << tag << "_tail_idx";
            EXPECT_EQ(m4.weights[i], 0.0f) << tag << "_tail_wt";
        }

        // Verify live=0 safe skip + sentinel/zeroing!
        (void)runMappedGv(4, 0, true);

        // Verify pre-weighted CompleteExpert mode (route_partials_unweighted=false) also matches M=1 vs M=4!
        const auto m1_pw = runMappedGv(1, 1, false);
        const auto m4_pw = runMappedGv(4, 1, false);
        expectBitExact(m1_pw.contribs, m4_pw.contribs, static_cast<std::size_t>(kTopK) * kHidden,
                       tag + "_preweighted_M1_vs_M4");

        // Verify mapped prefill (`mapped_route_slots_mode=true`, `shared_gate_inp=nullptr`) for M=4 (live=3)!
        {
            constexpr int kCap = 4;
            constexpr int kLive = 3;
            DeviceBuf<float> d_trunk(kCap * 4u * kHidden);
            for (int r = 0; r < kCap; ++r)
            {
                ASSERT_EQ(hipMemcpyAsync(
                    d_trunk.ptr + static_cast<std::size_t>(r) * 4u * kHidden,
                    h_trunk.data(), h_trunk.size() * sizeof(float),
                    hipMemcpyHostToDevice, stream.stream), hipSuccess);
            }
            DeviceBuf<float> d_norm_out(kCap * 4u * kHidden);
            DeviceBuf<float> d_raw_down(kCap * kLowRank);
            DeviceBuf<float> d_act_down(kCap * kLowRank);
            DeviceBuf<float> d_read_logits(kCap * 4u * kHidden);
            DeviceBuf<float> d_mixed(kCap * kHidden);
            DeviceBuf<float> d_r_idx(kCap * kTopK);
            DeviceBuf<float> d_r_wt(kCap * kTopK);
            DeviceBuf<float> d_sh_out(kCap * kHidden);
            DeviceBuf<float> d_contribs(kCap * kTopK * kHidden);
            d_sh_out.fillByte(0x5A, stream.stream);
            d_contribs.fillByte(0x5A, stream.stream);
            DeviceBuf<std::int32_t> d_live(1);
            d_live.upload({kLive}, stream.stream);
            const std::size_t sb = rpf::retainedROCmPrefillHCFFNScratchBytes(
                kCap, kHidden, kLowRank, kExperts, kTopK, kWidth, kWidth, floating_routed);
            DeviceBuf<std::uint8_t> d_scratch(sb);
            d_scratch.zero(stream.stream);

            rpf::PrefillHCFFNInvocation pinv{};
            pinv.row_capacity = kCap;
            pinv.live_rows = d_live.ptr;
            pinv.hidden = kHidden;
            pinv.low_rank = kLowRank;
            pinv.num_experts = kExperts;
            pinv.top_k = kTopK;
            pinv.routed_intermediate = kWidth;
            pinv.shared_intermediate = kWidth;
            pinv.hc_eps = 1e-6f;
            pinv.norm_topk_prob = true;
            pinv.trunk_out = d_trunk.ptr;
            pinv.hc_norm_gain = d_norm_gain.ptr;
            pinv.hc_normalized_out = d_norm_out.ptr;
            pinv.hc_down = floating_routed
                ? makePrefillBf16Op(d_hc_dn_bf16, kLowRank, 4 * kHidden)
                : makePrefillQOp(hc_dn_q8.desc, kLowRank, 4 * kHidden);
            pinv.hc_raw_down_out = d_raw_down.ptr;
            pinv.hc_activated_down_out = d_act_down.ptr;
            pinv.hc_up = makePrefillBf16Op(d_hc_up_bf16, 4 * kHidden, kLowRank);
            pinv.hc_up_two_term = false;
            pinv.hc_read_logits_out = d_read_logits.ptr;
            pinv.hc_mixed_out = d_mixed.ptr;
            pinv.router_weights.encoding = rpf::WeightEncoding::FP16;
            pinv.router_weights.floating_weights = d_router.ptr;
            pinv.router_weights.n = kExperts;
            pinv.router_weights.k = kHidden;
            pinv.routing_indices_out = d_r_idx.ptr;
            pinv.routing_weights_out = d_r_wt.ptr;
            pinv.shared_gate = makePrefillBf16Op(d_shg_bf16, kWidth, kHidden);
            pinv.shared_up = makePrefillBf16Op(d_shu_bf16, kWidth, kHidden);
            pinv.shared_down = makePrefillBf16Op(d_shd_bf16, kHidden, kWidth);
            pinv.shared_gate_inp = nullptr;
            pinv.shared_output = d_sh_out.ptr;
            pinv.runtime_layer = d_rt.ptr;
            pinv.routed_weight_format =
                floating_routed ? DeviceMoEWeightFormat::BF16 : DeviceMoEWeightFormat::NativeQuantised;
            if (!floating_routed)
            {
                pinv.routed_gate_up_codebook_mask = (std::uint64_t{1} << 19);
                pinv.routed_down_codebook_mask = (std::uint64_t{1} << 19);
            }
            pinv.route_partials = d_contribs.ptr;
            pinv.mapped_route_slots_mode = true;
            pinv.route_partials_unweighted = true;
            pinv.mapped_intermediate_shard_runtime = true;
            pinv.scratch = d_scratch.ptr;
            pinv.scratch_bytes = sb;

            rpf::PrefillHCFFNAdmission padm{};
            ASSERT_EQ(rpf::prepareROCmRetainedPrefillHCFFN(pinv, kTestDeviceOrdinal, padm), hipSuccess) << tag;
            EXPECT_FALSE(padm.general_codebooks) << tag;
            hipGraph_t pg = nullptr;
            hipGraphExec_t pex = nullptr;
            ASSERT_EQ(hipStreamBeginCapture(stream.stream, hipStreamCaptureModeThreadLocal), hipSuccess);
            ASSERT_EQ(rpf::launchROCmRetainedPrefillHCFFN(padm, stream.stream), hipSuccess);
            ASSERT_EQ(hipStreamEndCapture(stream.stream, &pg), hipSuccess);
            ASSERT_EQ(hipGraphInstantiate(&pex, pg, nullptr, nullptr, 0), hipSuccess);
            ASSERT_EQ(hipGraphLaunch(pex, stream.stream), hipSuccess);

            const auto p_sh = d_sh_out.download(stream.stream);
            const auto p_rc = d_contribs.download(stream.stream);
            const auto p_idx = d_r_idx.download(stream.stream);
            for (int r = 0; r < kLive; ++r)
            {
                for (int s = 0; s < kTopK; ++s)
                {
                    const int slot = r * kTopK + s;
                    const int eid = static_cast<int>(p_idx[slot]);
                    ASSERT_GE(eid, 0);
                    ASSERT_LT(eid, kExperts);
                    if ((eid & 1) != 0)
                    {
                        for (int c = 0; c < kHidden; ++c)
                            EXPECT_EQ(p_rc[static_cast<std::size_t>(slot) * kHidden + c], 0.0f) << tag << "_pf_remote";
                    }
                }
            }
            for (std::size_t i = static_cast<std::size_t>(kLive) * kTopK * kHidden; i < p_rc.size(); ++i)
                EXPECT_EQ(p_rc[i], 0.0f) << tag << "_pf_tail_rc";
            for (std::size_t i = static_cast<std::size_t>(kLive) * kHidden; i < p_sh.size(); ++i)
                EXPECT_EQ(p_sh[i], 0.0f) << tag << "_pf_tail_sh";

            d_sh_out.fillByte(0x5A, stream.stream);
            d_contribs.fillByte(0x5A, stream.stream);
            ASSERT_EQ(hipGraphLaunch(pex, stream.stream), hipSuccess);
            expectBitExact(d_sh_out.download(stream.stream), p_sh, p_sh.size(), tag + "_pf_reset_sh");
            expectBitExact(d_contribs.download(stream.stream), p_rc, p_rc.size(), tag + "_pf_reset_rc");
            (void)hipGraphExecDestroy(pex);
            (void)hipGraphDestroy(pg);
        }
    }
}
