/**
 * @file Test__CUDARetainedGDNCodebookReplay.cpp
 * @brief Captured CUDA replay certification for the 11-quant HF `UD-*` GDN codebook closer
 *        (`Q8_Q6_Q8` [36/36 GDN layers of `UD-IQ2_XS` & `UD-Q2_K_XL`] and `Q8_Q6` [1L of `UD-IQ3_XXS`])
 *        across all 3 live CUDA GDN megakernels (`CUDARetainedPrefillGDN`, `CUDAGroupedVerifierGDN`,
 *        and `CUDARetainedGDN`).
 *
 * Drives the real production GPU weight-preparation pipeline (`makeGpuPreparedGemm` +
 * `exportNativeQuantisedMatrixDesc`) and real cooperative megakernels inside captured CUDA graphs
 * on explicit `cudaStreamNonBlocking` streams, proving:
 *  1. `CUDARetainedPrefillGDN`: `Q8_Q6_Q8` & `Q8_Q6` select their compile-time fast paths with
 *     0B spills, 0 compat counters, byte-identical captured reset replay, and tight parity vs
 *     `GeneralCompat` across both short (`M = 48`, BM64) and long (`M = 160`, BM128 + WY) chunks.
 *  2. `CUDAGroupedVerifierGDN`: `Q8_Q6_Q8` & `Q8_Q6` select their compile-time fast paths with
 *     0B spills, 0 compat counters, byte-identical captured reset replay, strict 0-ULP bitwise
 *     equivalence against `GeneralCompat` across `M = 1, 8, 16` (`SourceNative`) and `M = 8`
 *     (`MigrationReusable`), and strict 0-ULP serial-row equivalence against `M = 1`
 *     `CUDARetainedGDN` across every row `0..7`.
 *  3. `CUDARetainedGDN`: `Q8_Q6_Q8` & `Q8_Q6` select their compile-time 4-CTA/SM fast paths with
 *     0B spills, 0 compat counters, byte-identical captured reset replay, and strict 0-ULP bitwise
 *     equivalence against `CUDAGroupedVerifierGDN` `GeneralCompat` (`M = 1`) across both
 *     `KeyMajorValueContiguous` and `ValueMajorKeyContiguous` recurrence state layouts.
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include "backends/cuda/CUDAHardwareMetadata.h"
#include "execution/local_execution/coherence/GpuCoherence.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "interfaces/IWorkspaceConsumer.h"
#include "kernels/cuda/attention/CUDAQwenSparseAttention.h"
#include "kernels/cuda/gemm/CUDANativeQuantisedPrefillHostPolicy.h"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierGDN.h"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierQSA.h"
#include "kernels/cuda/qwen4exp/CUDARetainedGDN.h"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillGDN.h"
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
#include <vector>

namespace
{
    using namespace llaminar2;
    using namespace llaminar2::test;
    namespace pf = llaminar2::cuda::retained_prefill_gdn;
    namespace gv = llaminar2::cuda::grouped_verifier_gdn;
    namespace m1 = llaminar2::cuda::qwen4exp;

    constexpr int kHidden = 2560;
    constexpr int kLowRank = 320;
    constexpr int kNKHeads = 8;
    constexpr int kNVHeads = 24;
    constexpr int kNQkv = 2 * kNKHeads * 128 + kNVHeads * 128; // 5120
    constexpr int kNZ = kNVHeads * 128;                        // 3072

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
            throw std::runtime_error("No visible CUDA device available for GDN codebook replay");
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
        std::uint32_t seed,
        DeviceId device,
        const std::string &name,
        GPUPreparedWeightPoolLayout layout = GPUPreparedWeightPoolLayout::SourceNative)
    {
        const auto &fmt = quantizedMoEVerifierFormat(format_label);
        PreparedCUDAQuantMatrix out;
        out.host_tensor = fmt.create({static_cast<std::size_t>(n), static_cast<std::size_t>(k)}, seed);
        out.prepared = makeGpuPreparedGemm(out.host_tensor.get(), device, name, ModelContextId{seed}, layout);
        if (!out.prepared.kernel || !out.prepared.kernel->exportNativeQuantisedMatrixDesc(out.desc))
            throw std::runtime_error("exportNativeQuantisedMatrixDesc failed for " + std::string(format_label));
        return out;
    }

    std::vector<float> makeDeterministicFloats(std::size_t n, std::uint32_t seed, float scale)
    {
        std::vector<float> out(n);
        std::uint32_t s = seed ^ 0x9E3779B9u;
        for (std::size_t i = 0; i < n; ++i)
        {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            const float u = static_cast<float>(static_cast<std::int32_t>(s & 0xFFFFu) - 32768) * (1.0f / 32768.0f);
            out[i] = u * scale;
        }
        return out;
    }

    std::vector<std::uint16_t> floatToBf16Bits(const std::vector<float> &src)
    {
        std::vector<std::uint16_t> out(src.size());
        for (std::size_t i = 0; i < src.size(); ++i)
        {
            std::uint32_t bits = 0;
            std::memcpy(&bits, &src[i], sizeof(bits));
            const std::uint32_t lsb = (bits >> 16) & 1u;
            bits += 0x7FFFu + lsb;
            out[i] = static_cast<std::uint16_t>(bits >> 16);
        }
        return out;
    }

    double sumPerfCounter(const std::string &name)
    {
        const std::string domain = "qfn_cuda_megakernel";
        const auto records = PerfStatsCollector::snapshot({domain + "." + name});
        double total = 0.0;
        for (const auto &r : records)
        {
            if (r.domain == domain && r.name == name)
                total += r.value;
        }
        return total;
    }

    void expectBitwiseEqual(const std::vector<float> &actual, const std::vector<float> &expected, const char *label)
    {
        ASSERT_EQ(actual.size(), expected.size()) << label;
        std::size_t diffs = 0;
        std::size_t first_idx = 0;
        float first_a = 0.0f, first_e = 0.0f;
        for (std::size_t i = 0; i < actual.size(); ++i)
        {
            std::uint32_t ba = 0, be = 0;
            std::memcpy(&ba, &actual[i], sizeof(ba));
            std::memcpy(&be, &expected[i], sizeof(be));
            if (ba != be)
            {
                if (diffs == 0)
                {
                    first_idx = i;
                    first_a = actual[i];
                    first_e = expected[i];
                }
                ++diffs;
            }
        }
        EXPECT_EQ(diffs, 0u) << label << ": " << diffs << " non-zero-ULP diffs (first at idx=" << first_idx
                             << " actual=" << first_a << " expected=" << first_e << ")";
    }

    struct ParityStats
    {
        double cos_sim = 0.0;
        double rel_l2 = 0.0;
        double max_abs = 0.0;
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
            const double va = a[i];
            const double vb = b[i];
            dot += va * vb;
            na2 += va * va;
            nb2 += vb * vb;
            const double d = va - vb;
            diff2 += d * d;
            st.max_abs = std::max(st.max_abs, std::abs(d));
        }
        const double denom = std::sqrt(na2) * std::sqrt(nb2);
        st.cos_sim = (denom > 0.0) ? (dot / denom) : ((diff2 == 0.0) ? 1.0 : 0.0);
        st.rel_l2 = (nb2 > 0.0) ? std::sqrt(diff2 / nb2) : std::sqrt(diff2);
        return st;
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
        p.ordered_kpar = true;
        return p;
    }

    m1::CUDARetainedGDNProjection makeRetainedProj(
        const DeviceNativeQuantisedMatrixDesc &desc,
        float *output,
        int k_partitions)
    {
        m1::CUDARetainedGDNProjection p{};
        p.weights = desc;
        p.output = output;
        p.k_partitions = k_partitions;
        p.blocks_per_partition = (static_cast<int>(desc.blocks_per_row) + k_partitions - 1) / k_partitions;
        p.ordered_kpar = true;
        return p;
    }

    struct GDNWeightPack
    {
        PreparedCUDAQuantMatrix hc_down;
        PreparedCUDAQuantMatrix hc_up;
        PreparedCUDAQuantMatrix qkv;
        PreparedCUDAQuantMatrix z;
        PreparedCUDAQuantMatrix ssm_out;
        DeviceArray<float> norm_gain;
        DeviceArray<std::uint16_t> w_a_bf16;
        DeviceArray<std::uint16_t> w_b_bf16;
        DeviceArray<float> conv_weight;
        DeviceArray<float> A_log;
        DeviceArray<float> dt_bias;
        DeviceArray<float> ssm_norm_gamma;

        static GDNWeightPack create(
            const char *qkv_fmt,
            const char *z_fmt,
            const char *out_fmt,
            DeviceId device,
            cudaStream_t stream,
            std::uint32_t seed_base,
            GPUPreparedWeightPoolLayout layout = GPUPreparedWeightPoolLayout::SourceNative)
        {
            GDNWeightPack pack;
            pack.hc_down = prepareQuantMatrix("Q8_0", kLowRank, 4 * kHidden, seed_base + 1u, device, "gdn.hc_down", layout);
            pack.hc_up = prepareQuantMatrix("Q8_0", 4 * kHidden, kLowRank, seed_base + 2u, device, "gdn.hc_up", layout);
            pack.qkv = prepareQuantMatrix(qkv_fmt, kNQkv, kHidden, seed_base + 3u, device, "gdn.qkv", layout);
            pack.z = prepareQuantMatrix(z_fmt, kNZ, kHidden, seed_base + 4u, device, "gdn.z", layout);
            pack.ssm_out = prepareQuantMatrix(out_fmt, kHidden, kNZ, seed_base + 5u, device, "gdn.ssm_out", layout);

            pack.norm_gain = DeviceArray<float>(4 * kHidden);
            auto gain_h = makeDeterministicFloats(4 * kHidden, seed_base + 10u, 0.25f);
            for (float &v : gain_h) v += 1.0f;
            pack.norm_gain.upload(gain_h, stream);

            pack.w_a_bf16 = DeviceArray<std::uint16_t>(static_cast<std::size_t>(kNVHeads) * kHidden);
            pack.w_b_bf16 = DeviceArray<std::uint16_t>(static_cast<std::size_t>(kNVHeads) * kHidden);
            pack.w_a_bf16.upload(floatToBf16Bits(makeDeterministicFloats(static_cast<std::size_t>(kNVHeads) * kHidden, seed_base + 11u, 0.08f)), stream);
            pack.w_b_bf16.upload(floatToBf16Bits(makeDeterministicFloats(static_cast<std::size_t>(kNVHeads) * kHidden, seed_base + 12u, 0.08f)), stream);

            pack.conv_weight = DeviceArray<float>(static_cast<std::size_t>(kNQkv) * 4u);
            pack.conv_weight.upload(makeDeterministicFloats(static_cast<std::size_t>(kNQkv) * 4u, seed_base + 13u, 0.2f), stream);

            pack.A_log = DeviceArray<float>(kNVHeads);
            auto alog_h = makeDeterministicFloats(kNVHeads, seed_base + 14u, 0.3f);
            for (float &v : alog_h) v -= 1.2f;
            pack.A_log.upload(alog_h, stream);

            pack.dt_bias = DeviceArray<float>(kNVHeads);
            pack.dt_bias.upload(makeDeterministicFloats(kNVHeads, seed_base + 15u, 0.2f), stream);

            pack.ssm_norm_gamma = DeviceArray<float>(128);
            auto gamma_h = makeDeterministicFloats(128, seed_base + 16u, 0.15f);
            for (float &v : gamma_h) v += 1.0f;
            pack.ssm_norm_gamma.upload(gamma_h, stream);
            requireCUDA(cudaStreamSynchronize(stream), "GDNWeightPack::create sync");
            return pack;
        }
    };

    struct VerifierRunOutputs
    {
        std::vector<float> qkv;
        std::vector<float> z;
        std::vector<float> alpha;
        std::vector<float> beta;
        std::vector<float> rec_in;
        std::vector<float> attn_out;
        std::vector<float> ssm_out;
        std::vector<float> conv_state;
        std::vector<float> rec_state;
    };

    VerifierRunOutputs runGroupedVerifierCaptured(
        DeviceId device,
        cudaStream_t stream,
        const GDNWeightPack &pack,
        int rows,
        const std::vector<float> &trunk_h,
        const std::vector<float> &init_conv_h,
        const std::vector<float> &init_rec_h,
        GDNRecurrenceStateLayout state_layout,
        bool force_compat,
        gv::VerifierGDNCodebookMode expected_mode,
        const std::vector<int> &parents = {}) ///< Of each row, -1 for a root. Empty: one chain without a tree.
    {
        const std::size_t M = static_cast<std::size_t>(rows);
        DeviceArray<int> d_live_rows(1);
        d_live_rows.upload(std::vector<int>{rows}, stream);

        DeviceArray<float> d_trunk(M * 4u * kHidden);
        DeviceArray<float> d_norm(M * 4u * kHidden);
        DeviceArray<float> d_raw_down(M * kLowRank);
        DeviceArray<float> d_act_down(M * kLowRank);
        DeviceArray<float> d_read_logits(M * 4u * kHidden);
        DeviceArray<float> d_mixed(M * kHidden);
        DeviceArray<float> d_qkv(M * kNQkv);
        DeviceArray<float> d_z(M * kNZ);
        DeviceArray<float> d_alpha(M * kNVHeads);
        DeviceArray<float> d_beta(M * kNVHeads);
        DeviceArray<float> d_conv_state(static_cast<std::size_t>(kNQkv) * 3u);
        DeviceArray<float> d_rec_in(M * kNQkv);
        DeviceArray<float> d_rec_state(static_cast<std::size_t>(kNVHeads) * 128u * 128u);
        DeviceArray<float> d_attn_out(M * kNZ);
        DeviceArray<float> d_ssm_out(M * kHidden);

        const std::size_t scratch_bytes = gv::groupedVerifierGDNScratchBytes(rows, kHidden, kLowRank, kNVHeads);
        DeviceArray<std::uint8_t> d_scratch(scratch_bytes);

        gv::GroupedVerifierGDNInvocation inv{};
        inv.row_capacity = rows;
        inv.live_rows = d_live_rows.ptr;
        inv.hidden = kHidden;
        inv.low_rank = kLowRank;
        inv.hc_eps = 1e-6f;
        inv.has_previous_write = false;
        inv.trunk_out = d_trunk.ptr;
        inv.norm_gain = pack.norm_gain.ptr;
        inv.normalized_out = d_norm.ptr;
        if (force_compat)
        {
            // Trigger GeneralCompat on identical weights without executing injection (injection_out == nullptr).
            inv.hc_injection.encoding = gv::WeightEncoding::NativeQuantised;
            inv.injection_out = nullptr;
        }
        inv.hc_down = makeVerifierProj(pack.hc_down.desc, d_raw_down.ptr, 32);
        inv.activated_down_out = d_act_down.ptr;
        inv.hc_up_weights = pack.hc_up.desc;
        inv.read_logits_out = d_read_logits.ptr;
        inv.mixed_out = d_mixed.ptr;
        inv.qkv = makeVerifierProj(pack.qkv.desc, d_qkv.ptr, 10);
        inv.z = makeVerifierProj(pack.z.desc, d_z.ptr, 14);
        inv.alpha_alt.encoding = gv::WeightEncoding::BF16;
        inv.alpha_alt.floating_weights = pack.w_a_bf16.ptr;
        inv.alpha_alt.n = kNVHeads;
        inv.alpha_alt.k = kHidden;
        inv.beta_alt.encoding = gv::WeightEncoding::BF16;
        inv.beta_alt.floating_weights = pack.w_b_bf16.ptr;
        inv.beta_alt.n = kNVHeads;
        inv.beta_alt.k = kHidden;
        inv.alpha_output = d_alpha.ptr;
        inv.beta_output = d_beta.ptr;
        inv.conv_weight = pack.conv_weight.ptr;
        inv.conv_bias = nullptr;
        inv.conv_state = d_conv_state.ptr;
        inv.gdn_recurrence_in = d_rec_in.ptr;
        inv.A_log = pack.A_log.ptr;
        inv.dt_bias = pack.dt_bias.ptr;
        inv.recurrence_state = d_rec_state.ptr;
        inv.state_layout = state_layout;
        inv.attn_output = d_attn_out.ptr;
        inv.ssm_norm_gamma = pack.ssm_norm_gamma.ptr;
        inv.ssm_norm_eps = 1e-6f;
        inv.ssm_norm_subtract_one = false;
        inv.ssm_norm_activation = GatedNormActivation::SiLU;
        inv.n_k_heads = kNKHeads;
        inv.n_v_heads = kNVHeads;
        inv.global_v_offset = 0;
        inv.use_qk_l2norm = true;
        inv.ssm_out = makeVerifierProj(pack.ssm_out.desc, d_ssm_out.ptr, 16);
        inv.scratch = d_scratch.ptr;
        inv.scratch_bytes = scratch_bytes;

        const std::size_t conv_floats = static_cast<std::size_t>(kNQkv) * 3u;
        DeviceArray<llaminar2::cuda::grouped_verifier::VerifierTreeMeta> d_tree(1);
        DeviceArray<float> d_deltas(parents.empty() ? 1u : M * kNVHeads * gv::kCompactRecurrenceDeltaFloatsPerHead);
        DeviceArray<float> d_conv_rows(parents.empty() ? 1u : M * conv_floats);
        if (!parents.empty())
        {
            EXPECT_EQ(parents.size(), M);
            llaminar2::cuda::grouped_verifier::VerifierTreeMeta tree{};
            tree.is_leaf_mask = static_cast<std::uint16_t>((1u << M) - 1u);
            for (int row = 0; row < rows; ++row)
            {
                const int parent = parents[row];
                tree.parent_row[row] = static_cast<std::int8_t>(parent);
                tree.logical_depth[row] = parent < 0 ? 0u : tree.logical_depth[parent] + 1u;
                tree.ancestor_mask[row] = static_cast<std::uint16_t>((1u << row) | (parent < 0 ? 0u : tree.ancestor_mask[parent]));
                if (parent >= 0) tree.is_leaf_mask &= static_cast<std::uint16_t>(~(1u << parent));
            }
            d_tree.upload(std::vector{tree}, stream);
            inv.tree_meta = d_tree.ptr;
            inv.recurrence_compact_deltas = d_deltas.ptr;
            inv.conv_state_snapshots = d_conv_rows.ptr;
        }

        const double compat_before = sumPerfCounter("cuda_verifier_gdn_compat_codebook_dispatches");
        constexpr std::uint64_t kGen = 0x51500001u;
        const auto adm = gv::prepareCUDAGroupedVerifierGDN(device, inv, kGen);
        const double compat_after = sumPerfCounter("cuda_verifier_gdn_compat_codebook_dispatches");

        EXPECT_EQ(adm.mode, expected_mode);
        EXPECT_EQ(adm.native.resources().private_bytes, 0u);
        if (force_compat)
        {
            EXPECT_TRUE(gv::isVerifierGDNCompatCodebookMode(adm.mode));
            EXPECT_GT(compat_after, compat_before);
        }
        else
        {
            EXPECT_FALSE(gv::isVerifierGDNCompatCodebookMode(adm.mode));
            EXPECT_EQ(compat_after, compat_before);
        }

        ScopedCUDAGraphExec cap;
        requireCUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "BeginCapture GV");
        gv::launchCUDAGroupedVerifierGDN(adm, stream, kGen);
        requireCUDA(cudaStreamEndCapture(stream, &cap.graph), "EndCapture GV");
        requireCUDA(cudaGraphInstantiate(&cap.exec, cap.graph, nullptr, nullptr, 0), "GraphInstantiate GV");

        auto execute_once = [&]() -> VerifierRunOutputs {
            d_trunk.upload(trunk_h, stream);
            d_conv_state.upload(init_conv_h, stream);
            d_rec_state.upload(init_rec_h, stream);
            d_qkv.zero(stream);
            d_z.zero(stream);
            d_alpha.zero(stream);
            d_beta.zero(stream);
            d_rec_in.zero(stream);
            d_attn_out.zero(stream);
            d_ssm_out.zero(stream);
            d_scratch.zero(stream);
            requireCUDA(cudaGraphLaunch(cap.exec, stream), "GraphLaunch GV");
            requireCUDA(cudaStreamSynchronize(stream), "Sync GV");
            // The state after each row of a tree: its deltas along the path from the root, applied to the first state.
            std::vector<float> tree_states;
            for (int row = 0; row < static_cast<int>(parents.size()); ++row)
            {
                if (row == 0) expectBitwiseEqual(d_rec_state.download(stream), init_rec_h, "a tree leaves the state as it was");
                d_rec_state.upload(init_rec_h, stream);
                EXPECT_TRUE(gv::launchCUDAGroupedVerifierGDNRestoreRecurrenceCompactHostRow(
                    d_rec_state.ptr, d_deltas.ptr, row, rows, kNVHeads, device.ordinal, stream, state_layout, d_tree.ptr));
                const auto state = d_rec_state.download(stream);
                tree_states.insert(tree_states.end(), state.begin(), state.end());
            }
            if (!parents.empty())
                return {d_qkv.download(stream), d_z.download(stream), d_alpha.download(stream), d_beta.download(stream), d_rec_in.download(stream),
                    d_attn_out.download(stream), d_ssm_out.download(stream), d_conv_rows.download(stream), std::move(tree_states)};
            return {
                d_qkv.download(stream),
                d_z.download(stream),
                d_alpha.download(stream),
                d_beta.download(stream),
                d_rec_in.download(stream),
                d_attn_out.download(stream),
                d_ssm_out.download(stream),
                d_conv_state.download(stream),
                d_rec_state.download(stream),
            };
        };

        auto run1 = execute_once();
        auto run2 = execute_once();
        expectBitwiseEqual(run2.ssm_out, run1.ssm_out, "GV captured reset replay ssm_out");
        expectBitwiseEqual(run2.rec_state, run1.rec_state, "GV captured reset replay rec_state");
        expectBitwiseEqual(run2.conv_state, run1.conv_state, "GV captured reset replay conv_state");
        return run1;
    }

    VerifierRunOutputs runRetainedM1SerialCaptured(
        DeviceId device,
        cudaStream_t stream,
        const GDNWeightPack &pack,
        int rows,
        const std::vector<float> &trunk_h,
        const std::vector<float> &init_conv_h,
        const std::vector<float> &init_rec_h,
        GDNRecurrenceStateLayout state_layout,
        m1::RetainedGDNCodebookMode expected_mode)
    {
        DeviceArray<float> d_trunk(4u * kHidden);
        DeviceArray<float> d_norm(4u * kHidden);
        DeviceArray<std::int8_t> d_norm_codes(4u * kHidden);
        DeviceArray<float> d_norm_scales(4u * kHidden / 32u);
        DeviceArray<float> d_down_partials(32u * kLowRank);
        DeviceArray<float> d_raw_down(kLowRank);
        DeviceArray<float> d_act_down(kLowRank);
        DeviceArray<signed char> d_up_p(kLowRank);
        DeviceArray<signed char> d_up_r(kLowRank);
        DeviceArray<float> d_up_ps(kLowRank / 32u);
        DeviceArray<float> d_up_rs(kLowRank / 32u);
        DeviceArray<float> d_read_logits(4u * kHidden);
        DeviceArray<float> d_mixed(kHidden);
        DeviceArray<float> d_qkv(kNQkv);
        DeviceArray<float> d_z(kNZ);
        DeviceArray<float> d_alpha(kNVHeads);
        DeviceArray<float> d_beta(kNVHeads);
        DeviceArray<float> d_conv_state(static_cast<std::size_t>(kNQkv) * 3u);
        DeviceArray<float> d_rec_in(kNQkv);
        DeviceArray<float> d_rec_state(static_cast<std::size_t>(kNVHeads) * 128u * 128u);
        DeviceArray<float> d_attn_out(kNZ);
        DeviceArray<float> d_ssm_out(kHidden);
        const std::size_t scratch_bytes = m1::retainedCUDAGDNScratchBytes();
        DeviceArray<std::uint8_t> d_scratch(scratch_bytes);

        llaminar2::cuda::moe::RetainedHCPrefix hc{
            .write = {},
            .norm = {
                .extent = {1, nullptr},
                .hidden = kHidden,
                .epsilon = 1e-6f,
                .input = d_trunk.ptr,
                .gain = pack.norm_gain.ptr,
                .output = d_norm.ptr,
            },
            .down = pack.hc_down.desc,
            .down_partitions = {32, (4 * kHidden / 32 + 31) / 32},
            .down_fold = llaminar2::cuda::moe::HCDownFold::OrderedPartitions,
            .norm_codes = d_norm_codes.ptr,
            .norm_scales = d_norm_scales.ptr,
            .down_partials = d_down_partials.ptr,
            .raw_down = d_raw_down.ptr,
            .down_publication = {
                .rows = DeviceRowRange::fullyActive(1),
                .columns = kLowRank,
                .activated = d_act_down.ptr,
                .primary = d_up_p.ptr,
                .residual = d_up_r.ptr,
                .primaryScales = d_up_ps.ptr,
                .residualScales = d_up_rs.ptr,
            },
            .up = {
                .weights = pack.hc_up.desc,
                .rows = DeviceRowRange::fullyActive(1),
                .quantizer = Q8ResidualQuantizerPolicy::CUDAFloatScaleNativeReciprocal,
                .input = d_act_down.ptr,
                .output = d_read_logits.ptr,
                .primary = d_up_p.ptr,
                .residual = d_up_r.ptr,
                .primaryScales = d_up_ps.ptr,
                .residualScales = d_up_rs.ptr,
            },
            .mixed = d_mixed.ptr,
            .injection_weights = nullptr,
            .injection_output = nullptr,
            .injection_type = llaminar2::cuda::moe::RetainedHCInjectionType::FP32,
            .has_previous_write = false,
        };

        m1::CUDARetainedGDNInvocation inv{.hc = hc};
        inv.qkv = makeRetainedProj(pack.qkv.desc, d_qkv.ptr, 10);
        inv.z = makeRetainedProj(pack.z.desc, d_z.ptr, 14);
        inv.half = {
            pack.w_a_bf16.ptr,
            pack.w_b_bf16.ptr,
            d_alpha.ptr,
            d_beta.ptr,
            kNVHeads,
            m1::CUDARetainedGDNControlType::BF16,
            m1::CUDARetainedGDNControlType::BF16,
        };
        inv.conv_weight = pack.conv_weight.ptr;
        inv.conv_bias = nullptr;
        inv.conv_state = d_conv_state.ptr;
        inv.gdn_recurrence_in = d_rec_in.ptr;
        inv.A_log = pack.A_log.ptr;
        inv.dt_bias = pack.dt_bias.ptr;
        inv.recurrence_state = d_rec_state.ptr;
        inv.attn_output = d_attn_out.ptr;
        inv.ssm_norm_gamma = pack.ssm_norm_gamma.ptr;
        inv.ssm_norm_eps = 1e-6f;
        inv.ssm_norm_subtract_one = false;
        inv.ssm_norm_activation = GatedNormActivation::SiLU;
        inv.n_k_heads = kNKHeads;
        inv.n_v_heads = kNVHeads;
        inv.global_v_offset = 0;
        inv.use_qk_l2norm = true;
        inv.state_layout = state_layout;
        inv.ssm_out = makeRetainedProj(pack.ssm_out.desc, d_ssm_out.ptr, 16);
        inv.scratch = d_scratch.ptr;
        inv.scratch_bytes = scratch_bytes;

        const double compat_before = sumPerfCounter("cuda_retained_gdn_compat_codebook_dispatches");
        constexpr std::uint64_t kGen = 0x51500002u;
        const auto adm = m1::prepareCUDARetainedGDN(device, inv, kGen);
        const double compat_after = sumPerfCounter("cuda_retained_gdn_compat_codebook_dispatches");

        EXPECT_EQ(adm.mode, expected_mode);
        EXPECT_FALSE(m1::isRetainedGDNCompatCodebookMode(adm.mode));
        EXPECT_EQ(adm.native.resources().private_bytes, 0u);
        EXPECT_EQ(compat_after, compat_before);

        ScopedCUDAGraphExec cap;
        requireCUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "BeginCapture M1");
        m1::launchCUDARetainedGDN(adm, stream, kGen);
        requireCUDA(cudaStreamEndCapture(stream, &cap.graph), "EndCapture M1");
        requireCUDA(cudaGraphInstantiate(&cap.exec, cap.graph, nullptr, nullptr, 0), "GraphInstantiate M1");

        auto run_sequence = [&]() -> VerifierRunOutputs {
            VerifierRunOutputs out;
            out.qkv.reserve(static_cast<std::size_t>(rows) * kNQkv);
            out.z.reserve(static_cast<std::size_t>(rows) * kNZ);
            out.alpha.reserve(static_cast<std::size_t>(rows) * kNVHeads);
            out.beta.reserve(static_cast<std::size_t>(rows) * kNVHeads);
            out.rec_in.reserve(static_cast<std::size_t>(rows) * kNQkv);
            out.attn_out.reserve(static_cast<std::size_t>(rows) * kNZ);
            out.ssm_out.reserve(static_cast<std::size_t>(rows) * kHidden);

            d_conv_state.upload(init_conv_h, stream);
            d_rec_state.upload(init_rec_h, stream);
            d_scratch.zero(stream);

            for (int r = 0; r < rows; ++r)
            {
                const std::size_t row_off = static_cast<std::size_t>(r) * 4u * kHidden;
                std::vector<float> row_trunk(trunk_h.begin() + row_off, trunk_h.begin() + row_off + 4u * kHidden);
                d_trunk.upload(row_trunk, stream);
                requireCUDA(cudaGraphLaunch(cap.exec, stream), "GraphLaunch M1");
                requireCUDA(cudaStreamSynchronize(stream), "Sync M1");

                auto append = [](std::vector<float> &dst, const std::vector<float> &src) {
                    dst.insert(dst.end(), src.begin(), src.end());
                };
                append(out.qkv, d_qkv.download(stream));
                append(out.z, d_z.download(stream));
                append(out.alpha, d_alpha.download(stream));
                append(out.beta, d_beta.download(stream));
                append(out.rec_in, d_rec_in.download(stream));
                append(out.attn_out, d_attn_out.download(stream));
                append(out.ssm_out, d_ssm_out.download(stream));
            }
            out.conv_state = d_conv_state.download(stream);
            out.rec_state = d_rec_state.download(stream);
            return out;
        };

        auto seq1 = run_sequence();
        auto seq2 = run_sequence();
        expectBitwiseEqual(seq2.ssm_out, seq1.ssm_out, "M1 captured reset replay ssm_out");
        expectBitwiseEqual(seq2.rec_state, seq1.rec_state, "M1 captured reset replay rec_state");
        return seq1;
    }

    TEST(Test__CUDARetainedGDNCodebookReplay, PrefillGDN_Q8Q6Q8_And_Q8Q6_CaptureParityAndZeroCompat)
    {
        const DeviceId device = DeviceId::cuda(selectVisibleCUDA0());
        ScopedCUDAStream stream;

        struct CaseSpec
        {
            const char *label;
            const char *qkv_fmt;
            const char *z_fmt;
            const char *out_fmt;
            pf::PrefillGDNCodebookMode expected_mode;
            std::uint32_t seed;
        };

        const std::array<CaseSpec, 2> cases{{
            {"Q8_Q6_Q8_UD_IQ2_XS_Q2_K_XL", "Q8_0", "Q6_K", "Q8_0", pf::PrefillGDNCodebookMode::Q8_Q6_Q8, 6100u},
            {"Q8_Q6_UD_IQ3_XXS_1L", "Q8_0", "Q8_0", "Q6_K", pf::PrefillGDNCodebookMode::Q8_Q6, 6200u},
        }};

        for (const auto &cs : cases)
        {
            SCOPED_TRACE(cs.label);
            const auto pack = GDNWeightPack::create(cs.qkv_fmt, cs.z_fmt, cs.out_fmt, device, stream.stream, cs.seed);

            for (int rows : {48, 160})
            {
                SCOPED_TRACE("rows=" + std::to_string(rows));
                const std::size_t M = static_cast<std::size_t>(rows);
                const auto trunk_h = makeDeterministicFloats(M * 4u * kHidden, cs.seed + static_cast<std::uint32_t>(rows), 0.35f);
                const auto init_conv_h = makeDeterministicFloats(static_cast<std::size_t>(kNQkv) * 3u, cs.seed + 50u, 0.1f);
                const auto init_rec_h = makeDeterministicFloats(static_cast<std::size_t>(kNVHeads) * 128u * 128u, cs.seed + 60u, 0.05f);

                auto run_prefill = [&](bool force_compat) {
                    DeviceArray<int> d_live(1);
                    d_live.upload(std::vector<int>{rows}, stream.stream);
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

                    const std::size_t scratch_bytes =
                        pf::retainedCUDAPrefillGDNScratchBytes(rows, kHidden, kLowRank, kNKHeads, kNVHeads);
                    DeviceArray<std::uint8_t> d_scratch(scratch_bytes);

                    auto make_qop = [](const DeviceNativeQuantisedMatrixDesc &d) {
                        pf::PrefillMatrixOperand op{};
                        op.encoding = pf::WeightEncoding::NativeQuantised;
                        op.quantised = d;
                        op.n = d.n;
                        op.k = d.k;
                        return op;
                    };

                    pf::PrefillGDNInvocation inv{};
                    inv.row_capacity = rows;
                    inv.live_rows = d_live.ptr;
                    inv.hidden = kHidden;
                    inv.low_rank = kLowRank;
                    inv.hc_eps = 1e-6f;
                    inv.has_previous_write = false;
                    inv.trunk_out = d_trunk.ptr;
                    inv.norm_gain = pack.norm_gain.ptr;
                    inv.normalized_out = d_norm.ptr;
                    if (force_compat)
                    {
                        inv.injection.encoding = pf::WeightEncoding::NativeQuantised;
                        inv.injection.quantised.codebook_id = 0u;
                        inv.injection_out = nullptr;
                    }
                    inv.hc_down = make_qop(pack.hc_down.desc);
                    inv.raw_down_out = d_raw_down.ptr;
                    inv.activated_down_out = d_act_down.ptr;
                    inv.hc_up = make_qop(pack.hc_up.desc);
                    inv.read_logits_out = d_read_logits.ptr;
                    inv.mixed_out = d_mixed.ptr;
                    inv.w_qkv = make_qop(pack.qkv.desc);
                    inv.w_z = make_qop(pack.z.desc);
                    inv.w_a.encoding = pf::WeightEncoding::BF16;
                    inv.w_a.floating_weights = pack.w_a_bf16.ptr;
                    inv.w_a.n = kNVHeads;
                    inv.w_a.k = kHidden;
                    inv.w_b.encoding = pf::WeightEncoding::BF16;
                    inv.w_b.floating_weights = pack.w_b_bf16.ptr;
                    inv.w_b.n = kNVHeads;
                    inv.w_b.k = kHidden;
                    inv.qkv_out = d_qkv.ptr;
                    inv.z_out = d_z.ptr;
                    inv.a_out = d_a.ptr;
                    inv.b_out = d_b.ptr;
                    inv.conv_weight = pack.conv_weight.ptr;
                    inv.conv_bias = nullptr;
                    inv.conv_state = d_conv.ptr;
                    inv.gdn_recurrence_in = d_rec_in.ptr;
                    inv.A_log = pack.A_log.ptr;
                    inv.dt_bias = pack.dt_bias.ptr;
                    inv.recurrence_state = d_rec.ptr;
                    inv.state_layout = GDNRecurrenceStateLayout::KeyMajorValueContiguous;
                    inv.attn_output = d_attn.ptr;
                    inv.ssm_norm_gamma = pack.ssm_norm_gamma.ptr;
                    inv.ssm_norm_eps = 1e-6f;
                    inv.ssm_norm_subtract_one = false;
                    inv.ssm_norm_activation = GatedNormActivation::SiLU;
                    inv.n_k_heads = kNKHeads;
                    inv.n_v_heads = kNVHeads;
                    inv.global_v_offset = 0;
                    inv.use_qk_l2norm = true;
                    inv.ssm_out = make_qop(pack.ssm_out.desc);
                    inv.attn_proj_out = d_proj.ptr;
                    inv.scratch = d_scratch.ptr;
                    inv.scratch_bytes = scratch_bytes;

                    const double before = sumPerfCounter("cuda_prefill_gdn_compat_codebook_dispatches");
                    constexpr std::uint64_t kGen = 0x51500003u;
                    const auto adm = pf::prepareCUDARetainedPrefillGDN(device, inv, kGen);
                    const double after = sumPerfCounter("cuda_prefill_gdn_compat_codebook_dispatches");

                    EXPECT_EQ(adm.native.resources().private_bytes, 0u);
                    if (force_compat)
                    {
                        EXPECT_EQ(adm.mode, pf::PrefillGDNCodebookMode::GeneralCompat);
                        EXPECT_GT(after, before);
                    }
                    else
                    {
                        EXPECT_EQ(adm.mode, cs.expected_mode);
                        EXPECT_FALSE(pf::isPrefillGDNCompatCodebookMode(adm.mode));
                        EXPECT_EQ(after, before);
                    }

                    ScopedCUDAGraphExec cap;
                    requireCUDA(cudaStreamBeginCapture(stream.stream, cudaStreamCaptureModeThreadLocal), "BeginCapture PF");
                    pf::launchCUDARetainedPrefillGDN(adm, stream.stream, kGen);
                    requireCUDA(cudaStreamEndCapture(stream.stream, &cap.graph), "EndCapture PF");
                    requireCUDA(cudaGraphInstantiate(&cap.exec, cap.graph, nullptr, nullptr, 0), "GraphInstantiate PF");

                    auto exec_once = [&]() {
                        d_trunk.upload(trunk_h, stream.stream);
                        d_conv.upload(init_conv_h, stream.stream);
                        d_rec.upload(init_rec_h, stream.stream);
                        d_proj.zero(stream.stream);
                        d_scratch.zero(stream.stream);
                        requireCUDA(cudaGraphLaunch(cap.exec, stream.stream), "GraphLaunch PF");
                        requireCUDA(cudaStreamSynchronize(stream.stream), "Sync PF");
                        return std::tuple{d_proj.download(stream.stream), d_conv.download(stream.stream),
                                          d_rec.download(stream.stream), d_qkv.download(stream.stream),
                                          d_z.download(stream.stream)};
                    };
                    auto r1 = exec_once();
                    auto r2 = exec_once();
                    expectBitwiseEqual(std::get<0>(r2), std::get<0>(r1), "PF captured reset replay attn_proj_out");
                    expectBitwiseEqual(std::get<1>(r2), std::get<1>(r1), "PF captured reset replay conv_state");
                    expectBitwiseEqual(std::get<2>(r2), std::get<2>(r1), "PF captured reset replay rec_state");
                    return r1;
                };

                const auto fast_out = run_prefill(false);
                const auto compat_out = run_prefill(true);
                const auto st_qkv = computeParity(std::get<3>(fast_out), std::get<3>(compat_out));
                const auto st_z = computeParity(std::get<4>(fast_out), std::get<4>(compat_out));
                const auto st_proj = computeParity(std::get<0>(fast_out), std::get<0>(compat_out));
                const auto st_rec = computeParity(std::get<2>(fast_out), std::get<2>(compat_out));
                EXPECT_TRUE(st_qkv.all_finite);
                EXPECT_GT(st_qkv.cos_sim, 0.999999);
                EXPECT_LT(st_qkv.rel_l2, 5e-4);
                EXPECT_TRUE(st_z.all_finite);
                EXPECT_GT(st_z.cos_sim, 0.999999);
                EXPECT_LT(st_z.rel_l2, 5e-4);
                EXPECT_TRUE(st_proj.all_finite);
                EXPECT_GT(st_proj.cos_sim, 0.99999);
                EXPECT_LT(st_proj.rel_l2, 5e-3);
                EXPECT_TRUE(st_rec.all_finite);
                EXPECT_GT(st_rec.cos_sim, 0.99999);
                EXPECT_LT(st_rec.rel_l2, 2e-3);
            }
        }
    }

    TEST(Test__CUDARetainedGDNCodebookReplay, GroupedVerifierGDN_Q8Q6Q8_And_Q8Q6_ZeroUlpCompatAndSerialM1Replay)
    {
        const DeviceId device = DeviceId::cuda(selectVisibleCUDA0());
        ScopedCUDAStream stream;

        struct CaseSpec
        {
            const char *label;
            const char *qkv_fmt;
            const char *z_fmt;
            const char *out_fmt;
            gv::VerifierGDNCodebookMode gv_mode;
            m1::RetainedGDNCodebookMode m1_mode;
            std::uint32_t seed;
        };

        const std::array<CaseSpec, 2> cases{{
            {"Q8_Q6_Q8_UD_IQ2_XS_Q2_K_XL", "Q8_0", "Q6_K", "Q8_0",
             gv::VerifierGDNCodebookMode::Q8_Q6_Q8, m1::RetainedGDNCodebookMode::Q8_Q6_Q8, 7100u},
            {"Q8_Q6_UD_IQ3_XXS_1L", "Q8_0", "Q8_0", "Q6_K",
             gv::VerifierGDNCodebookMode::Q8_Q6, m1::RetainedGDNCodebookMode::Q8_Q6, 7200u},
        }};

        for (const auto &cs : cases)
        {
            SCOPED_TRACE(cs.label);
            const auto pack_native = GDNWeightPack::create(
                cs.qkv_fmt, cs.z_fmt, cs.out_fmt, device, stream.stream, cs.seed,
                GPUPreparedWeightPoolLayout::SourceNative);

            const auto init_conv_h = makeDeterministicFloats(static_cast<std::size_t>(kNQkv) * 3u, cs.seed + 50u, 0.1f);
            const auto init_rec_h = makeDeterministicFloats(static_cast<std::size_t>(kNVHeads) * 128u * 128u, cs.seed + 60u, 0.05f);

            for (int rows : {1, 8, 16})
            {
                SCOPED_TRACE("SourceNative M=" + std::to_string(rows));
                const auto trunk_h = makeDeterministicFloats(
                    static_cast<std::size_t>(rows) * 4u * kHidden, cs.seed + static_cast<std::uint32_t>(rows), 0.35f);

                const auto fast = runGroupedVerifierCaptured(
                    device, stream.stream, pack_native, rows, trunk_h, init_conv_h, init_rec_h,
                    GDNRecurrenceStateLayout::KeyMajorValueContiguous, /*force_compat=*/false, cs.gv_mode);
                const auto compat = runGroupedVerifierCaptured(
                    device, stream.stream, pack_native, rows, trunk_h, init_conv_h, init_rec_h,
                    GDNRecurrenceStateLayout::KeyMajorValueContiguous, /*force_compat=*/true,
                    gv::VerifierGDNCodebookMode::GeneralCompat);

                expectBitwiseEqual(fast.qkv, compat.qkv, "GV fast vs compat qkv");
                expectBitwiseEqual(fast.z, compat.z, "GV fast vs compat z");
                expectBitwiseEqual(fast.alpha, compat.alpha, "GV fast vs compat alpha");
                expectBitwiseEqual(fast.beta, compat.beta, "GV fast vs compat beta");
                expectBitwiseEqual(fast.rec_in, compat.rec_in, "GV fast vs compat rec_in");
                expectBitwiseEqual(fast.attn_out, compat.attn_out, "GV fast vs compat attn_out");
                expectBitwiseEqual(fast.ssm_out, compat.ssm_out, "GV fast vs compat ssm_out");
                expectBitwiseEqual(fast.conv_state, compat.conv_state, "GV fast vs compat conv_state");
                expectBitwiseEqual(fast.rec_state, compat.rec_state, "GV fast vs compat rec_state");

                if (rows == 8)
                {
                    const auto serial = runRetainedM1SerialCaptured(
                        device, stream.stream, pack_native, rows, trunk_h, init_conv_h, init_rec_h,
                        GDNRecurrenceStateLayout::KeyMajorValueContiguous, cs.m1_mode);
                    expectBitwiseEqual(fast.qkv, serial.qkv, "GV vs M1 serial qkv");
                    expectBitwiseEqual(fast.z, serial.z, "GV vs M1 serial z");
                    expectBitwiseEqual(fast.alpha, serial.alpha, "GV vs M1 serial alpha");
                    expectBitwiseEqual(fast.beta, serial.beta, "GV vs M1 serial beta");
                    expectBitwiseEqual(fast.rec_in, serial.rec_in, "GV vs M1 serial rec_in");
                    expectBitwiseEqual(fast.attn_out, serial.attn_out, "GV vs M1 serial attn_out");
                    expectBitwiseEqual(fast.ssm_out, serial.ssm_out, "GV vs M1 serial ssm_out");
                    expectBitwiseEqual(fast.conv_state, serial.conv_state, "GV vs M1 serial conv_state");
                    expectBitwiseEqual(fast.rec_state, serial.rec_state, "GV vs M1 serial rec_state");
                }
            }

            // Also certify MigrationReusable (PerBlockPlanes, non-coded fallback inside specialized mode) at M=8
            {
                SCOPED_TRACE("MigrationReusable M=8");
                const auto pack_mig = GDNWeightPack::create(
                    cs.qkv_fmt, cs.z_fmt, cs.out_fmt, device, stream.stream, cs.seed + 500u,
                    GPUPreparedWeightPoolLayout::MigrationReusable);
                const auto trunk_h = makeDeterministicFloats(8u * 4u * kHidden, cs.seed + 508u, 0.35f);
                const auto fast = runGroupedVerifierCaptured(
                    device, stream.stream, pack_mig, 8, trunk_h, init_conv_h, init_rec_h,
                    GDNRecurrenceStateLayout::KeyMajorValueContiguous, /*force_compat=*/false, cs.gv_mode);
                const auto compat = runGroupedVerifierCaptured(
                    device, stream.stream, pack_mig, 8, trunk_h, init_conv_h, init_rec_h,
                    GDNRecurrenceStateLayout::KeyMajorValueContiguous, /*force_compat=*/true,
                    gv::VerifierGDNCodebookMode::GeneralCompat);
                expectBitwiseEqual(fast.qkv, compat.qkv, "GV MigrationReusable qkv");
                expectBitwiseEqual(fast.z, compat.z, "GV MigrationReusable z");
                expectBitwiseEqual(fast.ssm_out, compat.ssm_out, "GV MigrationReusable ssm_out");
                expectBitwiseEqual(fast.rec_state, compat.rec_state, "GV MigrationReusable rec_state");
            }
        }
    }

    /** @test Several requests in one launch: a root for each, and its drafts as a chain below it. Each row has the bytes of its chain alone. */
    TEST(Test__CUDARetainedGDNCodebookReplay, GroupedVerifierGDN_TreePathsEqualSingleRows)
    {
        const DeviceId device = DeviceId::cuda(selectVisibleCUDA0());
        ScopedCUDAStream stream;
        const auto pack = GDNWeightPack::create("Q8_0", "Q6_K", "Q8_0", device, stream.stream, 7300u, GPUPreparedWeightPoolLayout::SourceNative);
        const auto conv = makeDeterministicFloats(static_cast<std::size_t>(kNQkv) * 3u, 7350u, 0.1f);
        const auto state = makeDeterministicFloats(static_cast<std::size_t>(kNVHeads) * 128u * 128u, 7360u, 0.05f);
        const std::vector<std::vector<int>> trees{
            {-1}, {-1, -1}, {-1, -1, -1, -1, -1, -1, -1, -1}, std::vector<int>(16, -1), // A token of each request.
            {-1, 0, 1, 2}, {-1, 0, 1, 2, -1, 4, 5, 6}, {-1, -1, 1, -1, 3, 4, -1}};      // Drafts of one, two and four requests.
        for (const auto layout : {GDNRecurrenceStateLayout::KeyMajorValueContiguous, GDNRecurrenceStateLayout::ValueMajorKeyContiguous})
            for (const auto &parents : trees)
            {
                const int rows = static_cast<int>(parents.size());
                SCOPED_TRACE("rows " + std::to_string(rows) + " roots " + std::to_string(std::ranges::count(parents, -1)) + " layout " + std::to_string(static_cast<int>(layout)));
                const auto trunk = makeDeterministicFloats(static_cast<std::size_t>(rows) * 4u * kHidden, 7300u + static_cast<std::uint32_t>(rows), 0.35f);
                const auto tree = runGroupedVerifierCaptured(device, stream.stream, pack, rows, trunk, conv, state, layout,
                    /*force_compat=*/false, gv::VerifierGDNCodebookMode::Q8_Q6_Q8, parents);
                for (int row = 0; row < rows; ++row)
                {
                    SCOPED_TRACE("row " + std::to_string(row));
                    std::vector<int> path;
                    for (int at = row; at >= 0; at = parents[at]) path.insert(path.begin(), at);
                    std::vector<float> alone_trunk;
                    for (const int at : path) alone_trunk.insert(alone_trunk.end(), trunk.begin() + at * 4 * kHidden, trunk.begin() + (at + 1) * 4 * kHidden);
                    const auto alone = runRetainedM1SerialCaptured(device, stream.stream, pack, static_cast<int>(path.size()), alone_trunk, conv, state, layout,
                        m1::RetainedGDNCodebookMode::Q8_Q6_Q8);
                    const auto equal = [&](const std::vector<float> &got, const std::vector<float> &want, const char *what) {
                        const std::size_t width = got.size() / rows, last = want.size() - width;
                        expectBitwiseEqual(std::vector<float>(got.begin() + row * width, got.begin() + (row + 1) * width), std::vector<float>(want.begin() + last, want.end()), what);
                    };
                    equal(tree.rec_in, alone.rec_in, "convolution");
                    equal(tree.attn_out, alone.attn_out, "recurrence");
                    equal(tree.ssm_out, alone.ssm_out, "output");
                    equal(tree.conv_state, alone.conv_state, "convolution state after the row");
                    equal(tree.rec_state, alone.rec_state, "recurrent state after the row");
                }
            }
    }

    TEST(Test__CUDARetainedGDNCodebookReplay, RetainedGDN_M1_Q8Q6Q8_And_Q8Q6_BothLayoutsZeroUlpReplay)
    {
        const DeviceId device = DeviceId::cuda(selectVisibleCUDA0());
        ScopedCUDAStream stream;

        struct CaseSpec
        {
            const char *label;
            const char *qkv_fmt;
            const char *z_fmt;
            const char *out_fmt;
            m1::RetainedGDNCodebookMode m1_mode;
            std::uint32_t seed;
        };

        const std::array<CaseSpec, 2> cases{{
            {"Q8_Q6_Q8_UD_IQ2_XS_Q2_K_XL", "Q8_0", "Q6_K", "Q8_0", m1::RetainedGDNCodebookMode::Q8_Q6_Q8, 8100u},
            {"Q8_Q6_UD_IQ3_XXS_1L", "Q8_0", "Q8_0", "Q6_K", m1::RetainedGDNCodebookMode::Q8_Q6, 8200u},
        }};

        for (const auto &cs : cases)
        {
            SCOPED_TRACE(cs.label);
            const auto pack = GDNWeightPack::create(cs.qkv_fmt, cs.z_fmt, cs.out_fmt, device, stream.stream, cs.seed);
            const auto trunk_h = makeDeterministicFloats(4u * kHidden, cs.seed + 1u, 0.35f);
            const auto init_conv_h = makeDeterministicFloats(static_cast<std::size_t>(kNQkv) * 3u, cs.seed + 50u, 0.1f);
            const auto init_rec_h = makeDeterministicFloats(static_cast<std::size_t>(kNVHeads) * 128u * 128u, cs.seed + 60u, 0.05f);

            for (auto layout : {GDNRecurrenceStateLayout::KeyMajorValueContiguous,
                                GDNRecurrenceStateLayout::ValueMajorKeyContiguous})
            {
                const auto m1_out = runRetainedM1SerialCaptured(
                    device, stream.stream, pack, 1, trunk_h, init_conv_h, init_rec_h, layout, cs.m1_mode);
                const auto compat_out = runGroupedVerifierCaptured(
                    device, stream.stream, pack, 1, trunk_h, init_conv_h, init_rec_h, layout,
                    /*force_compat=*/true, gv::VerifierGDNCodebookMode::GeneralCompat);

                expectBitwiseEqual(m1_out.qkv, compat_out.qkv, "M1 vs compat qkv");
                expectBitwiseEqual(m1_out.z, compat_out.z, "M1 vs compat z");
                expectBitwiseEqual(m1_out.alpha, compat_out.alpha, "M1 vs compat alpha");
                expectBitwiseEqual(m1_out.beta, compat_out.beta, "M1 vs compat beta");
                expectBitwiseEqual(m1_out.rec_in, compat_out.rec_in, "M1 vs compat rec_in");
                expectBitwiseEqual(m1_out.attn_out, compat_out.attn_out, "M1 vs compat attn_out");
                expectBitwiseEqual(m1_out.ssm_out, compat_out.ssm_out, "M1 vs compat ssm_out");
                expectBitwiseEqual(m1_out.conv_state, compat_out.conv_state, "M1 vs compat conv_state");
                expectBitwiseEqual(m1_out.rec_state, compat_out.rec_state, "M1 vs compat rec_state");
            }
        }
    }

    TEST(Test__CUDARetainedGDNCodebookReplay, RooflineDecodeGDN_Q5Q5_Q6Q6_Q5Q6Q5_Q8Only_ZeroUlpReplay)
    {
        const DeviceId device = DeviceId::cuda(selectVisibleCUDA0());
        ScopedCUDAStream stream;

        struct CaseSpec
        {
            const char *label;
            const char *qkv_fmt;
            const char *z_fmt;
            const char *out_fmt;
            gv::VerifierGDNCodebookMode gv_mode;
            m1::RetainedGDNCodebookMode m1_mode;
            std::uint32_t seed;
        };

        const std::array<CaseSpec, 4> cases{{
            {"Q5_Q5_UD_IQ1_S_30L", "Q5_K", "Q5_K", "Q5_K",
             gv::VerifierGDNCodebookMode::Q5_Q5, m1::RetainedGDNCodebookMode::Q5_Q5, 9100u},
            {"Q6_Q6_UD_IQ1_S_6L", "Q6_K", "Q6_K", "Q6_K",
             gv::VerifierGDNCodebookMode::Q6_Q6, m1::RetainedGDNCodebookMode::Q6_Q6, 9200u},
            {"Q5_Q6_Q5_MIXED", "Q5_K", "Q6_K", "Q5_K",
             gv::VerifierGDNCodebookMode::Q5_Q6_Q5, m1::RetainedGDNCodebookMode::Q5_Q6_Q5, 9300u},
            {"Q8Only_UD_Q8_K_XL", "Q8_0", "Q8_0", "Q8_0",
             gv::VerifierGDNCodebookMode::Q8Only, m1::RetainedGDNCodebookMode::Q8Only, 9400u},
        }};

        for (const auto &cs : cases)
        {
            SCOPED_TRACE(cs.label);
            const auto pack = GDNWeightPack::create(
                cs.qkv_fmt, cs.z_fmt, cs.out_fmt, device, stream.stream, cs.seed,
                GPUPreparedWeightPoolLayout::SourceNative);
            const auto init_conv_h = makeDeterministicFloats(static_cast<std::size_t>(kNQkv) * 3u, cs.seed + 50u, 0.1f);
            const auto init_rec_h = makeDeterministicFloats(static_cast<std::size_t>(kNVHeads) * 128u * 128u, cs.seed + 60u, 0.05f);

            for (int rows : {1, 8, 16})
            {
                SCOPED_TRACE("GV M=" + std::to_string(rows));
                const auto trunk_h = makeDeterministicFloats(
                    static_cast<std::size_t>(rows) * 4u * kHidden, cs.seed + static_cast<std::uint32_t>(rows), 0.35f);
                const auto fast = runGroupedVerifierCaptured(
                    device, stream.stream, pack, rows, trunk_h, init_conv_h, init_rec_h,
                    GDNRecurrenceStateLayout::KeyMajorValueContiguous, /*force_compat=*/false, cs.gv_mode);
                const auto compat = runGroupedVerifierCaptured(
                    device, stream.stream, pack, rows, trunk_h, init_conv_h, init_rec_h,
                    GDNRecurrenceStateLayout::KeyMajorValueContiguous, /*force_compat=*/true,
                    gv::VerifierGDNCodebookMode::GeneralCompat);

                expectBitwiseEqual(fast.qkv, compat.qkv, "GV fast vs compat qkv");
                expectBitwiseEqual(fast.z, compat.z, "GV fast vs compat z");
                expectBitwiseEqual(fast.alpha, compat.alpha, "GV fast vs compat alpha");
                expectBitwiseEqual(fast.beta, compat.beta, "GV fast vs compat beta");
                expectBitwiseEqual(fast.rec_in, compat.rec_in, "GV fast vs compat rec_in");
                expectBitwiseEqual(fast.attn_out, compat.attn_out, "GV fast vs compat attn_out");
                expectBitwiseEqual(fast.ssm_out, compat.ssm_out, "GV fast vs compat ssm_out");
                expectBitwiseEqual(fast.conv_state, compat.conv_state, "GV fast vs compat conv_state");
                expectBitwiseEqual(fast.rec_state, compat.rec_state, "GV fast vs compat rec_state");

                if (rows == 8)
                {
                    const auto serial = runRetainedM1SerialCaptured(
                        device, stream.stream, pack, rows, trunk_h, init_conv_h, init_rec_h,
                        GDNRecurrenceStateLayout::KeyMajorValueContiguous, cs.m1_mode);
                    expectBitwiseEqual(fast.ssm_out, serial.ssm_out, "GV vs M1 serial ssm_out");
                    expectBitwiseEqual(fast.conv_state, serial.conv_state, "GV vs M1 serial conv_state");
                    expectBitwiseEqual(fast.rec_state, serial.rec_state, "GV vs M1 serial rec_state");
                }
            }

            // Also verify ValueMajorKeyContiguous M=1 serial vs compat.
            {
                const auto trunk_h = makeDeterministicFloats(4u * kHidden, cs.seed + 77u, 0.35f);
                const auto m1_out = runRetainedM1SerialCaptured(
                    device, stream.stream, pack, 1, trunk_h, init_conv_h, init_rec_h,
                    GDNRecurrenceStateLayout::ValueMajorKeyContiguous, cs.m1_mode);
                const auto compat_out = runGroupedVerifierCaptured(
                    device, stream.stream, pack, 1, trunk_h, init_conv_h, init_rec_h,
                    GDNRecurrenceStateLayout::ValueMajorKeyContiguous, /*force_compat=*/true,
                    gv::VerifierGDNCodebookMode::GeneralCompat);
                expectBitwiseEqual(m1_out.ssm_out, compat_out.ssm_out, "M1 ValueMajor ssm_out");
                expectBitwiseEqual(m1_out.rec_state, compat_out.rec_state, "M1 ValueMajor rec_state");
            }
        }
    }

    TEST(Test__CUDARetainedGDNCodebookReplay, Qwen4_35B_TP2_GDN_And_QSA_M1_vs_M2_ZeroUlpReplay)
    {
        namespace qsa = llaminar2::cuda::grouped_verifier_qsa;
        const DeviceId device = DeviceId::cuda(selectVisibleCUDA0());
        ScopedCUDAStream stream;

        constexpr int kH = 2048;
        constexpr int kR = 256;
        constexpr int kNK = 8;
        constexpr int kNV = 16;
        constexpr int kQkv = 2 * kNK * 128 + kNV * 128; // 4096
        constexpr int kZ = kNV * 128;                   // 2048
        constexpr int kLQ = 8;
        constexpr int kLKV = 1;

        // 1. GDN GeneralCompat on Qwen4-35B TP=2 (hd_kb=52 > slots=48, global_v_offset=0 and 16)
        {
            const std::uint32_t seed = 43501u;
            const auto hc_down = prepareQuantMatrix("Q8_0", kR, 4 * kH, seed + 1u, device, "q4.gdn.hc_down");
            const auto hc_up = prepareQuantMatrix("Q6_K", 4 * kH, kR, seed + 2u, device, "q4.gdn.hc_up");
            const auto w_qkv = prepareQuantMatrix("Q5_K", kQkv, kH, seed + 3u, device, "q4.gdn.qkv");
            const auto w_z = prepareQuantMatrix("Q5_K", kZ, kH, seed + 4u, device, "q4.gdn.z");
            const auto w_out = prepareQuantMatrix("Q8_0", kH, kZ, seed + 5u, device, "q4.gdn.out");

            DeviceArray<float> norm_gain(4 * kH);
            auto gain_h = makeDeterministicFloats(4 * kH, seed + 10u, 0.25f);
            for (float &v : gain_h) v += 1.0f;
            norm_gain.upload(gain_h, stream.stream);

            DeviceArray<std::uint16_t> w_a(static_cast<std::size_t>(kNV) * kH);
            DeviceArray<std::uint16_t> w_b(static_cast<std::size_t>(kNV) * kH);
            w_a.upload(floatToBf16Bits(makeDeterministicFloats(static_cast<std::size_t>(kNV) * kH, seed + 11u, 0.08f)), stream.stream);
            w_b.upload(floatToBf16Bits(makeDeterministicFloats(static_cast<std::size_t>(kNV) * kH, seed + 12u, 0.08f)), stream.stream);

            DeviceArray<float> conv_w(static_cast<std::size_t>(kQkv) * 4u);
            conv_w.upload(makeDeterministicFloats(static_cast<std::size_t>(kQkv) * 4u, seed + 13u, 0.2f), stream.stream);
            DeviceArray<float> a_log(kNV);
            auto alog_h = makeDeterministicFloats(kNV, seed + 14u, 0.3f);
            for (float &v : alog_h) v -= 1.2f;
            a_log.upload(alog_h, stream.stream);
            DeviceArray<float> dt_bias(kNV);
            dt_bias.upload(makeDeterministicFloats(kNV, seed + 15u, 0.2f), stream.stream);
            DeviceArray<float> ssm_gamma(128);
            auto gamma_h = makeDeterministicFloats(128, seed + 16u, 0.15f);
            for (float &v : gamma_h) v += 1.0f;
            ssm_gamma.upload(gamma_h, stream.stream);

            const auto trunk2 = makeDeterministicFloats(2u * 4u * kH, seed + 20u, 0.35f);
            const auto init_conv = makeDeterministicFloats(static_cast<std::size_t>(kQkv) * 3u, seed + 21u, 0.1f);
            const auto init_rec = makeDeterministicFloats(static_cast<std::size_t>(kNV) * 128u * 128u, seed + 22u, 0.05f);

            for (int v_off : {0, 16})
            {
                SCOPED_TRACE("Qwen4-35B GDN global_v_offset=" + std::to_string(v_off));
                auto run_gdn = [&](int rows, const std::vector<float> &trunk_in,
                                   const std::vector<float> &conv_in, const std::vector<float> &rec_in) {
                    const std::size_t M = static_cast<std::size_t>(rows);
                    DeviceArray<int> d_live(1);
                    d_live.upload(std::vector<int>{rows}, stream.stream);
                    DeviceArray<float> d_trunk(M * 4u * kH), d_norm(M * 4u * kH), d_raw_down(M * kR),
                        d_act_down(M * kR), d_read_logits(M * 4u * kH), d_mixed(M * kH),
                        d_qkv(M * kQkv), d_z(M * kZ), d_alpha(M * kNV), d_beta(M * kNV),
                        d_conv(static_cast<std::size_t>(kQkv) * 3u), d_rec_in(M * kQkv),
                        d_rec(static_cast<std::size_t>(kNV) * 128u * 128u),
                        d_attn_out(M * kZ), d_ssm_out(M * kH);
                    const std::size_t sc_bytes = gv::groupedVerifierGDNScratchBytes(rows, kH, kR, kNV);
                    DeviceArray<std::uint8_t> d_sc(sc_bytes);
                    d_trunk.upload(trunk_in, stream.stream);
                    d_conv.upload(conv_in, stream.stream);
                    d_rec.upload(rec_in, stream.stream);
                    d_sc.zero(stream.stream);

                    gv::GroupedVerifierGDNInvocation inv{};
                    inv.row_capacity = rows;
                    inv.live_rows = d_live.ptr;
                    inv.hidden = kH;
                    inv.low_rank = kR;
                    inv.hc_eps = 1e-6f;
                    inv.trunk_out = d_trunk.ptr;
                    inv.norm_gain = norm_gain.ptr;
                    inv.normalized_out = d_norm.ptr;
                    inv.hc_down = makeVerifierProj(hc_down.desc, d_raw_down.ptr, 52);
                    inv.activated_down_out = d_act_down.ptr;
                    inv.hc_up_weights = hc_up.desc;
                    inv.read_logits_out = d_read_logits.ptr;
                    inv.mixed_out = d_mixed.ptr;
                    inv.qkv = makeVerifierProj(w_qkv.desc, d_qkv.ptr, 16);
                    inv.z = makeVerifierProj(w_z.desc, d_z.ptr, 16);
                    inv.alpha_alt.encoding = gv::WeightEncoding::BF16;
                    inv.alpha_alt.floating_weights = w_a.ptr;
                    inv.alpha_alt.n = kNV;
                    inv.alpha_alt.k = kH;
                    inv.beta_alt.encoding = gv::WeightEncoding::BF16;
                    inv.beta_alt.floating_weights = w_b.ptr;
                    inv.beta_alt.n = kNV;
                    inv.beta_alt.k = kH;
                    inv.alpha_output = d_alpha.ptr;
                    inv.beta_output = d_beta.ptr;
                    inv.conv_weight = conv_w.ptr;
                    inv.conv_state = d_conv.ptr;
                    inv.gdn_recurrence_in = d_rec_in.ptr;
                    inv.A_log = a_log.ptr;
                    inv.dt_bias = dt_bias.ptr;
                    inv.recurrence_state = d_rec.ptr;
                    inv.state_layout = GDNRecurrenceStateLayout::ValueMajorKeyContiguous;
                    inv.attn_output = d_attn_out.ptr;
                    inv.ssm_norm_gamma = ssm_gamma.ptr;
                    inv.ssm_norm_eps = 1e-6f;
                    inv.ssm_norm_activation = GatedNormActivation::SiLU;
                    inv.n_k_heads = kNK;
                    inv.n_v_heads = kNV;
                    inv.global_v_offset = v_off;
                    inv.use_qk_l2norm = true;
                    inv.ssm_out = makeVerifierProj(w_out.desc, d_ssm_out.ptr, 16);
                    inv.scratch = d_sc.ptr;
                    inv.scratch_bytes = sc_bytes;

                    constexpr std::uint64_t kGen = 0x51543501u;
                    const auto adm = gv::prepareCUDAGroupedVerifierGDN(device, inv, kGen);
                    gv::launchCUDAGroupedVerifierGDN(adm, stream.stream, kGen);
                    requireCUDA(cudaStreamSynchronize(stream.stream), "qwen4 gdn sync");
                    return VerifierRunOutputs{
                        d_qkv.download(stream.stream), d_z.download(stream.stream),
                        d_alpha.download(stream.stream), d_beta.download(stream.stream),
                        d_rec_in.download(stream.stream), d_attn_out.download(stream.stream),
                        d_ssm_out.download(stream.stream), d_conv.download(stream.stream),
                        d_rec.download(stream.stream),
                    };
                };

                const auto m2 = run_gdn(2, trunk2, init_conv, init_rec);
                std::vector<float> t0(trunk2.begin(), trunk2.begin() + 4 * kH);
                std::vector<float> t1(trunk2.begin() + 4 * kH, trunk2.end());
                const auto s0 = run_gdn(1, t0, init_conv, init_rec);
                const auto s1 = run_gdn(1, t1, s0.conv_state, s0.rec_state);
                std::vector<float> serial_ssm = s0.ssm_out;
                serial_ssm.insert(serial_ssm.end(), s1.ssm_out.begin(), s1.ssm_out.end());
                expectBitwiseEqual(m2.ssm_out, serial_ssm, "Qwen4-35B GDN M=2 vs serial M=1 ssm_out");
                expectBitwiseEqual(m2.conv_state, s1.conv_state, "Qwen4-35B GDN M=2 vs serial M=1 conv_state");
                expectBitwiseEqual(m2.rec_state, s1.rec_state, "Qwen4-35B GDN M=2 vs serial M=1 rec_state");
            }
        }

        // 2. QSA Post (wo=Q8_0, Q6_K, Q5_K) on Qwen4-35B TP=2 (local_q=8, k=2048, bm_post=false at M=1 vs true at M=2!)
        //    Uses the REAL production canonical M=1 k_partitions schedule AND tests BOTH DenseFA AND gpu_partials != nullptr
        //    (cudaQwenSparseQ81TilesOnly + cudaQwenSparseFP16TilesOnly -> CUDAGroupedVerifierQSAPost)!
        const int sm_count = cudaHardwareMetadata().at(device.ordinal).sm_count;
        for (const char *wo_fmt : {"Q8_0", "Q6_K", "Q5_K"})
        {
            SCOPED_TRACE(std::string("Qwen4-35B QSAPost wo=") + wo_fmt);
            const std::uint32_t seed = 43600u + static_cast<std::uint32_t>(wo_fmt[1]);
            const auto wo = prepareQuantMatrix(wo_fmt, kH, kLQ * 256, seed + 1u, device, "q4.qsa.wo");
            int ordered = 0, wo_kpar = 8;
            ASSERT_TRUE(cudaNativeQuantisedGemvTuned_queryCanonicalM1Schedule(
                wo.desc.source_codebook_id, kH, kLQ * 256, sm_count, &ordered, &wo_kpar));
            const auto gate2 = makeDeterministicFloats(2u * kLQ * 256u, seed + 2u, 0.4f);
            const auto attn2 = makeDeterministicFloats(2u * kLQ * 256u, seed + 3u, 0.35f);

            auto run_post = [&](int rows, const std::vector<float> &g_in, const std::vector<float> &a_in) {
                const std::size_t M = static_cast<std::size_t>(rows);
                DeviceArray<int> d_live(1);
                d_live.upload(std::vector<int>{rows}, stream.stream);
                DeviceArray<float> d_gate(M * kLQ * 256u), d_attn(M * kLQ * 256u), d_out(M * kH);
                const std::size_t sc_bytes = qsa::groupedVerifierQSAPostScratchBytes(rows, kLQ);
                DeviceArray<std::uint8_t> d_sc(sc_bytes);
                d_gate.upload(g_in, stream.stream);
                d_attn.upload(a_in, stream.stream);
                d_out.zero(stream.stream);
                d_sc.zero(stream.stream);

                qsa::GroupedVerifierQSAPostInvocation inv{};
                inv.row_capacity = rows;
                inv.live_rows = d_live.ptr;
                inv.local_q_heads = kLQ;
                inv.hidden = kH;
                inv.attention_parts = 0; // DenseFA direct attn_output -> tests gate + Q8 + bm_post Wo directly!
                inv.gpu_partials = nullptr;
                inv.fa_gate = d_gate.ptr;
                inv.attn_output = d_attn.ptr;
                inv.wo = makeVerifierProj(wo.desc, d_out.ptr, wo_kpar);
                inv.scratch = d_sc.ptr;
                inv.scratch_bytes = sc_bytes;

                constexpr std::uint64_t kGen = 0x51543601u;
                const auto adm = qsa::prepareCUDAGroupedVerifierQSAPost(device, inv, kGen);
                qsa::launchCUDAGroupedVerifierQSAPost(adm, stream.stream, kGen);
                requireCUDA(cudaStreamSynchronize(stream.stream), "qwen4 qsapost sync");
                return d_out.download(stream.stream);
            };

            const auto m2 = run_post(2, gate2, attn2);
            std::vector<float> g0(gate2.begin(), gate2.begin() + kLQ * 256);
            std::vector<float> g1(gate2.begin() + kLQ * 256, gate2.end());
            std::vector<float> a0(attn2.begin(), attn2.begin() + kLQ * 256);
            std::vector<float> a1(attn2.begin() + kLQ * 256, attn2.end());
            const auto s0 = run_post(1, g0, a0);
            const auto s1 = run_post(1, g1, a1);
            std::vector<float> serial = s0;
            serial.insert(serial.end(), s1.begin(), s1.end());
            const std::string lbl =
                std::string("Qwen4-35B QSAPost M=2 vs serial M=1 wo_out kpar=") + std::to_string(wo_kpar);
            expectBitwiseEqual(m2, serial, lbl.c_str());
        }

        // 2b. Full cudaQwenSparseQ81TilesOnly + cudaQwenSparseFP16TilesOnly -> CUDAGroupedVerifierQSAPost
        //     on Qwen4-35B TP=2 (gqa=8, local_q=8, q_start=0 and 8, kv_start=0 and 1, M=1 vs M=2)!
        {
            constexpr int kPrefix = 14;
            constexpr int kTokCap = 64;
            const std::uint32_t seed = 43650u;
            const auto wo = prepareQuantMatrix("Q5_K", kH, kLQ * 256, seed + 1u, device, "q4.qsa_full.wo");
            int ordered = 0, wo_kpar = 8;
            ASSERT_TRUE(cudaNativeQuantisedGemvTuned_queryCanonicalM1Schedule(
                wo.desc.source_codebook_id, kH, kLQ * 256, sm_count, &ordered, &wo_kpar));
            const auto query2 = makeDeterministicFloats(2u * kLQ * 256u, seed + 2u, 0.45f);
            const auto gate2 = makeDeterministicFloats(2u * kLQ * 256u, seed + 3u, 0.35f);
            const auto k_f32 = makeDeterministicFloats(static_cast<std::size_t>(kTokCap) * kLKV * 256u, seed + 4u, 0.3f);
            const auto v_f32 = makeDeterministicFloats(static_cast<std::size_t>(kTokCap) * kLKV * 256u, seed + 5u, 0.3f);

            // Build FP16 and Q8_1 KV banks on host
            std::vector<std::uint16_t> k_fp16(k_f32.size()), v_fp16(v_f32.size());
            for (std::size_t i = 0; i < k_f32.size(); ++i)
            {
                k_fp16[i] = __half_as_ushort(__float2half(k_f32[i]));
                v_fp16[i] = __half_as_ushort(__float2half(v_f32[i]));
            }
            const std::size_t num_q81 = k_f32.size() / 32u;
            std::vector<Q8_1Block> k_q81(num_q81), v_q81(num_q81);
            auto pack_q81 = [](const std::vector<float> &src, std::vector<Q8_1Block> &dst) {
                for (std::size_t b = 0; b < dst.size(); ++b)
                {
                    float amax = 0.0f;
                    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[b * 32u + i]));
                    const float d = amax > 0.0f ? (amax / 127.0f) : 0.0f;
                    const float id = d > 0.0f ? (1.0f / d) : 0.0f;
                    dst[b].d = __half_as_ushort(__float2half(d));
                    int sum_q = 0;
                    for (int i = 0; i < 32; ++i)
                    {
                        const int q = std::max(-127, std::min(127, static_cast<int>(std::lrintf(src[b * 32u + i] * id))));
                        dst[b].qs[i] = static_cast<std::int8_t>(q);
                        sum_q += q;
                    }
                    dst[b].sum_qs = static_cast<std::int16_t>(sum_q);
                }
            };
            pack_q81(k_f32, k_q81);
            pack_q81(v_f32, v_q81);

            DeviceArray<std::uint16_t> d_k_fp16(k_fp16.size()), d_v_fp16(v_fp16.size());
            d_k_fp16.upload(k_fp16, stream.stream);
            d_v_fp16.upload(v_fp16, stream.stream);
            DeviceArray<Q8_1Block> d_k_q81(num_q81), d_v_q81(num_q81);
            d_k_q81.upload(k_q81, stream.stream);
            d_v_q81.upload(v_q81, stream.stream);

            for (bool use_q81 : {true, false})
            {
                for (int tp_rank : {0, 1})
                {
                    SCOPED_TRACE(std::string(use_q81 ? "Q8_1" : "FP16") + " tp_rank=" + std::to_string(tp_rank));
                    auto run_qsa_post = [&](int rows, int prefix, const std::vector<float> &q_in, const std::vector<float> &g_in) {
                        const std::size_t M = static_cast<std::size_t>(rows);
                        const int parts = use_q81 ? 8 : 33;
                        DeviceArray<int> d_live(1);
                        d_live.upload(std::vector<int>{rows}, stream.stream);
                        DeviceArray<llaminar2::qwen4exp::QwenSparseReplay> d_replay(1);
                        llaminar2::qwen4exp::QwenSparseReplay rep{};
                        rep.live_rows = rows;
                        rep.prefix_tokens = prefix;
                        rep.position_origin = 0;
                        d_replay.upload(std::vector<llaminar2::qwen4exp::QwenSparseReplay>{rep}, stream.stream);

                        std::vector<std::int32_t> sel_h(M * llaminar2::qwen4exp::QwenSparseSelected, 0);
                        std::vector<std::int32_t> cnt_h(M, 0);
                        for (int r = 0; r < rows; ++r)
                        {
                            cnt_h[r] = prefix + r + 1;
                            for (int t = 0; t < cnt_h[r]; ++t)
                                sel_h[static_cast<std::size_t>(r) * llaminar2::qwen4exp::QwenSparseSelected + t] = t;
                        }
                        DeviceArray<std::int32_t> d_sel(sel_h.size()), d_cnt(M);
                        d_sel.upload(sel_h, stream.stream);
                        d_cnt.upload(cnt_h, stream.stream);

                        DeviceArray<float> d_q(M * kLQ * 256u), d_g(M * kLQ * 256u),
                            d_attn(M * kLQ * 256u), d_wo_out(M * kH);
                        d_q.upload(q_in, stream.stream);
                        d_g.upload(g_in, stream.stream);
                        d_attn.zero(stream.stream);
                        d_wo_out.zero(stream.stream);

                        DeviceArray<llaminar2::qwen4exp::QwenSparseAttentionPartial> d_partials(
                            M * static_cast<std::size_t>(kLQ) * static_cast<std::size_t>(parts));
                        d_partials.zero(stream.stream);

                        llaminar2::qwen4exp::QwenSparseAttention ap{};
                        ap.replay = d_replay.ptr;
                        ap.query = d_q.ptr;
                        ap.kv.keys.codec = use_q81 ? TensorType::Q8_1 : TensorType::FP16;
                        ap.kv.values.codec = use_q81 ? TensorType::Q8_1 : TensorType::FP16;
                        ap.kv.keys.data = use_q81 ? static_cast<const void *>(d_k_q81.ptr) : static_cast<const void *>(d_k_fp16.ptr);
                        ap.kv.values.data = use_q81 ? static_cast<const void *>(d_v_q81.ptr) : static_cast<const void *>(d_v_fp16.ptr);
                        const std::size_t h_stride = use_q81 ? (8u * sizeof(Q8_1Block)) : (256u * sizeof(std::uint16_t));
                        ap.kv.keys.head_stride_bytes = h_stride;
                        ap.kv.values.head_stride_bytes = h_stride;
                        ap.kv.keys.token_stride_bytes = static_cast<std::size_t>(kLKV) * h_stride;
                        ap.kv.values.token_stride_bytes = static_cast<std::size_t>(kLKV) * h_stride;
                        ap.kv.keys.q81_hadamard_basis = use_q81 ? kv_hadamard::KVHadamardBasis::FullHead : kv_hadamard::KVHadamardBasis::None;
                        ap.kv.values.q81_hadamard_basis = use_q81 ? kv_hadamard::KVHadamardBasis::FullHead : kv_hadamard::KVHadamardBasis::None;
                        ap.kv.addressing = llaminar2::qwen4exp::QwenSparseKVAddressing::Contiguous;
                        ap.selected = d_sel.ptr;
                        ap.selected_count = d_cnt.ptr;
                        ap.output = d_attn.ptr;
                        ap.gpu_partials = d_partials.ptr;
                        ap.row_capacity = rows;
                        ap.token_capacity = kTokCap;
                        ap.query_heads = kLQ;
                        ap.kv_heads = kLKV;
                        ap.query_head_start = tp_rank * kLQ;
                        ap.kv_head_start = tp_rank * kLKV;
                        ap.gqa_group_size = 8;
                        ap.arithmetic = use_q81
                            ? llaminar2::qwen4exp::QwenSparseAttentionArithmetic::FixedFP32
                            : llaminar2::qwen4exp::QwenSparseAttentionArithmetic::TileFP16WithFP32Totals33;

                        if (use_q81)
                            llaminar2::qwen4exp::cudaQwenSparseQ81TilesOnly(ap, stream.stream);
                        else
                            llaminar2::qwen4exp::cudaQwenSparseFP16TilesOnly(ap, stream.stream);

                        const std::size_t sc_bytes = qsa::groupedVerifierQSAPostScratchBytes(rows, kLQ);
                        DeviceArray<std::uint8_t> d_sc(sc_bytes);
                        d_sc.zero(stream.stream);

                        qsa::GroupedVerifierQSAPostInvocation inv{};
                        inv.row_capacity = rows;
                        inv.live_rows = d_live.ptr;
                        inv.local_q_heads = kLQ;
                        inv.hidden = kH;
                        inv.attention_parts = parts;
                        inv.v_hadamard_basis = ap.kv.values.q81_hadamard_basis;
                        inv.gpu_partials = d_partials.ptr;
                        inv.selected_count = d_cnt.ptr;
                        inv.fa_gate = d_g.ptr;
                        inv.attn_output = d_attn.ptr;
                        inv.wo = makeVerifierProj(wo.desc, d_wo_out.ptr, wo_kpar);
                        inv.scratch = d_sc.ptr;
                        inv.scratch_bytes = sc_bytes;

                        constexpr std::uint64_t kGen = 0x51543602u;
                        const auto adm = qsa::prepareCUDAGroupedVerifierQSAPost(device, inv, kGen);
                        qsa::launchCUDAGroupedVerifierQSAPost(adm, stream.stream, kGen);
                        requireCUDA(cudaStreamSynchronize(stream.stream), "qwen4 qsa full post sync");
                        return std::make_pair(d_attn.download(stream.stream), d_wo_out.download(stream.stream));
                    };

                    const auto m2 = run_qsa_post(2, kPrefix, query2, gate2);
                    std::vector<float> q0(query2.begin(), query2.begin() + kLQ * 256);
                    std::vector<float> q1(query2.begin() + kLQ * 256, query2.end());
                    std::vector<float> g0(gate2.begin(), gate2.begin() + kLQ * 256);
                    std::vector<float> g1(gate2.begin() + kLQ * 256, gate2.end());
                    const auto s0 = run_qsa_post(1, kPrefix, q0, g0);
                    const auto s1 = run_qsa_post(1, kPrefix + 1, q1, g1);
                    auto cat = [](const std::vector<float> &a, const std::vector<float> &b) {
                        std::vector<float> r = a;
                        r.insert(r.end(), b.begin(), b.end());
                        return r;
                    };
                    expectBitwiseEqual(m2.first, cat(s0.first, s1.first), "Qwen4-35B QSA+Post attn_out M=2 vs M=1");
                    expectBitwiseEqual(m2.second, cat(s0.second, s1.second), "Qwen4-35B QSA+Post wo_out M=2 vs M=1");
                }
            }
        }

        // 3. QSA Pre GeneralCompat on Qwen4-35B TP=2 (hd_kb=52 > slots=48, local_q=8, local_kv=1)
        {
            const std::uint32_t seed = 43700u;
            const auto hc_down = prepareQuantMatrix("Q8_0", kR, 4 * kH, seed + 1u, device, "q4.qsapre.hc_down");
            const auto hc_up = prepareQuantMatrix("Q6_K", 4 * kH, kR, seed + 2u, device, "q4.qsapre.hc_up");
            const auto wq = prepareQuantMatrix("Q8_0", kLQ * 512, kH, seed + 3u, device, "q4.qsapre.wq");
            const auto wk = prepareQuantMatrix("Q8_0", kLKV * 256, kH, seed + 4u, device, "q4.qsapre.wk");
            const auto wv = prepareQuantMatrix("Q8_0", kLKV * 256, kH, seed + 5u, device, "q4.qsapre.wv");
            DeviceArray<float> norm_gain(4 * kH);
            auto gain_h = makeDeterministicFloats(4 * kH, seed + 10u, 0.25f);
            for (float &v : gain_h) v += 1.0f;
            norm_gain.upload(gain_h, stream.stream);
            DeviceArray<float> qn(256), kn(256);
            auto qn_h = makeDeterministicFloats(256, seed + 11u, 0.2f);
            auto kn_h = makeDeterministicFloats(256, seed + 12u, 0.2f);
            for (float &v : qn_h) v += 1.0f;
            for (float &v : kn_h) v += 1.0f;
            qn.upload(qn_h, stream.stream);
            kn.upload(kn_h, stream.stream);
            const auto trunk2 = makeDeterministicFloats(2u * 4u * kH, seed + 20u, 0.35f);

            auto run_pre = [&](int rows, const std::vector<float> &trunk_in, int base_pos) {
                const std::size_t M = static_cast<std::size_t>(rows);
                DeviceArray<int> d_live(1), d_pos(M), d_ring(1), d_cached(1);
                d_live.upload(std::vector<int>{rows}, stream.stream);
                std::vector<int> pos_h(M);
                for (int i = 0; i < rows; ++i) pos_h[i] = base_pos + i;
                d_pos.upload(pos_h, stream.stream);
                d_ring.upload(std::vector<int>{base_pos}, stream.stream);
                d_cached.upload(std::vector<int>{base_pos}, stream.stream);

                DeviceArray<float> d_trunk(M * 4u * kH), d_norm(M * 4u * kH), d_raw_down(M * kR),
                    d_act_down(M * kR), d_read_logits(M * 4u * kH), d_mixed(M * kH),
                    d_q(M * kLQ * 256u), d_gate(M * kLQ * 256u),
                    d_k(M * kLKV * 256u), d_v(M * kLKV * 256u);
                constexpr int kCap = 32;
                DeviceArray<std::uint16_t> d_kv_k(kCap * kLKV * 256u), d_kv_v(kCap * kLKV * 256u);
                d_kv_k.zero(stream.stream);
                d_kv_v.zero(stream.stream);
                const std::size_t sc_bytes = qsa::groupedVerifierQSAPreScratchBytes(rows, kH, kR);
                DeviceArray<std::uint8_t> d_sc(sc_bytes);
                d_trunk.upload(trunk_in, stream.stream);
                d_sc.zero(stream.stream);

                qsa::GroupedVerifierQSAPreInvocation inv{};
                inv.row_capacity = rows;
                inv.live_rows = d_live.ptr;
                inv.hidden = kH;
                inv.low_rank = kR;
                inv.hc_eps = 1e-6f;
                inv.trunk_out = d_trunk.ptr;
                inv.norm_gain = norm_gain.ptr;
                inv.normalized_out = d_norm.ptr;
                inv.hc_down = makeVerifierProj(hc_down.desc, d_raw_down.ptr, 52);
                inv.activated_down_out = d_act_down.ptr;
                inv.hc_up_weights = hc_up.desc;
                inv.read_logits_out = d_read_logits.ptr;
                inv.mixed_out = d_mixed.ptr;
                inv.wq = makeVerifierProj(wq.desc, nullptr, 16);
                inv.wk = makeVerifierProj(wk.desc, d_k.ptr, 16);
                inv.wv = makeVerifierProj(wv.desc, d_v.ptr, 16);
                inv.Q = d_q.ptr;
                inv.fa_gate = d_gate.ptr;
                inv.q_norm_gamma = qn.ptr;
                inv.k_norm_gamma = kn.ptr;
                inv.qk_norm_eps = 1e-6f;
                inv.local_q_heads = kLQ;
                inv.local_kv_heads = kLKV;
                inv.rotary_dim = 64;
                inv.rope_neg_log_theta = -std::log(10000000.0f);
                inv.position_ids_device = d_pos.ptr;
                inv.d_ring_head = d_ring.ptr;
                inv.d_cached_tokens = d_cached.ptr;
                inv.kv_token_capacity = kCap;
                inv.kv_keys_data = d_kv_k.ptr;
                inv.kv_values_data = d_kv_v.ptr;
                inv.kv_head_stride_bytes = 256u * sizeof(std::uint16_t);
                inv.kv_token_stride_bytes = kLKV * inv.kv_head_stride_bytes;
                inv.scratch = d_sc.ptr;
                inv.scratch_bytes = sc_bytes;

                constexpr std::uint64_t kGen = 0x51543701u;
                const auto adm = qsa::prepareCUDAGroupedVerifierQSAPre(device, inv, kGen);
                qsa::launchCUDAGroupedVerifierQSAPre(adm, stream.stream, kGen);
                requireCUDA(cudaStreamSynchronize(stream.stream), "qwen4 qsapre sync");
                return std::make_tuple(d_q.download(stream.stream), d_gate.download(stream.stream),
                                       d_k.download(stream.stream), d_v.download(stream.stream));
            };

            const auto m2 = run_pre(2, trunk2, 5);
            std::vector<float> t0(trunk2.begin(), trunk2.begin() + 4 * kH);
            std::vector<float> t1(trunk2.begin() + 4 * kH, trunk2.end());
            const auto s0 = run_pre(1, t0, 5);
            const auto s1 = run_pre(1, t1, 6);
            auto cat = [](const std::vector<float> &a, const std::vector<float> &b) {
                std::vector<float> r = a;
                r.insert(r.end(), b.begin(), b.end());
                return r;
            };
            expectBitwiseEqual(std::get<0>(m2), cat(std::get<0>(s0), std::get<0>(s1)), "Qwen4-35B QSAPre Q");
            expectBitwiseEqual(std::get<1>(m2), cat(std::get<1>(s0), std::get<1>(s1)), "Qwen4-35B QSAPre fa_gate");
            expectBitwiseEqual(std::get<2>(m2), cat(std::get<2>(s0), std::get<2>(s1)), "Qwen4-35B QSAPre K");
            expectBitwiseEqual(std::get<3>(m2), cat(std::get<3>(s0), std::get<3>(s1)), "Qwen4-35B QSAPre V");
        }

        // 4. QSA Pre Q5_K + hd_kb=128 + BF16 indexer + has_previous_write=true (blk.39/40 UD-IQ4_XS)
        {
            const std::uint32_t seed = 43800u;
            const auto hc_down = prepareQuantMatrix("Q5_K", kR, 4 * kH, seed + 1u, device, "q4.q5.hc_down");
            const auto hc_up = prepareQuantMatrix("Q5_K", 4 * kH, kR, seed + 2u, device, "q4.q5.hc_up");
            const auto wq = prepareQuantMatrix("Q5_K", kLQ * 512, kH, seed + 3u, device, "q4.q5.wq");
            const auto wk = prepareQuantMatrix("Q5_K", kLKV * 256, kH, seed + 4u, device, "q4.q5.wk");
            const auto wv = prepareQuantMatrix("Q5_K", kLKV * 256, kH, seed + 5u, device, "q4.q5.wv");
            DeviceArray<float> norm_gain(4 * kH);
            auto gain_h = makeDeterministicFloats(4 * kH, seed + 10u, 0.25f);
            for (float &v : gain_h) v += 1.0f;
            norm_gain.upload(gain_h, stream.stream);
            DeviceArray<float> qn(256), kn(256);
            auto qn_h = makeDeterministicFloats(256, seed + 11u, 0.2f);
            auto kn_h = makeDeterministicFloats(256, seed + 12u, 0.2f);
            for (float &v : qn_h) v += 1.0f;
            for (float &v : kn_h) v += 1.0f;
            qn.upload(qn_h, stream.stream);
            kn.upload(kn_h, stream.stream);
            DeviceArray<std::uint16_t> w_qkey(128u * kH), w_qqry(512u * kH);
            w_qkey.upload(floatToBf16Bits(makeDeterministicFloats(128u * kH, seed + 13u, 0.1f)), stream.stream);
            w_qqry.upload(floatToBf16Bits(makeDeterministicFloats(512u * kH, seed + 14u, 0.1f)), stream.stream);
            const auto trunk2 = makeDeterministicFloats(2u * 4u * kH, seed + 20u, 0.35f);
            const auto prev_branch2 = makeDeterministicFloats(2u * kH, seed + 21u, 0.25f);
            const auto prev_logits2 = makeDeterministicFloats(2u * 4u, seed + 22u, 0.2f);

            auto run_pre = [&](int rows, const std::vector<float> &trunk_in,
                               const std::vector<float> &pb_in, const std::vector<float> &pl_in, int base_pos) {
                const std::size_t M = static_cast<std::size_t>(rows);
                DeviceArray<int> d_live(1), d_pos(M), d_ring(1), d_cached(1);
                d_live.upload(std::vector<int>{rows}, stream.stream);
                std::vector<int> pos_h(M);
                for (int i = 0; i < rows; ++i) pos_h[i] = base_pos + i;
                d_pos.upload(pos_h, stream.stream);
                d_ring.upload(std::vector<int>{base_pos}, stream.stream);
                d_cached.upload(std::vector<int>{base_pos}, stream.stream);

                DeviceArray<float> d_trunk(M * 4u * kH), d_pb(M * kH), d_pl(M * 4u),
                    d_norm(M * 4u * kH), d_raw_down(M * kR), d_act_down(M * kR),
                    d_read_logits(M * 4u * kH), d_mixed(M * kH),
                    d_q(M * kLQ * 256u), d_gate(M * kLQ * 256u),
                    d_k(M * kLKV * 256u), d_v(M * kLKV * 256u),
                    d_qkey_out(M * 128u), d_qqry_out(M * 512u);
                constexpr int kCap = 32;
                DeviceArray<std::uint16_t> d_kv_k(kCap * kLKV * 256u), d_kv_v(kCap * kLKV * 256u);
                d_kv_k.zero(stream.stream);
                d_kv_v.zero(stream.stream);
                const std::size_t sc_bytes = qsa::groupedVerifierQSAPreScratchBytes(rows, kH, kR);
                DeviceArray<std::uint8_t> d_sc(sc_bytes);
                d_trunk.upload(trunk_in, stream.stream);
                d_pb.upload(pb_in, stream.stream);
                d_pl.upload(pl_in, stream.stream);
                d_sc.zero(stream.stream);

                qsa::GroupedVerifierQSAPreInvocation inv{};
                inv.row_capacity = rows;
                inv.live_rows = d_live.ptr;
                inv.hidden = kH;
                inv.low_rank = kR;
                inv.hc_eps = 1e-6f;
                inv.has_previous_write = true;
                inv.prev_write_residual = d_trunk.ptr;
                inv.prev_write_block = d_pb.ptr;
                inv.prev_write_gates = d_pl.ptr;
                inv.trunk_out = d_trunk.ptr;
                inv.norm_gain = norm_gain.ptr;
                inv.normalized_out = d_norm.ptr;
                inv.hc_down = makeVerifierProj(hc_down.desc, d_raw_down.ptr, 128);
                inv.activated_down_out = d_act_down.ptr;
                inv.hc_up_weights = hc_up.desc;
                inv.read_logits_out = d_read_logits.ptr;
                inv.mixed_out = d_mixed.ptr;
                inv.wq = makeVerifierProj(wq.desc, nullptr, 16);
                inv.wk = makeVerifierProj(wk.desc, d_k.ptr, 16);
                inv.wv = makeVerifierProj(wv.desc, d_v.ptr, 16);
                inv.qsa_key_float.encoding = gv::WeightEncoding::BF16;
                inv.qsa_key_float.floating_weights = w_qkey.ptr;
                inv.qsa_key_float.n = 128;
                inv.qsa_key_float.k = kH;
                inv.qsa_key_out = d_qkey_out.ptr;
                inv.qsa_query_float.encoding = gv::WeightEncoding::BF16;
                inv.qsa_query_float.floating_weights = w_qqry.ptr;
                inv.qsa_query_float.n = 512;
                inv.qsa_query_float.k = kH;
                inv.qsa_query_out = d_qqry_out.ptr;
                inv.Q = d_q.ptr;
                inv.fa_gate = d_gate.ptr;
                inv.q_norm_gamma = qn.ptr;
                inv.k_norm_gamma = kn.ptr;
                inv.qk_norm_eps = 1e-6f;
                inv.local_q_heads = kLQ;
                inv.local_kv_heads = kLKV;
                inv.rotary_dim = 64;
                inv.rope_neg_log_theta = -std::log(10000000.0f);
                inv.position_ids_device = d_pos.ptr;
                inv.d_ring_head = d_ring.ptr;
                inv.d_cached_tokens = d_cached.ptr;
                inv.kv_token_capacity = kCap;
                inv.kv_keys_data = d_kv_k.ptr;
                inv.kv_values_data = d_kv_v.ptr;
                inv.kv_head_stride_bytes = 256u * sizeof(std::uint16_t);
                inv.kv_token_stride_bytes = kLKV * inv.kv_head_stride_bytes;
                inv.scratch = d_sc.ptr;
                inv.scratch_bytes = sc_bytes;

                constexpr std::uint64_t kGen = 0x51543801u;
                const auto adm = qsa::prepareCUDAGroupedVerifierQSAPre(device, inv, kGen);
                qsa::launchCUDAGroupedVerifierQSAPre(adm, stream.stream, kGen);
                requireCUDA(cudaStreamSynchronize(stream.stream), "qwen4 qsapre q5 sync");
                return std::make_tuple(d_q.download(stream.stream), d_qkey_out.download(stream.stream),
                                       d_qqry_out.download(stream.stream), d_trunk.download(stream.stream));
            };

            const auto m2 = run_pre(2, trunk2, prev_branch2, prev_logits2, 5);
            auto slice = [](const std::vector<float> &v, std::size_t half, int idx) {
                return std::vector<float>(v.begin() + idx * half, v.begin() + (idx + 1) * half);
            };
            const auto s0 = run_pre(1, slice(trunk2, 4 * kH, 0), slice(prev_branch2, kH, 0), slice(prev_logits2, 4, 0), 5);
            const auto s1 = run_pre(1, slice(trunk2, 4 * kH, 1), slice(prev_branch2, kH, 1), slice(prev_logits2, 4, 1), 6);
            auto cat = [](const std::vector<float> &a, const std::vector<float> &b) {
                std::vector<float> r = a;
                r.insert(r.end(), b.begin(), b.end());
                return r;
            };
            expectBitwiseEqual(std::get<0>(m2), cat(std::get<0>(s0), std::get<0>(s1)), "Qwen4-35B QSAPre Q5_K Q");
            expectBitwiseEqual(std::get<1>(m2), cat(std::get<1>(s0), std::get<1>(s1)), "Qwen4-35B QSAPre Q5_K qkey");
            expectBitwiseEqual(std::get<2>(m2), cat(std::get<2>(s0), std::get<2>(s1)), "Qwen4-35B QSAPre Q5_K qqry");
            expectBitwiseEqual(std::get<3>(m2), cat(std::get<3>(s0), std::get<3>(s1)), "Qwen4-35B QSAPre Q5_K trunk");
        }

        // 5. LMHead Q6_K GEMM M=2 (verifier decode-equivalent scope) vs serial M=1 at Qwen4-35B TP=2 shard (N=124160, K=2048)
        {
            constexpr int kLMN = 124160;
            const std::uint32_t seed = 43900u;
            auto lm = prepareQuantMatrix("Q6_K", kLMN, kH, seed + 1u, device, "q4.lm_head");
            lm.prepared.kernel->setGPUStream(stream.stream);
            DeviceWorkspaceManager lm_ws(device, 256ull * 1024ull * 1024ull);
            auto *ws_consumer = dynamic_cast<IWorkspaceConsumer *>(lm.prepared.kernel);
            ASSERT_NE(ws_consumer, nullptr);
            ASSERT_TRUE(lm_ws.allocate(ws_consumer->getWorkspaceRequirements(2, kLMN, kH)));
            ws_consumer->bindWorkspace(&lm_ws);
            const auto x2 = makeDeterministicFloats(2u * kH, seed + 2u, 0.35f);
            auto run_lm = [&](int rows, const std::vector<float> &x_in, bool verifier_scope) {
                FP32Tensor a({static_cast<std::size_t>(rows), static_cast<std::size_t>(kH)});
                std::memcpy(a.mutable_data(), x_in.data(), x_in.size() * sizeof(float));
                FP32Tensor c({static_cast<std::size_t>(rows), static_cast<std::size_t>(kLMN)});
                std::unique_ptr<ITensorGemm::VerifierKernelModeScope> scope;
                if (verifier_scope)
                    scope = lm.prepared.kernel->beginVerifierDecodeEquivalentScope();
                EXPECT_TRUE(with_gpu_coherence(
                    device,
                    {&a},
                    {&c},
                    stream.stream,
                    [&] { return lm.prepared.kernel->multiply_tensor(&a, &c, true, 1.0f, 0.0f); }));
                return std::vector<float>(c.data(), c.data() + static_cast<std::size_t>(rows) * kLMN);
            };
            const auto m2 = run_lm(2, x2, true);
            std::vector<float> x0(x2.begin(), x2.begin() + kH);
            std::vector<float> x1(x2.begin() + kH, x2.end());
            const auto s0 = run_lm(1, x0, false);
            const auto s1 = run_lm(1, x1, false);
            ws_consumer->unbindWorkspace();
            std::vector<float> serial = s0;
            serial.insert(serial.end(), s1.begin(), s1.end());
            expectBitwiseEqual(m2, serial, "Qwen4-35B LMHead Q6_K N=124160 K=2048 M=2 vs serial M=1");
        }
    }
} // namespace
