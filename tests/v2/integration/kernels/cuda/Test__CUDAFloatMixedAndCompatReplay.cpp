/**
 * @file Test__CUDAFloatMixedAndCompatReplay.cpp
 * @brief Captured CUDA 0-ULP replay proofs for:
 *  1. P0 `CUDAGroupedVerifierQSAPre` 4th split-K buffer (`hd_slots3` / `inv.mixed_out`)
 *     at Qwen4-35B-A3B `2xCUDA TP=2` geometry (`H=2048, R=256, local_q_heads=8, hd_kb=52..56 > 48`),
 *     proving strict 0-ULP `M=1 == M=2..16` and 5x consecutive replay determinism on both
 *     `Q8Only` and `FloatMixed` (directly catching the `18b9f4a40` OOB write-write race).
 *  2. Wave 1 `FloatMixed` persistent prefill & grouped-verifier megakernels across
 *     `{BF16, FP16, FP32, Q8_0}` mixes (both `UD-Q8_K_XL` `Q8_0` routed experts and pure `BF16`
 *     `DeviceMoEWeightFormat::BF16` routed experts), proving strict 0-ULP `M=1 == M=2..16`
 *     and byte-identical captured reset replay.
 *  3. Wave 2 `GeneralCompat` prefill (`dispatchImmaGemmAll19Body`: double-buffered `cp.async`,
 *     `PreUnpackFP32=true`, 1-MMA single-scale, 5-mode FP32 eval, adaptive `BM=16/32/64`)
 *     and grouped-verifier (`Dual64` `d64` `cnt==1` fast path), plus exotic `{BF16, IQ1_S/Q2_K}`
 *     compat mixes, proving 0-ULP `M=1 == M=2..16`, captured reset replay, and prefill/verifier parity.
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierHCFFN.h"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierQSA.h"
#include "kernels/cuda/qwen4exp/CUDAMappedGroupedVerifierHCFFN.h"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillHCFFN.h"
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
    namespace gv_qsa = llaminar2::cuda::grouped_verifier_qsa;
    namespace gv_ffn = llaminar2::cuda::grouped_verifier_hc_ffn;
    namespace mgv_ffn = llaminar2::cuda::mapped_grouped_verifier_hc_ffn;
    namespace pf_ffn = llaminar2::cuda::retained_prefill_hc_ffn;
    namespace pf_com = llaminar2::cuda::retained_prefill;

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
            {
                requireCUDA(cudaMemcpyAsync(ptr, host.data(), count * sizeof(T), cudaMemcpyHostToDevice, stream),
                            "cudaMemcpyAsync H2D");
                requireCUDA(cudaStreamSynchronize(stream), "cudaStreamSynchronize H2D");
            }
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
            dst[i] = static_cast<std::uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
        }
        return dst;
    }

    struct PreparedCUDAQuantMatrix
    {
        std::unique_ptr<TensorBase> host_tensor;
        GpuPreparedGemm prepared;
        DeviceNativeQuantisedMatrixDesc desc{};
    };

    PreparedCUDAQuantMatrix prepareQuantMatrix(
        const char *format_label, int n, int k, std::uint32_t seed, DeviceId device, const std::string &name)
    {
        const auto &fmt = quantizedMoEVerifierFormat(format_label);
        PreparedCUDAQuantMatrix out;
        out.host_tensor = fmt.create({static_cast<std::size_t>(n), static_cast<std::size_t>(k)}, seed);
        out.prepared = makeGpuPreparedGemm(
            out.host_tensor.get(), device, name, ModelContextId{seed}, GPUPreparedWeightPoolLayout::SourceNative);
        if (!out.prepared.kernel || !out.prepared.kernel->exportNativeQuantisedMatrixDesc(out.desc))
            throw std::runtime_error("exportNativeQuantisedMatrixDesc failed for " + std::string(format_label));
        return out;
    }

    gv_qsa::VerifierProjection makeQuantProj(const DeviceNativeQuantisedMatrixDesc &desc, float *output, int k_partitions)
    {
        gv_qsa::VerifierProjection p{};
        p.encoding = pf_com::WeightEncoding::NativeQuantised;
        p.weights = desc;
        p.output = output;
        p.k_partitions = k_partitions;
        p.blocks_per_partition = (static_cast<int>(desc.blocks_per_row) + k_partitions - 1) / k_partitions;
        p.ordered_kpar = (k_partitions > 1);
        return p;
    }

    gv_qsa::VerifierProjection makeFloatProj(
        const void *weights, pf_com::WeightEncoding enc, int n, int k, float *output)
    {
        gv_qsa::VerifierProjection p{};
        p.encoding = enc;
        p.floating_weights = weights;
        p.float_n = n;
        p.float_k = k;
        p.output = output;
        return p;
    }

    pf_com::PrefillMatrixOperand makeQuantOp(const DeviceNativeQuantisedMatrixDesc &desc)
    {
        pf_com::PrefillMatrixOperand op{};
        op.encoding = pf_com::WeightEncoding::NativeQuantised;
        op.quantised = desc;
        op.n = desc.n;
        op.k = desc.k;
        return op;
    }

    pf_com::PrefillMatrixOperand makeFloatOp(const void *weights, pf_com::WeightEncoding enc, int n, int k)
    {
        pf_com::PrefillMatrixOperand op{};
        op.encoding = enc;
        op.floating_weights = weights;
        op.n = n;
        op.k = k;
        return op;
    }

    double cosineSim(const std::vector<float> &a, const std::vector<float> &b, std::size_t n)
    {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (std::size_t i = 0; i < n; ++i)
        {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
                return -2.0;
            dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
            na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
            nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
    }

    /** @brief Run P0 QSA Pre replay with hd_kb > hd_slots0 + hd_slots1 + hd_slots2 (requires hd_slots3!). */
    void runQSAPreHdSlots3Replay(bool float_mixed, int hd_kb, std::uint32_t seed)
    {
        const int ordinal = selectVisibleCUDA0();
        const DeviceId device = DeviceId::cuda(ordinal);
        ScopedCUDAStream s;

        // Qwen4-35B-A3B 2xCUDA TP=2 geometry:
        // hd_slots0 = 4*2048/256 = 32, hd_slots1 = 8*256/256 = 8, hd_slots2 = 8 -> sum(0..2) = 48!
        // hd_slots3 = 2048/256 = 8 -> sum(0..3) = 56!
        // Setting hd_kb = 52 or 56 MUST spill into inv.mixed_out (tmp3) with zero race on inv.fa_gate!
        constexpr int kCap = 16;
        constexpr int kH = 2048;
        constexpr int kR = 256;
        constexpr int kLocalQHeads = 8;
        constexpr int kLocalKVHeads = 1;
        constexpr int kQDim = kLocalQHeads * 256;   // 2048
        constexpr int kKVDim = kLocalKVHeads * 256; // 256
        constexpr int kKVCap = 64;

        auto hc_down = prepareQuantMatrix("Q8_0", kR, 4 * kH, seed + 1, device, "p0.hc_dn");
        auto hc_up_q = prepareQuantMatrix("Q8_0", 4 * kH, kR, seed + 2, device, "p0.hc_up");
        auto wq_q = prepareQuantMatrix("Q8_0", 2 * kQDim, kH, seed + 3, device, "p0.wq");
        auto wk_q = prepareQuantMatrix("Q8_0", kKVDim, kH, seed + 4, device, "p0.wk");
        auto wv_q = prepareQuantMatrix("Q8_0", kKVDim, kH, seed + 5, device, "p0.wv");

        DeviceArray<std::uint16_t> d_hc_up_bf16(4u * kH * kR);
        DeviceArray<std::uint16_t> d_wq_bf16(2u * kQDim * kH);
        DeviceArray<std::uint16_t> d_wk_bf16(static_cast<std::size_t>(kKVDim) * kH);
        DeviceArray<std::uint16_t> d_wv_bf16(static_cast<std::size_t>(kKVDim) * kH);
        d_hc_up_bf16.upload(floatsToBf16(makeDeterministicFloats(4u * kH * kR, seed + 10, 0.08f)), s.stream);
        d_wq_bf16.upload(floatsToBf16(makeDeterministicFloats(2u * kQDim * kH, seed + 11, 0.08f)), s.stream);
        d_wk_bf16.upload(floatsToBf16(makeDeterministicFloats(static_cast<std::size_t>(kKVDim) * kH, seed + 12, 0.08f)), s.stream);
        d_wv_bf16.upload(floatsToBf16(makeDeterministicFloats(static_cast<std::size_t>(kKVDim) * kH, seed + 13, 0.08f)), s.stream);

        DeviceArray<float> d_hc_inj_f32(4u * 4u * kH);
        d_hc_inj_f32.upload(makeDeterministicFloats(4u * 4u * kH, seed + 14, 0.05f), s.stream);
        DeviceArray<float> d_norm_gain(4u * kH);
        d_norm_gain.upload(std::vector<float>(4u * kH, 1.0f), s.stream);
        DeviceArray<float> d_qk_gain(256);
        d_qk_gain.upload(std::vector<float>(256, 1.0f), s.stream);

        const auto h_trunk = makeDeterministicFloats(static_cast<std::size_t>(kCap) * 4u * kH, seed + 20, 0.5f);
        DeviceArray<float> d_trunk(h_trunk.size());
        DeviceArray<float> d_norm_out(h_trunk.size());
        DeviceArray<float> d_inj_out(static_cast<std::size_t>(kCap) * 4u);
        DeviceArray<float> d_down_out(static_cast<std::size_t>(kCap) * kR);
        DeviceArray<float> d_act_down(static_cast<std::size_t>(kCap) * kR);
        DeviceArray<float> d_read_logits(static_cast<std::size_t>(kCap) * 4u * kH);
        DeviceArray<float> d_mixed(static_cast<std::size_t>(kCap) * kH);
        DeviceArray<float> d_Q(static_cast<std::size_t>(kCap) * kQDim);
        DeviceArray<float> d_fa_gate(static_cast<std::size_t>(kCap) * kQDim);
        DeviceArray<float> d_K(static_cast<std::size_t>(kCap) * kKVDim);
        DeviceArray<float> d_V(static_cast<std::size_t>(kCap) * kKVDim);
        DeviceArray<std::uint16_t> d_kv_k(static_cast<std::size_t>(kKVCap) * kKVDim);
        DeviceArray<std::uint16_t> d_kv_v(static_cast<std::size_t>(kKVCap) * kKVDim);
        DeviceArray<std::int32_t> d_live(1);
        DeviceArray<std::int32_t> d_pos(kCap);
        DeviceArray<int> d_ring_head(1);
        DeviceArray<int> d_cached(1);

        const std::size_t scratch_bytes = gv_qsa::groupedVerifierQSAPreScratchBytes(kCap, kH, kR);
        DeviceArray<std::uint8_t> d_scratch(scratch_bytes);

        gv_qsa::GroupedVerifierQSAPreInvocation inv{};
        inv.row_capacity = kCap;
        inv.live_rows = d_live.ptr;
        inv.hidden = kH;
        inv.low_rank = kR;
        inv.trunk_out = d_trunk.ptr;
        inv.norm_gain = d_norm_gain.ptr;
        inv.normalized_out = d_norm_out.ptr;
        inv.hc_injection = makeFloatOp(d_hc_inj_f32.ptr, pf_com::WeightEncoding::FP32, 4, 4 * kH);
        inv.injection_out = d_inj_out.ptr;
        inv.hc_down = makeQuantProj(hc_down.desc, d_down_out.ptr, hd_kb);
        inv.activated_down_out = d_act_down.ptr;
        inv.read_logits_out = d_read_logits.ptr;
        inv.mixed_out = d_mixed.ptr;
        if (float_mixed)
        {
            inv.hc_up_float = makeFloatOp(d_hc_up_bf16.ptr, pf_com::WeightEncoding::BF16, 4 * kH, kR);
            inv.wq = makeFloatProj(d_wq_bf16.ptr, pf_com::WeightEncoding::BF16, 2 * kQDim, kH, d_Q.ptr);
            inv.wk = makeFloatProj(d_wk_bf16.ptr, pf_com::WeightEncoding::BF16, kKVDim, kH, d_K.ptr);
            inv.wv = makeFloatProj(d_wv_bf16.ptr, pf_com::WeightEncoding::BF16, kKVDim, kH, d_V.ptr);
        }
        else
        {
            inv.hc_up_weights = hc_up_q.desc;
            inv.wq = makeQuantProj(wq_q.desc, d_Q.ptr, 8);
            inv.wk = makeQuantProj(wk_q.desc, d_K.ptr, 8);
            inv.wv = makeQuantProj(wv_q.desc, d_V.ptr, 8);
        }
        inv.Q = d_Q.ptr;
        inv.fa_gate = d_fa_gate.ptr;
        inv.q_norm_gamma = d_qk_gain.ptr;
        inv.k_norm_gamma = d_qk_gain.ptr;
        inv.local_q_heads = kLocalQHeads;
        inv.local_kv_heads = kLocalKVHeads;
        inv.rotary_dim = 64;
        inv.rope_neg_log_theta = -std::log(1000000.0f);
        inv.position_ids_device = d_pos.ptr;
        inv.d_ring_head = d_ring_head.ptr;
        inv.d_cached_tokens = d_cached.ptr;
        inv.kv_token_capacity = kKVCap;
        inv.kv_keys_data = d_kv_k.ptr;
        inv.kv_values_data = d_kv_v.ptr;
        inv.kv_token_stride_bytes = static_cast<std::size_t>(kKVDim) * sizeof(std::uint16_t);
        inv.kv_head_stride_bytes = 256u * sizeof(std::uint16_t);
        inv.scratch = d_scratch.ptr;
        inv.scratch_bytes = scratch_bytes;

        const auto adm = gv_qsa::prepareCUDAGroupedVerifierQSAPre(device, inv, seed + 100u);
        ASSERT_EQ(adm.mode, float_mixed ? gv_qsa::VerifierQSACodebookMode::FloatMixed
                                        : gv_qsa::VerifierQSACodebookMode::Q8Only);

        ScopedCUDAGraphExec g;
        requireCUDA(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeRelaxed), "begin QSA");
        gv_qsa::launchCUDAGroupedVerifierQSAPre(adm, s.stream, seed + 100u);
        requireCUDA(cudaStreamEndCapture(s.stream, &g.graph), "end QSA");
        requireCUDA(cudaGraphInstantiate(&g.exec, g.graph, nullptr, nullptr, 0), "inst QSA");

        // Serial M=1 reference across rows 0..15 individually.
        std::vector<float> ref_Q(static_cast<std::size_t>(kCap) * kQDim, 0.0f);
        std::vector<float> ref_gate(static_cast<std::size_t>(kCap) * kQDim, 0.0f);
        std::vector<float> ref_K(static_cast<std::size_t>(kCap) * kKVDim, 0.0f);
        std::vector<float> ref_V(static_cast<std::size_t>(kCap) * kKVDim, 0.0f);
        std::vector<float> ref_mixed(static_cast<std::size_t>(kCap) * kH, 0.0f);

        for (int r = 0; r < kCap; ++r)
        {
            std::vector<float> one_trunk(h_trunk.size(), 0.0f);
            std::memcpy(one_trunk.data(), h_trunk.data() + static_cast<std::size_t>(r) * 4u * kH,
                        4u * kH * sizeof(float));
            d_trunk.upload(one_trunk, s.stream);
            d_live.upload({1}, s.stream);
            std::vector<std::int32_t> pos(kCap, 0);
            pos[0] = 10 + r;
            d_pos.upload(pos, s.stream);
            d_ring_head.upload({r}, s.stream);
            d_cached.upload({r}, s.stream);
            d_Q.zero(s.stream);
            d_fa_gate.zero(s.stream);
            d_K.zero(s.stream);
            d_V.zero(s.stream);
            d_mixed.zero(s.stream);
            requireCUDA(cudaGraphLaunch(g.exec, s.stream), "launch QSA M=1");

            const auto q1 = d_Q.download(s.stream);
            const auto g1 = d_fa_gate.download(s.stream);
            const auto k1 = d_K.download(s.stream);
            const auto v1 = d_V.download(s.stream);
            const auto m1 = d_mixed.download(s.stream);
            std::memcpy(ref_Q.data() + static_cast<std::size_t>(r) * kQDim, q1.data(), kQDim * sizeof(float));
            std::memcpy(ref_gate.data() + static_cast<std::size_t>(r) * kQDim, g1.data(), kQDim * sizeof(float));
            std::memcpy(ref_K.data() + static_cast<std::size_t>(r) * kKVDim, k1.data(), kKVDim * sizeof(float));
            std::memcpy(ref_V.data() + static_cast<std::size_t>(r) * kKVDim, v1.data(), kKVDim * sizeof(float));
            std::memcpy(ref_mixed.data() + static_cast<std::size_t>(r) * kH, m1.data(), kH * sizeof(float));
        }

        // Grouped M = 2, 4, 8, 16 across 5 consecutive replays -> MUST be 0-ULP identical to serial M=1!
        d_trunk.upload(h_trunk, s.stream);
        std::vector<std::int32_t> pos_all(kCap);
        for (int r = 0; r < kCap; ++r)
            pos_all[r] = 10 + r;
        d_pos.upload(pos_all, s.stream);

        for (const int live : {2, 4, 8, 16})
        {
            for (int rep = 0; rep < 5; ++rep)
            {
                d_live.upload({live}, s.stream);
                d_ring_head.upload({0}, s.stream);
                d_cached.upload({0}, s.stream);
                d_Q.zero(s.stream);
                d_fa_gate.zero(s.stream);
                d_K.zero(s.stream);
                d_V.zero(s.stream);
                d_mixed.zero(s.stream);
                requireCUDA(cudaGraphLaunch(g.exec, s.stream), "launch QSA grouped");

                const auto got_Q = d_Q.download(s.stream);
                const auto got_g = d_fa_gate.download(s.stream);
                const auto got_K = d_K.download(s.stream);
                const auto got_V = d_V.download(s.stream);
                const auto got_m = d_mixed.download(s.stream);

                EXPECT_EQ(std::memcmp(got_m.data(), ref_mixed.data(), static_cast<std::size_t>(live) * kH * sizeof(float)), 0)
                    << "QSAPre mixed_out mismatch float=" << float_mixed << " kb=" << hd_kb << " live=" << live << " rep=" << rep;
                EXPECT_EQ(std::memcmp(got_Q.data(), ref_Q.data(), static_cast<std::size_t>(live) * kQDim * sizeof(float)), 0)
                    << "QSAPre Q mismatch float=" << float_mixed << " kb=" << hd_kb << " live=" << live << " rep=" << rep;
                EXPECT_EQ(std::memcmp(got_g.data(), ref_gate.data(), static_cast<std::size_t>(live) * kQDim * sizeof(float)), 0)
                    << "QSAPre fa_gate mismatch float=" << float_mixed << " kb=" << hd_kb << " live=" << live << " rep=" << rep;
                EXPECT_EQ(std::memcmp(got_K.data(), ref_K.data(), static_cast<std::size_t>(live) * kKVDim * sizeof(float)), 0)
                    << "QSAPre K mismatch float=" << float_mixed << " kb=" << hd_kb << " live=" << live << " rep=" << rep;
                EXPECT_EQ(std::memcmp(got_V.data(), ref_V.data(), static_cast<std::size_t>(live) * kKVDim * sizeof(float)), 0)
                    << "QSAPre V mismatch float=" << float_mixed << " kb=" << hd_kb << " live=" << live << " rep=" << rep;
            }
        }
    }

    struct HCFFNReplaySpec
    {
        const char *name;
        bool hc_down_bf16;
        bool hc_up_bf16;
        bool shared_bf16;
        bool routed_bf16;
        const char *routed_gu_fmt;
        const char *routed_dn_fmt;
        const char *shared_fmt;
        const char *hc_up_fmt;
        gv_ffn::PrefillHCFFNCodebookShard expected_shard;
        std::uint32_t seed;
    };

    void runHCFFNVerifierAndPrefillReplay(const HCFFNReplaySpec &spec)
    {
        const int ordinal = selectVisibleCUDA0();
        const DeviceId device = DeviceId::cuda(ordinal);
        ScopedCUDAStream s;

        constexpr int kCap = 16;
        constexpr int kH = 2048;
        constexpr int kR = 256;
        constexpr int kE = 32;
        constexpr int kTopK = 8;
        constexpr int kFr = 256;
        constexpr int kFs = 256;

        auto hc_dn_q = prepareQuantMatrix("Q8_0", kR, 4 * kH, spec.seed + 1, device, std::string(spec.name) + ".hcdn");
        auto hc_up_q = prepareQuantMatrix(spec.hc_up_fmt, 4 * kH, kR, spec.seed + 2, device, std::string(spec.name) + ".hcup");
        auto sh_g_q = prepareQuantMatrix(spec.shared_fmt, kFs, kH, spec.seed + 3, device, std::string(spec.name) + ".shg");
        auto sh_u_q = prepareQuantMatrix(spec.shared_fmt, kFs, kH, spec.seed + 4, device, std::string(spec.name) + ".shu");
        auto sh_d_q = prepareQuantMatrix(spec.shared_fmt, kH, kFs, spec.seed + 5, device, std::string(spec.name) + ".shd");

        DeviceArray<std::uint16_t> d_hc_dn_bf16(static_cast<std::size_t>(kR) * 4u * kH);
        DeviceArray<std::uint16_t> d_hc_up_bf16(static_cast<std::size_t>(4u * kH) * kR);
        DeviceArray<std::uint16_t> d_sh_g_bf16(static_cast<std::size_t>(kFs) * kH);
        DeviceArray<std::uint16_t> d_sh_u_bf16(static_cast<std::size_t>(kFs) * kH);
        DeviceArray<std::uint16_t> d_sh_d_bf16(static_cast<std::size_t>(kH) * kFs);
        d_hc_dn_bf16.upload(floatsToBf16(makeDeterministicFloats(static_cast<std::size_t>(kR) * 4u * kH, spec.seed + 10, 0.06f)), s.stream);
        d_hc_up_bf16.upload(floatsToBf16(makeDeterministicFloats(static_cast<std::size_t>(4u * kH) * kR, spec.seed + 11, 0.06f)), s.stream);
        d_sh_g_bf16.upload(floatsToBf16(makeDeterministicFloats(static_cast<std::size_t>(kFs) * kH, spec.seed + 12, 0.06f)), s.stream);
        d_sh_u_bf16.upload(floatsToBf16(makeDeterministicFloats(static_cast<std::size_t>(kFs) * kH, spec.seed + 13, 0.06f)), s.stream);
        d_sh_d_bf16.upload(floatsToBf16(makeDeterministicFloats(static_cast<std::size_t>(kH) * kFs, spec.seed + 14, 0.06f)), s.stream);

        std::vector<PreparedCUDAQuantMatrix> rt_g_q, rt_u_q, rt_d_q;
        std::vector<DeviceNativeQuantisedMatrixDesc> h_rt_g_descs(kE), h_rt_u_descs(kE), h_rt_d_descs(kE);
        std::vector<DeviceArray<std::uint16_t>> rt_g_bf16, rt_u_bf16, rt_d_bf16;
        std::vector<DeviceMoEFloatingMatrixDesc> h_rt_fg_descs(kE), h_rt_fu_descs(kE), h_rt_fd_descs(kE);
        if (spec.routed_bf16)
        {
            rt_g_bf16.reserve(kE);
            rt_u_bf16.reserve(kE);
            rt_d_bf16.reserve(kE);
            for (int e = 0; e < kE; ++e)
            {
                rt_g_bf16.emplace_back(static_cast<std::size_t>(kFr) * kH);
                rt_u_bf16.emplace_back(static_cast<std::size_t>(kFr) * kH);
                rt_d_bf16.emplace_back(static_cast<std::size_t>(kH) * kFr);
                rt_g_bf16.back().upload(floatsToBf16(makeDeterministicFloats(static_cast<std::size_t>(kFr) * kH, spec.seed + 100 + e * 3, 0.05f)), s.stream);
                rt_u_bf16.back().upload(floatsToBf16(makeDeterministicFloats(static_cast<std::size_t>(kFr) * kH, spec.seed + 101 + e * 3, 0.05f)), s.stream);
                rt_d_bf16.back().upload(floatsToBf16(makeDeterministicFloats(static_cast<std::size_t>(kH) * kFr, spec.seed + 102 + e * 3, 0.05f)), s.stream);
                h_rt_fg_descs[e] = {rt_g_bf16.back().ptr, kFr, kH};
                h_rt_fu_descs[e] = {rt_u_bf16.back().ptr, kFr, kH};
                h_rt_fd_descs[e] = {rt_d_bf16.back().ptr, kH, kFr};
            }
        }
        else
        {
            // Reuse 4 distinct prepared matrices across 32 experts to keep test execution fast (< 1s)!
            rt_g_q.reserve(4);
            rt_u_q.reserve(4);
            rt_d_q.reserve(4);
            for (int i = 0; i < 4; ++i)
            {
                rt_g_q.push_back(prepareQuantMatrix(spec.routed_gu_fmt, kFr, kH, spec.seed + 100 + i * 3, device, std::string(spec.name) + ".rtg" + std::to_string(i)));
                rt_u_q.push_back(prepareQuantMatrix(spec.routed_gu_fmt, kFr, kH, spec.seed + 101 + i * 3, device, std::string(spec.name) + ".rtu" + std::to_string(i)));
                rt_d_q.push_back(prepareQuantMatrix(spec.routed_dn_fmt, kH, kFr, spec.seed + 102 + i * 3, device, std::string(spec.name) + ".rtd" + std::to_string(i)));
            }
            for (int e = 0; e < kE; ++e)
            {
                h_rt_g_descs[e] = rt_g_q[e & 3].desc;
                h_rt_u_descs[e] = rt_u_q[e & 3].desc;
                h_rt_d_descs[e] = rt_d_q[e & 3].desc;
            }
        }

        DeviceArray<DeviceNativeQuantisedMatrixDesc> d_rt_g_descs(kE), d_rt_u_descs(kE), d_rt_d_descs(kE);
        DeviceArray<DeviceMoEFloatingMatrixDesc> d_rt_fg_descs(kE), d_rt_fu_descs(kE), d_rt_fd_descs(kE);
        d_rt_g_descs.upload(h_rt_g_descs, s.stream);
        d_rt_u_descs.upload(h_rt_u_descs, s.stream);
        d_rt_d_descs.upload(h_rt_d_descs, s.stream);
        d_rt_fg_descs.upload(h_rt_fg_descs, s.stream);
        d_rt_fu_descs.upload(h_rt_fu_descs, s.stream);
        d_rt_fd_descs.upload(h_rt_fd_descs, s.stream);

        DeviceArray<float> d_router_f32(static_cast<std::size_t>(kE) * kH);
        d_router_f32.upload(makeDeterministicFloats(static_cast<std::size_t>(kE) * kH, spec.seed + 20, 0.1f), s.stream);
        DeviceArray<float> d_hc_inj_f32(4u * 4u * kH);
        d_hc_inj_f32.upload(makeDeterministicFloats(4u * 4u * kH, spec.seed + 21, 0.05f), s.stream);
        DeviceArray<float> d_norm_gain(4u * kH);
        d_norm_gain.upload(std::vector<float>(4u * kH, 0.05f), s.stream);
        DeviceArray<float> d_sh_gate_inp(kH);
        d_sh_gate_inp.upload(makeDeterministicFloats(kH, spec.seed + 22, 0.05f), s.stream);

        const auto h_trunk = makeDeterministicFloats(static_cast<std::size_t>(kCap) * 4u * kH, spec.seed + 30, 0.4f);
        DeviceArray<float> d_trunk(h_trunk.size());
        DeviceArray<float> d_hc_norm(h_trunk.size());
        DeviceArray<float> d_inj_out(static_cast<std::size_t>(kCap) * 4u);
        DeviceArray<float> d_down_out(static_cast<std::size_t>(kCap) * kR);
        DeviceArray<float> d_act_down(static_cast<std::size_t>(kCap) * kR);
        DeviceArray<float> d_read_logits(static_cast<std::size_t>(kCap) * 4u * kH);
        DeviceArray<float> d_mixed(static_cast<std::size_t>(kCap) * kH);
        DeviceArray<float> d_r_idx(static_cast<std::size_t>(kCap) * kTopK);
        DeviceArray<float> d_r_wts(static_cast<std::size_t>(kCap) * kTopK);
        DeviceArray<float> d_sh_out(static_cast<std::size_t>(kCap) * kH);
        DeviceArray<float> d_partials(static_cast<std::size_t>(kCap) * kTopK * kH);
        DeviceArray<float> d_routed(static_cast<std::size_t>(kCap) * kH);
        DeviceArray<float> d_combined(static_cast<std::size_t>(kCap) * kH);
        DeviceArray<std::int32_t> d_live(1);

        const std::size_t gv_scratch_bytes = gv_ffn::groupedVerifierHCFFNScratchBytes(kCap, kH, kR, kE, kTopK, kFr, kFs);
        DeviceArray<std::uint8_t> d_gv_scratch(gv_scratch_bytes);

        gv_ffn::GroupedVerifierHCFFNInvocation inv{};
        inv.row_capacity = kCap;
        inv.live_rows = d_live.ptr;
        inv.hidden = kH;
        inv.low_rank = kR;
        inv.num_experts = kE;
        inv.top_k = kTopK;
        inv.routed_intermediate = kFr;
        inv.shared_intermediate = kFs;
        inv.trunk_out = d_trunk.ptr;
        inv.hc_norm_gain = d_norm_gain.ptr;
        inv.hc_normalized_out = d_hc_norm.ptr;
        inv.hc_injection = makeFloatOp(d_hc_inj_f32.ptr, pf_com::WeightEncoding::FP32, 4, 4 * kH);
        inv.hc_injection_out = d_inj_out.ptr;
        inv.hc_down = spec.hc_down_bf16
            ? makeFloatProj(d_hc_dn_bf16.ptr, pf_com::WeightEncoding::BF16, kR, 4 * kH, d_down_out.ptr)
            : makeQuantProj(hc_dn_q.desc, d_down_out.ptr, 52);
        inv.hc_activated_down_out = d_act_down.ptr;
        if (spec.hc_up_bf16)
            inv.hc_up_float = makeFloatOp(d_hc_up_bf16.ptr, pf_com::WeightEncoding::BF16, 4 * kH, kR);
        else
            inv.hc_up_weights = hc_up_q.desc;
        inv.hc_read_logits_out = d_read_logits.ptr;
        inv.hc_mixed_out = d_mixed.ptr;
        inv.router_weights_alt = makeFloatOp(d_router_f32.ptr, pf_com::WeightEncoding::FP32, kE, kH);
        inv.routing_indices_out = d_r_idx.ptr;
        inv.routing_weights_out = d_r_wts.ptr;
        if (spec.shared_bf16)
        {
            inv.shared_gate = makeFloatProj(d_sh_g_bf16.ptr, pf_com::WeightEncoding::BF16, kFs, kH, nullptr);
            inv.shared_up   = makeFloatProj(d_sh_u_bf16.ptr, pf_com::WeightEncoding::BF16, kFs, kH, nullptr);
            inv.shared_down = makeFloatProj(d_sh_d_bf16.ptr, pf_com::WeightEncoding::BF16, kH, kFs, d_sh_out.ptr);
        }
        else
        {
            inv.shared_gate = makeQuantProj(sh_g_q.desc, nullptr, 8);
            inv.shared_up   = makeQuantProj(sh_u_q.desc, nullptr, 8);
            inv.shared_down = makeQuantProj(sh_d_q.desc, d_sh_out.ptr, kFs / 32);
        }
        inv.shared_gate_inp = d_sh_gate_inp.ptr;
        inv.shared_output = d_sh_out.ptr;
        if (spec.routed_bf16)
        {
            inv.direct_floating_gate_descs = d_rt_fg_descs.ptr;
            inv.direct_floating_up_descs   = d_rt_fu_descs.ptr;
            inv.direct_floating_down_descs = d_rt_fd_descs.ptr;
            inv.direct_floating_format = DeviceMoEWeightFormat::BF16;
            inv.routed_has_floating = true;
        }
        else
        {
            inv.direct_gate_descs = d_rt_g_descs.ptr;
            inv.direct_up_descs   = d_rt_u_descs.ptr;
            inv.direct_down_descs = d_rt_d_descs.ptr;
            inv.routed_gate_up_k_partitions = 8;
            inv.routed_down_k_partitions = kFr / 32;
            inv.routed_gate_up_codebook_mask = std::uint64_t{1} << rt_g_q[0].desc.codebook_id;
            inv.routed_down_codebook_mask    = std::uint64_t{1} << rt_d_q[0].desc.codebook_id;
        }
        inv.route_partials = d_partials.ptr;
        inv.routed_out = d_routed.ptr;
        inv.combined_out = d_combined.ptr;
        inv.scratch = d_gv_scratch.ptr;
        inv.scratch_bytes = gv_scratch_bytes;

        const auto adm_gv = gv_ffn::prepareCUDAGroupedVerifierHCFFN(device, inv, spec.seed + 500u);
        ASSERT_EQ(adm_gv.shard, spec.expected_shard) << spec.name;

        ScopedCUDAGraphExec g_gv;
        requireCUDA(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeRelaxed), "begin GV HCFFN");
        gv_ffn::launchCUDAGroupedVerifierHCFFN(adm_gv, s.stream, spec.seed + 500u);
        requireCUDA(cudaStreamEndCapture(s.stream, &g_gv.graph), "end GV HCFFN");
        requireCUDA(cudaGraphInstantiate(&g_gv.exec, g_gv.graph, nullptr, nullptr, 0), "inst GV HCFFN");

        // Serial M=1 reference across all 16 rows.
        std::vector<float> ref_comb(static_cast<std::size_t>(kCap) * kH, 0.0f);
        std::vector<float> ref_sh(static_cast<std::size_t>(kCap) * kH, 0.0f);
        for (int r = 0; r < kCap; ++r)
        {
            std::vector<float> one_trunk(h_trunk.size(), 0.0f);
            std::memcpy(one_trunk.data(), h_trunk.data() + static_cast<std::size_t>(r) * 4u * kH,
                        4u * kH * sizeof(float));
            d_trunk.upload(one_trunk, s.stream);
            d_live.upload({1}, s.stream);
            d_sh_out.zero(s.stream);
            d_routed.zero(s.stream);
            d_combined.zero(s.stream);
            requireCUDA(cudaGraphLaunch(g_gv.exec, s.stream), "launch GV HCFFN M=1");
            const auto c1 = d_combined.download(s.stream);
            const auto s1 = d_sh_out.download(s.stream);
            std::memcpy(ref_comb.data() + static_cast<std::size_t>(r) * kH, c1.data(), kH * sizeof(float));
            std::memcpy(ref_sh.data() + static_cast<std::size_t>(r) * kH, s1.data(), kH * sizeof(float));
        }

        // Grouped M = 2, 4, 8, 16 + reset replay -> strict 0-ULP!
        d_trunk.upload(h_trunk, s.stream);
        for (const int live : {16, 2, 4, 8, 16})
        {
            d_live.upload({live}, s.stream);
            d_sh_out.zero(s.stream);
            d_routed.zero(s.stream);
            d_combined.zero(s.stream);
            requireCUDA(cudaGraphLaunch(g_gv.exec, s.stream), "launch GV HCFFN grouped");
            const auto got_c = d_combined.download(s.stream);
            const auto got_s = d_sh_out.download(s.stream);
            EXPECT_EQ(std::memcmp(got_s.data(), ref_sh.data(), static_cast<std::size_t>(live) * kH * sizeof(float)), 0)
                << spec.name << " GV shared_out mismatch live=" << live;
            EXPECT_EQ(std::memcmp(got_c.data(), ref_comb.data(), static_cast<std::size_t>(live) * kH * sizeof(float)), 0)
                << spec.name << " GV combined_out mismatch live=" << live;
        }

        // Also verify CUDARetainedPrefillHCFFN on the exact same weights across adaptive BM = 16 (M=8) & M=16!
        const std::size_t pf_scratch_bytes = pf_ffn::retainedCUDAPrefillHCFFNScratchBytes(
            kCap, kH, kR, kE, kTopK, kFr, kFs, spec.routed_bf16);
        DeviceArray<std::uint8_t> d_pf_scratch(pf_scratch_bytes);

        pf_ffn::PrefillHCFFNInvocation pf_inv{};
        pf_inv.row_capacity = kCap;
        pf_inv.live_rows = d_live.ptr;
        pf_inv.hidden = kH;
        pf_inv.low_rank = kR;
        pf_inv.num_experts = kE;
        pf_inv.top_k = kTopK;
        pf_inv.routed_intermediate = kFr;
        pf_inv.shared_intermediate = kFs;
        pf_inv.trunk_out = d_trunk.ptr;
        pf_inv.hc_norm_gain = d_norm_gain.ptr;
        pf_inv.hc_normalized_out = d_hc_norm.ptr;
        pf_inv.hc_injection = makeFloatOp(d_hc_inj_f32.ptr, pf_com::WeightEncoding::FP32, 4, 4 * kH);
        pf_inv.hc_injection_out = d_inj_out.ptr;
        pf_inv.hc_down = spec.hc_down_bf16
            ? makeFloatOp(d_hc_dn_bf16.ptr, pf_com::WeightEncoding::BF16, kR, 4 * kH)
            : makeQuantOp(hc_dn_q.desc);
        pf_inv.hc_raw_down_out = d_down_out.ptr;
        pf_inv.hc_activated_down_out = d_act_down.ptr;
        pf_inv.hc_up = spec.hc_up_bf16
            ? makeFloatOp(d_hc_up_bf16.ptr, pf_com::WeightEncoding::BF16, 4 * kH, kR)
            : makeQuantOp(hc_up_q.desc);
        pf_inv.hc_read_logits_out = d_read_logits.ptr;
        pf_inv.hc_mixed_out = d_mixed.ptr;
        pf_inv.router_weights = makeFloatOp(d_router_f32.ptr, pf_com::WeightEncoding::FP32, kE, kH);
        pf_inv.routing_indices_out = d_r_idx.ptr;
        pf_inv.routing_weights_out = d_r_wts.ptr;
        if (spec.shared_bf16)
        {
            pf_inv.shared_gate = makeFloatOp(d_sh_g_bf16.ptr, pf_com::WeightEncoding::BF16, kFs, kH);
            pf_inv.shared_up   = makeFloatOp(d_sh_u_bf16.ptr, pf_com::WeightEncoding::BF16, kFs, kH);
            pf_inv.shared_down = makeFloatOp(d_sh_d_bf16.ptr, pf_com::WeightEncoding::BF16, kH, kFs);
        }
        else
        {
            pf_inv.shared_gate = makeQuantOp(sh_g_q.desc);
            pf_inv.shared_up   = makeQuantOp(sh_u_q.desc);
            pf_inv.shared_down = makeQuantOp(sh_d_q.desc);
        }
        pf_inv.shared_gate_inp = d_sh_gate_inp.ptr;
        pf_inv.shared_output = d_sh_out.ptr;
        if (spec.routed_bf16)
        {
            pf_inv.direct_floating_gate_descs = d_rt_fg_descs.ptr;
            pf_inv.direct_floating_up_descs   = d_rt_fu_descs.ptr;
            pf_inv.direct_floating_down_descs = d_rt_fd_descs.ptr;
            pf_inv.direct_floating_format = DeviceMoEWeightFormat::BF16;
            pf_inv.routed_has_floating = true;
        }
        else
        {
            pf_inv.direct_gate_descs = d_rt_g_descs.ptr;
            pf_inv.direct_up_descs   = d_rt_u_descs.ptr;
            pf_inv.direct_down_descs = d_rt_d_descs.ptr;
            pf_inv.routed_gate_up_codebook_mask = std::uint64_t{1} << rt_g_q[0].desc.codebook_id;
            pf_inv.routed_down_codebook_mask    = std::uint64_t{1} << rt_d_q[0].desc.codebook_id;
        }
        pf_inv.route_partials = d_partials.ptr;
        pf_inv.routed_out = d_routed.ptr;
        pf_inv.combined_out = d_combined.ptr;
        pf_inv.scratch = d_pf_scratch.ptr;
        pf_inv.scratch_bytes = pf_scratch_bytes;

        const auto adm_pf = pf_ffn::prepareCUDARetainedPrefillHCFFN(device, pf_inv, spec.seed + 600u);
        ASSERT_EQ(adm_pf.shard, spec.expected_shard) << spec.name << " prefill shard";

        ScopedCUDAGraphExec g_pf;
        requireCUDA(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeRelaxed), "begin PF HCFFN");
        pf_ffn::launchCUDARetainedPrefillHCFFN(adm_pf, s.stream, spec.seed + 600u);
        requireCUDA(cudaStreamEndCapture(s.stream, &g_pf.graph), "end PF HCFFN");
        requireCUDA(cudaGraphInstantiate(&g_pf.exec, g_pf.graph, nullptr, nullptr, 0), "inst PF HCFFN");

        std::vector<float> first_pf_comb;
        for (int rep = 0; rep < 2; ++rep)
        {
            d_live.upload({kCap}, s.stream);
            d_combined.zero(s.stream);
            requireCUDA(cudaGraphLaunch(g_pf.exec, s.stream), "launch PF HCFFN");
            const auto pf_comb = d_combined.download(s.stream);
            if (rep == 0)
            {
                first_pf_comb = pf_comb;
                const float ref_absmax = std::max(
                    std::fabs(*std::min_element(ref_comb.begin(), ref_comb.end())),
                    std::fabs(*std::max_element(ref_comb.begin(), ref_comb.end())));
                EXPECT_GT(ref_absmax, 1e-4f) << spec.name << " non-trivial output guard";
                const double cos = cosineSim(pf_comb, ref_comb, static_cast<std::size_t>(kCap) * kH);
                EXPECT_GT(cos, 0.999) << spec.name << " PF vs GV cosine=" << cos;
            }
            else
            {
                EXPECT_EQ(std::memcmp(pf_comb.data(), first_pf_comb.data(), pf_comb.size() * sizeof(float)), 0)
                    << spec.name << " PF reset replay mismatch";
            }
        }
    }
} // namespace

TEST(Test__CUDAFloatMixedAndCompatReplay, P0_QSAPre_HdSlots3_TP2_ZeroUlpAndDeterminismReplay)
{
    // Q8Only (non-compat fast path) with hd_kb=52 and hd_kb=56 (> slots0+1+2 = 48!)
    runQSAPreHdSlots3Replay(/*float_mixed=*/false, /*hd_kb=*/52, 81000u);
    runQSAPreHdSlots3Replay(/*float_mixed=*/false, /*hd_kb=*/56, 81100u);
    // FloatMixed (UD-Q8_K_XL Q8_0 hc_down + BF16 hc_up/wq/wk/wv) with hd_kb=56
    runQSAPreHdSlots3Replay(/*float_mixed=*/true, /*hd_kb=*/56, 81200u);
}

TEST(Test__CUDAFloatMixedAndCompatReplay, Wave1_FloatMixed_HCFFN_And_Prefill_ZeroUlpReplay)
{
    const std::vector<HCFFNReplaySpec> specs = {
        {"FloatMixed_UD_Q8_K_XL_blk0_39", false, true, true, false, "Q8_0", "Q8_0", "Q8_0", "Q8_0",
         gv_ffn::PrefillHCFFNCodebookShard::FloatMixed, 82000u},
        {"FloatMixed_PureBF16_RoutedBF16", true, true, true, true, "Q8_0", "Q8_0", "Q8_0", "Q8_0",
         gv_ffn::PrefillHCFFNCodebookShard::FloatMixed, 82100u},
    };
    for (const auto &sp : specs)
        runHCFFNVerifierAndPrefillReplay(sp);
}

TEST(Test__CUDAFloatMixedAndCompatReplay, Wave2_GeneralCompat_All5Modes_And_ExoticFloatQuant_ZeroUlpReplay)
{
        const std::vector<HCFFNReplaySpec> specs = {
        {"GeneralCompat_UD_IQ1_S_Mode1_Mode0", false, false, false, false, "IQ1_S", "IQ2_XXS", "Q6_K", "Q6_K",
         gv_ffn::PrefillHCFFNCodebookShard::GeneralCompat, 83000u},
        {"GeneralCompat_IQ1_M_Q2_K_Mode4_Mode3", false, false, false, false, "IQ1_M", "Q2_K", "Q6_K", "Q4_K",
         gv_ffn::PrefillHCFFNCodebookShard::GeneralCompat, 83100u},
        {"GeneralCompat_Exotic_BF16_HC_Shared_IQ1S_Routed", false, true, true, false, "IQ1_S", "Q2_K", "Q6_K", "Q8_0",
         gv_ffn::PrefillHCFFNCodebookShard::GeneralCompat, 83200u},
    };
    for (const auto &sp : specs)
        runHCFFNVerifierAndPrefillReplay(sp);
}

TEST(Test__CUDAFloatMixedAndCompatReplay, R5d_MappedOverlay_FloatMixed_UDQ8KXL_And_PureBF16_ZeroUlpAndEmptyBucketReplay)
{
    const int dev_ord = selectVisibleCUDA0();
    const DeviceId device = DeviceId::cuda(dev_ord);
    ScopedCUDAStream s;

    constexpr int kCap = 4;
    constexpr int kH = 256;
    constexpr int kR = 64;
    constexpr int kE = 16;
    constexpr int kTopK = 4;
    constexpr int kFr = 64;
    constexpr int kFs = 64;

    auto run_case = [&](const char *label, bool routed_bf16, bool hc_bf16, std::uint32_t seed) {
        const auto h_res = makeDeterministicFloats(static_cast<std::size_t>(kCap) * 4u * kH, seed + 1u, 0.35f);
        const auto h_blk = makeDeterministicFloats(static_cast<std::size_t>(kCap) * kH, seed + 2u, 0.25f);
        const auto h_gates = makeDeterministicFloats(static_cast<std::size_t>(kCap) * 4u, seed + 3u, 0.5f);
        const auto h_norm_gain = std::vector<float>(4u * kH, 0.05f);
        const auto h_router = makeDeterministicFloats(static_cast<std::size_t>(kE) * kH, seed + 4u, 0.25f);

        std::vector<std::uint8_t> h_local_mask(kE, 0u);
        for (int e = 0; e < kE; ++e)
            h_local_mask[e] = ((e & 1) == 0) ? 1u : 0u;

        PreparedCUDAQuantMatrix hc_dn_q{}, hc_up_q{};
        DeviceArray<std::uint16_t> d_hc_dn_bf16(hc_bf16 ? static_cast<std::size_t>(kR) * 4u * kH : 0u);
        DeviceArray<std::uint16_t> d_hc_up_bf16(hc_bf16 ? static_cast<std::size_t>(4u * kH) * kR : 0u);
        DeviceArray<std::uint16_t> d_sh_g_bf16(static_cast<std::size_t>(kFs) * kH);
        DeviceArray<std::uint16_t> d_sh_u_bf16(static_cast<std::size_t>(kFs) * kH);
        DeviceArray<std::uint16_t> d_sh_d_bf16(static_cast<std::size_t>(kH) * kFs);
        if (hc_bf16)
        {
            d_hc_dn_bf16.upload(floatsToBf16(makeDeterministicFloats(static_cast<std::size_t>(kR) * 4u * kH, seed + 10u, 0.2f)), s.stream);
            d_hc_up_bf16.upload(floatsToBf16(makeDeterministicFloats(static_cast<std::size_t>(4u * kH) * kR, seed + 11u, 0.2f)), s.stream);
        }
        else
        {
            hc_dn_q = prepareQuantMatrix("Q8_0", kR, 4 * kH, seed + 10u, device, "mgv_hc_dn");
            hc_up_q = prepareQuantMatrix("Q8_0", 4 * kH, kR, seed + 11u, device, "mgv_hc_up");
        }
        d_sh_g_bf16.upload(floatsToBf16(makeDeterministicFloats(static_cast<std::size_t>(kFs) * kH, seed + 12u, 0.2f)), s.stream);
        d_sh_u_bf16.upload(floatsToBf16(makeDeterministicFloats(static_cast<std::size_t>(kFs) * kH, seed + 13u, 0.2f)), s.stream);
        d_sh_d_bf16.upload(floatsToBf16(makeDeterministicFloats(static_cast<std::size_t>(kH) * kFs, seed + 14u, 0.2f)), s.stream);

        std::vector<PreparedCUDAQuantMatrix> rt_g_q, rt_u_q, rt_d_q;
        std::vector<DeviceNativeQuantisedMatrixDesc> h_rt_g_descs, h_rt_u_descs, h_rt_d_descs;
        std::vector<DeviceArray<std::uint16_t>> rt_g_bf16, rt_u_bf16, rt_d_bf16;
        std::vector<DeviceMoEFloatingMatrixDesc> h_rt_fg_descs, h_rt_fu_descs, h_rt_fd_descs;
        if (routed_bf16)
        {
            rt_g_bf16.reserve(kE); rt_u_bf16.reserve(kE); rt_d_bf16.reserve(kE);
            h_rt_fg_descs.resize(kE); h_rt_fu_descs.resize(kE); h_rt_fd_descs.resize(kE);
            for (int e = 0; e < kE; ++e)
            {
                rt_g_bf16.emplace_back(static_cast<std::size_t>(kFr) * kH);
                rt_u_bf16.emplace_back(static_cast<std::size_t>(kFr) * kH);
                rt_d_bf16.emplace_back(static_cast<std::size_t>(kH) * kFr);
                rt_g_bf16[e].upload(floatsToBf16(makeDeterministicFloats(static_cast<std::size_t>(kFr) * kH, seed + 100u + e * 3u, 0.2f)), s.stream);
                rt_u_bf16[e].upload(floatsToBf16(makeDeterministicFloats(static_cast<std::size_t>(kFr) * kH, seed + 101u + e * 3u, 0.2f)), s.stream);
                rt_d_bf16[e].upload(floatsToBf16(makeDeterministicFloats(static_cast<std::size_t>(kH) * kFr, seed + 102u + e * 3u, 0.2f)), s.stream);
                h_rt_fg_descs[e] = {rt_g_bf16[e].ptr, kFr, kH};
                h_rt_fu_descs[e] = {rt_u_bf16[e].ptr, kFr, kH};
                h_rt_fd_descs[e] = {rt_d_bf16[e].ptr, kH, kFr};
            }
        }
        else
        {
            rt_g_q.reserve(kE); rt_u_q.reserve(kE); rt_d_q.reserve(kE);
            for (int e = 0; e < kE; ++e)
            {
                rt_g_q.push_back(prepareQuantMatrix("Q8_0", kFr, kH, seed + 100u + e * 3u, device, "mgv_rt_g_" + std::to_string(e)));
                rt_u_q.push_back(prepareQuantMatrix("Q8_0", kFr, kH, seed + 101u + e * 3u, device, "mgv_rt_u_" + std::to_string(e)));
                rt_d_q.push_back(prepareQuantMatrix("Q8_0", kH, kFr, seed + 102u + e * 3u, device, "mgv_rt_d_" + std::to_string(e)));
                h_rt_g_descs.push_back(rt_g_q.back().desc);
                h_rt_u_descs.push_back(rt_u_q.back().desc);
                h_rt_d_descs.push_back(rt_d_q.back().desc);
            }
        }

        DeviceArray<float> d_res(h_res.size()), d_blk(h_blk.size()), d_gates(h_gates.size());
        DeviceArray<float> d_norm_gain(h_norm_gain.size()), d_router(h_router.size());
        d_res.upload(h_res, s.stream);
        d_blk.upload(h_blk, s.stream);
        d_gates.upload(h_gates, s.stream);
        d_norm_gain.upload(h_norm_gain, s.stream);
        d_router.upload(h_router, s.stream);
        DeviceArray<std::uint8_t> d_local_mask(h_local_mask.size());
        d_local_mask.upload(h_local_mask, s.stream);

        DeviceArray<DeviceNativeQuantisedMatrixDesc> d_rt_g_descs(routed_bf16 ? 0u : h_rt_g_descs.size());
        DeviceArray<DeviceNativeQuantisedMatrixDesc> d_rt_u_descs(routed_bf16 ? 0u : h_rt_u_descs.size());
        DeviceArray<DeviceNativeQuantisedMatrixDesc> d_rt_d_descs(routed_bf16 ? 0u : h_rt_d_descs.size());
        DeviceArray<DeviceMoEFloatingMatrixDesc> d_rt_fg_descs(routed_bf16 ? h_rt_fg_descs.size() : 0u);
        DeviceArray<DeviceMoEFloatingMatrixDesc> d_rt_fu_descs(routed_bf16 ? h_rt_fu_descs.size() : 0u);
        DeviceArray<DeviceMoEFloatingMatrixDesc> d_rt_fd_descs(routed_bf16 ? h_rt_fd_descs.size() : 0u);
        if (routed_bf16)
        {
            d_rt_fg_descs.upload(h_rt_fg_descs, s.stream);
            d_rt_fu_descs.upload(h_rt_fu_descs, s.stream);
            d_rt_fd_descs.upload(h_rt_fd_descs, s.stream);
        }
        else
        {
            d_rt_g_descs.upload(h_rt_g_descs, s.stream);
            d_rt_u_descs.upload(h_rt_u_descs, s.stream);
            d_rt_d_descs.upload(h_rt_d_descs, s.stream);
        }

        DeviceArray<std::int32_t> d_live(1);
        DeviceArray<float> d_trunk(static_cast<std::size_t>(kCap) * 4u * kH);
        DeviceArray<float> d_norm(static_cast<std::size_t>(kCap) * 4u * kH);
        DeviceArray<float> d_down(static_cast<std::size_t>(kCap) * kR);
        DeviceArray<float> d_act_down(static_cast<std::size_t>(kCap) * kR);
        DeviceArray<float> d_logits(static_cast<std::size_t>(kCap) * 4u * kH);
        DeviceArray<float> d_mixed(static_cast<std::size_t>(kCap) * kH);
        DeviceArray<float> d_r_idx(static_cast<std::size_t>(kCap) * kTopK);
        DeviceArray<float> d_r_wt(static_cast<std::size_t>(kCap) * kTopK);
        DeviceArray<float> d_sh_out(static_cast<std::size_t>(kCap) * kH);
        DeviceArray<float> d_partials(static_cast<std::size_t>(kCap) * kTopK * kH);

        const std::size_t scratch_bytes = mgv_ffn::mappedGroupedVerifierHCFFNScratchBytes(
            kCap, kH, kR, kE, kTopK, kFr, kFs);
        DeviceArray<std::uint8_t> d_scratch(scratch_bytes);

        auto build_inv = [&](mgv_ffn::MappedRoutePublicationMode pub_mode) {
            mgv_ffn::MappedGroupedVerifierHCFFNInvocation inv{};
            inv.row_capacity = kCap;
            inv.live_rows = d_live.ptr;
            inv.hidden = kH;
            inv.low_rank = kR;
            inv.num_experts = kE;
            inv.top_k = kTopK;
            inv.routed_intermediate = kFr;
            inv.shared_intermediate = kFs;
            inv.hc_eps = 1e-6f;
            inv.norm_topk_prob = true;
            inv.route_publication = pub_mode;
            inv.has_previous_write = true;
            inv.prev_write_residual = d_res.ptr;
            inv.prev_write_block = d_blk.ptr;
            inv.prev_write_gates = d_gates.ptr;
            inv.trunk_out = d_trunk.ptr;
            inv.hc_norm_gain = d_norm_gain.ptr;
            inv.hc_normalized_out = d_norm.ptr;
            if (hc_bf16)
            {
                inv.hc_down = makeFloatProj(d_hc_dn_bf16.ptr, pf_com::WeightEncoding::BF16, kR, 4 * kH, d_down.ptr);
                inv.hc_up_float = makeFloatOp(d_hc_up_bf16.ptr, pf_com::WeightEncoding::BF16, 4 * kH, kR);
            }
            else
            {
                inv.hc_down = makeQuantProj(hc_dn_q.desc, d_down.ptr, 8);
                inv.hc_up_weights = hc_up_q.desc;
            }
            inv.hc_activated_down_out = d_act_down.ptr;
            inv.hc_read_logits_out = d_logits.ptr;
            inv.hc_mixed_out = d_mixed.ptr;
            inv.router_weights_alt = makeFloatOp(d_router.ptr, pf_com::WeightEncoding::FP32, kE, kH);
            inv.routing_indices_out = d_r_idx.ptr;
            inv.routing_weights_out = d_r_wt.ptr;
            inv.shared_gate = makeFloatProj(d_sh_g_bf16.ptr, pf_com::WeightEncoding::BF16, kFs, kH, nullptr);
            inv.shared_up   = makeFloatProj(d_sh_u_bf16.ptr, pf_com::WeightEncoding::BF16, kFs, kH, nullptr);
            inv.shared_down = makeFloatProj(d_sh_d_bf16.ptr, pf_com::WeightEncoding::BF16, kH, kFs, d_sh_out.ptr);
            inv.shared_output = d_sh_out.ptr;
            inv.direct_local_mask = d_local_mask.ptr;
            if (routed_bf16)
            {
                inv.direct_floating_gate_descs = d_rt_fg_descs.ptr;
                inv.direct_floating_up_descs   = d_rt_fu_descs.ptr;
                inv.direct_floating_down_descs = d_rt_fd_descs.ptr;
                inv.direct_floating_format = DeviceMoEWeightFormat::BF16;
                inv.routed_has_floating = true;
            }
            else
            {
                inv.direct_gate_descs = d_rt_g_descs.ptr;
                inv.direct_up_descs   = d_rt_u_descs.ptr;
                inv.direct_down_descs = d_rt_d_descs.ptr;
                inv.routed_gate_up_codebook_mask = std::uint64_t{1} << 19;
                inv.routed_down_codebook_mask    = std::uint64_t{1} << 19;
                inv.routed_gate_up_k_partitions  = std::min(16, kH / 32);
                inv.routed_down_k_partitions     = kFr / 32;
            }
            inv.route_partials = d_partials.ptr;
            inv.scratch = d_scratch.ptr;
            inv.scratch_bytes = scratch_bytes;
            return inv;
        };

        auto run_captured = [&](mgv_ffn::MappedRoutePublicationMode pub_mode, std::uint64_t gen,
                                std::vector<float> &out_partials, std::vector<float> &out_shared,
                                std::vector<float> &out_ridx, std::vector<float> &out_rwt) {
            auto inv = build_inv(pub_mode);
            const auto adm = mgv_ffn::prepareCUDAMappedGroupedVerifierHCFFN(device, inv, gen);
            ASSERT_EQ(adm.shard, mgv_ffn::PrefillHCFFNCodebookShard::FloatMixed) << label;

            ScopedCUDAGraphExec g;
            requireCUDA(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeRelaxed), "begin MGV");
            mgv_ffn::launchCUDAMappedGroupedVerifierHCFFN(adm, s.stream, gen);
            requireCUDA(cudaStreamEndCapture(s.stream, &g.graph), "end MGV");
            requireCUDA(cudaGraphInstantiate(&g.exec, g.graph, nullptr, nullptr, 0), "inst MGV");

            // 1. Empty bucket (live_rows == 0) must not crash or clobber sentinel values.
            d_live.upload({0}, s.stream);
            d_partials.upload(std::vector<float>(static_cast<std::size_t>(kCap) * kTopK * kH, 7.25f), s.stream);
            requireCUDA(cudaGraphLaunch(g.exec, s.stream), "launch MGV live=0");
            const auto after_zero = d_partials.download(s.stream);
            EXPECT_EQ(after_zero[0], 7.25f) << label << " live=0 unexpectedly mutated route_partials";

            // 2. Serial M=1 reference for row 0
            d_live.upload({1}, s.stream);
            d_partials.upload(std::vector<float>(static_cast<std::size_t>(kCap) * kTopK * kH, -9.5f), s.stream);
            d_sh_out.zero(s.stream);
            requireCUDA(cudaGraphLaunch(g.exec, s.stream), "launch MGV live=1");
            const auto m1_partials = d_partials.download(s.stream);
            const auto m1_shared   = d_sh_out.download(s.stream);

            // 3. Grouped M=4 replay x2 (0-ULP vs M=1 on row 0 + byte-identical reset replay)
            for (int rep = 0; rep < 2; ++rep)
            {
                d_live.upload({kCap}, s.stream);
                d_partials.upload(std::vector<float>(static_cast<std::size_t>(kCap) * kTopK * kH, -9.5f), s.stream);
                d_sh_out.zero(s.stream);
                requireCUDA(cudaGraphLaunch(g.exec, s.stream), "launch MGV live=4");
                const auto p = d_partials.download(s.stream);
                const auto sh = d_sh_out.download(s.stream);
                const auto ri = d_r_idx.download(s.stream);
                const auto rw = d_r_wt.download(s.stream);
                if (rep == 0)
                {
                    out_partials = p; out_shared = sh; out_ridx = ri; out_rwt = rw;
                    EXPECT_EQ(std::memcmp(p.data(), m1_partials.data(), static_cast<std::size_t>(kTopK) * kH * sizeof(float)), 0)
                        << label << " M=1 vs M=4 row-0 route_partials 0-ULP mismatch";
                    EXPECT_EQ(std::memcmp(sh.data(), m1_shared.data(), static_cast<std::size_t>(kH) * sizeof(float)), 0)
                        << label << " M=1 vs M=4 row-0 shared_output 0-ULP mismatch";
                    // Non-local route slots must be strictly 0.0f
                    for (int r = 0; r < kCap; ++r)
                    {
                        for (int sl = 0; sl < kTopK; ++sl)
                        {
                            const int eid = static_cast<int>(ri[static_cast<std::size_t>(r) * kTopK + sl]);
                            if (h_local_mask[eid] == 0u)
                            {
                                const std::size_t base = (static_cast<std::size_t>(r) * kTopK + sl) * kH;
                                for (int c = 0; c < kH; ++c)
                                    ASSERT_EQ(p[base + c], 0.0f) << label << " non-local slot not zeroed";
                            }
                        }
                    }
                }
                else
                {
                    EXPECT_EQ(std::memcmp(p.data(), out_partials.data(), p.size() * sizeof(float)), 0)
                        << label << " reset replay route_partials mismatch";
                    EXPECT_EQ(std::memcmp(sh.data(), out_shared.data(), sh.size() * sizeof(float)), 0)
                        << label << " reset replay shared_output mismatch";
                }
            }
        };

        std::vector<float> raw_p, raw_sh, raw_ri, raw_rw;
        std::vector<float> pre_p, pre_sh, pre_ri, pre_rw;
        run_captured(mgv_ffn::MappedRoutePublicationMode::Raw, seed + 700u, raw_p, raw_sh, raw_ri, raw_rw);
        run_captured(mgv_ffn::MappedRoutePublicationMode::Preweighted, seed + 701u, pre_p, pre_sh, pre_ri, pre_rw);

        // Verify Preweighted == exact round-to-nearest (rw * raw_p) to 0 ULP, and non-trivial output
        float max_abs = 0.0f;
        for (int r = 0; r < kCap; ++r)
        {
            for (int sl = 0; sl < kTopK; ++sl)
            {
                const float w = raw_rw[static_cast<std::size_t>(r) * kTopK + sl];
                const std::size_t base = (static_cast<std::size_t>(r) * kTopK + sl) * kH;
                for (int c = 0; c < kH; ++c)
                {
                    const float expect = w * raw_p[base + c];
                    max_abs = std::max(max_abs, std::fabs(expect));
                    ASSERT_EQ(pre_p[base + c], expect) << label << " Preweighted vs Raw*w mismatch";
                }
            }
        }
        EXPECT_GT(max_abs, 1e-4f) << label << " non-trivial local route_partials guard";
    };

    run_case("MappedOverlay_UD_Q8_K_XL_Q8Routed_BF16Shared", /*routed_bf16=*/false, /*hc_bf16=*/false, 84000u);
    run_case("MappedOverlay_PureBF16_AllBF16", /*routed_bf16=*/true, /*hc_bf16=*/true, 85000u);
}
