/**
 * @file Test__CUDARetainedHCFFNRouterAndCodebookReplay.cpp
 * @brief Captured CUDA replay proof for Track 62 `P0` (non-contracted Prefill `Q2_0`/`IQ2_XXS`/`IQ2_S`/`Q8_0`
 *        block accumulation) and `P1` (`X32 x W16` Grouped Verifier router parity across `M = 1..16`).
 *
 * Drives the real production GPU weight-preparation pipeline (`makeGpuPreparedGemm` +
 * `exportNativeQuantisedMatrixDesc`) and real production cooperative megakernels
 * (`prepareCUDAGroupedVerifierHCFFN` / `prepareCUDARetainedPrefillHCFFN`) inside captured
 * CUDA graphs on explicit `cudaStreamNonBlocking` streams:
 *  1. `VerifierX32xW16RouterParityAndSubFP16TopKDiscrimination`:
 *     Verifies that `CUDAGroupedVerifierHCFFN` with `WeightEncoding::FP16` router weights preserves
 *     full FP32 activations (`X32 x W16`) across `M = 1` (`m1FloatRouterWarp`), `M = 3` (compact fallback),
 *     `M = 8` & `M = 16` (`verifierFloatRouterProjection4Col` 2-way unrolled), and `GeneralCompat`
 *     (`verifierFloatRouterProjectionWarp`), achieving 0-ULP byte-identical outputs across every `M`
 *     and discriminating a sub-FP16-ULP boundary margin that FP16 activation truncation (`X16 x W16`)
 *     flips to the wrong top-k expert.
 *  2. `PrefillQ20AndIQ2AndQ8ZeroContractionParity`:
 *     Verifies that specialized CUDA Prefill HC+MoE shards (`ShardIQ2` `IQ2_XXS + Q2_0 + Q8_0`,
 *     `ShardIQc` `IQ2_S + Q2_0 + Q8_0`, and `ShardHomA2` `Q2_0 + Q8_0`) match the canonical
 *     `GeneralCompat` `device_native_quantised_contract` (`mul+add`) oracle at 0-ULP bit-exactness
 *     across both hot (`cnt > 32`, `BM64`) and cold (`cnt <= 32`, `BM32`/`NoBp`) expert paths as
 *     well as `Shared Q8_0 BM32`, with byte-identical captured reset replay.
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include "backends/BackendManager.h"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierHCFFN.h"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillHCFFN.h"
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
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
    using namespace llaminar2;
    using namespace llaminar2::test;
    namespace gv = llaminar2::cuda::grouped_verifier_hc_ffn;
    namespace pf = llaminar2::cuda::retained_prefill_hc_ffn;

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
                requireCUDA(cudaMemcpyAsync(ptr, host.data(), count * sizeof(T), cudaMemcpyHostToDevice, stream), "cudaMemcpyAsync H2D");
        }
        std::vector<T> download(cudaStream_t stream) const
        {
            std::vector<T> out(count);
            if (count > 0)
            {
                requireCUDA(cudaMemcpyAsync(out.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost, stream), "cudaMemcpyAsync D2H");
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

    PreparedCUDAQuantMatrix prepareZeroQ8Matrix(int n, int k, DeviceId device, const std::string &name, uint32_t id)
    {
        const std::size_t bpr = static_cast<std::size_t>(k) / Q8_0Block::BLOCK_SIZE;
        std::vector<uint8_t> raw(static_cast<std::size_t>(n) * bpr * sizeof(Q8_0Block), 0u);
        PreparedCUDAQuantMatrix out;
        out.host_tensor = std::make_unique<Q8_0Tensor>(
            std::vector<size_t>{static_cast<size_t>(n), static_cast<size_t>(k)}, raw);
        out.prepared = makeGpuPreparedGemm(
            out.host_tensor.get(), device, name, ModelContextId{id}, GPUPreparedWeightPoolLayout::SourceNative);
        if (!out.prepared.kernel || !out.prepared.kernel->exportNativeQuantisedMatrixDesc(out.desc))
            throw std::runtime_error("exportNativeQuantisedMatrixDesc failed for zero Q8_0 " + name);
        return out;
    }

    PreparedCUDAQuantMatrix prepareZeroIQ4NLMatrix(int n, int k, DeviceId device, const std::string &name, uint32_t id)
    {
        const std::size_t bpr = static_cast<std::size_t>(k) / IQ4_NLBlock::BLOCK_SIZE;
        std::vector<uint8_t> raw(static_cast<std::size_t>(n) * bpr * sizeof(IQ4_NLBlock), 0u);
        PreparedCUDAQuantMatrix out;
        out.host_tensor = std::make_unique<IQ4_NLTensor>(
            std::vector<size_t>{static_cast<size_t>(n), static_cast<size_t>(k)}, raw);
        out.prepared = makeGpuPreparedGemm(
            out.host_tensor.get(), device, name, ModelContextId{id}, GPUPreparedWeightPoolLayout::SourceNative);
        if (!out.prepared.kernel || !out.prepared.kernel->exportNativeQuantisedMatrixDesc(out.desc))
            throw std::runtime_error("exportNativeQuantisedMatrixDesc failed for zero IQ4_NL " + name);
        return out;
    }

    PreparedCUDAQuantMatrix prepareQuantMatrix(
        const char *format_label,
        int n,
        int k,
        uint32_t seed,
        DeviceId device,
        const std::string &name,
        bool force_pow2_iq2_d = false)
    {
        const auto &fmt = quantizedMoEVerifierFormat(format_label);
        PreparedCUDAQuantMatrix out;
        out.host_tensor = fmt.create({static_cast<size_t>(n), static_cast<size_t>(k)}, seed);
        if (force_pow2_iq2_d)
        {
            // Force IQ2_XXS / IQ2_S superblock `d` to exact power-of-2 FP16 (`0x3000` = 0.125f) so
            // `d * (2*nib+1) * 0.125f` is exact in both FP16 and FP32, isolating non-contracted
            // `device_fp32_contract` mul+add vs `fmaf` at 0-ULP against `GeneralCompat`.
            const bool is_xxs = (std::string(format_label) == "IQ2_XXS");
            const std::size_t blk_bytes = is_xxs ? 66u : 82u;
            const std::size_t num_sb = (static_cast<std::size_t>(n) * static_cast<std::size_t>(k)) / 256u;
            std::vector<uint8_t> raw(num_sb * blk_bytes);
            std::memcpy(raw.data(), out.host_tensor->raw_data(), raw.size());
            const uint16_t d_pow2 = 0x3000u; // 0.125f
            for (std::size_t sb = 0; sb < num_sb; ++sb)
                std::memcpy(raw.data() + sb * blk_bytes, &d_pow2, sizeof(d_pow2));
            const std::vector<size_t> shape{static_cast<size_t>(n), static_cast<size_t>(k)};
            if (is_xxs)
                out.host_tensor = std::make_unique<IQ2_XXSTensor>(shape, raw);
            else
                out.host_tensor = std::make_unique<IQ2_STensor>(shape, raw);
        }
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

    float halfBitsToFloat(std::uint16_t bits)
    {
        __half h{};
        std::memcpy(&h, &bits, sizeof(bits));
        return __half2float(h);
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

    pf::PrefillMatrixOperand makePrefillQuantOp(const DeviceNativeQuantisedMatrixDesc &desc)
    {
        pf::PrefillMatrixOperand op{};
        op.encoding = pf::WeightEncoding::NativeQuantised;
        op.quantised = desc;
        op.n = desc.n;
        op.k = desc.k;
        return op;
    }
} // namespace

TEST(Test__CUDARetainedHCFFNRouterAndCodebookReplay, VerifierX32xW16RouterParityAndSubFP16TopKDiscrimination)
{
    const int ordinal = selectVisibleCUDA0();
    const DeviceId device = DeviceId::cuda(ordinal);
    ScopedCUDAStream s;

    // Exact QFN router geometry (`H=2560, E=512, top_k=10, low_rank=320`) with compact expert dimensions.
    constexpr int kCap = 16;
    constexpr int kH = 2560;
    constexpr int kR = 320;
    constexpr int kE = 512;
    constexpr int kTopK = 10;
    constexpr int kFr = 64;
    constexpr int kFs = 64;

    // Zero HC Down/Up -> `hc_read_logits == 0`, `sigmoid(0) == 0.5`, so `hc_mixed_out` is an exact,
    // controlled FP32 function of `trunk_out` with sub-FP16-ULP signal preserved cleanly.
    auto hc_down = prepareZeroQ8Matrix(kR, 4 * kH, device, "t62.hc_down", 62001);
    auto hc_up   = prepareZeroQ8Matrix(4 * kH, kR, device, "t62.hc_up", 62002);
    auto sh_g    = prepareQuantMatrix("Q8_0", kFs, kH, 62003, device, "t62.sh_g");
    auto sh_u    = prepareQuantMatrix("Q8_0", kFs, kH, 62004, device, "t62.sh_u");
    auto sh_d    = prepareQuantMatrix("Q8_0", kH, kFs, 62005, device, "t62.sh_d");
    auto rt_g0   = prepareQuantMatrix("Q8_0", kFr, kH, 62006, device, "t62.rt_g0");
    auto rt_u0   = prepareQuantMatrix("Q8_0", kFr, kH, 62007, device, "t62.rt_u0");
    auto rt_d0   = prepareQuantMatrix("Q8_0", kH, kFr, 62008, device, "t62.rt_d0");
    auto rt_g1   = prepareQuantMatrix("Q8_0", kFr, kH, 62009, device, "t62.rt_g1");
    auto rt_u1   = prepareQuantMatrix("Q8_0", kFr, kH, 62010, device, "t62.rt_u1");
    auto rt_d1   = prepareQuantMatrix("Q8_0", kH, kFr, 62011, device, "t62.rt_d1");

    std::vector<DeviceNativeQuantisedMatrixDesc> h_g_descs(kE), h_u_descs(kE), h_d_descs(kE);
    for (int e = 0; e < kE; ++e)
    {
        const bool odd = (e & 1) != 0;
        h_g_descs[e] = odd ? rt_g1.desc : rt_g0.desc;
        h_u_descs[e] = odd ? rt_u1.desc : rt_u0.desc;
        h_d_descs[e] = odd ? rt_d1.desc : rt_d0.desc;
    }
    DeviceArray<DeviceNativeQuantisedMatrixDesc> d_g_descs(kE), d_u_descs(kE), d_d_descs(kE);
    d_g_descs.upload(h_g_descs, s.stream);
    d_u_descs.upload(h_u_descs, s.stream);
    d_d_descs.upload(h_d_descs, s.stream);

    // Build FP16 router weights [E, H] and FP32 trunk [kCap, 4*H] so each row's `hc_mixed_out` has:
    //  - ch 0..2559: base magnitude ~1.0f + sub-FP16-ULP signal `delta = +2^-13` on channels 0..255
    //    (half of FP16 ULP at 1.0 = 2^-11, so `__float2half_rn(1.0f + 2^-13) == 1.0f` erases delta!).
    //  - Experts 0..8: strong positive logits (slots 0..8).
    //  - Expert 9 (X32 winner): weight +1.0 on ch 0..255 and base offset so X32 logit > Expert 10,
    //    while X16 logit < Expert 10!
    std::vector<float> h_trunk(static_cast<std::size_t>(kCap) * 4 * kH, 0.0f);
    std::vector<float> h_gain(4 * kH, 1.0f);
    std::vector<float> h_sh_gate(kH, 0.0f);
    std::vector<std::uint16_t> h_router_fp16(static_cast<std::size_t>(kE) * kH, floatToHalfBits(0.0f));

    // Experts 0..8: guaranteed top-9 via channel 512..520.
    for (int e = 0; e < 9; ++e)
        h_router_fp16[static_cast<std::size_t>(e) * kH + (512 + e)] = floatToHalfBits(8.0f - 0.1f * e);

    // Expert 9 (true X32 slot-10 winner) vs Expert 10 (wrong X16 winner):
    // For `x[c] = 1.0f + 2^-13` (`c in 0..255`):
    //   sum_{c=0..255} x_fp32[c] = 256.0 + 256 * 2^-13 = 256.03125
    //   sum_{c=0..255} x_fp16[c] = 256.0 (delta completely erased by FP16 rounding!)
    // Using weight `1/64` (`0.015625f`, exact FP16) on ch 0..255:
    //   Expert 9 dot on ch 0..255: X32 = 4.00048828125, X16 = 4.0000000
    //   Expert 10 uses weight `4.000244140625` via `w[256]=4.0` + `w[257]=0.000244140625` (exact FP16 `2^-12`):
    //   So X32: Expert 9 (4.000488) > Expert 10 (4.000244) -> Expert 9 wins!
    //   And X16: Expert 9 (4.000000) < Expert 10 (4.000244) -> Expert 10 would wrongly win!
    for (int c = 0; c < 256; ++c)
        h_router_fp16[static_cast<std::size_t>(9) * kH + c] = floatToHalfBits(0.015625f);
    h_router_fp16[static_cast<std::size_t>(10) * kH + 256] = floatToHalfBits(4.0f);
    h_router_fp16[static_cast<std::size_t>(10) * kH + 257] = floatToHalfBits(0.000244140625f); // 2^-12 exact FP16

    // Construct trunk rows so after RMSNorm (`rms == 1.0`, `gain == 1.0`) and `0.25 * 4 * 0.5 = 0.5` HC Read,
    // `mixed_out[r][c] == 1.0f + delta(r, c)` on ch 0..257 (using exact normalized values scaled by 2.0 in trunk!).
    for (int r = 0; r < kCap; ++r)
    {
        // Slightly vary the sub-FP16 delta per row (`2^-13 * (1 + r/32)`, still strictly < 2^-12 = half FP16 ULP at 1.0!)
        // so every row has distinct FP32 bits that ALL collapse to identical `1.0f` under FP16 rounding.
        const float delta = 0.0001220703125f * (1.0f + 0.03125f * static_cast<float>(r)); // in [2^-13, 1.47*2^-13] < 2^-12
        const float target_sig = 1.0f + delta;
        // Branch RMSNorm divides by sqrt(mean(v^2) + eps). Set 4 branches identical with mean(v^2) == 4.0 -> inv_rms ~= 0.5,
        // then `mixed = 0.25 * 4 * 0.5 * (v * inv_rms) = 0.5 * (v * inv_rms)`. To get `mixed ~= 1.0 + delta` on ch 0..257:
        // set `v[0..257] = 2.0 * target_sig`, `v[512..520] = 2.0`, and balance `v[1024..2559]` so `mean(v^2) == 1.0` -> `inv_rms == 1.0`
        // wait: if `mean(v^2) == 1.0`, `v[0..257] = 2.0` contributes `258 * 4 / 2560 = 0.403`, leaving `0.597` across remaining channels!
        // Then `mixed = 0.5 * v` => `mixed[0..257] = target_sig`!
        double sum_sq = 0.0;
        std::vector<float> br(kH, 0.0f);
        for (int c = 0; c < 256; ++c)
        {
            br[c] = 2.0f * target_sig;
            sum_sq += static_cast<double>(br[c]) * br[c];
        }
        br[256] = 2.0f; sum_sq += 4.0;
        br[257] = 2.0f; sum_sq += 4.0;
        for (int c = 512; c < 521; ++c)
        {
            br[c] = 2.0f;
            sum_sq += 4.0;
        }
        const int pad_n = 1536; // channels 1024..2559
        const double target_total = static_cast<double>(kH) * (1.0 - 1e-6); // cancels hc_eps = 1e-6 so rms == 1.0!
        const float pad_v = static_cast<float>(std::sqrt(std::max(0.0, target_total - sum_sq) / pad_n));
        for (int c = 1024; c < kH; ++c)
            br[c] = pad_v;
        for (int b = 0; b < 4; ++b)
        {
            std::copy(br.begin(), br.end(),
                      h_trunk.begin() + (static_cast<std::size_t>(r) * 4 + b) * kH);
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
        inv.hc_down = makeVerifierProj(hc_down.desc, d_down.ptr, 16);
        inv.hc_activated_down_out = d_act_down.ptr;
        inv.hc_up_weights = hc_up.desc;
        inv.hc_read_logits_out = d_read_logits.ptr;
        inv.hc_mixed_out = d_mixed.ptr;
        inv.router_weights_alt.encoding = gv::WeightEncoding::FP16;
        inv.router_weights_alt.floating_weights = d_router.ptr;
        inv.router_weights_alt.n = kE;
        inv.router_weights_alt.k = kH;
        inv.routing_indices_out = d_r_idx.ptr;
        inv.routing_weights_out = d_r_wts.ptr;
        inv.shared_gate = makeVerifierProj(sh_g.desc, nullptr, 16);
        inv.shared_up   = makeVerifierProj(sh_u.desc, nullptr, 16);
        inv.shared_down = makeVerifierProj(sh_d.desc, d_sh_out.ptr, kFs / 32);
        inv.shared_gate_inp = d_sh_gate.ptr;
        inv.shared_output = d_sh_out.ptr;
        inv.direct_gate_descs = d_g_descs.ptr;
        inv.direct_up_descs = d_u_descs.ptr;
        inv.direct_down_descs = d_d_descs.ptr;
        inv.routed_gate_up_codebook_mask = (std::uint64_t{1} << 19);
        inv.routed_down_codebook_mask = (std::uint64_t{1} << 19);
        inv.routed_gate_up_k_partitions = 16;
        // Setting `routed_down_k_partitions != Fr/32` forces `GeneralCompat` (`verifierFloatRouterProjectionWarp`).
        inv.routed_down_k_partitions = force_compat ? 1 : (kFr / 32);
        inv.route_partials = d_partials.ptr;
        inv.routed_out = d_routed.ptr;
        inv.combined_out = d_combined.ptr;
        inv.scratch = d_scratch.ptr;
        inv.scratch_bytes = scratch_bytes;
        return inv;
    };

    // 1. Reference serial M=1 replay across all 16 rows (`m1FloatRouterWarp` with `WeightEncoding::FP16`).
    std::vector<float> ref_idx(static_cast<std::size_t>(kCap) * kTopK);
    std::vector<float> ref_wts(static_cast<std::size_t>(kCap) * kTopK);
    std::vector<float> ref_comb(static_cast<std::size_t>(kCap) * kH);
    std::vector<float> ref_mixed(static_cast<std::size_t>(kCap) * kH);
    {
        auto inv1 = makeInv(1, false);
        const auto adm1 = gv::prepareCUDAGroupedVerifierHCFFN(device, inv1, 1001u);
        ASSERT_NE(adm1.shard, gv::PrefillHCFFNCodebookShard::GeneralCompat);

        ScopedCUDAGraphExec g1;
        requireCUDA(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeRelaxed), "beginCapture M1");
        gv::launchCUDAGroupedVerifierHCFFN(adm1, s.stream, 1001u);
        requireCUDA(cudaStreamEndCapture(s.stream, &g1.graph), "endCapture M1");
        requireCUDA(cudaGraphInstantiate(&g1.exec, g1.graph, nullptr, nullptr, 0), "instantiate M1");

        const std::vector<std::int32_t> one = {1};
        d_live_rows.upload(one, s.stream);
        for (int r = 0; r < kCap; ++r)
        {
            std::vector<float> single_trunk(4 * kH);
            std::copy_n(h_trunk.begin() + static_cast<std::size_t>(r) * 4 * kH, 4 * kH, single_trunk.begin());
            requireCUDA(cudaMemcpyAsync(d_trunk.ptr, single_trunk.data(), single_trunk.size() * sizeof(float),
                                        cudaMemcpyHostToDevice, s.stream), "upload row trunk");
            d_combined.zero(s.stream);
            requireCUDA(cudaGraphLaunch(g1.exec, s.stream), "launch M1");
            const auto row_idx = d_r_idx.download(s.stream);
            const auto row_wts = d_r_wts.download(s.stream);
            const auto row_comb = d_combined.download(s.stream);
            const auto row_mix = d_mixed.download(s.stream);
            std::copy_n(row_idx.begin(), kTopK, ref_idx.begin() + static_cast<std::size_t>(r) * kTopK);
            std::copy_n(row_wts.begin(), kTopK, ref_wts.begin() + static_cast<std::size_t>(r) * kTopK);
            std::copy_n(row_comb.begin(), kH, ref_comb.begin() + static_cast<std::size_t>(r) * kH);
            std::copy_n(row_mix.begin(), kH, ref_mixed.begin() + static_cast<std::size_t>(r) * kH);

            // Prove sub-FP16-ULP discrimination: X32xW16 MUST pick expert 9 (slot 9), NOT expert 10!
            double dot9_x32 = 0.0, dot10_x32 = 0.0, dot9_x16 = 0.0, dot10_x16 = 0.0;
            for (int c = 0; c < kH; ++c)
            {
                const double x32 = static_cast<double>(row_mix[c]);
                const double x16 = static_cast<double>(halfBitsToFloat(floatToHalfBits(row_mix[c])));
                const double w9  = static_cast<double>(halfBitsToFloat(h_router_fp16[static_cast<std::size_t>(9) * kH + c]));
                const double w10 = static_cast<double>(halfBitsToFloat(h_router_fp16[static_cast<std::size_t>(10) * kH + c]));
                dot9_x32  += x32 * w9;
                dot10_x32 += x32 * w10;
                dot9_x16  += x16 * w9;
                dot10_x16 += x16 * w10;
            }
            ASSERT_GT(dot9_x32, dot10_x32) << "Test setup invariant: X32 must favor expert 9 at row " << r;
            ASSERT_LT(dot9_x16, dot10_x16) << "Test setup invariant: X16 truncation must flip to expert 10 at row " << r;
            EXPECT_EQ(static_cast<int>(row_idx[9]), 9)
                << "Row " << r << " picked expert " << row_idx[9] << " instead of X32 winner 9 (X16 truncation bug!)";
        }
    }

    // Restore full 16-row trunk and capture BOTH specialized (`M=3` compact fallback, `M=8` & `M=16` 4-col)
    // and `GeneralCompat` (`verifierFloatRouterProjectionWarp`) graphs, asserting 0-ULP byte identity vs M=1!
    d_trunk.upload(h_trunk, s.stream);
    for (const bool compat : {false, true})
    {
        auto inv = makeInv(kCap, compat);
        const std::uint64_t gen = compat ? 1003u : 1002u;
        const auto adm = gv::prepareCUDAGroupedVerifierHCFFN(device, inv, gen);
        if (compat)
            ASSERT_EQ(adm.shard, gv::PrefillHCFFNCodebookShard::GeneralCompat);
        else
            ASSERT_NE(adm.shard, gv::PrefillHCFFNCodebookShard::GeneralCompat);

        ScopedCUDAGraphExec g;
        requireCUDA(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeRelaxed), "beginCapture grouped");
        gv::launchCUDAGroupedVerifierHCFFN(adm, s.stream, gen);
        requireCUDA(cudaStreamEndCapture(s.stream, &g.graph), "endCapture grouped");
        requireCUDA(cudaGraphInstantiate(&g.exec, g.graph, nullptr, nullptr, 0), "instantiate grouped");

        // Replay sequence exercises large->small->large reset equivalence (`16 -> 3 -> 8 -> 16`).
        for (const int live : {16, 3, 8, 16})
        {
            const std::vector<std::int32_t> lv = {live};
            d_live_rows.upload(lv, s.stream);
            d_r_idx.zero(s.stream);
            d_r_wts.zero(s.stream);
            d_combined.zero(s.stream);
            requireCUDA(cudaGraphLaunch(g.exec, s.stream), "launch grouped");
            const auto got_idx = d_r_idx.download(s.stream);
            const auto got_wts = d_r_wts.download(s.stream);
            const auto got_comb = d_combined.download(s.stream);

            const std::size_t rk_bytes = static_cast<std::size_t>(live) * kTopK * sizeof(float);
            const std::size_t rh_bytes = static_cast<std::size_t>(live) * kH * sizeof(float);
            EXPECT_EQ(std::memcmp(got_idx.data(), ref_idx.data(), rk_bytes), 0)
                << "Router indices mismatch vs serial M=1 (compat=" << compat << ", live=" << live << ")";
            EXPECT_EQ(std::memcmp(got_wts.data(), ref_wts.data(), rk_bytes), 0)
                << "Router weights mismatch vs serial M=1 (compat=" << compat << ", live=" << live << ")";
            EXPECT_EQ(std::memcmp(got_comb.data(), ref_comb.data(), rh_bytes), 0)
                << "Combined output mismatch vs serial M=1 (compat=" << compat << ", live=" << live << ")";
        }
    }
}

TEST(Test__CUDARetainedHCFFNRouterAndCodebookReplay, PrefillQ20AndIQ2AndQ8ZeroContractionParity)
{
    const int ordinal = selectVisibleCUDA0();
    const DeviceId device = DeviceId::cuda(ordinal);
    ScopedCUDAStream s;

    // Exact QFN prefill dimensions exercising:
    //  - Shared Q8_0 BM32 (`M = 64 >= 32`, `Fs = 256`)
    //  - Hot routed expert (`cnt = 48 > 32`: `BM64BN64` Gate/Up + `Q2_0 FastBM64` Down)
    //  - Cold routed expert (`cnt = 16 <= 32`: `NoBpIQ15`/`NoBpIQ9B`/`BM32BN160` Gate/Up + `Q2_0 Grouped` Down)
    constexpr int kM = 64;
    constexpr int kH = 2560;
    constexpr int kR = 320;
    constexpr int kE = 32;
    constexpr int kTopK = 2;
    constexpr int kFr = 160;
    constexpr int kFs = 256;

    auto hc_down = prepareZeroQ8Matrix(kR, 4 * kH, device, "t62p.hc_down", 63001);
    auto hc_up   = prepareZeroQ8Matrix(4 * kH, kR, device, "t62p.hc_up", 63002);
    auto sh_g    = prepareQuantMatrix("Q8_0", kFs, kH, 63003, device, "t62p.sh_g");
    auto sh_u    = prepareQuantMatrix("Q8_0", kFs, kH, 63004, device, "t62p.sh_u");
    auto sh_d    = prepareQuantMatrix("Q8_0", kH, kFs, 63005, device, "t62p.sh_d");

    // Deterministic input trunk with clean non-trivial values across all 64 rows.
    std::vector<float> h_trunk(static_cast<std::size_t>(kM) * 4 * kH);
    for (int r = 0; r < kM; ++r)
    {
        for (int b = 0; b < 4; ++b)
        {
            for (int c = 0; c < kH; ++c)
            {
                const uint32_t h = static_cast<uint32_t>((r * 131 + b * 17 + c * 7) * 2654435761u);
                float v = (static_cast<int>(h & 0xFFu) - 128) * 0.0078125f;
                // Channels 0 and 1 drive crisp hot/cold expert routing without tie sensitivity.
                if (c == 0) v = (r < 48) ? 2.0f : -2.0f;
                if (c == 1) v = (r < 48) ? -2.0f : 2.0f;
                h_trunk[(static_cast<std::size_t>(r) * 4 + b) * kH + c] = v;
            }
        }
    }
    std::vector<float> h_gain(4 * kH, 1.0f);
    std::vector<float> h_sh_gate(kH, 0.0f); // sigmoid(0) == 0.5 identically across fast & compat
    // Exact power-of-2 FP16 router weights so `persistentF32x16TC` and `GeneralCompat` produce identical routes:
    //  - Rows 0..47  -> experts {0, 2} (cnt = 48 each -> hot BM64 path!)
    //  - Rows 48..63 -> experts {1, 3} (cnt = 16 each -> cold BM32/NoBp path!)
    std::vector<std::uint16_t> h_router(static_cast<std::size_t>(kE) * kH, floatToHalfBits(0.0f));
    h_router[static_cast<std::size_t>(0) * kH + 0] = floatToHalfBits(4.0f);
    h_router[static_cast<std::size_t>(2) * kH + 0] = floatToHalfBits(2.0f);
    h_router[static_cast<std::size_t>(1) * kH + 1] = floatToHalfBits(4.0f);
    h_router[static_cast<std::size_t>(3) * kH + 1] = floatToHalfBits(2.0f);

    DeviceArray<float> d_trunk(static_cast<std::size_t>(kM) * 4 * kH);
    DeviceArray<float> d_gain(4 * kH);
    DeviceArray<float> d_norm(static_cast<std::size_t>(kM) * 4 * kH);
    DeviceArray<float> d_raw_down(static_cast<std::size_t>(kM) * kR);
    DeviceArray<float> d_act_down(static_cast<std::size_t>(kM) * kR);
    DeviceArray<float> d_read_logits(static_cast<std::size_t>(kM) * 4 * kH);
    DeviceArray<float> d_mixed(static_cast<std::size_t>(kM) * kH);
    DeviceArray<std::uint16_t> d_router(static_cast<std::size_t>(kE) * kH);
    DeviceArray<float> d_r_idx(static_cast<std::size_t>(kM) * kTopK);
    DeviceArray<float> d_r_wts(static_cast<std::size_t>(kM) * kTopK);
    DeviceArray<float> d_sh_gate(kH);
    DeviceArray<float> d_sh_out(static_cast<std::size_t>(kM) * kH);
    DeviceArray<float> d_partials(static_cast<std::size_t>(kM) * kTopK * kH);
    DeviceArray<float> d_routed(static_cast<std::size_t>(kM) * kH);
    DeviceArray<float> d_combined(static_cast<std::size_t>(kM) * kH);
    DeviceArray<std::int32_t> d_live_rows(1);

    const std::size_t scratch_bytes = pf::retainedCUDAPrefillHCFFNScratchBytes(kM, kH, kR, kE, kTopK, kFr, kFs);
    DeviceArray<uint8_t> d_scratch(scratch_bytes);
    d_trunk.upload(h_trunk, s.stream);
    d_gain.upload(h_gain, s.stream);
    d_router.upload(h_router, s.stream);
    d_sh_gate.upload(h_sh_gate, s.stream);
    d_live_rows.upload(std::vector<std::int32_t>{kM}, s.stream);

    struct CodebookMixCase
    {
        const char *label;
        const char *gu_fmt;
        const char *dn_fmt;
        int gu_cb;
        int dn_cb;
        pf::PrefillHCFFNCodebookShard expected_shard;
        bool pow2_iq2_d;
    };
    const std::array<CodebookMixCase, 3> cases = {{
        {"UD-IQ1_S (IQ2_XXS + Q2_0 + Q8_0)", "IQ2_XXS", "Q2_0", 15, 26, pf::PrefillHCFFNCodebookShard::ShardIQ2, true},
        {"UD-IQ1_M (IQ2_S   + Q2_0 + Q8_0)", "IQ2_S",   "Q2_0", 13, 26, pf::PrefillHCFFNCodebookShard::ShardIQc, true},
        {"HomA2    (Q2_0    + Q2_0 + Q8_0)", "Q2_0",    "Q2_0", 26, 26, pf::PrefillHCFFNCodebookShard::ShardHomA2, false},
    }};

    std::uint64_t next_gen = 2001u;
    for (std::size_t ci = 0; ci < cases.size(); ++ci)
    {
        const auto &tc = cases[ci];
        SCOPED_TRACE(tc.label);
        const uint32_t base_seed = 64000u + static_cast<uint32_t>(ci) * 100u;

        // Prepare 4 distinct expert matrices (experts 0,1,2,3); replicate across remaining inactive slots.
        std::array<PreparedCUDAQuantMatrix, 4> g_mats, u_mats, d_mats;
        for (int e = 0; e < 4; ++e)
        {
            g_mats[e] = prepareQuantMatrix(tc.gu_fmt, kFr, kH, base_seed + e * 3 + 0, device,
                                           std::string("t62p.g.") + std::to_string(ci) + "." + std::to_string(e), tc.pow2_iq2_d);
            u_mats[e] = prepareQuantMatrix(tc.gu_fmt, kFr, kH, base_seed + e * 3 + 1, device,
                                           std::string("t62p.u.") + std::to_string(ci) + "." + std::to_string(e), tc.pow2_iq2_d);
            d_mats[e] = prepareQuantMatrix(tc.dn_fmt, kH, kFr, base_seed + e * 3 + 2, device,
                                           std::string("t62p.d.") + std::to_string(ci) + "." + std::to_string(e), false);
        }
        std::vector<DeviceNativeQuantisedMatrixDesc> h_gd(kE), h_ud(kE), h_dd(kE);
        for (int e = 0; e < kE; ++e)
        {
            h_gd[e] = g_mats[e & 3].desc;
            h_ud[e] = u_mats[e & 3].desc;
            h_dd[e] = d_mats[e & 3].desc;
        }
        DeviceArray<DeviceNativeQuantisedMatrixDesc> d_gd(kE), d_ud(kE), d_dd(kE);
        d_gd.upload(h_gd, s.stream);
        d_ud.upload(h_ud, s.stream);
        d_dd.upload(h_dd, s.stream);

        const bool all_coded = (g_mats[0].desc.metadata_layout & 0x80u) != 0u;
        auto makePrefillInv = [&](bool force_compat) -> pf::PrefillHCFFNInvocation {
            pf::PrefillHCFFNInvocation inv{};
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
            inv.shared_gate_inp = d_sh_gate.ptr;
            inv.shared_output = d_sh_out.ptr;
            inv.direct_gate_descs = d_gd.ptr;
            inv.direct_up_descs = d_ud.ptr;
            inv.direct_down_descs = d_dd.ptr;
            // Adding unreferenced codebook bit 19 selects GeneralCompat without altering any active descriptor.
            inv.routed_gate_up_codebook_mask = (std::uint64_t{1} << tc.gu_cb) | (force_compat ? (std::uint64_t{1} << 19) : 0u);
            inv.routed_down_codebook_mask = (std::uint64_t{1} << tc.dn_cb);
            inv.routed_gate_up_all_coded = all_coded;
            inv.route_partials = d_partials.ptr;
            inv.routed_out = d_routed.ptr;
            inv.combined_out = d_combined.ptr;
            inv.scratch = d_scratch.ptr;
            inv.scratch_bytes = scratch_bytes;
            return inv;
        };

        auto runCaptured = [&](bool force_compat,
                               std::vector<float> &mixed_out,
                               std::vector<float> &idx_out,
                               std::vector<float> &sh_out,
                               std::vector<float> &rt_out,
                               std::vector<float> &comb_out) {
            const std::uint64_t gen = next_gen++;
            const auto adm = pf::prepareCUDARetainedPrefillHCFFN(device, makePrefillInv(force_compat), gen);
            if (force_compat)
                ASSERT_EQ(adm.shard, pf::PrefillHCFFNCodebookShard::GeneralCompat);
            else
                ASSERT_EQ(adm.shard, tc.expected_shard);

            ScopedCUDAGraphExec g;
            requireCUDA(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeRelaxed), "beginCapture prefill");
            pf::launchCUDARetainedPrefillHCFFN(adm, s.stream, gen);
            requireCUDA(cudaStreamEndCapture(s.stream, &g.graph), "endCapture prefill");
            requireCUDA(cudaGraphInstantiate(&g.exec, g.graph, nullptr, nullptr, 0), "instantiate prefill");

            d_mixed.zero(s.stream);
            d_sh_out.zero(s.stream);
            d_routed.zero(s.stream);
            d_combined.zero(s.stream);
            requireCUDA(cudaGraphLaunch(g.exec, s.stream), "launch prefill #1");
            mixed_out = d_mixed.download(s.stream);
            idx_out   = d_r_idx.download(s.stream);
            sh_out    = d_sh_out.download(s.stream);
            rt_out    = d_routed.download(s.stream);
            comb_out  = d_combined.download(s.stream);

            // Second replay must be 0-ULP byte-identical (reset determinism proof).
            d_combined.zero(s.stream);
            requireCUDA(cudaGraphLaunch(g.exec, s.stream), "launch prefill #2");
            const auto comb2 = d_combined.download(s.stream);
            EXPECT_EQ(std::memcmp(comb_out.data(), comb2.data(), comb_out.size() * sizeof(float)), 0)
                << "Non-deterministic reset replay on " << tc.label;
        };

        std::vector<float> mix_fast, idx_fast, sh_fast, rt_fast, comb_fast;
        std::vector<float> mix_ref, idx_ref, sh_ref, rt_ref, comb_ref;
        runCaptured(false, mix_fast, idx_fast, sh_fast, rt_fast, comb_fast);
        runCaptured(true,  mix_ref,  idx_ref,  sh_ref,  rt_ref,  comb_ref);

        ASSERT_EQ(std::memcmp(mix_fast.data(), mix_ref.data(), mix_fast.size() * sizeof(float)), 0)
            << "Test setup invariant: hc_mixed_out must match bit-for-bit across fast & compat";
        ASSERT_EQ(std::memcmp(idx_fast.data(), idx_ref.data(), idx_fast.size() * sizeof(float)), 0)
            << "Test setup invariant: routing_indices must match bit-for-bit across fast & compat";

        // Verify outputs are genuinely non-trivial (not vacuously zero), then assert 0-ULP bit-exact parity
        // across Shared Q8_0 BM32 and Combined (`routed + sh_gate * shared`) vs GeneralCompat.
        // Note: specialized shards intentionally elide the unread internal `routed_out` DRAM store when
        // `combined_out != nullptr`; since `shared_output` is independently bit-exact, `combined_out`
        // proves 0-ULP routed-path equality as well. Under pre-fix `fmaf`, >60% of outputs fail this check.
        double sh_l2 = 0.0, comb_l2 = 0.0;
        for (std::size_t i = 0; i < comb_fast.size(); ++i)
        {
            ASSERT_TRUE(std::isfinite(sh_fast[i]) && std::isfinite(comb_fast[i]));
            sh_l2 += static_cast<double>(sh_fast[i]) * sh_fast[i];
            comb_l2 += static_cast<double>(comb_fast[i]) * comb_fast[i];
        }
        ASSERT_GT(sh_l2, 1e-3) << "Non-vacuity guard: shared_output must be non-zero on " << tc.label;
        ASSERT_GT(comb_l2, 1e-3) << "Non-vacuity guard: combined_out must be non-zero on " << tc.label;

        EXPECT_EQ(std::memcmp(sh_fast.data(), sh_ref.data(), sh_fast.size() * sizeof(float)), 0)
            << "Shared Q8_0 BM32 output diverged from GeneralCompat non-contracted mul+add contract on " << tc.label;
        EXPECT_EQ(std::memcmp(comb_fast.data(), comb_ref.data(), comb_fast.size() * sizeof(float)), 0)
            << "Combined output diverged from GeneralCompat non-contracted mul+add contract on " << tc.label;
    }
}

TEST(Test__CUDARetainedHCFFNRouterAndCodebookReplay, VerifierAllHFCodebookFastPathsZeroUlpReplay)
{
    const int ordinal = selectVisibleCUDA0();
    const DeviceId device = DeviceId::cuda(ordinal);
    ScopedCUDAStream s;

    // Exact production QFN geometry (`H=2560, R=320, E=512, top_k=10, Fr=160, Fs=256`) covering all 4
    // newly closed internal CUDA HCFFN fast-path gaps across M=1, M=3, M=8 (f7), and M=16 (f15):
    //   - Gap #1: ShardQ6 Down CB=19 (Q8_0) for UD-Q6_K_XL (47L) & UD-Q5_K_XL (1L)
    //   - Gap #2: ShardIQd M=1 admission + IQ2_S(13)/IQ3_XXS(12)/IQ4_NL(4) GU + Q5_0(6)/Q2_0(26)/IQ4_NL(4) Down
    //             for UD-Q2_K_XL (7L), UD-IQ2_XS (1L), UD-Q3_K_XL (1L), plus safe non-M1 fallback for IQ4_NL HC
    //   - Gap #3: ShardIQa/ShardIQb Down CB=6 (Q5_0) for UD-IQ4_XS (33L) & UD-Q3_K_XL (19L)
    //   - Gap #4: ShardIQ2/ShardIQc M=1 Down CB=4 (IQ4_NL) for UD-IQ2_XS/IQ3_XXS/Q2_K_XL/Q2_0/IQ1_M
    constexpr int kCap = 16;
    constexpr int kH = 2560;
    constexpr int kR = 320;
    constexpr int kE = 512;
    constexpr int kTopK = 10;
    constexpr int kFr = 160;
    constexpr int kFs = 256;

    auto hc_down_q8  = prepareQuantMatrix("Q8_0",   kR,     4 * kH, 65001, device, "udfp.hc_down_q8");
    auto hc_up_q8    = prepareQuantMatrix("Q8_0",   4 * kH, kR,     65002, device, "udfp.hc_up_q8");
    auto hc_down_iq4 = prepareQuantMatrix("IQ4_NL", kR,     4 * kH, 65003, device, "udfp.hc_down_iq4");
    auto hc_up_iq4   = prepareQuantMatrix("IQ4_NL", 4 * kH, kR,     65004, device, "udfp.hc_up_iq4");
    auto sh_g_q8     = prepareQuantMatrix("Q8_0",   kFs,    kH,     65005, device, "udfp.sh_g_q8");
    auto sh_u_q8     = prepareQuantMatrix("Q8_0",   kFs,    kH,     65006, device, "udfp.sh_u_q8");
    auto sh_g_q6     = prepareQuantMatrix("Q6_K",   kFs,    kH,     65007, device, "udfp.sh_g_q6");
    auto sh_u_q6     = prepareQuantMatrix("Q6_K",   kFs,    kH,     65008, device, "udfp.sh_u_q6");
    auto sh_d_q8     = prepareQuantMatrix("Q8_0",   kH,     kFs,    65009, device, "udfp.sh_d_q8");

    // Deterministic non-trivial trunk across 16 rows + structured FP16 router weights creating a mix of:
    //   - Hot experts (r_cnt = 10..16 >= 5: exercises IMMA/TMMA gathered GU & IMMA Q2_0 Down)
    //   - Medium experts (r_cnt = 2..4: exercises DP4A pipelined IQ2_S & Q2_0 r_cnt>=2 IMMA)
    //   - Cold experts (r_cnt = 1: exercises r_cnt=1 fast paths alongside multi-row experts)
    std::vector<float> h_trunk(static_cast<std::size_t>(kCap) * 4 * kH);
    for (int r = 0; r < kCap; ++r)
    {
        for (int b = 0; b < 4; ++b)
        {
            for (int c = 0; c < kH; ++c)
            {
                const uint32_t h = static_cast<uint32_t>((r * 257 + b * 31 + c * 13 + 7) * 2654435761u);
                float v = (static_cast<int>(h & 0xFFu) - 128) * 0.0078125f;
                // Distinct row-group markers on channels 0..3 for controlled expert hit-count distribution.
                if (c == 0) v = 2.0f;
                if (c == 1) v = (r < 10) ? 2.0f : -2.0f;
                if (c == 2) v = (r >= 10 && r < 14) ? 2.0f : -2.0f;
                if (c == 3) v = (r == 15) ? 2.0f : -2.0f;
                h_trunk[(static_cast<std::size_t>(r) * 4 + b) * kH + c] = v;
            }
        }
    }
    std::vector<float> h_gain(4 * kH, 1.0f);
    std::vector<float> h_sh_gate(kH, 0.015625f);
    std::vector<std::uint16_t> h_router_fp16(static_cast<std::size_t>(kE) * kH, floatToHalfBits(0.0f));
    for (int e = 0; e < 6; ++e)
        h_router_fp16[static_cast<std::size_t>(e) * kH + 0] = floatToHalfBits(6.0f - 0.25f * static_cast<float>(e));
    for (int e = 6; e < 10; ++e)
        h_router_fp16[static_cast<std::size_t>(e) * kH + 1] = floatToHalfBits(5.0f - 0.25f * static_cast<float>(e - 6));
    for (int e = 10; e < 14; ++e)
        h_router_fp16[static_cast<std::size_t>(e) * kH + 2] = floatToHalfBits(5.0f - 0.25f * static_cast<float>(e - 10));
    for (int e = 14; e < 18; ++e)
        h_router_fp16[static_cast<std::size_t>(e) * kH + 3] = floatToHalfBits(5.5f - 0.25f * static_cast<float>(e - 14));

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
    d_gain.upload(h_gain, s.stream);
    d_router.upload(h_router_fp16, s.stream);
    d_sh_gate.upload(h_sh_gate, s.stream);

    struct VerifierFastPathCase
    {
        const char *label;
        const char *gu_fmt;
        const char *dn_fmt;
        int gu_cb;
        int dn_cb;
        bool sh_gu_q6;
        bool hc_iq4;
        gv::PrefillHCFFNCodebookShard expected_shard;
        bool expect_m1_kernel;
    };
    const std::array<VerifierFastPathCase, 9> cases = {{
        {"Gap1_ShardQ6_Q6K_Q8_0",      "Q6_K",    "Q8_0",   8,  19, false, false, gv::PrefillHCFFNCodebookShard::ShardQ6,  true},
        {"Gap2_ShardIQd_IQ2S_Q5_0",    "IQ2_S",   "Q5_0",   13, 6,  false, false, gv::PrefillHCFFNCodebookShard::ShardIQd, true},
        {"Gap2_ShardIQd_IQ3XXS_Q2_0",  "IQ3_XXS", "Q2_0",   12, 26, false, false, gv::PrefillHCFFNCodebookShard::ShardIQd, true},
        {"Gap2_ShardIQd_IQ4NL_Q8HC",   "IQ4_NL",  "IQ4_NL", 4,  4,  false, false, gv::PrefillHCFFNCodebookShard::ShardIQd, true},
        {"Gap2_ShardIQd_IQ4NL_IQ4HC",  "IQ4_NL",  "IQ4_NL", 4,  4,  false, true,  gv::PrefillHCFFNCodebookShard::ShardIQd, true},
        {"Gap3_ShardIQa_IQ3XXS_Q5_0",  "IQ3_XXS", "Q5_0",   12, 6,  true,  false, gv::PrefillHCFFNCodebookShard::ShardIQa, true},
        {"Gap3_ShardIQb_IQ4XS_Q5_0",   "IQ4_XS",  "Q5_0",   24, 6,  true,  false, gv::PrefillHCFFNCodebookShard::ShardIQb, true},
        {"Gap4_ShardIQ2_IQ2XXS_IQ4NL", "IQ2_XXS", "IQ4_NL", 15, 4,  false, false, gv::PrefillHCFFNCodebookShard::ShardIQ2, true},
        {"Gap4_ShardIQc_IQ2S_IQ4NL",   "IQ2_S",   "IQ4_NL", 13, 4,  false, false, gv::PrefillHCFFNCodebookShard::ShardIQc, true},
    }};

    std::uint64_t next_gen = 3001u;
    for (std::size_t ci = 0; ci < cases.size(); ++ci)
    {
        const auto &tc = cases[ci];
        SCOPED_TRACE(tc.label);
        const uint32_t base_seed = 66000u + static_cast<uint32_t>(ci) * 100u;

        // Prepare 4 distinct expert matrices and tile across all 512 slots so every routed expert has valid weights.
        std::array<PreparedCUDAQuantMatrix, 4> g_mats, u_mats, d_mats;
        for (int e = 0; e < 4; ++e)
        {
            g_mats[e] = prepareQuantMatrix(tc.gu_fmt, kFr, kH, base_seed + e * 3 + 0, device,
                                           std::string("udfp.g.") + std::to_string(ci) + "." + std::to_string(e));
            u_mats[e] = prepareQuantMatrix(tc.gu_fmt, kFr, kH, base_seed + e * 3 + 1, device,
                                           std::string("udfp.u.") + std::to_string(ci) + "." + std::to_string(e));
            d_mats[e] = prepareQuantMatrix(tc.dn_fmt, kH, kFr, base_seed + e * 3 + 2, device,
                                           std::string("udfp.d.") + std::to_string(ci) + "." + std::to_string(e));
        }
        std::vector<DeviceNativeQuantisedMatrixDesc> h_gd(kE), h_ud(kE), h_dd(kE);
        for (int e = 0; e < kE; ++e)
        {
            h_gd[e] = g_mats[e & 3].desc;
            h_ud[e] = u_mats[e & 3].desc;
            h_dd[e] = d_mats[e & 3].desc;
        }
        DeviceArray<DeviceNativeQuantisedMatrixDesc> d_gd(kE), d_ud(kE), d_dd(kE);
        d_gd.upload(h_gd, s.stream);
        d_ud.upload(h_ud, s.stream);
        d_dd.upload(h_dd, s.stream);

        const auto &hc_dn = tc.hc_iq4 ? hc_down_iq4 : hc_down_q8;
        const auto &hc_up = tc.hc_iq4 ? hc_up_iq4   : hc_up_q8;
        const auto &sh_g  = tc.sh_gu_q6 ? sh_g_q6 : sh_g_q8;
        const auto &sh_u  = tc.sh_gu_q6 ? sh_u_q6 : sh_u_q8;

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
            inv.hc_down = makeVerifierProj(hc_dn.desc, d_down.ptr, 16);
            inv.hc_activated_down_out = d_act_down.ptr;
            inv.hc_up_weights = hc_up.desc;
            inv.hc_read_logits_out = d_read_logits.ptr;
            inv.hc_mixed_out = d_mixed.ptr;
            inv.router_weights_alt.encoding = gv::WeightEncoding::FP16;
            inv.router_weights_alt.floating_weights = d_router.ptr;
            inv.router_weights_alt.n = kE;
            inv.router_weights_alt.k = kH;
            inv.routing_indices_out = d_r_idx.ptr;
            inv.routing_weights_out = d_r_wts.ptr;
            inv.shared_gate = makeVerifierProj(sh_g.desc, nullptr, 16);
            inv.shared_up   = makeVerifierProj(sh_u.desc, nullptr, 16);
            inv.shared_down = makeVerifierProj(sh_d_q8.desc, d_sh_out.ptr, kFs / 32);
            inv.shared_gate_inp = d_sh_gate.ptr;
            inv.shared_output = d_sh_out.ptr;
            inv.direct_gate_descs = d_gd.ptr;
            inv.direct_up_descs = d_ud.ptr;
            inv.direct_down_descs = d_dd.ptr;
            // Adding unreferenced codebook bit 0 (Q4_0) forces GeneralCompat while keeping bps=1 & descriptors identical.
            inv.routed_gate_up_codebook_mask = (std::uint64_t{1} << tc.gu_cb) | (force_compat ? std::uint64_t{1} : 0u);
            inv.routed_down_codebook_mask = (std::uint64_t{1} << tc.dn_cb);
            inv.routed_gate_up_k_partitions = 16;
            inv.routed_down_k_partitions = kFr / 32;
            inv.route_partials = d_partials.ptr;
            inv.routed_out = d_routed.ptr;
            inv.combined_out = d_combined.ptr;
            inv.scratch = d_scratch.ptr;
            inv.scratch_bytes = scratch_bytes;
            return inv;
        };

        // 1. Capture & run specialized M=1 serial replay across all 16 rows.
        std::vector<float> m1_comb(static_cast<std::size_t>(kCap) * kH);
        std::vector<float> m1_routed(static_cast<std::size_t>(kCap) * kH);
        std::vector<float> m1_shared(static_cast<std::size_t>(kCap) * kH);
        {
            const std::uint64_t gen1 = next_gen++;
            const auto adm1 = gv::prepareCUDAGroupedVerifierHCFFN(device, makeInv(1, false), gen1);
            ASSERT_EQ(adm1.shard, tc.expected_shard);
            ASSERT_NE(adm1.shard, gv::PrefillHCFFNCodebookShard::GeneralCompat);
            ASSERT_EQ(adm1.uses_m1_kernel, tc.expect_m1_kernel);

            ScopedCUDAGraphExec g1;
            requireCUDA(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeRelaxed), "beginCapture M1 fastpath");
            gv::launchCUDAGroupedVerifierHCFFN(adm1, s.stream, gen1);
            requireCUDA(cudaStreamEndCapture(s.stream, &g1.graph), "endCapture M1 fastpath");
            requireCUDA(cudaGraphInstantiate(&g1.exec, g1.graph, nullptr, nullptr, 0), "instantiate M1 fastpath");

            d_live_rows.upload(std::vector<std::int32_t>{1}, s.stream);
            for (int r = 0; r < kCap; ++r)
            {
                requireCUDA(cudaMemcpyAsync(
                    d_trunk.ptr,
                    h_trunk.data() + static_cast<std::size_t>(r) * 4 * kH,
                    static_cast<std::size_t>(4 * kH) * sizeof(float),
                    cudaMemcpyHostToDevice, s.stream), "upload M1 row trunk");
                d_sh_out.zero(s.stream);
                d_routed.zero(s.stream);
                d_combined.zero(s.stream);
                requireCUDA(cudaGraphLaunch(g1.exec, s.stream), "launch M1 fastpath");
                const auto row_sh   = d_sh_out.download(s.stream);
                const auto row_rt   = d_routed.download(s.stream);
                const auto row_comb = d_combined.download(s.stream);
                std::copy_n(row_sh.begin(),   kH, m1_shared.begin() + static_cast<std::size_t>(r) * kH);
                std::copy_n(row_rt.begin(),   kH, m1_routed.begin() + static_cast<std::size_t>(r) * kH);
                std::copy_n(row_comb.begin(), kH, m1_comb.begin()   + static_cast<std::size_t>(r) * kH);
            }
        }

        // Non-vacuity guard: outputs must be finite and materially non-zero.
        double rt_l2 = 0.0, comb_l2 = 0.0;
        for (std::size_t i = 0; i < m1_comb.size(); ++i)
        {
            ASSERT_TRUE(std::isfinite(m1_shared[i]) && std::isfinite(m1_routed[i]) && std::isfinite(m1_comb[i]))
                << "Non-finite output on " << tc.label << " at idx " << i;
            rt_l2   += static_cast<double>(m1_routed[i]) * m1_routed[i];
            comb_l2 += static_cast<double>(m1_comb[i]) * m1_comb[i];
        }
        ASSERT_GT(rt_l2, 1e-3) << "Non-vacuity guard: routed_out must be non-zero on " << tc.label;
        ASSERT_GT(comb_l2, 1e-3) << "Non-vacuity guard: combined_out must be non-zero on " << tc.label;

        // 2. Capture & replay BOTH specialized grouped verifier (`M = 16 -> 8 (f7) -> 3 -> 1 -> 16`)
        //    and GeneralCompat oracle (`M = 16`), asserting strict 0-ULP bit-for-bit equality!
        d_trunk.upload(h_trunk, s.stream);
        for (const bool compat : {false, true})
        {
            const std::uint64_t gen = next_gen++;
            const auto adm = gv::prepareCUDAGroupedVerifierHCFFN(device, makeInv(kCap, compat), gen);
            if (compat)
            {
                ASSERT_EQ(adm.shard, gv::PrefillHCFFNCodebookShard::GeneralCompat);
                ASSERT_FALSE(adm.uses_m1_kernel);
            }
            else
            {
                ASSERT_EQ(adm.shard, tc.expected_shard);
                ASSERT_FALSE(adm.uses_m1_kernel);
            }

            ScopedCUDAGraphExec g;
            requireCUDA(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeRelaxed), "beginCapture grouped fastpath");
            gv::launchCUDAGroupedVerifierHCFFN(adm, s.stream, gen);
            requireCUDA(cudaStreamEndCapture(s.stream, &g.graph), "endCapture grouped fastpath");
            requireCUDA(cudaGraphInstantiate(&g.exec, g.graph, nullptr, nullptr, 0), "instantiate grouped fastpath");

            const std::vector<int> replay_rows = compat ? std::vector<int>{16} : std::vector<int>{16, 8, 3, 1, 16};
            std::vector<float> first_m16_comb;
            for (std::size_t ri = 0; ri < replay_rows.size(); ++ri)
            {
                const int live = replay_rows[ri];
                d_live_rows.upload(std::vector<std::int32_t>{live}, s.stream);
                d_sh_out.zero(s.stream);
                d_routed.zero(s.stream);
                d_combined.zero(s.stream);
                requireCUDA(cudaGraphLaunch(g.exec, s.stream), "launch grouped fastpath");
                const auto got_sh   = d_sh_out.download(s.stream);
                const auto got_rt   = d_routed.download(s.stream);
                const auto got_comb = d_combined.download(s.stream);

                const std::size_t rh_bytes = static_cast<std::size_t>(live) * kH * sizeof(float);
                EXPECT_EQ(std::memcmp(got_sh.data(), m1_shared.data(), rh_bytes), 0)
                    << "shared_output 0-ULP mismatch vs serial M=1 on " << tc.label
                    << " (compat=" << compat << ", live=" << live << ")";
                EXPECT_EQ(std::memcmp(got_rt.data(), m1_routed.data(), rh_bytes), 0)
                    << "routed_out 0-ULP mismatch vs serial M=1 on " << tc.label
                    << " (compat=" << compat << ", live=" << live << ")";
                EXPECT_EQ(std::memcmp(got_comb.data(), m1_comb.data(), rh_bytes), 0)
                    << "combined_out 0-ULP mismatch vs serial M=1 on " << tc.label
                    << " (compat=" << compat << ", live=" << live << ")";

                if (!compat && ri == 0)
                    first_m16_comb = got_comb;
                else if (!compat && ri + 1 == replay_rows.size())
                    EXPECT_EQ(std::memcmp(got_comb.data(), first_m16_comb.data(), rh_bytes), 0)
                        << "Non-deterministic reset replay on " << tc.label;
            }
        }
    }
}

TEST(Test__CUDARetainedHCFFNRouterAndCodebookReplay, PrefillWorkStealingMultiTileZeroUlpStressReplay)
{
    const int ordinal = selectVisibleCUDA0();
    const DeviceId device = DeviceId::cuda(ordinal);
    ScopedCUDAStream s;

    // Stress multi-iteration Phase 6 / Phase 8 work-stealing (hundreds of tiles across 80 CTAs),
    // hot experts with cnt > 64 (multiple M-tiles tm=0,1), partial non-multiple-of-32 tail M=95,
    // and sparse TieredOverlay-style direct_local_mask on ShardIQa / ShardIQc / ShardIQd<0> / ShardIQd<1>.
    constexpr int kM = 192;
    constexpr int kH = 2560;
    constexpr int kR = 320;
    constexpr int kE = 64;
    constexpr int kTopK = 6;
    constexpr int kFr = 160;
    constexpr int kFs = 128; // TP=2 shared_intermediate width

    auto hc_down     = prepareZeroQ8Matrix(kR, 4 * kH, device, "ws.hc_down", 81001);
    auto hc_up       = prepareZeroQ8Matrix(4 * kH, kR, device, "ws.hc_up", 81002);
    auto hc_down_iq4 = prepareZeroIQ4NLMatrix(kR, 4 * kH, device, "ws.hc_down_iq4", 81011);
    auto hc_up_iq4   = prepareZeroIQ4NLMatrix(4 * kH, kR, device, "ws.hc_up_iq4", 81012);
    auto sh_g_q8 = prepareQuantMatrix("Q8_0", kFs, kH, 81004, device, "ws.sh_g_q8");
    auto sh_u_q8 = prepareQuantMatrix("Q8_0", kFs, kH, 81005, device, "ws.sh_u_q8");
    auto sh_d_q8 = prepareQuantMatrix("Q8_0", kH, kFs, 81006, device, "ws.sh_d_q8");
    auto sh_g_q6 = prepareQuantMatrix("Q6_K", kFs, kH, 81007, device, "ws.sh_g_q6");
    auto sh_u_q6 = prepareQuantMatrix("Q6_K", kFs, kH, 81008, device, "ws.sh_u_q6");

    std::vector<float> h_trunk(static_cast<std::size_t>(kM) * 4 * kH);
    for (int r = 0; r < kM; ++r)
    {
        for (int b = 0; b < 4; ++b)
        {
            for (int c = 0; c < kH; ++c)
            {
                const uint32_t h = static_cast<uint32_t>((r * 193 + b * 29 + c * 13 + 7) * 2654435761u);
                float v = (static_cast<int>(h & 0xFFu) - 128) * 0.0078125f;
                // Spread routing across many active experts while giving experts 0, 2 hot cnt = 96 (> 64!)
                if (c < 16)
                    v = (c == (r & 15)) ? 3.0f : -0.25f;
                if (c == 16)
                    v = (r < 96) ? 4.0f : -4.0f;
                h_trunk[(static_cast<std::size_t>(r) * 4 + b) * kH + c] = v;
            }
        }
    }
    std::vector<float> h_gain(4 * kH, 1.0f);
    std::vector<float> h_sh_gate(kH, 0.0f);
    // Use a Q8_0 NativeQuantised router so specialized shards and GeneralCompat run the exact same
    // integer IMMA router contraction (0-ULP identical r_idx & r_wts), isolating Phase 5a-scatter,
    // Phase 6/8 multi-tile work-stealing (cnt=96 > 64), and Phase 9 fold to strict 0-ULP memcmp!
    PreparedCUDAQuantMatrix router_q8;
    {
        const std::size_t bpr = static_cast<std::size_t>(kH) / Q8_0Block::BLOCK_SIZE;
        std::vector<uint8_t> raw(static_cast<std::size_t>(kE) * bpr * sizeof(Q8_0Block), 0u);
        auto *blks = reinterpret_cast<Q8_0Block *>(raw.data());
        for (int e = 0; e < kE; ++e)
        {
            Q8_0Block &b = blks[static_cast<std::size_t>(e) * bpr + 0u];
            b.d = floatToHalfBits(0.125f);
            b.qs[e & 15] = static_cast<int8_t>(20 + (e >> 4) * 8);
            if (e == 0 || e == 2)
                b.qs[16] = static_cast<int8_t>(e == 0 ? 64 : 48);
        }
        router_q8.host_tensor = std::make_unique<Q8_0Tensor>(
            std::vector<size_t>{static_cast<size_t>(kE), static_cast<size_t>(kH)}, raw);
        router_q8.prepared = makeGpuPreparedGemm(
            router_q8.host_tensor.get(), device, "ws.router_q8", ModelContextId{81020u},
            GPUPreparedWeightPoolLayout::SourceNative);
        if (!router_q8.prepared.kernel || !router_q8.prepared.kernel->exportNativeQuantisedMatrixDesc(router_q8.desc))
            throw std::runtime_error("exportNativeQuantisedMatrixDesc failed for ws.router_q8");
    }
    // Sparse TieredOverlay-like local mask (3/4 of experts local, including hot experts 0 & 2)
    std::vector<std::uint8_t> h_local_mask(kE, 1u);
    for (int e = 0; e < kE; ++e)
        if ((e & 3) == 3) h_local_mask[e] = 0u;

    DeviceArray<float> d_trunk(static_cast<std::size_t>(kM) * 4 * kH);
    DeviceArray<float> d_gain(4 * kH);
    DeviceArray<float> d_norm(static_cast<std::size_t>(kM) * 4 * kH);
    DeviceArray<float> d_raw_down(static_cast<std::size_t>(kM) * kR);
    DeviceArray<float> d_act_down(static_cast<std::size_t>(kM) * kR);
    DeviceArray<float> d_read_logits(static_cast<std::size_t>(kM) * 4 * kH);
    DeviceArray<float> d_mixed(static_cast<std::size_t>(kM) * kH);
    DeviceArray<float> d_r_idx(static_cast<std::size_t>(kM) * kTopK);
    DeviceArray<float> d_r_wts(static_cast<std::size_t>(kM) * kTopK);
    DeviceArray<float> d_sh_gate(kH);
    DeviceArray<float> d_sh_out(static_cast<std::size_t>(kM) * kH);
    DeviceArray<float> d_partials(static_cast<std::size_t>(kM) * kTopK * kH);
    DeviceArray<float> d_routed(static_cast<std::size_t>(kM) * kH);
    DeviceArray<float> d_combined(static_cast<std::size_t>(kM) * kH);
    DeviceArray<std::uint8_t> d_local_mask(kE);
    DeviceArray<std::int32_t> d_live_rows(1);

    const std::size_t scratch_bytes = pf::retainedCUDAPrefillHCFFNScratchBytes(kM, kH, kR, kE, kTopK, kFr, kFs);
    DeviceArray<uint8_t> d_scratch(scratch_bytes);
    d_trunk.upload(h_trunk, s.stream);
    d_gain.upload(h_gain, s.stream);
    d_sh_gate.upload(h_sh_gate, s.stream);
    d_local_mask.upload(h_local_mask, s.stream);

    struct StressCase
    {
        const char *label;
        const char *gu_fmt;
        const char *dn_fmt;
        int gu_cb;
        int dn_cb;
        bool sh_gu_q6;
        bool hc_iq4;
        bool pow2_iq2;
        pf::PrefillHCFFNCodebookShard expected_shard;
    };
    const std::array<StressCase, 4> cases = {{
        {"Stress_ShardIQa_IQ3XXS_IQ4NL_ShQ6", "IQ3_XXS", "IQ4_NL", 12, 4,  true,  false, false, pf::PrefillHCFFNCodebookShard::ShardIQa},
        {"Stress_ShardIQc_IQ2S_IQ4NL_ShQ6",   "IQ2_S",   "IQ4_NL", 13, 4,  true,  false, true,  pf::PrefillHCFFNCodebookShard::ShardIQc},
        {"Stress_ShardIQd0_IQ4NL_IQ4NL",      "IQ4_NL",  "IQ4_NL", 4,  4,  false, true,  false, pf::PrefillHCFFNCodebookShard::ShardIQd},
        {"Stress_ShardIQd1_IQ3XXS_Q2_0",      "IQ3_XXS", "Q2_0",   12, 26, false, false, false, pf::PrefillHCFFNCodebookShard::ShardIQd},
    }};

    std::uint64_t next_gen = 8001u;
    for (std::size_t ci = 0; ci < cases.size(); ++ci)
    {
        const auto &tc = cases[ci];
        SCOPED_TRACE(tc.label);
        const uint32_t base_seed = 82000u + static_cast<uint32_t>(ci) * 100u;

        std::array<PreparedCUDAQuantMatrix, 4> g_mats, u_mats, d_mats;
        for (int e = 0; e < 4; ++e)
        {
            g_mats[e] = prepareQuantMatrix(tc.gu_fmt, kFr, kH, base_seed + e * 3 + 0, device,
                                           std::string("ws.g.") + std::to_string(ci) + "." + std::to_string(e), tc.pow2_iq2);
            u_mats[e] = prepareQuantMatrix(tc.gu_fmt, kFr, kH, base_seed + e * 3 + 1, device,
                                           std::string("ws.u.") + std::to_string(ci) + "." + std::to_string(e), tc.pow2_iq2);
            d_mats[e] = prepareQuantMatrix(tc.dn_fmt, kH, kFr, base_seed + e * 3 + 2, device,
                                           std::string("ws.d.") + std::to_string(ci) + "." + std::to_string(e));
        }
        std::vector<DeviceNativeQuantisedMatrixDesc> h_gd(kE), h_ud(kE), h_dd(kE);
        for (int e = 0; e < kE; ++e)
        {
            h_gd[e] = g_mats[e & 3].desc;
            h_ud[e] = u_mats[e & 3].desc;
            h_dd[e] = d_mats[e & 3].desc;
        }
        DeviceArray<DeviceNativeQuantisedMatrixDesc> d_gd(kE), d_ud(kE), d_dd(kE);
        d_gd.upload(h_gd, s.stream);
        d_ud.upload(h_ud, s.stream);
        d_dd.upload(h_dd, s.stream);

        const bool all_coded = (g_mats[0].desc.metadata_layout & 0x80u) != 0u;
        auto makeInv = [&](bool force_compat) -> pf::PrefillHCFFNInvocation {
            pf::PrefillHCFFNInvocation inv{};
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
            inv.trunk_out = d_trunk.ptr;
            inv.hc_norm_gain = d_gain.ptr;
            inv.hc_normalized_out = d_norm.ptr;
            inv.hc_down = makePrefillQuantOp(tc.hc_iq4 ? hc_down_iq4.desc : hc_down.desc);
            inv.hc_raw_down_out = d_raw_down.ptr;
            inv.hc_activated_down_out = d_act_down.ptr;
            inv.hc_up = makePrefillQuantOp(tc.hc_iq4 ? hc_up_iq4.desc : hc_up.desc);
            inv.hc_read_logits_out = d_read_logits.ptr;
            inv.hc_mixed_out = d_mixed.ptr;
            inv.router_weights = makePrefillQuantOp(router_q8.desc);
            inv.routing_indices_out = d_r_idx.ptr;
            inv.routing_weights_out = d_r_wts.ptr;
            inv.shared_gate = makePrefillQuantOp(tc.sh_gu_q6 ? sh_g_q6.desc : sh_g_q8.desc);
            inv.shared_up   = makePrefillQuantOp(tc.sh_gu_q6 ? sh_u_q6.desc : sh_u_q8.desc);
            inv.shared_down = makePrefillQuantOp(sh_d_q8.desc);
            inv.shared_gate_inp = d_sh_gate.ptr;
            inv.shared_output = d_sh_out.ptr;
            inv.direct_gate_descs = d_gd.ptr;
            inv.direct_up_descs = d_ud.ptr;
            inv.direct_down_descs = d_dd.ptr;
            inv.direct_local_mask = d_local_mask.ptr;
            inv.routed_gate_up_codebook_mask = (std::uint64_t{1} << tc.gu_cb) | (force_compat ? std::uint64_t{1} : 0u);
            inv.routed_down_codebook_mask = (std::uint64_t{1} << tc.dn_cb);
            inv.routed_gate_up_all_coded = all_coded;
            inv.route_partials = d_partials.ptr;
            inv.routed_out = d_routed.ptr;
            inv.combined_out = d_combined.ptr;
            inv.scratch = d_scratch.ptr;
            inv.scratch_bytes = scratch_bytes;
            return inv;
        };

        auto runOnce = [&](bool force_compat, int live, std::vector<float> &sh_out, std::vector<float> &comb_out) {
            const std::uint64_t gen = next_gen++;
            const auto adm = pf::prepareCUDARetainedPrefillHCFFN(device, makeInv(force_compat), gen);
            ASSERT_EQ(adm.shard, force_compat ? pf::PrefillHCFFNCodebookShard::GeneralCompat : tc.expected_shard);
            ScopedCUDAGraphExec g;
            requireCUDA(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeRelaxed), "beginCapture ws");
            pf::launchCUDARetainedPrefillHCFFN(adm, s.stream, gen);
            requireCUDA(cudaStreamEndCapture(s.stream, &g.graph), "endCapture ws");
            requireCUDA(cudaGraphInstantiate(&g.exec, g.graph, nullptr, nullptr, 0), "instantiate ws");
            d_live_rows.upload(std::vector<std::int32_t>{live}, s.stream);
            d_sh_out.zero(s.stream);
            d_combined.zero(s.stream);
            requireCUDA(cudaGraphLaunch(g.exec, s.stream), "launch ws #1");
            sh_out   = d_sh_out.download(s.stream);
            comb_out = d_combined.download(s.stream);
            if (!force_compat)
            {
                // Repeated back-to-back replays prove zero work-stealing / loop_state WAR races!
                for (int rep = 0; rep < 3; ++rep)
                {
                    d_combined.zero(s.stream);
                    requireCUDA(cudaGraphLaunch(g.exec, s.stream), "launch ws repeat");
                    const auto comb_rep = d_combined.download(s.stream);
                    EXPECT_EQ(std::memcmp(comb_out.data(), comb_rep.data(), static_cast<std::size_t>(live) * kH * sizeof(float)), 0)
                        << "Non-deterministic work-stealing replay on " << tc.label << " live=" << live << " rep=" << rep;
                }
            }
        };

        for (const int live : {kM, 95})
        {
            std::vector<float> sh_fast, comb_fast, sh_ref, comb_ref;
            runOnce(false, live, sh_fast, comb_fast);
            runOnce(true,  live, sh_ref,  comb_ref);
            const std::size_t row_bytes = static_cast<std::size_t>(live) * kH * sizeof(float);
            EXPECT_EQ(std::memcmp(sh_fast.data(),   sh_ref.data(),   row_bytes), 0)
                << "Shared 0-ULP stress mismatch on " << tc.label << " live=" << live;
            EXPECT_EQ(std::memcmp(comb_fast.data(), comb_ref.data(), row_bytes), 0)
                << "Combined 0-ULP stress mismatch on " << tc.label << " live=" << live;
        }
    }
}

TEST(Test__CUDARetainedHCFFNRouterAndCodebookReplay, PrefillLargeQuantMoeAndQ8HcInjZeroUlpReplay)
{
    const int ordinal = selectVisibleCUDA0();
    const DeviceId device = DeviceId::cuda(ordinal);
    ScopedCUDAStream s;

    // Production QFN geometry covering ALL large-quant prefill paths:
    //   - `persistentQ8HCInjection` (0-ULP warp-per-(row,col) Q8_0 hc_injection)
    //   - `persistentSharedGateUpSwigluQ8<8>` (`Q6_K` Shared Gate+Up+SwiGLU-Q8)
    //   - `persistentRoutedGateUpLargeQuant<CB>` (`BM=16..64, BN=32, BK=64` double-buf cp.async zero-copy)
    //     across `Q4_K(5)`, `Q5_K(7 Coded)`, `Q5_1(7 PerBlock)`, `Q8_0(19)`, `Q6_K(8)`, `IQ3_XXS(12)+SMEM LUT`, `IQ4_XS(24)`
    //   - `persistentRoutedDownLargeQuant<CB>` (`BM=16..64, BN=128` preloaded-A double-buf cp.async)
    //     across `Q5_1(7 PerBlock)`, `Q8_0(19)`, `Q6_K(8)`, `IQ4_NL(4)`, `Q5_0(6)`
    //   - Both full batch `M=64` (hot `cnt=48` -> `BM=32/64` + cold `cnt=16` -> `BM=16`) AND partial tail `M=19`!
    constexpr int kM = 64;
    constexpr int kH = 2560;
    constexpr int kR = 320;
    constexpr int kE = 32;
    constexpr int kTopK = 2;
    constexpr int kFr = 160;
    constexpr int kFs = 256;

    auto hc_down     = prepareZeroQ8Matrix(kR, 4 * kH, device, "lqp.hc_down", 71001);
    auto hc_up       = prepareZeroQ8Matrix(4 * kH, kR, device, "lqp.hc_up", 71002);
    auto hc_down_iq4 = prepareZeroIQ4NLMatrix(kR, 4 * kH, device, "lqp.hc_down_iq4", 71011);
    auto hc_up_iq4   = prepareZeroIQ4NLMatrix(4 * kH, kR, device, "lqp.hc_up_iq4", 71012);
    auto hc_inj      = prepareQuantMatrix("Q8_0", 4, 4 * kH, 71003, device, "lqp.hc_inj");
    auto sh_g_q8 = prepareQuantMatrix("Q8_0", kFs, kH, 71004, device, "lqp.sh_g_q8");
    auto sh_u_q8 = prepareQuantMatrix("Q8_0", kFs, kH, 71005, device, "lqp.sh_u_q8");
    auto sh_d_q8 = prepareQuantMatrix("Q8_0", kH, kFs, 71006, device, "lqp.sh_d_q8");
    auto sh_g_q6 = prepareQuantMatrix("Q6_K", kFs, kH, 71007, device, "lqp.sh_g_q6");
    auto sh_u_q6 = prepareQuantMatrix("Q6_K", kFs, kH, 71008, device, "lqp.sh_u_q6");
    auto sh_d_q6 = prepareQuantMatrix("Q6_K", kH, kFs, 71009, device, "lqp.sh_d_q6");

    std::vector<float> h_trunk(static_cast<std::size_t>(kM) * 4 * kH);
    for (int r = 0; r < kM; ++r)
    {
        for (int b = 0; b < 4; ++b)
        {
            for (int c = 0; c < kH; ++c)
            {
                const uint32_t h = static_cast<uint32_t>((r * 137 + b * 23 + c * 11 + 5) * 2654435761u);
                float v = (static_cast<int>(h & 0xFFu) - 128) * 0.0078125f;
                if (c == 0) v = (r < 48) ? 2.0f : -2.0f;
                if (c == 1) v = (r < 48) ? -2.0f : 2.0f;
                h_trunk[(static_cast<std::size_t>(r) * 4 + b) * kH + c] = v;
            }
        }
    }
    std::vector<float> h_gain(4 * kH, 1.0f);
    std::vector<float> h_sh_gate(kH, 0.0f);
    std::vector<std::uint16_t> h_router(static_cast<std::size_t>(kE) * kH, floatToHalfBits(0.0f));
    h_router[static_cast<std::size_t>(0) * kH + 0] = floatToHalfBits(4.0f);
    h_router[static_cast<std::size_t>(2) * kH + 0] = floatToHalfBits(2.0f);
    h_router[static_cast<std::size_t>(1) * kH + 1] = floatToHalfBits(4.0f);
    h_router[static_cast<std::size_t>(3) * kH + 1] = floatToHalfBits(2.0f);

    DeviceArray<float> d_trunk(static_cast<std::size_t>(kM) * 4 * kH);
    DeviceArray<float> d_gain(4 * kH);
    DeviceArray<float> d_norm(static_cast<std::size_t>(kM) * 4 * kH);
    DeviceArray<float> d_inj_out(static_cast<std::size_t>(kM) * 4);
    DeviceArray<float> d_raw_down(static_cast<std::size_t>(kM) * kR);
    DeviceArray<float> d_act_down(static_cast<std::size_t>(kM) * kR);
    DeviceArray<float> d_read_logits(static_cast<std::size_t>(kM) * 4 * kH);
    DeviceArray<float> d_mixed(static_cast<std::size_t>(kM) * kH);
    DeviceArray<std::uint16_t> d_router(static_cast<std::size_t>(kE) * kH);
    DeviceArray<float> d_r_idx(static_cast<std::size_t>(kM) * kTopK);
    DeviceArray<float> d_r_wts(static_cast<std::size_t>(kM) * kTopK);
    DeviceArray<float> d_sh_gate(kH);
    DeviceArray<float> d_sh_out(static_cast<std::size_t>(kM) * kH);
    DeviceArray<float> d_partials(static_cast<std::size_t>(kM) * kTopK * kH);
    DeviceArray<float> d_routed(static_cast<std::size_t>(kM) * kH);
    DeviceArray<float> d_combined(static_cast<std::size_t>(kM) * kH);
    DeviceArray<std::int32_t> d_live_rows(1);

    const std::size_t scratch_bytes = pf::retainedCUDAPrefillHCFFNScratchBytes(kM, kH, kR, kE, kTopK, kFr, kFs);
    DeviceArray<uint8_t> d_scratch(scratch_bytes);
    d_trunk.upload(h_trunk, s.stream);
    d_gain.upload(h_gain, s.stream);
    d_router.upload(h_router, s.stream);
    d_sh_gate.upload(h_sh_gate, s.stream);

    struct LargeQuantPrefillCase
    {
        const char *label;
        const char *gu_fmt;
        const char *dn_fmt;
        int gu_cb;
        int dn_cb;
        bool sh_gu_q6;
        bool sh_dn_q6;
        bool hc_iq4;
        pf::PrefillHCFFNCodebookShard expected_shard;
    };
    const std::array<LargeQuantPrefillCase, 13> cases = {{
        {"ShardQ45a_Q4K_Q5_1PerBlock",     "Q4_K",    "Q5_1",   5,  7,  false, false, false, pf::PrefillHCFFNCodebookShard::ShardQ45a},
        {"ShardQ45b_Q5K_Q5_1PerBlock",     "Q5_K",    "Q5_1",   7,  7,  false, false, false, pf::PrefillHCFFNCodebookShard::ShardQ45b},
        {"ShardQ45b_Q5_1_Q5_1PerBlock",    "Q5_1",    "Q5_1",   7,  7,  false, false, false, pf::PrefillHCFFNCodebookShard::ShardQ45b},
        {"ShardQ45b_Q8_0_Q8_0",            "Q8_0",    "Q8_0",   19, 19, false, false, false, pf::PrefillHCFFNCodebookShard::ShardQ45b},
        {"ShardQ6_Q6K_Q6K_ShQ6",           "Q6_K",    "Q6_K",   8,  8,  true,  true,  false, pf::PrefillHCFFNCodebookShard::ShardQ6},
        {"ShardQ6_Q6K_Q8_0",               "Q6_K",    "Q8_0",   8,  19, false, false, false, pf::PrefillHCFFNCodebookShard::ShardQ6},
        {"ShardIQa_IQ3XXS_IQ4NL_ShQ6",     "IQ3_XXS", "IQ4_NL", 12, 4,  true,  false, false, pf::PrefillHCFFNCodebookShard::ShardIQa},
        {"ShardIQb_IQ4XS_Q5_0_ShQ6",       "IQ4_XS",  "Q5_0",   24, 6,  true,  false, false, pf::PrefillHCFFNCodebookShard::ShardIQb},
        {"ShardIQc_IQ2S_IQ4NL_ShQ6",       "IQ2_S",   "IQ4_NL", 13, 4,  true,  false, false, pf::PrefillHCFFNCodebookShard::ShardIQc},
        {"ShardIQ2_IQ2XXS_IQ4NL",          "IQ2_XXS", "IQ4_NL", 15, 4,  false, false, false, pf::PrefillHCFFNCodebookShard::ShardIQ2},
        {"ShardIQd_IQ4NL_IQ4NL_IQ4HC",     "IQ4_NL",  "IQ4_NL", 4,  4,  false, false, true,  pf::PrefillHCFFNCodebookShard::ShardIQd},
        {"ShardIQd_IQ3XXS_Q2_0_ShQ6",      "IQ3_XXS", "Q2_0",   12, 26, true,  false, false, pf::PrefillHCFFNCodebookShard::ShardIQd},
        {"ShardIQd_IQ2S_Q5_0_ShQ6",        "IQ2_S",   "Q5_0",   13, 6,  true,  false, false, pf::PrefillHCFFNCodebookShard::ShardIQd},
    }};

    std::uint64_t next_gen = 5001u;
    for (std::size_t ci = 0; ci < cases.size(); ++ci)
    {
        const auto &tc = cases[ci];
        SCOPED_TRACE(tc.label);
        const uint32_t base_seed = 72000u + static_cast<uint32_t>(ci) * 100u;

        std::array<PreparedCUDAQuantMatrix, 4> g_mats, u_mats, d_mats;
        const bool pow2_iq2 =
            (tc.expected_shard == pf::PrefillHCFFNCodebookShard::ShardIQc ||
             tc.expected_shard == pf::PrefillHCFFNCodebookShard::ShardIQ2) &&
            (tc.gu_cb == 13 || tc.gu_cb == 15);
        for (int e = 0; e < 4; ++e)
        {
            g_mats[e] = prepareQuantMatrix(tc.gu_fmt, kFr, kH, base_seed + e * 3 + 0, device,
                                           std::string("lqp.g.") + std::to_string(ci) + "." + std::to_string(e), pow2_iq2);
            u_mats[e] = prepareQuantMatrix(tc.gu_fmt, kFr, kH, base_seed + e * 3 + 1, device,
                                           std::string("lqp.u.") + std::to_string(ci) + "." + std::to_string(e), pow2_iq2);
            d_mats[e] = prepareQuantMatrix(tc.dn_fmt, kH, kFr, base_seed + e * 3 + 2, device,
                                           std::string("lqp.d.") + std::to_string(ci) + "." + std::to_string(e));
        }
        std::vector<DeviceNativeQuantisedMatrixDesc> h_gd(kE), h_ud(kE), h_dd(kE);
        for (int e = 0; e < kE; ++e)
        {
            h_gd[e] = g_mats[e & 3].desc;
            h_ud[e] = u_mats[e & 3].desc;
            h_dd[e] = d_mats[e & 3].desc;
        }
        DeviceArray<DeviceNativeQuantisedMatrixDesc> d_gd(kE), d_ud(kE), d_dd(kE);
        d_gd.upload(h_gd, s.stream);
        d_ud.upload(h_ud, s.stream);
        d_dd.upload(h_dd, s.stream);

        const bool all_coded = (g_mats[0].desc.metadata_layout & 0x80u) != 0u;
        auto makePrefillInv = [&](bool force_compat) -> pf::PrefillHCFFNInvocation {
            pf::PrefillHCFFNInvocation inv{};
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
            inv.trunk_out = d_trunk.ptr;
            inv.hc_norm_gain = d_gain.ptr;
            inv.hc_normalized_out = d_norm.ptr;
            inv.hc_injection = makePrefillQuantOp(hc_inj.desc);
            inv.hc_injection_out = d_inj_out.ptr;
            inv.hc_down = makePrefillQuantOp(tc.hc_iq4 ? hc_down_iq4.desc : hc_down.desc);
            inv.hc_raw_down_out = d_raw_down.ptr;
            inv.hc_activated_down_out = d_act_down.ptr;
            inv.hc_up = makePrefillQuantOp(tc.hc_iq4 ? hc_up_iq4.desc : hc_up.desc);
            inv.hc_read_logits_out = d_read_logits.ptr;
            inv.hc_mixed_out = d_mixed.ptr;
            inv.router_weights.encoding = pf::WeightEncoding::FP16;
            inv.router_weights.floating_weights = d_router.ptr;
            inv.router_weights.n = kE;
            inv.router_weights.k = kH;
            inv.routing_indices_out = d_r_idx.ptr;
            inv.routing_weights_out = d_r_wts.ptr;
            inv.shared_gate = makePrefillQuantOp(tc.sh_gu_q6 ? sh_g_q6.desc : sh_g_q8.desc);
            inv.shared_up   = makePrefillQuantOp(tc.sh_gu_q6 ? sh_u_q6.desc : sh_u_q8.desc);
            inv.shared_down = makePrefillQuantOp(tc.sh_dn_q6 ? sh_d_q6.desc : sh_d_q8.desc);
            inv.shared_gate_inp = d_sh_gate.ptr;
            inv.shared_output = d_sh_out.ptr;
            inv.direct_gate_descs = d_gd.ptr;
            inv.direct_up_descs = d_ud.ptr;
            inv.direct_down_descs = d_dd.ptr;
            // Bit 0 (Q4_0) forces GeneralCompat without altering any active expert descriptor.
            inv.routed_gate_up_codebook_mask = (std::uint64_t{1} << tc.gu_cb) | (force_compat ? std::uint64_t{1} : 0u);
            inv.routed_down_codebook_mask = (std::uint64_t{1} << tc.dn_cb);
            inv.routed_gate_up_all_coded = all_coded;
            inv.route_partials = d_partials.ptr;
            inv.routed_out = d_routed.ptr;
            inv.combined_out = d_combined.ptr;
            inv.scratch = d_scratch.ptr;
            inv.scratch_bytes = scratch_bytes;
            return inv;
        };

        auto runCaptured = [&](bool force_compat, int live,
                               std::vector<float> &inj_out,
                               std::vector<float> &sh_out,
                               std::vector<float> &comb_out) {
            const std::uint64_t gen = next_gen++;
            const auto adm = pf::prepareCUDARetainedPrefillHCFFN(device, makePrefillInv(force_compat), gen);
            if (force_compat)
                ASSERT_EQ(adm.shard, pf::PrefillHCFFNCodebookShard::GeneralCompat);
            else
                ASSERT_EQ(adm.shard, tc.expected_shard);

            ScopedCUDAGraphExec g;
            requireCUDA(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeRelaxed), "beginCapture lq prefill");
            pf::launchCUDARetainedPrefillHCFFN(adm, s.stream, gen);
            requireCUDA(cudaStreamEndCapture(s.stream, &g.graph), "endCapture lq prefill");
            requireCUDA(cudaGraphInstantiate(&g.exec, g.graph, nullptr, nullptr, 0), "instantiate lq prefill");

            d_live_rows.upload(std::vector<std::int32_t>{live}, s.stream);
            d_inj_out.zero(s.stream);
            d_sh_out.zero(s.stream);
            d_combined.zero(s.stream);
            requireCUDA(cudaGraphLaunch(g.exec, s.stream), "launch lq prefill #1");
            inj_out  = d_inj_out.download(s.stream);
            sh_out   = d_sh_out.download(s.stream);
            comb_out = d_combined.download(s.stream);

            d_combined.zero(s.stream);
            requireCUDA(cudaGraphLaunch(g.exec, s.stream), "launch lq prefill #2");
            const auto comb2 = d_combined.download(s.stream);
            EXPECT_EQ(std::memcmp(comb_out.data(), comb2.data(), static_cast<std::size_t>(live) * kH * sizeof(float)), 0)
                << "Non-deterministic reset replay on " << tc.label << " live=" << live;
        };

        for (const int live : {kM, 19})
        {
            std::vector<float> inj_fast, sh_fast, comb_fast;
            std::vector<float> inj_ref, sh_ref, comb_ref;
            runCaptured(false, live, inj_fast, sh_fast, comb_fast);
            runCaptured(true,  live, inj_ref,  sh_ref,  comb_ref);

            const std::size_t inj_bytes  = static_cast<std::size_t>(live) * 4u * sizeof(float);
            const std::size_t row_bytes  = static_cast<std::size_t>(live) * kH * sizeof(float);
            double inj_l2 = 0.0, comb_l2 = 0.0;
            for (int i = 0; i < live * 4; ++i) inj_l2 += static_cast<double>(inj_fast[i]) * inj_fast[i];
            for (int i = 0; i < live * kH; ++i)
            {
                ASSERT_TRUE(std::isfinite(sh_fast[i]) && std::isfinite(comb_fast[i]));
                comb_l2 += static_cast<double>(comb_fast[i]) * comb_fast[i];
            }
            ASSERT_GT(inj_l2, 1e-4)  << "Non-vacuity guard: Q8_0 hc_injection_out must be non-zero on " << tc.label;
            ASSERT_GT(comb_l2, 1e-3) << "Non-vacuity guard: combined_out must be non-zero on " << tc.label;

            EXPECT_EQ(std::memcmp(inj_fast.data(),  inj_ref.data(),  inj_bytes), 0)
                << "Q8_0 hc_injection 0-ULP mismatch vs GeneralCompat on " << tc.label << " live=" << live;
            EXPECT_EQ(std::memcmp(sh_fast.data(),   sh_ref.data(),   row_bytes), 0)
                << "Shared output 0-ULP mismatch vs GeneralCompat on " << tc.label << " live=" << live;
            EXPECT_EQ(std::memcmp(comb_fast.data(), comb_ref.data(), row_bytes), 0)
                << "Combined output 0-ULP mismatch vs GeneralCompat on " << tc.label << " live=" << live;
        }
    }
}

TEST(Test__CUDARetainedHCFFNRouterAndCodebookReplay, VerifierLargeQuantM1AndMultiRowZeroUlpReplay)
{
    const int ordinal = selectVisibleCUDA0();
    const DeviceId device = DeviceId::cuda(ordinal);
    ScopedCUDAStream s;

    // Covers ALL large-quant Verifier M=2..16 Transposed IMMA, Q5_1 PerBlock fix, Q8_0 r_cnt==1 coalesced,
    // IQ3_XXS SMEM LUT, and M=1 200-CTA 128-col coalesced Routed/Shared Down across M=1, 3, 8, 16!
    constexpr int kCap = 16;
    constexpr int kH = 2560;
    constexpr int kR = 320;
    constexpr int kE = 512;
    constexpr int kTopK = 10;
    constexpr int kFr = 160;
    constexpr int kFs = 256;

    auto hc_down_q8 = prepareQuantMatrix("Q8_0", kR,     4 * kH, 75001, device, "lqv.hc_down_q8");
    auto hc_up_q8   = prepareQuantMatrix("Q8_0", 4 * kH, kR,     75002, device, "lqv.hc_up_q8");
    auto sh_g_q8    = prepareQuantMatrix("Q8_0", kFs,    kH,     75003, device, "lqv.sh_g_q8");
    auto sh_u_q8    = prepareQuantMatrix("Q8_0", kFs,    kH,     75004, device, "lqv.sh_u_q8");
    auto sh_d_q8    = prepareQuantMatrix("Q8_0", kH,     kFs,    75005, device, "lqv.sh_d_q8");
    auto sh_g_q6    = prepareQuantMatrix("Q6_K", kFs,    kH,     75006, device, "lqv.sh_g_q6");
    auto sh_u_q6    = prepareQuantMatrix("Q6_K", kFs,    kH,     75007, device, "lqv.sh_u_q6");
    auto sh_d_q6    = prepareQuantMatrix("Q6_K", kH,     kFs,    75008, device, "lqv.sh_d_q6");

    std::vector<float> h_trunk(static_cast<std::size_t>(kCap) * 4 * kH);
    for (int r = 0; r < kCap; ++r)
    {
        for (int b = 0; b < 4; ++b)
        {
            for (int c = 0; c < kH; ++c)
            {
                const uint32_t h = static_cast<uint32_t>((r * 263 + b * 37 + c * 17 + 11) * 2654435761u);
                float v = (static_cast<int>(h & 0xFFu) - 128) * 0.0078125f;
                if (c == 0) v = 2.0f;
                if (c == 1) v = (r < 10) ? 2.0f : -2.0f;
                if (c == 2) v = (r >= 10 && r < 14) ? 2.0f : -2.0f;
                if (c == 3) v = (r == 15) ? 2.0f : -2.0f;
                h_trunk[(static_cast<std::size_t>(r) * 4 + b) * kH + c] = v;
            }
        }
    }
    std::vector<float> h_gain(4 * kH, 1.0f);
    std::vector<float> h_sh_gate(kH, 0.015625f);
    std::vector<std::uint16_t> h_router_fp16(static_cast<std::size_t>(kE) * kH, floatToHalfBits(0.0f));
    for (int e = 0; e < 6; ++e)
        h_router_fp16[static_cast<std::size_t>(e) * kH + 0] = floatToHalfBits(6.0f - 0.25f * static_cast<float>(e));
    for (int e = 6; e < 10; ++e)
        h_router_fp16[static_cast<std::size_t>(e) * kH + 1] = floatToHalfBits(5.0f - 0.25f * static_cast<float>(e - 6));
    for (int e = 10; e < 14; ++e)
        h_router_fp16[static_cast<std::size_t>(e) * kH + 2] = floatToHalfBits(5.0f - 0.25f * static_cast<float>(e - 10));
    for (int e = 14; e < 18; ++e)
        h_router_fp16[static_cast<std::size_t>(e) * kH + 3] = floatToHalfBits(5.5f - 0.25f * static_cast<float>(e - 14));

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
    d_gain.upload(h_gain, s.stream);
    d_router.upload(h_router_fp16, s.stream);
    d_sh_gate.upload(h_sh_gate, s.stream);

    struct LargeQuantVerifierCase
    {
        const char *label;
        const char *gu_fmt;
        const char *dn_fmt;
        int gu_cb;
        int dn_cb;
        bool sh_gu_q6;
        bool sh_dn_q6;
        gv::PrefillHCFFNCodebookShard expected_shard;
    };
    const std::array<LargeQuantVerifierCase, 7> cases = {{
        {"ShardQ45a_Q4K_Q5_1PerBlock",     "Q4_K",    "Q5_1",   5,  7,  false, false, gv::PrefillHCFFNCodebookShard::ShardQ45a},
        {"ShardQ45b_Q5K_Q5_1PerBlock",     "Q5_K",    "Q5_1",   7,  7,  false, false, gv::PrefillHCFFNCodebookShard::ShardQ45b},
        {"ShardQ45b_Q5_1_Q5_1PerBlock",    "Q5_1",    "Q5_1",   7,  7,  false, false, gv::PrefillHCFFNCodebookShard::ShardQ45b},
        {"ShardQ45b_Q8_0_Q8_0",            "Q8_0",    "Q8_0",   19, 19, false, false, gv::PrefillHCFFNCodebookShard::ShardQ45b},
        {"ShardQ6_Q6K_Q6K_ShQ6Down",       "Q6_K",    "Q6_K",   8,  8,  true,  true,  gv::PrefillHCFFNCodebookShard::ShardQ6},
        {"ShardIQa_IQ3XXS_IQ4NL_ShQ6GU",   "IQ3_XXS", "IQ4_NL", 12, 4,  true,  false, gv::PrefillHCFFNCodebookShard::ShardIQa},
        {"ShardIQb_IQ4XS_IQ4NL_ShQ6GU",    "IQ4_XS",  "IQ4_NL", 24, 4,  true,  false, gv::PrefillHCFFNCodebookShard::ShardIQb},
    }};

    std::uint64_t next_gen = 6001u;
    for (std::size_t ci = 0; ci < cases.size(); ++ci)
    {
        const auto &tc = cases[ci];
        SCOPED_TRACE(tc.label);
        const uint32_t base_seed = 76000u + static_cast<uint32_t>(ci) * 100u;

        std::array<PreparedCUDAQuantMatrix, 4> g_mats, u_mats, d_mats;
        for (int e = 0; e < 4; ++e)
        {
            g_mats[e] = prepareQuantMatrix(tc.gu_fmt, kFr, kH, base_seed + e * 3 + 0, device,
                                           std::string("lqv.g.") + std::to_string(ci) + "." + std::to_string(e));
            u_mats[e] = prepareQuantMatrix(tc.gu_fmt, kFr, kH, base_seed + e * 3 + 1, device,
                                           std::string("lqv.u.") + std::to_string(ci) + "." + std::to_string(e));
            d_mats[e] = prepareQuantMatrix(tc.dn_fmt, kH, kFr, base_seed + e * 3 + 2, device,
                                           std::string("lqv.d.") + std::to_string(ci) + "." + std::to_string(e));
        }
        std::vector<DeviceNativeQuantisedMatrixDesc> h_gd(kE), h_ud(kE), h_dd(kE);
        for (int e = 0; e < kE; ++e)
        {
            h_gd[e] = g_mats[e & 3].desc;
            h_ud[e] = u_mats[e & 3].desc;
            h_dd[e] = d_mats[e & 3].desc;
        }
        DeviceArray<DeviceNativeQuantisedMatrixDesc> d_gd(kE), d_ud(kE), d_dd(kE);
        d_gd.upload(h_gd, s.stream);
        d_ud.upload(h_ud, s.stream);
        d_dd.upload(h_dd, s.stream);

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
            inv.hc_down = makeVerifierProj(hc_down_q8.desc, d_down.ptr, 16);
            inv.hc_activated_down_out = d_act_down.ptr;
            inv.hc_up_weights = hc_up_q8.desc;
            inv.hc_read_logits_out = d_read_logits.ptr;
            inv.hc_mixed_out = d_mixed.ptr;
            inv.router_weights_alt.encoding = gv::WeightEncoding::FP16;
            inv.router_weights_alt.floating_weights = d_router.ptr;
            inv.router_weights_alt.n = kE;
            inv.router_weights_alt.k = kH;
            inv.routing_indices_out = d_r_idx.ptr;
            inv.routing_weights_out = d_r_wts.ptr;
            inv.shared_gate = makeVerifierProj(tc.sh_gu_q6 ? sh_g_q6.desc : sh_g_q8.desc, nullptr, 16);
            inv.shared_up   = makeVerifierProj(tc.sh_gu_q6 ? sh_u_q6.desc : sh_u_q8.desc, nullptr, 16);
            inv.shared_down = makeVerifierProj(tc.sh_dn_q6 ? sh_d_q6.desc : sh_d_q8.desc, d_sh_out.ptr, kFs / 32);
            inv.shared_gate_inp = d_sh_gate.ptr;
            inv.shared_output = d_sh_out.ptr;
            inv.direct_gate_descs = d_gd.ptr;
            inv.direct_up_descs = d_ud.ptr;
            inv.direct_down_descs = d_dd.ptr;
            inv.routed_gate_up_codebook_mask = (std::uint64_t{1} << tc.gu_cb) | (force_compat ? std::uint64_t{1} : 0u);
            inv.routed_down_codebook_mask = (std::uint64_t{1} << tc.dn_cb);
            inv.routed_gate_up_k_partitions = 16;
            inv.routed_down_k_partitions = kFr / 32;
            inv.route_partials = d_partials.ptr;
            inv.routed_out = d_routed.ptr;
            inv.combined_out = d_combined.ptr;
            inv.scratch = d_scratch.ptr;
            inv.scratch_bytes = scratch_bytes;
            return inv;
        };

        std::vector<float> m1_comb(static_cast<std::size_t>(kCap) * kH);
        std::vector<float> m1_routed(static_cast<std::size_t>(kCap) * kH);
        std::vector<float> m1_shared(static_cast<std::size_t>(kCap) * kH);
        {
            const std::uint64_t gen1 = next_gen++;
            const auto adm1 = gv::prepareCUDAGroupedVerifierHCFFN(device, makeInv(1, false), gen1);
            ASSERT_EQ(adm1.shard, tc.expected_shard);
            ASSERT_TRUE(adm1.uses_m1_kernel);

            ScopedCUDAGraphExec g1;
            requireCUDA(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeRelaxed), "beginCapture lq M1");
            gv::launchCUDAGroupedVerifierHCFFN(adm1, s.stream, gen1);
            requireCUDA(cudaStreamEndCapture(s.stream, &g1.graph), "endCapture lq M1");
            requireCUDA(cudaGraphInstantiate(&g1.exec, g1.graph, nullptr, nullptr, 0), "instantiate lq M1");

            d_live_rows.upload(std::vector<std::int32_t>{1}, s.stream);
            for (int r = 0; r < kCap; ++r)
            {
                requireCUDA(cudaMemcpyAsync(
                    d_trunk.ptr,
                    h_trunk.data() + static_cast<std::size_t>(r) * 4 * kH,
                    static_cast<std::size_t>(4 * kH) * sizeof(float),
                    cudaMemcpyHostToDevice, s.stream), "upload lq M1 row");
                d_sh_out.zero(s.stream);
                d_routed.zero(s.stream);
                d_combined.zero(s.stream);
                requireCUDA(cudaGraphLaunch(g1.exec, s.stream), "launch lq M1");
                const auto row_sh   = d_sh_out.download(s.stream);
                const auto row_rt   = d_routed.download(s.stream);
                const auto row_comb = d_combined.download(s.stream);
                std::copy_n(row_sh.begin(),   kH, m1_shared.begin() + static_cast<std::size_t>(r) * kH);
                std::copy_n(row_rt.begin(),   kH, m1_routed.begin() + static_cast<std::size_t>(r) * kH);
                std::copy_n(row_comb.begin(), kH, m1_comb.begin()   + static_cast<std::size_t>(r) * kH);
            }
        }

        double comb_l2 = 0.0;
        for (std::size_t i = 0; i < m1_comb.size(); ++i)
        {
            ASSERT_TRUE(std::isfinite(m1_shared[i]) && std::isfinite(m1_routed[i]) && std::isfinite(m1_comb[i]));
            comb_l2 += static_cast<double>(m1_comb[i]) * m1_comb[i];
        }
        ASSERT_GT(comb_l2, 1e-3) << "Non-vacuity guard failed on " << tc.label;

        d_trunk.upload(h_trunk, s.stream);
        for (const bool compat : {false, true})
        {
            const std::uint64_t gen = next_gen++;
            const auto adm = gv::prepareCUDAGroupedVerifierHCFFN(device, makeInv(kCap, compat), gen);
            ASSERT_EQ(adm.shard, compat ? gv::PrefillHCFFNCodebookShard::GeneralCompat : tc.expected_shard);
            ASSERT_FALSE(adm.uses_m1_kernel);

            ScopedCUDAGraphExec g;
            requireCUDA(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeRelaxed), "beginCapture lq grouped");
            gv::launchCUDAGroupedVerifierHCFFN(adm, s.stream, gen);
            requireCUDA(cudaStreamEndCapture(s.stream, &g.graph), "endCapture lq grouped");
            requireCUDA(cudaGraphInstantiate(&g.exec, g.graph, nullptr, nullptr, 0), "instantiate lq grouped");

            const std::vector<int> replay_rows = compat ? std::vector<int>{16} : std::vector<int>{16, 8, 3, 1, 16};
            std::vector<float> first_m16_comb;
            for (std::size_t ri = 0; ri < replay_rows.size(); ++ri)
            {
                const int live = replay_rows[ri];
                d_live_rows.upload(std::vector<std::int32_t>{live}, s.stream);
                d_sh_out.zero(s.stream);
                d_routed.zero(s.stream);
                d_combined.zero(s.stream);
                requireCUDA(cudaGraphLaunch(g.exec, s.stream), "launch lq grouped");
                const auto got_sh   = d_sh_out.download(s.stream);
                const auto got_rt   = d_routed.download(s.stream);
                const auto got_comb = d_combined.download(s.stream);

                const std::size_t rh_bytes = static_cast<std::size_t>(live) * kH * sizeof(float);
                EXPECT_EQ(std::memcmp(got_sh.data(),   m1_shared.data(), rh_bytes), 0)
                    << "shared_output 0-ULP mismatch vs serial M=1 on " << tc.label
                    << " (compat=" << compat << ", live=" << live << ")";
                EXPECT_EQ(std::memcmp(got_rt.data(),   m1_routed.data(), rh_bytes), 0)
                    << "routed_out 0-ULP mismatch vs serial M=1 on " << tc.label
                    << " (compat=" << compat << ", live=" << live << ")";
                EXPECT_EQ(std::memcmp(got_comb.data(), m1_comb.data(),   rh_bytes), 0)
                    << "combined_out 0-ULP mismatch vs serial M=1 on " << tc.label
                    << " (compat=" << compat << ", live=" << live << ")";

                if (!compat && ri == 0)
                    first_m16_comb = got_comb;
                else if (!compat && ri + 1 == replay_rows.size())
                    EXPECT_EQ(std::memcmp(got_comb.data(), first_m16_comb.data(), rh_bytes), 0)
                        << "Non-deterministic reset replay on " << tc.label;
            }
        }
    }
}

TEST(Test__CUDARetainedHCFFNRouterAndCodebookReplay, PrefillWholeExpertFr640BN64AndFlatPreloadDownZeroUlpReplay)
{
    const int ordinal = selectVisibleCUDA0();
    const DeviceId device = DeviceId::cuda(ordinal);
    ScopedCUDAStream s;

    // Production TieredOverlay Region-1 whole-expert geometry (`Fr = 640`, `20` K32 blocks, `640 % 64 == 0`,
    // `dn_grp_hot = 5` on `H = 2560`): exercises `persistentRoutedGateUpLargeQuantBN64` (`cnt <= 32`) AND
    // `BN=32` (`cnt > 32`) PLUS dynamic per-`tm` flat `preload_a` (`20 * 16 = 320 <= 320` for `cnt <= 16`
    // vs streamed `A` for `cnt > 16`) PLUS `fast_u16_meta` 16B `cp.async` PerBlock FP16 scales/mins
    // (`Q5_1`, `IQ4_NL`, `Q5_0`) AND `Q2_0` flat `preload_a` at `Fr = 640`!
    constexpr int kM = 100;
    constexpr int kH = 2560;
    constexpr int kR = 320;
    constexpr int kE = 32;
    constexpr int kTopK = 2;
    constexpr int kFr = 640;
    constexpr int kFs = 320;

    auto hc_down = prepareZeroQ8Matrix(kR, 4 * kH, device, "fr640.hc_down", 81001);
    auto hc_up   = prepareZeroQ8Matrix(4 * kH, kR, device, "fr640.hc_up", 81002);
    auto hc_inj  = prepareQuantMatrix("Q8_0", 4, 4 * kH, 81003, device, "fr640.hc_inj");
    auto sh_g_q8 = prepareQuantMatrix("Q8_0", kFs, kH, 81004, device, "fr640.sh_g_q8");
    auto sh_u_q8 = prepareQuantMatrix("Q8_0", kFs, kH, 81005, device, "fr640.sh_u_q8");
    auto sh_d_q8 = prepareQuantMatrix("Q8_0", kH, kFs, 81006, device, "fr640.sh_d_q8");

    // 3 distinct expert count buckets inside M=100:
    //   rows 0..71  (72 rows > 64)   -> experts {0, 1}: BN=32 Gate+Up, tm=0 streamed + tm=1 flat preload_a Down!
    //   rows 72..91 (20 rows 17..32) -> experts {2, 3}: BN=64 2-mc Gate+Up, streamed Down
    //   rows 92..99 ( 8 rows <= 16)  -> experts {4, 5}: BN=64 1-mc Gate+Up, flat preload_a Down!
    std::vector<float> h_trunk(static_cast<std::size_t>(kM) * 4 * kH);
    for (int r = 0; r < kM; ++r)
    {
        for (int b = 0; b < 4; ++b)
        {
            for (int c = 0; c < kH; ++c)
            {
                const uint32_t h = static_cast<uint32_t>((r * 131 + b * 29 + c * 17 + 9) * 2654435761u);
                float v = (static_cast<int>(h & 0xFFu) - 128) * 0.0078125f;
                if (c == 0) v = (r < 72) ? 3.0f : -1.0f;
                if (c == 1) v = (r >= 72 && r < 92) ? 3.0f : -1.0f;
                if (c == 2) v = (r >= 92) ? 3.0f : -1.0f;
                h_trunk[(static_cast<std::size_t>(r) * 4 + b) * kH + c] = v;
            }
        }
    }
    std::vector<float> h_gain(4 * kH, 1.0f);
    std::vector<float> h_sh_gate(kH, 0.0f);
    // Exact Q8_0 router guaranteeing 0-ULP bit-identical routing_weights_out between fast IMMA & GeneralCompat
    // across all 64 rows while routing rows 0..35 -> {0,1}, 36..55 -> {2,3}, 56..63 -> {4,5}.
    const std::size_t r_bpr = static_cast<std::size_t>(kH) / Q8_0Block::BLOCK_SIZE;
    std::vector<uint8_t> r_raw(static_cast<std::size_t>(kE) * r_bpr * sizeof(Q8_0Block), 0u);
    auto setRouterQ8 = [&](int e, int c, int8_t qv) {
        auto *blk = reinterpret_cast<Q8_0Block *>(r_raw.data()) + static_cast<std::size_t>(e) * r_bpr + (c / 32);
        blk->d = floatToHalfBits(0.125f);
        blk->qs[c & 31] = qv;
    };
    setRouterQ8(0, 0, 64); setRouterQ8(1, 0, 32);
    setRouterQ8(2, 1, 64); setRouterQ8(3, 1, 32);
    setRouterQ8(4, 2, 64); setRouterQ8(5, 2, 32);
    PreparedCUDAQuantMatrix router_q8;
    router_q8.host_tensor = std::make_unique<Q8_0Tensor>(
        std::vector<size_t>{static_cast<size_t>(kE), static_cast<size_t>(kH)}, r_raw);
    router_q8.prepared = makeGpuPreparedGemm(
        router_q8.host_tensor.get(), device, "fr640.router_q8", ModelContextId{81009},
        GPUPreparedWeightPoolLayout::SourceNative);
    ASSERT_TRUE(router_q8.prepared.kernel && router_q8.prepared.kernel->exportNativeQuantisedMatrixDesc(router_q8.desc));

    DeviceArray<float> d_trunk(static_cast<std::size_t>(kM) * 4 * kH);
    DeviceArray<float> d_gain(4 * kH);
    DeviceArray<float> d_norm(static_cast<std::size_t>(kM) * 4 * kH);
    DeviceArray<float> d_inj_out(static_cast<std::size_t>(kM) * 4);
    DeviceArray<float> d_raw_down(static_cast<std::size_t>(kM) * kR);
    DeviceArray<float> d_act_down(static_cast<std::size_t>(kM) * kR);
    DeviceArray<float> d_read_logits(static_cast<std::size_t>(kM) * 4 * kH);
    DeviceArray<float> d_mixed(static_cast<std::size_t>(kM) * kH);
    DeviceArray<float> d_r_idx(static_cast<std::size_t>(kM) * kTopK);
    DeviceArray<float> d_r_wts(static_cast<std::size_t>(kM) * kTopK);
    DeviceArray<float> d_sh_gate(kH);
    DeviceArray<float> d_sh_out(static_cast<std::size_t>(kM) * kH);
    DeviceArray<float> d_partials(static_cast<std::size_t>(kM) * kTopK * kH);
    DeviceArray<float> d_routed(static_cast<std::size_t>(kM) * kH);
    DeviceArray<float> d_combined(static_cast<std::size_t>(kM) * kH);
    DeviceArray<std::int32_t> d_live_rows(1);

    const std::size_t scratch_bytes = pf::retainedCUDAPrefillHCFFNScratchBytes(kM, kH, kR, kE, kTopK, kFr, kFs);
    DeviceArray<uint8_t> d_scratch(scratch_bytes);
    d_trunk.upload(h_trunk, s.stream);
    d_gain.upload(h_gain, s.stream);
    d_sh_gate.upload(h_sh_gate, s.stream);

    struct Fr640Case
    {
        const char *label;
        const char *gu_fmt;
        const char *dn_fmt;
        int gu_cb;
        int dn_cb;
        pf::PrefillHCFFNCodebookShard expected_shard;
    };
    const std::array<Fr640Case, 7> cases = {{
        {"Fr640_Q4K_Q51_BN64_PreloadA",     "Q4_K",    "Q5_1",   5,  7,  pf::PrefillHCFFNCodebookShard::ShardQ45a},
        {"Fr640_Q5K_Q80_BN64_PreloadA",     "Q5_K",    "Q8_0",   7,  19, pf::PrefillHCFFNCodebookShard::ShardQ45b},
        {"Fr640_Q80_Q80_BN64_PreloadA",     "Q8_0",    "Q8_0",   19, 19, pf::PrefillHCFFNCodebookShard::ShardQ45b},
        {"Fr640_Q6K_Q6K_BN64_PreloadA",     "Q6_K",    "Q6_K",   8,  8,  pf::PrefillHCFFNCodebookShard::ShardQ6},
        {"Fr640_IQ3XXS_IQ4NL_BN64_Preload", "IQ3_XXS", "IQ4_NL", 12, 4,  pf::PrefillHCFFNCodebookShard::ShardIQa},
        {"Fr640_IQ4XS_Q50_BN64_Preload",    "IQ4_XS",  "Q5_0",   24, 6,  pf::PrefillHCFFNCodebookShard::ShardIQb},
        {"Fr640_IQ2XXS_Q20_PreloadA",       "IQ2_XXS", "Q2_0",   15, 26, pf::PrefillHCFFNCodebookShard::ShardIQ2},
    }};

    std::uint64_t next_gen = 91001u;
    for (std::size_t ci = 0; ci < cases.size(); ++ci)
    {
        const auto &tc = cases[ci];
        SCOPED_TRACE(tc.label);
        const uint32_t base_seed = 82000u + static_cast<uint32_t>(ci) * 100u;
        const bool pow2_iq2 = (tc.gu_cb == 15);
        std::array<PreparedCUDAQuantMatrix, 6> g_mats, u_mats, d_mats;
        for (int e = 0; e < 6; ++e)
        {
            g_mats[e] = prepareQuantMatrix(tc.gu_fmt, kFr, kH, base_seed + e * 3 + 0, device,
                                           std::string("fr640.g.") + std::to_string(ci) + "." + std::to_string(e), pow2_iq2);
            u_mats[e] = prepareQuantMatrix(tc.gu_fmt, kFr, kH, base_seed + e * 3 + 1, device,
                                           std::string("fr640.u.") + std::to_string(ci) + "." + std::to_string(e), pow2_iq2);
            d_mats[e] = prepareQuantMatrix(tc.dn_fmt, kH, kFr, base_seed + e * 3 + 2, device,
                                           std::string("fr640.d.") + std::to_string(ci) + "." + std::to_string(e));
        }
        std::vector<DeviceNativeQuantisedMatrixDesc> h_gd(kE), h_ud(kE), h_dd(kE);
        for (int e = 0; e < kE; ++e)
        {
            const int m = e % 6;
            h_gd[e] = g_mats[m].desc;
            h_ud[e] = u_mats[m].desc;
            h_dd[e] = d_mats[m].desc;
        }
        DeviceArray<DeviceNativeQuantisedMatrixDesc> d_gd(kE), d_ud(kE), d_dd(kE);
        d_gd.upload(h_gd, s.stream);
        d_ud.upload(h_ud, s.stream);
        d_dd.upload(h_dd, s.stream);

        const bool all_coded = (g_mats[0].desc.metadata_layout & 0x80u) != 0u;
        auto makeInv = [&](bool force_compat) -> pf::PrefillHCFFNInvocation {
            pf::PrefillHCFFNInvocation inv{};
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
            inv.trunk_out = d_trunk.ptr;
            inv.hc_norm_gain = d_gain.ptr;
            inv.hc_normalized_out = d_norm.ptr;
            inv.hc_injection = makePrefillQuantOp(hc_inj.desc);
            inv.hc_injection_out = d_inj_out.ptr;
            inv.hc_down = makePrefillQuantOp(hc_down.desc);
            inv.hc_raw_down_out = d_raw_down.ptr;
            inv.hc_activated_down_out = d_act_down.ptr;
            inv.hc_up = makePrefillQuantOp(hc_up.desc);
            inv.hc_read_logits_out = d_read_logits.ptr;
            inv.hc_mixed_out = d_mixed.ptr;
            inv.router_weights = makePrefillQuantOp(router_q8.desc);
            inv.routing_indices_out = d_r_idx.ptr;
            inv.routing_weights_out = d_r_wts.ptr;
            inv.shared_gate = makePrefillQuantOp(sh_g_q8.desc);
            inv.shared_up   = makePrefillQuantOp(sh_u_q8.desc);
            inv.shared_down = makePrefillQuantOp(sh_d_q8.desc);
            inv.shared_gate_inp = d_sh_gate.ptr;
            inv.shared_output = d_sh_out.ptr;
            inv.direct_gate_descs = d_gd.ptr;
            inv.direct_up_descs = d_ud.ptr;
            inv.direct_down_descs = d_dd.ptr;
            inv.routed_gate_up_codebook_mask = (std::uint64_t{1} << tc.gu_cb) | (force_compat ? std::uint64_t{1} : 0u);
            inv.routed_down_codebook_mask = (std::uint64_t{1} << tc.dn_cb);
            inv.routed_gate_up_all_coded = all_coded;
            inv.route_partials = d_partials.ptr;
            inv.routed_out = d_routed.ptr;
            inv.combined_out = d_combined.ptr;
            inv.scratch = d_scratch.ptr;
            inv.scratch_bytes = scratch_bytes;
            return inv;
        };

        auto runCaptured = [&](bool force_compat, int live,
                               std::vector<float> &sh_out,
                               std::vector<float> &r_idx_out,
                               std::vector<float> &r_wts_out,
                               std::vector<float> &comb_out) {
            const std::uint64_t gen = next_gen++;
            const auto adm = pf::prepareCUDARetainedPrefillHCFFN(device, makeInv(force_compat), gen);
            ASSERT_EQ(adm.shard, force_compat ? pf::PrefillHCFFNCodebookShard::GeneralCompat : tc.expected_shard);
            ScopedCUDAGraphExec g;
            requireCUDA(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeRelaxed), "beginCapture fr640");
            pf::launchCUDARetainedPrefillHCFFN(adm, s.stream, gen);
            requireCUDA(cudaStreamEndCapture(s.stream, &g.graph), "endCapture fr640");
            requireCUDA(cudaGraphInstantiate(&g.exec, g.graph, nullptr, nullptr, 0), "instantiate fr640");

            d_live_rows.upload(std::vector<std::int32_t>{live}, s.stream);
            d_sh_out.zero(s.stream);
            d_combined.zero(s.stream);
            requireCUDA(cudaGraphLaunch(g.exec, s.stream), "launch fr640 #1");
            sh_out = d_sh_out.download(s.stream);
            r_idx_out = d_r_idx.download(s.stream);
            r_wts_out = d_r_wts.download(s.stream);
            comb_out = d_combined.download(s.stream);

            d_combined.zero(s.stream);
            requireCUDA(cudaGraphLaunch(g.exec, s.stream), "launch fr640 #2");
            const auto comb2 = d_combined.download(s.stream);
            EXPECT_EQ(std::memcmp(comb_out.data(), comb2.data(), static_cast<std::size_t>(live) * kH * sizeof(float)), 0)
                << "Non-deterministic reset replay on " << tc.label << " live=" << live;
        };

        for (const int live : {kM, 19})
        {
            std::vector<float> sh_fast, r_idx_fast, r_wts_fast, comb_fast;
            std::vector<float> sh_ref, r_idx_ref, r_wts_ref, comb_ref;
            runCaptured(false, live, sh_fast, r_idx_fast, r_wts_fast, comb_fast);
            runCaptured(true,  live, sh_ref,  r_idx_ref,  r_wts_ref,  comb_ref);
            const std::size_t row_bytes = static_cast<std::size_t>(live) * kH * sizeof(float);
            double l2 = 0.0;
            for (int i = 0; i < live * kH; ++i)
            {
                ASSERT_TRUE(std::isfinite(comb_fast[i]));
                l2 += static_cast<double>(comb_fast[i]) * comb_fast[i];
            }
            ASSERT_GT(l2, 1e-3) << "Non-vacuity guard failed on " << tc.label;
            const bool sh_eq = (std::memcmp(sh_fast.data(), sh_ref.data(), row_bytes) == 0);
            const bool ridx_eq = (std::memcmp(r_idx_fast.data(), r_idx_ref.data(), static_cast<std::size_t>(live) * kTopK * sizeof(float)) == 0);
            const bool rwts_eq = (std::memcmp(r_wts_fast.data(), r_wts_ref.data(), static_cast<std::size_t>(live) * kTopK * sizeof(float)) == 0);
            const bool comb_eq = (std::memcmp(comb_fast.data(), comb_ref.data(), row_bytes) == 0);
            if (!comb_eq || !sh_eq || !ridx_eq || !rwts_eq)
            {
                int first_r = -1, first_c = -1, b0_m = 0, b1_m = 0, b2_m = 0;
                float fv = 0.0f, rv = 0.0f;
                for (int r = 0; r < live; ++r)
                {
                    bool row_diff = false;
                    for (int c = 0; c < kH; ++c)
                    {
                        const int idx = r * kH + c;
                        if (std::memcmp(&comb_fast[idx], &comb_ref[idx], sizeof(float)) != 0)
                        {
                            if (first_r < 0) { first_r = r; first_c = c; fv = comb_fast[idx]; rv = comb_ref[idx]; }
                            row_diff = true;
                        }
                    }
                    if (row_diff) { if (r < 72) ++b0_m; else if (r < 92) ++b1_m; else ++b2_m; }
                }
                ADD_FAILURE() << "Fr=640 0-ULP mismatch on " << tc.label << " live=" << live
                              << " sh_eq=" << sh_eq << " ridx_eq=" << ridx_eq << " rwts_eq=" << rwts_eq
                              << " diff_rows(b0/b1/b2)=" << b0_m << "/" << b1_m << "/" << b2_m
                              << " first=(" << first_r << "," << first_c << ") fast=" << fv << " ref=" << rv;
            }
        }
    }
}
