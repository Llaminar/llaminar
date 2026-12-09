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
