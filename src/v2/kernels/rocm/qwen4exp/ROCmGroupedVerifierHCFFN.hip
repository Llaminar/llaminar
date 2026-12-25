/**
 * @file ROCmGroupedVerifierHCFFN.hip
 * @brief Host dispatch and admission for the persistent ROCm Grouped MTP Verifier HC+FFN+MoE megakernel.
 */
#include "backends/rocm/ROCmHardwareMetadata.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFN.h"
#include "kernels/common/GeneralCompatDispatchWarning.h"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

extern "C" bool rocmNativeEmbeddingIQTableView(int device_ordinal, llaminar2::NativeEmbeddingIQTables *out);

namespace llaminar2::rocm::grouped_verifier_hc_ffn
{
namespace detail
{
    const void *getHCFFNVerifierKernelShardQ40(int hc_cb, int sh_gu, int sh_dn, int r_gu, int r_dn, int compact_tier) noexcept;
    const void *getHCFFNVerifierKernelShardQ45a(int sh_gu, int sh_dn, int r_gu, int r_dn, int compact_tier) noexcept;
    const void *getHCFFNVerifierKernelShardQ45b(int sh_gu, int sh_dn, int r_gu, int r_dn, int compact_tier) noexcept;
    const void *getHCFFNVerifierKernelShardQ6(int sh_gu, int sh_dn, int r_gu, int r_dn, int compact_tier) noexcept;
    const void *getHCFFNVerifierKernelShardIQa(int sh_gu, int sh_dn, int r_gu, int r_dn, int compact_tier) noexcept;
    const void *getHCFFNVerifierKernelShardIQb(int sh_gu, int sh_dn, int r_gu, int r_dn, int compact_tier) noexcept;
    const void *getHCFFNVerifierKernelShardIQ4NL(int hc_cb, int sh_gu, int sh_dn, int r_gu, int r_dn, int compact_tier) noexcept;
    const void *getHCFFNVerifierKernelShardIQc(int sh_gu, int sh_dn, int r_gu, int r_dn, int compact_tier) noexcept;
    const void *getHCFFNVerifierM1Q8KernelFast() noexcept;
    const void *getHCFFNVerifierM1TP4FP16RouterQ8KernelFast() noexcept;
    const void *getHCFFNVerifierM1TP4FP32RouterQ8KernelFast() noexcept;
    const void *getHCFFNVerifierM1TP4Qwen4KernelFast(bool router_fp16, int r_gu, int r_dn) noexcept;
    const void *getHCFFNVerifierM1SingleQwen4KernelFast(bool router_fp16, int r_gu, int r_dn) noexcept;
    bool isHCFFNVerifierM1TP4Qwen4KernelFast(const void *fn) noexcept;
    const void *getHCFFNVerifierM1Qwen4FlexLowKernel(int fr, int r_gu, int r_dn) noexcept;
    bool isHCFFNVerifierM1TP4Qwen4FlexLowKernel(const void *fn) noexcept;
    const void *getHCFFNVerifierM1Qwen4FlexMidAKernel(int fr, int r_gu, int r_dn) noexcept;
    bool isHCFFNVerifierM1TP4Qwen4FlexMidAKernel(const void *fn) noexcept;
    const void *getHCFFNVerifierM1Qwen4FlexMidBKernel(int fr, int r_gu, int r_dn) noexcept;
    bool isHCFFNVerifierM1TP4Qwen4FlexMidBKernel(const void *fn) noexcept;
    const void *getHCFFNVerifierKernelShardFlexIQ12(int r_gu, int r_dn) noexcept;
    const void *getHCFFNVerifierKernelShardFlexIQ23(int r_gu, int r_dn) noexcept;
    const void *getHCFFNVerifierKernelShardFlexQ48(int r_gu, int r_dn) noexcept;
    const void *getHCFFNVerifierM1Q4KernelFast() noexcept;
    const void *getHCFFNVerifierKernelShardFloat(bool floating_routed) noexcept;
    const void *getHCFFNVerifierKernelShardGen() noexcept;
} // namespace detail

namespace
{
    using namespace grouped_verifier;

    [[nodiscard]] int singleCodebookFromMask(std::uint64_t mask) noexcept
    {
        if (mask == 0u || (mask & (mask - 1u)) != 0u)
            return -1;
        return std::countr_zero(mask);
    }

    const void *selectHCFFNVerifierKernel(
        const GroupedVerifierHCFFNInvocation &inv,
        int arch_major,
        int warp_size,
        int cu_count,
        bool &needs_iq,
        bool &uses_compat) noexcept
    {
        needs_iq = false;
        uses_compat = false;
        const bool floating_routed = deviceMoEWeightFormatIsFloating(inv.routed_weight_format);
        const bool has_floating_main =
            floating_routed ||
            (inv.hc.hc_down.encoding != WeightEncoding::NativeQuantised) ||
            (inv.hc.hc_up.encoding != WeightEncoding::NativeQuantised) ||
            (!inv.hc.two_term_up) ||
            (inv.shared_gate.encoding != WeightEncoding::NativeQuantised) ||
            (inv.shared_up.encoding != WeightEncoding::NativeQuantised) ||
            (inv.shared_down.encoding != WeightEncoding::NativeQuantised);
        if (has_floating_main)
        {
            needs_iq = true;
            return detail::getHCFFNVerifierKernelShardFloat(floating_routed);
        }
        const bool inj_ok =
            inv.hc.injection.encoding != WeightEncoding::NativeQuantised ||
            inv.hc.injection.quantised.codebook_id == 19;
        const int hcd = inv.hc.hc_down.quantised.codebook_id;
        const int hcu = inv.hc.hc_up.quantised.codebook_id;
        const int sh_g = inv.shared_gate.quantised.codebook_id;
        const int sh_u = inv.shared_up.quantised.codebook_id;
        const int sh_d = inv.shared_down.quantised.codebook_id;
        constexpr int kMixedIQ2S_IQ2XXS = 1013;
        constexpr std::uint64_t kMaskIQ2S_IQ2XXS = (std::uint64_t{1} << 13) | (std::uint64_t{1} << 15);
        const int r_gu = (inv.routed_gate_up_codebook_mask == kMaskIQ2S_IQ2XXS)
            ? kMixedIQ2S_IQ2XXS
            : singleCodebookFromMask(inv.routed_gate_up_codebook_mask);
        const int r_dn = singleCodebookFromMask(inv.routed_down_codebook_mask);

        const std::size_t iq_bytes = (r_gu == 12) ? (256u * sizeof(std::uint32_t))
                                   : (r_gu == 13) ? (1024u * sizeof(std::uint64_t))
                                   : (r_gu == 14) ? (512u * sizeof(std::uint64_t))
                                   : (r_gu == 15) ? (256u * sizeof(std::uint64_t))
                                   : (r_gu == kMixedIQ2S_IQ2XXS) ? (1024u * sizeof(std::uint64_t))
                                   : 0u;
        const std::size_t lds_mixed_bytes =
            align64(static_cast<std::size_t>(inv.row_capacity) * static_cast<std::size_t>(inv.hc.hidden)) +
            align64(static_cast<std::size_t>(inv.row_capacity) * static_cast<std::size_t>(inv.hc.hidden >> 5) * sizeof(float2)) +
            align64(iq_bytes);
        const bool lds_fits = (lds_mixed_bytes + 4096u <= 64000u);

        const bool inj_m1q8_ok =
            (inv.hc.injection.encoding == WeightEncoding::Absent) ||
            (inv.hc.injection.encoding == WeightEncoding::NativeQuantised &&
             inv.hc.injection.quantised.codebook_id == 19 &&
             inv.hc.injection.n == 4 && inv.hc.injection.k == 10240 &&
             inv.hc.injection.k_partitions == 16) ||
            (inv.hc.injection.encoding == WeightEncoding::FP32 &&
             inv.hc.injection.n == 4 && inv.hc.injection.k == 10240);
        if (arch_major == 9 && warp_size == 64 && cu_count == 60 &&
            inv.row_capacity == 1 &&
            inv.hc.hidden == 2560 && inv.hc.low_rank == 320 &&
            hcd == 19 && hcu == 19 &&
            inv.hc.hc_down.k_partitions == 16 && inv.hc.hc_up.k_partitions == 1 &&
            inj_m1q8_ok &&
            inv.num_experts == 512 && inv.top_k == 10 &&
            (inv.router_weights.encoding == WeightEncoding::FP16 ||
             inv.router_weights.encoding == WeightEncoding::FP32) &&
            inv.router_weights.n == 512 && inv.router_weights.k == 2560 &&
            inv.shared_gate_inp != nullptr &&
            sh_g == 19 && sh_u == 19 && sh_d == 19 &&
            ((r_gu == 19 && r_dn == 19) || (r_gu == 0 && r_dn == 0)) &&
            (inv.routed_intermediate == 160 || inv.routed_intermediate == 320 || inv.routed_intermediate == 640) &&
            (inv.shared_intermediate == 160 || inv.shared_intermediate == 320 || inv.shared_intermediate == 640) &&
            inv.routed_gate_k_partitions == 16 && inv.routed_up_k_partitions == 16 &&
            inv.routed_down_k_partitions >= 1 && inv.routed_down_k_partitions <= 16 &&
            inv.shared_gate.k_partitions == 16 && inv.shared_up.k_partitions == 16 &&
            inv.shared_down.k_partitions >= 1 && inv.shared_down.k_partitions <= 16)
        {
            if (r_gu == 19 && r_dn == 19 &&
                inv.routed_intermediate == 160 && inv.shared_intermediate == 160 &&
                (inv.router_weights.encoding == WeightEncoding::FP16 ||
                 inv.router_weights.encoding == WeightEncoding::FP32) &&
                (inv.routed_down_k_partitions == 1 || inv.routed_down_k_partitions >= 5) &&
                (inv.shared_down.k_partitions == 1 || inv.shared_down.k_partitions >= 5))
            {
                return (inv.router_weights.encoding == WeightEncoding::FP16)
                           ? detail::getHCFFNVerifierM1TP4FP16RouterQ8KernelFast()
                           : detail::getHCFFNVerifierM1TP4FP32RouterQ8KernelFast();
            }
            return (r_gu == 0) ? detail::getHCFFNVerifierM1Q4KernelFast()
                               : detail::getHCFFNVerifierM1Q8KernelFast();
        }

        const bool inj_m1q4_ok =
            (inv.hc.injection.encoding == WeightEncoding::Absent) ||
            (inv.hc.injection.encoding == WeightEncoding::NativeQuantised &&
             inv.hc.injection.quantised.codebook_id == 19 &&
             inv.hc.injection.n == 4 && inv.hc.injection.k == 8192 &&
             inv.hc.injection.k_partitions == 16) ||
            (inv.hc.injection.encoding == WeightEncoding::FP32 &&
             inv.hc.injection.n == 4 && inv.hc.injection.k == 8192);
        const auto isQ4568 = [](int cb) noexcept {
            return cb == 5 || cb == 7 || cb == 8 || cb == 19;
        };
        if (arch_major == 9 && warp_size == 64 && cu_count == 60 &&
            inv.row_capacity == 1 &&
            inv.hc.hidden == 2048 && inv.hc.low_rank == 256 &&
            hcd == 19 && isQ4568(hcu) &&
            inv.hc.hc_down.k_partitions == 16 && inv.hc.hc_up.k_partitions == 1 &&
            inj_m1q4_ok &&
            inv.num_experts == 256 && inv.top_k == 8 &&
            (inv.router_weights.encoding == WeightEncoding::FP16 ||
             inv.router_weights.encoding == WeightEncoding::FP32) &&
            inv.router_weights.n == 256 && inv.router_weights.k == 2048 &&
            inv.shared_gate_inp != nullptr &&
            isQ4568(sh_g) && isQ4568(sh_u) && isQ4568(sh_d) &&
            ((inv.routed_intermediate == 128 && inv.shared_intermediate == 128 &&
              (inv.routed_down_k_partitions == 1 || inv.routed_down_k_partitions >= 4) &&
              (inv.shared_down.k_partitions == 1 || inv.shared_down.k_partitions >= 4)) ||
             (inv.routed_intermediate == 512 && inv.shared_intermediate == 512 &&
              !inv.inline_out_peer_push_enabled &&
              (inv.routed_down_k_partitions == 1 || inv.routed_down_k_partitions == 16) &&
              (inv.shared_down.k_partitions == 1 || inv.shared_down.k_partitions == 16))) &&
            inv.routed_gate_k_partitions == 16 && inv.routed_up_k_partitions == 16 &&
            inv.shared_gate.k_partitions == 16 && inv.shared_up.k_partitions == 16)
        {
            if (hcu == 19 && sh_g == 19 && sh_u == 19 && sh_d == 19)
            {
                const bool rfp16 = (inv.router_weights.encoding == WeightEncoding::FP16);
                if (const void *q4_fn = (inv.routed_intermediate == 128)
                        ? detail::getHCFFNVerifierM1TP4Qwen4KernelFast(rfp16, r_gu, r_dn)
                        : detail::getHCFFNVerifierM1SingleQwen4KernelFast(rfp16, r_gu, r_dn))
                {
                    return q4_fn;
                }
            }
            const int fr = inv.routed_intermediate;
            const void *flex_m1 = detail::getHCFFNVerifierM1Qwen4FlexLowKernel(fr, r_gu, r_dn);
            if (!flex_m1) flex_m1 = detail::getHCFFNVerifierM1Qwen4FlexMidAKernel(fr, r_gu, r_dn);
            if (!flex_m1) flex_m1 = detail::getHCFFNVerifierM1Qwen4FlexMidBKernel(fr, r_gu, r_dn);
            if (flex_m1)
            {
                needs_iq = true;
                return flex_m1;
            }
        }

        const bool inj_compact8_ok =
            (inv.hc.injection.encoding == WeightEncoding::Absent) ||
            (inv.hc.injection.encoding == WeightEncoding::FP32 &&
             inv.hc.injection.n == 4 && inv.hc.injection.k == 10240);
        const bool compact8 =
            (arch_major == 9 && warp_size == 64 && cu_count == 60) &&
            (inv.row_capacity >= 1 && inv.row_capacity <= 8) &&
            (inv.hc.hidden == 2560 && inv.hc.low_rank == 320 && inv.hc.hc_down.k_partitions == 16) &&
            (inv.hc.optional_read_logits_omittable || inv.hc.read_logits_out == nullptr) &&
            inj_compact8_ok &&
            (inv.num_experts == 512 && inv.top_k == 10) &&
            (inv.router_weights.encoding == WeightEncoding::FP16 &&
             inv.router_weights.n == 512 && inv.router_weights.k == 2560) &&
            (inv.shared_gate_inp != nullptr) &&
            (inv.routed_intermediate > 0 && inv.routed_intermediate <= 256 &&
             inv.shared_intermediate > 0 && inv.shared_intermediate <= 256) &&
            (inv.routed_gate_k_partitions >= 10 && inv.routed_gate_k_partitions <= 16 &&
             inv.routed_gate_k_partitions == inv.routed_up_k_partitions) &&
            (inv.shared_gate.k_partitions >= 10 && inv.shared_gate.k_partitions <= 16 &&
             inv.shared_gate.k_partitions == inv.shared_up.k_partitions) &&
            (inv.routed_down_k_partitions >= (inv.routed_intermediate >> 5)) &&
            (inv.shared_down.k_partitions >= (inv.shared_intermediate >> 5));

        const bool inj_compact16_ok =
            (inv.hc.injection.encoding == WeightEncoding::Absent) ||
            (inv.hc.injection.encoding == WeightEncoding::FP32 &&
             inv.hc.injection.n == 4 && inv.hc.injection.k == 10240) ||
            (inv.hc.injection.encoding == WeightEncoding::NativeQuantised &&
             inv.hc.injection.quantised.codebook_id == 19 &&
             inv.hc.injection.n == 4 && inv.hc.injection.k == 10240 &&
             inv.hc.injection.k_partitions == 16);
        const bool compact16 =
            (arch_major == 9 && warp_size == 64 && cu_count == 60) &&
            (inv.row_capacity >= 9 && inv.row_capacity <= 16) &&
            (inv.hc.hidden == 2560 && inv.hc.low_rank == 320 && inv.hc.hc_down.k_partitions == 16) &&
            (inv.hc.optional_read_logits_omittable || inv.hc.read_logits_out == nullptr) &&
            inj_compact16_ok &&
            (inv.num_experts == 512 && inv.top_k == 10) &&
            (inv.router_weights.encoding == WeightEncoding::FP16 &&
             inv.router_weights.n == 512 && inv.router_weights.k == 2560) &&
            (inv.shared_gate_inp != nullptr) &&
            (inv.routed_intermediate == 160 && inv.shared_intermediate == 160) &&
            (inv.routed_gate_k_partitions == 16 && inv.routed_up_k_partitions == 16) &&
            (inv.shared_gate.k_partitions == 16 && inv.shared_up.k_partitions == 16) &&
            (inv.routed_down_k_partitions >= 5 && inv.shared_down.k_partitions >= 5) &&
            (sh_g == 19 || (sh_g == 8 &&
                            ((inv.shared_gate.quantised.metadata_layout & 0x80u) != 0u) &&
                            ((inv.shared_up.quantised.metadata_layout & 0x80u) != 0u)));
        const int compact_tier = compact8 ? 1 : (compact16 ? 2 : 0);

        if (inj_ok && lds_fits && (hcd == 19 || hcd == 4 || hcd == 7 || hcd == 5 || hcd == 8) && hcd == hcu && sh_g == sh_u && r_gu >= 0 && r_dn >= 0)
        {
            if (hcd == 4)
            {
                if (const void *fn = detail::getHCFFNVerifierKernelShardIQ4NL(hcd, sh_g, sh_d, r_gu, r_dn, compact_tier))
                    return fn;
            }
            else if (hcd == 7 || hcd == 5 || hcd == 8)
            {
                if (const void *fn = detail::getHCFFNVerifierKernelShardQ40(hcd, sh_g, sh_d, r_gu, r_dn, compact_tier))
                    return fn;
            }
            else
            {
                if (const void *fn = detail::getHCFFNVerifierKernelShardQ40(hcd, sh_g, sh_d, r_gu, r_dn, compact_tier))
                    return fn;
                if (const void *fn = detail::getHCFFNVerifierKernelShardQ45a(sh_g, sh_d, r_gu, r_dn, compact_tier))
                    return fn;
                if (const void *fn = detail::getHCFFNVerifierKernelShardQ45b(sh_g, sh_d, r_gu, r_dn, compact_tier))
                    return fn;
                if (const void *fn = detail::getHCFFNVerifierKernelShardQ6(sh_g, sh_d, r_gu, r_dn, compact_tier))
                    return fn;
                if (const void *fn = detail::getHCFFNVerifierKernelShardIQ4NL(hcd, sh_g, sh_d, r_gu, r_dn, compact_tier))
                    return fn;
                if (const void *fn = detail::getHCFFNVerifierKernelShardIQa(sh_g, sh_d, r_gu, r_dn, compact_tier))
                {
                    needs_iq = true;
                    return fn;
                }
                if (const void *fn = detail::getHCFFNVerifierKernelShardIQb(sh_g, sh_d, r_gu, r_dn, compact_tier))
                {
                    needs_iq = true;
                    return fn;
                }
                if (const void *fn = detail::getHCFFNVerifierKernelShardIQc(sh_g, sh_d, r_gu, r_dn, compact_tier))
                {
                    needs_iq = true;
                    return fn;
                }
            }
        }
        const bool inj_flex_ok =
            inv.hc.injection.encoding != WeightEncoding::NativeQuantised ||
            isQ4568(inv.hc.injection.quantised.codebook_id);
        if (inj_flex_ok &&
            isQ4568(hcd) && isQ4568(hcu) &&
            isQ4568(sh_g) && isQ4568(sh_u) && isQ4568(sh_d) &&
            r_gu >= 0 && r_dn >= 0)
        {
            const void *flex_fn = detail::getHCFFNVerifierKernelShardFlexIQ12(r_gu, r_dn);
            if (!flex_fn) flex_fn = detail::getHCFFNVerifierKernelShardFlexIQ23(r_gu, r_dn);
            if (!flex_fn) flex_fn = detail::getHCFFNVerifierKernelShardFlexQ48(r_gu, r_dn);
            if (flex_fn)
            {
                needs_iq = true;
                return flex_fn;
            }
        }
        needs_iq = true;
        uses_compat = true;
        return detail::getHCFFNVerifierKernelShardGen();
    }
} // namespace

bool isROCmHCFFNM1TP4InlinePeerPushKernel(const void *fn) noexcept
{
    return fn != nullptr &&
           (fn == detail::getHCFFNVerifierM1TP4FP16RouterQ8KernelFast() ||
            fn == detail::getHCFFNVerifierM1TP4FP32RouterQ8KernelFast() ||
            fn == detail::getHCFFNVerifierKernelShardFloat(false) ||
            fn == detail::getHCFFNVerifierKernelShardFloat(true) ||
            detail::isHCFFNVerifierM1TP4Qwen4KernelFast(fn) ||
            detail::isHCFFNVerifierM1TP4Qwen4FlexLowKernel(fn) ||
            detail::isHCFFNVerifierM1TP4Qwen4FlexMidAKernel(fn) ||
            detail::isHCFFNVerifierM1TP4Qwen4FlexMidBKernel(fn));
}

const void *resolveROCmGroupedVerifierHCFFNKernel(
    const GroupedVerifierHCFFNInvocation &invocation,
    int arch_major,
    int warp_size,
    int cu_count,
    bool &needs_iq,
    bool &uses_compat) noexcept
{
    return selectHCFFNVerifierKernel(invocation, arch_major, warp_size, cu_count, needs_iq, uses_compat);
}

std::size_t groupedVerifierHCFFNScratchBytes(
    int row_capacity,
    int hidden,
    int low_rank,
    int num_experts,
    int top_k,
    int routed_intermediate,
    int shared_intermediate,
    bool floating_routed,
    bool floating_shared) noexcept
{
    const std::size_t m = static_cast<std::size_t>(row_capacity > 0 ? row_capacity : 1);
    const std::size_t h = static_cast<std::size_t>(hidden > 0 ? hidden : 64);
    const std::size_t e = static_cast<std::size_t>(num_experts > 0 ? num_experts : 1);
    const std::size_t tk = static_cast<std::size_t>(top_k > 0 ? top_k : 1);
    const std::size_t slots = m * tk;
    const std::size_t fr = static_cast<std::size_t>(routed_intermediate > 0 ? routed_intermediate : 32);
    const std::size_t fs = static_cast<std::size_t>(shared_intermediate > 0 ? shared_intermediate : 32);

    std::size_t off = hcPrefixScratchBytes(row_capacity, hidden, low_rank);
    off += align64(m * e * sizeof(float));
    off += align64(m * sizeof(float));
    off += align64(slots * sizeof(std::int32_t));
    off += align64(slots * sizeof(float));
    off += align64(slots * sizeof(std::uint8_t));
    off += align64(sizeof(std::uint32_t));
    off += align64(slots * sizeof(std::int32_t));
    off += align64(slots * sizeof(std::int32_t));
    off += align64(slots * m * sizeof(std::int16_t));
    off += align64(slots * fr * sizeof(std::int8_t));
    off += align64(slots * (fr / 32u) * sizeof(float2));
    off += align64(m * fs * sizeof(std::int8_t));
    off += align64(m * (fs / 32u) * sizeof(float2));
    off += align64(m * h * sizeof(float));
    if (floating_routed)
        off += align64(slots * fr * sizeof(float));
    if (floating_shared)
        off += align64(m * fs * sizeof(float));
    return off;
}

hipError_t prepareROCmGroupedVerifierHCFFN(
    const GroupedVerifierHCFFNInvocation &invocation,
    int device_ordinal,
    GroupedVerifierHCFFNAdmission &admission) noexcept
{
    if (device_ordinal < 0 || invocation.row_capacity < 1 || invocation.row_capacity > kMaxRows ||
        invocation.hc.hidden <= 0 || (invocation.hc.hidden % 64) != 0 ||
        invocation.hc.low_rank <= 0 || (invocation.hc.low_rank % 32) != 0 ||
        invocation.num_experts <= 0 || invocation.num_experts > 512 ||
        invocation.top_k <= 0 || invocation.top_k > 16 ||
        invocation.routed_intermediate <= 0 || (invocation.routed_intermediate % 32) != 0 ||
        invocation.shared_intermediate <= 0 || (invocation.shared_intermediate % 32) != 0 ||
        !invocation.runtime_layer || !invocation.combined_out || !invocation.route_partials ||
        !invocation.scratch ||
        invocation.scratch_bytes < groupedVerifierHCFFNScratchBytes(
            invocation.row_capacity, invocation.hc.hidden, invocation.hc.low_rank,
            invocation.num_experts, invocation.top_k,
            invocation.routed_intermediate, invocation.shared_intermediate,
            deviceMoEWeightFormatIsFloating(invocation.routed_weight_format),
            invocation.shared_down.encoding != WeightEncoding::NativeQuantised))
    {
        return hipErrorInvalidValue;
    }

    int prev_device = -1;
    (void)hipGetDevice(&prev_device);
    hipError_t st = hipSetDevice(device_ordinal);
    if (st != hipSuccess)
        return st;

    int cu_count = 0;
    int warp_size = 0;
    int arch_major = 0;
    try
    {
        const auto &hw = llaminar2::rocmHardwareMetadata().at(device_ordinal);
        cu_count = hw.compute_units;
        warp_size = hw.native_wave_width;
        arch_major = llaminar2::rocmHardwareArchMajor(hw);
        st = (cu_count > 0 && warp_size > 0) ? hipSuccess : hipErrorInvalidDevice;
    }
    catch (...)
    {
        st = hipErrorInvalidDevice;
    }

    bool needs_iq = false;
    bool uses_compat = false;
    const void *fn = (st == hipSuccess && cu_count > 0)
        ? selectHCFFNVerifierKernel(invocation, arch_major, warp_size, cu_count, needs_iq, uses_compat)
        : nullptr;
    if (fn && uses_compat)
    {
        llaminar2::kernels::warnGeneralCompatDispatch(
            "ROCmGroupedVerifierHCFFN",
            llaminar2::kernels::formatCompatDeviceLabel("ROCm", device_ordinal),
            "hc=(" + std::to_string(invocation.hc.hc_down.quantised.codebook_id) + "," +
                std::to_string(invocation.hc.hc_up.quantised.codebook_id) + ") sh=(" +
                std::to_string(invocation.shared_gate.quantised.codebook_id) + "," +
                std::to_string(invocation.shared_up.quantised.codebook_id) + "," +
                std::to_string(invocation.shared_down.quantised.codebook_id) + ") gu=" +
                llaminar2::kernels::formatCompatHexMask(invocation.routed_gate_up_codebook_mask) +
                " dn=" + llaminar2::kernels::formatCompatHexMask(invocation.routed_down_codebook_mask));
        llaminar2::PerfStatsCollector::Tags tags;
        tags.emplace("hc_down_cb", std::to_string(invocation.hc.hc_down.quantised.codebook_id));
        tags.emplace("sh_gate_cb", std::to_string(invocation.shared_gate.quantised.codebook_id));
        tags.emplace("sh_down_cb", std::to_string(invocation.shared_down.quantised.codebook_id));
        llaminar2::PerfStatsCollector::addCounter(
            "forward_graph",
            "rocm_grouped_verifier_hcffn_compat_codebook_dispatches",
            1.0,
            "prepare",
            "ROCm:" + std::to_string(device_ordinal),
            std::move(tags));
    }
    const int launch_threads = uses_compat ? kThreads : 1024;
    int max_blocks_per_cu = 0;
    if (st == hipSuccess && fn && cu_count > 0)
        st = hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_cu, fn, launch_threads, 0);
    if (prev_device >= 0 && prev_device != device_ordinal)
        (void)hipSetDevice(prev_device);
    if (!fn)
        return st != hipSuccess ? st : hipErrorInvalidDeviceFunction;
    if (st != hipSuccess || cu_count <= 0 || max_blocks_per_cu <= 0)
        return st != hipSuccess ? st : hipErrorLaunchOutOfResources;

    GroupedVerifierHCFFNInvocation bound = invocation;
    if (bound.hc.optional_read_logits_omittable && !uses_compat &&
        bound.hc.hc_up.encoding == WeightEncoding::NativeQuantised &&
        (bound.hc.hc_up.quantised.codebook_id == 19 || bound.hc.hc_up.quantised.codebook_id == 4) &&
        (bound.hc.low_rank >> 5) <= 10)
    {
        bound.hc.read_logits_out = nullptr;
    }
    if (needs_iq)
    {
        if (!rocmNativeEmbeddingIQTableView(device_ordinal, &bound.iq_tables))
            return hipErrorInvalidValue;
    }

    const unsigned cap_per_cu = uses_compat ? 4u : 1u;
    const unsigned per_cu = std::min(static_cast<unsigned>(max_blocks_per_cu), cap_per_cu);
    // Vega20 (gfx906 MI50, 4 SE x 15 CUs) MEC/SPI CWSR 59/60 SE-saturation deadlock guard:
    // reserve 1 CU/SE (56 = 4 x 14 CTAs) on MI50 when launching 1 WG/CU with cross-CTA barriers.
    const int usable_cus = (per_cu == 1u)
        ? llaminar2::rocmSafe1WGPerCUPersistentCUs(arch_major, warp_size, cu_count)
        : cu_count;
    const unsigned resident = static_cast<unsigned>(usable_cus) * per_cu;
    if (bound.inline_out_peer_push_enabled)
    {
        const auto &pp = bound.inline_out_peer_push;
        const std::size_t h_u = static_cast<std::size_t>(bound.hc.hidden);
        const std::size_t min_blocks = (h_u + 1023u) >> 10u;
        if (!isROCmHCFFNM1TP4InlinePeerPushKernel(fn) ||
            resident != static_cast<unsigned>(llaminar2::kROCmMI50Safe1WGPerCUPersistentGrid) ||
            launch_threads != 1024 ||
            bound.row_capacity != 1 || bound.live_rows != nullptr ||
            (bound.hc.hidden != 2560 && bound.hc.hidden != 2048) ||
            pp.endpoints == nullptr || pp.abort == nullptr ||
            pp.layout.participants != 4 || pp.layout.blocks < min_blocks ||
            pp.layout.bank_elements < h_u || pp.rank < 0 || pp.rank >= 4)
        {
            return hipErrorInvalidValue;
        }
    }
    admission.invocation = bound;
    admission.function = fn;
    admission.grid_blocks = std::max(1u, resident);
    admission.block_threads = static_cast<unsigned>(launch_threads);
    admission.device_ordinal = device_ordinal;
    admission.uses_general_compat_shard = uses_compat;
    return hipSuccess;
}

hipError_t launchROCmGroupedVerifierHCFFN(
    const GroupedVerifierHCFFNAdmission &admission,
    hipStream_t stream) noexcept
{
    if (!admission.function || admission.grid_blocks == 0u ||
        reinterpret_cast<std::uintptr_t>(stream) <= 2u)
    {
        return hipErrorInvalidValue;
    }
    GroupedVerifierHCFFNInvocation inv = admission.invocation;
    void *args[] = {&inv};
    return hipLaunchKernel(
        admission.function,
        dim3(admission.grid_blocks, 1u, 1u),
        dim3(admission.block_threads, 1u, 1u),
        args,
        0u,
        stream);
}

} // namespace llaminar2::rocm::grouped_verifier_hc_ffn
