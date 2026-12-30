/**
 * @file RetainedCPUMoEHelpers.h
 * @brief Shared register-resident route-fold + SharedExpertGate helpers and
 *        SSD-backed streaming micro-wave StandaloneMoE subwave plan builders
 *        for Qwen4Exp / QFN retained CPU megakernels (M=1, Grouped Verifier, MTP0, Prefill).
 */
#pragma once

#include "execution/moe/CpuRoutedExpertStorageCache.h"
#include "kernels/cpu/CPURetainedTeamBarrier.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedGemmKernel.h"
#include "kernels/cpu/primitives/VectorPrimitives.h"
#include "tensors/NativeQuantisedFormatInfo.h"
#include "utils/CPUFeatures.h"
#include "utils/OpenMPUtils.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <span>
#include <omp.h>

#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace llaminar2::cpu::qwen4exp_moe
{

/**
 * @brief Register-resident weighted route accumulation across ascending route slots
 *        `[0, top_k)` with optional fused SharedExpertGate + combine in one pass.
 *
 * Accumulates `acc[c] = sum_{r=0}^{top_k-1} route_weights[r] * route_ptrs[r][c]` in
 * exact ascending `r` order using fused multiply-add (0-ULP bit-identical to serial
 * `std::fill_n` + `top_k` calls to `primitives::vec_axpy` + `applySharedGateAddSlice`),
 * eliminating `(top_k - 1)` redundant read-modify-write passes over `routed_out`.
 *
 * @param route_ptrs     Pointers to each route's `[len]` output slice (`route_ptrs[r] == nullptr` is skipped).
 * @param route_weights  Per-route scalar gate weights (`top_k` entries).
 * @param top_k          Number of routes (`<= 16`).
 * @param routed_out     Destination slice for the weighted routed sum (`[len]`).
 * @param shared_out     Optional shared-expert slice (`[len]`), updated in-place to `shared_gate * shared_out` when `combined_out != nullptr`.
 * @param combined_out   Optional combined destination (`routed_out + shared_gate * shared_out`, `[len]`).
 * @param shared_gate    Scalar shared-expert sigmoid gate.
 * @param len            Number of floats in this column strip (typically 64, or tail `< 64`).
 * @param isa            Active runtime ISA level.
 */
inline void fusedWeightedRouteFoldAndSharedGateSlice(
    const float *const *route_ptrs,
    const float *route_weights,
    int top_k,
    float *routed_out,
    float *shared_out,
    float *combined_out,
    float shared_gate,
    int len,
    ISALevel isa) noexcept
{
    int j = 0;
#if defined(__AVX512F__)
    if (isa >= ISALevel::AVX512)
    {
        for (; j + 64 <= len; j += 64)
        {
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            __m512 acc2 = _mm512_setzero_ps();
            __m512 acc3 = _mm512_setzero_ps();
            for (int r = 0; r < top_k; ++r)
            {
                const float *src = route_ptrs[r];
                if (!src)
                    continue;
                const __m512 vw = _mm512_set1_ps(route_weights[r]);
                acc0 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(src + j + 0), acc0);
                acc1 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(src + j + 16), acc1);
                acc2 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(src + j + 32), acc2);
                acc3 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(src + j + 48), acc3);
            }
            _mm512_storeu_ps(routed_out + j + 0, acc0);
            _mm512_storeu_ps(routed_out + j + 16, acc1);
            _mm512_storeu_ps(routed_out + j + 32, acc2);
            _mm512_storeu_ps(routed_out + j + 48, acc3);
            if (combined_out && shared_out)
            {
                const __m512 vg = _mm512_set1_ps(shared_gate);
                const __m512 g0 = _mm512_mul_ps(vg, _mm512_loadu_ps(shared_out + j + 0));
                const __m512 g1 = _mm512_mul_ps(vg, _mm512_loadu_ps(shared_out + j + 16));
                const __m512 g2 = _mm512_mul_ps(vg, _mm512_loadu_ps(shared_out + j + 32));
                const __m512 g3 = _mm512_mul_ps(vg, _mm512_loadu_ps(shared_out + j + 48));
                _mm512_storeu_ps(shared_out + j + 0, g0);
                _mm512_storeu_ps(shared_out + j + 16, g1);
                _mm512_storeu_ps(shared_out + j + 32, g2);
                _mm512_storeu_ps(shared_out + j + 48, g3);
                _mm512_storeu_ps(combined_out + j + 0, _mm512_add_ps(acc0, g0));
                _mm512_storeu_ps(combined_out + j + 16, _mm512_add_ps(acc1, g1));
                _mm512_storeu_ps(combined_out + j + 32, _mm512_add_ps(acc2, g2));
                _mm512_storeu_ps(combined_out + j + 48, _mm512_add_ps(acc3, g3));
            }
        }
        for (; j + 16 <= len; j += 16)
        {
            __m512 acc = _mm512_setzero_ps();
            for (int r = 0; r < top_k; ++r)
            {
                const float *src = route_ptrs[r];
                if (!src)
                    continue;
                acc = _mm512_fmadd_ps(_mm512_set1_ps(route_weights[r]), _mm512_loadu_ps(src + j), acc);
            }
            _mm512_storeu_ps(routed_out + j, acc);
            if (combined_out && shared_out)
            {
                const __m512 g = _mm512_mul_ps(_mm512_set1_ps(shared_gate), _mm512_loadu_ps(shared_out + j));
                _mm512_storeu_ps(shared_out + j, g);
                _mm512_storeu_ps(combined_out + j, _mm512_add_ps(acc, g));
            }
        }
    }
#endif
#if defined(__AVX2__)
    if (isa >= ISALevel::AVX2)
    {
        for (; j + 64 <= len; j += 64)
        {
            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps();
            __m256 a3 = _mm256_setzero_ps();
            __m256 a4 = _mm256_setzero_ps();
            __m256 a5 = _mm256_setzero_ps();
            __m256 a6 = _mm256_setzero_ps();
            __m256 a7 = _mm256_setzero_ps();
            for (int r = 0; r < top_k; ++r)
            {
                const float *src = route_ptrs[r];
                if (!src)
                    continue;
                const __m256 vw = _mm256_set1_ps(route_weights[r]);
                a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + j + 0), a0);
                a1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + j + 8), a1);
                a2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + j + 16), a2);
                a3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + j + 24), a3);
                a4 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + j + 32), a4);
                a5 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + j + 40), a5);
                a6 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + j + 48), a6);
                a7 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + j + 56), a7);
            }
            _mm256_storeu_ps(routed_out + j + 0, a0);
            _mm256_storeu_ps(routed_out + j + 8, a1);
            _mm256_storeu_ps(routed_out + j + 16, a2);
            _mm256_storeu_ps(routed_out + j + 24, a3);
            _mm256_storeu_ps(routed_out + j + 32, a4);
            _mm256_storeu_ps(routed_out + j + 40, a5);
            _mm256_storeu_ps(routed_out + j + 48, a6);
            _mm256_storeu_ps(routed_out + j + 56, a7);
            if (combined_out && shared_out)
            {
                const __m256 vg = _mm256_set1_ps(shared_gate);
                const __m256 g0 = _mm256_mul_ps(vg, _mm256_loadu_ps(shared_out + j + 0));
                const __m256 g1 = _mm256_mul_ps(vg, _mm256_loadu_ps(shared_out + j + 8));
                const __m256 g2 = _mm256_mul_ps(vg, _mm256_loadu_ps(shared_out + j + 16));
                const __m256 g3 = _mm256_mul_ps(vg, _mm256_loadu_ps(shared_out + j + 24));
                const __m256 g4 = _mm256_mul_ps(vg, _mm256_loadu_ps(shared_out + j + 32));
                const __m256 g5 = _mm256_mul_ps(vg, _mm256_loadu_ps(shared_out + j + 40));
                const __m256 g6 = _mm256_mul_ps(vg, _mm256_loadu_ps(shared_out + j + 48));
                const __m256 g7 = _mm256_mul_ps(vg, _mm256_loadu_ps(shared_out + j + 56));
                _mm256_storeu_ps(shared_out + j + 0, g0);
                _mm256_storeu_ps(shared_out + j + 8, g1);
                _mm256_storeu_ps(shared_out + j + 16, g2);
                _mm256_storeu_ps(shared_out + j + 24, g3);
                _mm256_storeu_ps(shared_out + j + 32, g4);
                _mm256_storeu_ps(shared_out + j + 40, g5);
                _mm256_storeu_ps(shared_out + j + 48, g6);
                _mm256_storeu_ps(shared_out + j + 56, g7);
                _mm256_storeu_ps(combined_out + j + 0, _mm256_add_ps(a0, g0));
                _mm256_storeu_ps(combined_out + j + 8, _mm256_add_ps(a1, g1));
                _mm256_storeu_ps(combined_out + j + 16, _mm256_add_ps(a2, g2));
                _mm256_storeu_ps(combined_out + j + 24, _mm256_add_ps(a3, g3));
                _mm256_storeu_ps(combined_out + j + 32, _mm256_add_ps(a4, g4));
                _mm256_storeu_ps(combined_out + j + 40, _mm256_add_ps(a5, g5));
                _mm256_storeu_ps(combined_out + j + 48, _mm256_add_ps(a6, g6));
                _mm256_storeu_ps(combined_out + j + 56, _mm256_add_ps(a7, g7));
            }
        }
        for (; j + 8 <= len; j += 8)
        {
            __m256 acc = _mm256_setzero_ps();
            for (int r = 0; r < top_k; ++r)
            {
                const float *src = route_ptrs[r];
                if (!src)
                    continue;
                acc = _mm256_fmadd_ps(_mm256_set1_ps(route_weights[r]), _mm256_loadu_ps(src + j), acc);
            }
            _mm256_storeu_ps(routed_out + j, acc);
            if (combined_out && shared_out)
            {
                const __m256 g = _mm256_mul_ps(_mm256_set1_ps(shared_gate), _mm256_loadu_ps(shared_out + j));
                _mm256_storeu_ps(shared_out + j, g);
                _mm256_storeu_ps(combined_out + j, _mm256_add_ps(acc, g));
            }
        }
    }
#endif
    if (j < len)
    {
        const int rem = len - j;
        std::fill_n(routed_out + j, rem, 0.0f);
        for (int r = 0; r < top_k; ++r)
        {
            const float *src = route_ptrs[r];
            if (!src)
                continue;
            primitives::vec_axpy(routed_out + j, src + j, route_weights[r], rem);
        }
        if (combined_out && shared_out)
        {
            for (int c = j; c < len; ++c)
            {
                const float g = shared_gate * shared_out[c];
                shared_out[c] = g;
                combined_out[c] = routed_out[c] + g;
            }
        }
    }
}

/**
 * @brief Return true when @p cache manages @p layer_idx and all routed Gate/Up/Down projections
 *        for that layer use NativeQuantised codebooks (compatible with `CPUNativeQuantisedGemmKernel`).
 */
inline bool isSSDRoutedLayerNativeQuantised(
    const CpuRoutedExpertStorageCache *cache,
    int layer_idx) noexcept
{
    if (!cache || layer_idx < 0 || !cache->managesLayer(layer_idx))
        return false;
    for (const auto &spec : cache->geometry().layers())
    {
        if (spec.layer_idx != layer_idx)
            continue;
        if (!spec.has_gate)
            return false;
        return native_quantised_formats::forQuantType(tensorTypeName(spec.gate_type)) != nullptr &&
               native_quantised_formats::forQuantType(tensorTypeName(spec.up_type)) != nullptr &&
               native_quantised_formats::forQuantType(tensorTypeName(spec.down_type)) != nullptr;
    }
    return false;
}

/**
 * @brief Build a `StandaloneMoEOneRowPlan` for a subwave of pinned SSD-backed expert triples.
 *
 * Maps each pinned expert back to its exact original route slot `slot_idx` in
 * `[0, top_k)` so its Down output writes directly to `routed_down_ptr + slot_idx * hidden`
 * and the terminal weighted route fold remains 0-ULP bit-identical to resident execution.
 */
inline bool prepareStandaloneMoESubwavePlan(
    cpu::native_quantised::CPUNativeQuantisedGemmKernel::StandaloneMoEOneRowPlan &plan,
    std::span<const PinnedRoutedExpertTriple> sub_triples,
    std::span<const int> selected_experts,
    const Q8_1Block *router_q8,
    float *routed_gate_ptr,
    float *routed_up_ptr,
    Q8_1Block *swiglu_q8,
    float *routed_down_ptr,
    int hidden,
    int intermediate,
    int workers,
    ISALevel isa,
    size_t splitk_partials_capacity,
    float swiglu_limit = 0.0f)
{
    using Kernel = cpu::native_quantised::CPUNativeQuantisedGemmKernel;
    using Desc = Kernel::BatchedPrequantizedProjectionDesc;
    constexpr size_t kMaxRoutes = Kernel::StandaloneMoEOneRowPlan::kMaxRoutes;

    if (sub_triples.empty() || !router_q8 || !routed_gate_ptr || !routed_up_ptr ||
        !swiglu_q8 || !routed_down_ptr)
        return false;

    const size_t act_blocks_per_route = static_cast<size_t>(intermediate) / Q8_1Block::BLOCK_SIZE;
    std::array<Desc, 2 * kMaxRoutes> gate_descs{};
    std::array<Desc, kMaxRoutes> down_descs{};
    size_t count = 0;

    for (const auto &triple : sub_triples)
    {
        auto *native_gate = dynamic_cast<Kernel *>(triple.gate);
        auto *native_up = dynamic_cast<Kernel *>(triple.up);
        auto *native_down = dynamic_cast<Kernel *>(triple.down);
        if (!native_gate || !native_up || !native_down)
            return false;

        // Match every route slot selecting this expert (handles deduplicated pins cleanly).
        for (size_t slot = 0; slot < selected_experts.size(); ++slot)
        {
            if (selected_experts[slot] != triple.expert_id)
                continue;
            if (count >= kMaxRoutes)
                return false;
            gate_descs[2u * count] = {
                .kernel = native_gate,
                .input_q8 = router_q8,
                .output = routed_gate_ptr + count * static_cast<size_t>(intermediate),
                .bias = nullptr,
                .rows = 1,
                .n = intermediate,
                .ldc = intermediate,
            };
            gate_descs[2u * count + 1u] = {
                .kernel = native_up,
                .input_q8 = router_q8,
                .output = routed_up_ptr + count * static_cast<size_t>(intermediate),
                .bias = nullptr,
                .rows = 1,
                .n = intermediate,
                .ldc = intermediate,
            };
            down_descs[count] = {
                .kernel = native_down,
                .input_q8 = swiglu_q8 + count * act_blocks_per_route,
                .output = routed_down_ptr + slot * static_cast<size_t>(hidden),
                .bias = nullptr,
                .rows = 1,
                .n = hidden,
                .ldc = hidden,
            };
            ++count;
        }
    }

    if (count == 0)
        return false;

    return Kernel::prepareStandaloneMoEOneRowPlan(
        plan,
        std::span<const Desc>(gate_descs.data(), 2u * count),
        std::span<const Desc>(down_descs.data(), count),
        hidden, intermediate, workers, isa, splitk_partials_capacity, swiglu_limit);
}

/**
 * @brief Kick off non-blocking SSD split acquisition (pin hits + enqueue demand misses +
 *        speculative L+1 prefetch) and prepare the Wave-0 `StandaloneMoEOneRowPlan` for hits.
 */
inline bool startSSDMoESplitAcquireAndPlanOneRow(
    CpuRoutedExpertStorageCache *cache,
    int layer_idx,
    const float *mixed_ptr,
    std::span<const int> selected_experts,
    const Q8_1Block *router_q8,
    float *routed_gate_ptr,
    float *routed_up_ptr,
    Q8_1Block *swiglu_q8,
    float *routed_down_ptr,
    int d_model,
    int intermediate,
    int workers,
    ISALevel isa,
    size_t splitk_cap,
    CpuRoutedExpertStorageCache::SplitExpertAcquisition &out_split,
    cpu::native_quantised::CPUNativeQuantisedGemmKernel::StandaloneMoEOneRowPlan &out_hit_plan,
    bool &out_has_hits,
    bool &out_has_misses,
    float swiglu_limit = 0.0f)
{
    out_has_hits = false;
    out_has_misses = false;
    if (!cache || layer_idx < 0 || selected_experts.empty())
        return false;

    std::array<int, 16> unique_ids{};
    size_t unique_count = 0;
    for (int eid : selected_experts)
    {
        bool seen = false;
        for (size_t j = 0; j < unique_count; ++j)
        {
            if (unique_ids[j] == eid)
            {
                seen = true;
                break;
            }
        }
        if (!seen && unique_count < unique_ids.size())
            unique_ids[unique_count++] = eid;
    }

    cache->observeLayerRouting(
        layer_idx, selected_experts.data(), /*rows=*/1,
        static_cast<int>(selected_experts.size()), CpuRoutedExpertAccessPhase::Decode);

    // Enqueue demand misses FIRST so speculative L+1 prefetch never stalls layer L demand.
    out_split = cache->acquireLayerExpertsSplit(
        layer_idx, std::span<const int>(unique_ids.data(), unique_count),
        CpuRoutedExpertAccessPhase::Decode);

    if (mixed_ptr)
        cache->prefetchSpeculativeFromHidden(layer_idx + 1, mixed_ptr, /*rows=*/1, d_model);

    out_has_hits = !out_split.ready_hits.empty();
    out_has_misses = !out_split.pending_misses.empty();
    if (!out_has_hits)
        return true;

    return prepareStandaloneMoESubwavePlan(
        out_hit_plan, out_split.ready_hits.experts(), selected_experts,
        router_q8, routed_gate_ptr, routed_up_ptr, swiglu_q8, routed_down_ptr,
        d_model, intermediate, workers, isa, splitk_cap, swiglu_limit);
}

/**
 * @brief Drain remaining SSD-backed M=1 routed expert misses outside any active OpenMP team
 *        using streaming `waitNextBatch()`, launching one `OMP_LAYER_PARALLEL` micro-wave per
 *        arriving batch and fusing the final weighted route fold + SharedExpertGate into the
 *        last micro-wave team (0-ULP bit-identical to resident decode).
 */
inline bool drainSSDMoEMicroWavesOneRow(
    CpuRoutedExpertStorageCache::PendingExpertBatch &pending_misses,
    std::span<const int> selected_experts,
    std::span<const float> selected_weights,
    const Q8_1Block *router_q8,
    float *routed_gate_ptr,
    float *routed_up_ptr,
    Q8_1Block *swiglu_q8,
    size_t swiglu_q8_count,
    float *routed_down_ptr,
    float *routed_out,
    float *shared_out_ptr,
    float *combined_out,
    float shared_gate_scalar,
    float *splitk_ptr,
    size_t splitk_cap,
    int d_model,
    int intermediate,
    ISALevel isa,
    float swiglu_limit = 0.0f)
{
    using Kernel = cpu::native_quantised::CPUNativeQuantisedGemmKernel;
    const int top_k = static_cast<int>(selected_experts.size());
    const int workers = std::max(1, omp_get_max_threads());

    while (!pending_misses.empty())
    {
        auto sub = pending_misses.waitNextBatch(2u, 8u);
        const bool is_final = pending_misses.empty();
        Kernel::StandaloneMoEOneRowPlan sub_plan{};
        const bool have_sub = !sub.empty();
        if (have_sub &&
            !prepareStandaloneMoESubwavePlan(
                sub_plan, sub.experts(), selected_experts, router_q8,
                routed_gate_ptr, routed_up_ptr, swiglu_q8, routed_down_ptr,
                d_model, intermediate, workers, isa, splitk_cap, swiglu_limit))
        {
            sub.release();
            return false;
        }
        std::atomic<bool> wave_ok{true};
        OMP_LAYER_PARALLEL({
            cpu::RetainedTeamBarrierScope bar_scope(&sub_plan);
            if (have_sub)
            {
                if (!Kernel::executePreparedStandaloneMoEOneRowInTeam(
                        sub_plan, std::span<Q8_1Block>(swiglu_q8, swiglu_q8_count),
                        splitk_ptr, splitk_cap))
                {
                    wave_ok.store(false, std::memory_order_relaxed);
                }
            }
            if (is_final && wave_ok.load(std::memory_order_relaxed))
            {
                constexpr int kStrip = 64;
                const int n_strips = (d_model + kStrip - 1) / kStrip;
                const int nt = std::max(1, omp_get_num_threads());
                const int tid = omp_get_thread_num();
                const int base = n_strips / nt;
                const int rem = n_strips % nt;
                const int extra = nt - rem;
                const int s_begin = tid * base + std::max(0, tid - extra);
                const int s_end = s_begin + base + (tid >= extra ? 1 : 0);
                for (int s = s_begin; s < s_end; ++s)
                {
                    const int off = s * kStrip;
                    const int len = std::min(kStrip, d_model - off);
                    const float *route_ptrs[16];
                    for (int r = 0; r < top_k; ++r)
                    {
                        route_ptrs[r] = routed_down_ptr +
                                        static_cast<size_t>(r) * static_cast<size_t>(d_model) + off;
                    }
                    fusedWeightedRouteFoldAndSharedGateSlice(
                        route_ptrs, selected_weights.data(), top_k,
                        routed_out + off,
                        combined_out ? (shared_out_ptr + off) : nullptr,
                        combined_out ? (combined_out + off) : nullptr,
                        shared_gate_scalar, len, isa);
                }
                cpu::retainedTeamBarrier();
            }
        });
        sub.release();
        if (!wave_ok.load(std::memory_order_relaxed))
            return false;
    }
    return true;
}

} // namespace llaminar2::cpu::qwen4exp_moe
