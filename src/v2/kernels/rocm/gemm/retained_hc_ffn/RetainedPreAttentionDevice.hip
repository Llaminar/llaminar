/**
 * @file RetainedPreAttentionDevice.hip
 * @brief Native retained fixed-shape POST/HC followed by original ordered Q8 projection.
 *
 * The original graph owns the tensors, row range, descriptor bank and persistent
 * scratch. This translation unit owns only the exact resident device entry
 * and its byte layout. Castagna ancestry and MIT terms accompany the body.
 */
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "CastagnaNativeWeightExport.h"
#include "kernels/rocm/gemm/RetainedPreAttentionDevice.h"
#include "backends/rocm/ROCmHardwareMetadata.h"
#include "kernels/common/NativeCooperativeKernel.cuh"
#include "kernels/rocm/moe/ROCmNativeRuntimeBankView.h"
#include "RuntimeNativeExpertTableView.hip.inc"
#include "CanonicalFFNQ8.h"
#include "kernels/common/DeviceNativeQuantisedContributionContract.h"
#include "kernels/common/MoEProjectionNumericalContract.h"
#include "kernels/rocm/common/ROCmSignedDot4.h"
#include "kernels/rocm/gemm/ROCmNativeQuantisedBlockMetadata.h"
#include "kernels/rocm/common/ROCmQ4PairedDot.h"
#include "kernels/qwen4exp/GPUBranchRMSNormBody.cuh"
#include "kernels/common/OriginalSingleQ8Block32.cuh"
#include "kernels/common/GPUHCDownPublication.cuh"
#include "kernels/common/QuantizedActivationOperandPrecision.h"
#include "kernels/rocm/gemm/ROCmNativeQuantisedDecodeEquivalentMath.h"
#include "kernels/rocm/gemm/ROCmQ8ResidualNativeDecode.cuh"
#include "kernels/rocm/moe/ROCmOriginalRouterPhase.hip.inc"
#include "kernels/common/FullNativeHCFFNBarrierLayout.h"
#include "kernels/rocm/gemm/ROCmResidentGridBarrier.cuh"
#include "kernels/rocm/gemm/ROCmFullNativeHCFFNPrefixBody.hip.inc"
#include "kernels/common/GeneralCompatDispatchWarning.h"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"
#include <algorithm>
#include <bit>
#include <type_traits>

extern "C" bool rocmNativeEmbeddingIQTableView(int device_ordinal, llaminar2::NativeEmbeddingIQTables *out);

namespace qfn_retained_m1_hc_ffn_device {
constexpr int E = 2560;
constexpr int HC = 4;
constexpr int K = HC * E;
constexpr int LR = 320;
constexpr int NT = 1024;

template<class T>
__device__ __forceinline__ T native_global_weight_read(const void* pointer)
{
    const auto* source = reinterpret_cast<const unsigned char __attribute__((address_space(1)))*>(
        reinterpret_cast<std::uintptr_t>(pointer));
    T value;
    __builtin_memcpy(&value, source, sizeof(T));
    return value;
}

__device__ __forceinline__ float4 native_nt_load_float4(const void* pointer)
{
    using RawGlobalFloat4 = float __attribute__((ext_vector_type(4)));
    const auto* src = reinterpret_cast<const RawGlobalFloat4 __attribute__((address_space(1)))*>(
        reinterpret_cast<std::uintptr_t>(pointer));
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
    const RawGlobalFloat4 v = __builtin_nontemporal_load(src);
#else
    const RawGlobalFloat4 v = *src;
#endif
    return make_float4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ void native_nt_store_float4(void* pointer, float x, float y, float z, float w)
{
    using RawGlobalFloat4 = float __attribute__((ext_vector_type(4)));
    auto* dst = reinterpret_cast<RawGlobalFloat4 __attribute__((address_space(1)))*>(
        reinterpret_cast<std::uintptr_t>(pointer));
    const RawGlobalFloat4 v{x, y, z, w};
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
    __builtin_nontemporal_store(v, dst);
#else
    *dst = v;
#endif
}

using ProbeProjection=llaminar2::rocm::pre_attention_probe::Projection;
using FullGDNChain=llaminar2::rocm::pre_attention_probe::FullGDNChain;
constexpr unsigned kMaxFullGDNVHeads = 48u;
constexpr unsigned kMaxFullGDNOutBlocks = kMaxFullGDNVHeads * 4u; // 48 * 128 / 32 = 192 blocks

/**
 * @brief 16-byte-aligned 48-byte Q8 activation block for bank-conflict-free ds_read_b128.
 *
 * Stride = 12 dwords eliminates 2-way LDS bank conflicts versus 40-byte CanonicalFFNQ8Block
 * and allows each half-wave to load 16 int8 activation codes in a single 128-bit LDS read.
 */
struct alignas(16) PreAttnQ8Block48
{
    union {
        std::int32_t qs[8];
        struct {
            int4 q0;
            int4 q1;
        };
    };
    float scale;
    std::int32_t sum_a;
    std::int32_t pad[2];
};
static_assert(sizeof(PreAttnQ8Block48) == 48u && alignof(PreAttnQ8Block48) == 16u);

constexpr std::size_t kFullGDNBarrierBytes = (llaminar2::FullNativeHCFFNBarrierLayout::bytes + 15u) & ~std::size_t(15u);
constexpr std::size_t kFullGDNQ8Offset = kFullGDNBarrierBytes;
constexpr std::size_t kFullGDNDoneOffset =
    ((kFullGDNQ8Offset + kMaxFullGDNOutBlocks * sizeof(PreAttnQ8Block48)) + 15u) & ~std::size_t(15u);
constexpr std::size_t kFullGDNScratchBytes =
    ((kFullGDNDoneOffset + kMaxFullGDNVHeads * sizeof(std::uint32_t)) + 15u) & ~std::size_t(15u);

/** @brief Bare device pointers from the already authenticated half/FP32 alpha/beta owner. */
struct HalfPointers
{
    const std::uint16_t* alpha;
    const std::uint16_t* beta;
    float* raw_alpha;
    float* raw_beta;
    unsigned heads;
    unsigned is_fp32;
};

/**
 * @brief Single-RMW weighted scalar resident grid barrier for arbitrary gridDim.x <= 65536.
 *
 * Eliminates integer division (`old / grid`) and redundant `buffer_wbinvl1_vol` per barrier
 * by weighting CTA 0 with `(65536 - gridDim.x + 1)` so arrival flips bit 16 in one L2 RMW,
 * matching FastWeightedGridBarrier while preserving the exact ResidentGridBarrierLayout ABI.
 */
template<unsigned PhaseCount>
struct ScalarResidentGridBarrierFor {
    static constexpr unsigned kStride = 65536u;
    static constexpr unsigned kMask = kStride - 1u;
    std::uint32_t* words;
    unsigned phase = 0u;
    __device__ __forceinline__ void syncEx(bool drain_vm)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        if (!words || phase >= PhaseCount) __builtin_trap();
        const unsigned members = __builtin_amdgcn_readfirstlane(gridDim.x);
        const unsigned bid0 = __builtin_amdgcn_readfirstlane(blockIdx.x);
        std::uint32_t* counter = words + llaminar2::ResidentGridBarrierLayout<PhaseCount>::words_per_phase * phase;
        if (drain_vm) __asm__ volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
        else          __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __asm__ volatile("s_barrier" ::: "memory");
        if (threadIdx.x < 64u) {
            unsigned old = (bid0 == 0u) ? (kStride - members + 1u) : 1u;
            __asm__ volatile("s_atomic_add %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)"
                             : "+s"(old) : "s"(counter) : "memory");
            const unsigned before = old & ~kMask;
            while (true) {
                unsigned cur = 0u;
                __asm__ volatile("s_load_dword %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)"
                                 : "=s"(cur) : "s"(counter) : "memory");
                if ((cur & ~kMask) != before) break;
                __builtin_amdgcn_s_sleep(1);
            }
            __asm__ volatile("buffer_wbinvl1_vol" ::: "memory");
        }
        __asm__ volatile("s_barrier" ::: "memory");
        ++phase;
#else
        (void)drain_vm;
        __builtin_trap();
#endif
    }
    __device__ __forceinline__ void sync() { syncEx(true); }
};

template<int Ctrl>
__device__ __forceinline__ float gdnDppMove(float v)
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), Ctrl, 0xf, 0xf, true));
#else
    return v;
#endif
}

/** @brief Exact ascending 0..15 partition fold on lane (p==0) using 1-cycle GFX906 DPP row_shl:1..15 (0 ds_bpermute!). */
__device__ __forceinline__ float gdnFold16Ascending(float part_acc)
{
    namespace numeric = llaminar2::device_fp32_contract;
    float total = numeric::add(0.0f, part_acc);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
    total = numeric::add(total, gdnDppMove<0x101>(part_acc));
    total = numeric::add(total, gdnDppMove<0x102>(part_acc));
    total = numeric::add(total, gdnDppMove<0x103>(part_acc));
    total = numeric::add(total, gdnDppMove<0x104>(part_acc));
    total = numeric::add(total, gdnDppMove<0x105>(part_acc));
    total = numeric::add(total, gdnDppMove<0x106>(part_acc));
    total = numeric::add(total, gdnDppMove<0x107>(part_acc));
    total = numeric::add(total, gdnDppMove<0x108>(part_acc));
    total = numeric::add(total, gdnDppMove<0x109>(part_acc));
    total = numeric::add(total, gdnDppMove<0x10a>(part_acc));
    total = numeric::add(total, gdnDppMove<0x10b>(part_acc));
    total = numeric::add(total, gdnDppMove<0x10c>(part_acc));
    total = numeric::add(total, gdnDppMove<0x10d>(part_acc));
    total = numeric::add(total, gdnDppMove<0x10e>(part_acc));
    total = numeric::add(total, gdnDppMove<0x10f>(part_acc));
#else
    total = numeric::add(total, llaminar2::rocm::full_hc_native::prefixQuadLane<1>(part_acc));
    total = numeric::add(total, llaminar2::rocm::full_hc_native::prefixQuadLane<2>(part_acc));
    total = numeric::add(total, llaminar2::rocm::full_hc_native::prefixQuadLane<3>(part_acc));
#pragma unroll
    for (int pi = 4; pi < 16; ++pi)
        total = numeric::add(total, __shfl(part_acc, pi, 16));
#endif
    return total;
}

/**
 * @brief Zero-waste flat-task 1-in-flight NT (glc+slc) Q8_0 projection + 1-barrier Wave16 fold.
 *
 * Maps all 512 lane-pairs (half_part = tid & 1) flatly over (blocks * cols) tasks via exact
 * PrefixFastDiv32 (zero clamped dummy HBM2 loads, 1024B/wave NT bursts -> 629 GB/s on MI50,
 * half_part==0 scale gating, 1-barrier Wave16 exact ascending 16-partition fold).
 */
__device__ __forceinline__ void preAttnStoreFloatGlobal(float* dst, std::size_t idx, float val)
{
#if defined(__HIP_DEVICE_COMPILE__)
    reinterpret_cast<float __attribute__((address_space(1)))*>(
        reinterpret_cast<std::uintptr_t>(dst))[idx] = val;
#else
    dst[idx] = val;
#endif
}

/** @brief Optional deferred recurrence_state LDS flush retained past Barrier B and overlapped with ssm_out fold. */
struct DeferredGDNStateFlush
{
    unsigned h = 0u;
    unsigned vi_begin = 0u;
    unsigned chunk_threads = 0u;
    unsigned lds_offset_bytes = 0u;
    bool active = false;
};

/** @brief Flush deferred recurrence_state entries [f4_idx = start; f4_idx < 2*chunk_threads; f4_idx += stride] via 100%-coalesced 64B NT stores. */
__device__ __forceinline__ void flushDeferredGDNStateRange(
    const DeferredGDNStateFlush& st,
    const unsigned char* dynamic_storage,
    float* recurrence_state,
    unsigned start_idx,
    unsigned stride)
{
    using RawLdsFloat4 = float __attribute__((ext_vector_type(4)));
    const auto* lds_f4 = (const RawLdsFloat4 __attribute__((opencl_local))*)(
        (const unsigned char __attribute__((opencl_local))*)(dynamic_storage + st.lds_offset_bytes));
    const unsigned total_f4 = st.chunk_threads * 2u;
    float* const base_out = recurrence_state + (st.h * 128u + st.vi_begin) * 128u;
#pragma unroll 1
    for (unsigned f4_idx = start_idx; f4_idx < total_f4; f4_idx += stride) {
        const RawLdsFloat4 v = lds_f4[f4_idx];
        native_nt_store_float4(base_out + f4_idx * 4u, v[0], v[1], v[2], v[3]);
    }
}

template<bool InlineConv = false, bool CompactPath = false, bool WithDeferredFlush = false>
__device__ __forceinline__ void completeProjectionFlatQ8(
    const ProbeProjection& projection, unsigned c_begin, unsigned c_end,
    const PreAttnQ8Block48* activated, unsigned width, float* lds_buf, unsigned lds_floats,
    bool do_conv = false,
    const float* conv_weight = nullptr, const float* conv_bias = nullptr,
    float* conv_state = nullptr, float* gdn_recurrence_in = nullptr,
    DeferredGDNStateFlush* deferred_state = nullptr,
    const unsigned char* deferred_lds_base = nullptr,
    float* recurrence_state_out = nullptr)
{
    namespace numeric = llaminar2::device_fp32_contract;
    if (c_begin >= c_end) return;
    const unsigned tid = threadIdx.x;
    const unsigned pair_id = tid >> 1;
    const unsigned half_part = tid & 1u;
    const unsigned blocks = width >> 5;
    constexpr unsigned parts = 16u;
    const unsigned step = (blocks + parts - 1u) / parts;
    const unsigned n_cols = static_cast<unsigned>(projection.weights.n);
    const std::uint8_t* payload = llaminar2::rocm::full_hc_native::prefixWaveUniform(projection.weights.payload);
    const std::uint8_t* scales_bytes = reinterpret_cast<const std::uint8_t*>(
        llaminar2::rocm::full_hc_native::prefixWaveUniform(projection.weights.scales));
    using RawLdsInt4 = int __attribute__((ext_vector_type(4)));
    const auto* act_lds = (const PreAttnQ8Block48 __attribute__((opencl_local))*)(
        (const unsigned char __attribute__((opencl_local))*)activated);
    auto* terms_lds = (float __attribute__((opencl_local))*)(
        (unsigned char __attribute__((opencl_local))*)lds_buf);

    const unsigned total_c = c_end - c_begin;
    unsigned max_chunk_cols = total_c;
    if (__builtin_expect(total_c * blocks > lds_floats, 0)) {
        max_chunk_cols = max(1u, lds_floats / blocks);
    }
#pragma unroll 1
    for (unsigned cb = c_begin; cb < c_end; cb += max_chunk_cols) {
        const unsigned cols = min(max_chunk_cols, c_end - cb);
        const unsigned total_tasks = blocks * cols;
        const auto col_div = llaminar2::rocm::full_hc_native::PrefixFastDiv32::make(cols);

        // Non-temporal (glc|slc) payload + branch-free L1-cached scale loads with incremental 512-task addressing.
        const auto pay_view = llaminar2::rocm::full_hc_native::makeSlcBufferView(payload);
        const auto sc_view = llaminar2::rocm::full_hc_native::makeSlcBufferView(scales_bytes);
        unsigned db = 0u, dc = 0u;
        col_div.divmod(512u, db, dc);
        const unsigned de = db * n_cols + dc;
        const unsigned wrap_de = n_cols - cols;
        const auto step_512 = [&](unsigned& blk, unsigned& lc, unsigned& elem) __attribute__((always_inline)) {
            lc += dc;
            const bool carry = (lc >= cols);
            lc -= carry ? cols : 0u;
            blk += db + (carry ? 1u : 0u);
            elem += de + (carry ? wrap_de : 0u);
        };
        const auto load_q8_elem = [&](unsigned elem, int4& wv, unsigned short& sv) __attribute__((always_inline)) {
            wv = llaminar2::rocm::full_hc_native::ntBufLoadInt4(
                pay_view, (elem << 5) | (half_part << 4));
            sv = llaminar2::rocm::full_hc_native::slcBufLoadU16(sc_view, elem << 1);
        };
        const auto consume_q8 = [&](unsigned t, unsigned blk, int4 wv, unsigned short sv) {
            const RawLdsInt4 aq = reinterpret_cast<const RawLdsInt4 __attribute__((opencl_local))*>(
                act_lds[blk].qs)[half_part];
            const float act_scale = act_lds[blk].scale;
            int d = 0;
            d = llaminar2::rocm_integer_contract::signedDot4(aq[0], wv.x, d);
            d = llaminar2::rocm_integer_contract::signedDot4(aq[1], wv.y, d);
            d = llaminar2::rocm_integer_contract::signedDot4(aq[2], wv.z, d);
            d = llaminar2::rocm_integer_contract::signedDot4(aq[3], wv.w, d);
            const int full = llaminar2::rocm::full_hc_native::prefixPairSumXor1(d);
            if (half_part == 0u) {
                unsigned sv_u = sv;
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(sv_u));
#endif
                const float ws = __half2float(__ushort_as_half(static_cast<unsigned short>(sv_u)));
                terms_lds[t] = llaminar2::device_native_quantised_contract::singleScaleBlock(
                    full, ws, act_scale);
            }
        };

        if (pair_id < total_tasks) {
            int4 w_a{}, w_b{}, w_t{};
            unsigned short s_a = 0u, s_b = 0u, s_t = 0u;
            unsigned blk_a = 0u, lc_a = 0u, elem_a = 0u;
            unsigned blk_b = 0u, lc_b = 0u, elem_b = 0u;
            unsigned blk_t = 0u;
            const bool has_tail5 = CompactPath && !InlineConv &&
                (total_tasks > 2048u && total_tasks <= 2560u) && (pair_id + 2048u < total_tasks);
            const unsigned loop_lim = (CompactPath && !InlineConv && total_tasks > 2048u && total_tasks <= 2560u)
                ? 2048u : total_tasks;
            unsigned t = pair_id;
            col_div.divmod(pair_id, blk_a, lc_a);
            elem_a = blk_a * n_cols + (cb + lc_a);
            load_q8_elem(elem_a, w_a, s_a);
            if constexpr (CompactPath && !InlineConv) {
                if (has_tail5) {
                    unsigned lc_t = 0u;
                    col_div.divmod(pair_id + 2048u, blk_t, lc_t);
                    load_q8_elem(blk_t * n_cols + (cb + lc_t), w_t, s_t);
                }
            }
            // Branch-free steady-state 2-in-flight loop (vmcnt(3)) with incremental addressing + 1-copy epilogue.
#pragma unroll 1
            for (; t + 1024u < loop_lim; t += 1024u) {
                blk_b = blk_a; lc_b = lc_a; elem_b = elem_a;
                step_512(blk_b, lc_b, elem_b);
                load_q8_elem(elem_b, w_b, s_b);
                consume_q8(t, blk_a, w_a, s_a);
                blk_a = blk_b; lc_a = lc_b; elem_a = elem_b;
                step_512(blk_a, lc_a, elem_a);
                load_q8_elem(elem_a, w_a, s_a);
                consume_q8(t + 512u, blk_b, w_b, s_b);
            }
#pragma unroll 1
            for (;;) {
                const bool has_next = (t + 512u < loop_lim);
                if (has_next) {
                    blk_b = blk_a; lc_b = lc_a; elem_b = elem_a;
                    step_512(blk_b, lc_b, elem_b);
                    load_q8_elem(elem_b, w_b, s_b);
                }
                consume_q8(t, blk_a, w_a, s_a);
                if (!has_next) break;
                t += 512u;
                w_a = w_b; s_a = s_b; blk_a = blk_b; lc_a = lc_b; elem_a = elem_b;
            }
            if constexpr (CompactPath && !InlineConv) {
                if (has_tail5) consume_q8(pair_id + 2048u, blk_t, w_t, s_t);
            }
        }

        llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
        // 1-barrier Wave16 exact ascending 16-partition fold (0 extra LDS, 0-ULP bit-exact!).
#pragma unroll 1
        for (unsigned c_off = 0u; c_off < cols; c_off += 64u) {
            const unsigned sub_c = min(64u, cols - c_off);
            if (tid < 16u * sub_c) {
                const unsigned lc = c_off + (tid >> 4);
                const unsigned p = tid & 15u;
                const unsigned column = cb + lc;
                // Issue all 8 non-aliasing AS1 short_conv1d loads on p==0 BEFORE the LDS fold + shfl
                // so cold HBM2 latency hides completely and LLVM never serializes loads behind state stores.
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;
                float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, b_val = 0.0f;
                if constexpr (InlineConv) if (do_conv && p == 0u) {
                    const std::size_t s_base = static_cast<std::size_t>(column) * 3u;
                    const std::size_t w_base = static_cast<std::size_t>(column) * 4u;
                    c0 = native_global_weight_read<float>(conv_state + s_base + 0u);
                    c1 = native_global_weight_read<float>(conv_state + s_base + 1u);
                    c2 = native_global_weight_read<float>(conv_state + s_base + 2u);
                    w0 = native_global_weight_read<float>(conv_weight + w_base + 0u);
                    w1 = native_global_weight_read<float>(conv_weight + w_base + 1u);
                    w2 = native_global_weight_read<float>(conv_weight + w_base + 2u);
                    w3 = native_global_weight_read<float>(conv_weight + w_base + 3u);
                    if (conv_bias) b_val = native_global_weight_read<float>(conv_bias + column);
                }
                const unsigned bf = p * step;
                const unsigned bl = (bf + step < blocks) ? (bf + step) : blocks;
                float part_acc = 0.0f;
                unsigned b = bf;
                if constexpr (!WithDeferredFlush) {
#pragma unroll 1
                    for (; b + 4u <= bl; b += 4u) {
                        float f0 = terms_lds[(b + 0u) * cols + lc];
                        float f1 = terms_lds[(b + 1u) * cols + lc];
                        float f2 = terms_lds[(b + 2u) * cols + lc];
                        float f3 = terms_lds[(b + 3u) * cols + lc];
#if defined(__HIP_DEVICE_COMPILE__)
                        asm volatile("" : "+v"(f0), "+v"(f1), "+v"(f2), "+v"(f3));
#endif
                        part_acc = numeric::add(part_acc, f0);
                        part_acc = numeric::add(part_acc, f1);
                        part_acc = numeric::add(part_acc, f2);
                        part_acc = numeric::add(part_acc, f3);
                    }
                } else {
                    if (__builtin_expect(b + 3u == bl, 1)) {
                        float f0 = terms_lds[(b + 0u) * cols + lc];
                        float f1 = terms_lds[(b + 1u) * cols + lc];
                        float f2 = terms_lds[(b + 2u) * cols + lc];
#if defined(__HIP_DEVICE_COMPILE__)
                        asm volatile("" : "+v"(f0), "+v"(f1), "+v"(f2));
#endif
                        part_acc = numeric::add(part_acc, f0);
                        part_acc = numeric::add(part_acc, f1);
                        part_acc = numeric::add(part_acc, f2);
                        b = bl;
                    }
                }
#pragma unroll 1
                for (; b < bl; ++b)
                    part_acc = numeric::add(part_acc, terms_lds[b * cols + lc]);
                const float final_total = gdnFold16Ascending(part_acc);
                if (p == 0u) {
                    preAttnStoreFloatGlobal(projection.output, column, final_total);
                    if constexpr (InlineConv) if (do_conv) {
#if defined(__HIP_DEVICE_COMPILE__)
                        // Anchor conv consumption after gdnFold16Ascending so LLVM keeps the 8 global
                        // conv loads overlapped with the LDS fold instead of hoisting s_waitcnt(0) ahead.
                        asm volatile(""
                            : "+v"(c0), "+v"(c1), "+v"(c2),
                              "+v"(w0), "+v"(w1), "+v"(w2), "+v"(w3), "+v"(b_val)
                            : "v"(final_total));
#endif
                        const std::size_t s_base = static_cast<std::size_t>(column) * 3u;
                        float sum = 0.0f;
                        sum += c0 * w0;
                        sum += c1 * w1;
                        sum += c2 * w2;
                        sum += final_total * w3;
                        if (conv_bias) sum += b_val;
                        preAttnStoreFloatGlobal(conv_state, s_base + 0u, c1);
                        preAttnStoreFloatGlobal(conv_state, s_base + 1u, c2);
                        preAttnStoreFloatGlobal(conv_state, s_base + 2u, final_total);
                        preAttnStoreFloatGlobal(gdn_recurrence_in, column, sum / (1.0f + expf(-sum)));
                    }
                }
            }
            if constexpr (WithDeferredFlush && !InlineConv && CompactPath) {
                if (deferred_state->active && cb == c_begin && c_off == 0u) {
                    const unsigned fold_tid_end = (16u * sub_c + 63u) & ~63u;
                    const bool overlapped = (fold_tid_end < NT);
                    if (!overlapped || tid >= fold_tid_end) {
                        flushDeferredGDNStateRange(
                            *deferred_state, deferred_lds_base, recurrence_state_out,
                            overlapped ? (tid - fold_tid_end) : tid,
                            overlapped ? (NT - fold_tid_end) : NT);
                    }
                    deferred_state->active = false;
                }
            }
        }
        if (cb + max_chunk_cols < c_end)
            llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
    }
}

/**
 * @brief Zero-waste 1024-thread flat-task 2-in-flight Q6_K projection over contiguous columns [c_begin, c_end).
 *
 * Balances all columns in ONE wave across all admitted CUs (concurrent with Alpha/Beta), eliminates
 * 2-wave 64-col tile quantization stalls on UD-IQ4_XS, and preserves exact 0-ULP 16-partition fold.
 */
template<bool InlineConv = false, bool CompactPath = false, bool WithDeferredFlush = false>
__device__ __forceinline__ void completeProjectionFlatQ6K(
    const ProbeProjection& projection, unsigned c_begin, unsigned c_end,
    const PreAttnQ8Block48* activated, unsigned width, float* lds_buf, unsigned lds_floats,
    bool do_conv = false,
    const float* conv_weight = nullptr, const float* conv_bias = nullptr,
    float* conv_state = nullptr, float* gdn_recurrence_in = nullptr,
    DeferredGDNStateFlush* deferred_state = nullptr,
    const unsigned char* deferred_lds_base = nullptr,
    float* recurrence_state_out = nullptr)
{
    namespace numeric = llaminar2::device_fp32_contract;
    if (c_begin >= c_end) return;
    const unsigned tid = threadIdx.x;
    const unsigned blocks = width >> 5;
    constexpr unsigned parts = 16u;
    const unsigned step = (blocks + parts - 1u) / parts;
    const unsigned n_cols = static_cast<unsigned>(projection.weights.n);
    const std::uint8_t* pay_base = llaminar2::rocm::full_hc_native::prefixWaveUniform(projection.weights.payload);
    const auto meta_planes = llaminar2::native_quantised_scale::metadataPlanes(projection.weights);
    // Unify Coded (superblockCodeBits(8)==16, shift==0) and PerBlock into TWO static aligned
    // uint16 loads with ZERO in-loop representation branch and ZERO 3-byte unaligned loads!
    const bool is_coded = __builtin_amdgcn_readfirstlane(meta_planes.coded());
    const std::uint8_t* p_plane_bytes = reinterpret_cast<const std::uint8_t*>(
        llaminar2::rocm::full_hc_native::prefixWaveUniform(
            is_coded ? static_cast<const std::uint16_t*>(meta_planes.secondary) : meta_planes.primary));
    const std::uint8_t* s_plane_bytes = reinterpret_cast<const std::uint8_t*>(
        llaminar2::rocm::full_hc_native::prefixWaveUniform(
            is_coded ? meta_planes.primary : static_cast<const std::uint16_t*>(meta_planes.secondary)));
    if (__builtin_expect(!p_plane_bytes || !s_plane_bytes, 0)) __builtin_trap();
    const unsigned p_shift = __builtin_amdgcn_readfirstlane(is_coded ? 3u : 0u);
    const unsigned p_phase = __builtin_amdgcn_readfirstlane(is_coded ? static_cast<unsigned>(meta_planes.superblock_phase) : 0u);
    using RawLdsInt4 = int __attribute__((ext_vector_type(4)));
    const auto* act_lds = (const PreAttnQ8Block48 __attribute__((opencl_local))*)(
        (const unsigned char __attribute__((opencl_local))*)activated);
    auto* terms_lds = (float __attribute__((opencl_local))*)(
        (unsigned char __attribute__((opencl_local))*)lds_buf);
    llaminar2::NativeEmbeddingIQTables empty_iq{};
    llaminar2::rocm_q8_residual::NativeDecoder decoder(empty_iq);

    const unsigned total_c = c_end - c_begin;
    unsigned max_chunk_cols = total_c;
    if (__builtin_expect(total_c * blocks > lds_floats, 0)) {
        max_chunk_cols = max(1u, lds_floats / blocks);
    }
#pragma unroll 1
    for (unsigned cb = c_begin; cb < c_end; cb += max_chunk_cols) {
        const unsigned cols = min(max_chunk_cols, c_end - cb);
        const unsigned total_tasks = blocks * cols;
        const auto col_div = llaminar2::rocm::full_hc_native::PrefixFastDiv32::make(cols);

        const auto pay_view = llaminar2::rocm::full_hc_native::makeSlcBufferView(pay_base);
        const auto p_view = llaminar2::rocm::full_hc_native::makeSlcBufferView(p_plane_bytes);
        const auto s_view = llaminar2::rocm::full_hc_native::makeSlcBufferView(s_plane_bytes);
        const auto load_q6k = [&](unsigned t, uint4& ql, uint2& qh01,
                                  std::uint16_t& primary, std::uint16_t& secondary, unsigned& blk_out) {
            unsigned blk = 0u, lc = 0u;
            col_div.divmod(t, blk, lc);
            blk_out = blk;
            const unsigned col = cb + lc;
            const unsigned elem = blk * n_cols + col;
            const unsigned pay_off = elem * 24u;
            const int4 ql_i = llaminar2::rocm::full_hc_native::slcBufLoadInt4(pay_view, pay_off);
            ql = make_uint4(static_cast<unsigned>(ql_i.x), static_cast<unsigned>(ql_i.y),
                            static_cast<unsigned>(ql_i.z), static_cast<unsigned>(ql_i.w));
            const std::uint64_t qh64 = llaminar2::rocm::full_hc_native::slcBufLoadU64(pay_view, pay_off + 16u);
            qh01 = make_uint2(static_cast<unsigned>(qh64), static_cast<unsigned>(qh64 >> 32));
            const unsigned p_idx = ((blk + p_phase) >> p_shift) * n_cols + col;
            primary = llaminar2::rocm::full_hc_native::slcBufLoadU16(p_view, p_idx << 1);
            secondary = llaminar2::rocm::full_hc_native::slcBufLoadU16(s_view, elem << 1);
        };
        const auto unpack_q6k_hi2 = [](std::uint32_t qh_byte) -> std::uint32_t {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            std::uint32_t m0, m1;
            asm("v_mul_u32_u24 %0, %1, %2" : "=v"(m0) : "s"(0x00010010u), "v"(qh_byte));
            asm("v_mul_u32_u24 %0, %1, %2" : "=v"(m1) : "s"(0x00400400u), "v"(qh_byte));
            return (m0 & 0x00300030u) | (m1 & 0x30003000u);
#else
            return ((qh_byte & 0x03u) << 4) | ((qh_byte & 0x0Cu) << 10) |
                   ((qh_byte & 0x30u) << 16) | ((qh_byte & 0xC0u) << 22);
#endif
        };
        const auto consume_q6k = [&]<bool UnrollG>(unsigned t, unsigned blk, uint4 ql, uint2 qh01,
                                     std::uint16_t primary, std::uint16_t secondary) {
            const auto* a128 = reinterpret_cast<const RawLdsInt4 __attribute__((opencl_local))*>(act_lds[blk].qs);
            const RawLdsInt4 a0 = a128[0];
            const RawLdsInt4 a1 = a128[1];
            const float act_scale = act_lds[blk].scale;
            const std::uint32_t raws[4]{ql.x, ql.y, ql.z, ql.w};
            const std::uint32_t qh_lo = qh01.x;
            const std::uint32_t qh_hi = qh01.y;
            std::int32_t dot_lo = 0, dot_hi = 0;
            if constexpr (UnrollG) {
#pragma unroll
                for (unsigned g = 0u; g < 4u; ++g) {
                    const std::uint32_t raw = raws[g];
                    const std::uint32_t qhl = (qh_lo >> (g * 8u)) & 0xFFu;
                    const std::uint32_t qhh = (qh_hi >> (g * 8u)) & 0xFFu;
                    const std::uint32_t lo_u = (raw & 0x0F0F0F0Fu) | unpack_q6k_hi2(qhl);
                    const std::uint32_t hi_u = ((raw >> 4) & 0x0F0F0F0Fu) | unpack_q6k_hi2(qhh);
                    const std::int32_t w_lo = static_cast<std::int32_t>((lo_u + 0x60606060u) ^ 0x80808080u);
                    const std::int32_t w_hi = static_cast<std::int32_t>((hi_u + 0x60606060u) ^ 0x80808080u);
                    dot_lo = llaminar2::rocm_integer_contract::signedDot4(a0[g], w_lo, dot_lo);
                    dot_hi = llaminar2::rocm_integer_contract::signedDot4(a1[g], w_hi, dot_hi);
                }
            } else {
#pragma unroll 1
                for (unsigned g = 0u; g < 4u; ++g) {
                    const std::uint32_t raw = raws[g];
                    const std::uint32_t qhl = (qh_lo >> (g * 8u)) & 0xFFu;
                    const std::uint32_t qhh = (qh_hi >> (g * 8u)) & 0xFFu;
                    const std::uint32_t lo_u = (raw & 0x0F0F0F0Fu) | unpack_q6k_hi2(qhl);
                    const std::uint32_t hi_u = ((raw >> 4) & 0x0F0F0F0Fu) | unpack_q6k_hi2(qhh);
                    const std::int32_t w_lo = static_cast<std::int32_t>((lo_u + 0x60606060u) ^ 0x80808080u);
                    const std::int32_t w_hi = static_cast<std::int32_t>((hi_u + 0x60606060u) ^ 0x80808080u);
                    dot_lo = llaminar2::rocm_integer_contract::signedDot4(a0[g], w_lo, dot_lo);
                    dot_hi = llaminar2::rocm_integer_contract::signedDot4(a1[g], w_hi, dot_hi);
                }
            }
            terms_lds[t] = decoder.template native_quantised_block_contribution_from_reduced_terms_rn<8u>(
                dot_lo, dot_hi, act_scale, primary, secondary, 0u, 0, 0, 0, 0u, 0, 0, 0, 0);
        };

        // True 2x-unrolled ping-pong (s_waitcnt vmcnt(4) steady-state) + compact 1-copy epilogue (ModeE1 < 32KB L1I!).
        if (tid < total_tasks) {
            uint4 ql_a{}, ql_b{};
            uint2 qh_a{}, qh_b{};
            std::uint16_t p_a = 0u, s_a = 0u, p_b = 0u, s_b = 0u;
            unsigned blk_a = 0u, blk_b = 0u;
            load_q6k(tid, ql_a, qh_a, p_a, s_a, blk_a);
            unsigned t = tid;
#pragma unroll 1
            for (; t + 2u * NT < total_tasks; t += 2u * NT) {
                load_q6k(t + NT, ql_b, qh_b, p_b, s_b, blk_b);
                consume_q6k.template operator()<true>(t, blk_a, ql_a, qh_a, p_a, s_a);
                load_q6k(t + 2u * NT, ql_a, qh_a, p_a, s_a, blk_a);
                consume_q6k.template operator()<true>(t + NT, blk_b, ql_b, qh_b, p_b, s_b);
            }
#pragma unroll 1
            for (;;) {
                const bool has_next = (t + NT < total_tasks);
                if (has_next) load_q6k(t + NT, ql_b, qh_b, p_b, s_b, blk_b);
                consume_q6k.template operator()<false>(t, blk_a, ql_a, qh_a, p_a, s_a);
                if (!has_next) break;
                t += NT;
                ql_a = ql_b; qh_a = qh_b; p_a = p_b; s_a = s_b; blk_a = blk_b;
            }
        }

        llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
        // 1-barrier Wave16 exact ascending 16-partition fold (0 extra LDS, 0-ULP bit-exact!).
#pragma unroll 1
        for (unsigned c_off = 0u; c_off < cols; c_off += 64u) {
            const unsigned sub_c = min(64u, cols - c_off);
            if (tid < 16u * sub_c) {
                const unsigned lc = c_off + (tid >> 4);
                const unsigned p = tid & 15u;
                const unsigned column = cb + lc;
                // Issue all 8 non-aliasing AS1 short_conv1d loads on p==0 BEFORE the LDS fold + shfl
                // so cold HBM2 latency hides completely and LLVM never serializes loads behind state stores.
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;
                float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, b_val = 0.0f;
                if constexpr (InlineConv) if (do_conv && p == 0u) {
                    const std::size_t s_base = static_cast<std::size_t>(column) * 3u;
                    const std::size_t w_base = static_cast<std::size_t>(column) * 4u;
                    c0 = native_global_weight_read<float>(conv_state + s_base + 0u);
                    c1 = native_global_weight_read<float>(conv_state + s_base + 1u);
                    c2 = native_global_weight_read<float>(conv_state + s_base + 2u);
                    w0 = native_global_weight_read<float>(conv_weight + w_base + 0u);
                    w1 = native_global_weight_read<float>(conv_weight + w_base + 1u);
                    w2 = native_global_weight_read<float>(conv_weight + w_base + 2u);
                    w3 = native_global_weight_read<float>(conv_weight + w_base + 3u);
                    if (conv_bias) b_val = native_global_weight_read<float>(conv_bias + column);
                }
                const unsigned bf = p * step;
                const unsigned bl = (bf + step < blocks) ? (bf + step) : blocks;
                float part_acc = 0.0f;
                unsigned b = bf;
                if constexpr (!WithDeferredFlush) {
#pragma unroll 1
                    for (; b + 4u <= bl; b += 4u) {
                        float f0 = terms_lds[(b + 0u) * cols + lc];
                        float f1 = terms_lds[(b + 1u) * cols + lc];
                        float f2 = terms_lds[(b + 2u) * cols + lc];
                        float f3 = terms_lds[(b + 3u) * cols + lc];
#if defined(__HIP_DEVICE_COMPILE__)
                        asm volatile("" : "+v"(f0), "+v"(f1), "+v"(f2), "+v"(f3));
#endif
                        part_acc = numeric::add(part_acc, f0);
                        part_acc = numeric::add(part_acc, f1);
                        part_acc = numeric::add(part_acc, f2);
                        part_acc = numeric::add(part_acc, f3);
                    }
                } else {
                    if (__builtin_expect(b + 3u == bl, 1)) {
                        float f0 = terms_lds[(b + 0u) * cols + lc];
                        float f1 = terms_lds[(b + 1u) * cols + lc];
                        float f2 = terms_lds[(b + 2u) * cols + lc];
#if defined(__HIP_DEVICE_COMPILE__)
                        asm volatile("" : "+v"(f0), "+v"(f1), "+v"(f2));
#endif
                        part_acc = numeric::add(part_acc, f0);
                        part_acc = numeric::add(part_acc, f1);
                        part_acc = numeric::add(part_acc, f2);
                        b = bl;
                    }
                }
#pragma unroll 1
                for (; b < bl; ++b)
                    part_acc = numeric::add(part_acc, terms_lds[b * cols + lc]);
                const float final_total = gdnFold16Ascending(part_acc);
                if (p == 0u) {
                    preAttnStoreFloatGlobal(projection.output, column, final_total);
                    if constexpr (InlineConv) if (do_conv) {
#if defined(__HIP_DEVICE_COMPILE__)
                        // Anchor conv consumption after gdnFold16Ascending so LLVM keeps the 8 global
                        // conv loads overlapped with the LDS fold instead of hoisting s_waitcnt(0) ahead.
                        asm volatile(""
                            : "+v"(c0), "+v"(c1), "+v"(c2),
                              "+v"(w0), "+v"(w1), "+v"(w2), "+v"(w3), "+v"(b_val)
                            : "v"(final_total));
#endif
                        const std::size_t s_base = static_cast<std::size_t>(column) * 3u;
                        float sum = 0.0f;
                        sum += c0 * w0;
                        sum += c1 * w1;
                        sum += c2 * w2;
                        sum += final_total * w3;
                        if (conv_bias) sum += b_val;
                        preAttnStoreFloatGlobal(conv_state, s_base + 0u, c1);
                        preAttnStoreFloatGlobal(conv_state, s_base + 1u, c2);
                        preAttnStoreFloatGlobal(conv_state, s_base + 2u, final_total);
                        preAttnStoreFloatGlobal(gdn_recurrence_in, column, sum / (1.0f + expf(-sum)));
                    }
                }
            }
            if constexpr (WithDeferredFlush && !InlineConv && CompactPath) {
                if (deferred_state->active && cb == c_begin && c_off == 0u) {
                    const unsigned fold_tid_end = (16u * sub_c + 63u) & ~63u;
                    const bool overlapped = (fold_tid_end < NT);
                    if (!overlapped || tid >= fold_tid_end) {
                        flushDeferredGDNStateRange(
                            *deferred_state, deferred_lds_base, recurrence_state_out,
                            overlapped ? (tid - fold_tid_end) : tid,
                            overlapped ? (NT - fold_tid_end) : NT);
                    }
                    deferred_state->active = false;
                }
            }
        }
        if (cb + max_chunk_cols < c_end)
            llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
    }
}

/**
 * @brief Zero-waste 1024-thread flat-task 2-in-flight Q5_K projection over contiguous columns [c_begin, c_end).
 *
 * Covers Q5_K GDN input and output projections (UD-Q2_0, UD-IQ1_M, UD-IQ1_S) with exact
 * 0-ULP NativeDecoder parity and 1-barrier Wave16 ascending 16-partition fold.
 */
template<bool InlineConv = false, bool CompactPath = false, bool WithDeferredFlush = false>
__device__ __forceinline__ void completeProjectionFlatQ5K(
    const ProbeProjection& projection, unsigned c_begin, unsigned c_end,
    const PreAttnQ8Block48* activated, unsigned width, float* lds_buf, unsigned lds_floats,
    bool do_conv = false,
    const float* conv_weight = nullptr, const float* conv_bias = nullptr,
    float* conv_state = nullptr, float* gdn_recurrence_in = nullptr,
    DeferredGDNStateFlush* deferred_state = nullptr,
    const unsigned char* deferred_lds_base = nullptr,
    float* recurrence_state_out = nullptr)
{
    namespace numeric = llaminar2::device_fp32_contract;
    if (c_begin >= c_end) return;
    const unsigned tid = threadIdx.x;
    const unsigned blocks = width >> 5;
    constexpr unsigned parts = 16u;
    const unsigned step = (blocks + parts - 1u) / parts;
    const unsigned n_cols = static_cast<unsigned>(projection.weights.n);
    const std::uint8_t* pay_base = llaminar2::rocm::full_hc_native::prefixWaveUniform(projection.weights.payload);
    const auto meta_planes = llaminar2::native_quantised_scale::metadataPlanes(projection.weights);
    const bool is_coded = __builtin_amdgcn_readfirstlane(meta_planes.coded());
    const unsigned cbs = __builtin_amdgcn_readfirstlane(is_coded ? static_cast<unsigned>(meta_planes.code_bit_shift) : 0u);
    const unsigned sb_phase = __builtin_amdgcn_readfirstlane(is_coded ? static_cast<unsigned>(meta_planes.superblock_phase) : 0u);
    const std::uint8_t* p_plane_bytes = reinterpret_cast<const std::uint8_t*>(
        llaminar2::rocm::full_hc_native::prefixWaveUniform(meta_planes.primary));
    const std::uint8_t* s_plane_bytes = reinterpret_cast<const std::uint8_t*>(
        llaminar2::rocm::full_hc_native::prefixWaveUniform(meta_planes.secondary));
    if (__builtin_expect(!p_plane_bytes || !s_plane_bytes, 0)) __builtin_trap();
    using RawLdsInt4 = int __attribute__((ext_vector_type(4)));
    const auto* act_lds = (const PreAttnQ8Block48 __attribute__((opencl_local))*)(
        (const unsigned char __attribute__((opencl_local))*)activated);
    auto* terms_lds = (float __attribute__((opencl_local))*)(
        (unsigned char __attribute__((opencl_local))*)lds_buf);
    llaminar2::NativeEmbeddingIQTables empty_iq{};
    llaminar2::rocm_q8_residual::NativeDecoder decoder(empty_iq);

    const unsigned total_c = c_end - c_begin;
    unsigned max_chunk_cols = total_c;
    if (__builtin_expect(total_c * blocks > lds_floats, 0)) {
        max_chunk_cols = max(1u, lds_floats / blocks);
    }
#pragma unroll 1
    for (unsigned cb = c_begin; cb < c_end; cb += max_chunk_cols) {
        const unsigned cols = min(max_chunk_cols, c_end - cb);
        const unsigned total_tasks = blocks * cols;
        const auto col_div = llaminar2::rocm::full_hc_native::PrefixFastDiv32::make(cols);

        const auto pay_view = llaminar2::rocm::full_hc_native::makeSlcBufferView(pay_base);
        const auto p_view = llaminar2::rocm::full_hc_native::makeSlcBufferView(p_plane_bytes);
        const auto s_view = llaminar2::rocm::full_hc_native::makeSlcBufferView(s_plane_bytes);
        const auto load_q5k = [&](unsigned t, uint4& ql, std::uint32_t& qh,
                                  std::uint32_t& m0, std::uint32_t& m1, unsigned& blk_shift_out) {
            unsigned blk = 0u, lc = 0u;
            col_div.divmod(t, blk, lc);
            const unsigned col = cb + lc;
            const unsigned elem = blk * n_cols + col;
            const unsigned pay_off = elem * 20u;
            const int4 ql_i = llaminar2::rocm::full_hc_native::slcBufLoadInt4(pay_view, pay_off);
            ql = make_uint4(static_cast<unsigned>(ql_i.x), static_cast<unsigned>(ql_i.y),
                            static_cast<unsigned>(ql_i.z), static_cast<unsigned>(ql_i.w));
            qh = llaminar2::rocm::full_hc_native::slcBufLoadU32(pay_view, pay_off + 16u);
            if (__builtin_expect(is_coded, 1)) {
                const unsigned bit = cbs + elem * 12u;
                m0 = llaminar2::rocm::full_hc_native::slcBufLoadU32(p_view, bit >> 3);
                const unsigned sb_idx = ((blk + sb_phase) >> 3) * n_cols + col;
                m1 = llaminar2::rocm::full_hc_native::slcBufLoadU32(s_view, sb_idx << 2);
                blk_shift_out = blk | ((bit & 7u) << 24);
            } else {
                m0 = llaminar2::rocm::full_hc_native::slcBufLoadU16(p_view, elem << 1);
                m1 = llaminar2::rocm::full_hc_native::slcBufLoadU16(s_view, elem << 1);
                blk_shift_out = blk;
            }
        };
        const auto unpack_q5_hi4 = [](std::uint32_t nib) -> std::uint32_t {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            std::uint32_t m;
            asm("v_mul_u32_u24 %0, %1, %2" : "=v"(m) : "s"(0x00204081u), "v"(nib));
            return (m & 0x01010101u) << 4;
#else
            return llaminar2::native_quantised::q5HighBitsToPackedBytes(nib);
#endif
        };
        const auto consume_q5k = [&]<bool UnrollG>(unsigned t, unsigned blk_shift, uint4 ql, std::uint32_t qh,
                                     std::uint32_t m0, std::uint32_t m1) {
            const unsigned blk = blk_shift & 0xFFFFFFu;
            const auto* a128 = reinterpret_cast<const RawLdsInt4 __attribute__((opencl_local))*>(act_lds[blk].qs);
            const RawLdsInt4 a0 = a128[0];
            const RawLdsInt4 a1 = a128[1];
            const float act_scale = act_lds[blk].scale;
            const std::int32_t sum_a = act_lds[blk].sum_a;
            const std::uint32_t raws[4]{ql.x, ql.y, ql.z, ql.w};
            std::int32_t dot = 0;
            if constexpr (UnrollG) {
#pragma unroll
                for (unsigned g = 0u; g < 4u; ++g) {
                    const std::uint32_t raw = raws[g];
                    const std::uint32_t hb_lo = unpack_q5_hi4((qh >> (g * 4u)) & 0xFu);
                    const std::uint32_t hb_hi = unpack_q5_hi4((qh >> (g * 4u + 16u)) & 0xFu);
                    const std::int32_t w_lo = static_cast<std::int32_t>((raw & 0x0F0F0F0Fu) | hb_lo);
                    const std::int32_t w_hi = static_cast<std::int32_t>(((raw >> 4) & 0x0F0F0F0Fu) | hb_hi);
                    dot = llaminar2::rocm_integer_contract::signedDot4(a0[g], w_lo, dot);
                    dot = llaminar2::rocm_integer_contract::signedDot4(a1[g], w_hi, dot);
                }
            } else {
#pragma unroll 1
                for (unsigned g = 0u; g < 4u; ++g) {
                    const std::uint32_t raw = raws[g];
                    const std::uint32_t hb_lo = unpack_q5_hi4((qh >> (g * 4u)) & 0xFu);
                    const std::uint32_t hb_hi = unpack_q5_hi4((qh >> (g * 4u + 16u)) & 0xFu);
                    const std::int32_t w_lo = static_cast<std::int32_t>((raw & 0x0F0F0F0Fu) | hb_lo);
                    const std::int32_t w_hi = static_cast<std::int32_t>(((raw >> 4) & 0x0F0F0F0Fu) | hb_hi);
                    dot = llaminar2::rocm_integer_contract::signedDot4(a0[g], w_lo, dot);
                    dot = llaminar2::rocm_integer_contract::signedDot4(a1[g], w_hi, dot);
                }
            }
            std::uint16_t primary = static_cast<std::uint16_t>(m0);
            std::uint16_t secondary = static_cast<std::uint16_t>(m1);
            if (__builtin_expect(is_coded, 1)) {
                const unsigned code = (m0 >> (blk_shift >> 24)) & 0xFFFu;
                const auto meta = llaminar2::native_quantised_superblock::decodeSuperblockMetadata<7u>(code, m1);
                primary = meta.primary;
                secondary = meta.secondary;
            }
            terms_lds[t] = decoder.template native_quantised_block_contribution_from_reduced_terms_rn<7u>(
                dot, 0, act_scale, primary, secondary, 0u, sum_a, 0, 0, 0u, 0, 0, 0, 0);
        };

        if (tid < total_tasks) {
            uint4 ql_a{}, ql_b{};
            std::uint32_t qh_a = 0u, qh_b = 0u;
            std::uint32_t m0_a = 0u, m1_a = 0u, m0_b = 0u, m1_b = 0u;
            unsigned blk_a = 0u, blk_b = 0u;
            load_q5k(tid, ql_a, qh_a, m0_a, m1_a, blk_a);
            unsigned t = tid;
#pragma unroll 1
            for (; t + 2u * NT < total_tasks; t += 2u * NT) {
                load_q5k(t + NT, ql_b, qh_b, m0_b, m1_b, blk_b);
                consume_q5k.template operator()<true>(t, blk_a, ql_a, qh_a, m0_a, m1_a);
                load_q5k(t + 2u * NT, ql_a, qh_a, m0_a, m1_a, blk_a);
                consume_q5k.template operator()<true>(t + NT, blk_b, ql_b, qh_b, m0_b, m1_b);
            }
#pragma unroll 1
            for (;;) {
                const bool has_next = (t + NT < total_tasks);
                if (has_next) load_q5k(t + NT, ql_b, qh_b, m0_b, m1_b, blk_b);
                consume_q5k.template operator()<false>(t, blk_a, ql_a, qh_a, m0_a, m1_a);
                if (!has_next) break;
                t += NT;
                ql_a = ql_b; qh_a = qh_b; m0_a = m0_b; m1_a = m1_b; blk_a = blk_b;
            }
        }

        llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
#pragma unroll 1
        for (unsigned c_off = 0u; c_off < cols; c_off += 64u) {
            const unsigned sub_c = min(64u, cols - c_off);
            if (tid < 16u * sub_c) {
                const unsigned lc = c_off + (tid >> 4);
                const unsigned p = tid & 15u;
                const unsigned column = cb + lc;
                // Issue all 8 non-aliasing AS1 short_conv1d loads on p==0 BEFORE the LDS fold + shfl
                // so cold HBM2 latency hides completely and LLVM never serializes loads behind state stores.
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;
                float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, b_val = 0.0f;
                if constexpr (InlineConv) if (do_conv && p == 0u) {
                    const std::size_t s_base = static_cast<std::size_t>(column) * 3u;
                    const std::size_t w_base = static_cast<std::size_t>(column) * 4u;
                    c0 = native_global_weight_read<float>(conv_state + s_base + 0u);
                    c1 = native_global_weight_read<float>(conv_state + s_base + 1u);
                    c2 = native_global_weight_read<float>(conv_state + s_base + 2u);
                    w0 = native_global_weight_read<float>(conv_weight + w_base + 0u);
                    w1 = native_global_weight_read<float>(conv_weight + w_base + 1u);
                    w2 = native_global_weight_read<float>(conv_weight + w_base + 2u);
                    w3 = native_global_weight_read<float>(conv_weight + w_base + 3u);
                    if (conv_bias) b_val = native_global_weight_read<float>(conv_bias + column);
                }
                const unsigned bf = p * step;
                const unsigned bl = (bf + step < blocks) ? (bf + step) : blocks;
                float part_acc = 0.0f;
                unsigned b = bf;
                if constexpr (!WithDeferredFlush) {
#pragma unroll 1
                    for (; b + 4u <= bl; b += 4u) {
                        float f0 = terms_lds[(b + 0u) * cols + lc];
                        float f1 = terms_lds[(b + 1u) * cols + lc];
                        float f2 = terms_lds[(b + 2u) * cols + lc];
                        float f3 = terms_lds[(b + 3u) * cols + lc];
#if defined(__HIP_DEVICE_COMPILE__)
                        asm volatile("" : "+v"(f0), "+v"(f1), "+v"(f2), "+v"(f3));
#endif
                        part_acc = numeric::add(part_acc, f0);
                        part_acc = numeric::add(part_acc, f1);
                        part_acc = numeric::add(part_acc, f2);
                        part_acc = numeric::add(part_acc, f3);
                    }
                } else {
                    if (__builtin_expect(b + 3u == bl, 1)) {
                        float f0 = terms_lds[(b + 0u) * cols + lc];
                        float f1 = terms_lds[(b + 1u) * cols + lc];
                        float f2 = terms_lds[(b + 2u) * cols + lc];
#if defined(__HIP_DEVICE_COMPILE__)
                        asm volatile("" : "+v"(f0), "+v"(f1), "+v"(f2));
#endif
                        part_acc = numeric::add(part_acc, f0);
                        part_acc = numeric::add(part_acc, f1);
                        part_acc = numeric::add(part_acc, f2);
                        b = bl;
                    }
                }
#pragma unroll 1
                for (; b < bl; ++b)
                    part_acc = numeric::add(part_acc, terms_lds[b * cols + lc]);
                const float final_total = gdnFold16Ascending(part_acc);
                if (p == 0u) {
                    preAttnStoreFloatGlobal(projection.output, column, final_total);
                    if constexpr (InlineConv) if (do_conv) {
#if defined(__HIP_DEVICE_COMPILE__)
                        // Anchor conv consumption after gdnFold16Ascending so LLVM keeps the 8 global
                        // conv loads overlapped with the LDS fold instead of hoisting s_waitcnt(0) ahead.
                        asm volatile(""
                            : "+v"(c0), "+v"(c1), "+v"(c2),
                              "+v"(w0), "+v"(w1), "+v"(w2), "+v"(w3), "+v"(b_val)
                            : "v"(final_total));
#endif
                        const std::size_t s_base = static_cast<std::size_t>(column) * 3u;
                        float sum = 0.0f;
                        sum += c0 * w0;
                        sum += c1 * w1;
                        sum += c2 * w2;
                        sum += final_total * w3;
                        if (conv_bias) sum += b_val;
                        preAttnStoreFloatGlobal(conv_state, s_base + 0u, c1);
                        preAttnStoreFloatGlobal(conv_state, s_base + 1u, c2);
                        preAttnStoreFloatGlobal(conv_state, s_base + 2u, final_total);
                        preAttnStoreFloatGlobal(gdn_recurrence_in, column, sum / (1.0f + expf(-sum)));
                    }
                }
            }
            if constexpr (WithDeferredFlush && !InlineConv && CompactPath) {
                if (deferred_state->active && cb == c_begin && c_off == 0u) {
                    const unsigned fold_tid_end = (16u * sub_c + 63u) & ~63u;
                    const bool overlapped = (fold_tid_end < NT);
                    if (!overlapped || tid >= fold_tid_end) {
                        flushDeferredGDNStateRange(
                            *deferred_state, deferred_lds_base, recurrence_state_out,
                            overlapped ? (tid - fold_tid_end) : tid,
                            overlapped ? (NT - fold_tid_end) : NT);
                    }
                    deferred_state->active = false;
                }
            }
        }
        if (cb + max_chunk_cols < c_end)
            llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
    }
}

/** @brief 1-pass float4 exact 0-ULP original_single_q8 publisher into bank-conflict-free PreAttnQ8Block48 LDS. */
__device__ __forceinline__ void publishSingleQ8FourLds(
    float4 val, unsigned quad, PreAttnQ8Block48* act_lds)
{
    float maximum;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
    maximum = llaminar2::rocm::full_hc_native::prefixQuietMax32(val);
#else
    float a = fabsf(val.x), b = fabsf(val.y), c = fabsf(val.z), d = fabsf(val.w);
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        a = fmaxf(a, __shfl_down(a, offset, 8));
        b = fmaxf(b, __shfl_down(b, offset, 8));
        c = fmaxf(c, __shfl_down(c, offset, 8));
        d = fmaxf(d, __shfl_down(d, offset, 8));
    }
    maximum = __shfl(fmaxf(fmaxf(a, c), fmaxf(b, d)), 0, 8);
#endif
    const float scale = llaminar2::rocm::decode_equivalent::q8Scale(maximum);
    const float inverse = 1.0f / scale;
    const int q0_i = llaminar2::rocm::decode_equivalent::quantizeQ8(val.x, inverse);
    const int q1_i = llaminar2::rocm::decode_equivalent::quantizeQ8(val.y, inverse);
    const int q2_i = llaminar2::rocm::decode_equivalent::quantizeQ8(val.z, inverse);
    const int q3_i = llaminar2::rocm::decode_equivalent::quantizeQ8(val.w, inverse);
    const unsigned packed = (static_cast<unsigned>(q0_i) & 255u)
        | ((static_cast<unsigned>(q1_i) & 255u) << 8)
        | ((static_cast<unsigned>(q2_i) & 255u) << 16)
        | ((static_cast<unsigned>(q3_i) & 255u) << 24);
    int sum_a = (q0_i + q1_i) + (q2_i + q3_i);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
    sum_a += __builtin_amdgcn_mov_dpp(sum_a, 0xb1, 0xf, 0xf, true);
    sum_a += __builtin_amdgcn_mov_dpp(sum_a, 0x4e, 0xf, 0xf, true);
    sum_a += __builtin_amdgcn_mov_dpp(sum_a, 0x104, 0xf, 0xf, true);
#else
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1)
        sum_a += __shfl_down(sum_a, offset, 8);
#endif
    auto& blk = act_lds[quad >> 3];
    blk.qs[quad & 7u] = __builtin_bit_cast(std::int32_t, packed);
    if ((quad & 7u) == 0u) {
        blk.scale = scale;
        blk.sum_a = sum_a;
    }
}

/** @brief Exact ordered four-segment quarter dot using preloaded VGPRs + 1-cycle GFX906 DPP row_shr:1 (0 ds_bpermute!). */
__device__ __forceinline__ float gdnOrderedQuarterDot8Reg(
    const float (&state)[8],
    float __attribute__((ext_vector_type(4))) v0,
    float __attribute__((ext_vector_type(4))) v1,
    int segment, int quarter)
{
    float accumulator = 0.0f;
#pragma unroll 1
    for (int owner = 0; owner < 4; ++owner) {
        if (segment == owner) {
            asm volatile("v_fma_f32 %0, %1, %2, %0" : "+v"(accumulator) : "v"(state[0]), "v"(v0[0]));
            asm volatile("v_fma_f32 %0, %1, %2, %0" : "+v"(accumulator) : "v"(state[1]), "v"(v0[1]));
            asm volatile("v_fma_f32 %0, %1, %2, %0" : "+v"(accumulator) : "v"(state[2]), "v"(v0[2]));
            asm volatile("v_fma_f32 %0, %1, %2, %0" : "+v"(accumulator) : "v"(state[3]), "v"(v0[3]));
            asm volatile("v_fma_f32 %0, %1, %2, %0" : "+v"(accumulator) : "v"(state[4]), "v"(v1[0]));
            asm volatile("v_fma_f32 %0, %1, %2, %0" : "+v"(accumulator) : "v"(state[5]), "v"(v1[1]));
            asm volatile("v_fma_f32 %0, %1, %2, %0" : "+v"(accumulator) : "v"(state[6]), "v"(v1[2]));
            asm volatile("v_fma_f32 %0, %1, %2, %0" : "+v"(accumulator) : "v"(state[7]), "v"(v1[3]));
        }
        if (owner < 3) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
            (void)quarter;
            accumulator = __builtin_bit_cast(float,
                __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, accumulator), 0x111, 0xf, 0xf, true));
#else
            accumulator = __shfl(accumulator, quarter * 4 + owner, 16);
#endif
        }
    }
    return accumulator;
}

/** @brief Exact ordered four-segment quarter dot matching rocm_gdn_value_major_scalar_kernel (2x ds_read_b128). */
__device__ __forceinline__ float gdnOrderedQuarterDot8Lds(
    const float (&state)[8], const float* lds_vec, unsigned key_begin, int segment, int quarter)
{
    using RawLdsFloat4 = float __attribute__((ext_vector_type(4)));
    const auto* vec4_lds = (const RawLdsFloat4 __attribute__((opencl_local))*)(
        (const unsigned char __attribute__((opencl_local))*)lds_vec);
    float accumulator = 0.0f;
#pragma unroll 1
    for (int owner = 0; owner < 4; ++owner) {
        if (segment == owner) {
            const RawLdsFloat4 v0 = vec4_lds[(key_begin >> 2) + 0u];
            asm volatile("v_fma_f32 %0, %1, %2, %0" : "+v"(accumulator) : "v"(state[0]), "v"(v0[0]));
            asm volatile("v_fma_f32 %0, %1, %2, %0" : "+v"(accumulator) : "v"(state[1]), "v"(v0[1]));
            asm volatile("v_fma_f32 %0, %1, %2, %0" : "+v"(accumulator) : "v"(state[2]), "v"(v0[2]));
            asm volatile("v_fma_f32 %0, %1, %2, %0" : "+v"(accumulator) : "v"(state[3]), "v"(v0[3]));
            const RawLdsFloat4 v1 = vec4_lds[(key_begin >> 2) + 1u];
            asm volatile("v_fma_f32 %0, %1, %2, %0" : "+v"(accumulator) : "v"(state[4]), "v"(v1[0]));
            asm volatile("v_fma_f32 %0, %1, %2, %0" : "+v"(accumulator) : "v"(state[5]), "v"(v1[1]));
            asm volatile("v_fma_f32 %0, %1, %2, %0" : "+v"(accumulator) : "v"(state[6]), "v"(v1[2]));
            asm volatile("v_fma_f32 %0, %1, %2, %0" : "+v"(accumulator) : "v"(state[7]), "v"(v1[3]));
        }
        if (owner < 3)
            accumulator = __shfl(accumulator, quarter * 4 + owner, 16);
    }
    return accumulator;
}

/** @brief Exact 0-ULP 64-lane butterfly sum (32,16 shfl_xor + 8,4,2,1 1-cycle GFX906 DPP + readlane(0)). */
__device__ __forceinline__ float gdnWaveSumXor64Exact(float v) noexcept
{
#pragma clang fp contract(off)
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
    v = llaminar2::device_fp32_contract::add(v, __shfl_xor(v, 32));
    v = llaminar2::device_fp32_contract::add(v, __shfl_xor(v, 16));
    v = llaminar2::device_fp32_contract::add(v, gdnDppMove<0x108>(v));
    v = llaminar2::device_fp32_contract::add(v, gdnDppMove<0x104>(v));
    v = llaminar2::device_fp32_contract::add(v, gdnDppMove<0x4e>(v));
    v = llaminar2::device_fp32_contract::add(v, gdnDppMove<0xb1>(v));
    return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 0));
#else
#pragma unroll
    for (int off = 32; off > 0; off >>= 1)
        v = llaminar2::device_fp32_contract::add(v, __shfl_xor(v, off));
    return v;
#endif
}

/** @brief Zero-ds_bpermute width-32 non-negative fmaxf via 4x 1-cycle GFX906 DPP row_shl + 4 readlanes. */
__device__ __forceinline__ float gdnWidth32MaxExact(float v, unsigned lane) noexcept
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
    v = fmaxf(v, gdnDppMove<0x108>(v));
    v = fmaxf(v, gdnDppMove<0x104>(v));
    v = fmaxf(v, gdnDppMove<0x102>(v));
    v = fmaxf(v, gdnDppMove<0x101>(v));
    const float m0 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 0));
    const float m1 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 16));
    const float m2 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 32));
    const float m3 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 48));
    return ((lane & 32u) == 0u) ? fmaxf(m0, m1) : fmaxf(m2, m3);
#else
    (void)lane;
#pragma unroll
    for (int shift = 16; shift > 0; shift >>= 1)
        v = fmaxf(v, __shfl_down(v, shift, 32));
    return __shfl(v, 0, 32);
#endif
}

/** @brief Zero-ds_bpermute 4-lane Q8 byte pack via 3x 1-cycle GFX906 DPP quad_perm. */
__device__ __forceinline__ std::uint32_t gdnPackQuadQ8Exact(int q, unsigned sub) noexcept
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
    (void)sub;
    const std::uint32_t b0 = static_cast<std::uint8_t>(q);
    const std::uint32_t b1 = static_cast<std::uint8_t>(__builtin_amdgcn_mov_dpp(q, 0x55, 0xf, 0xf, true));
    const std::uint32_t b2 = static_cast<std::uint8_t>(__builtin_amdgcn_mov_dpp(q, 0xaa, 0xf, 0xf, true));
    const std::uint32_t b3 = static_cast<std::uint8_t>(__builtin_amdgcn_mov_dpp(q, 0xff, 0xf, 0xf, true));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#else
    const int base_sub = static_cast<int>(sub & ~3u);
    std::uint32_t packed = static_cast<std::uint8_t>(q);
    packed |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(__shfl(q, base_sub + 1, 32))) << 8;
    packed |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(__shfl(q, base_sub + 2, 32))) << 16;
    packed |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(__shfl(q, base_sub + 3, 32))) << 24;
    return packed;
#endif
}

/** @brief Exact ascending 0..3 quarter fold on lane 0 of each 16-lane group using 1-cycle GFX906 DPP row_shl (0 ds_bpermute!). */
__device__ __forceinline__ float gdnOrderedQuarterFoldLane0(float quarter_value)
{
    float total = 0.0f;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
    total += gdnDppMove<0x103>(quarter_value);
    total += gdnDppMove<0x107>(quarter_value);
    total += gdnDppMove<0x10b>(quarter_value);
    total += gdnDppMove<0x10f>(quarter_value);
#else
#pragma unroll
    for (int quarter = 0; quarter < 4; ++quarter)
        total += __shfl(quarter_value, quarter * 4 + 3, 16);
#endif
    return total;
}

/** @brief Exact ascending 0..3 quarter fold matching rocm_gdn_value_major_scalar_kernel. */
__device__ __forceinline__ float gdnOrderedQuarterFold(float quarter_value)
{
    float total = 0.0f;
#pragma unroll
    for (int quarter = 0; quarter < 4; ++quarter)
        total += __shfl(quarter_value, quarter * 4 + 3, 16);
    return total;
}

/** @brief Widen with the original floating GEMM's NaN spelling and exact finite conversion. */
__device__ __forceinline__ float originalHalfWiden(std::uint16_t half)
{
    const auto native=__float_as_uint(__half2float(__ushort_as_half(half)));
    const auto nan=(std::uint32_t(half&0x8000u)<<16)|0x7f800000u|
        (std::uint32_t(half&0x03ffu)<<13);
    const auto mask=0u-std::uint32_t((half&0x7fffu)>0x7c00u);
    return __uint_as_float(native^((native^nan)&mask));
}

/** @brief One wave executes the original 256 logical partials with compact 1-copy loop and AS3 LDS mixed. */
__device__ __forceinline__ void completeHalfOutput(
    const std::uint16_t* mixed_fp16_lds, const std::uint16_t* weight, float* out)
{
    const unsigned lane = threadIdx.x & 63u;
    const auto* m_lds = (const std::uint16_t __attribute__((opencl_local))*)(
        (const unsigned char __attribute__((opencl_local))*)mixed_fp16_lds);
    float partial[4]{};
    constexpr unsigned kSteps = E / 256u;
    const auto w_view = llaminar2::rocm::full_hc_native::makeSlcBufferView(weight);
#pragma unroll 1
    for (unsigned step = 0u; step < kSteps; ++step) {
        const unsigned cb = step * 256u;
        const std::uint16_t c0 = llaminar2::rocm::full_hc_native::slcBufLoadU16(w_view, (cb + lane) << 1);
        const std::uint16_t c1 = llaminar2::rocm::full_hc_native::slcBufLoadU16(w_view, (cb + 64u + lane) << 1);
        const std::uint16_t c2 = llaminar2::rocm::full_hc_native::slcBufLoadU16(w_view, (cb + 128u + lane) << 1);
        const std::uint16_t c3 = llaminar2::rocm::full_hc_native::slcBufLoadU16(w_view, (cb + 192u + lane) << 1);
        partial[0] += originalHalfWiden(m_lds[cb + lane]) * originalHalfWiden(c0);
        partial[1] += originalHalfWiden(m_lds[cb + 64u + lane]) * originalHalfWiden(c1);
        partial[2] += originalHalfWiden(m_lds[cb + 128u + lane]) * originalHalfWiden(c2);
        partial[3] += originalHalfWiden(m_lds[cb + 192u + lane]) * originalHalfWiden(c3);
    }
    float value = (partial[0] + partial[2]) + (partial[1] + partial[3]);
    for (unsigned stride = 32u; stride > 0u; stride >>= 1)
        value += __shfl_down(value, stride, 64);
    if (lane == 0u) *out = value;
}

/** @brief Exact 256-partial FP32 alpha/beta projection for quantized-source Q8_0->FP32 GDN controls. */
__device__ __forceinline__ void completeFloatOutput(
    const float* mixed_fp32_lds, const float* weight, float* out)
{
    const unsigned lane = threadIdx.x & 63u;
    const auto* m_lds = (const float __attribute__((opencl_local))*)(
        (const unsigned char __attribute__((opencl_local))*)mixed_fp32_lds);
    float partial[4]{};
    constexpr unsigned kSteps = E / 256u;
    const auto w_view = llaminar2::rocm::full_hc_native::makeSlcBufferView(weight);
#pragma unroll 1
    for (unsigned step = 0u; step < kSteps; ++step) {
        const unsigned cb = step * 256u;
        const float c0 = __uint_as_float(llaminar2::rocm::full_hc_native::slcBufLoadU32(w_view, (cb + lane) << 2));
        const float c1 = __uint_as_float(llaminar2::rocm::full_hc_native::slcBufLoadU32(w_view, (cb + 64u + lane) << 2));
        const float c2 = __uint_as_float(llaminar2::rocm::full_hc_native::slcBufLoadU32(w_view, (cb + 128u + lane) << 2));
        const float c3 = __uint_as_float(llaminar2::rocm::full_hc_native::slcBufLoadU32(w_view, (cb + 192u + lane) << 2));
        partial[0] += m_lds[cb + lane] * c0;
        partial[1] += m_lds[cb + 64u + lane] * c1;
        partial[2] += m_lds[cb + 128u + lane] * c2;
        partial[3] += m_lds[cb + 192u + lane] * c3;
    }
    float value = (partial[0] + partial[2]) + (partial[1] + partial[3]);
    for (unsigned stride = 32u; stride > 0u; stride >>= 1)
        value += __shfl_down(value, stride, 64);
    if (lane == 0u) *out = value;
}

/** @brief Phase-exclusive static LDS shared between HC prefix, early Q8 bank, recurrence Q/K/norm, and GDN output Q8 bank. */
union PreAttentionShared
{
    llaminar2::rocm::FullNativeHCFFNPrefixScratch hc;
    PreAttnQ8Block48 activation[E / 32];
    struct {
        float q_head[128];
        float k_head[128];
        float gamma_eff[128];
        float gate_act[128];
        float scalars[6]; // [0..1]=q_sq/sq_part, [2..3]=k_sq, [4]=decay, [5]=beta_h
        unsigned finished_chunks;
    } rec;
    PreAttnQ8Block48 out_q8[kMaxFullGDNOutBlocks];
};
static_assert(sizeof(PreAttentionShared) == kMaxFullGDNOutBlocks * sizeof(PreAttnQ8Block48));

/** @brief Execute exact ValueMajor M1 GDN recurrence + last-CTA inline gated RMSNorm + Q8 pack (returns whether this CTA authored Q8 outputs). */
template<bool CompactPath = false>
__device__ __forceinline__ bool executeFullGDNRecurrenceAndNorm(
    const FullGDNChain& full,
    const ProbeProjection& z,
    const HalfPointers& half,
    PreAttnQ8Block48* gdn_out_q8_global,
    std::uint32_t* head_done,
    PreAttentionShared& shared,
    unsigned char* dynamic_storage,
    unsigned dynamic_bytes,
    unsigned min_ssm_lds_bytes,
    DeferredGDNStateFlush& deferred_out)
{
    bool authored_q8 = false;
    deferred_out = {};
    const unsigned n_v = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(full.n_v_heads));
    const unsigned n_k = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(full.n_k_heads));
    // Utilize ALL available CUs (e.g. 5 chunks/head x 12 heads = 60/60 CUs on MI50!).
    const unsigned chunks_per_head = __builtin_amdgcn_readfirstlane(
        (n_v > 0u && gridDim.x >= n_v) ? min(128u, gridDim.x / n_v) : 1u);
    const unsigned total_chunks = __builtin_amdgcn_readfirstlane(n_v * chunks_per_head);
    const bool single_chunk_cta = CompactPath ? true : __builtin_amdgcn_readfirstlane(total_chunks <= gridDim.x);
    if constexpr (CompactPath) {
        if (__builtin_expect(total_chunks > gridDim.x || chunks_per_head < 2u, 0)) __builtin_trap();
    }
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 63u;
    const unsigned key_span = __builtin_amdgcn_readfirstlane(n_k * 128u);
    const float* raw = full.gdn_recurrence_in;

    const auto cph_div = llaminar2::rocm::full_hc_native::PrefixFastDiv32::make(chunks_per_head);
    const auto run_chunk = [&](unsigned chunk_id) {
        unsigned h_raw = 0u, c_raw = 0u, vi_begin_raw = 0u, vi_end_raw = 0u, rem = 0u;
        cph_div.divmod(chunk_id, h_raw, c_raw);
        cph_div.divmod(c_raw * 128u, vi_begin_raw, rem);
        cph_div.divmod((c_raw + 1u) * 128u, vi_end_raw, rem);
        const unsigned h = __builtin_amdgcn_readfirstlane(h_raw);
        const unsigned vi_begin = __builtin_amdgcn_readfirstlane(vi_begin_raw);
        const unsigned vi_end = __builtin_amdgcn_readfirstlane(vi_end_raw);
        const unsigned cols_per_chunk = __builtin_amdgcn_readfirstlane(vi_end - vi_begin);
        int source_head = static_cast<int>(h) + full.global_v_offset;
        source_head %= static_cast<int>(n_k);
        if (source_head < 0) source_head += static_cast<int>(n_k);
        source_head = __builtin_amdgcn_readfirstlane(source_head);

        // Prefetch the chunk's recurrence_state float4s AT THE TOP of the loop BEFORE Q/K L2-norm
        // + softplus/expf via GFX9 slc-only (aux=2, L1-cached L2-bypass) buffer loads so adjacent
        // +0B/+16B float4s share one 64B HBM2 fetch in L1 while keeping 27.6 MB/tok out of L2!
        const bool single_pass = CompactPath ? true : __builtin_amdgcn_readfirstlane(cols_per_chunk <= (NT >> 4));
        if constexpr (CompactPath) {
            if (__builtin_expect(cols_per_chunk > (NT >> 4), 0)) __builtin_trap();
        }
        const unsigned pre_local_vi = tid >> 4;
        const unsigned pre_key_begin = (tid & 15u) * 8u;
        const auto rec_view = llaminar2::rocm::full_hc_native::makeSlcBufferView(
            full.recurrence_state + (h * 128u + vi_begin) * 128u);
        float4 pre_s0{}, pre_s1{};
        float pre_val = 0.0f;
        if (single_pass && pre_local_vi < cols_per_chunk) {
            const std::uint32_t byte_off = tid << 5; // (pre_local_vi * 128u + pre_key_begin) * 4u
            const int4 r0 = llaminar2::rocm::full_hc_native::slcBufLoadInt4(rec_view, byte_off);
            const int4 r1 = llaminar2::rocm::full_hc_native::slcBufLoadInt4(rec_view, byte_off + 16u);
            pre_s0 = make_float4(__int_as_float(r0.x), __int_as_float(r0.y), __int_as_float(r0.z), __int_as_float(r0.w));
            pre_s1 = make_float4(__int_as_float(r1.x), __int_as_float(r1.y), __int_as_float(r1.z), __int_as_float(r1.w));
            if ((tid & 15u) == 0u)
                pre_val = native_global_weight_read<float>(raw + 2u * key_span + h * 128u + vi_begin + pre_local_vi);
        }

        // Stage Q/K, decay, beta, and (CompactPath) gamma/gate concurrently on disjoint waves 8..15
        // BEFORE ONE single LDS-only workgroupJoin so waves 0..7's cold HBM2 recurrence_state reads
        // (up to 32 cols/chunk = 512 threads on 56-CU MI50 grids) never stall Q/K L2-norm in vmcnt!
        if constexpr (CompactPath) {
            const unsigned wave = __builtin_amdgcn_readfirstlane(tid >> 6);
            if (wave == 8u || wave == 9u) {
                const bool is_k = (wave == 9u);
                const unsigned src_off = static_cast<unsigned>(source_head) * 128u + (is_k ? key_span : 0u);
                const float v0 = native_global_weight_read<float>(raw + src_off + lane);
                const float v1 = native_global_weight_read<float>(raw + src_off + 64u + lane);
                float inv = is_k ? 1.0f : rsqrtf(128.0f);
                if (full.use_qk_l2norm) {
#pragma clang fp contract(off)
                    const float sq0 = gdnWaveSumXor64Exact(v0 * v0);
                    const float sq1 = gdnWaveSumXor64Exact(v1 * v1);
                    float total = 0.0f;
                    total += sq0; total += sq1;
                    total += 0.0f; total += 0.0f;
                    inv = (is_k ? 1.0f : rsqrtf(128.0f)) / sqrtf(total + 1e-6f);
                }
                float* dst = is_k ? shared.rec.k_head : shared.rec.q_head;
                dst[lane] = (is_k && !full.use_qk_l2norm) ? v0 : (v0 * inv);
                dst[64u + lane] = (is_k && !full.use_qk_l2norm) ? v1 : (v1 * inv);
            } else if (wave == 10u) {
                if (lane == 0u) {
                    const float x = half.raw_alpha[h] + full.dt_bias[h];
                    const float sp = x > 20.0f ? x : log1pf(expf(x));
                    shared.rec.scalars[4] = expf(full.A_log[h] * sp);
                }
            } else if (wave == 11u) {
                if (lane == 0u) {
                    shared.rec.scalars[5] = 1.0f / (1.0f + expf(-half.raw_beta[h]));
                }
            } else if (tid >= 896u) {
                const unsigned idx = tid - 896u;
                const float gamma_raw = native_global_weight_read<float>(full.ssm_norm_gamma + idx);
                const float gate_val = native_global_weight_read<float>(z.output + h * 128u + idx);
                shared.rec.gamma_eff[idx] = full.ssm_norm_subtract_one ? (1.0f + gamma_raw) : gamma_raw;
                float gate_act = gate_val;
                if (full.ssm_norm_activation != llaminar2::GatedNormActivation::Identity) {
                    const float denom = 1.0f + expf(-gate_val);
                    const float num = (full.ssm_norm_activation == llaminar2::GatedNormActivation::SiLU)
                        ? gate_val : 1.0f;
                    gate_act = num / denom;
                }
                shared.rec.gate_act[idx] = gate_act;
            }
            llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
        } else {
            if (tid < 128u) {
                const unsigned src_off = static_cast<unsigned>(source_head) * 128u + tid;
                const float qv = native_global_weight_read<float>(raw + src_off);
                const float kv = native_global_weight_read<float>(raw + key_span + src_off);
                shared.rec.q_head[tid] = qv;
                shared.rec.k_head[tid] = kv;
                if (full.use_qk_l2norm) {
#pragma clang fp contract(off)
                    float q_sq = qv * qv;
                    float k_sq = kv * kv;
                    for (int offset = 32; offset > 0; offset >>= 1) {
                        q_sq += __shfl_xor(q_sq, offset);
                        k_sq += __shfl_xor(k_sq, offset);
                    }
                    if (lane == 0u) {
                        shared.rec.scalars[tid >> 6] = q_sq;
                        shared.rec.scalars[2u + (tid >> 6)] = k_sq;
                    }
                }
            }
            if (tid == 128u) {
                const float x = half.raw_alpha[h] + full.dt_bias[h];
                const float sp = x > 20.0f ? x : log1pf(expf(x));
                shared.rec.scalars[4] = expf(full.A_log[h] * sp);
            }
            if (tid == 192u) {
                shared.rec.scalars[5] = 1.0f / (1.0f + expf(-half.raw_beta[h]));
            }
            llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
            if (tid < 128u) {
                float q_inv = rsqrtf(128.0f);
                float k_inv = 1.0f;
                if (full.use_qk_l2norm) {
#pragma clang fp contract(off)
                    float q_total = 0.0f, k_total = 0.0f;
                    q_total += shared.rec.scalars[0]; q_total += shared.rec.scalars[1];
                    q_total += 0.0f; q_total += 0.0f;
                    k_total += shared.rec.scalars[2]; k_total += shared.rec.scalars[3];
                    k_total += 0.0f; k_total += 0.0f;
                    q_inv = rsqrtf(128.0f) / sqrtf(q_total + 1e-6f);
                    k_inv = 1.0f / sqrtf(k_total + 1e-6f);
                }
                shared.rec.q_head[tid] *= q_inv;
                if (full.use_qk_l2norm)
                    shared.rec.k_head[tid] *= k_inv;
            }
            llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
        }

        // 1024 threads / 16 lanes = 64 value columns per pass. Only state[8] + k_or_q[8] live in VGPRs!
        using RawGlobalFloat4 = float __attribute__((ext_vector_type(4)));
        using RawLdsFloat4 = float __attribute__((ext_vector_type(4)));
        const unsigned state_bytes = __builtin_amdgcn_readfirstlane(cols_per_chunk * 512u);
        const bool defer_state_lds = __builtin_amdgcn_readfirstlane(
            single_pass && (state_bytes <= dynamic_bytes));
        const bool defer_past_ssm = __builtin_amdgcn_readfirstlane(
            single_chunk_cta && defer_state_lds && (state_bytes + min_ssm_lds_bytes <= dynamic_bytes));
        const unsigned state_lds_off = __builtin_amdgcn_readfirstlane(
            defer_past_ssm ? (dynamic_bytes - state_bytes) : 0u);
        const unsigned chunk_threads = __builtin_amdgcn_readfirstlane(cols_per_chunk * 16u);
        auto* lds_f4 = (RawLdsFloat4 __attribute__((opencl_local))*)(
            (unsigned char __attribute__((opencl_local))*)(dynamic_storage + state_lds_off));
        if (single_pass) {
            if (pre_local_vi < cols_per_chunk) {
                const unsigned group_lane = tid & 15u;
                const unsigned key_begin = pre_key_begin;
                const unsigned vi = vi_begin + pre_local_vi;
                const float decay = shared.rec.scalars[4];
                float state[8];
                state[0] = pre_s0.x * decay; state[1] = pre_s0.y * decay;
                state[2] = pre_s0.z * decay; state[3] = pre_s0.w * decay;
                state[4] = pre_s1.x * decay; state[5] = pre_s1.y * decay;
                state[6] = pre_s1.z * decay; state[7] = pre_s1.w * decay;
                const auto* k4_lds = (const RawLdsFloat4 __attribute__((opencl_local))*)(
                    (const unsigned char __attribute__((opencl_local))*)shared.rec.k_head);
                const RawLdsFloat4 k0 = k4_lds[(key_begin >> 2) + 0u];
                const RawLdsFloat4 k1 = k4_lds[(key_begin >> 2) + 1u];
                const float kv_lane0 = gdnOrderedQuarterFoldLane0(
                    gdnOrderedQuarterDot8Reg(state, k0, k1,
                        static_cast<int>(group_lane & 3u), static_cast<int>(group_lane >> 2)));
                const float delta = __shfl((pre_val - kv_lane0) * shared.rec.scalars[5], 0, 16);
                asm volatile("v_fma_f32 %0, %1, %2, %0" : "+v"(state[0]) : "v"(k0[0]), "v"(delta));
                asm volatile("v_fma_f32 %0, %1, %2, %0" : "+v"(state[1]) : "v"(k0[1]), "v"(delta));
                asm volatile("v_fma_f32 %0, %1, %2, %0" : "+v"(state[2]) : "v"(k0[2]), "v"(delta));
                asm volatile("v_fma_f32 %0, %1, %2, %0" : "+v"(state[3]) : "v"(k0[3]), "v"(delta));
                asm volatile("v_fma_f32 %0, %1, %2, %0" : "+v"(state[4]) : "v"(k1[0]), "v"(delta));
                asm volatile("v_fma_f32 %0, %1, %2, %0" : "+v"(state[5]) : "v"(k1[1]), "v"(delta));
                asm volatile("v_fma_f32 %0, %1, %2, %0" : "+v"(state[6]) : "v"(k1[2]), "v"(delta));
                asm volatile("v_fma_f32 %0, %1, %2, %0" : "+v"(state[7]) : "v"(k1[3]), "v"(delta));
                const auto* q4_lds = (const RawLdsFloat4 __attribute__((opencl_local))*)(
                    (const unsigned char __attribute__((opencl_local))*)shared.rec.q_head);
                const RawLdsFloat4 q0 = q4_lds[(key_begin >> 2) + 0u];
                const RawLdsFloat4 q1 = q4_lds[(key_begin >> 2) + 1u];
                const float out = gdnOrderedQuarterFoldLane0(
                    gdnOrderedQuarterDot8Reg(state, q0, q1,
                        static_cast<int>(group_lane & 3u), static_cast<int>(group_lane >> 2)));
                if (group_lane == 0u)
                    full.attn_output[h * 128u + vi] = out;
                if (defer_state_lds) {
                    lds_f4[2u * tid + 0u] = RawLdsFloat4{state[0], state[1], state[2], state[3]};
                    lds_f4[2u * tid + 1u] = RawLdsFloat4{state[4], state[5], state[6], state[7]};
                } else {
                    float* col_out = full.recurrence_state + ((h * 128u + vi) * 128u + key_begin);
                    native_nt_store_float4(col_out, state[0], state[1], state[2], state[3]);
                    native_nt_store_float4(col_out + 4u, state[4], state[5], state[6], state[7]);
                }
            }
        } else if constexpr (!CompactPath) {
#pragma unroll 1
            for (unsigned local_vi = tid >> 4; local_vi < cols_per_chunk; local_vi += (NT >> 4)) {
                const unsigned group_lane = tid & 15u;
                const unsigned key_begin = group_lane * 8u;
                const unsigned vi = vi_begin + local_vi;
                float state[8];
                {
                    const float decay = shared.rec.scalars[4];
                    const float* col_in = full.recurrence_state + ((h * 128u + vi) * 128u + key_begin);
                    const float4 s0 = native_global_weight_read<float4>(col_in);
                    const float4 s1 = native_global_weight_read<float4>(col_in + 4u);
                    state[0] = s0.x * decay; state[1] = s0.y * decay;
                    state[2] = s0.z * decay; state[3] = s0.w * decay;
                    state[4] = s1.x * decay; state[5] = s1.y * decay;
                    state[6] = s1.z * decay; state[7] = s1.w * decay;
                }
                const float kv = gdnOrderedQuarterFold(
                    gdnOrderedQuarterDot8Lds(state, shared.rec.k_head, key_begin,
                        static_cast<int>(group_lane & 3u), static_cast<int>(group_lane >> 2)));
                float value = 0.0f;
                if (group_lane == 0u)
                    value = native_global_weight_read<float>(raw + 2u * key_span + h * 128u + vi);
                value = __shfl(value, 0, 16);
                const float delta = (value - kv) * shared.rec.scalars[5];
#pragma unroll
                for (unsigned i = 0; i < 8u; ++i) {
                    const float kval = shared.rec.k_head[key_begin + i];
                    asm volatile("v_fma_f32 %0, %1, %2, %0" : "+v"(state[i]) : "v"(kval), "v"(delta));
                }
                const float out = gdnOrderedQuarterFold(
                    gdnOrderedQuarterDot8Lds(state, shared.rec.q_head, key_begin,
                        static_cast<int>(group_lane & 3u), static_cast<int>(group_lane >> 2)));
                if (group_lane == 0u)
                    full.attn_output[h * 128u + vi] = out;
                auto* col_out = reinterpret_cast<RawGlobalFloat4 __attribute__((address_space(1)))*>(
                    reinterpret_cast<std::uintptr_t>(full.recurrence_state + ((h * 128u + vi) * 128u + key_begin)));
                col_out[0] = RawGlobalFloat4{state[0], state[1], state[2], state[3]};
                col_out[1] = RawGlobalFloat4{state[4], state[5], state[6], state[7]};
            }
        }

        if constexpr (!CompactPath) {
            if (tid >= 896u) {
                const unsigned idx = tid - 896u;
                const float gamma_raw = native_global_weight_read<float>(full.ssm_norm_gamma + idx);
                const float gate_val = native_global_weight_read<float>(z.output + h * 128u + idx);
                shared.rec.gamma_eff[idx] = full.ssm_norm_subtract_one ? (1.0f + gamma_raw) : gamma_raw;
                float gate_act = gate_val;
                if (full.ssm_norm_activation != llaminar2::GatedNormActivation::Identity) {
                    const float denom = 1.0f + expf(-gate_val);
                    const float num = (full.ssm_norm_activation == llaminar2::GatedNormActivation::SiLU)
                        ? gate_val : 1.0f;
                    gate_act = num / denom;
                }
                shared.rec.gate_act[idx] = gate_act;
            }
        }

        // Release ONLY waves 0..chunk_threads' tiny attn_output stores to L2 BEFORE wave 0 signals head_done[h].
        if (!single_pass || tid < chunk_threads) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#else
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#endif
        }
        llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();

        if constexpr (CompactPath) {
            // Wave 0 owns head_done + 1-wave unrolled 2-element Gated RMSNorm + Q8 pack -> eliminates TWO
            // 16-wave workgroupJoin barriers on ALL 60 CTAs x 36L (waves 1..15 fall straight to Barrier B)!
            if (__builtin_amdgcn_readfirstlane(tid >> 6) == 0u) {
                unsigned done = 0u;
                if (tid == 0u) {
                    done = __hip_atomic_fetch_add(
                        head_done + h, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT) + 1u;
                }
                done = __builtin_amdgcn_readfirstlane(done);
                if (done == chunks_per_head) {
                    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
                    authored_q8 = true;
                    const unsigned head_off = h * 128u;
                    const float val0 = native_global_weight_read<float>(full.attn_output + head_off + lane);
                    const float val1 = native_global_weight_read<float>(full.attn_output + head_off + 64u + lane);
                    const float sq0 = gdnWaveSumXor64Exact(llaminar2::device_fp32_contract::multiply(val0, val0));
                    const float sq1 = gdnWaveSumXor64Exact(llaminar2::device_fp32_contract::multiply(val1, val1));
                    const float total = sq0 + sq1;
                    const float inv_rms = rsqrtf(
                        llaminar2::device_fp32_contract::add(total * (1.0f / 128.0f), full.ssm_norm_eps));
#pragma unroll 1
                    for (unsigned hi = 0u; hi < 2u; ++hi) {
                        const float val = (hi == 0u) ? val0 : val1;
                        const unsigned elem_idx = (hi << 6) + lane;
                        const float norm_val = (val * inv_rms) * shared.rec.gamma_eff[elem_idx];
                        const float out_val = norm_val * shared.rec.gate_act[elem_idx];
                        full.attn_output[head_off + elem_idx] = out_val;
                        const float maximum = gdnWidth32MaxExact(fabsf(out_val), lane);
                        const float scale = llaminar2::rocm::decode_equivalent::q8Scale(maximum);
                        const float inverse = 1.0f / scale;
                        const int q = llaminar2::rocm::decode_equivalent::quantizeQ8(out_val, inverse);
                        const unsigned sub = lane & 31u;
                        const unsigned blk = (hi << 1) + (lane >> 5);
                        const std::uint32_t packed = gdnPackQuadQ8Exact(q, sub);
                        int sum_a = q;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
                        sum_a += __builtin_amdgcn_mov_dpp(sum_a, 0xb1, 0xf, 0xf, true);
                        sum_a += __builtin_amdgcn_mov_dpp(sum_a, 0x4e, 0xf, 0xf, true);
                        sum_a += __builtin_amdgcn_mov_dpp(sum_a, 0x104, 0xf, 0xf, true);
                        sum_a += __builtin_amdgcn_mov_dpp(sum_a, 0x108, 0xf, 0xf, true);
                        sum_a += __shfl_down(sum_a, 16, 32);
#else
#pragma unroll
                        for (int shift = 16; shift > 0; shift >>= 1)
                            sum_a += __shfl_down(sum_a, shift, 32);
#endif
                        auto& dst = gdn_out_q8_global[h * 4u + blk];
                        if ((sub & 3u) == 0u) dst.qs[sub >> 2] = __builtin_bit_cast(std::int32_t, packed);
                        if (sub == 0u) {
                            dst.scale = scale;
                            dst.sum_a = sum_a;
                        }
                    }
                }
            }
        } else {
            if (chunks_per_head == 1u) {
                if (tid == 0u) shared.rec.finished_chunks = 1u;
            } else if (tid == 0u) {
                const unsigned done = __hip_atomic_fetch_add(
                    head_done + h, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT) + 1u;
                if (done == chunks_per_head)
                    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
                shared.rec.finished_chunks = done;
            }
            llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();

            if (shared.rec.finished_chunks == chunks_per_head) {
                authored_q8 = true;
                const unsigned head_off = h * 128u;
                float val = 0.0f;
                if (tid < 128u) {
                    val = native_global_weight_read<float>(full.attn_output + head_off + tid);
                    float sq = llaminar2::device_fp32_contract::multiply(val, val);
#pragma unroll
                    for (int off = 32; off > 0; off >>= 1)
                        sq = llaminar2::device_fp32_contract::add(sq, __shfl_xor(sq, off));
                    if (lane == 0u) shared.rec.scalars[tid >> 6] = sq;
                }
                llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
                if (tid < 128u) {
                    const float total = shared.rec.scalars[0] + shared.rec.scalars[1];
                    const float inv_rms = rsqrtf(
                        llaminar2::device_fp32_contract::add(total * (1.0f / 128.0f), full.ssm_norm_eps));
                    const float norm_val = (val * inv_rms) * shared.rec.gamma_eff[tid];
                    const float out_val = norm_val * shared.rec.gate_act[tid];
                    full.attn_output[head_off + tid] = out_val;

                    float maximum = fabsf(out_val);
#pragma unroll
                    for (int shift = 16; shift > 0; shift >>= 1)
                        maximum = fmaxf(maximum, __shfl_down(maximum, shift, 32));
                    maximum = __shfl(maximum, 0, 32);
                    const float scale = llaminar2::rocm::decode_equivalent::q8Scale(maximum);
                    const float inverse = 1.0f / scale;
                    const int q = llaminar2::rocm::decode_equivalent::quantizeQ8(out_val, inverse);
                    const unsigned sub = tid & 31u;
                    const unsigned blk = tid >> 5;
                    const int base_sub = static_cast<int>(sub & ~3u);
                    std::uint32_t packed = static_cast<std::uint8_t>(q);
                    packed |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(__shfl(q, base_sub + 1, 32))) << 8;
                    packed |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(__shfl(q, base_sub + 2, 32))) << 16;
                    packed |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(__shfl(q, base_sub + 3, 32))) << 24;
                    int sum_a = q;
#pragma unroll
                    for (int shift = 16; shift > 0; shift >>= 1)
                        sum_a += __shfl_down(sum_a, shift, 32);
                    auto& dst = gdn_out_q8_global[h * 4u + blk];
                    if ((sub & 3u) == 0u) dst.qs[sub >> 2] = __builtin_bit_cast(std::int32_t, packed);
                    if (sub == 0u) {
                        dst.scale = scale;
                        dst.sum_a = sum_a;
                    }
                }
                if (!single_chunk_cta)
                    __syncthreads();
            }
        }
        // Defer 768 KB recurrence_state writeback past Barrier B and ssm_out when LDS fits both,
        // eliminating HBM2 write-port contention during Barrier B and ssm_out!
        if (defer_past_ssm) {
            deferred_out = {h, vi_begin, chunk_threads, state_lds_off, true};
        } else if (defer_state_lds) {
            const DeferredGDNStateFlush immediate_st{h, vi_begin, chunk_threads, state_lds_off, true};
            flushDeferredGDNStateRange(immediate_st, dynamic_storage, full.recurrence_state, tid, NT);
        }
    };

    if constexpr (CompactPath) {
        const unsigned chunk_id = __builtin_amdgcn_readfirstlane(blockIdx.x);
        if (chunk_id < total_chunks) run_chunk(chunk_id);
    } else {
#pragma unroll 1
        for (unsigned chunk_id = __builtin_amdgcn_readfirstlane(blockIdx.x);
             chunk_id < total_chunks; chunk_id += __builtin_amdgcn_readfirstlane(gridDim.x)) {
            run_chunk(chunk_id);
        }
    }
    return authored_q8;
}

struct PreAttnIQTablesLds {
    const std::uint32_t* iq3s;
    const std::uint32_t* iq3xxs;
    const std::uint64_t* iq2s;
    const std::uint64_t* iq2xs;
    const std::uint64_t* iq2xxs;
    const std::uint64_t* iq1s;
    const std::uint8_t* active_payload;
    const void* active_scales;
    const void* active_mins;
    const void* active_emins;
    float* active_output;
    unsigned active_n;
    unsigned active_cb;
    unsigned active_metadata_layout;
    unsigned active_is_qkv;
    const float* conv_weight;
    const float* conv_bias;
    float* conv_state;
    float* gdn_recurrence_in;
};

/** @brief Exact all-codebook K32 block dot contribution for general ROCm GDN projections. */
template<std::uint8_t CB>
__device__ __forceinline__ float generalGDNBlockContribution(
    const PreAttnIQTablesLds* iq_tables_lds,
    unsigned blk,
    unsigned col,
    unsigned n_cols,
    const PreAttnQ8Block48 __attribute__((opencl_local))* act)
{
    llaminar2::NativeEmbeddingIQTables single_iq{};
    if constexpr (CB == 11u) single_iq.iq3s = llaminar2::rocm::full_hc_native::prefixWaveUniform(iq_tables_lds->iq3s);
    else if constexpr (CB == 12u) single_iq.iq3xxs = llaminar2::rocm::full_hc_native::prefixWaveUniform(iq_tables_lds->iq3xxs);
    else if constexpr (CB == 13u) single_iq.iq2s = llaminar2::rocm::full_hc_native::prefixWaveUniform(iq_tables_lds->iq2s);
    else if constexpr (CB == 14u) single_iq.iq2xs = llaminar2::rocm::full_hc_native::prefixWaveUniform(iq_tables_lds->iq2xs);
    else if constexpr (CB == 15u) single_iq.iq2xxs = llaminar2::rocm::full_hc_native::prefixWaveUniform(iq_tables_lds->iq2xxs);
    else if constexpr (CB == 16u || CB == 17u) single_iq.iq1s = llaminar2::rocm::full_hc_native::prefixWaveUniform(iq_tables_lds->iq1s);
    llaminar2::rocm_q8_residual::NativeDecoder decoder(single_iq);
    using Traits = llaminar2::rocm_q8_residual::NativeDecoder::CodebookTraits<CB>;
    constexpr unsigned bytes = static_cast<unsigned>(Traits::payload_bytes);
    const std::size_t linear = static_cast<std::size_t>(blk) * n_cols + col;
    using RawLdsInt4 = int __attribute__((ext_vector_type(4)));
    const auto* a128 = reinterpret_cast<const RawLdsInt4 __attribute__((opencl_local))*>(act->qs);
    constexpr std::int32_t ones = 0x01010101;

    // Fast low-register direct path for 32-byte raw int8 Q8_0 avoids materializing both pay_buf[32] and w[8].
    if constexpr (CB == 19u) {
        const std::uint8_t* pay_src = llaminar2::rocm::full_hc_native::prefixWaveUniform(iq_tables_lds->active_payload) + linear * 32u;
        std::int32_t dot = 0;
        {
            const int4 w0 = native_global_weight_read<int4>(pay_src);
            const RawLdsInt4 a0 = a128[0];
            dot = llaminar2::rocm_integer_contract::signedDot4(a0[0], w0.x, dot);
            dot = llaminar2::rocm_integer_contract::signedDot4(a0[1], w0.y, dot);
            dot = llaminar2::rocm_integer_contract::signedDot4(a0[2], w0.z, dot);
            dot = llaminar2::rocm_integer_contract::signedDot4(a0[3], w0.w, dot);
        }
        {
            const int4 w1 = native_global_weight_read<int4>(pay_src + 16u);
            const RawLdsInt4 a1 = a128[1];
            dot = llaminar2::rocm_integer_contract::signedDot4(a1[0], w1.x, dot);
            dot = llaminar2::rocm_integer_contract::signedDot4(a1[1], w1.y, dot);
            dot = llaminar2::rocm_integer_contract::signedDot4(a1[2], w1.z, dot);
            dot = llaminar2::rocm_integer_contract::signedDot4(a1[3], w1.w, dot);
        }
        const std::uint16_t primary = native_global_weight_read<std::uint16_t>(
            llaminar2::rocm::full_hc_native::prefixWaveUniform(static_cast<const std::uint16_t*>(iq_tables_lds->active_scales)) + linear);
        return decoder.template native_quantised_block_contribution_from_reduced_terms_rn<CB>(
            dot, 0, act->scale, primary, 0u, 0u, 0, 0, 0, 0u, 0, 0, 0, 0);
    }

    std::int32_t w[8];
    const std::uint8_t* pay_src = llaminar2::rocm::full_hc_native::prefixWaveUniform(iq_tables_lds->active_payload) + linear * bytes;
    decoder.template decode_groups_vec<CB>(pay_src, w);
    const auto meta_planes = llaminar2::rocm_native_metadata::planesFromLayout(
        llaminar2::rocm::full_hc_native::prefixWaveUniform(iq_tables_lds->active_scales),
        llaminar2::rocm::full_hc_native::prefixWaveUniform(iq_tables_lds->active_mins),
        llaminar2::rocm::full_hc_native::prefixWaveUniform(iq_tables_lds->active_emins),
        static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(iq_tables_lds->active_metadata_layout)));
    const auto meta = llaminar2::rocm_native_metadata::blockMetadata<CB>(meta_planes, blk, col, n_cols);
    const std::uint16_t iq1m_qh = Traits::is_iq1_m
        ? static_cast<std::uint16_t>(
              static_cast<std::uint16_t>(native_global_weight_read<std::uint8_t>(pay_src + 4u)) |
              (static_cast<std::uint16_t>(native_global_weight_read<std::uint8_t>(pay_src + 5u)) << 8u))
        : 0u;
    if constexpr (Traits::is_dual_scale) {
        std::int32_t dot_lo = 0, dot_hi = 0;
        std::int32_t sg0 = 0, sg1 = 0, sg2 = 0, sg3 = 0;
        std::int32_t sum_lo = 0, sum_hi = 0;
        {
            const RawLdsInt4 a0 = a128[0];
            dot_lo = llaminar2::rocm_integer_contract::signedDot4(a0[0], w[0], dot_lo);
            dot_lo = llaminar2::rocm_integer_contract::signedDot4(a0[1], w[1], dot_lo);
            dot_lo = llaminar2::rocm_integer_contract::signedDot4(a0[2], w[2], dot_lo);
            dot_lo = llaminar2::rocm_integer_contract::signedDot4(a0[3], w[3], dot_lo);
            if constexpr (Traits::is_iq1_m) {
                sg0 = llaminar2::rocm_integer_contract::signedDot4(a0[1], ones,
                    llaminar2::rocm_integer_contract::signedDot4(a0[0], ones, 0));
                sg1 = llaminar2::rocm_integer_contract::signedDot4(a0[3], ones,
                    llaminar2::rocm_integer_contract::signedDot4(a0[2], ones, 0));
                sum_lo = sg0 + sg1;
            } else if constexpr (Traits::is_dual_scale_asym || Traits::is_asymmetric) {
                sum_lo = llaminar2::rocm_integer_contract::signedDot4(a0[0], ones, sum_lo);
                sum_lo = llaminar2::rocm_integer_contract::signedDot4(a0[1], ones, sum_lo);
                sum_lo = llaminar2::rocm_integer_contract::signedDot4(a0[2], ones, sum_lo);
                sum_lo = llaminar2::rocm_integer_contract::signedDot4(a0[3], ones, sum_lo);
            }
        }
        {
            const RawLdsInt4 a1 = a128[1];
            dot_hi = llaminar2::rocm_integer_contract::signedDot4(a1[0], w[4], dot_hi);
            dot_hi = llaminar2::rocm_integer_contract::signedDot4(a1[1], w[5], dot_hi);
            dot_hi = llaminar2::rocm_integer_contract::signedDot4(a1[2], w[6], dot_hi);
            dot_hi = llaminar2::rocm_integer_contract::signedDot4(a1[3], w[7], dot_hi);
            if constexpr (Traits::is_iq1_m) {
                sg2 = llaminar2::rocm_integer_contract::signedDot4(a1[1], ones,
                    llaminar2::rocm_integer_contract::signedDot4(a1[0], ones, 0));
                sg3 = llaminar2::rocm_integer_contract::signedDot4(a1[3], ones,
                    llaminar2::rocm_integer_contract::signedDot4(a1[2], ones, 0));
                sum_hi = sg2 + sg3;
            } else if constexpr (Traits::is_dual_scale_asym || Traits::is_asymmetric) {
                sum_hi = llaminar2::rocm_integer_contract::signedDot4(a1[0], ones, sum_hi);
                sum_hi = llaminar2::rocm_integer_contract::signedDot4(a1[1], ones, sum_hi);
                sum_hi = llaminar2::rocm_integer_contract::signedDot4(a1[2], ones, sum_hi);
                sum_hi = llaminar2::rocm_integer_contract::signedDot4(a1[3], ones, sum_hi);
            }
        }
        return decoder.template native_quantised_block_contribution_from_reduced_terms_rn<CB>(
            dot_lo, dot_hi, act->scale, meta.primary, meta.secondary, meta.emin,
            sum_lo + sum_hi, sum_lo, sum_hi, iq1m_qh, sg0, sg1, sg2, sg3);
    } else {
        std::int32_t dot = 0, sum_a = 0;
        {
            const RawLdsInt4 a0 = a128[0];
            dot = llaminar2::rocm_integer_contract::signedDot4(a0[0], w[0], dot);
            dot = llaminar2::rocm_integer_contract::signedDot4(a0[1], w[1], dot);
            dot = llaminar2::rocm_integer_contract::signedDot4(a0[2], w[2], dot);
            dot = llaminar2::rocm_integer_contract::signedDot4(a0[3], w[3], dot);
            if constexpr (Traits::is_asymmetric) {
                sum_a = llaminar2::rocm_integer_contract::signedDot4(a0[0], ones, sum_a);
                sum_a = llaminar2::rocm_integer_contract::signedDot4(a0[1], ones, sum_a);
                sum_a = llaminar2::rocm_integer_contract::signedDot4(a0[2], ones, sum_a);
                sum_a = llaminar2::rocm_integer_contract::signedDot4(a0[3], ones, sum_a);
            }
        }
        {
            const RawLdsInt4 a1 = a128[1];
            dot = llaminar2::rocm_integer_contract::signedDot4(a1[0], w[4], dot);
            dot = llaminar2::rocm_integer_contract::signedDot4(a1[1], w[5], dot);
            dot = llaminar2::rocm_integer_contract::signedDot4(a1[2], w[6], dot);
            dot = llaminar2::rocm_integer_contract::signedDot4(a1[3], w[7], dot);
            if constexpr (Traits::is_asymmetric) {
                sum_a = llaminar2::rocm_integer_contract::signedDot4(a1[0], ones, sum_a);
                sum_a = llaminar2::rocm_integer_contract::signedDot4(a1[1], ones, sum_a);
                sum_a = llaminar2::rocm_integer_contract::signedDot4(a1[2], ones, sum_a);
                sum_a = llaminar2::rocm_integer_contract::signedDot4(a1[3], ones, sum_a);
            }
        }
        return decoder.template native_quantised_block_contribution_from_reduced_terms_rn<CB>(
            dot, 0, act->scale, meta.primary, meta.secondary, 0u, sum_a, 0, 0, 0u, 0, 0, 0, 0);
    }
}

/** @brief Per-codebook flat-task loop over (blocks * cols) so LICM only hoists one codebook's constants (0 spills). */
template<std::uint8_t CB>
__device__ __forceinline__ void generalGDNFlatLoop(
    const PreAttnIQTablesLds* iq_tables_lds,
    const PreAttnQ8Block48 __attribute__((opencl_local))* act_lds,
    float __attribute__((opencl_local))* terms_lds,
    unsigned cb_col, unsigned cols, unsigned total_tasks, unsigned n_cols)
{
    const auto col_div = llaminar2::rocm::full_hc_native::PrefixFastDiv32::make(cols);
    const unsigned tid = threadIdx.x;
    if constexpr (CB == 8u) {
        using RawLdsInt4 = int __attribute__((ext_vector_type(4)));
        const std::uint8_t* pay_base = llaminar2::rocm::full_hc_native::prefixWaveUniform(iq_tables_lds->active_payload);
        const auto meta_planes = llaminar2::rocm_native_metadata::planesFromLayout(
            llaminar2::rocm::full_hc_native::prefixWaveUniform(iq_tables_lds->active_scales),
            llaminar2::rocm::full_hc_native::prefixWaveUniform(iq_tables_lds->active_mins),
            nullptr,
            static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(iq_tables_lds->active_metadata_layout)));
        llaminar2::NativeEmbeddingIQTables empty_iq{};
        llaminar2::rocm_q8_residual::NativeDecoder decoder(empty_iq);
        auto loadQ6K = [&](unsigned t, uint2& ql01, uint2& ql23, uint2& qh01,
                           std::uint16_t& primary, std::uint16_t& secondary, unsigned& blk_out) {
            unsigned blk = 0u, lc = 0u;
            col_div.divmod(t, blk, lc);
            blk_out = blk;
            const unsigned col = cb_col + lc;
            const std::size_t elem = static_cast<std::size_t>(blk) * n_cols + col;
            const std::uint8_t* src = pay_base + elem * 24u;
            ql01 = native_global_weight_read<uint2>(src);
            ql23 = native_global_weight_read<uint2>(src + 8u);
            qh01 = native_global_weight_read<uint2>(src + 16u);
            const auto meta = llaminar2::rocm_native_metadata::blockMetadata<8u>(meta_planes, blk, col, n_cols);
            primary = meta.primary;
            secondary = meta.secondary;
        };
        auto consumeQ6K = [&](unsigned t, unsigned blk, uint2 ql01, uint2 ql23, uint2 qh01,
                              std::uint16_t primary, std::uint16_t secondary) {
            const auto* a128 = reinterpret_cast<const RawLdsInt4 __attribute__((opencl_local))*>(act_lds[blk].qs);
            const RawLdsInt4 a0 = a128[0];
            const RawLdsInt4 a1 = a128[1];
            const std::uint32_t raws[4]{ql01.x, ql01.y, ql23.x, ql23.y};
            const std::uint32_t qh_lo = qh01.x;
            const std::uint32_t qh_hi = qh01.y;
            std::int32_t dot_lo = 0, dot_hi = 0;
#pragma unroll
            for (unsigned g = 0u; g < 4u; ++g) {
                const std::uint32_t raw = raws[g];
                const std::uint32_t qhl = (qh_lo >> (g * 8u)) & 0xFFu;
                const std::uint32_t qhh = (qh_hi >> (g * 8u)) & 0xFFu;
                const std::uint32_t lo_u = (raw & 0x0F0F0F0Fu) |
                    ((qhl & 0x03u) << 4) | ((qhl & 0x0Cu) << 10) | ((qhl & 0x30u) << 16) | ((qhl & 0xC0u) << 22);
                const std::uint32_t hi_u = ((raw >> 4) & 0x0F0F0F0Fu) |
                    ((qhh & 0x03u) << 4) | ((qhh & 0x0Cu) << 10) | ((qhh & 0x30u) << 16) | ((qhh & 0xC0u) << 22);
                const std::int32_t w_lo = static_cast<std::int32_t>((lo_u + 0x60606060u) ^ 0x80808080u);
                const std::int32_t w_hi = static_cast<std::int32_t>((hi_u + 0x60606060u) ^ 0x80808080u);
                dot_lo = llaminar2::rocm_integer_contract::signedDot4(a0[g], w_lo, dot_lo);
                dot_hi = llaminar2::rocm_integer_contract::signedDot4(a1[g], w_hi, dot_hi);
            }
            terms_lds[t] = decoder.template native_quantised_block_contribution_from_reduced_terms_rn<8u>(
                dot_lo, dot_hi, act_lds[blk].scale, primary, secondary, 0u, 0, 0, 0, 0u, 0, 0, 0, 0);
        };
        if (tid < total_tasks) {
            uint2 cur_ql01{}, cur_ql23{}, cur_qh01{}, nxt_ql01{}, nxt_ql23{}, nxt_qh01{};
            std::uint16_t cur_p = 0u, cur_s = 0u, nxt_p = 0u, nxt_s = 0u;
            unsigned blk_cur = 0u, blk_nxt = 0u;
            loadQ6K(tid, cur_ql01, cur_ql23, cur_qh01, cur_p, cur_s, blk_cur);
            unsigned t = tid;
#pragma unroll 1
            for (; t + NT < total_tasks; t += NT) {
                loadQ6K(t + NT, nxt_ql01, nxt_ql23, nxt_qh01, nxt_p, nxt_s, blk_nxt);
                consumeQ6K(t, blk_cur, cur_ql01, cur_ql23, cur_qh01, cur_p, cur_s);
                cur_ql01 = nxt_ql01; cur_ql23 = nxt_ql23; cur_qh01 = nxt_qh01;
                cur_p = nxt_p; cur_s = nxt_s; blk_cur = blk_nxt;
            }
            consumeQ6K(t, blk_cur, cur_ql01, cur_ql23, cur_qh01, cur_p, cur_s);
        }
        return;
    }
#pragma unroll 1
    for (unsigned t = tid; t < total_tasks; t += NT) {
        unsigned blk = 0u, lc = 0u;
        col_div.divmod(t, blk, lc);
        terms_lds[t] = generalGDNBlockContribution<CB>(iq_tables_lds, blk, cb_col + lc, n_cols, act_lds + blk);
    }
}

/**
 * @brief Runtime-dispatched all-19-codebook 1-wave flat-task projection over contiguous [c_begin, c_end).
 *
 * Eliminates 64-col tile quantization / 2-wave stalls across ALL 19 codebooks (including Q2_0 & IQ*)
 * while preserving exact 0-ULP 16-partition fold and concurrent Alpha/Beta execution.
 */
template<bool InlineConv = false, bool CompactPath = false>
__device__ __forceinline__ void completeGeneralProjectionFlat(
    const PreAttnIQTablesLds* iq_tables_lds, unsigned c_begin, unsigned c_end,
    const PreAttnQ8Block48* activated, unsigned width, float* lds_buf, unsigned lds_floats)
{
    namespace numeric = llaminar2::device_fp32_contract;
    if (c_begin >= c_end) return;
    const unsigned tid = threadIdx.x;
    const unsigned blocks = __builtin_amdgcn_readfirstlane(width >> 5);
    constexpr unsigned parts = 16u;
    const unsigned step = __builtin_amdgcn_readfirstlane((blocks + parts - 1u) / parts);
    const unsigned n_cols = __builtin_amdgcn_readfirstlane(iq_tables_lds->active_n);
    const std::uint8_t cb_id = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(iq_tables_lds->active_cb));
    const auto* act_lds = (const PreAttnQ8Block48 __attribute__((opencl_local))*)(
        (const unsigned char __attribute__((opencl_local))*)activated);
    auto* terms_lds = (float __attribute__((opencl_local))*)(
        (unsigned char __attribute__((opencl_local))*)lds_buf);

    const unsigned total_c = c_end - c_begin;
    const unsigned lds_col_cap = (lds_floats >= blocks + parts)
        ? (lds_floats / (blocks + parts))
        : max(1u, lds_floats / blocks);
    const unsigned chunks = (total_c + lds_col_cap - 1u) / lds_col_cap;
    const unsigned max_chunk_cols = (total_c + chunks - 1u) / chunks;
#pragma unroll 1
    for (unsigned cb = c_begin; cb < c_end; cb += max_chunk_cols) {
        const unsigned cols = min(max_chunk_cols, c_end - cb);
        const unsigned total_tasks = blocks * cols;
        switch (cb_id) {
        case 0u:  generalGDNFlatLoop<0u>(iq_tables_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols); break;
        case 4u:  generalGDNFlatLoop<4u>(iq_tables_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols); break;
        case 5u:  generalGDNFlatLoop<5u>(iq_tables_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols); break;
        case 6u:  generalGDNFlatLoop<6u>(iq_tables_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols); break;
        case 7u:  generalGDNFlatLoop<7u>(iq_tables_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols); break;
        case 8u:  generalGDNFlatLoop<8u>(iq_tables_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols); break;
        case 9u:  generalGDNFlatLoop<9u>(iq_tables_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols); break;
        case 10u: generalGDNFlatLoop<10u>(iq_tables_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols); break;
        case 11u: generalGDNFlatLoop<11u>(iq_tables_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols); break;
        case 12u: generalGDNFlatLoop<12u>(iq_tables_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols); break;
        case 13u: generalGDNFlatLoop<13u>(iq_tables_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols); break;
        case 14u: generalGDNFlatLoop<14u>(iq_tables_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols); break;
        case 15u: generalGDNFlatLoop<15u>(iq_tables_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols); break;
        case 16u: generalGDNFlatLoop<16u>(iq_tables_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols); break;
        case 17u: generalGDNFlatLoop<17u>(iq_tables_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols); break;
        case 19u: generalGDNFlatLoop<19u>(iq_tables_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols); break;
        case llaminar2::kNativeQuantisedIQ4XSSourceScaleCodebook:
            generalGDNFlatLoop<llaminar2::kNativeQuantisedIQ4XSSourceScaleCodebook>(
                iq_tables_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols);
            break;
        case llaminar2::kNativeQuantisedMXFP4Codebook:
            generalGDNFlatLoop<llaminar2::kNativeQuantisedMXFP4Codebook>(
                iq_tables_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols);
            break;
        case llaminar2::kNativeQuantisedQ2_0Codebook:
            generalGDNFlatLoop<llaminar2::kNativeQuantisedQ2_0Codebook>(
                iq_tables_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols);
            break;
        default: __builtin_trap();
        }

        llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
        const auto col_div = llaminar2::rocm::full_hc_native::PrefixFastDiv32::make(cols);
        const unsigned part_tasks = parts * cols;
        const bool parallel_fold = CompactPath ? true : ((blocks * cols + part_tasks) <= lds_floats);
        if constexpr (CompactPath) {
            if (__builtin_expect((blocks * cols + part_tasks) > lds_floats, 0)) __builtin_trap();
        }
        float final_total = 0.0f;
        if (parallel_fold) {
            auto* parts_lds = terms_lds + blocks * cols;
            for (unsigned pt = tid; pt < part_tasks; pt += NT) {
                unsigned p = 0u, lc = 0u;
                col_div.divmod(pt, p, lc);
                const unsigned bf = p * step;
                const unsigned bl = (bf + step < blocks) ? (bf + step) : blocks;
                float part_acc = 0.0f;
                unsigned b = bf;
#pragma unroll 1
                for (; b + 4u <= bl; b += 4u) {
                    float f0 = terms_lds[(b + 0u) * cols + lc];
                    float f1 = terms_lds[(b + 1u) * cols + lc];
                    float f2 = terms_lds[(b + 2u) * cols + lc];
                    float f3 = terms_lds[(b + 3u) * cols + lc];
#if defined(__HIP_DEVICE_COMPILE__)
                    asm volatile("" : "+v"(f0), "+v"(f1), "+v"(f2), "+v"(f3));
#endif
                    part_acc = numeric::add(part_acc, f0);
                    part_acc = numeric::add(part_acc, f1);
                    part_acc = numeric::add(part_acc, f2);
                    part_acc = numeric::add(part_acc, f3);
                }
                for (; b < bl; ++b)
                    part_acc = numeric::add(part_acc, terms_lds[b * cols + lc]);
                parts_lds[pt] = part_acc;
            }
            llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
            if (tid < cols) {
                unsigned p = 0u;
#pragma unroll 1
                for (; p + 4u <= parts; p += 4u) {
                    float v0 = parts_lds[(p + 0u) * cols + tid];
                    float v1 = parts_lds[(p + 1u) * cols + tid];
                    float v2 = parts_lds[(p + 2u) * cols + tid];
                    float v3 = parts_lds[(p + 3u) * cols + tid];
#if defined(__HIP_DEVICE_COMPILE__)
                    asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
#endif
                    final_total = numeric::add(final_total, v0);
                    final_total = numeric::add(final_total, v1);
                    final_total = numeric::add(final_total, v2);
                    final_total = numeric::add(final_total, v3);
                }
                for (; p < parts; ++p)
                    final_total = numeric::add(final_total, parts_lds[p * cols + tid]);
            }
        } else if constexpr (!CompactPath) {
            if (tid < cols) {
#pragma unroll 1
                for (unsigned p = 0u; p < parts; ++p) {
                    const unsigned bf = p * step;
                    const unsigned bl = (bf + step < blocks) ? (bf + step) : blocks;
                    float part_acc = 0.0f;
                    for (unsigned b = bf; b < bl; ++b)
                        part_acc = numeric::add(part_acc, terms_lds[b * cols + tid]);
                    final_total = numeric::add(final_total, part_acc);
                }
            }
        }
        if (tid < cols) {
            const unsigned column = cb + tid;
            iq_tables_lds->active_output[column] = final_total;
            if constexpr (InlineConv) if (iq_tables_lds->active_is_qkv != 0u) {
                const float* conv_weight = iq_tables_lds->conv_weight;
                const float* conv_bias = iq_tables_lds->conv_bias;
                float* conv_state = iq_tables_lds->conv_state;
                float* gdn_recurrence_in = iq_tables_lds->gdn_recurrence_in;
                const std::size_t s_base = static_cast<std::size_t>(column) * 3u;
                const std::size_t w_base = static_cast<std::size_t>(column) * 4u;
                float sum = 0.0f;
                sum += conv_state[s_base + 0u] * conv_weight[w_base + 0u];
                const float c1 = conv_state[s_base + 1u];
                sum += c1 * conv_weight[w_base + 1u];
                conv_state[s_base + 0u] = c1;
                const float c2 = conv_state[s_base + 2u];
                sum += c2 * conv_weight[w_base + 2u];
                conv_state[s_base + 1u] = c2;
                sum += final_total * conv_weight[w_base + 3u];
                conv_state[s_base + 2u] = final_total;
                if (conv_bias) sum += conv_bias[column];
                gdn_recurrence_in[column] = sum / (1.0f + expf(-sum));
            }
        }
        if (cb + max_chunk_cols < c_end)
            llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
    }
}

using GDNCodebookMode = llaminar2::rocm::pre_attention_probe::GDNCodebookMode;

/** @brief General CU-count resident POST/HC prefix and proven local Q8/Q6_K/Q5_K/All19 + FP16 GDN megakernel. */
template<bool FusedHalf, bool FullGDN = false,
         GDNCodebookMode Mode = GDNCodebookMode::AllQ8, bool CompactPath = false>
__global__ __launch_bounds__(NT, 1) void preAttentionKernel(
    llaminar2::rocm::FullNativeHCFFNPrefixArgs prefix,
    unsigned prefix_bytes,
    ProbeProjection qkv,
    ProbeProjection z,
    HalfPointers half,
    FullGDNChain full,
    llaminar2::NativeEmbeddingIQTables iq_tables)
{
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__GFX9__)
    constexpr bool kIsGeneral = (Mode == GDNCodebookMode::GeneralAll19);
    constexpr bool kMixedQkvQ5Z6 = (Mode == GDNCodebookMode::Q5K_Q6K_Q8Out || Mode == GDNCodebookMode::Q5K_Q6K_Q5K);
    constexpr bool kMixedQkvQ8Z6 = (Mode == GDNCodebookMode::Q8_Q6K_Q8Out);
    constexpr bool kQkvIsQ8 = (Mode == GDNCodebookMode::AllQ8 || Mode == GDNCodebookMode::Q8_Q6K);
    constexpr bool kQkvIsQ6K = (Mode == GDNCodebookMode::Q6K_Q8Out || Mode == GDNCodebookMode::Q6K_Q6K ||
                                Mode == GDNCodebookMode::Q6K_Q5K);
    constexpr bool kQkvIsQ5K = (Mode == GDNCodebookMode::Q5K_Q8Out || Mode == GDNCodebookMode::Q5K_Q5K);
    constexpr bool kOutIsQ8 = (Mode == GDNCodebookMode::AllQ8 || Mode == GDNCodebookMode::Q6K_Q8Out ||
                               Mode == GDNCodebookMode::Q5K_Q8Out || Mode == GDNCodebookMode::Q5K_Q6K_Q8Out ||
                               Mode == GDNCodebookMode::Q8_Q6K_Q8Out);
    constexpr bool kOutIsQ6K = (Mode == GDNCodebookMode::Q6K_Q6K || Mode == GDNCodebookMode::Q8_Q6K);
    constexpr bool kOutIsQ5K = (Mode == GDNCodebookMode::Q5K_Q5K || Mode == GDNCodebookMode::Q6K_Q5K ||
                                Mode == GDNCodebookMode::Q5K_Q6K_Q5K);
    __shared__ PreAttentionShared shared;
    __shared__ PreAttnIQTablesLds shared_iq;
    extern __shared__ __align__(16) unsigned char dynamic_storage[];
    if constexpr (kIsGeneral) {
        if (threadIdx.x == 0u) {
            shared_iq.iq3s = iq_tables.iq3s;
            shared_iq.iq3xxs = iq_tables.iq3xxs;
            shared_iq.iq2s = iq_tables.iq2s;
            shared_iq.iq2xs = iq_tables.iq2xs;
            shared_iq.iq2xxs = iq_tables.iq2xxs;
            shared_iq.iq1s = iq_tables.iq1s;
            if constexpr (FullGDN) {
                shared_iq.conv_weight = full.conv_weight;
                shared_iq.conv_bias = full.conv_bias;
                shared_iq.conv_state = full.conv_state;
                shared_iq.gdn_recurrence_in = full.gdn_recurrence_in;
            }
        }
    }
    ScalarResidentGridBarrierFor<llaminar2::FullNativeHCFFNBarrierLayout::prefix_phases> grid{
        prefix.barrier_state};
    llaminar2::rocm::fullNativeHCFFNPrefix<decltype(grid), true, true, CompactPath>(
        prefix, grid, shared.hc, dynamic_storage, prefix_bytes);

    ScalarResidentGridBarrierFor<2> gdn_grid{
        prefix.barrier_state + llaminar2::FullNativeHCFFNBarrierLayout::suffix_word_offset};

    const bool live = llaminar2::rocm::router_native::runtime_decode_row_active(
        prefix.hc.norm.extent.liveRows);
    if (!live) {
        if constexpr (FullGDN) {
            gdn_grid.sync();
            gdn_grid.sync();
        }
        return;
    }

    if constexpr (FullGDN) {
        auto* head_done = reinterpret_cast<std::uint32_t*>(
            reinterpret_cast<unsigned char*>(prefix.barrier_state) + kFullGDNDoneOffset);
        if (blockIdx.x == 0u && threadIdx.x < static_cast<unsigned>(full.n_v_heads))
            head_done[threadIdx.x] = 0u;
    }

    {
        const float* mixed = prefix.hc.mixed;
        float* tile_lds = reinterpret_cast<float*>(dynamic_storage);
        const unsigned n_qkv = static_cast<unsigned>(qkv.weights.n);
        const unsigned n_z = static_cast<unsigned>(z.weights.n);
        const unsigned total_cols = n_qkv + n_z;
        // Non-straddling CTA partition across QKV, Z, and (when FusedHalf) 1 dedicated Alpha/Beta CTA.
        // 24 FP16 rows (~120 KB) complete in ~3 us on 1 CTA (well under QKV+Z's ~12 us), freeing +1 CU for QKV+Z!
        const unsigned half_ctas = (FusedHalf && half.heads > 0u && gridDim.x >= 4u) ? 1u : 0u;
        const unsigned proj_ctas = gridDim.x - half_ctas;
        const bool run_half = FusedHalf && ((proj_ctas >= 2u)
            ? (half_ctas > 0u && blockIdx.x >= proj_ctas)
            : (blockIdx.x == 0u));
        const unsigned half_lds_bytes = (FusedHalf && run_half)
            ? (E * (half.is_fp32 ? sizeof(float) : sizeof(std::uint16_t))) : 0u;
        const unsigned terms_lds_floats = (prefix_bytes > half_lds_bytes)
            ? ((prefix_bytes - half_lds_bytes) >> 2) : 0u;
        // Balanced QKV / Z CTA split: on 56 CTAs (55 proj + 1 alpha/beta), proportional split gives
        // 34 QKV + 21 Z with pair-aligned even column boundaries (74..76 QKV, 72..74 Z -> <=12 passes, 0 13th-pass tail!).
        const unsigned qkv_weight = (CompactPath && FullGDN) ? n_qkv : (FullGDN ? (n_qkv + (n_qkv >> 4)) : n_qkv);
        const unsigned total_weight = qkv_weight + n_z;
        const unsigned qkv_ctas = (proj_ctas >= 2u)
            ? max(1u, min(proj_ctas - 1u, (proj_ctas * qkv_weight + (total_weight >> 1)) / total_weight))
            : 0u;
        const unsigned z_ctas = proj_ctas - qkv_ctas;
        unsigned compact_cb = 0u, compact_ce = 0u;
        bool compact_is_qkv = false;
        if constexpr (CompactPath) {
            if (blockIdx.x < proj_ctas) {
                compact_is_qkv = (blockIdx.x < qkv_ctas);
                const unsigned sb = compact_is_qkv ? blockIdx.x : (blockIdx.x - qkv_ctas);
                const unsigned sc = compact_is_qkv ? qkv_ctas : z_ctas;
                const unsigned sn = compact_is_qkv ? n_qkv : n_z;
                const unsigned pair_shift = ((sn & 1u) == 0u) ? 1u : 0u;
                llaminar2::rocm::full_hc_native::prefixPartitionRangeCompact(
                    sb, sn >> pair_shift, sc, compact_cb, compact_ce);
                compact_cb <<= pair_shift;
                compact_ce <<= pair_shift;
            }
        }
        // 1-pass float4 exact 0-ULP K32 quantization (+ half-CTA-only FP16/FP32 mixed cache in LDS).
        static_assert((E % 4) == 0 && (E / 4) <= NT, "1-pass float4 mixed quantization requires E/4 <= NT");
        if (threadIdx.x < static_cast<unsigned>(E / 4)) {
            const float4 mv4 = native_global_weight_read<float4>(mixed + 4u * threadIdx.x);
            if constexpr (FusedHalf) {
                if (run_half) {
                    const unsigned base = 4u * threadIdx.x;
                    if (half.is_fp32) {
                        auto* mixed_fp32_dst = reinterpret_cast<float*>(
                            dynamic_storage + prefix_bytes - half_lds_bytes);
                        mixed_fp32_dst[base + 0u] = mv4.x;
                        mixed_fp32_dst[base + 1u] = mv4.y;
                        mixed_fp32_dst[base + 2u] = mv4.z;
                        mixed_fp32_dst[base + 3u] = mv4.w;
                    } else {
                        auto* mixed_fp16_dst = reinterpret_cast<std::uint16_t*>(
                            dynamic_storage + prefix_bytes - half_lds_bytes);
                        mixed_fp16_dst[base + 0u] = __half_as_ushort(__float2half_rn(mv4.x));
                        mixed_fp16_dst[base + 1u] = __half_as_ushort(__float2half_rn(mv4.y));
                        mixed_fp16_dst[base + 2u] = __half_as_ushort(__float2half_rn(mv4.z));
                        mixed_fp16_dst[base + 3u] = __half_as_ushort(__float2half_rn(mv4.w));
                    }
                }
            }
            if (!run_half || proj_ctas < 2u)
                publishSingleQ8FourLds(mv4, threadIdx.x, shared.activation);
        }
        llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();

        const auto run_proj = [&](bool is_qkv, unsigned cb, unsigned ce) {
            const ProbeProjection& proj = is_qkv ? qkv : z;
            if constexpr (kMixedQkvQ5Z6) {
                if (is_qkv) {
                    completeProjectionFlatQ5K<FullGDN, CompactPath>(
                        proj, cb, ce, shared.activation, E,
                        tile_lds, terms_lds_floats, true,
                        full.conv_weight, full.conv_bias, full.conv_state, full.gdn_recurrence_in);
                } else {
                    completeProjectionFlatQ6K<FullGDN, CompactPath>(
                        proj, cb, ce, shared.activation, E,
                        tile_lds, terms_lds_floats, false,
                        full.conv_weight, full.conv_bias, full.conv_state, full.gdn_recurrence_in);
                }
            } else if constexpr (kMixedQkvQ8Z6) {
                if (is_qkv) {
                    completeProjectionFlatQ8<FullGDN, CompactPath>(
                        proj, cb, ce, shared.activation, E,
                        tile_lds, terms_lds_floats, true,
                        full.conv_weight, full.conv_bias, full.conv_state, full.gdn_recurrence_in);
                } else {
                    completeProjectionFlatQ6K<FullGDN, CompactPath>(
                        proj, cb, ce, shared.activation, E,
                        tile_lds, terms_lds_floats, false,
                        full.conv_weight, full.conv_bias, full.conv_state, full.gdn_recurrence_in);
                }
            } else if constexpr (kQkvIsQ8) {
                completeProjectionFlatQ8<FullGDN, CompactPath>(
                    proj, cb, ce, shared.activation, E,
                    tile_lds, terms_lds_floats, is_qkv,
                    full.conv_weight, full.conv_bias, full.conv_state, full.gdn_recurrence_in);
            } else if constexpr (kQkvIsQ6K) {
                completeProjectionFlatQ6K<FullGDN, CompactPath>(
                    proj, cb, ce, shared.activation, E,
                    tile_lds, terms_lds_floats, is_qkv,
                    full.conv_weight, full.conv_bias, full.conv_state, full.gdn_recurrence_in);
            } else if constexpr (kQkvIsQ5K) {
                completeProjectionFlatQ5K<FullGDN, CompactPath>(
                    proj, cb, ce, shared.activation, E,
                    tile_lds, terms_lds_floats, is_qkv,
                    full.conv_weight, full.conv_bias, full.conv_state, full.gdn_recurrence_in);
            } else {
                if (threadIdx.x == 0u) {
                    shared_iq.active_payload = proj.weights.payload;
                    shared_iq.active_scales = proj.weights.scales;
                    shared_iq.active_mins = proj.weights.mins;
                    shared_iq.active_emins = proj.weights.emins;
                    shared_iq.active_output = proj.output;
                    shared_iq.active_n = static_cast<unsigned>(proj.weights.n);
                    shared_iq.active_cb = static_cast<unsigned>(proj.weights.codebook_id);
                    shared_iq.active_metadata_layout = static_cast<unsigned>(proj.weights.metadata_layout);
                    shared_iq.active_is_qkv = is_qkv ? 1u : 0u;
                }
                llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
                completeGeneralProjectionFlat<FullGDN, CompactPath>(
                    &shared_iq, cb, ce, shared.activation, E, tile_lds, terms_lds_floats);
            }
        };

        if constexpr (CompactPath) {
            if (__builtin_expect(proj_ctas < 2u, 0)) __builtin_trap();
            if (blockIdx.x < proj_ctas && compact_cb < compact_ce)
                run_proj(compact_is_qkv, compact_cb, compact_ce);
        } else {
            const unsigned first_stage = (proj_ctas >= 2u)
                ? ((blockIdx.x < qkv_ctas) ? 0u : ((blockIdx.x < proj_ctas) ? 1u : 2u))
                : 0u;
            const unsigned last_stage = (proj_ctas >= 2u) ? first_stage : 1u;
#pragma unroll 1
            for (unsigned stage = first_stage; stage <= last_stage; ++stage) {
                if (stage == 0u || stage == 1u) {
                    const bool is_qkv = (stage == 0u);
                    unsigned cb = 0u, ce = 0u;
                    if (proj_ctas >= 2u) {
                        const unsigned sb = is_qkv ? blockIdx.x : (blockIdx.x - qkv_ctas);
                        const unsigned sc = is_qkv ? qkv_ctas : z_ctas;
                        const unsigned sn = is_qkv ? n_qkv : n_z;
                        cb = static_cast<unsigned>((std::uint64_t(sb) * sn) / sc);
                        ce = static_cast<unsigned>((std::uint64_t(sb + 1u) * sn) / sc);
                    } else {
                        const unsigned gc_begin = static_cast<unsigned>((std::uint64_t(blockIdx.x) * total_cols) / gridDim.x);
                        const unsigned gc_end = static_cast<unsigned>((std::uint64_t(blockIdx.x + 1u) * total_cols) / gridDim.x);
                        if (is_qkv) {
                            cb = gc_begin;
                            ce = min(gc_end, n_qkv);
                        } else if (gc_end > n_qkv) {
                            cb = (gc_begin > n_qkv) ? (gc_begin - n_qkv) : 0u;
                            ce = gc_end - n_qkv;
                        }
                    }
                    if (cb < ce) {
                        run_proj(is_qkv, cb, ce);
                        if (stage < last_stage) __syncthreads();
                    }
                }
            }
        }

        if constexpr (FusedHalf) {
            if (run_half) {
                const unsigned half_tasks = 2u * half.heads;
                const unsigned h_cta = (proj_ctas >= 2u) ? (blockIdx.x - proj_ctas) : 0u;
                const unsigned h_stride = (proj_ctas >= 2u) ? half_ctas : 1u;
                const unsigned h_begin = (h_cta * half_tasks) / h_stride;
                const unsigned h_end = ((h_cta + 1u) * half_tasks) / h_stride;
                if (half.is_fp32) {
                    const auto* mixed_fp32_lds = reinterpret_cast<const float*>(
                        dynamic_storage + prefix_bytes - half_lds_bytes);
                    const auto* alpha_f = reinterpret_cast<const float*>(half.alpha);
                    const auto* beta_f = reinterpret_cast<const float*>(half.beta);
#pragma unroll 1
                    for (unsigned h = h_begin + (threadIdx.x >> 6); h < h_end; h += NT / 64u) {
                        const bool beta = h >= half.heads;
                        const unsigned row = beta ? (h - half.heads) : h;
                        const auto* matrix = beta ? beta_f : alpha_f;
                        auto* output = beta ? half.raw_beta : half.raw_alpha;
                        completeFloatOutput(mixed_fp32_lds, matrix + static_cast<std::size_t>(row) * E, output + row);
                    }
                } else {
                    const auto* mixed_fp16_lds = reinterpret_cast<const std::uint16_t*>(
                        dynamic_storage + prefix_bytes - half_lds_bytes);
#pragma unroll 1
                    for (unsigned h = h_begin + (threadIdx.x >> 6); h < h_end; h += NT / 64u) {
                        const bool beta = h >= half.heads;
                        const unsigned row = beta ? (h - half.heads) : h;
                        const auto* matrix = beta ? half.beta : half.alpha;
                        auto* output = beta ? half.raw_beta : half.raw_alpha;
                        completeHalfOutput(mixed_fp16_lds, matrix + static_cast<std::size_t>(row) * E, output + row);
                    }
                }
            }
        }
    }

    if constexpr (FullGDN) {
        auto* scratch_bytes = reinterpret_cast<unsigned char*>(prefix.barrier_state);
        auto* gdn_out_q8_global = reinterpret_cast<PreAttnQ8Block48*>(scratch_bytes + kFullGDNQ8Offset);
        auto* head_done = reinterpret_cast<std::uint32_t*>(scratch_bytes + kFullGDNDoneOffset);
        // Barrier A: all QKV+short_conv1d, Z, Alpha, Beta, and head_done resets visible.
        gdn_grid.sync();
        const unsigned value_dim = static_cast<unsigned>(full.n_v_heads) * 128u;
        const unsigned v_blocks = value_dim / 32u;
        const unsigned ssm_n = static_cast<unsigned>(full.ssm_out.weights.n);
        unsigned ssm_c_begin = 0u, ssm_c_end = 0u;
        if constexpr (CompactPath) {
            const unsigned ssm_shift = ((ssm_n & 1u) == 0u) ? 1u : 0u;
            llaminar2::rocm::full_hc_native::prefixPartitionRangeCompact(
                blockIdx.x, ssm_n >> ssm_shift, gridDim.x, ssm_c_begin, ssm_c_end);
            ssm_c_begin <<= ssm_shift;
            ssm_c_end <<= ssm_shift;
        } else {
            ssm_c_begin = static_cast<unsigned>((std::uint64_t(blockIdx.x) * ssm_n) / gridDim.x);
            ssm_c_end = static_cast<unsigned>((std::uint64_t(blockIdx.x + 1u) * ssm_n) / gridDim.x);
        }
        const unsigned min_ssm_lds_bytes = (ssm_c_begin < ssm_c_end)
            ? ((((!kIsGeneral ? v_blocks : (v_blocks + 16u)) * (ssm_c_end - ssm_c_begin) * sizeof(float) + 15u) & ~15u))
            : (prefix_bytes + 1u);
        DeferredGDNStateFlush deferred_state{};
        const bool authored_q8 = executeFullGDNRecurrenceAndNorm<CompactPath>(
            full, z, half, gdn_out_q8_global, head_done, shared, dynamic_storage, prefix_bytes,
            min_ssm_lds_bytes, deferred_state);
        // Barrier B: only wave 0 of the n_v winning CTAs authored gdn_out_q8_global; anchor to prevent jump-threading!
        unsigned auth_u = __builtin_amdgcn_readfirstlane(authored_q8 ? 1u : 0u);
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+s"(auth_u));
#endif
        gdn_grid.syncEx(auth_u != 0u);

        const auto* src_vec4 = reinterpret_cast<const int4*>(gdn_out_q8_global);
        auto* dst_vec4 = reinterpret_cast<int4*>(shared.out_q8);
        const unsigned total_vec4 = v_blocks * (sizeof(PreAttnQ8Block48) / sizeof(int4));
        for (unsigned w = threadIdx.x; w < total_vec4; w += NT)
            dst_vec4[w] = src_vec4[w];
        llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();

        float* ssm_lds = reinterpret_cast<float*>(dynamic_storage);
        const unsigned ssm_lds_floats = (deferred_state.active ? deferred_state.lds_offset_bytes : prefix_bytes) >> 2;
        if constexpr (kOutIsQ8) {
            completeProjectionFlatQ8<false, CompactPath, CompactPath>(
                full.ssm_out, ssm_c_begin, ssm_c_end, shared.out_q8, value_dim,
                ssm_lds, ssm_lds_floats, false, nullptr, nullptr, nullptr, nullptr,
                &deferred_state, dynamic_storage, full.recurrence_state);
        } else if constexpr (kOutIsQ6K) {
            completeProjectionFlatQ6K<false, CompactPath, CompactPath>(
                full.ssm_out, ssm_c_begin, ssm_c_end, shared.out_q8, value_dim,
                ssm_lds, ssm_lds_floats, false, nullptr, nullptr, nullptr, nullptr,
                &deferred_state, dynamic_storage, full.recurrence_state);
        } else if constexpr (kOutIsQ5K) {
            completeProjectionFlatQ5K<false, CompactPath, CompactPath>(
                full.ssm_out, ssm_c_begin, ssm_c_end, shared.out_q8, value_dim,
                ssm_lds, ssm_lds_floats, false, nullptr, nullptr, nullptr, nullptr,
                &deferred_state, dynamic_storage, full.recurrence_state);
        } else {
            const bool ssm_is_q8 = __builtin_amdgcn_readfirstlane(
                full.ssm_out.weights.codebook_id == 19u &&
                !full.ssm_out.weights.mins && !full.ssm_out.weights.emins);
            if (ssm_is_q8) {
                completeProjectionFlatQ8<false, CompactPath, false>(
                    full.ssm_out, ssm_c_begin, ssm_c_end, shared.out_q8, value_dim,
                    ssm_lds, ssm_lds_floats);
            } else {
                if (threadIdx.x == 0u) {
                    shared_iq.active_payload = full.ssm_out.weights.payload;
                    shared_iq.active_scales = full.ssm_out.weights.scales;
                    shared_iq.active_mins = full.ssm_out.weights.mins;
                    shared_iq.active_emins = full.ssm_out.weights.emins;
                    shared_iq.active_output = full.ssm_out.output;
                    shared_iq.active_n = ssm_n;
                    shared_iq.active_cb = static_cast<unsigned>(full.ssm_out.weights.codebook_id);
                    shared_iq.active_metadata_layout = static_cast<unsigned>(full.ssm_out.weights.metadata_layout);
                    shared_iq.active_is_qkv = 0u;
                }
                llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
                completeGeneralProjectionFlat<false, CompactPath>(
                    &shared_iq, ssm_c_begin, ssm_c_end, shared.out_q8, value_dim, ssm_lds, ssm_lds_floats);
            }
        }
        // Fallback flush for non-CompactPath or general ssm_out (CompactPath Q8/Q6K/Q5K always flush inline above!).
        if constexpr (!(CompactPath && (kOutIsQ8 || kOutIsQ6K || kOutIsQ5K))) {
            if (deferred_state.active) {
                flushDeferredGDNStateRange(
                    deferred_state, dynamic_storage, full.recurrence_state, threadIdx.x, NT);
            }
        }
    }
#else
    __builtin_trap();
#endif
}
} // namespace qfn_retained_m1_hc_ffn_device

namespace llaminar2::rocm::pre_attention_probe {
using namespace qfn_retained_m1_hc_ffn_device;
std::size_t scratchBytes() noexcept
{
    return kFullGDNScratchBytes;
}

/** @brief Check whether codebook_id is one of the 19 compiled NativeQuantised decoders. */
static bool supportedNativeCodebook(std::uint8_t cb) noexcept
{
    switch (cb) {
    case 0u: case 4u: case 5u: case 6u: case 7u: case 8u: case 9u: case 10u:
    case 11u: case 12u: case 13u: case 14u: case 15u: case 16u: case 17u: case 19u:
    case llaminar2::kNativeQuantisedIQ4XSSourceScaleCodebook:
    case llaminar2::kNativeQuantisedMXFP4Codebook:
    case llaminar2::kNativeQuantisedQ2_0Codebook:
        return true;
    default:
        return false;
    }
}

/** @brief Check the original native, block-major Q8 descriptor and immutable shape. */
static bool originalQ8(const DeviceNativeQuantisedMatrixDesc& weight,int n,int k) noexcept
{
    return weight.valid()&&weight.n==n&&weight.k==k&&weight.blocks_per_row==unsigned(k/32)&&
        weight.codebook_id==19&&weight.source_identity_present&&weight.source_codebook_id==19&&
        !weight.source_is_superblock&&!weight.mins&&!weight.emins;
}

/** @brief Check the native block-major Q6_K descriptor (codebook 8, scales + secondary mins, no emins). */
static bool originalQ6K(const DeviceNativeQuantisedMatrixDesc& weight, int n, int k) noexcept
{
    return weight.valid() && weight.n == n && weight.k == k &&
        weight.blocks_per_row == unsigned(k / 32) &&
        weight.codebook_id == 8u && weight.source_identity_present &&
        weight.scales && weight.mins && !weight.emins;
}

/** @brief Check the native block-major Q5_K descriptor (codebook 7, scales + secondary mins, no emins). */
static bool originalQ5K(const DeviceNativeQuantisedMatrixDesc& weight, int n, int k) noexcept
{
    return weight.valid() && weight.n == n && weight.k == k &&
        weight.blocks_per_row == unsigned(k / 32) &&
        weight.codebook_id == 7u && weight.source_identity_present &&
        weight.scales && weight.mins && !weight.emins;
}

/** @brief Check any valid NativeQuantised descriptor across all 19 compiled codebooks. */
static bool validNativeMatrix(const DeviceNativeQuantisedMatrixDesc& weight, int n, int k) noexcept
{
    return weight.valid() && weight.n == n && weight.k == k &&
        weight.blocks_per_row == unsigned(k / 32) &&
        weight.source_identity_present && supportedNativeCodebook(weight.codebook_id);
}

/** @brief Select one exact wave64 function from the validated immutable capture policy. */
static const void* selectFunction(
    HalfGDNPolicy policy, bool full_gdn, GDNCodebookMode mode, bool compact) noexcept
{
    if (full_gdn) {
        if (policy != HalfGDNPolicy::RetainedPreparedFP16RNE)
            return nullptr;
        switch (mode) {
#define LLAMINAR_GDN_MODE_CASE(M) \
        case GDNCodebookMode::M: \
            return compact \
                ? reinterpret_cast<const void*>(&preAttentionKernel<true, true, GDNCodebookMode::M, true>) \
                : reinterpret_cast<const void*>(&preAttentionKernel<true, true, GDNCodebookMode::M, false>);
        LLAMINAR_GDN_MODE_CASE(AllQ8)
        LLAMINAR_GDN_MODE_CASE(Q6K_Q8Out)
        LLAMINAR_GDN_MODE_CASE(Q6K_Q6K)
        LLAMINAR_GDN_MODE_CASE(Q8_Q6K)
        LLAMINAR_GDN_MODE_CASE(Q5K_Q8Out)
        LLAMINAR_GDN_MODE_CASE(Q5K_Q5K)
        LLAMINAR_GDN_MODE_CASE(Q6K_Q5K)
        LLAMINAR_GDN_MODE_CASE(Q5K_Q6K_Q8Out)
        LLAMINAR_GDN_MODE_CASE(Q5K_Q6K_Q5K)
        LLAMINAR_GDN_MODE_CASE(Q8_Q6K_Q8Out)
        LLAMINAR_GDN_MODE_CASE(GeneralAll19)
#undef LLAMINAR_GDN_MODE_CASE
        }
        return nullptr;
    }
    if (compact) return nullptr;
    const bool general = (mode != GDNCodebookMode::AllQ8);
    switch(policy) {
    case HalfGDNPolicy::SeparateOriginalSubgroup:
        return general
            ? reinterpret_cast<const void*>(&preAttentionKernel<false, false, GDNCodebookMode::GeneralAll19, false>)
            : reinterpret_cast<const void*>(&preAttentionKernel<false, false, GDNCodebookMode::AllQ8, false>);
    case HalfGDNPolicy::RetainedPreparedFP16RNE:
        return general
            ? reinterpret_cast<const void*>(&preAttentionKernel<true, false, GDNCodebookMode::GeneralAll19, false>)
            : reinterpret_cast<const void*>(&preAttentionKernel<true, false, GDNCodebookMode::AllQ8, false>);
    }
    return nullptr;
}

/** @brief Verify one complete prepared half/FP32 matrix with the original GDN role extent. */
static bool validHalfMatrix(const PreparedHalfMatrix& descriptor, int heads, bool is_fp32) noexcept
{
    const std::size_t elem_size = is_fp32 ? sizeof(float) : sizeof(std::uint16_t);
    return heads > 0 && descriptor.words &&
        reinterpret_cast<std::uintptr_t>(descriptor.words) % elem_size == 0 &&
        descriptor.bytes == std::size_t(heads) * E * elem_size;
}

/** @brief Check exact geometric invariants required by CompactPath specialization. */
static bool qualifiesCompactFullGDN(
    const Invocation& resolved, unsigned grid, std::size_t prefix_bytes) noexcept
{
    if (!resolved.full_gdn.enabled ||
        resolved.half_policy != HalfGDNPolicy::RetainedPreparedFP16RNE ||
        grid <= 4u)
        return false;
    const auto& hc = resolved.prefix.hc;
    const unsigned words = static_cast<unsigned>(prefix_bytes >> 2);
    const unsigned total_parts = static_cast<unsigned>(hc.partitions);
    constexpr unsigned down_blocks = static_cast<unsigned>(K / 32); // 320
    const unsigned down_per = (total_parts == 16u)
        ? (down_blocks >> 4)
        : ((total_parts == 1u) ? down_blocks : (total_parts > 0u ? (down_blocks / total_parts) : 0u));
    const unsigned dn_gdim = grid - 4u;
    const unsigned max_pc_count = (16u * static_cast<unsigned>(LR) + dn_gdim - 1u) / dn_gdim;
    const unsigned max_part_span = (max_pc_count / static_cast<unsigned>(LR)) + 2u;
    const unsigned max_blk_cnt = (max_part_span > 16u ? 16u : max_part_span) * down_per;
    const bool down_ok = (total_parts == 16u) && (hc.down_partials != nullptr) &&
        (down_per * total_parts == down_blocks) &&
        (down_per * max_pc_count <= 2048u) &&
        (max_blk_cnt * 9u + down_per * max_pc_count <= words);
    const unsigned max_up_n = (static_cast<unsigned>(E) + dn_gdim - 1u) / dn_gdim;
    const auto pub_id = hc.publication.rows.captureIdentity();
    const auto up_id = hc.up.rows.captureIdentity();
    const bool unified_m1_rows =
        (hc.norm.extent.rows == 1) &&
        (pub_id.count == hc.norm.extent.liveRows) &&
        (pub_id.count_capacity == 1) && (pub_id.first_physical_row == 0) &&
        (pub_id.physical_rows == 1) && (pub_id.repeats_per_row == 1) &&
        (up_id == pub_id);
    const bool up_ok = unified_m1_rows && (max_up_n <= 256u) && (words >= 84u * max_up_n) && (40u * max_up_n <= 2048u);
    const unsigned n_v = static_cast<unsigned>(resolved.full_gdn.n_v_heads);
    const bool rec_ok = (n_v > 0u) && (grid >= 2u * n_v);
    const unsigned half_ctas = (resolved.half.heads > 0 && grid >= 4u) ? 1u : 0u;
    const bool proj_ok = (grid > half_ctas + 1u) &&
        (words >= static_cast<unsigned>(E / 2) + 96u) &&
        (words >= n_v * 4u + 16u);
    return down_ok && up_ok && rec_ok && proj_ok;
}

hipError_t prepare(const Invocation& invocation,int device,Admission& admission)
{
    Invocation resolved = invocation;
    auto& prefix = resolved.prefix;
    auto& hc = prefix.hc;
    if(!resolved.scratch||resolved.scratch_bytes!=scratchBytes()||
       reinterpret_cast<std::uintptr_t>(resolved.scratch)%16||hc.norm.hidden!=E||
       !hc.norm.gain||!hc.norm.output||!hc.mixed||!hc.raw_down||!hc.down_partials||
       !hc.norm.input||(bool(hc.injection.weights)!=bool(hc.injection.output))||
       !originalQ8(hc.down_weights,LR,K)||!originalQ8(hc.up.weights,K,LR)||
       hc.norm.extent.rows!=1||hc.up.rows.physicalRows()!=1||hc.up.rows.capacity()!=1||
       hc.norm.extent.liveRows!=hc.up.rows.countOwner()||
       hc.up.quantizer!=Q8ResidualQuantizerPolicy::ROCmFiniteHalfNativeReciprocal||
       prefix.output_demand.bits())
        return hipErrorInvalidValue;
    const int n_qkv=resolved.projections[0].weights.n;
    const int n_z=resolved.projections[1].weights.n;
    if(resolved.geometry!=EarlyQ8Geometry::GDN||
       n_qkv<=0||(n_qkv%4)!=0||n_z<=0||(n_z%4)!=0||
       !resolved.projections[0].output||!validNativeMatrix(resolved.projections[0].weights,n_qkv,E)||
       !resolved.projections[1].output||!validNativeMatrix(resolved.projections[1].weights,n_z,E)||
       resolved.projections[2].output||resolved.projections[2].weights.payload)
        return hipErrorInvalidValue;

    const auto& half=resolved.half;
    if(resolved.half_policy==HalfGDNPolicy::RetainedPreparedFP16RNE) {
        if(!validHalfMatrix(half.alpha,half.heads,half.is_fp32)||
           !validHalfMatrix(half.beta,half.heads,half.is_fp32)||
           !half.raw_alpha||!half.raw_beta||half.raw_alpha==half.raw_beta)
            return hipErrorInvalidValue;
    } else if(half.alpha.words||half.alpha.bytes||half.beta.words||half.beta.bytes||half.raw_alpha||half.raw_beta) {
        return hipErrorInvalidValue;
    }

    switch(resolved.trunk_source) {
    case TrunkSource::PreviousWrite:
        if(!prefix.write.residual||!prefix.write.block||!prefix.write.gateLogits||
           !prefix.write.output||hc.norm.input!=prefix.write.output)
            return hipErrorInvalidValue;
        break;
    case TrunkSource::PublishedTrunk:
        if(prefix.write.residual||prefix.write.block||prefix.write.gateLogits||prefix.write.output)
            return hipErrorInvalidValue;
        break;
    default:
        return hipErrorInvalidValue;
    }

    if (resolved.full_gdn.enabled) {
        const auto& fg = resolved.full_gdn;
        const int expected_qkv = 2 * fg.n_k_heads * 128 + fg.n_v_heads * 128;
        const int expected_z = fg.n_v_heads * 128;
        if (resolved.half_policy != HalfGDNPolicy::RetainedPreparedFP16RNE ||
            fg.n_k_heads <= 0 || fg.n_v_heads < 4 ||
            static_cast<unsigned>(fg.n_v_heads) > kMaxFullGDNVHeads ||
            fg.n_v_heads != half.heads ||
            n_qkv != expected_qkv || (n_qkv & 7) != 0 ||
            n_z != expected_z || (n_z & 7) != 0 ||
            !fg.conv_weight || !fg.conv_state || !fg.gdn_recurrence_in ||
            !fg.A_log || !fg.dt_bias || !fg.recurrence_state || !fg.attn_output ||
            !fg.ssm_norm_gamma || !std::isfinite(fg.ssm_norm_eps) || fg.ssm_norm_eps <= 0.0f ||
            !llaminar2::validGatedNormActivation(fg.ssm_norm_activation) ||
            !fg.ssm_out.output || fg.ssm_out.weights.n <= 0 || (fg.ssm_out.weights.n & 7) != 0 ||
            !validNativeMatrix(fg.ssm_out.weights, fg.ssm_out.weights.n, expected_z) ||
            reinterpret_cast<std::uintptr_t>(fg.recurrence_state) % 16 != 0 ||
            reinterpret_cast<std::uintptr_t>(fg.gdn_recurrence_in) % 16 != 0)
            return hipErrorInvalidValue;
    }

    const auto& qkv_w = resolved.projections[0].weights;
    const auto& z_w = resolved.projections[1].weights;
    const auto& out_w = resolved.full_gdn.ssm_out.weights;
    const auto projValidFor = [](const DeviceNativeQuantisedMatrixDesc& w, int n, int k) noexcept -> std::uint8_t {
        if (originalQ8(w, n, k)) return 19u;
        if (originalQ6K(w, n, k)) return 8u;
        if (originalQ5K(w, n, k)) return 7u;
        return 0xFFu;
    };
    const std::uint8_t qkv_spec = projValidFor(qkv_w, n_qkv, E);
    const std::uint8_t z_spec = projValidFor(z_w, n_z, E);
    const std::uint8_t out_spec = resolved.full_gdn.enabled
        ? projValidFor(out_w, out_w.n, n_z)
        : 19u;
    const GDNCodebookMode cb_mode = selectGDNCodebookMode(qkv_spec, z_spec, out_spec, resolved.full_gdn.enabled);
    const bool general_codebooks = isGDNCompatCodebookMode(cb_mode);
    if (general_codebooks) {
        llaminar2::kernels::warnGeneralCompatDispatch(
            "ROCmRetainedGDN",
            llaminar2::kernels::formatCompatDeviceLabel("ROCm", device),
            "qkv/z/ssm_out=" + std::to_string(int(qkv_w.codebook_id)) + "/" +
                std::to_string(int(z_w.codebook_id)) + "/" +
                std::to_string(resolved.full_gdn.enabled ? int(out_w.codebook_id) : -1),
            "codebook_or_shape",
            std::string("full_gdn=") + (resolved.full_gdn.enabled ? "true" : "false"));
        llaminar2::PerfStatsCollector::Tags tags;
        tags.emplace("codebooks",
            std::to_string(int(qkv_w.codebook_id)) + "/" + std::to_string(int(z_w.codebook_id)) + "/" +
            std::to_string(resolved.full_gdn.enabled ? int(out_w.codebook_id) : -1));
        llaminar2::PerfStatsCollector::addCounter(
            "forward_graph", "rocm_gdn_compat_codebook_dispatches", 1.0, "prepare",
            "ROCm:" + std::to_string(device), std::move(tags));
    }
    const void* function = selectFunction(resolved.half_policy, resolved.full_gdn.enabled, cb_mode, false);
    if(!function)return hipErrorInvalidValue;
    NativeEmbeddingIQTables iq_tables{};
    if (general_codebooks && !rocmNativeEmbeddingIQTableView(device, &iq_tables))
        return hipErrorInvalidDevice;
    int current=-1;
    auto error=hipGetDevice(&current);
    if(error!=hipSuccess)return error;
    if(current!=device)return hipErrorInvalidDevice;
    const auto& hardware=rocmHardwareMetadata().at(device);
    if(hardware.compute_units<=0 || hardware.native_wave_width!=64 ||
       hardware.lds_per_block<=sizeof(PreAttentionShared))
        return hipErrorInvalidDevice;

    try {
        resolvePersistentHCReadPolicy(prefix.hc, prefix.output_demand);
    } catch (...) {
        return hipErrorInvalidValue;
    }
    prefix.barrier_state = reinterpret_cast<std::uint32_t*>(resolved.scratch);
    const std::size_t kMinBlkStrideDynBytes = 32768u;
    const std::size_t max_dynamic_bytes = std::max(
        fullNativeHCFFNPrefixDynamicBytes(prefix, 1), kMinBlkStrideDynBytes);
    if(!max_dynamic_bytes || max_dynamic_bytes > 32768u || (max_dynamic_bytes & 15u) ||
       max_dynamic_bytes + sizeof(PreAttentionShared) > hardware.lds_per_block)
        return hipErrorInvalidConfiguration;

    // Declaratively reserve up to 4 CUs only when co-resident overlay repack or
    // maintenance kernels share the device; homogeneous topologies use all CUs.
    const unsigned cus = static_cast<unsigned>(hardware.compute_units);
    const auto co_residency = llaminar2::NativeCoResidencyReservation::reserveProcessors(
        (resolved.reserve_coresidency && cus > 4u) ? 4u : 0u);
    std::optional<llaminar2::NativeCooperativeKernelAdmission> native;
    try {
        native.emplace(llaminar2::NativeCooperativeKernelBoundary<llaminar2::NativeCooperativeBackend::ROCm>::prepare(
            llaminar2::DeviceId::rocm(device), function, NT, max_dynamic_bytes, 1u,
            llaminar2::NativeResidentLaunchPolicy::Ordinary, co_residency));
    } catch (...) {
        return hipErrorInvalidConfiguration;
    }
    hipFuncAttributes attributes{};
    error = hipFuncGetAttributes(&attributes, function);
    if (error != hipSuccess) return error;

    unsigned grid = std::max(1u, std::min(native->maximumGrid(), native->availableProcessors()));
    std::size_t prefix_bytes = std::max(
        fullNativeHCFFNPrefixDynamicBytes(prefix, grid), kMinBlkStrideDynBytes);
    if(!prefix_bytes || prefix_bytes > max_dynamic_bytes || (prefix_bytes & 15u))
        return hipErrorInvalidConfiguration;

    // Upgrade to geometry-qualified L1I-compact megakernel specialization when all
    // single-panel / single-chunk invariants are proven for this admitted launch.
    if (qualifiesCompactFullGDN(resolved, grid, prefix_bytes)) {
        if (const void* compact_fn = selectFunction(resolved.half_policy, true, cb_mode, true)) {
            try {
                auto compact_native =
                    llaminar2::NativeCooperativeKernelBoundary<llaminar2::NativeCooperativeBackend::ROCm>::prepare(
                        llaminar2::DeviceId::rocm(device), compact_fn, NT, max_dynamic_bytes, 1u,
                        llaminar2::NativeResidentLaunchPolicy::Ordinary, co_residency);
                const unsigned compact_grid =
                    std::max(1u, std::min(compact_native.maximumGrid(), compact_native.availableProcessors()));
                const std::size_t compact_bytes = std::max(
                    fullNativeHCFFNPrefixDynamicBytes(prefix, compact_grid), kMinBlkStrideDynBytes);
                hipFuncAttributes compact_attrs{};
                if (compact_bytes && compact_bytes <= max_dynamic_bytes && !(compact_bytes & 15u) &&
                    qualifiesCompactFullGDN(resolved, compact_grid, compact_bytes) &&
                    hipFuncGetAttributes(&compact_attrs, compact_fn) == hipSuccess) {
                    function = compact_fn;
                    attributes = compact_attrs;
                    grid = compact_grid;
                    prefix_bytes = compact_bytes;
                }
            } catch (...) {
                // Keep general entry point if compact admission declines.
            }
        }
    }
    prefix.hc.resident_grid = grid;

    admission={resolved,function,attributes,device,grid,static_cast<unsigned>(prefix_bytes),general_codebooks,iq_tables};
    return hipSuccess;
}

hipError_t launch(const Admission& admission,hipStream_t stream) noexcept
{
    const auto& invocation=admission.invocation;
    if(reinterpret_cast<std::uintptr_t>(stream)<=2||!admission.function||
       !admission.grid||!admission.dynamic_shared_bytes)
        return hipErrorInvalidValue;
    auto prefix = invocation.prefix;
    unsigned prefix_bytes = admission.dynamic_shared_bytes;
    auto qkv=invocation.projections[0],z=invocation.projections[1];
    HalfPointers half{invocation.half.alpha.words,
        invocation.half.beta.words,
        invocation.half.raw_alpha,invocation.half.raw_beta,
        static_cast<unsigned>(invocation.half.heads),
        invocation.half.is_fp32 ? 1u : 0u};
    auto full = invocation.full_gdn;
    auto iq_tables = admission.iq_tables;
    void* argv[]{&prefix,&prefix_bytes,&qkv,&z,&half,&full,&iq_tables};
    return hipLaunchKernel(admission.function,dim3(admission.grid),dim3(NT),argv,prefix_bytes,stream);
}
}
