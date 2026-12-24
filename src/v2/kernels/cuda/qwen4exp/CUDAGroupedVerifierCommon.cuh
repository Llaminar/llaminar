/**
 * @file CUDAGroupedVerifierCommon.cuh
 * @brief Shared sm_86 roofline weight-amortized, strict 0-ULP serial-row-equivalent primitives
 *        for M = 1..16 MTP Grouped Verifier persistent megakernels (GDN, QSA, HC+MoE FFN).
 *
 * Non-negotiable invariant (AGENTS.md Maxim #17):
 * Every linear projection, norm, activation, and reduction executes the EXACT same
 * per-row integer dot product, canonical FP32 block scale/correction contract,
 * ascending `__fadd_rn` K32 accumulation order, and canonical K-partition fold as
 * serial M=1 decode — while reading every weight matrix ONCE across live speculative
 * tokens (`1 <= M <= 16`) with:
 * - Parallel `(row, branch)` HC WriteNormQ8 caching `post[2560]` in SMEM + L2 prefetch of HC Down.
 * - Overlapped 1-CTA-per-(col,row) floating HC Injection + 160-CTA 32-sub-warp `int4` HC Down.
 * - 160-CTA SMEM-staged `int4` even/odd-lane Two-Term Q8 HC Up (zero SMEM accumulator RMW).
 * - All-warp parallel HC ReadNormQ8 (GDN/QSA) and SMEM-cached FFN ReadNormQ8.
 * - Register-accumulated 8-row-parallel FP16/floating projections (Router, Alpha, Beta).
 * - Direct 8-warp 256-col zero-barrier `bps == 1` path (`routed_down` & `shared_down`).
 * - Fast `cnt == 1` direct-L1 + 1-barrier `kb == 16` + 2-lane-per-col `int4` Q8_0 (`p_base += 4`)
 *   + register accumulators `s0..s7` (specialized shards) & `s0 + acc_hi` (`GeneralCompat`),
 *   keeping EVERY shard strictly at `0B` spills (`STK=0B`, `STL+LDL=0`) on sm_86!
 */
#pragma once

#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierCommon.h"
#include "kernels/common/DeviceFP32NumericalContract.h"
#include "kernels/common/DeviceNativeQuantisedContributionContract.h"
#include "kernels/common/DeviceNativeQuantisedMatrixDesc.h"
#include "kernels/common/GPUHCDownPublication.cuh"
#include "kernels/cuda/gemm/CUDANativeQuantisedDecodeCommon.cuh"
#include "kernels/cuda/gemm/CUDACooperativeWeightDecode.cuh"
#include "kernels/qwen4exp/GPUBranchRMSNormBody.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    /** @brief Compact 4 KiB ternary IQ1 grid (8 x 2-bit symbols per entry, exact match to iq1s_grid). */
    struct CompactVerifierIQ1Grid
    {
        uint16_t words[sizeof(::llaminar2::iq1s_ternary_grid) / sizeof(uint16_t)];
    };

    consteval CompactVerifierIQ1Grid make_compact_verifier_iq1_grid()
    {
        CompactVerifierIQ1Grid grid{};
        for (size_t i = 0; i < sizeof(grid.words) / sizeof(uint16_t); ++i)
            grid.words[i] = ::llaminar2::iq1s_ternary_grid[i];
        return grid;
    }

    consteval bool compact_verifier_iq1_grid_is_canonical()
    {
        constexpr auto grid = make_compact_verifier_iq1_grid();
        for (size_t i = 0; i < sizeof(grid.words) / sizeof(uint16_t); ++i)
        {
            const uint16_t w = grid.words[i];
            uint64_t expanded = 0;
            for (int lane = 0; lane < 8; ++lane)
            {
                const uint64_t sym = (w >> (2 * lane)) & 3u;
                if (sym == 2u) return false;
                expanded |= (sym == 3 ? 0xffu : sym) << (8 * lane);
            }
            if (expanded != ::llaminar2::iq1s_grid[i]) return false;
        }
        return true;
    }
    static_assert(compact_verifier_iq1_grid_is_canonical());
    __device__ const CompactVerifierIQ1Grid compact_verifier_iq1_grid = make_compact_verifier_iq1_grid();

    template <size_t Entries>
    struct VerifierIQ2SelectorGrid
    {
        uint32_t words[Entries];
    };

    template <const auto &Source>
    consteval auto make_verifier_iq2_selector_grid()
    {
        constexpr size_t kEntries = sizeof(Source) / sizeof(Source[0]);
        VerifierIQ2SelectorGrid<kEntries> grid{};
        for (size_t i = 0; i < kEntries; ++i)
        {
            for (unsigned lane = 0; lane < 8; ++lane)
            {
                const uint32_t mag = (Source[i] >> (8 * lane)) & 0xffu;
                const uint32_t sel = (mag == 8) ? 0u : ((mag == 25) ? 1u : 2u);
                grid.words[i] |= sel << (4 * lane);
            }
        }
        return grid;
    }
    __device__ const auto verifier_iq2_s_selectors   = make_verifier_iq2_selector_grid<::llaminar2::iq2s_grid>();
    __device__ const auto verifier_iq2_xs_selectors  = make_verifier_iq2_selector_grid<::llaminar2::iq2xs_grid>();
    __device__ const auto verifier_iq2_xxs_selectors = make_verifier_iq2_selector_grid<::llaminar2::iq2xxs_grid>();

    /** @brief Compact 512 B LUT fusing 7-bit IQ2_XXS/IQ2_XS parity + 8-lane PRMT sign selector expansion. */
    struct VerifierIQ2Sign7Grid
    {
        uint32_t words[128];
    };
    consteval VerifierIQ2Sign7Grid make_verifier_iq2_sign7_grid()
    {
        VerifierIQ2Sign7Grid g{};
        for (uint32_t s7 = 0u; s7 < 128u; ++s7)
        {
            uint32_t p = s7 ^ (s7 >> 4);
            p ^= (p >> 2);
            p ^= (p >> 1);
            const uint32_t s8 = s7 | ((p & 1u) << 7);
            const uint32_t even = ((s8 & 0x55u) * 0x104104u) & 0x04040404u;
            const uint32_t odd  = (((s8 >> 1) & 0x55u) * 0x1041040u) & 0x40404040u;
            g.words[s7] = even | odd;
        }
        return g;
    }
    __device__ const VerifierIQ2Sign7Grid verifier_iq2_sign7_selectors = make_verifier_iq2_sign7_grid();

    /** @brief Compact 1 KiB LUT expanding 8-bit IQ2_S sign mask directly into 8-lane PRMT sign selectors. */
    struct VerifierIQ2Sign8Grid
    {
        uint32_t words[256];
    };
    consteval VerifierIQ2Sign8Grid make_verifier_iq2_sign8_grid()
    {
        VerifierIQ2Sign8Grid g{};
        for (uint32_t s8 = 0u; s8 < 256u; ++s8)
        {
            const uint32_t even = ((s8 & 0x55u) * 0x104104u) & 0x04040404u;
            const uint32_t odd  = (((s8 >> 1) & 0x55u) * 0x1041040u) & 0x40404040u;
            g.words[s8] = even | odd;
        }
        return g;
    }
    __device__ const VerifierIQ2Sign8Grid verifier_iq2_sign8_selectors = make_verifier_iq2_sign8_grid();

    __host__ __device__ __forceinline__ constexpr uint32_t verifier_iq2_sign_selectors(uint32_t signs)
    {
        const uint32_t even = ((signs & 0x55u) * 0x104104u) & 0x04040404u;
        const uint32_t odd  = (((signs >> 1) & 0x55u) * 0x1041040u) & 0x40404040u;
        return even | odd;
    }

    __host__ __device__ __forceinline__ constexpr uint32_t verifier_iq3_apply_signs(uint32_t grid, uint32_t nibble)
    {
        const uint32_t low_bits = ((nibble & 0x0fu) * 0x00204081u) & 0x01010101u;
        return (grid ^ (low_bits * 0xffu)) + low_bits;
    }

    template <int IndexWords>
    struct VerifierOddGridPacket
    {
        uint32_t indices[IndexWords];
        uint32_t high_indices;
        uint32_t signs;
    };

    template <int IndexWords>
    __device__ __forceinline__ VerifierOddGridPacket<IndexWords> load_verifier_odd_grid_packet_aligned4(
        const uint8_t *payload)
    {
        const unsigned offset = reinterpret_cast<uintptr_t>(payload) & 3u;
        const auto *words = reinterpret_cast<const uint32_t *>(payload - offset);
        const unsigned shift = 8u * offset;
        auto ld_cs32 = [](const uint32_t *p) __attribute__((always_inline)) -> uint32_t {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            uint32_t v;
            asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
            return v;
#else
            return *p;
#endif
        };
        uint32_t rw[IndexWords + 2];
#pragma unroll
        for (int i = 0; i < IndexWords + 2; ++i)
            rw[i] = ld_cs32(words + i);
        VerifierOddGridPacket<IndexWords> pkt{};
#pragma unroll
        for (int i = 0; i < IndexWords; ++i)
            pkt.indices[i] = __funnelshift_r(rw[i], rw[i + 1], shift);
        pkt.high_indices = (rw[IndexWords] >> shift) & 0xffu;
        pkt.signs = __funnelshift_rc(rw[IndexWords], rw[IndexWords + 1], shift + 8u);
        return pkt;
    }
#endif
} // namespace

namespace llaminar2::cuda::grouped_verifier
{
    /** @brief Stage the 1 KiB IQ2_XXS magnitude selector table into CTA SMEM without barrier (caller syncs). */
    __device__ __forceinline__ void stageVerifierIq2XxsLutNoSync(uint32_t *__restrict__ dst_lut256, unsigned tid)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        dst_lut256[tid] = __ldg(verifier_iq2_xxs_selectors.words + tid);
#else
        (void)dst_lut256;
        (void)tid;
#endif
    }

    /** @brief Stage the 2 KiB IQ2_XS magnitude selector table into CTA SMEM without barrier (2 LDGs/thread). */
    __device__ __forceinline__ void stageVerifierIq2XsLutNoSync(uint32_t *__restrict__ dst_lut512, unsigned tid)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        dst_lut512[tid]        = __ldg(verifier_iq2_xs_selectors.words + tid);
        dst_lut512[tid + 256u] = __ldg(verifier_iq2_xs_selectors.words + tid + 256u);
#else
        (void)dst_lut512;
        (void)tid;
#endif
    }

    /** @brief Stage the 4 KiB IQ2_S magnitude selector table into CTA SMEM without barrier (4 LDGs/thread). */
    __device__ __forceinline__ void stageVerifierIq2SLutNoSync(uint32_t *__restrict__ dst_lut1024, unsigned tid)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        dst_lut1024[tid]        = __ldg(verifier_iq2_s_selectors.words + tid);
        dst_lut1024[tid + 256u] = __ldg(verifier_iq2_s_selectors.words + tid + 256u);
        dst_lut1024[tid + 512u] = __ldg(verifier_iq2_s_selectors.words + tid + 512u);
        dst_lut1024[tid + 768u] = __ldg(verifier_iq2_s_selectors.words + tid + 768u);
#else
        (void)dst_lut1024;
        (void)tid;
#endif
    }

    /** @brief Stage the 1 KiB IQ2_XXS magnitude selector table into CTA SMEM once (256 threads = 1 LDG/thread). */
    __device__ __forceinline__ void stageVerifierIq2XxsLut(uint32_t *__restrict__ dst_lut256, unsigned tid)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        stageVerifierIq2XxsLutNoSync(dst_lut256, tid);
        __syncthreads();
#else
        (void)dst_lut256;
        (void)tid;
#endif
    }

    /** @brief Per-warp cooperative SMEM stage for one K32 activation block across up to 16 rows (704 B). */
    struct VerifierActBlockStage
    {
        alignas(16) int4 lo[16];     // 256 B
        alignas(16) int4 hi[16];     // 256 B
        alignas(16) float scale[16]; // 64 B
        alignas(16) int16_t s0[16];  // 32 B
        alignas(16) int16_t s1[16];  // 32 B
        alignas(16) int16_t s2[16];  // 32 B
        alignas(16) int16_t s3[16];  // 32 B
    };
    static_assert(sizeof(VerifierActBlockStage) == 704u);

    /** @brief Compact 8-row per-warp SMEM activation stage (352 B/warp -> 5,632 B for 16 half-warps!). */
    struct VerifierActBlockStage8
    {
        alignas(16) int4 lo[8];      // 128 B
        alignas(16) int4 hi[8];      // 128 B
        alignas(16) float scale[8];  //  32 B
        union
        {
            struct
            {
                int16_t s0[8];       //  16 B
                int16_t s1[8];       //  16 B
                int16_t s2[8];       //  16 B
                int16_t s3[8];       //  16 B
            };
            struct
            {
                float sf_lo[8];      //  32 B (precomputed float(s0+s1) for dual-scale asym -> 2x fewer I2Fs!)
                float sf_hi[8];      //  32 B (precomputed float(s2+s3)!)
            };
        };
    };
    static_assert(sizeof(VerifierActBlockStage8) == 352u);

    /**
     * @brief Phase-overlaid <= 24 KiB SMEM scratch for roofline M = 1..16 verifier phases.
     * Fits 2 CTAs/SM (`<= 48 KiB`) on sm_86 with 128 regs/thread (`__launch_bounds__(256, 2)`).
     */
    union VerifierProjectShared
    {
        struct
        {
            alignas(16) float post[2560];   // 10,240 B (cached HC post-write / mixed branch)
            alignas(16) float norm256[256]; //  1,024 B (256-lane squareSum reduction)
        } hc_norm;                          // 11,264 B
        struct
        {
            alignas(16) float partials[16][16][17]; // 17,408 B (16 K-slots x 16 rows x 16 cols, bank-conflict-free!)
        } hc_down_sp;
        struct
        {
            alignas(16) float partials[32][65]; // 8,320 B (32 sub-warps x 16 rows x 4 cols fallback)
        } hc_down4;
        struct
        {
            alignas(16) int8_t p_codes[16][512];  // 8,192 B (all <= 16 rows x <= 16 K32 blocks)
            alignas(16) int8_t r_codes[16][512];  // 8,192 B
            alignas(16) float p_scales[16][16];   // 1,024 B
            alignas(16) float r_scales[16][16];   // 1,024 B
        } hc_up;                                  // 18,432 B
        struct
        {
            alignas(16) int8_t p_codes[16][320];  // 5,120 B (single-wave 640-warp M<=16 path for blocks<=10)
            alignas(16) int8_t r_codes[16][320];  // 5,120 B
            alignas(16) float p_scales[16][10];   //   640 B
            alignas(16) float r_scales[16][10];   //   640 B
        } hc_up10;                                // 11,520 B
        struct
        {
            alignas(16) int8_t codes[16][1024];   // 16,384 B (on-the-fly SwiGLU-Q8 for Shared Down up to 1024!)
            alignas(16) float scales[16][32];     //  2,048 B
            alignas(16) float acc_buf[4][256];    //  4,096 B (PartitionedBps zero-spill outer accumulators!)
        } shared_act;                             // 22,528 B <= 23,552 B (ZERO SMEM increase!)
        struct
        {
            alignas(16) float row_reduce[8][256]; // 8,192 B (8-row parallel 256-lane reductions)
        } row_proj;
        struct
        {
            union
            {
                alignas(16) float partials32[2][16][4][32]; // 16,384 B (Gate+Up Row4 kb<=16 x 4 rows x 32 cols)
                alignas(16) float partials16[16][8][32];    // 16,384 B (Row8 kb<=16 x 8 rows x 32 cols)
            };
            alignas(16) VerifierActBlockStage8 act8[8];     //  2,816 B (per-warp 8-row SMEM broadcast!)
            alignas(16) int32_t src_rows16[16];             //     64 B (CTA-wide cached gather rows 0..15)
            alignas(16) float gate_acc8[8][32];             //  1,024 B (Gate accumulators for Row8 Gate+Up!)
        } proj8;                                            // 20,288 B (ZERO overlap, <= 23,552 B!)
        struct
        {
            alignas(16) float partials[16][16][16];         // 16,384 B (16 K-slots x 16 rows x 16 cols!)
            alignas(16) VerifierActBlockStage8 act8[16];    //  5,632 B (16 half-warps x 8-row SMEM broadcast!)
            alignas(16) uint32_t iq2_lut[256];              //  1,024 B (SMEM-cached IQ2_XXS selector table!)
        } dp16;                                             // 23,040 B (<= 23,552 B -> 2 CTAs/SM + 80 KB L1 on sm_86!)
        struct
        {
            alignas(16) float partials[16][16][16];         // 16,384 B (16 K-slots x 16 rows x 16 cols; r_cnt<=2 & TMMA!)
            alignas(16) uint32_t lut_xxs[256];              //  1,024 B (IQ2_XXS selector LUT)
            alignas(16) uint32_t lut_xs[512];               //  2,048 B (IQ2_XS selector LUT)
            alignas(16) uint32_t lut_s[1024];               //  4,096 B (IQ2_S selector LUT)
        } iq2_tmma;                                         // 23,552 B EXACT (all 3 IQ2 LUTs resident across Phase 3a!)
        struct
        {
            union
            {
                struct
                {
                    alignas(16) uint4 w_u4[8][32][2];       //  8,192 B (32 cols x 32B decoded IQ2 weights, XOR-swizzled!)
                    alignas(16) uint4 a_u4[8][16][2];       //  4,096 B (16 rows x 32B gathered Q8 acts, XOR-swizzled!)
                    alignas(16) float w_slo[8][32];         //  1,024 B
                    alignas(16) float w_shi[8][32];         //  1,024 B
                    alignas(16) float a_sc[8][16];          //    512 B
                    alignas(16) int16_t a_sm[8][16];        //    256 B
                } s;                                        // 15,104 B
                alignas(16) float part[8][16][32];          // 16,384 B (8-warp ldmatrix IMMA partition partials)
                alignas(16) float dp_part[2][16][4][32];    // 16,384 B (1-sync fused Gate+Up kb<=16 x 4 rows x 32 cols!)
            };
            alignas(16) uint32_t lut_xxs[256];              //  1,024 B (exact same offset as iq2_tmma.lut_*!)
            alignas(16) uint32_t lut_xs[512];               //  2,048 B
            alignas(16) uint32_t lut_s[1024];               //  4,096 B
        } ldm_iq2;                                          // 23,552 B EXACT (zero SMEM increase!)
        struct
        {
            alignas(16) int4 lo[16][16];                    //  4,096 B (16 half-warps x 16 rows low-16 Q8)
            alignas(16) int4 hi[16][16];                    //  4,096 B (16 half-warps x 16 rows high-16 Q8)
            alignas(16) float sc[16][16];                   //  1,024 B (16 half-warps x 16 rows scales)
        } q6_act16;                                         //  9,216 B (1-pass M=9..16 Q6_K activation stage)
        struct
        {
            union
            {
                struct
                {
                    alignas(16) uint4 w_u4[8][32][2];       //  8,192 B (32 cols x 32B decoded weights, XOR-swizzled!)
                    alignas(16) uint4 a_u4[8][16][2];       //  4,096 B (16 rows x 32B Q8 activations, XOR-swizzled!)
                    alignas(16) float w_slo[8][32];         //  1,024 B
                    alignas(16) float w_shi[8][32];         //  1,024 B
                    alignas(16) float a_sc[8][16];          //    512 B
                    alignas(16) int16_t a_sm[8][16];        //    256 B (inline block byte sums for asym Q5_K/Q4_K)
                } s;                                        // 15,104 B
                alignas(16) float part[8][16][32];          // 16,384 B (overlaid K-partition partials)
            };
        } ldm32;                                            // 16,384 B (Zero-SHFL coalesced ldmatrix + IMMA 32-col!)
        struct
        {
            union
            {
                struct
                {
                    alignas(16) uint4 w_u4[8][32][2];       //  8,192 B (0..15=p0, 16..31=p1, XOR-swizzled!)
                    alignas(16) uint4 a_u4[16][16][2];      //  8,192 B (16 partitions x 16 rows x 32B!)
                    alignas(16) float w_slo[8][32];         //  1,024 B
                    alignas(16) float w_shi[8][32];         //  1,024 B
                    alignas(16) float a_sc[16][16];         //  1,024 B
                    alignas(16) int16_t a_sm[16][16];       //    512 B (inline block byte sums for asym Q5_K/Q4_K)
                } s;                                        // 19,968 B
                alignas(16) float part[16][16][16];         // 16,384 B (overlaid 1-pass kb<=16 partials)
            };
        } ldm16;                                            // 19,968 B (1-pass kb<=16 Zero-SHFL ldmatrix + IMMA 16-col!)
        struct
        {
            alignas(16) int8_t codes[4][1024];              //  4,096 B (4 rows x <=32 K32 blocks SMEM SwiGLU-Q8!)
            alignas(16) float scales[4][32];                //    512 B
            alignas(16) int16_t s0[4][32];                  //    256 B
            alignas(16) int16_t s1[4][32];                  //    256 B
            alignas(16) int16_t s2[4][32];                  //    256 B
            alignas(16) int16_t s3[4][32];                  //    256 B
        } dn_f32;                                           //  5,632 B (fused SMEM SwiGLU-Q8 + Down!)
        struct
        {
            alignas(16) float partials[16][16][16];         // 16,384 B (col-owned 16-col fused Q2_0 Down + SMEM RouteFold!)
            alignas(16) uint32_t next_ae;                   //      4 B (per-CTA SMEM atomic expert counter!)
        } q20_fold;                                         // 16,400 B (<= 23,552 B!)
        struct
        {
            alignas(16) float acc_hi[8][15][32];  // 15,360 B (rows 1..15 accumulators/partials)
            union
            {
                VerifierActBlockStage act[8];     //  5,632 B (per-warp K32 activation block stage)
                alignas(16) float partials_r0[16][32]; // 2,048 B (row 0 partition partials, 1-sync kb=16)
            };
        } proj;                                   // 20,992 B
    };
    static_assert(sizeof(VerifierProjectShared) <= 23552u,
        "VerifierProjectShared must fit 2 CTAs/SM in default 48 KB SMEM (80 KB L1 on sm_86!)");

    /** @brief Exact CUDA warp32 blockwise Q8 quantization matching CUDARetainedGDN/QSA. */
    __device__ __forceinline__ void verifierQuantizeBlock32(
        float val, int8_t *__restrict__ dst_codes, float *__restrict__ dst_scale, unsigned lane)
    {
        float amax = fabsf(val);
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
        const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        const float inv = 1.0f / scale;
        if (lane == 0u)
            *dst_scale = scale;
        const int32_t q = static_cast<int32_t>(rintf(fminf(127.0f, fmaxf(-127.0f, val * inv))));
        dst_codes[lane] = static_cast<int8_t>(q);
    }

    /**
     * @brief Exact 0-ULP Q8_0 block quantization with optional 4x4 inner-16B transpose + block byte-sum
     *        for `dp4a.u32.s32` / `mma.u8.s8` fused `Q2_0` Down (`w = q - 1`, `dot(w,a) = dot(q,a) - sum(a)`).
     */
    __device__ __forceinline__ void verifierQuantizeBlock32OptTransQ20(
        float val,
        int8_t *__restrict__ dst_codes,
        float *__restrict__ dst_scale,
        std::int16_t *__restrict__ dst_asum,
        unsigned lane,
        bool trans_q20)
    {
        float amax = fabsf(val);
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
        const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        const float inv = 1.0f / scale;
        if (lane == 0u)
            *dst_scale = scale;
        const int32_t q = static_cast<int32_t>(rintf(fminf(127.0f, fmaxf(-127.0f, val * inv))));
        const unsigned dst_lane = trans_q20
            ? ((lane & 16u) | ((lane & 3u) << 2) | ((lane >> 2) & 3u))
            : lane;
        dst_codes[dst_lane] = static_cast<int8_t>(q);
        if (trans_q20)
        {
            int32_t qsum = q;
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1)
                qsum += __shfl_xor_sync(0xffffffffu, qsum, mask);
            if (lane == 0u)
                *dst_asum = static_cast<std::int16_t>(qsum);
        }
    }

    /** @brief Vectorized 4-element/lane (8 lanes = 32 elements) exact 0-ULP Q8 quantization. */
    __device__ __forceinline__ void verifierQuantizeQuad32(
        float4 val, int8_t *__restrict__ dst_codes4, float *__restrict__ dst_scale, unsigned lane8)
    {
        float x = fabsf(val.x);
        float y = fabsf(val.y);
        float z = fabsf(val.z);
        float w = fabsf(val.w);
#pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1)
        {
            x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, mask, 8));
            y = fmaxf(y, __shfl_xor_sync(0xffffffffu, y, mask, 8));
            z = fmaxf(z, __shfl_xor_sync(0xffffffffu, z, mask, 8));
            w = fmaxf(w, __shfl_xor_sync(0xffffffffu, w, mask, 8));
        }
        const float amax = fmaxf(fmaxf(x, z), fmaxf(y, w));
        const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        const float inv = 1.0f / scale;
        if (lane8 == 0u)
            *dst_scale = scale;
        const auto q = [inv](float v) -> uint32_t {
            return static_cast<uint32_t>(static_cast<int8_t>(
                       static_cast<int32_t>(rintf(fminf(127.0f, fmaxf(-127.0f, v * inv)))))) & 0xFFu;
        };
        const uint32_t packed = q(val.x) | (q(val.y) << 8) | (q(val.z) << 16) | (q(val.w) << 24);
        __builtin_memcpy(dst_codes4, &packed, sizeof(packed));
    }

    /** @brief Expand 8-bit Q6_K high-bits byte into 4x2-bit nibbles at bits 4..5 of each byte. */
    __device__ __forceinline__ uint32_t expandQ6KHighBitsByte(uint32_t b)
    {
        return ((b & 0x03u) << 4) | ((b & 0x0Cu) << 10) |
               ((b & 0x30u) << 16) | ((b & 0xC0u) << 22);
    }

    /** @brief Store one projected output value either directly or scattered into route_partials. */
    __device__ __forceinline__ float loadVerifierOutputRow(
        const float *__restrict__ dst_out,
        int dst_stride_n,
        unsigned col,
        int r,
        bool scatter_route_partials,
        const std::int32_t *__restrict__ packed_rows,
        int top_k)
    {
        if (scatter_route_partials)
        {
            const int32_t pk = packed_rows[r];
            const int row = pk >> 8;
            const int slot = pk & 0xFF;
            return dst_out[(static_cast<std::size_t>(row) * top_k + slot) * dst_stride_n + col];
        }
        return dst_out[static_cast<std::size_t>(r) * dst_stride_n + col];
    }

    __device__ __forceinline__ void storeVerifierOutputRow(
        float *__restrict__ dst_out,
        int dst_stride_n,
        unsigned col,
        int r,
        float val,
        bool scatter_route_partials,
        const std::int32_t *__restrict__ packed_rows,
        int top_k)
    {
        if (scatter_route_partials)
        {
            const int32_t pk = packed_rows[r];
            const int row = pk >> 8;
            const int slot = pk & 0xFF;
            dst_out[(static_cast<std::size_t>(row) * top_k + slot) * dst_stride_n + col] = val;
        }
        else
        {
            dst_out[static_cast<std::size_t>(r) * dst_stride_n + col] = val;
        }
    }

    /**
     * @brief Parallel `(row, branch)` HC Write + BranchRMSNorm + SingleQ8 with SMEM post cache
     *        and overlapped L2 prefetch of HC Down weights on idle CTAs (strict 0-ULP exact!).
     */
    __device__ __forceinline__ void verifierHCWriteNormQ8(
        VerifierProjectShared &sh,
        int live_rows,
        int hidden,
        float hc_eps,
        bool has_previous_write,
        const float *__restrict__ prev_residual,
        const float *__restrict__ prev_block,
        const float *__restrict__ prev_gates,
        float *__restrict__ trunk_out,
        const float *__restrict__ norm_gain,
        float *__restrict__ normalized_out,
        int8_t *__restrict__ norm_q8_codes,
        float *__restrict__ norm_q8_scales,
        const DeviceNativeQuantisedMatrixDesc *__restrict__ prefetch_down,
        int cta_id,
        int num_ctas)
    {
        const unsigned tid = threadIdx.x;
        const unsigned lane = tid & 31u;
        const int width = hidden * 4;
        const int blocks_per_branch = hidden / 32;
        const int total_tasks = live_rows * 4;
        const bool use_smem_post = (hidden <= 2560);

        if (cta_id < total_tasks)
        {
            for (int task = cta_id; task < total_tasks; task += num_ctas)
            {
                const int row = task >> 2;
                const int br = task & 3;
                const std::size_t r4 = static_cast<std::size_t>(row) * width;
                const std::size_t r1 = static_cast<std::size_t>(row) * hidden;
                const std::size_t br_off = static_cast<std::size_t>(br) * hidden;
                const std::size_t br_base = r4 + br_off;
                const float gb = has_previous_write
                    ? qwen4exp::branch_norm_native::residualGate(prev_gates[static_cast<std::size_t>(row) * 4u + br])
                    : 0.0f;

                float sq_sum = 0.0f;
                const bool vec4_ok = use_smem_post && ((hidden & 3) == 0) &&
                    ((reinterpret_cast<uintptr_t>(trunk_out + br_base) & 15u) == 0u) &&
                    (!has_previous_write ||
                     (((reinterpret_cast<uintptr_t>(prev_residual + br_base) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(prev_block + r1) & 15u) == 0u)));
                if (vec4_ok)
                {
                    auto *to4 = reinterpret_cast<float4 *>(trunk_out + br_base);
                    auto *po4 = reinterpret_cast<float4 *>(sh.hc_norm.post);
                    const int quads = hidden >> 2;
                    if (has_previous_write)
                    {
                        const auto *pr4 = reinterpret_cast<const float4 *>(prev_residual + br_base);
                        const auto *pb4 = reinterpret_cast<const float4 *>(prev_block + r1);
                        auto mk = [&](float4 rv, float4 bv) __attribute__((always_inline)) -> float4 {
                            return make_float4(
                                qwen4exp::branch_norm_native::residualValue(rv.x, gb, bv.x),
                                qwen4exp::branch_norm_native::residualValue(rv.y, gb, bv.y),
                                qwen4exp::branch_norm_native::residualValue(rv.z, gb, bv.z),
                                qwen4exp::branch_norm_native::residualValue(rv.w, gb, bv.w));
                        };
#pragma unroll 2
                        for (int q = static_cast<int>(tid); q < quads; q += 256)
                        {
                            const float4 v = mk(pr4[q], pb4[q]);
                            po4[q] = v;
                            to4[q] = v;
                        }
                    }
                    else
                    {
#pragma unroll 1
                        for (int q = static_cast<int>(tid); q < quads; q += 256)
                            po4[q] = to4[q];
                    }
                    __syncthreads();
                    // Exact ascending ch += 256 sq_sum order from SMEM -> strict 0-ULP byte equivalence!
#pragma unroll 2
                    for (int ch = static_cast<int>(tid); ch < hidden; ch += 256)
                    {
                        const float v = sh.hc_norm.post[ch];
                        sq_sum = fmaf(v, v, sq_sum);
                    }
                }
                else
                {
#pragma unroll 1
                    for (int ch = static_cast<int>(tid); ch < hidden; ch += 256)
                    {
                        float v;
                        if (has_previous_write)
                        {
                            v = qwen4exp::branch_norm_native::residualValue(
                                prev_residual[br_base + ch], gb, prev_block[r1 + ch]);
                            trunk_out[br_base + ch] = v;
                        }
                        else
                        {
                            v = trunk_out[br_base + ch];
                        }
                        if (use_smem_post)
                            sh.hc_norm.post[ch] = v;
                        sq_sum = fmaf(v, v, sq_sum);
                    }
                }
                const float total_sq = qwen4exp::branch_norm_native::squareSum(sq_sum, sh.hc_norm.norm256);
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(total_sq, hidden, hc_eps);

                if (use_smem_post && (hidden & 127) == 0)
                {
                    const auto *post4 = reinterpret_cast<const float4 *>(sh.hc_norm.post);
                    const auto *gain4 = reinterpret_cast<const float4 *>(norm_gain + br_off);
                    auto *out4 = normalized_out ? reinterpret_cast<float4 *>(normalized_out + br_base) : nullptr;
                    const std::size_t q_blk_base = (static_cast<std::size_t>(row) * 4u + br) * blocks_per_branch;
                    const int quads = hidden >> 2;
                    for (int q = static_cast<int>(tid); q < quads; q += 256)
                    {
                        const float4 pv = post4[q];
                        const float4 gv = gain4[q];
                        const float4 nv = make_float4(
                            qwen4exp::branch_norm_native::normalizedElement(pv.x, inv_rms, gv.x),
                            qwen4exp::branch_norm_native::normalizedElement(pv.y, inv_rms, gv.y),
                            qwen4exp::branch_norm_native::normalizedElement(pv.z, inv_rms, gv.z),
                            qwen4exp::branch_norm_native::normalizedElement(pv.w, inv_rms, gv.w));
                        if (out4 != nullptr)
                            out4[q] = nv;
                        const std::size_t q_blk = q_blk_base + static_cast<unsigned>(q >> 3);
                        verifierQuantizeQuad32(
                            nv, norm_q8_codes + q_blk * 32u + (static_cast<unsigned>(q) & 7u) * 4u,
                            norm_q8_scales + q_blk, tid & 7u);
                    }
                }
                else
                {
                    for (int blk = static_cast<int>(tid >> 5); blk < blocks_per_branch; blk += 8)
                    {
                        const int ch = blk * 32 + static_cast<int>(lane);
                        const int c = br * hidden + ch;
                        const float pv = use_smem_post ? sh.hc_norm.post[ch] : trunk_out[br_base + ch];
                        const float nval = qwen4exp::branch_norm_native::normalizedElement(pv, inv_rms, norm_gain[c]);
                        if (normalized_out != nullptr)
                            normalized_out[br_base + ch] = nval;
                        const std::size_t q_blk =
                            (static_cast<std::size_t>(row) * 4u + br) * blocks_per_branch + blk;
                        verifierQuantizeBlock32(
                            nval, norm_q8_codes + q_blk * 32u, norm_q8_scales + q_blk, lane);
                    }
                }
                if (task + num_ctas < total_tasks)
                    __syncthreads();
            }
        }
        else if (live_rows == 1 && prefetch_down != nullptr && prefetch_down->payload != nullptr &&
                 prefetch_down->codebook_id == 19u && num_ctas > total_tasks)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            const std::size_t total_bytes =
                static_cast<std::size_t>(prefetch_down->blocks_per_row) *
                static_cast<std::size_t>(prefetch_down->n) * 32u;
            const std::size_t cap_bytes = (total_bytes < (4u * 1024u * 1024u)) ? total_bytes : (4u * 1024u * 1024u);
            const std::size_t total_lines = cap_bytes >> 7; // 128B L2 cachelines
            const std::size_t idle_ctas = static_cast<std::size_t>(num_ctas - total_tasks);
            const std::size_t idle_id = static_cast<std::size_t>(cta_id - total_tasks);
            const std::size_t stride = idle_ctas * 256u;
            const uint8_t *base = prefetch_down->payload;
#pragma unroll 2
            for (std::size_t line = idle_id * 256u + tid; line < total_lines; line += stride)
                asm volatile("prefetch.global.L2 [%0];" :: "l"(base + (line << 7)));
#endif
        }
    }

    /** @brief Single-warp `float4` sigmoid dot product for HCFFN `shared_gate_inp` (overlapped inside Router!). */
    __device__ __forceinline__ void verifierSharedGateDotWarp(
        const float *__restrict__ x_row,
        const float *__restrict__ vec,
        float *__restrict__ out,
        int hidden)
    {
        const unsigned lane = threadIdx.x & 31u;
        float acc = 0.0f;
        if ((hidden & 3) == 0)
        {
            const int qn = hidden >> 2;
            const int qn_u4 = qn & ~127;
            const auto *x4 = reinterpret_cast<const float4 *>(x_row);
            const auto *v4 = reinterpret_cast<const float4 *>(vec);
            auto fma4 = [](float s, float4 xf, float4 vf) __attribute__((always_inline)) -> float {
                s = fmaf(xf.x, vf.x, s); s = fmaf(xf.y, vf.y, s);
                s = fmaf(xf.z, vf.z, s); s = fmaf(xf.w, vf.w, s);
                return s;
            };
            int q = static_cast<int>(lane);
#pragma unroll 1
            for (; q < qn_u4; q += 128)
            {
                const float4 x0 = __ldg(x4 + q),      v0 = __ldg(v4 + q);
                const float4 x1 = __ldg(x4 + q + 32), v1 = __ldg(v4 + q + 32);
                const float4 x2 = __ldg(x4 + q + 64), v2 = __ldg(v4 + q + 64);
                const float4 x3 = __ldg(x4 + q + 96), v3 = __ldg(v4 + q + 96);
                acc = fma4(acc, x0, v0);
                acc = fma4(acc, x1, v1);
                acc = fma4(acc, x2, v2);
                acc = fma4(acc, x3, v3);
            }
#pragma unroll 1
            for (; q < qn; q += 32)
                acc = fma4(acc, __ldg(x4 + q), __ldg(v4 + q));
        }
        else
        {
            for (int ch = static_cast<int>(lane); ch < hidden; ch += 32)
                acc = fmaf(x_row[ch], vec[ch], acc);
        }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, mask));
        if (lane == 0u)
            *out = 1.0f / (1.0f + expf(-acc));
    }

    /**
     * @brief High-parallelism HC ResidualRead + optional FFN RMSNorm + SingleQ8 + optional SharedGate.
     *
     * When `!apply_ffn_norm && shared_gate_vec == nullptr` (GDN/QSA), fans out across ALL
     * `num_ctas * 8` warps (`live_rows * (hidden / 32)` warp-blocks in 1 single wave!).
     * When FFN norm or shared gate is active (HCFFN), caches `mixed[2560]` in SMEM to eliminate
     * global memory re-reads. Strict 0-ULP identical to serial M=1!
     */
    __device__ __forceinline__ void verifierHCReadNormQ8(
        VerifierProjectShared &sh,
        int live_rows,
        int hidden,
        const float *__restrict__ normalized_branches,
        const float *__restrict__ read_logits,
        float *__restrict__ mixed_out,
        bool apply_ffn_norm,
        const float *__restrict__ ffn_norm_gain,
        float ffn_eps,
        bool ffn_norm_subtract_one,
        float *__restrict__ ffn_normalized_out,
        int8_t *__restrict__ q8_codes_out,
        float *__restrict__ q8_scales_out,
        const float *__restrict__ shared_gate_vec,
        float *__restrict__ shared_gate_out,
        int cta_id,
        int num_ctas,
        __half *__restrict__ fp16_out = nullptr)
    {
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const int blocks = hidden / 32;

        if (!apply_ffn_norm)
        {
            const int total_blks = live_rows * blocks;
            const int total_warps = num_ctas * 8;
            const int g_warp = static_cast<int>(warp) * num_ctas + cta_id;
            for (int task = g_warp; task < total_blks; task += total_warps)
            {
                const int row = task / blocks;
                const int blk = task - row * blocks;
                const int ch = blk * 32 + static_cast<int>(lane);
                const std::size_t r4 = static_cast<std::size_t>(row) * (hidden * 4);
                const std::size_t r1 = static_cast<std::size_t>(row) * hidden;
                float sum = 0.0f;
#pragma unroll
                for (int br = 0; br < 4; ++br)
                {
                    const std::size_t idx = r4 + static_cast<std::size_t>(br) * hidden + ch;
                    sum = qwen4exp::branch_norm_native::appendReadBranch(
                        sum, read_logits[idx], normalized_branches[idx]);
                }
                sum = __fmul_rn(sum, 0.25f);
                if (mixed_out != nullptr)
                    mixed_out[r1 + ch] = sum;
                if (fp16_out != nullptr)
                    fp16_out[r1 + ch] = __float2half_rn(sum);
                const std::size_t q_blk = static_cast<std::size_t>(row) * blocks + blk;
                verifierQuantizeBlock32(
                    sum, q8_codes_out + q_blk * 32u, q8_scales_out + q_blk, lane);
            }
            return;
        }

        const bool use_smem_mixed = (hidden <= 2560);
        for (int row = cta_id; row < live_rows; row += num_ctas)
        {
            const std::size_t r4 = static_cast<std::size_t>(row) * (hidden * 4);
            const std::size_t r1 = static_cast<std::size_t>(row) * hidden;
            float sh_gate_acc = 0.0f;

            if (!apply_ffn_norm)
            {
                for (int blk = static_cast<int>(warp); blk < blocks; blk += 8)
                {
                    const int ch = blk * 32 + static_cast<int>(lane);
                    float sum = 0.0f;
#pragma unroll
                    for (int br = 0; br < 4; ++br)
                    {
                        const std::size_t idx = r4 + static_cast<std::size_t>(br) * hidden + ch;
                        sum = qwen4exp::branch_norm_native::appendReadBranch(
                            sum, read_logits[idx], normalized_branches[idx]);
                    }
                    sum = __fmul_rn(sum, 0.25f);
                    if (mixed_out != nullptr)
                        mixed_out[r1 + ch] = sum;
                    if (fp16_out != nullptr)
                        fp16_out[r1 + ch] = __float2half_rn(sum);
                    const std::size_t q_blk = static_cast<std::size_t>(row) * blocks + blk;
                    verifierQuantizeBlock32(
                        sum, q8_codes_out + q_blk * 32u, q8_scales_out + q_blk, lane);
                    if (shared_gate_vec != nullptr && shared_gate_out != nullptr)
                        sh_gate_acc = fmaf(sum, shared_gate_vec[ch], sh_gate_acc);
                }
            }
            else
            {
                float sq_sum = 0.0f;
#pragma unroll 2
                for (int ch = static_cast<int>(tid); ch < hidden; ch += 256)
                {
                    float sum = 0.0f;
#pragma unroll
                    for (int br = 0; br < 4; ++br)
                    {
                        const std::size_t idx = r4 + static_cast<std::size_t>(br) * hidden + ch;
                        sum = qwen4exp::branch_norm_native::appendReadBranch(
                            sum, read_logits[idx], normalized_branches[idx]);
                    }
                    sum = __fmul_rn(sum, 0.25f);
                    mixed_out[r1 + ch] = sum;
                    if (use_smem_mixed)
                        sh.hc_norm.post[ch] = sum;
                    sq_sum = fmaf(sum, sum, sq_sum);
                }
                const float total_sq = qwen4exp::branch_norm_native::squareSum(sq_sum, sh.hc_norm.norm256);
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(total_sq, hidden, ffn_eps);

                if (use_smem_mixed && (hidden & 127) == 0)
                {
                    const auto *post4 = reinterpret_cast<const float4 *>(sh.hc_norm.post);
                    const auto *gain4 = reinterpret_cast<const float4 *>(ffn_norm_gain);
                    auto *out4 = ffn_normalized_out ? reinterpret_cast<float4 *>(ffn_normalized_out + r1) : nullptr;
                    auto *fp16_2 = fp16_out ? reinterpret_cast<__half2 *>(fp16_out + r1) : nullptr;
                    const auto *sg4 = (shared_gate_vec && shared_gate_out)
                        ? reinterpret_cast<const float4 *>(shared_gate_vec) : nullptr;
                    const int quads = hidden >> 2;
                    for (int q = static_cast<int>(tid); q < quads; q += 256)
                    {
                        const float4 mv = post4[q];
                        const float4 gv = gain4[q];
                        const float gx = ffn_norm_subtract_one ? (1.0f + gv.x) : gv.x;
                        const float gy = ffn_norm_subtract_one ? (1.0f + gv.y) : gv.y;
                        const float gz = ffn_norm_subtract_one ? (1.0f + gv.z) : gv.z;
                        const float gw = ffn_norm_subtract_one ? (1.0f + gv.w) : gv.w;
                        const float4 nv = make_float4(
                            qwen4exp::branch_norm_native::normalizedElement(mv.x, inv_rms, gx),
                            qwen4exp::branch_norm_native::normalizedElement(mv.y, inv_rms, gy),
                            qwen4exp::branch_norm_native::normalizedElement(mv.z, inv_rms, gz),
                            qwen4exp::branch_norm_native::normalizedElement(mv.w, inv_rms, gw));
                        if (out4 != nullptr)
                            out4[q] = nv;
                        if (fp16_2 != nullptr)
                        {
                            fp16_2[q * 2]     = __floats2half2_rn(nv.x, nv.y);
                            fp16_2[q * 2 + 1] = __floats2half2_rn(nv.z, nv.w);
                        }
                        const std::size_t q_blk = static_cast<std::size_t>(row) * blocks + static_cast<unsigned>(q >> 3);
                        verifierQuantizeQuad32(
                            nv, q8_codes_out + q_blk * 32u + (static_cast<unsigned>(q) & 7u) * 4u,
                            q8_scales_out + q_blk, tid & 7u);
                        if (sg4 != nullptr)
                        {
                            const float4 sv = sg4[q];
                            sh_gate_acc = fmaf(nv.x, sv.x, sh_gate_acc);
                            sh_gate_acc = fmaf(nv.y, sv.y, sh_gate_acc);
                            sh_gate_acc = fmaf(nv.z, sv.z, sh_gate_acc);
                            sh_gate_acc = fmaf(nv.w, sv.w, sh_gate_acc);
                        }
                    }
                }
                else
                {
                    for (int blk = static_cast<int>(warp); blk < blocks; blk += 8)
                    {
                        const int ch = blk * 32 + static_cast<int>(lane);
                        const float g = ffn_norm_subtract_one ? (1.0f + ffn_norm_gain[ch]) : ffn_norm_gain[ch];
                        const float mv = use_smem_mixed ? sh.hc_norm.post[ch] : mixed_out[r1 + ch];
                        const float nval = qwen4exp::branch_norm_native::normalizedElement(mv, inv_rms, g);
                        if (ffn_normalized_out != nullptr)
                            ffn_normalized_out[r1 + ch] = nval;
                        if (fp16_out != nullptr)
                            fp16_out[r1 + ch] = __float2half_rn(nval);
                        const std::size_t q_blk = static_cast<std::size_t>(row) * blocks + blk;
                        verifierQuantizeBlock32(
                            nval, q8_codes_out + q_blk * 32u, q8_scales_out + q_blk, lane);
                        if (shared_gate_vec != nullptr && shared_gate_out != nullptr)
                            sh_gate_acc = fmaf(nval, shared_gate_vec[ch], sh_gate_acc);
                    }
                }
                __syncthreads();
            }

            if (shared_gate_vec != nullptr && shared_gate_out != nullptr)
            {
#pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1)
                    sh_gate_acc = __fadd_rn(sh_gate_acc, __shfl_xor_sync(0xffffffffu, sh_gate_acc, mask));
                if (lane == 0u)
                    sh.hc_norm.norm256[warp] = sh_gate_acc;
                __syncthreads();
                if (tid == 0u)
                {
                    float s = 0.0f;
#pragma unroll
                    for (int w = 0; w < 8; ++w)
                        s = __fadd_rn(s, sh.hc_norm.norm256[w]);
                    shared_gate_out[row] = 1.0f / (1.0f + expf(-s));
                }
                if (row + num_ctas < live_rows)
                    __syncthreads();
            }
        }
    }

    /** @brief Exact 256-lane 128/64/32 warp reduction helper (warp `w` reduces `buf[0..255]`). */
    __device__ __forceinline__ void verifierReduceRow256ByWarp(
        const float *__restrict__ buf256,
        float *__restrict__ dst,
        unsigned lane)
    {
        const float low = (buf256[lane] + buf256[lane + 128u]) +
                          (buf256[lane + 64u] + buf256[lane + 192u]);
        const float high = (buf256[lane + 32u] + buf256[lane + 160u]) +
                           (buf256[lane + 96u] + buf256[lane + 224u]);
        float result = low + high;
#pragma unroll
        for (int stride = 16; stride > 0; stride >>= 1)
            result += __shfl_down_sync(0xffffffffu, result, stride);
        if (lane == 0u)
            *dst = result;
    }

    /** @brief Exact warp-convergent 2-lane-per-col `int4` Q8_0 row accumulation helper for HC Down. */
    __device__ __forceinline__ void accHCDownQ8Row(
        const int4 &w4,
        float ws,
        bool valid_b,
        const int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        int r,
        unsigned b,
        unsigned K,
        unsigned blocks,
        unsigned half_part,
        float &acc)
    {
        const int4 a4 = valid_b
            ? __ldg(reinterpret_cast<const int4 *>(act_codes + static_cast<std::size_t>(r) * K + b * 32u) + half_part)
            : make_int4(0, 0, 0, 0);
        int32_t d = __dp4a(w4.w, a4.w, __dp4a(w4.z, a4.z, __dp4a(w4.y, a4.y, __dp4a(w4.x, a4.x, 0))));
        d += __shfl_xor_sync(0xffffffffu, d, 1);
        if (half_part == 0u && valid_b)
            acc = __fadd_rn(acc, device_native_quantised_contract::singleScaleBlock(
                d, ws, __ldg(act_scales + static_cast<std::size_t>(r) * blocks + b)));
    }

    /** @brief Unconditional 16-row register accumulator step for 2-lane-per-col `int4` Q8_0. */
    __device__ __forceinline__ void accQ8Block16Rows(
        const int4 &w4,
        float ws,
        int live_rows,
        const int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        unsigned b,
        unsigned K,
        unsigned blocks,
        unsigned half_part,
        float (&s)[16])
    {
        accHCDownQ8Row(w4, ws, true, act_codes, act_scales, 0, b, K, blocks, half_part, s[0]);
        if (live_rows > 1)  accHCDownQ8Row(w4, ws, true, act_codes, act_scales, 1,  b, K, blocks, half_part, s[1]);
        if (live_rows > 2)  accHCDownQ8Row(w4, ws, true, act_codes, act_scales, 2,  b, K, blocks, half_part, s[2]);
        if (live_rows > 3)  accHCDownQ8Row(w4, ws, true, act_codes, act_scales, 3,  b, K, blocks, half_part, s[3]);
        if (live_rows > 4)
        {
            accHCDownQ8Row(w4, ws, true, act_codes, act_scales, 4, b, K, blocks, half_part, s[4]);
            if (live_rows > 5)  accHCDownQ8Row(w4, ws, true, act_codes, act_scales, 5,  b, K, blocks, half_part, s[5]);
            if (live_rows > 6)  accHCDownQ8Row(w4, ws, true, act_codes, act_scales, 6,  b, K, blocks, half_part, s[6]);
            if (live_rows > 7)  accHCDownQ8Row(w4, ws, true, act_codes, act_scales, 7,  b, K, blocks, half_part, s[7]);
            if (live_rows > 8)
            {
                accHCDownQ8Row(w4, ws, true, act_codes, act_scales, 8, b, K, blocks, half_part, s[8]);
                if (live_rows > 9)  accHCDownQ8Row(w4, ws, true, act_codes, act_scales, 9,  b, K, blocks, half_part, s[9]);
                if (live_rows > 10) accHCDownQ8Row(w4, ws, true, act_codes, act_scales, 10, b, K, blocks, half_part, s[10]);
                if (live_rows > 11) accHCDownQ8Row(w4, ws, true, act_codes, act_scales, 11, b, K, blocks, half_part, s[11]);
                if (live_rows > 12)
                {
                    accHCDownQ8Row(w4, ws, true, act_codes, act_scales, 12, b, K, blocks, half_part, s[12]);
                    if (live_rows > 13) accHCDownQ8Row(w4, ws, true, act_codes, act_scales, 13, b, K, blocks, half_part, s[13]);
                    if (live_rows > 14) accHCDownQ8Row(w4, ws, true, act_codes, act_scales, 14, b, K, blocks, half_part, s[14]);
                    if (live_rows > 15) accHCDownQ8Row(w4, ws, true, act_codes, act_scales, 15, b, K, blocks, half_part, s[15]);
                }
            }
        }
    }

    /** @brief Exact sm_86 m16n8k32 INT8 Tensor-Core primitives (100% 0-ULP identical to serial DP4A!). */
    __device__ __forceinline__ int mmaFragRow(unsigned lane, int elem)
    {
        return (elem >> 1) * 8 + static_cast<int>(lane >> 2);
    }
    __device__ __forceinline__ int mmaFragCol(unsigned lane, int elem)
    {
        return static_cast<int>((lane & 3u) * 2u) + (elem & 1);
    }
    __device__ __forceinline__ void mmaLoadA(uint32_t frag[4], const int8_t *smem_a, unsigned lane)
    {
#if __CUDA_ARCH__ >= 800
        const uint32_t addr = static_cast<uint32_t>(
            __cvta_generic_to_shared(smem_a + (lane & 15u) * 32u + (lane >> 4) * 16u));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(frag[0]), "=r"(frag[1]), "=r"(frag[2]), "=r"(frag[3])
                     : "r"(addr));
#else
        (void)frag; (void)smem_a; (void)lane;
#endif
    }
    __device__ __forceinline__ void mmaLoadB(uint32_t frag[2], const int8_t *smem_b, unsigned lane)
    {
#if __CUDA_ARCH__ >= 800
        const uint32_t addr = static_cast<uint32_t>(
            __cvta_generic_to_shared(smem_b + (lane & 7u) * 32u + (((lane >> 3) & 1u) * 16u)));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                     : "=r"(frag[0]), "=r"(frag[1])
                     : "r"(addr));
#else
        (void)frag; (void)smem_b; (void)lane;
#endif
    }
    __device__ __forceinline__ void mmaM16N8K32(int32_t d[4], const uint32_t a[4], const uint32_t b[2])
    {
#if __CUDA_ARCH__ >= 800
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
        (void)d; (void)a; (void)b;
#endif
    }

    /**
     * @brief Fast 32-lane cooperative 8-col B-fragment decode for sm_86 m16n8k32 (all 19 codebooks).
     * Uses compact L1-resident LUTs (`compact_verifier_iq1_grid`, `verifier_iq2_*`, `PRMT Q2_0`) on sm_86.
     */
    template <uint8_t CodebookId>
    __device__ __forceinline__ void decodeVerifierMmaB8(
        const uint8_t *__restrict__ d_payload,
        int8_t *__restrict__ warp_b,
        int block,
        int N,
        int column_base,
        unsigned lane)
    {
        using namespace ::llaminar2::cuda_native_quantised;
        constexpr int kPayloadBytes = CodebookTraits<CodebookId>::payload_bytes;
        const int local_col = static_cast<int>(lane >> 2);
        const int group = static_cast<int>(lane & 3u);
        const int col = column_base + local_col;
        const bool valid_col = col < N;
        const uint8_t *payload = valid_col
            ? (d_payload + (static_cast<std::size_t>(block) * N + col) * kPayloadBytes)
            : nullptr;

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
        if constexpr (CodebookId == 16 || CodebookId == 17)
        {
            uint64_t grid8 = 0u;
            if (valid_col)
            {
                const uint16_t qh = static_cast<uint16_t>(payload[4]) | (static_cast<uint16_t>(payload[5]) << 8);
                constexpr int kShiftStep = (CodebookId == 16) ? 3 : 4;
                const uint32_t idx = static_cast<uint32_t>(payload[group]) |
                    ((static_cast<uint32_t>((qh >> (kShiftStep * group)) & 0x7u)) << 8);
                const uint32_t tern = __ldg(compact_verifier_iq1_grid.words + idx);
                const auto expand_iq1 = [](uint32_t packed) __attribute__((always_inline)) {
                    const uint32_t byte = packed & 0xffu;
                    const uint32_t pairs = (byte | (byte << 4)) & 0x0f0fu;
                    const uint32_t selectors = (pairs | (pairs << 2)) & 0x3333u;
                    return __byte_perm(0xff000100u, 0u, selectors);
                };
                grid8 = static_cast<uint64_t>(expand_iq1(tern)) |
                        (static_cast<uint64_t>(expand_iq1(tern >> 8)) << 32);
            }
            *reinterpret_cast<uint64_t *>(warp_b + local_col * 32 + group * 8) = grid8;
            return;
        }
        else if constexpr (CodebookId == 13 || CodebookId == 14 || CodebookId == 15)
        {
            constexpr int kSignBase = (CodebookId == 15) ? 4 : 5;
            uint64_t grid8 = 0u;
            if (valid_col)
            {
                uint32_t idx = static_cast<uint32_t>(payload[group]);
                if constexpr (CodebookId == 13)
                    idx |= static_cast<uint32_t>((payload[4] >> (2 * group)) & 0x3u) << 8;
                else if constexpr (CodebookId == 14)
                    idx |= static_cast<uint32_t>((payload[4] >> group) & 0x1u) << 8;
                uint32_t mag = 0u;
                if constexpr (CodebookId == 13)      mag = __ldg(verifier_iq2_s_selectors.words + idx);
                else if constexpr (CodebookId == 14) mag = __ldg(verifier_iq2_xs_selectors.words + idx);
                else                                 mag = __ldg(verifier_iq2_xxs_selectors.words + idx);
                uint32_t signs = static_cast<uint32_t>(payload[kSignBase + group]);
                if constexpr (CodebookId == 14 || CodebookId == 15)
                    signs = (signs & 0x7fu) | ((__popc(signs & 0x7fu) & 1u) << 7);
                const uint32_t sel = mag | verifier_iq2_sign_selectors(signs);
                constexpr uint32_t kPos = 0x002b1908u;
                constexpr uint32_t kNeg = 0x00d5e7f8u;
                grid8 = static_cast<uint64_t>(__byte_perm(kPos, kNeg, sel)) |
                        (static_cast<uint64_t>(__byte_perm(kPos, kNeg, sel >> 16)) << 32);
            }
            *reinterpret_cast<uint64_t *>(warp_b + local_col * 32 + group * 8) = grid8;
            return;
        }
        else if constexpr (CodebookId == ::llaminar2::kNativeQuantisedQ2_0Codebook)
        {
            uint64_t grid8 = 0u;
            if (valid_col)
            {
                const uint16_t b2 = reinterpret_cast<const uint16_t *>(payload)[group];
                const auto expand_q2_0 = [](uint32_t byte) __attribute__((always_inline)) {
                    const uint32_t pairs = (byte | (byte << 4)) & 0x0f0fu;
                    const uint32_t sel = (pairs | (pairs << 2)) & 0x3333u;
                    return __byte_perm(0x020100ffu, 0u, sel);
                };
                grid8 = static_cast<uint64_t>(expand_q2_0(b2 & 0xffu)) |
                        (static_cast<uint64_t>(expand_q2_0(b2 >> 8)) << 32);
            }
            *reinterpret_cast<uint64_t *>(warp_b + local_col * 32 + group * 8) = grid8;
            return;
        }
        else if constexpr (CodebookId == 8)
        {
            // Vectorized 32-bit aligned Q6_K (24B/col, 0 LDG.E.U8, sequential lo->hi saves 3 regs!)
            auto *col_w = reinterpret_cast<uint32_t *>(warp_b + local_col * 32);
            if (valid_col)
            {
                const auto *p32 = reinterpret_cast<const uint32_t *>(payload);
                const uint32_t raw = p32[group];
                const unsigned sh8 = static_cast<unsigned>(group) * 8u;
                {
                    const uint32_t qh = (p32[4] >> sh8) & 0xFFu;
                    col_w[group] = q6k_decode_4_signed(raw & 0x0F0F0F0Fu, qh);
                }
                {
                    const uint32_t qh = (p32[5] >> sh8) & 0xFFu;
                    col_w[group + 4] = q6k_decode_4_signed((raw >> 4) & 0x0F0F0F0Fu, qh);
                }
            }
            else
            {
                col_w[group] = 0u;
                col_w[group + 4] = 0u;
            }
            return;
        }
        else if constexpr (CodebookId == 7 || CodebookId == 6)
        {
            // Vectorized 32-bit aligned Q5_K / Q5_0 (20B/col, 0 LDG.E.U8, 2 loads/lane!)
            auto *col_w = reinterpret_cast<uint32_t *>(warp_b + local_col * 32);
            if (valid_col)
            {
                const auto *p32 = reinterpret_cast<const uint32_t *>(payload);
                const uint32_t raw = p32[group];
                const uint32_t qh = p32[4];
                const unsigned sh4 = static_cast<unsigned>(group) * 4u;
                uint32_t lo = (raw & 0x0F0F0F0Fu) |
                    ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> sh4) & 0xFu);
                uint32_t hi = ((raw >> 4) & 0x0F0F0F0Fu) |
                    ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (sh4 + 16u)) & 0xFu);
                if constexpr (CodebookId == 6)
                {
                    lo = centered_sub_16(lo);
                    hi = centered_sub_16(hi);
                }
                col_w[group] = lo;
                col_w[group + 4] = hi;
            }
            else
            {
                col_w[group] = 0u;
                col_w[group + 4] = 0u;
            }
            return;
        }
        else if constexpr (CodebookId == 0 || CodebookId == 5 ||
                           ::llaminar2::cuda_native_quantised::CodebookTraits<CodebookId>::is_nibble_lut)
        {
            // Vectorized 32-bit aligned Q4_0 / Q4_K / IQ4_NL / IQ4_XS / MXFP4 (16B/col -> 1 load/lane!)
            auto *col_w = reinterpret_cast<uint32_t *>(warp_b + local_col * 32);
            if (valid_col)
            {
                const uint32_t raw = reinterpret_cast<const uint32_t *>(payload)[group];
                uint32_t lo = 0u, hi = 0u;
                if constexpr (CodebookId == 0)
                {
                    lo = ((raw & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
                    hi = (((raw >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
                }
                else if constexpr (CodebookId == 5)
                {
                    lo = raw & 0x0F0F0F0Fu;
                    hi = (raw >> 4) & 0x0F0F0F0Fu;
                }
                else
                {
                    ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<CodebookId>(raw, lo, hi);
                }
                col_w[group] = lo;
                col_w[group + 4] = hi;
            }
            else
            {
                col_w[group] = 0u;
                col_w[group + 4] = 0u;
            }
            return;
        }
#endif
        decodeMmaBFragment32Lane<CodebookId>(d_payload, warp_b, block, N, column_base, static_cast<int>(lane));
    }

    /**
     * @brief Roofline All-Warp-Balanced Split-K Q8_0 HC Down:
     *        - `M == 1`: 920 single-wave `int4` DP4A warp-tasks (1 reg `s0`, ZERO SMEM!).
     *        - `M >= 2`: ZERO-SMEM direct-register `mma.sync.m16n8k32` Tensor Core (1,840 warp-tasks, 4 regs `acc[4]`, 0-ULP!).
     */
    template <bool Use16Col = false>
    __device__ __forceinline__ void verifierHCDownQ8AllWarps(
        const VerifierProjection &proj,
        int live_rows,
        const int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        unsigned slots0,
        float *__restrict__ tmp0,
        float *__restrict__ tmp1,
        unsigned slots1,
        int cta_id,
        int hd_ctas,
        float *__restrict__ tmp2 = nullptr,
        unsigned slots2 = 0u,
        VerifierProjectShared *sh_opt = nullptr,
        float *__restrict__ tmp3 = nullptr,
        unsigned slots3 = 0u)
    {
        const unsigned warp = threadIdx.x >> 5;
        const unsigned lane = threadIdx.x & 31u;
        const auto &w = proj.weights;
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
        const unsigned K = blocks * 32u;
        const unsigned kb = static_cast<unsigned>(proj.k_partitions);
        const unsigned bps = static_cast<unsigned>(proj.blocks_per_partition);
        const auto *w_scales = static_cast<const uint16_t *>(w.scales);
        const unsigned total_warps = static_cast<unsigned>(hd_ctas) * 8u;
        const unsigned g_warp = warp * static_cast<unsigned>(hd_ctas) + static_cast<unsigned>(cta_id);

#if __CUDA_ARCH__ >= 800
        if constexpr (Use16Col)
        {
            if (live_rows >= 2 && sh_opt != nullptr && (n & 15u) == 0u &&
                (reinterpret_cast<uintptr_t>(w.payload) & 15u) == 0u)
            {
                // Single-wave 16-col/warp Q8_0 IMMA: 1x coalesced 128-bit ld.global.cs.v4.u32 + 1-ahead + XOR ldmatrix.x4
                // sharing a[4] & act_scales across both 8-col halves (-1.81/-2.53 us/L across all 96 layers, 0-ULP!).
                const bool has_hi = (live_rows > 8);
                const unsigned tiles16 = n >> 4;
                const unsigned total_tasks = tiles16 * kb;
                const unsigned lane_row = lane >> 2;
                const unsigned kword = lane & 3u;
                const unsigned c_lo = kword * 2u;
                const unsigned c_hi = c_lo + 1u;
                const unsigned hl = lane >> 1;
                const unsigned hp = lane & 1u;
                const unsigned lr = lane & 15u;
                const unsigned lh = lane >> 4;
                const int row0 = min(static_cast<int>(lane_row), live_rows - 1);
                const int row1 = min(static_cast<int>(lane_row) + 8, live_rows - 1);
                const auto *act_w = reinterpret_cast<const uint32_t *>(act_codes);
                const uint32_t act_base0 = static_cast<uint32_t>(row0) * (K >> 2) + kword;
                const uint32_t act_base1 = static_cast<uint32_t>(row1) * (K >> 2) + kword;
                const uint32_t sc_base0 = static_cast<uint32_t>(row0) * blocks;
                const uint32_t sc_base1 = static_cast<uint32_t>(row1) * blocks;
                const uint32_t waddr = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&sh_opt->ldm32.s.w_u4[warp][lr][lh ^ (lr & 1u)]));

#pragma unroll 1
                for (unsigned task = g_warp; task < total_tasks; task += total_warps)
                {
                    const unsigned p = task / tiles16;
                    const unsigned col_base = (task - p * tiles16) * 16u;
                    const unsigned b_begin = p * bps;
                    const unsigned b_end = min(blocks, b_begin + bps);
                    float aL[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float aH[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    if (b_begin < b_end)
                    {
                        auto load_q8_16 = [&](unsigned b, uint4 &v4, uint16_t &sc16) __attribute__((always_inline)) {
                            const auto *wp = reinterpret_cast<const uint4 *>(
                                w.payload + (static_cast<std::size_t>(b) * n + col_base + hl) * 32u) + hp;
                            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                                         : "=r"(v4.x), "=r"(v4.y), "=r"(v4.z), "=r"(v4.w) : "l"(wp));
                            if (lane < 16u)
                                asm volatile("ld.global.cs.u16 %0, [%1];"
                                             : "=h"(sc16) : "l"(w_scales + static_cast<std::size_t>(b) * n + col_base + lane));
                        };
                        uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
                        uint16_t s0 = 0u;
                        load_q8_16(b_begin, v0, s0);
#pragma unroll 1
                        for (unsigned b = b_begin; b < b_end; ++b)
                        {
                            // True non-stalling 1-ahead prefetch: issue b+1 BEFORE consuming v0 into SMEM
                            // so DRAM loads for b and b+1 overlap completely (2 blocks in flight!).
                            uint4 vn = make_uint4(0u, 0u, 0u, 0u);
                            uint16_t sn = 0u;
                            if (b + 1u < b_end)
                                load_q8_16(b + 1u, vn, sn);
                            sh_opt->ldm32.s.w_u4[warp][hl][hp ^ (hl & 1u)] = v0;
                            const uint16_t s_cur = s0;
                            v0 = vn;
                            s0 = sn;
                            __syncwarp(0xffffffffu);
                            uint32_t wf[4];
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                         : "=r"(wf[0]), "=r"(wf[1]), "=r"(wf[2]), "=r"(wf[3]) : "r"(waddr));
                            __syncwarp(0xffffffffu);
                            const unsigned a_off = b * 8u;
                            const uint32_t a[4] = {
                                __ldg(act_w + act_base0 + a_off),
                                has_hi ? __ldg(act_w + act_base1 + a_off) : 0u,
                                __ldg(act_w + act_base0 + a_off + 4u),
                                has_hi ? __ldg(act_w + act_base1 + a_off + 4u) : 0u,
                            };
                            const float mw = (lane < 16u) ? __half2float(__ushort_as_half(s_cur)) : 0.0f;
                            const float sc0 = __ldg(act_scales + sc_base0 + b);
                            const float sc1 = has_hi ? __ldg(act_scales + sc_base1 + b) : 0.0f;
                            auto step_h = [&](uint32_t bx0, uint32_t bx1, unsigned sh_off, float (&ac)[4]) __attribute__((always_inline)) {
                                const uint32_t bm[2] = {bx0, bx1};
                                int32_t d[4] = {0, 0, 0, 0};
                                mmaM16N8K32(d, a, bm);
                                const float w0 = __shfl_sync(0xffffffffu, mw, sh_off + c_lo);
                                const float w1 = __shfl_sync(0xffffffffu, mw, sh_off + c_hi);
                                ac[0] = __fadd_rn(ac[0], device_native_quantised_contract::singleScaleBlock(d[0], w0, sc0));
                                ac[1] = __fadd_rn(ac[1], device_native_quantised_contract::singleScaleBlock(d[1], w1, sc0));
                                if (has_hi)
                                {
                                    ac[2] = __fadd_rn(ac[2], device_native_quantised_contract::singleScaleBlock(d[2], w0, sc1));
                                    ac[3] = __fadd_rn(ac[3], device_native_quantised_contract::singleScaleBlock(d[3], w1, sc1));
                                }
                            };
                            step_h(wf[0], wf[2], 0u, aL);
                            step_h(wf[1], wf[3], 8u, aH);
                        }
                    }
                    float *dst_buf = tmp0;
                    unsigned dst_slots = slots0;
                    unsigned dst_slot = p;
                    if (p >= slots0 + slots1 + slots2 && tmp3 != nullptr)
                    {
                        dst_buf = tmp3; dst_slots = slots3; dst_slot = p - (slots0 + slots1 + slots2);
                    }
                    else if (p >= slots0 + slots1 && tmp2 != nullptr)
                    {
                        dst_buf = tmp2; dst_slots = slots2; dst_slot = p - (slots0 + slots1);
                    }
                    else if (p >= slots0)
                    {
                        dst_buf = tmp1; dst_slots = slots1; dst_slot = p - slots0;
                    }
                    if (dst_slot >= dst_slots)
                        __trap();
                    const int r_lo = static_cast<int>(lane_row);
                    const unsigned out_col = col_base + c_lo;
                    if (r_lo < live_rows)
                    {
                        const std::size_t o = (static_cast<std::size_t>(r_lo) * dst_slots + dst_slot) * n + out_col;
                        dst_buf[o]      = aL[0];
                        dst_buf[o + 1u] = aL[1];
                        dst_buf[o + 8u] = aH[0];
                        dst_buf[o + 9u] = aH[1];
                    }
                    if (has_hi)
                    {
                        const int r_hi = r_lo + 8;
                        if (r_hi < live_rows)
                        {
                            const std::size_t o = (static_cast<std::size_t>(r_hi) * dst_slots + dst_slot) * n + out_col;
                            dst_buf[o]      = aL[2];
                            dst_buf[o + 1u] = aL[3];
                            dst_buf[o + 8u] = aH[2];
                            dst_buf[o + 9u] = aH[3];
                        }
                    }
                }
                return;
            }
        }
        if (live_rows >= 2)
        {
            const bool has_hi = (live_rows > 8);
            const unsigned tiles8 = n >> 3;
            const unsigned total_tasks = tiles8 * kb;
            const unsigned lane_row = lane >> 2;
            const unsigned kword = lane & 3u;
            const int row0 = min(static_cast<int>(lane_row), live_rows - 1);
            const int row1 = min(static_cast<int>(lane_row) + 8, live_rows - 1);
            const auto *act_w = reinterpret_cast<const uint32_t *>(act_codes);
            const auto *wt_w = reinterpret_cast<const uint32_t *>(w.payload);
            const std::size_t act_base0 = static_cast<std::size_t>(row0) * (K >> 2) + kword;
            const std::size_t act_base1 = static_cast<std::size_t>(row1) * (K >> 2) + kword;
            const std::size_t sc_base0 = static_cast<std::size_t>(row0) * blocks;
            const std::size_t sc_base1 = static_cast<std::size_t>(row1) * blocks;

            const unsigned c_lo = kword * 2u;
            const unsigned c_hi = c_lo + 1u;
            for (unsigned task = g_warp; task < total_tasks; task += total_warps)
            {
                const unsigned p = task / tiles8;
                const unsigned tile8 = task - p * tiles8;
                const unsigned col_base = tile8 * 8u;
                const unsigned src_col = col_base + lane_row;
                const unsigned out_col = col_base + c_lo;
                const unsigned b_begin = p * bps;
                const unsigned b_end = min(blocks, b_begin + bps);
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (b_begin < b_end)
                {
                    auto load_q8 = [&](unsigned b, uint32_t &b0, uint32_t &b1, uint16_t &sc16) __attribute__((always_inline)) {
                        const std::size_t w_off = (static_cast<std::size_t>(b) * n + src_col) * 8u + kword;
                        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(b0) : "l"(wt_w + w_off));
                        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(b1) : "l"(wt_w + w_off + 4u));
                        if (lane < 8u)
                            asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(sc16) : "l"(w_scales + static_cast<std::size_t>(b) * n + col_base + lane));
                    };
                    uint32_t bm0 = 0u, bm1 = 0u; uint16_t sc16 = 0u;
                    load_q8(b_begin, bm0, bm1, sc16);
#pragma unroll 1
                    for (unsigned b = b_begin; b < b_end; ++b)
                    {
                        uint32_t nb0 = 0u, nb1 = 0u; uint16_t nsc = 0u;
                        if (b + 1u < b_end) load_q8(b + 1u, nb0, nb1, nsc);
                        const unsigned a_off = b * 8u;
                        const uint32_t a[4] = {
                            __ldg(act_w + act_base0 + a_off),
                            has_hi ? __ldg(act_w + act_base1 + a_off) : 0u,
                            __ldg(act_w + act_base0 + a_off + 4u),
                            has_hi ? __ldg(act_w + act_base1 + a_off + 4u) : 0u,
                        };
                        const uint32_t bm[2] = {bm0, bm1};
                        int32_t dot[4] = {0, 0, 0, 0};
                        mmaM16N8K32(dot, a, bm);
                        const float my_w = (lane < 8u) ? __half2float(__ushort_as_half(sc16)) : 0.0f;
                        const float w0 = __shfl_sync(0xffffffffu, my_w, c_lo);
                        const float w1 = __shfl_sync(0xffffffffu, my_w, c_hi);
                        const float sc0 = __ldg(act_scales + sc_base0 + b);
                        acc[0] = __fadd_rn(acc[0], device_native_quantised_contract::singleScaleBlock(dot[0], w0, sc0));
                        acc[1] = __fadd_rn(acc[1], device_native_quantised_contract::singleScaleBlock(dot[1], w1, sc0));
                        if (has_hi)
                        {
                            const float sc1 = __ldg(act_scales + sc_base1 + b);
                            acc[2] = __fadd_rn(acc[2], device_native_quantised_contract::singleScaleBlock(dot[2], w0, sc1));
                            acc[3] = __fadd_rn(acc[3], device_native_quantised_contract::singleScaleBlock(dot[3], w1, sc1));
                        }
                        bm0 = nb0; bm1 = nb1; sc16 = nsc;
                    }
                }
                float *dst_buf = tmp0;
                unsigned dst_slots = slots0;
                unsigned dst_slot = p;
                if (p >= slots0 + slots1 + slots2 && tmp3 != nullptr)
                {
                    dst_buf = tmp3; dst_slots = slots3; dst_slot = p - (slots0 + slots1 + slots2);
                }
                else if (p >= slots0 + slots1 && tmp2 != nullptr)
                {
                    dst_buf = tmp2; dst_slots = slots2; dst_slot = p - (slots0 + slots1);
                }
                else if (p >= slots0)
                {
                    dst_buf = tmp1; dst_slots = slots1; dst_slot = p - slots0;
                }
                if (dst_slot >= dst_slots)
                    __trap();
                const int r_lo = static_cast<int>(lane_row);
                if (r_lo < live_rows)
                {
                    const std::size_t o = (static_cast<std::size_t>(r_lo) * dst_slots + dst_slot) * n + out_col;
                    dst_buf[o] = acc[0];
                    dst_buf[o + 1u] = acc[1];
                }
                if (has_hi)
                {
                    const int r_hi = r_lo + 8;
                    if (r_hi < live_rows)
                    {
                        const std::size_t o = (static_cast<std::size_t>(r_hi) * dst_slots + dst_slot) * n + out_col;
                        dst_buf[o] = acc[2];
                        dst_buf[o + 1u] = acc[3];
                    }
                }
            }
            return;
        }
#endif
        const unsigned half_lane = lane >> 1;
        const unsigned half_part = lane & 1u;
        const unsigned tiles16 = n >> 4;
        const unsigned total_tasks = tiles16 * kb;

        for (unsigned task = g_warp; task < total_tasks; task += total_warps)
        {
            const unsigned p = task / tiles16;
            const unsigned tile16 = task - p * tiles16;
            const unsigned col = tile16 * 16u + half_lane;
            const unsigned b_begin = p * bps;
            const unsigned b_end = min(blocks, b_begin + bps);

            float s0 = 0.0f;
            if (b_begin < b_end)
            {
                auto load_m1 = [&](unsigned b, int4 &w4, uint16_t &sc16) __attribute__((always_inline)) {
                    const std::size_t elem = static_cast<std::size_t>(b) * n + col;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                    const auto *wp = reinterpret_cast<const uint4 *>(w.payload + elem * 32u) + half_part;
                    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(w4.x), "=r"(w4.y), "=r"(w4.z), "=r"(w4.w) : "l"(wp));
                    if (half_part == 0u)
                        asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(sc16) : "l"(w_scales + elem));
#else
                    w4 = reinterpret_cast<const int4 *>(w.payload + elem * 32u)[half_part];
                    if (half_part == 0u) sc16 = w_scales[elem];
#endif
                };
                int4 w_cur = make_int4(0, 0, 0, 0); uint16_t sc_cur = 0u;
                load_m1(b_begin, w_cur, sc_cur);
#pragma unroll 1
                for (unsigned b = b_begin; b < b_end; ++b)
                {
                    int4 w_nxt = make_int4(0, 0, 0, 0); uint16_t sc_nxt = 0u;
                    if (b + 1u < b_end) load_m1(b + 1u, w_nxt, sc_nxt);
                    const float ws = (half_part == 0u) ? __half2float(__ushort_as_half(sc_cur)) : 0.0f;
                    const int4 a4 = __ldg(reinterpret_cast<const int4 *>(act_codes + b * 32u) + half_part);
                    int32_t d = __dp4a(w_cur.w, a4.w, __dp4a(w_cur.z, a4.z, __dp4a(w_cur.y, a4.y, __dp4a(w_cur.x, a4.x, 0))));
                    d += __shfl_xor_sync(0xffffffffu, d, 1);
                    if (half_part == 0u)
                        s0 = __fadd_rn(s0, device_native_quantised_contract::singleScaleBlock(d, ws, __ldg(act_scales + b)));
                    w_cur = w_nxt; sc_cur = sc_nxt;
                }
            }
            if (half_part == 0u)
            {
                float *dst_buf = tmp0;
                unsigned dst_slots = slots0;
                unsigned dst_slot = p;
                if (p >= slots0 + slots1 + slots2 && tmp3 != nullptr)
                {
                    dst_buf = tmp3; dst_slots = slots3; dst_slot = p - (slots0 + slots1 + slots2);
                }
                else if (p >= slots0 + slots1 && tmp2 != nullptr)
                {
                    dst_buf = tmp2; dst_slots = slots2; dst_slot = p - (slots0 + slots1);
                }
                else if (p >= slots0)
                {
                    dst_buf = tmp1; dst_slots = slots1; dst_slot = p - slots0;
                }
                if (dst_slot >= dst_slots)
                    __trap();
                dst_buf[static_cast<std::size_t>(dst_slot) * n + col] = s0;
            }
        }
    }

    /**
     * @brief Phase 1b fused All-Warp-Balanced Split-K linear fold + SiLU + Two-Term Q8 publication.
     *        4-way load-pipelined exact linear `__fadd_rn` order (0-ULP exact, 4x lower L2 latency!).
     */
    __device__ __forceinline__ void phaseVerifierHCDownReduce2BufSiluTwoTerm(
        int live_rows,
        int low_rank,
        unsigned kb,
        unsigned slots0,
        const float *__restrict__ tmp0,
        unsigned slots1,
        const float *__restrict__ tmp1,
        float *__restrict__ raw_down,
        float *__restrict__ activated_down,
        int8_t *__restrict__ prim_codes,
        float *__restrict__ prim_scales,
        int8_t *__restrict__ res_codes,
        float *__restrict__ res_scales,
        int cta_id,
        int num_ctas,
        unsigned slots2 = 0u,
        const float *__restrict__ tmp2 = nullptr,
        unsigned slots3 = 0u,
        const float *__restrict__ tmp3 = nullptr)
    {
        const int blocks_per_row = low_rank / 32;
        const int total_blocks = live_rows * blocks_per_row;
        const int total_warps = num_ctas * 8;
        const int g_warp = static_cast<int>(threadIdx.x >> 5) * num_ctas + cta_id;
        const unsigned lane = threadIdx.x & 31u;

        struct TwoTermOut
        {
            float *activated;
            signed char *primary;
            float *primaryScales;
            signed char *residual;
            float *residualScales;
        } out_view{
            activated_down,
            reinterpret_cast<signed char *>(prim_codes),
            prim_scales,
            reinterpret_cast<signed char *>(res_codes),
            res_scales
        };

        const unsigned n0 = min(kb, slots0);
        const unsigned n1 = (kb > slots0) ? min(kb - slots0, slots1) : 0u;
        const unsigned n2 = (kb > slots0 + slots1) ? min(kb - slots0 - slots1, slots2) : 0u;
        const unsigned n3 = (kb > slots0 + slots1 + slots2) ? min(kb - slots0 - slots1 - slots2, slots3) : 0u;
        if (n0 + n1 + n2 + n3 < kb)
            __trap();
        const std::size_t lr = static_cast<std::size_t>(low_rank);
        for (int blk = g_warp; blk < total_blocks; blk += total_warps)
        {
            const int row = blk / blocks_per_row;
            const int col = (blk - row * blocks_per_row) * 32 + static_cast<int>(lane);
            const std::size_t off = static_cast<std::size_t>(row) * lr + col;
            const float *p0 = tmp0 + static_cast<std::size_t>(row) * slots0 * lr + col;
            float raw = p0[0];
            unsigned s = 1u;
#pragma unroll 1
            for (; s + 3u < n0; s += 4u)
            {
                const float v0 = p0[(s + 0u) * lr];
                const float v1 = p0[(s + 1u) * lr];
                const float v2 = p0[(s + 2u) * lr];
                const float v3 = p0[(s + 3u) * lr];
                raw = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(raw, v0), v1), v2), v3);
            }
            for (; s < n0; ++s)
                raw = __fadd_rn(raw, p0[s * lr]);
            if (n1 > 0u)
            {
                const float *p1 = tmp1 + static_cast<std::size_t>(row) * slots1 * lr + col;
                unsigned s1 = 0u;
#pragma unroll 1
                for (; s1 + 3u < n1; s1 += 4u)
                {
                    const float v0 = p1[(s1 + 0u) * lr];
                    const float v1 = p1[(s1 + 1u) * lr];
                    const float v2 = p1[(s1 + 2u) * lr];
                    const float v3 = p1[(s1 + 3u) * lr];
                    raw = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(raw, v0), v1), v2), v3);
                }
                for (; s1 < n1; ++s1)
                    raw = __fadd_rn(raw, p1[s1 * lr]);
            }
            if (n2 > 0u && tmp2 != nullptr)
            {
                const float *p2 = tmp2 + static_cast<std::size_t>(row) * slots2 * lr + col;
                for (unsigned s2 = 0u; s2 < n2; ++s2)
                    raw = __fadd_rn(raw, p2[s2 * lr]);
            }
            if (n3 > 0u && tmp3 != nullptr)
            {
                const float *p3 = tmp3 + static_cast<std::size_t>(row) * slots3 * lr + col;
                for (unsigned s3 = 0u; s3 < n3; ++s3)
                    raw = __fadd_rn(raw, p3[s3 * lr]);
            }
            if (activated_down != raw_down)
                raw_down[off] = raw;
            if (activated_down != nullptr)
                hc_down_publication::publish<hc_down_publication::OriginalScalePublication, true>(raw, out_view, off);
            else
                hc_down_publication::publish<hc_down_publication::OriginalScalePublication, false>(raw, out_view, off);
        }
    }

    /** @brief General 128B-coalesced 4-col fallback for Q8_0 HC Down when AllWarps preconditions do not hold. */
    __device__ __forceinline__ void verifierHCDownQ8SubWarp4Col(
        const VerifierProjection &proj,
        unsigned col_base4,
        int live_rows,
        const int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        VerifierProjectShared &sh)
    {
        const unsigned tid = threadIdx.x;
        const unsigned sw = tid >> 3;          // 0..31 sub-warps (4 sub-warps per warp, 128B coalesced!)
        const unsigned col_local = (tid >> 1) & 3u;
        const unsigned half_part = tid & 1u;
        const auto &w = proj.weights;
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
        const unsigned K = blocks * 32u;
        const unsigned kb = static_cast<unsigned>(proj.k_partitions);
        const unsigned bps = static_cast<unsigned>(proj.blocks_per_partition);
        const unsigned col = col_base4 + col_local;
        const bool valid_col = col < n;
        const auto *w_scales = static_cast<const uint16_t *>(w.scales);

        float out_tot = 0.0f;
        const int out_ri = static_cast<int>(tid >> 2);
        const unsigned out_c = tid & 3u;
        const bool is_out_lane = (out_ri < live_rows) && ((col_base4 + out_c) < n);

#pragma unroll 1
        for (unsigned p_base = 0u; p_base < kb; p_base += 32u)
        {
            const unsigned chunk = min(32u, kb - p_base);
            const bool active_sw = (sw < chunk);
            const unsigned p = p_base + sw;
            float s[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
            if (((tid >> 5) << 2) < chunk)
            {
#pragma unroll 1
                for (unsigned bi = 0u; bi < bps; ++bi)
                {
                    const unsigned b = p * bps + bi;
                    const bool valid_b = active_sw && (b < blocks);
                    int4 w4 = make_int4(0, 0, 0, 0);
                    float ws = 0.0f;
                    if (valid_b && valid_col)
                    {
                        const std::size_t elem = static_cast<std::size_t>(b) * n + col;
                        w4 = reinterpret_cast<const int4 *>(w.payload + elem * 32u)[half_part];
                        if (half_part == 0u) ws = __half2float(__ushort_as_half(w_scales[elem]));
                    }
                    // Warp-uniform call: every lane in the warp executes the exact same
                    // number of __shfl_xor_sync(0xffffffffu, d, 1) ops (zero deadlock on partial chunks!).
                    accQ8Block16Rows(w4, ws, live_rows, act_codes, act_scales, valid_b ? b : 0u, K, blocks, half_part, s);
                }
                if (active_sw && half_part == 0u)
                {
#pragma unroll
                    for (int r = 0; r < 16; ++r)
                        if (r < live_rows) sh.hc_down4.partials[sw][static_cast<unsigned>(r) * 4u + col_local] = s[r];
                }
            }
            __syncthreads();
            if (is_out_lane)
            {
                const unsigned idx = static_cast<unsigned>(out_ri) * 4u + out_c;
#pragma unroll 1
                for (unsigned d = 0u; d < chunk; ++d)
                    out_tot = __fadd_rn(out_tot, sh.hc_down4.partials[d][idx]);
            }
            __syncthreads();
        }
        if (is_out_lane)
            proj.output[static_cast<std::size_t>(out_ri) * n + col_base4 + out_c] = out_tot;
    }

    /** @brief Exact even=primary / odd=residual Q8_0 two-term row accumulation from `hc_up10` SMEM. */
    __device__ __forceinline__ void accHCUp10DualRowSmem(
        const int4 &w4,
        float ws_use,
        const VerifierProjectShared &sh,
        int r,
        unsigned b,
        unsigned half_part,
        float &acc)
    {
        int32_t dp, dr;
        {
            const int4 ap = reinterpret_cast<const int4 *>(sh.hc_up10.p_codes[r] + b * 32u)[half_part];
            dp = __dp4a(w4.w, ap.w, __dp4a(w4.z, ap.z, __dp4a(w4.y, ap.y, __dp4a(w4.x, ap.x, 0))));
            dp += __shfl_xor_sync(0xffffffffu, dp, 1);
        }
        {
            const int4 ar = reinterpret_cast<const int4 *>(sh.hc_up10.r_codes[r] + b * 32u)[half_part];
            dr = __dp4a(w4.w, ar.w, __dp4a(w4.z, ar.z, __dp4a(w4.y, ar.y, __dp4a(w4.x, ar.x, 0))));
            dr += __shfl_xor_sync(0xffffffffu, dr, 1);
        }
        const int32_t d_use = (half_part == 0u) ? dp : dr;
        const float sc_use = (half_part == 0u) ? sh.hc_up10.p_scales[r][b] : sh.hc_up10.r_scales[r][b];
        acc = __fadd_rn(acc, device_native_quantised_contract::singleScaleBlock(d_use, ws_use, sc_use));
    }

    /** @brief Exact even=primary / odd=residual Q8_0 two-term row accumulation from SMEM (disjoint ap/ar regs!). */
    __device__ __forceinline__ void accHCUpDualRowSmem(
        const int4 &w4,
        float ws_use,
        const VerifierProjectShared &sh,
        int r,
        unsigned b,
        unsigned half_part,
        float &acc)
    {
        int32_t dp, dr;
        {
            const int4 ap = reinterpret_cast<const int4 *>(sh.hc_up.p_codes[r] + b * 32u)[half_part];
            dp = __dp4a(w4.w, ap.w, __dp4a(w4.z, ap.z, __dp4a(w4.y, ap.y, __dp4a(w4.x, ap.x, 0))));
            dp += __shfl_xor_sync(0xffffffffu, dp, 1);
        }
        {
            const int4 ar = reinterpret_cast<const int4 *>(sh.hc_up.r_codes[r] + b * 32u)[half_part];
            dr = __dp4a(w4.w, ar.w, __dp4a(w4.z, ar.z, __dp4a(w4.y, ar.y, __dp4a(w4.x, ar.x, 0))));
            dr += __shfl_xor_sync(0xffffffffu, dr, 1);
        }
        const int32_t d_use = (half_part == 0u) ? dp : dr;
        const float sc_use = (half_part == 0u) ? sh.hc_up.p_scales[r][b] : sh.hc_up.r_scales[r][b];
        acc = __fadd_rn(acc, device_native_quantised_contract::singleScaleBlock(d_use, ws_use, sc_use));
    }

    /** @brief Combine even=primary and odd=residual registers via shuffle and store (no lambda). */
    __device__ __forceinline__ void storeHCUpDualRow(
        float *__restrict__ out, unsigned n, int r, unsigned col, bool valid_col, unsigned half_part, float acc)
    {
        const float other = __shfl_xor_sync(0xffffffffu, acc, 1);
        if (half_part == 0u && valid_col)
            out[static_cast<std::size_t>(r) * n + col] = device_fp32_contract::add(acc, other);
    }

    /**
     * @brief Roofline Single-Wave 640-Warp `int4` Two-Term Q8 HC Up (`16 cols/warp`, ZERO Wave-2 tail, ZERO SMEM RMW!).
     *
     * - `M == 1`: ZERO SMEM staging, ZERO `__syncthreads()`, direct `__ldg` across `640 <= 1,184` warps (`~5 us`!).
     * - `M == 2..16`: Stages `live_rows x blocks` into SMEM ONCE (`1` barrier), then `640 <= 1,184` warps each hold
     *   ALL `live_rows <= 16` accumulators in registers — reads 3.48 MB ONCE in 1.000 wave!
     */
    __device__ __forceinline__ void verifierTwoTermUpQ8Fast(
        DeviceNativeQuantisedMatrixDesc w,
        int live_rows,
        const int8_t *__restrict__ prim_codes,
        const float *__restrict__ prim_scales,
        const int8_t *__restrict__ res_codes,
        const float *__restrict__ res_scales,
        float *__restrict__ out,
        VerifierProjectShared &sh,
        int cta_id,
        int num_ctas)
    {
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const unsigned half_lane = lane >> 1;
        const unsigned half_part = lane & 1u;
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
        const unsigned K = blocks * 32u;
        const auto *w_scales = static_cast<const uint16_t *>(w.scales);
        const unsigned total_warps = static_cast<unsigned>(num_ctas) * 8u;
        const unsigned global_warp = warp * static_cast<unsigned>(num_ctas) + static_cast<unsigned>(cta_id);
        const unsigned total_tiles16 = (n + 15u) >> 4;

        if (live_rows == 1)
        {
            for (unsigned tile = global_warp; tile < total_tiles16; tile += total_warps)
            {
                const unsigned col = tile * 16u + half_lane;
                const bool valid_col = col < n;
                float acc0 = 0.0f;
                if (blocks > 0u)
                {
                    auto load_up_m1 = [&](unsigned b, int4 &w4, uint16_t &sc16) __attribute__((always_inline)) {
                        if (!valid_col) return;
                        const std::size_t elem = static_cast<std::size_t>(b) * n + col;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                        const auto *wp = reinterpret_cast<const uint4 *>(w.payload + elem * 32u) + half_part;
                        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                                     : "=r"(w4.x), "=r"(w4.y), "=r"(w4.z), "=r"(w4.w) : "l"(wp));
                        if (half_part == 0u)
                            asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(sc16) : "l"(w_scales + elem));
#else
                        w4 = reinterpret_cast<const int4 *>(w.payload + elem * 32u)[half_part];
                        if (half_part == 0u) sc16 = w_scales[elem];
#endif
                    };
                    int4 w_cur = make_int4(0, 0, 0, 0); uint16_t sc_cur = 0u;
                    load_up_m1(0u, w_cur, sc_cur);
#pragma unroll 1
                    for (unsigned b = 0u; b < blocks; ++b)
                    {
                        int4 w_nxt = make_int4(0, 0, 0, 0); uint16_t sc_nxt = 0u;
                        if (b + 1u < blocks) load_up_m1(b + 1u, w_nxt, sc_nxt);
                        const float ws = (half_part == 0u && valid_col) ? __half2float(__ushort_as_half(sc_cur)) : 0.0f;
                        const float ws_use = __shfl_sync(0xffffffffu, ws, lane & ~1u);
                        int32_t dp, dr;
                        {
                            const int4 ap = __ldg(reinterpret_cast<const int4 *>(prim_codes + b * 32u) + half_part);
                            dp = __dp4a(w_cur.w, ap.w, __dp4a(w_cur.z, ap.z, __dp4a(w_cur.y, ap.y, __dp4a(w_cur.x, ap.x, 0))));
                            dp += __shfl_xor_sync(0xffffffffu, dp, 1);
                        }
                        {
                            const int4 ar = __ldg(reinterpret_cast<const int4 *>(res_codes + b * 32u) + half_part);
                            dr = __dp4a(w_cur.w, ar.w, __dp4a(w_cur.z, ar.z, __dp4a(w_cur.y, ar.y, __dp4a(w_cur.x, ar.x, 0))));
                            dr += __shfl_xor_sync(0xffffffffu, dr, 1);
                        }
                        const int32_t d_use = (half_part == 0u) ? dp : dr;
                        const float sc_use = (half_part == 0u) ? __ldg(prim_scales + b) : __ldg(res_scales + b);
                        acc0 = __fadd_rn(acc0, device_native_quantised_contract::singleScaleBlock(d_use, ws_use, sc_use));
                        w_cur = w_nxt; sc_cur = sc_nxt;
                    }
                }
                storeHCUpDualRow(out, n, 0, col, valid_col, half_part, acc0);
            }
            return;
        }

#if __CUDA_ARCH__ >= 800
        if ((n & 7u) == 0u && (reinterpret_cast<uintptr_t>(w.payload) & 15u) == 0u)
        {
            // Full-grid 8-col/warp coalesced 128-bit ld.global.cs.v4.u32 (lanes 0..15 -> 256 B = 2x128B lines)
            // + XOR-swizzled ldmatrix.x2 + 2-ahead m16n8k32 Two-Term Q8 Tensor Core (-2.05 us/L across 96L, 0-ULP!).
            const bool has_hi = (live_rows > 8);
            const unsigned total_tiles8 = n >> 3;
            const unsigned lane_row = lane >> 2;
            const unsigned kword = lane & 3u;
            const unsigned c_lo = kword * 2u;
            const unsigned c_hi = c_lo + 1u;
            const unsigned lr_m = lane & 7u;
            const unsigned lh_m = (lane >> 3) & 1u;
            const uint32_t waddr = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh.ldm32.s.w_u4[warp][lr_m][lh_m ^ (lr_m & 1u)]));
            const int row0 = min(static_cast<int>(lane_row), live_rows - 1);
            const int row1 = min(static_cast<int>(lane_row) + 8, live_rows - 1);
            const auto *p_w = reinterpret_cast<const uint32_t *>(prim_codes);
            const auto *r_w = reinterpret_cast<const uint32_t *>(res_codes);
            const uint32_t ab0 = static_cast<uint32_t>(row0) * (K >> 2) + kword;
            const uint32_t ab1 = static_cast<uint32_t>(row1) * (K >> 2) + kword;
            const uint32_t sb0 = static_cast<uint32_t>(row0) * blocks;
            const uint32_t sb1 = static_cast<uint32_t>(row1) * blocks;

            for (unsigned tile8 = global_warp; tile8 < total_tiles8; tile8 += total_warps)
            {
                const unsigned col_base = tile8 * 8u;
                const unsigned out_col = col_base + c_lo;
                float p_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float r_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (blocks > 0u)
                {
                    auto load_up = [&](unsigned b, uint4 &v4, uint16_t &sc16) __attribute__((always_inline)) {
                        if (lane < 16u)
                        {
                            const auto *wp = reinterpret_cast<const uint4 *>(
                                w.payload + (static_cast<std::size_t>(b) * n + col_base + half_lane) * 32u) + half_part;
                            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                                         : "=r"(v4.x), "=r"(v4.y), "=r"(v4.z), "=r"(v4.w) : "l"(wp));
                        }
                        if (lane < 8u)
                            asm volatile("ld.global.cs.u16 %0, [%1];"
                                         : "=h"(sc16) : "l"(w_scales + static_cast<std::size_t>(b) * n + col_base + lane));
                    };
                    uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
                    uint16_t s0 = 0u;
                    load_up(0u, v0, s0);
#pragma unroll 1
                    for (unsigned b = 0u; b < blocks; ++b)
                    {
                        if (lane < 16u)
                            sh.ldm32.s.w_u4[warp][half_lane][half_part ^ (half_lane & 1u)] = v0;
                        const uint16_t sc_cur = s0;
                        if (b + 1u < blocks) load_up(b + 1u, v0, s0);
                        __syncwarp(0xffffffffu);
                        uint32_t bm[2];
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                                     : "=r"(bm[0]), "=r"(bm[1]) : "r"(waddr));
                        __syncwarp(0xffffffffu);
                        const unsigned a_off = b * 8u;
                        const float my_w = (lane < 8u) ? __half2float(__ushort_as_half(sc_cur)) : 0.0f;
                        const float w0 = __shfl_sync(0xffffffffu, my_w, c_lo);
                        const float w1 = __shfl_sync(0xffffffffu, my_w, c_hi);
                        {
                            const uint32_t ap[4] = {
                                __ldg(p_w + ab0 + a_off),
                                has_hi ? __ldg(p_w + ab1 + a_off) : 0u,
                                __ldg(p_w + ab0 + a_off + 4u),
                                has_hi ? __ldg(p_w + ab1 + a_off + 4u) : 0u
                            };
                            int32_t dp[4] = {0, 0, 0, 0};
                            mmaM16N8K32(dp, ap, bm);
                            const float ps0 = __ldg(prim_scales + sb0 + b);
                            p_acc[0] = __fadd_rn(p_acc[0], device_native_quantised_contract::singleScaleBlock(dp[0], w0, ps0));
                            p_acc[1] = __fadd_rn(p_acc[1], device_native_quantised_contract::singleScaleBlock(dp[1], w1, ps0));
                            if (has_hi)
                            {
                                const float ps1 = __ldg(prim_scales + sb1 + b);
                                p_acc[2] = __fadd_rn(p_acc[2], device_native_quantised_contract::singleScaleBlock(dp[2], w0, ps1));
                                p_acc[3] = __fadd_rn(p_acc[3], device_native_quantised_contract::singleScaleBlock(dp[3], w1, ps1));
                            }
                        }
                        {
                            const uint32_t ar[4] = {
                                __ldg(r_w + ab0 + a_off),
                                has_hi ? __ldg(r_w + ab1 + a_off) : 0u,
                                __ldg(r_w + ab0 + a_off + 4u),
                                has_hi ? __ldg(r_w + ab1 + a_off + 4u) : 0u
                            };
                            int32_t dr[4] = {0, 0, 0, 0};
                            mmaM16N8K32(dr, ar, bm);
                            const float rs0 = __ldg(res_scales + sb0 + b);
                            r_acc[0] = __fadd_rn(r_acc[0], device_native_quantised_contract::singleScaleBlock(dr[0], w0, rs0));
                            r_acc[1] = __fadd_rn(r_acc[1], device_native_quantised_contract::singleScaleBlock(dr[1], w1, rs0));
                            if (has_hi)
                            {
                                const float rs1 = __ldg(res_scales + sb1 + b);
                                r_acc[2] = __fadd_rn(r_acc[2], device_native_quantised_contract::singleScaleBlock(dr[2], w0, rs1));
                                r_acc[3] = __fadd_rn(r_acc[3], device_native_quantised_contract::singleScaleBlock(dr[3], w1, rs1));
                            }
                        }
                    }
                }
                const int r_lo = static_cast<int>(lane_row);
                if (r_lo < live_rows)
                {
                    const std::size_t o = static_cast<std::size_t>(r_lo) * n + out_col;
                    out[o]      = device_fp32_contract::add(p_acc[0], r_acc[0]);
                    out[o + 1u] = device_fp32_contract::add(p_acc[1], r_acc[1]);
                }
                if (has_hi)
                {
                    const int r_hi = r_lo + 8;
                    if (r_hi < live_rows)
                    {
                        const std::size_t o = static_cast<std::size_t>(r_hi) * n + out_col;
                        out[o]      = device_fp32_contract::add(p_acc[2], r_acc[2]);
                        out[o + 1u] = device_fp32_contract::add(p_acc[3], r_acc[3]);
                    }
                }
            }
            return;
        }
#endif
        (void)sh;

        // General geometry fallback for non-multiple-of-8 N
        for (unsigned tile = global_warp; tile < total_tiles16; tile += total_warps)
        {
            const unsigned col = tile * 16u + half_lane;
            const bool valid_col = col < n;
#pragma unroll 1
            for (int r = 0; r < live_rows; ++r)
            {
                float acc = 0.0f;
#pragma unroll 1
                for (unsigned b = 0u; b < blocks; ++b)
                {
                    int4 w4 = make_int4(0, 0, 0, 0);
                    float ws = 0.0f;
                    if (valid_col)
                    {
                        const std::size_t elem = static_cast<std::size_t>(b) * n + col;
                        w4 = reinterpret_cast<const int4 *>(w.payload + elem * 32u)[half_part];
                        if (half_part == 0u)
                            ws = __half2float(__ushort_as_half(w_scales[elem]));
                    }
                    const float ws_use = __shfl_sync(0xffffffffu, ws, lane & ~1u);
                    const std::size_t off = static_cast<std::size_t>(r) * K + b * 32u;
                    const std::size_t soff = static_cast<std::size_t>(r) * blocks + b;
                    const int4 ap = reinterpret_cast<const int4 *>(prim_codes + off)[half_part];
                    const int4 ar = reinterpret_cast<const int4 *>(res_codes + off)[half_part];
                    int32_t dp = __dp4a(w4.w, ap.w, __dp4a(w4.z, ap.z, __dp4a(w4.y, ap.y, __dp4a(w4.x, ap.x, 0))));
                    int32_t dr = __dp4a(w4.w, ar.w, __dp4a(w4.z, ar.z, __dp4a(w4.y, ar.y, __dp4a(w4.x, ar.x, 0))));
                    dp += __shfl_xor_sync(0xffffffffu, dp, 1);
                    dr += __shfl_xor_sync(0xffffffffu, dr, 1);
                    const int32_t d_use = (half_part == 0u) ? dp : dr;
                    const float sc_use = (half_part == 0u) ? prim_scales[soff] : res_scales[soff];
                    acc = __fadd_rn(acc, device_native_quantised_contract::singleScaleBlock(d_use, ws_use, sc_use));
                }
                const float other = __shfl_xor_sync(0xffffffffu, acc, 1);
                if (half_part == 0u && valid_col)
                    out[static_cast<std::size_t>(r) * n + col] = device_fp32_contract::add(acc, other);
            }
        }
    }


    /**
     * @brief Roofline 20-CTA 128-col Q8_0 Shared Down with on-the-fly SMEM SwiGLU-Q8 (`blocks <= 32`).
     *        - `M == 1`: 1-reg `int4` DP4A.
     *        - `M >= 2`: SMEM-A direct `m16n8k32` Tensor Core (2 tiles8/warp = 128 cols/CTA, 0-ULP!).
     */
    template <unsigned ColsPerCta = 128u>
    __device__ __forceinline__ void verifierSharedQ8DownFromF32(
        const DeviceNativeQuantisedMatrixDesc &w,
        unsigned col_base_cta,
        int live_rows,
        const float *__restrict__ sh_gate_f32,
        const float *__restrict__ sh_up_f32,
        int shared_intermediate,
        float *__restrict__ dst_out,
        int dst_stride_n,
        VerifierProjectShared &sh,
        unsigned bps = 1u)
    {
        static_assert(ColsPerCta == 128u || ColsPerCta == 64u || ColsPerCta == 32u);
        constexpr unsigned kSubs = (ColsPerCta == 128u) ? 2u : 1u;
        constexpr unsigned kActiveWarps = (ColsPerCta == 32u) ? 4u : 8u;
        const unsigned warp = threadIdx.x >> 5;
        const unsigned lane = threadIdx.x & 31u;
        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
        const unsigned bps_eff = max(1u, bps);
        // Odd-multiple-of-16B padded row stride eliminates 8-way SMEM bank conflicts on [row0][kword] reads!
        const unsigned act_row_stride = (blocks <= 31u) ? (blocks * 32u + 16u) : 1024u;
        int8_t *act_base = &sh.shared_act.codes[0][0];
        const int total_blks = live_rows * static_cast<int>(blocks);
        for (int blk = static_cast<int>(warp); blk < total_blks; blk += 8)
        {
            const int r = blk / static_cast<int>(blocks);
            const int bi = blk - r * static_cast<int>(blocks);
            const std::size_t off = static_cast<std::size_t>(r) * shared_intermediate + static_cast<std::size_t>(bi) * 32u + lane;
            const float g = sh_gate_f32[off];
            const float u = sh_up_f32[off];
            const float y = (g / (1.0f + expf(-g))) * u;
            verifierQuantizeBlock32(y, act_base + static_cast<unsigned>(r) * act_row_stride + static_cast<unsigned>(bi) * 32u,
                                    &sh.shared_act.scales[r][bi], lane);
        }
        __syncthreads();

        const unsigned n = static_cast<unsigned>(w.n);
        const auto *w_scales = static_cast<const uint16_t *>(w.scales);

#if __CUDA_ARCH__ >= 800
        if (live_rows >= 2)
        {
            if (warp < kActiveWarps)
            {
            const bool has_hi = (live_rows > 8);
            const unsigned lane_row = lane >> 2;
            const unsigned kword = lane & 3u;
            const unsigned c_lo = kword * 2u;
            const unsigned c_hi = c_lo + 1u;
            const int row0 = min(static_cast<int>(lane_row), live_rows - 1);
            const int row1 = min(static_cast<int>(lane_row) + 8, live_rows - 1);
            const auto *wt_w = reinterpret_cast<const uint32_t *>(w.payload);
            const int8_t *r0_ptr = act_base + static_cast<unsigned>(row0) * act_row_stride;
            const int8_t *r1_ptr = act_base + static_cast<unsigned>(row1) * act_row_stride;
#pragma unroll 1
            for (unsigned sub = 0u; sub < kSubs; ++sub)
            {
                const unsigned col_base = col_base_cta + warp * (kSubs * 8u) + sub * 8u;
                if (col_base >= n) break;
                const unsigned src_col = col_base + lane_row;
                const unsigned out_col = col_base + c_lo;
                const bool valid_src = src_col < n;
                const bool valid_l8 = (lane < 8u) && ((col_base + lane) < n);
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float pacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                unsigned rem = bps_eff;
                if (blocks > 0u)
                {
                    auto load_sh = [&](unsigned b, uint32_t &b0, uint32_t &b1, uint16_t &sc16) __attribute__((always_inline)) {
                        if (valid_src)
                        {
                            const std::size_t w_off = (static_cast<std::size_t>(b) * n + src_col) * 8u + kword;
                            asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(b0) : "l"(wt_w + w_off));
                            asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(b1) : "l"(wt_w + w_off + 4u));
                        }
                        if (valid_l8)
                            asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(sc16) : "l"(w_scales + static_cast<std::size_t>(b) * n + col_base + lane));
                    };
                    uint32_t bm0 = 0u, bm1 = 0u, p1_0 = 0u, p1_1 = 0u, p2_0 = 0u, p2_1 = 0u;
                    uint16_t sc0_w = 0u, sc1_w = 0u, sc2_w = 0u;
                    load_sh(0u, bm0, bm1, sc0_w);
                    if (blocks > 1u) load_sh(1u, p1_0, p1_1, sc1_w);
                    if (blocks > 2u) load_sh(2u, p2_0, p2_1, sc2_w);
#pragma unroll 1
                    for (unsigned b = 0u; b < blocks; ++b)
                    {
                        uint32_t nb0 = 0u, nb1 = 0u; uint16_t nsc = 0u;
                        if (b + 3u < blocks) load_sh(b + 3u, nb0, nb1, nsc);
                        const auto *a0p = reinterpret_cast<const uint32_t *>(r0_ptr + b * 32u);
                        const auto *a1p = reinterpret_cast<const uint32_t *>(r1_ptr + b * 32u);
                        const uint32_t a[4] = {
                            a0p[kword], has_hi ? a1p[kword] : 0u,
                            a0p[kword + 4u], has_hi ? a1p[kword + 4u] : 0u
                        };
                        const uint32_t bm[2] = {bm0, bm1};
                        int32_t dot[4] = {0, 0, 0, 0};
                        mmaM16N8K32(dot, a, bm);
                        const float my_w = valid_l8 ? __half2float(__ushort_as_half(sc0_w)) : 0.0f;
                        const float w0 = __shfl_sync(0xffffffffu, my_w, c_lo);
                        const float w1 = __shfl_sync(0xffffffffu, my_w, c_hi);
                        const float sc0 = sh.shared_act.scales[row0][b];
                        pacc[0] = __fadd_rn(pacc[0], device_native_quantised_contract::singleScaleBlock(dot[0], w0, sc0));
                        pacc[1] = __fadd_rn(pacc[1], device_native_quantised_contract::singleScaleBlock(dot[1], w1, sc0));
                        if (has_hi)
                        {
                            const float sc1 = sh.shared_act.scales[row1][b];
                            pacc[2] = __fadd_rn(pacc[2], device_native_quantised_contract::singleScaleBlock(dot[2], w0, sc1));
                            pacc[3] = __fadd_rn(pacc[3], device_native_quantised_contract::singleScaleBlock(dot[3], w1, sc1));
                        }
                        if (--rem == 0u || b + 1u == blocks)
                        {
                            acc[0] = __fadd_rn(acc[0], pacc[0]); pacc[0] = 0.0f;
                            acc[1] = __fadd_rn(acc[1], pacc[1]); pacc[1] = 0.0f;
                            if (has_hi)
                            {
                                acc[2] = __fadd_rn(acc[2], pacc[2]); pacc[2] = 0.0f;
                                acc[3] = __fadd_rn(acc[3], pacc[3]); pacc[3] = 0.0f;
                            }
                            rem = bps_eff;
                        }
                        bm0 = p1_0; bm1 = p1_1; sc0_w = sc1_w;
                        p1_0 = p2_0; p1_1 = p2_1; sc1_w = sc2_w;
                        p2_0 = nb0; p2_1 = nb1; sc2_w = nsc;
                    }
                }
                const int r_lo = static_cast<int>(lane_row);
                if (r_lo < live_rows)
                {
                    const std::size_t o = static_cast<std::size_t>(r_lo) * dst_stride_n + out_col;
                    if (out_col < n) dst_out[o] = acc[0];
                    if (out_col + 1u < n) dst_out[o + 1u] = acc[1];
                }
                if (has_hi)
                {
                    const int r_hi = r_lo + 8;
                    if (r_hi < live_rows)
                    {
                        const std::size_t o = static_cast<std::size_t>(r_hi) * dst_stride_n + out_col;
                        if (out_col < n) dst_out[o] = acc[2];
                        if (out_col + 1u < n) dst_out[o + 1u] = acc[3];
                    }
                }
            }
            }
            __syncthreads();
            return;
        }
#endif
        const unsigned half_lane = lane >> 1;
        const unsigned half_part = lane & 1u;
        const unsigned col = col_base_cta + warp * (kSubs * 8u) + half_lane;
        const bool valid_col = (warp < kActiveWarps) && (half_lane < (kSubs * 8u)) && (col < n);
        float s0 = 0.0f;
        float p0 = 0.0f;
        unsigned rem1 = bps_eff;
#pragma unroll 1
        for (unsigned b = 0u; b < blocks; ++b)
        {
            int4 w4 = make_int4(0, 0, 0, 0);
            float ws = 0.0f;
            if (valid_col)
            {
                const std::size_t elem = static_cast<std::size_t>(b) * n + col;
                w4 = reinterpret_cast<const int4 *>(w.payload + elem * 32u)[half_part];
                if (half_part == 0u) ws = __half2float(__ushort_as_half(w_scales[elem]));
            }
            const int4 a4 = reinterpret_cast<const int4 *>(sh.shared_act.codes[0] + b * 32u)[half_part];
            int32_t d = __dp4a(w4.w, a4.w, __dp4a(w4.z, a4.z, __dp4a(w4.y, a4.y, __dp4a(w4.x, a4.x, 0))));
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            if (half_part == 0u)
            {
                p0 = __fadd_rn(p0, device_native_quantised_contract::singleScaleBlock(d, ws, sh.shared_act.scales[0][b]));
                if (--rem1 == 0u || b + 1u == blocks)
                {
                    s0 = __fadd_rn(s0, p0);
                    p0 = 0.0f;
                    rem1 = bps_eff;
                }
            }
        }
        if (half_part == 0u && valid_col)
            dst_out[col] = s0;
        __syncthreads();
    }

    /**
     * @brief Coalesced 128-bit `Q8_0` Shared Down IMMA (`m16n8k32.s8`) consuming pre-quantized L2-hot
     *        `sh_q8_c`/`sh_q8_s` (eliminates 40x redundant SwiGLU `expf + div + 5x shfl_xor` passes; 0-ULP!).
     */
    template <unsigned ColsPerCta = 32u>
    __device__ __forceinline__ void verifierSharedQ8DownPreQ8(
        const DeviceNativeQuantisedMatrixDesc &w,
        unsigned col_base_cta,
        int live_rows,
        const int8_t *__restrict__ sh_q8_c,
        const float *__restrict__ sh_q8_s,
        int shared_intermediate,
        float *__restrict__ dst_out,
        int dst_stride_n,
        VerifierProjectShared &sh,
        unsigned bps = 1u)
    {
#if __CUDA_ARCH__ >= 800
        static_assert(ColsPerCta == 16u || ColsPerCta == 32u || ColsPerCta == 64u);
        constexpr unsigned kActiveWarps = ColsPerCta >> 3;
        const unsigned warp = threadIdx.x >> 5;
        const unsigned lane = threadIdx.x & 31u;
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
        const unsigned bps_eff = max(1u, bps);
        if (warp < kActiveWarps)
        {
            const unsigned col_base = col_base_cta + warp * 8u;
            if (col_base < n)
            {
                const bool has_hi = (live_rows > 8);
                const unsigned lane_row = lane >> 2;
                const unsigned kword = lane & 3u;
                const unsigned c_lo = kword * 2u;
                const unsigned c_hi = c_lo + 1u;
                const unsigned out_col = col_base + c_lo;
                const int row0 = min(static_cast<int>(lane_row), live_rows - 1);
                const int row1 = min(static_cast<int>(lane_row) + 8, live_rows - 1);
                const unsigned hl = lane >> 1;
                const unsigned hp = lane & 1u;
                const bool valid_v = (lane < 16u) && ((col_base + hl) < n);
                const bool valid_l8 = (lane < 8u) && ((col_base + lane) < n);
                const auto *w_scales = static_cast<const uint16_t *>(w.scales);
                auto *wsm = reinterpret_cast<uint4 *>(&sh.shared_act.codes[0][0]) + warp * 16u;
                auto ldv = [&](unsigned b, uint4 &v, uint16_t &sc) __attribute__((always_inline)) {
                    if (valid_v)
                    {
                        const auto *wp = reinterpret_cast<const uint4 *>(
                            w.payload + (static_cast<std::size_t>(b) * n + col_base + hl) * 32u) + hp;
                        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(wp));
                    }
                    else
                    {
                        v = make_uint4(0u, 0u, 0u, 0u);
                    }
                    if (valid_l8)
                        asm volatile("ld.global.cs.u16 %0, [%1];"
                                     : "=h"(sc) : "l"(w_scales + static_cast<std::size_t>(b) * n + col_base + lane));
                };
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float pacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                unsigned rem = bps_eff;
                if (blocks > 0u)
                {
                    uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
                    uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
                    uint16_t s0_init = 0u, s1_init = 0u;
                    ldv(0u, v0, s0_init);
                    if (blocks > 1u) ldv(1u, v1, s1_init);
                    uint32_t s01 = static_cast<uint32_t>(s0_init) | (static_cast<uint32_t>(s1_init) << 16);
                    const unsigned r0_off = static_cast<unsigned>(row0) * static_cast<unsigned>(shared_intermediate);
                    const unsigned r1_off = static_cast<unsigned>(row1) * static_cast<unsigned>(shared_intermediate);
#pragma unroll 1
                    for (unsigned b = 0u; b < blocks; ++b)
                    {
                        uint4 vn = make_uint4(0u, 0u, 0u, 0u);
                        uint16_t sn = 0u;
                        if (b + 2u < blocks) ldv(b + 2u, vn, sn);
                        if (lane < 16u) wsm[lane] = v0;
                        __syncwarp(0xffffffffu);
                        const auto *w32 = reinterpret_cast<const uint32_t *>(wsm + lane_row * 2u);
                        const uint32_t bm[2] = {w32[kword], w32[kword + 4u]};
                        const auto *a0p = reinterpret_cast<const uint32_t *>(sh_q8_c + r0_off + b * 32u);
                        const auto *a1p = reinterpret_cast<const uint32_t *>(sh_q8_c + r1_off + b * 32u);
                        const uint32_t a[4] = {
                            a0p[kword], has_hi ? a1p[kword] : 0u,
                            a0p[kword + 4u], has_hi ? a1p[kword + 4u] : 0u
                        };
                        int32_t dot[4] = {0, 0, 0, 0};
                        mmaM16N8K32(dot, a, bm);
                        const float my_w = valid_l8 ? __half2float(__ushort_as_half(static_cast<uint16_t>(s01 & 0xffffu))) : 0.0f;
                        const float w0 = __shfl_sync(0xffffffffu, my_w, c_lo);
                        const float w1 = __shfl_sync(0xffffffffu, my_w, c_hi);
                        const float sc0 = sh_q8_s[static_cast<unsigned>(row0) * blocks + b];
                        pacc[0] = __fadd_rn(pacc[0], device_native_quantised_contract::singleScaleBlock(dot[0], w0, sc0));
                        pacc[1] = __fadd_rn(pacc[1], device_native_quantised_contract::singleScaleBlock(dot[1], w1, sc0));
                        if (has_hi)
                        {
                            const float sc1 = sh_q8_s[static_cast<unsigned>(row1) * blocks + b];
                            pacc[2] = __fadd_rn(pacc[2], device_native_quantised_contract::singleScaleBlock(dot[2], w0, sc1));
                            pacc[3] = __fadd_rn(pacc[3], device_native_quantised_contract::singleScaleBlock(dot[3], w1, sc1));
                        }
                        if (--rem == 0u || b + 1u == blocks)
                        {
                            acc[0] = __fadd_rn(acc[0], pacc[0]); pacc[0] = 0.0f;
                            acc[1] = __fadd_rn(acc[1], pacc[1]); pacc[1] = 0.0f;
                            if (has_hi)
                            {
                                acc[2] = __fadd_rn(acc[2], pacc[2]); pacc[2] = 0.0f;
                                acc[3] = __fadd_rn(acc[3], pacc[3]); pacc[3] = 0.0f;
                            }
                            rem = bps_eff;
                        }
                        v0 = v1; v1 = vn;
                        s01 = (s01 >> 16) | (static_cast<uint32_t>(sn) << 16);
                    }
                }
                const int r_lo = static_cast<int>(lane_row);
                if (r_lo < live_rows)
                {
                    const std::size_t o = static_cast<std::size_t>(r_lo) * dst_stride_n + out_col;
                    if (out_col < n) dst_out[o] = acc[0];
                    if (out_col + 1u < n) dst_out[o + 1u] = acc[1];
                }
                if (has_hi)
                {
                    const int r_hi = r_lo + 8;
                    if (r_hi < live_rows)
                    {
                        const std::size_t o = static_cast<std::size_t>(r_hi) * dst_stride_n + out_col;
                        if (out_col < n) dst_out[o] = acc[2];
                        if (out_col + 1u < n) dst_out[o + 1u] = acc[3];
                    }
                }
            }
        }
        __syncthreads();
#else
        (void)w; (void)col_base_cta; (void)live_rows; (void)sh_q8_c; (void)sh_q8_s;
        (void)shared_intermediate; (void)dst_out; (void)dst_stride_n; (void)sh; (void)bps;
#endif
    }

    /** @brief Compact 8-row cooperative activation block staging (`<= 16` active lanes). */
    template <bool NeedsSums>
    __device__ __forceinline__ void stageWarpActBlock8(
        VerifierActBlockStage8 &dst,
        int r_cnt,
        const int32_t *__restrict__ src_rows,
        const int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        unsigned b,
        int act_stride_k,
        int act_stride_blocks,
        unsigned lane)
    {
        if (lane < static_cast<unsigned>(r_cnt) * 2u)
        {
            const int r = static_cast<int>(lane >> 1);
            const unsigned half = lane & 1u;
            const int src = src_rows[r];
            const int4 *a4 = reinterpret_cast<const int4 *>(
                act_codes + static_cast<std::size_t>(src) * act_stride_k + b * 32u);
            const int4 v = __ldg(a4 + half);
            if (half == 0u)
            {
                dst.lo[r] = v;
                dst.scale[r] = __ldg(act_scales + static_cast<std::size_t>(src) * act_stride_blocks + b);
                if constexpr (NeedsSums)
                {
                    dst.s0[r] = static_cast<int16_t>(__dp4a(v.y, 0x01010101, __dp4a(v.x, 0x01010101, 0)));
                    dst.s1[r] = static_cast<int16_t>(__dp4a(v.w, 0x01010101, __dp4a(v.z, 0x01010101, 0)));
                }
            }
            else
            {
                dst.hi[r] = v;
                if constexpr (NeedsSums)
                {
                    dst.s2[r] = static_cast<int16_t>(__dp4a(v.y, 0x01010101, __dp4a(v.x, 0x01010101, 0)));
                    dst.s3[r] = static_cast<int16_t>(__dp4a(v.w, 0x01010101, __dp4a(v.z, 0x01010101, 0)));
                }
            }
        }
        __syncwarp();
    }

    /**
     * @brief Cooperative 32-lane activation block staging for up to 16 rows (`<= 1` LDG.E.128 per lane).
     */
    template <bool NeedsSums>
    __device__ __forceinline__ void stageWarpActBlock(
        VerifierActBlockStage &dst,
        int cnt,
        const std::int32_t *__restrict__ packed_rows,
        bool gather_input,
        const int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        unsigned b,
        int act_stride_k,
        int act_stride_blocks,
        unsigned lane)
    {
        if (lane < static_cast<unsigned>(cnt) * 2u)
        {
            const int r = static_cast<int>(lane >> 1);
            const unsigned half = lane & 1u;
            const int src = gather_input ? (packed_rows[r] >> 8) : r;
            const int4 *a4 = reinterpret_cast<const int4 *>(
                act_codes + static_cast<std::size_t>(src) * act_stride_k + b * 32u);
            const int4 v = __ldg(a4 + half);
            if (half == 0u)
            {
                dst.lo[r] = v;
                dst.scale[r] = __ldg(act_scales + static_cast<std::size_t>(src) * act_stride_blocks + b);
                if constexpr (NeedsSums)
                {
                    dst.s0[r] = static_cast<int16_t>(__dp4a(v.y, 0x01010101, __dp4a(v.x, 0x01010101, 0)));
                    dst.s1[r] = static_cast<int16_t>(__dp4a(v.w, 0x01010101, __dp4a(v.z, 0x01010101, 0)));
                }
            }
            else
            {
                dst.hi[r] = v;
                if constexpr (NeedsSums)
                {
                    dst.s2[r] = static_cast<int16_t>(__dp4a(v.y, 0x01010101, __dp4a(v.x, 0x01010101, 0)));
                    dst.s3[r] = static_cast<int16_t>(__dp4a(v.w, 0x01010101, __dp4a(v.z, 0x01010101, 0)));
                }
            }
        }
        __syncwarp();
    }

    /** @brief Hoisted per-block FP32 weight scales (reconstructed ONCE per weight block, 0-ULP exact!). */
    struct DecodedVerifierBlockScale
    {
        float s_lo;
        float s_hi; // dual-scale high OR asymmetric weight_min
        float m_lo; // Q2_K dual_scale_asym min_lo
        float m_hi; // Q2_K dual_scale_asym min_hi
        uint16_t qh; // IQ1_M delta signs
    };

    template <uint8_t CodebookId>
    __device__ __forceinline__ DecodedVerifierBlockScale decodeBlockScaleOnce(
        uint16_t sc, uint16_t sec, uint32_t emin, uint16_t qh)
    {
        using namespace ::llaminar2::cuda_native_quantised;
        using Traits = CodebookTraits<CodebookId>;
        DecodedVerifierBlockScale out{};
        if constexpr (Traits::is_dual_scale)
        {
            const auto ds = native_quantised_dual_scales_rn<CodebookId>(sc, sec);
            out.s_lo = ds.low;
            out.s_hi = ds.high;
            if constexpr (Traits::is_dual_scale_asym)
            {
                out.m_lo = fp16_bits_to_float(static_cast<uint16_t>(emin));
                out.m_hi = fp16_bits_to_float(static_cast<uint16_t>(emin >> 16));
            }
            if constexpr (Traits::is_iq1_m)
                out.qh = qh;
        }
        else
        {
            out.s_lo = native_quantised_single_scale_rn<CodebookId>(sc, sec);
            if constexpr (Traits::is_asymmetric)
                out.s_hi = fp16_bits_to_float(sec);
        }
        return out;
    }

    /** @brief Decode one K32 block of one column into 8 packed int32 words + hoisted scales ONCE. */
    template <uint8_t CodebookId>
    __device__ __forceinline__ void decodeSingleColBlockWords(
        const DeviceNativeQuantisedMatrixDesc &w,
        unsigned blk,
        unsigned col,
        int32_t (&w_words)[8],
        DecodedVerifierBlockScale &out_scale,
        const uint32_t *__restrict__ smem_iq2_lut = nullptr,
        std::size_t *cached_sb_idx = nullptr,
        uint32_t *cached_sb_raw = nullptr)
    {
        using namespace ::llaminar2::cuda_native_quantised;
        using Traits = CodebookTraits<CodebookId>;
        constexpr int kPayloadBytes = Traits::payload_bytes;
        const std::size_t elem = static_cast<std::size_t>(blk) * static_cast<unsigned>(w.n) + col;
        const uint8_t *payload = w.payload + elem * kPayloadBytes;
        uint16_t sc = 0u, sec = 0u, qh_out = 0u;
        uint32_t emin = 0u;

        if constexpr (CodebookId == 19)
        {
            const int4 *p4 = reinterpret_cast<const int4 *>(payload);
            const int4 lo = p4[0];
            const int4 hi = p4[1];
            w_words[0] = lo.x; w_words[1] = lo.y; w_words[2] = lo.z; w_words[3] = lo.w;
            w_words[4] = hi.x; w_words[5] = hi.y; w_words[6] = hi.z; w_words[7] = hi.w;
            out_scale.s_lo = __half2float(__ushort_as_half(static_cast<const uint16_t *>(w.scales)[elem]));
            return;
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        else if constexpr (Traits::is_iq1_grid)
        {
            const auto *p16 = reinterpret_cast<const uint16_t *>(payload);
            const uint32_t low_idx = uint32_t{p16[0]} | (uint32_t{p16[1]} << 16);
            const uint16_t qh = p16[2];
            const auto expand_iq1 = [](uint32_t packed) __attribute__((always_inline)) {
                const uint32_t byte = packed & 0xffu;
                const uint32_t pairs = (byte | (byte << 4)) & 0x0f0fu;
                const uint32_t selectors = (pairs | (pairs << 2)) & 0x3333u;
                return static_cast<int32_t>(__byte_perm(0xff000100u, 0u, selectors));
            };
            constexpr int kHighStride = Traits::is_iq1_m ? 4 : 3;
#pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                const uint32_t idx = ((low_idx >> (8 * g)) & 0xffu) |
                                     (((static_cast<uint32_t>(qh) >> (kHighStride * g)) & 7u) << 8);
                const uint32_t tern = __ldg(compact_verifier_iq1_grid.words + idx);
                w_words[g * 2]     = expand_iq1(tern);
                w_words[g * 2 + 1] = expand_iq1(tern >> 8);
            }
            if constexpr (Traits::is_iq1_m) qh_out = qh;
        }
        else if constexpr (Traits::is_iq2_grid)
        {
            constexpr bool kLowOnly = (CodebookId == 15);
            constexpr unsigned kHighBits = (CodebookId == 13) ? 2u : 1u;
            VerifierOddGridPacket<1> pkt{};
            if constexpr (kLowOnly)
            {
                const uint2 v = *reinterpret_cast<const uint2 *>(payload);
                pkt.indices[0] = v.x;
                pkt.signs = v.y;
            }
            else if (((static_cast<unsigned>(w.n) & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(w.payload) & 3u) == 0u))
            {
                pkt = load_verifier_odd_grid_packet_aligned4<1>(payload);
            }
            else
            {
                pkt.indices[0] = uint32_t{payload[0]} | (uint32_t{payload[1]} << 8) |
                                 (uint32_t{payload[2]} << 16) | (uint32_t{payload[3]} << 24);
                pkt.high_indices = payload[4];
                pkt.signs = uint32_t{payload[5]} | (uint32_t{payload[6]} << 8) |
                            (uint32_t{payload[7]} << 16) | (uint32_t{payload[8]} << 24);
            }
            if constexpr (CodebookId == 15 || CodebookId == 14)
            {
                const uint32_t low = pkt.signs & 0x7f7f7f7fu;
                uint32_t p = low ^ (low >> 4);
                p ^= (p >> 2);
                p ^= (p >> 1);
                pkt.signs = low | ((p & 0x01010101u) << 7);
            }
            constexpr uint32_t kPositive = 0x002b1908u;
            constexpr uint32_t kNegative = 0x00d5e7f8u;
#pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                uint32_t idx = (pkt.indices[0] >> (8 * g)) & 0xffu;
                if constexpr (!kLowOnly)
                    idx |= ((pkt.high_indices >> (kHighBits * g)) & ((1u << kHighBits) - 1u)) << 8;
                uint32_t mag = 0u;
                if constexpr (CodebookId == 13)      mag = __ldg(verifier_iq2_s_selectors.words + idx);
                else if constexpr (CodebookId == 14) mag = __ldg(verifier_iq2_xs_selectors.words + idx);
                else                                 mag = smem_iq2_lut ? smem_iq2_lut[idx] : __ldg(verifier_iq2_xxs_selectors.words + idx);
                const uint32_t sel = mag | verifier_iq2_sign_selectors((pkt.signs >> (8 * g)) & 0xffu);
                w_words[g * 2]     = static_cast<int32_t>(__byte_perm(kPositive, kNegative, sel));
                w_words[g * 2 + 1] = static_cast<int32_t>(__byte_perm(kPositive, kNegative, sel >> 16));
            }
        }
        else if constexpr (CodebookId == ::llaminar2::kNativeQuantisedQ2_0Codebook)
        {
            const uint2 v = *reinterpret_cast<const uint2 *>(payload);
            const auto expand_q2_0 = [](uint32_t byte) __attribute__((always_inline)) {
                const uint32_t pairs = (byte | (byte << 4)) & 0x0f0fu;
                const uint32_t sel = (pairs | (pairs << 2)) & 0x3333u;
                return static_cast<int32_t>(__byte_perm(0x020100ffu, 0u, sel));
            };
#pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                w_words[g]     = expand_q2_0((v.x >> (8 * g)) & 0xffu);
                w_words[g + 4] = expand_q2_0((v.y >> (8 * g)) & 0xffu);
            }
        }
        else if constexpr (CodebookId == 11)
        {
            VerifierOddGridPacket<2> pkt{};
            if (((static_cast<unsigned>(w.n) & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(w.payload) & 3u) == 0u))
            {
                pkt = load_verifier_odd_grid_packet_aligned4<2>(payload);
            }
            else
            {
                pkt.indices[0] = uint32_t{payload[0]} | (uint32_t{payload[1]} << 8) |
                                 (uint32_t{payload[2]} << 16) | (uint32_t{payload[3]} << 24);
                pkt.indices[1] = uint32_t{payload[4]} | (uint32_t{payload[5]} << 8) |
                                 (uint32_t{payload[6]} << 16) | (uint32_t{payload[7]} << 24);
                pkt.high_indices = payload[8];
                pkt.signs = uint32_t{payload[9]} | (uint32_t{payload[10]} << 8) |
                            (uint32_t{payload[11]} << 16) | (uint32_t{payload[12]} << 24);
            }
#pragma unroll
            for (int g = 0; g < 8; ++g)
            {
                const uint32_t idx = ((pkt.indices[g >> 2] >> (8 * (g & 3))) & 0xffu) |
                                     (((pkt.high_indices >> g) & 1u) << 8);
                const uint32_t grid_w = smem_iq2_lut ? smem_iq2_lut[idx] : __ldg(d_iq3s_grid + idx);
                w_words[g] = static_cast<int32_t>(
                    verifier_iq3_apply_signs(grid_w, (pkt.signs >> (4 * g)) & 0xfu));
            }
        }
        else if constexpr (CodebookId == 12)
        {
            const auto *words = reinterpret_cast<const uint32_t *>(payload);
            const uint32_t idx0 = words[0], idx1 = words[1];
            const uint32_t low_s = words[2] & 0x7f7f7f7fu;
            uint32_t p = low_s ^ (low_s >> 4);
            p ^= (p >> 2);
            p ^= (p >> 1);
            const uint32_t signs = low_s | ((p & 0x01010101u) << 7);
#pragma unroll
            for (int g = 0; g < 8; ++g)
            {
                const uint32_t idx = (((g < 4) ? idx0 : idx1) >> (8 * (g & 3))) & 0xffu;
                const uint32_t grid_w = smem_iq2_lut ? smem_iq2_lut[idx] : __ldg(d_iq3xxs_grid + idx);
                w_words[g] = static_cast<int32_t>(
                    verifier_iq3_apply_signs(grid_w, (signs >> (4 * g)) & 0xfu));
            }
        }
#endif
        else if constexpr (CodebookId == 10)
        {
            const uint2 v = *reinterpret_cast<const uint2 *>(payload);
#pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                w_words[g]     = static_cast<int32_t>((v.x >> (g * 2)) & 0x03030303u);
                w_words[g + 4] = static_cast<int32_t>((v.y >> (g * 2)) & 0x03030303u);
            }
        }
        else if constexpr (CodebookId == 0 || CodebookId == 5 || Traits::is_nibble_lut)
        {
            const uint4 v = *reinterpret_cast<const uint4 *>(payload);
            const uint32_t raw[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                uint32_t lo, hi;
                if constexpr (CodebookId == 0)
                {
                    lo = (((raw[g] & 0x0F0F0F0Fu) ^ 0x80808080u) - 0x08080808u) ^ 0x80808080u;
                    hi = ((((raw[g] >> 4) & 0x0F0F0F0Fu) ^ 0x80808080u) - 0x08080808u) ^ 0x80808080u;
                }
                else if constexpr (CodebookId == 5)
                {
                    lo = raw[g] & 0x0F0F0F0Fu;
                    hi = (raw[g] >> 4) & 0x0F0F0F0Fu;
                }
                else
                {
                    nibble_lut_decode_word<CodebookId>(raw[g], lo, hi);
                }
                w_words[g]     = static_cast<int32_t>(lo);
                w_words[g + 4] = static_cast<int32_t>(hi);
            }
        }
        else if constexpr (CodebookId == 8)
        {
            const uint2 *p2 = reinterpret_cast<const uint2 *>(payload);
            const uint2 q0 = p2[0], q1 = p2[1], qh = p2[2];
            const uint32_t raw[4] = {q0.x, q0.y, q1.x, q1.y};
#pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                const uint32_t qhl = (qh.x >> (g * 8)) & 0xFFu;
                const uint32_t qhh = (qh.y >> (g * 8)) & 0xFFu;
                w_words[g]     = static_cast<int32_t>(q6k_decode_4_signed(raw[g] & 0x0F0F0F0Fu, qhl));
                w_words[g + 4] = static_cast<int32_t>(q6k_decode_4_signed((raw[g] >> 4) & 0x0F0F0F0Fu, qhh));
            }
        }
        else if constexpr (CodebookId == 7 || CodebookId == 6)
        {
            const uint32_t *p32 = reinterpret_cast<const uint32_t *>(payload);
            const uint32_t qh = p32[4];
#pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                const uint32_t raw = p32[g];
                const uint32_t hb_lo = ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (g * 4)) & 0xFu);
                const uint32_t hb_hi = ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (g * 4 + 16)) & 0xFu);
                uint32_t lo = (raw & 0x0F0F0F0Fu) | hb_lo;
                uint32_t hi = ((raw >> 4) & 0x0F0F0F0Fu) | hb_hi;
                if constexpr (CodebookId == 6) { lo = centered_sub_16(lo); hi = centered_sub_16(hi); }
                w_words[g]     = static_cast<int32_t>(lo);
                w_words[g + 4] = static_cast<int32_t>(hi);
            }
        }
        else
        {
            decode_groups_vec<CodebookId>(payload, w_words);
            if constexpr (Traits::is_iq1_m)
                qh_out = static_cast<uint16_t>(payload[4]) | (static_cast<uint16_t>(payload[5]) << 8u);
        }
        const auto meta_planes = ::llaminar2::native_quantised_scale::metadataPlanes(w);
        const auto addr = ::llaminar2::native_quantised_scale::blockMajorAddress(
            meta_planes, static_cast<int>(blk), static_cast<int>(col), w.n);
        ::llaminar2::native_quantised_superblock::StagedBlockMetadata meta{};
        if constexpr (::llaminar2::native_quantised_superblock::isSuperblockCoded(CodebookId) &&
                      (CodebookId == 5u || CodebookId == 7u || CodebookId == 8u ||
                       CodebookId == 11u || CodebookId == 12u || CodebookId == 24u))
        {
            if (cached_sb_idx != nullptr && cached_sb_raw != nullptr && meta_planes.coded())
            {
                namespace sb = ::llaminar2::native_quantised_superblock;
                const uint32_t code = sb::loadCode<CodebookId>(
                    meta_planes.primary, addr.linear, meta_planes.code_bit_shift);
                if (addr.superblock != *cached_sb_idx)
                {
                    *cached_sb_idx = addr.superblock;
                    *cached_sb_raw = sb::loadSuperblock<CodebookId>(meta_planes.secondary, addr.superblock);
                }
                meta = sb::decodeSuperblockMetadata<CodebookId>(code, *cached_sb_raw);
            }
            else
            {
                meta = ::llaminar2::native_quantised_scale::loadBlockMetadata<CodebookId>(meta_planes, addr);
            }
        }
        else
        {
            (void)cached_sb_idx;
            (void)cached_sb_raw;
            meta = ::llaminar2::native_quantised_scale::loadBlockMetadata<CodebookId>(meta_planes, addr);
        }
        sc = meta.primary; sec = meta.secondary; emin = meta.emin;
        out_scale = decodeBlockScaleOnce<CodebookId>(sc, sec, emin, qh_out);
    }

    /** @brief Exact 0-ULP FP32 contribution from reduced integer terms + hoisted weight scales. */
    template <uint8_t CodebookId>
    __device__ __forceinline__ float evalReducedTermsPreDecoded(
        int32_t dot_lo,
        int32_t dot_hi,
        float act_scale,
        const DecodedVerifierBlockScale &ws,
        int32_t s0,
        int32_t s1,
        int32_t s2,
        int32_t s3)
    {
        using Traits = ::llaminar2::cuda_native_quantised::CodebookTraits<CodebookId>;
        if constexpr (Traits::is_dual_scale)
        {
            float c = device_native_quantised_contract::dualScaleBlock(
                dot_lo, dot_hi, ws.s_lo, ws.s_hi, act_scale);
            if constexpr (Traits::is_dual_scale_asym)
            {
                c = device_native_quantised_contract::accumulate(
                    c, device_native_quantised_contract::dualScaleCorrection(
                           s0 + s1, s2 + s3, ws.m_lo, ws.m_hi, act_scale));
            }
            if constexpr (Traits::is_iq1_m)
            {
                constexpr float kD = 0.125f;
                const uint8_t qh0 = static_cast<uint8_t>(ws.qh);
                const uint8_t qh1 = static_cast<uint8_t>(ws.qh >> 8);
                c = device_native_quantised_contract::accumulate(
                    c, device_native_quantised_contract::iq1MDeltaCorrection(
                           s0, s1, s2, s3,
                           (qh0 & 0x08) ? -kD : kD, (qh0 & 0x80) ? -kD : kD,
                           (qh1 & 0x08) ? -kD : kD, (qh1 & 0x80) ? -kD : kD,
                           ws.s_lo, ws.s_hi, act_scale));
            }
            return c;
        }
        else
        {
            float c = device_native_quantised_contract::singleScaleBlock(
                dot_lo + dot_hi, ws.s_lo, act_scale);
            if constexpr (Traits::is_asymmetric)
            {
                c = device_native_quantised_contract::accumulate(
                    c, device_native_quantised_contract::singleScaleCorrection(
                           (s0 + s1) + (s2 + s3), ws.s_hi, act_scale));
            }
            return c;
        }
    }

    /** @brief Compact 3-bit arithmetic scale mode matching `evalReducedTermsPreDecoded<CodebookId>` 0-ULP! */
    template <uint8_t CodebookId>
    __host__ __device__ __forceinline__ constexpr uint8_t verifierScaleModeOf() noexcept
    {
        using Traits = ::llaminar2::cuda_native_quantised::CodebookTraits<CodebookId>;
        if constexpr (Traits::is_dual_scale)
        {
            if constexpr (Traits::is_iq1_m)             return 4u;
            else if constexpr (Traits::is_dual_scale_asym) return 3u;
            else                                        return 1u;
        }
        else
        {
            if constexpr (Traits::is_asymmetric)        return 2u;
            else                                        return 0u;
        }
    }

    /** @brief Exact 0-ULP FP32 contribution from reduced integer terms + compact `scale_mode` (eliminates codebook duplication!). */
    template <bool AllowSums>
    __device__ __forceinline__ float evalReducedTermsByMode(
        uint8_t mode,
        int32_t dot_lo,
        int32_t dot_hi,
        float act_scale,
        const DecodedVerifierBlockScale &ws,
        int32_t s0,
        int32_t s1,
        int32_t s2,
        int32_t s3)
    {
        if (mode == 0u)
            return device_native_quantised_contract::singleScaleBlock(dot_lo + dot_hi, ws.s_lo, act_scale);
        if constexpr (!AllowSums)
        {
            return device_native_quantised_contract::dualScaleBlock(dot_lo, dot_hi, ws.s_lo, ws.s_hi, act_scale);
        }
        else
        {
            if (mode == 1u)
                return device_native_quantised_contract::dualScaleBlock(dot_lo, dot_hi, ws.s_lo, ws.s_hi, act_scale);
            if (mode == 2u)
            {
                const float c = device_native_quantised_contract::singleScaleBlock(dot_lo + dot_hi, ws.s_lo, act_scale);
                return device_native_quantised_contract::accumulate(
                    c, device_native_quantised_contract::singleScaleCorrection((s0 + s1) + (s2 + s3), ws.s_hi, act_scale));
            }
            float c = device_native_quantised_contract::dualScaleBlock(dot_lo, dot_hi, ws.s_lo, ws.s_hi, act_scale);
            if (mode == 3u)
            {
                return device_native_quantised_contract::accumulate(
                    c, device_native_quantised_contract::dualScaleCorrection(s0 + s1, s2 + s3, ws.m_lo, ws.m_hi, act_scale));
            }
            constexpr float kD = 0.125f;
            const uint8_t qh0 = static_cast<uint8_t>(ws.qh);
            const uint8_t qh1 = static_cast<uint8_t>(ws.qh >> 8);
            return device_native_quantised_contract::accumulate(
                c, device_native_quantised_contract::iq1MDeltaCorrection(
                       s0, s1, s2, s3,
                       (qh0 & 0x08) ? -kD : kD, (qh0 & 0x80) ? -kD : kD,
                       (qh1 & 0x08) ? -kD : kD, (qh1 & 0x80) ? -kD : kD,
                       ws.s_lo, ws.s_hi, act_scale));
        }
    }

    /** @brief Direct L1-broadcast K32 block contribution using compact `scale_mode` (0-ULP, 4-reg al then 4-reg ah!). */
    template <bool AllowSums>
    __device__ __forceinline__ float evalDirectBlockByMode(
        uint8_t mode,
        const int32_t (&w_words)[8],
        const int8_t *__restrict__ ab,
        float asc,
        const DecodedVerifierBlockScale &ws)
    {
        const int4 *a4 = reinterpret_cast<const int4 *>(ab);
        int32_t dot_lo, dot_hi;
        int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        {
            const int4 al = __ldg(a4);
            dot_lo = __dp4a(w_words[3], al.w, __dp4a(w_words[2], al.z, __dp4a(w_words[1], al.y, __dp4a(w_words[0], al.x, 0))));
            if constexpr (AllowSums)
            {
                if (mode >= 2u)
                {
                    s0 = __dp4a(al.y, 0x01010101, __dp4a(al.x, 0x01010101, 0));
                    s1 = __dp4a(al.w, 0x01010101, __dp4a(al.z, 0x01010101, 0));
                }
            }
        }
        {
            const int4 ah = __ldg(a4 + 1);
            dot_hi = __dp4a(w_words[7], ah.w, __dp4a(w_words[6], ah.z, __dp4a(w_words[5], ah.y, __dp4a(w_words[4], ah.x, 0))));
            if constexpr (AllowSums)
            {
                if (mode >= 2u)
                {
                    s2 = __dp4a(ah.y, 0x01010101, __dp4a(ah.x, 0x01010101, 0));
                    s3 = __dp4a(ah.w, 0x01010101, __dp4a(ah.z, 0x01010101, 0));
                }
            }
        }
        return evalReducedTermsByMode<AllowSums>(mode, dot_lo, dot_hi, asc, ws, s0, s1, s2, s3);
    }

    /** @brief Exact 0-ULP preloaded-activation block contribution using compact `scale_mode`. */
    template <bool AllowSums>
    __device__ __forceinline__ float evalPreloadedBlockByMode(
        uint8_t mode,
        const int32_t (&w_words)[8],
        const int4 &al,
        const int4 &ah,
        float asc,
        int32_t s0,
        int32_t s1,
        int32_t s2,
        int32_t s3,
        const DecodedVerifierBlockScale &ws)
    {
        const int32_t dot_lo = __dp4a(w_words[3], al.w, __dp4a(w_words[2], al.z, __dp4a(w_words[1], al.y, __dp4a(w_words[0], al.x, 0))));
        const int32_t dot_hi = __dp4a(w_words[7], ah.w, __dp4a(w_words[6], ah.z, __dp4a(w_words[5], ah.y, __dp4a(w_words[4], ah.x, 0))));
        return evalReducedTermsByMode<AllowSums>(mode, dot_lo, dot_hi, asc, ws, s0, s1, s2, s3);
    }

    /** @brief Compute exact 0-ULP contribution from SMEM-staged activations (4-reg al then 4-reg ah!). */
    template <uint8_t CodebookId, bool PrecomputedDualAsymFloat = false, typename StageT>
    __device__ __forceinline__ float evalStagedBlockContribution(
        const int32_t (&w_words)[8],
        const StageT &act,
        int r,
        const DecodedVerifierBlockScale &ws)
    {
        using Traits = ::llaminar2::cuda_native_quantised::CodebookTraits<CodebookId>;
        constexpr bool kNeedsSums = Traits::is_asymmetric || Traits::is_dual_scale_asym || Traits::is_iq1_m;

        int32_t dot_lo, dot_hi;
        {
            const int4 al = act.lo[r];
            dot_lo = __dp4a(w_words[3], al.w, __dp4a(w_words[2], al.z, __dp4a(w_words[1], al.y, __dp4a(w_words[0], al.x, 0))));
        }
        {
            const int4 ah = act.hi[r];
            dot_hi = __dp4a(w_words[7], ah.w, __dp4a(w_words[6], ah.z, __dp4a(w_words[5], ah.y, __dp4a(w_words[4], ah.x, 0))));
        }
        const float act_scale = act.scale[r];
        if constexpr (PrecomputedDualAsymFloat && Traits::is_dual_scale_asym)
        {
            using namespace device_fp32_contract;
            const float c = device_native_quantised_contract::dualScaleBlock(dot_lo, dot_hi, ws.s_lo, ws.s_hi, act_scale);
            const float paired = add(multiply(ws.m_lo, act.sf_lo[r]), multiply(ws.m_hi, act.sf_hi[r]));
            return device_native_quantised_contract::accumulate(c, multiply(act_scale, paired));
        }
        int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        if constexpr (kNeedsSums)
        {
            s0 = static_cast<int32_t>(act.s0[r]);
            s1 = static_cast<int32_t>(act.s1[r]);
            s2 = static_cast<int32_t>(act.s2[r]);
            s3 = static_cast<int32_t>(act.s3[r]);
        }
        return evalReducedTermsPreDecoded<CodebookId>(dot_lo, dot_hi, act_scale, ws, s0, s1, s2, s3);
    }

    /** @brief Compute exact 0-ULP contribution from SMEM `dn_f32` staged SwiGLU-Q8 block (0 bank conflicts!). */
    template <uint8_t CodebookId, typename DnStageT>
    __device__ __forceinline__ float evalDnF32BlockContribution(
        const int32_t (&w_words)[8],
        const DnStageT &dn,
        int r,
        unsigned b,
        const DecodedVerifierBlockScale &ws)
    {
        using Traits = ::llaminar2::cuda_native_quantised::CodebookTraits<CodebookId>;
        constexpr bool kNeedsSums = Traits::is_asymmetric || Traits::is_dual_scale_asym || Traits::is_iq1_m;

        const int4 *a4 = reinterpret_cast<const int4 *>(dn.codes[r] + b * 32u);
        int32_t dot_lo, dot_hi;
        {
            const int4 al = a4[0];
            dot_lo = __dp4a(w_words[3], al.w, __dp4a(w_words[2], al.z, __dp4a(w_words[1], al.y, __dp4a(w_words[0], al.x, 0))));
        }
        {
            const int4 ah = a4[1];
            dot_hi = __dp4a(w_words[7], ah.w, __dp4a(w_words[6], ah.z, __dp4a(w_words[5], ah.y, __dp4a(w_words[4], ah.x, 0))));
        }
        const float act_scale = dn.scales[r][b];
        int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        if constexpr (kNeedsSums)
        {
            s0 = static_cast<int32_t>(dn.s0[r][b]);
            s1 = static_cast<int32_t>(dn.s1[r][b]);
            s2 = static_cast<int32_t>(dn.s2[r][b]);
            s3 = static_cast<int32_t>(dn.s3[r][b]);
        }
        return evalReducedTermsPreDecoded<CodebookId>(dot_lo, dot_hi, act_scale, ws, s0, s1, s2, s3);
    }

    /** @brief Compute exact 0-ULP contribution from SMEM `dn_f32` staged SwiGLU-Q8 block via runtime `scale_mode`. */
    template <bool AllowSums, typename DnStageT>
    __device__ __forceinline__ float evalDnF32BlockByMode(
        uint8_t mode,
        const int32_t (&w_words)[8],
        const DnStageT &dn,
        int r,
        unsigned b,
        const DecodedVerifierBlockScale &ws)
    {
        const int4 *a4 = reinterpret_cast<const int4 *>(dn.codes[r] + b * 32u);
        int32_t dot_lo, dot_hi;
        {
            const int4 al = a4[0];
            dot_lo = __dp4a(w_words[3], al.w, __dp4a(w_words[2], al.z, __dp4a(w_words[1], al.y, __dp4a(w_words[0], al.x, 0))));
        }
        {
            const int4 ah = a4[1];
            dot_hi = __dp4a(w_words[7], ah.w, __dp4a(w_words[6], ah.z, __dp4a(w_words[5], ah.y, __dp4a(w_words[4], ah.x, 0))));
        }
        const float act_scale = dn.scales[r][b];
        int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        if constexpr (AllowSums)
        {
            if (mode >= 2u)
            {
                s0 = static_cast<int32_t>(dn.s0[r][b]);
                s1 = static_cast<int32_t>(dn.s1[r][b]);
                s2 = static_cast<int32_t>(dn.s2[r][b]);
                s3 = static_cast<int32_t>(dn.s3[r][b]);
            }
        }
        return evalReducedTermsByMode<AllowSums>(mode, dot_lo, dot_hi, act_scale, ws, s0, s1, s2, s3);
    }

    /** @brief Direct L1-broadcast K32 block contribution (zero SMEM staging, 4-reg al then 4-reg ah!). */
    template <uint8_t CodebookId>
    __device__ __forceinline__ float evalDirectBlockContribution(
        const int32_t (&w_words)[8],
        const int8_t *__restrict__ ab,
        float asc,
        const DecodedVerifierBlockScale &ws)
    {
        using Traits = ::llaminar2::cuda_native_quantised::CodebookTraits<CodebookId>;
        constexpr bool kNeedsSums = Traits::is_asymmetric || Traits::is_dual_scale_asym || Traits::is_iq1_m;

        const int4 *a4 = reinterpret_cast<const int4 *>(ab);
        int32_t dot_lo, dot_hi;
        int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        {
            const int4 al = __ldg(a4);
            dot_lo = __dp4a(w_words[3], al.w, __dp4a(w_words[2], al.z, __dp4a(w_words[1], al.y, __dp4a(w_words[0], al.x, 0))));
            if constexpr (kNeedsSums)
            {
                s0 = __dp4a(al.y, 0x01010101, __dp4a(al.x, 0x01010101, 0));
                s1 = __dp4a(al.w, 0x01010101, __dp4a(al.z, 0x01010101, 0));
            }
        }
        {
            const int4 ah = __ldg(a4 + 1);
            dot_hi = __dp4a(w_words[7], ah.w, __dp4a(w_words[6], ah.z, __dp4a(w_words[5], ah.y, __dp4a(w_words[4], ah.x, 0))));
            if constexpr (kNeedsSums)
            {
                s2 = __dp4a(ah.y, 0x01010101, __dp4a(ah.x, 0x01010101, 0));
                s3 = __dp4a(ah.w, 0x01010101, __dp4a(ah.z, 0x01010101, 0));
            }
        }
        return evalReducedTermsPreDecoded<CodebookId>(dot_lo, dot_hi, asc, ws, s0, s1, s2, s3);
    }

    /** @brief Exact 0-ULP block contribution using preloaded activation registers (shared across Gate+Up!). */
    template <uint8_t CodebookId>
    __device__ __forceinline__ float evalPreloadedBlockContribution(
        const int32_t (&w_words)[8],
        const int4 &al,
        const int4 &ah,
        float asc,
        int32_t s0,
        int32_t s1,
        int32_t s2,
        int32_t s3,
        const DecodedVerifierBlockScale &ws)
    {
        const int32_t dot_lo = __dp4a(w_words[3], al.w, __dp4a(w_words[2], al.z, __dp4a(w_words[1], al.y, __dp4a(w_words[0], al.x, 0))));
        const int32_t dot_hi = __dp4a(w_words[7], ah.w, __dp4a(w_words[6], ah.z, __dp4a(w_words[5], ah.y, __dp4a(w_words[4], ah.x, 0))));
        return evalReducedTermsPreDecoded<CodebookId>(dot_lo, dot_hi, asc, ws, s0, s1, s2, s3);
    }

    /** @brief Exact 2-lane-per-col `int4` Q8_0 block evaluation directly from L1 (ZERO SMEM stage!). */
    __device__ __forceinline__ float evalDirectQ8Row2Lane(
        const int4 &w4, float ws, const int8_t *__restrict__ ab, float asc, unsigned half_part)
    {
        const int4 a4 = __ldg(reinterpret_cast<const int4 *>(ab) + half_part);
        int32_t d = __dp4a(w4.w, a4.w, __dp4a(w4.z, a4.z, __dp4a(w4.y, a4.y, __dp4a(w4.x, a4.x, 0))));
        d += __shfl_xor_sync(0xffffffffu, d, 1);
        return device_native_quantised_contract::singleScaleBlock(d, ws, asc);
    }

    /** @brief Exact 2-lane-per-col `int4` Q8_0 block evaluation for one row from SMEM stage. */
    __device__ __forceinline__ float evalStagedQ8Row2Lane(
        const int4 &w4, float ws, const VerifierActBlockStage &a, int r, unsigned half_part)
    {
        const int4 a4 = (half_part == 0u) ? a.lo[r] : a.hi[r];
        int32_t d = __dp4a(w4.w, a4.w, __dp4a(w4.z, a4.z, __dp4a(w4.y, a4.y, __dp4a(w4.x, a4.x, 0))));
        d += __shfl_xor_sync(0xffffffffu, d, 1);
        return device_native_quantised_contract::singleScaleBlock(d, ws, a.scale[r]);
    }

    /**
     * @brief Roofline 128-col single-pass `Q8_0` `bps == 1` tile for `shared_down` (`1 <= r_cnt <= 4`).
     *        Uses 8 warps x 16 cols = 128 cols/CTA (20/40/80 CTAs -> zero 10-CTA straggler tail!),
     *        pure register accumulators `s0..s3`, direct L1 activations, ZERO barriers!
     */
    __device__ __forceinline__ void verifierDirectBps1Tile128Q8Row4(
        const DeviceNativeQuantisedMatrixDesc &w,
        unsigned col_base128,
        int r_start,
        int r_cnt,
        const int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        int act_stride_k,
        int act_stride_blocks,
        float *__restrict__ dst_out,
        int dst_stride_n)
    {
        const unsigned warp = threadIdx.x >> 5;
        const unsigned lane = threadIdx.x & 31u;
        const unsigned half_lane = lane >> 1;
        const unsigned half_part = lane & 1u;
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
        const auto *w_scales = static_cast<const uint16_t *>(w.scales);
        const unsigned col = col_base128 + warp * 16u + half_lane;
        const bool valid_col = col < n;

        const int8_t *a0 = act_codes + static_cast<std::size_t>(r_start) * act_stride_k;
        const float *sc0 = act_scales + static_cast<std::size_t>(r_start) * act_stride_blocks;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll 1
        for (unsigned b = 0u; b < blocks; ++b)
        {
            int4 w4 = make_int4(0, 0, 0, 0);
            float ws = 0.0f;
            if (valid_col)
            {
                const std::size_t elem = static_cast<std::size_t>(b) * n + col;
                w4 = reinterpret_cast<const int4 *>(w.payload + elem * 32u)[half_part];
                if (half_part == 0u) ws = __half2float(__ushort_as_half(w_scales[elem]));
            }
            s0 = __fadd_rn(s0, evalDirectQ8Row2Lane(w4, ws, a0 + b * 32u, __ldg(sc0 + b), half_part));
            if (r_cnt > 1) s1 = __fadd_rn(s1, evalDirectQ8Row2Lane(w4, ws, a0 + static_cast<std::size_t>(1) * act_stride_k + b * 32u, __ldg(sc0 + static_cast<std::size_t>(1) * act_stride_blocks + b), half_part));
            if (r_cnt > 2) s2 = __fadd_rn(s2, evalDirectQ8Row2Lane(w4, ws, a0 + static_cast<std::size_t>(2) * act_stride_k + b * 32u, __ldg(sc0 + static_cast<std::size_t>(2) * act_stride_blocks + b), half_part));
            if (r_cnt > 3) s3 = __fadd_rn(s3, evalDirectQ8Row2Lane(w4, ws, a0 + static_cast<std::size_t>(3) * act_stride_k + b * 32u, __ldg(sc0 + static_cast<std::size_t>(3) * act_stride_blocks + b), half_part));
        }
        if (half_part == 0u && valid_col)
        {
            dst_out[static_cast<std::size_t>(r_start + 0) * dst_stride_n + col] = s0;
            if (r_cnt > 1) dst_out[static_cast<std::size_t>(r_start + 1) * dst_stride_n + col] = s1;
            if (r_cnt > 2) dst_out[static_cast<std::size_t>(r_start + 2) * dst_stride_n + col] = s2;
            if (r_cnt > 3) dst_out[static_cast<std::size_t>(r_start + 3) * dst_stride_n + col] = s3;
        }
    }

    /** @brief Helper to evaluate one direct L1 row using SMEM-cached src row index (prevents 64-bit ptr hoisting!). */
    template <uint8_t CodebookId>
    __device__ __forceinline__ float evalDirectRowCached(
        const int32_t (&w_words)[8],
        const int32_t *__restrict__ src_rows4,
        int r,
        const int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        unsigned b,
        int act_stride_k,
        int act_stride_blocks,
        const DecodedVerifierBlockScale &ws)
    {
        const int src = src_rows4[r];
        return evalDirectBlockContribution<CodebookId>(
            w_words,
            act_codes + static_cast<std::size_t>(src) * act_stride_k + b * 32u,
            __ldg(act_scales + static_cast<std::size_t>(src) * act_stride_blocks + b),
            ws);
    }

    /** @brief Helper to evaluate one direct L1 Q8_0 2-lane row using SMEM-cached src row index. */
    __device__ __forceinline__ float evalDirectQ8Row2LaneCached(
        const int4 &w4,
        float ws,
        const int32_t *__restrict__ src_rows4,
        int r,
        const int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        unsigned b,
        int act_stride_k,
        int act_stride_blocks,
        unsigned half_part)
    {
        const int src = src_rows4[r];
        return evalDirectQ8Row2Lane(
            w4, ws,
            act_codes + static_cast<std::size_t>(src) * act_stride_k + b * 32u,
            __ldg(act_scales + static_cast<std::size_t>(src) * act_stride_blocks + b),
            half_part);
    }

    /**
     * @brief Shared 0-ULP sm_86 m16n8k32 K32 block evaluator across all 19 NativeQuantised codebooks.
     *
     * - `Q8_0 (19)`: ZERO SMEM, ZERO `__syncwarp()`, direct-register `wt_w` + `mmaM16N8K32`.
     * - All other 18 codebooks: 32-lane `decodeVerifierMmaB8` + `ldmatrix` + hoisted `decodeBlockScaleOnce`
     *   (decoded ONCE per column, reused across `row0` and `row1`), 1 `__syncwarp()`, register `__shfl_xor_sync` sums.
     * - `!has_hi` (`r_cnt <= 8`): skips all `row1` activation sums and FP32 scale arithmetic!
     */
    template <uint8_t CodebookId>
    __device__ __forceinline__ void evalMmaK32BlockContribution(
        const DeviceNativeQuantisedMatrixDesc &w,
        unsigned b,
        unsigned col_base8,
        const uint32_t (&a)[4],
        float sc0,
        float sc1,
        bool has_hi,
        int8_t *__restrict__ warp_b,
        unsigned lane,
        float (&part)[4])
    {
#if __CUDA_ARCH__ >= 800
        using namespace ::llaminar2::cuda_native_quantised;
        using Traits = CodebookTraits<CodebookId>;
        constexpr bool kNeedsSums = Traits::is_asymmetric || Traits::is_dual_scale_asym || Traits::is_iq1_m;

        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned lane_row = lane >> 2;
        const unsigned kword = lane & 3u;
        const unsigned out_col = col_base8 + kword * 2u;
        const bool valid_col0 = out_col < n;
        const bool valid_col1 = (out_col + 1u) < n;

        if constexpr (CodebookId == 19)
        {
            const auto *wt_w = reinterpret_cast<const uint32_t *>(w.payload);
            const auto *w_scales = static_cast<const uint16_t *>(w.scales);
            const unsigned src_col = col_base8 + lane_row;
            uint32_t bm[2] = {0u, 0u};
            if (src_col < n)
            {
                const std::size_t w_off = (static_cast<std::size_t>(b) * n + src_col) * 8u + kword;
                bm[0] = wt_w[w_off];
                bm[1] = wt_w[w_off + 4u];
            }
            int32_t dot[4] = {0, 0, 0, 0};
            mmaM16N8K32(dot, a, bm);
            const std::size_t s_off = static_cast<std::size_t>(b) * n + out_col;
            const float w0 = valid_col0 ? __half2float(__ushort_as_half(w_scales[s_off])) : 0.0f;
            const float w1 = valid_col1 ? __half2float(__ushort_as_half(w_scales[s_off + 1u])) : 0.0f;
            part[0] = __fadd_rn(part[0], device_native_quantised_contract::singleScaleBlock(dot[0], w0, sc0));
            part[1] = __fadd_rn(part[1], device_native_quantised_contract::singleScaleBlock(dot[1], w1, sc0));
            if (has_hi)
            {
                part[2] = __fadd_rn(part[2], device_native_quantised_contract::singleScaleBlock(dot[2], w0, sc1));
                part[3] = __fadd_rn(part[3], device_native_quantised_contract::singleScaleBlock(dot[3], w1, sc1));
            }
        }
        else
        {
            decodeVerifierMmaB8<CodebookId>(
                w.payload, warp_b, static_cast<int>(b), static_cast<int>(n), static_cast<int>(col_base8), lane);
            // Pack primary + secondary (or primary + qh for IQ1_M) into ONE 32-bit register:
            // halves shuffle traffic, eliminates uint16_t register pairs, and drops 3-4 peak regs -> 0B spills!
            uint32_t my_ps = 0u;
            uint32_t my_emin = 0u;
            if (lane < 8u && (col_base8 + lane) < n)
            {
                const auto meta_planes = ::llaminar2::native_quantised_scale::metadataPlanes(w);
                const unsigned gcol = col_base8 + lane;
                const auto words = ::llaminar2::native_quantised_scale::loadBlockMetadata<CodebookId>(
                    meta_planes, ::llaminar2::native_quantised_scale::blockMajorAddress(
                        meta_planes, static_cast<int>(b), static_cast<int>(gcol), static_cast<int>(n)));
                my_ps = static_cast<uint32_t>(words.primary);
                if constexpr (Traits::requires_secondary_metadata)
                    my_ps |= (static_cast<uint32_t>(words.secondary) << 16);
                if constexpr (Traits::is_dual_scale_asym)
                    my_emin = words.emin;
                if constexpr (Traits::is_iq1_m)
                {
                    const uint8_t *pay = w.payload + (static_cast<std::size_t>(b) * n + gcol) * Traits::payload_bytes;
                    const uint32_t qh = static_cast<uint32_t>(pay[4]) | (static_cast<uint32_t>(pay[5]) << 8);
                    my_ps |= (qh << 16);
                }
            }
            __syncwarp();

            uint32_t b_frag[2];
            mmaLoadB(b_frag, warp_b, lane);
            int32_t dot_lo[4] = {0, 0, 0, 0};
            int32_t dot_hi[4] = {0, 0, 0, 0};
            if constexpr (Traits::is_dual_scale)
            {
                const uint32_t b_lo[2] = {b_frag[0], 0u};
                const uint32_t b_hi[2] = {0u, b_frag[1]};
                mmaM16N8K32(dot_lo, a, b_lo);
                mmaM16N8K32(dot_hi, a, b_hi);
            }
            else
            {
                mmaM16N8K32(dot_lo, a, b_frag);
            }

            // Full-warp __shfl_sync after mmaLoadB also guarantees all 32 lanes finished reading warp_b!
            // Shuffle c_lo on demand, consume col0, THEN shuffle c_hi (keeps only my_ps + my_emin live -> -3 regs -> 0B spills!).
            const unsigned c_lo = kword * 2u;
            const unsigned c_hi = c_lo + 1u;

            if constexpr (!kNeedsSums)
            {
                // 13 of 19 codebooks (Q6_K, IQ2_*, Q2_0, IQ1_S, IQ3_*, IQ4_*, Q4_0):
                // Evaluate col0 (row0 + row1) then col1 (row0 + row1) -> decodeBlockScaleOnce runs ONCE per col!
                const uint32_t ps0 = __shfl_sync(0xffffffffu, my_ps, c_lo);
                if (valid_col0)
                {
                    const DecodedVerifierBlockScale ws0 = decodeBlockScaleOnce<CodebookId>(
                        static_cast<uint16_t>(ps0 & 0xffffu), static_cast<uint16_t>(ps0 >> 16), 0u, 0u);
                    part[0] = __fadd_rn(part[0], evalReducedTermsPreDecoded<CodebookId>(
                        dot_lo[0], dot_hi[0], sc0, ws0, 0, 0, 0, 0));
                    if (has_hi)
                    {
                        part[2] = __fadd_rn(part[2], evalReducedTermsPreDecoded<CodebookId>(
                            dot_lo[2], dot_hi[2], sc1, ws0, 0, 0, 0, 0));
                    }
                }
                const uint32_t ps1 = __shfl_sync(0xffffffffu, my_ps, c_hi);
                if (valid_col1)
                {
                    const DecodedVerifierBlockScale ws1 = decodeBlockScaleOnce<CodebookId>(
                        static_cast<uint16_t>(ps1 & 0xffffu), static_cast<uint16_t>(ps1 >> 16), 0u, 0u);
                    part[1] = __fadd_rn(part[1], evalReducedTermsPreDecoded<CodebookId>(
                        dot_lo[1], dot_hi[1], sc0, ws1, 0, 0, 0, 0));
                    if (has_hi)
                    {
                        part[3] = __fadd_rn(part[3], evalReducedTermsPreDecoded<CodebookId>(
                            dot_lo[3], dot_hi[3], sc1, ws1, 0, 0, 0, 0));
                    }
                }
            }
            else
            {
                // Evaluate row0 FIRST so r0 sums + dot[0..1] + a[0,2] die before row1 (frees 8-10 regs -> 0B spills!)
                {
                    int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                    int32_t sl = __dp4a(static_cast<int32_t>(a[0]), 0x01010101, 0);
                    int32_t sh_s = __dp4a(static_cast<int32_t>(a[2]), 0x01010101, 0);
                    sl += __shfl_xor_sync(0xffffffffu, sl, 1);
                    sh_s += __shfl_xor_sync(0xffffffffu, sh_s, 1);
                    if constexpr (Traits::is_iq1_m)
                    {
                        const unsigned base4 = lane & ~3u;
                        s0 = __shfl_sync(0xffffffffu, sl, base4);
                        s1 = __shfl_sync(0xffffffffu, sl, base4 | 2u);
                        s2 = __shfl_sync(0xffffffffu, sh_s, base4);
                        s3 = __shfl_sync(0xffffffffu, sh_s, base4 | 2u);
                    }
                    else
                    {
                        s0 = sl + __shfl_xor_sync(0xffffffffu, sl, 2);
                        s2 = sh_s + __shfl_xor_sync(0xffffffffu, sh_s, 2);
                    }
                    const uint32_t ps0 = __shfl_sync(0xffffffffu, my_ps, c_lo);
                    uint32_t emin0 = 0u;
                    if constexpr (Traits::is_dual_scale_asym)
                        emin0 = __shfl_sync(0xffffffffu, my_emin, c_lo);
                    if (valid_col0)
                    {
                        const uint16_t hi0 = static_cast<uint16_t>(ps0 >> 16);
                        const DecodedVerifierBlockScale ws0 = decodeBlockScaleOnce<CodebookId>(
                            static_cast<uint16_t>(ps0 & 0xffffu),
                            Traits::is_iq1_m ? 0u : hi0, emin0, Traits::is_iq1_m ? hi0 : 0u);
                        part[0] = __fadd_rn(part[0], evalReducedTermsPreDecoded<CodebookId>(
                            dot_lo[0], dot_hi[0], sc0, ws0, s0, s1, s2, s3));
                    }
                    const uint32_t ps1 = __shfl_sync(0xffffffffu, my_ps, c_hi);
                    uint32_t emin1 = 0u;
                    if constexpr (Traits::is_dual_scale_asym)
                        emin1 = __shfl_sync(0xffffffffu, my_emin, c_hi);
                    if (valid_col1)
                    {
                        const uint16_t hi1 = static_cast<uint16_t>(ps1 >> 16);
                        const DecodedVerifierBlockScale ws1 = decodeBlockScaleOnce<CodebookId>(
                            static_cast<uint16_t>(ps1 & 0xffffu),
                            Traits::is_iq1_m ? 0u : hi1, emin1, Traits::is_iq1_m ? hi1 : 0u);
                        part[1] = __fadd_rn(part[1], evalReducedTermsPreDecoded<CodebookId>(
                            dot_lo[1], dot_hi[1], sc0, ws1, s0, s1, s2, s3));
                    }
                }
                if (has_hi)
                {
                    int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                    int32_t sl = __dp4a(static_cast<int32_t>(a[1]), 0x01010101, 0);
                    int32_t sh_s = __dp4a(static_cast<int32_t>(a[3]), 0x01010101, 0);
                    sl += __shfl_xor_sync(0xffffffffu, sl, 1);
                    sh_s += __shfl_xor_sync(0xffffffffu, sh_s, 1);
                    if constexpr (Traits::is_iq1_m)
                    {
                        const unsigned base4 = lane & ~3u;
                        s0 = __shfl_sync(0xffffffffu, sl, base4);
                        s1 = __shfl_sync(0xffffffffu, sl, base4 | 2u);
                        s2 = __shfl_sync(0xffffffffu, sh_s, base4);
                        s3 = __shfl_sync(0xffffffffu, sh_s, base4 | 2u);
                    }
                    else
                    {
                        s0 = sl + __shfl_xor_sync(0xffffffffu, sl, 2);
                        s2 = sh_s + __shfl_xor_sync(0xffffffffu, sh_s, 2);
                    }
                    const uint32_t ps0 = __shfl_sync(0xffffffffu, my_ps, c_lo);
                    uint32_t emin0 = 0u;
                    if constexpr (Traits::is_dual_scale_asym)
                        emin0 = __shfl_sync(0xffffffffu, my_emin, c_lo);
                    if (valid_col0)
                    {
                        const uint16_t hi0 = static_cast<uint16_t>(ps0 >> 16);
                        const DecodedVerifierBlockScale ws0 = decodeBlockScaleOnce<CodebookId>(
                            static_cast<uint16_t>(ps0 & 0xffffu),
                            Traits::is_iq1_m ? 0u : hi0, emin0, Traits::is_iq1_m ? hi0 : 0u);
                        part[2] = __fadd_rn(part[2], evalReducedTermsPreDecoded<CodebookId>(
                            dot_lo[2], dot_hi[2], sc1, ws0, s0, s1, s2, s3));
                    }
                    const uint32_t ps1 = __shfl_sync(0xffffffffu, my_ps, c_hi);
                    uint32_t emin1 = 0u;
                    if constexpr (Traits::is_dual_scale_asym)
                        emin1 = __shfl_sync(0xffffffffu, my_emin, c_hi);
                    if (valid_col1)
                    {
                        const uint16_t hi1 = static_cast<uint16_t>(ps1 >> 16);
                        const DecodedVerifierBlockScale ws1 = decodeBlockScaleOnce<CodebookId>(
                            static_cast<uint16_t>(ps1 & 0xffffu),
                            Traits::is_iq1_m ? 0u : hi1, emin1, Traits::is_iq1_m ? hi1 : 0u);
                        part[3] = __fadd_rn(part[3], evalReducedTermsPreDecoded<CodebookId>(
                            dot_lo[3], dot_hi[3], sc1, ws1, s0, s1, s2, s3));
                    }
                }
            }
        }
#else
        (void)w; (void)b; (void)col_base8; (void)a; (void)sc0; (void)sc1;
        (void)has_hi; (void)warp_b; (void)lane; (void)part;
#endif
    }

    /** @brief Stage up to 8 contiguous rows of one K32 activation block into SMEM (lane_id < rc active). */
    template <bool NeedsSums, bool DualAsymFloat = false>
    __device__ __forceinline__ void stageVerifierActBlock8Contiguous(
        VerifierActBlockStage8 &dst,
        const int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        int r0,
        int rc,
        unsigned b,
        int act_stride_k,
        int act_stride_blocks,
        unsigned lane_in_group,
        bool group_active)
    {
        if (group_active && static_cast<int>(lane_in_group) < rc)
        {
            const int sr = r0 + static_cast<int>(lane_in_group);
            const int4 *a4 = reinterpret_cast<const int4 *>(
                act_codes + static_cast<std::size_t>(sr) * act_stride_k + b * 32u);
            const int4 lo = __ldg(a4);
            const int4 hi = __ldg(a4 + 1);
            dst.lo[lane_in_group] = lo;
            dst.hi[lane_in_group] = hi;
            dst.scale[lane_in_group] = __ldg(act_scales + static_cast<std::size_t>(sr) * act_stride_blocks + b);
            if constexpr (NeedsSums)
            {
                const int32_t s0 = __dp4a(lo.y, 0x01010101, __dp4a(lo.x, 0x01010101, 0));
                const int32_t s1 = __dp4a(lo.w, 0x01010101, __dp4a(lo.z, 0x01010101, 0));
                const int32_t s2 = __dp4a(hi.y, 0x01010101, __dp4a(hi.x, 0x01010101, 0));
                const int32_t s3 = __dp4a(hi.w, 0x01010101, __dp4a(hi.z, 0x01010101, 0));
                if constexpr (DualAsymFloat)
                {
                    dst.sf_lo[lane_in_group] = static_cast<float>(s0 + s1);
                    dst.sf_hi[lane_in_group] = static_cast<float>(s2 + s3);
                }
                else
                {
                    dst.s0[lane_in_group] = static_cast<int16_t>(s0);
                    dst.s1[lane_in_group] = static_cast<int16_t>(s1);
                    dst.s2[lane_in_group] = static_cast<int16_t>(s2);
                    dst.s3[lane_in_group] = static_cast<int16_t>(s3);
                }
            }
        }
    }

    /** @brief Stage up to 8 gathered rows of one K32 activation block into SMEM (lane < rc active). */
    template <bool NeedsSums>
    __device__ __forceinline__ void stageVerifierActBlock8Gathered(
        VerifierActBlockStage8 &dst,
        const int32_t *__restrict__ srows,
        const int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        int rc,
        unsigned b,
        int act_stride_k,
        int act_stride_blocks,
        unsigned lane)
    {
        if (static_cast<int>(lane) < rc)
        {
            const unsigned sr = static_cast<unsigned>(srows[lane]);
            const int4 *a4 = reinterpret_cast<const int4 *>(
                act_codes + static_cast<std::size_t>(sr) * act_stride_k + b * 32u);
            const int4 lo = __ldg(a4);
            const int4 hi = __ldg(a4 + 1);
            dst.lo[lane] = lo;
            dst.hi[lane] = hi;
            dst.scale[lane] = __ldg(act_scales + static_cast<std::size_t>(sr) * act_stride_blocks + b);
            if constexpr (NeedsSums)
            {
                dst.s0[lane] = static_cast<int16_t>(__dp4a(lo.y, 0x01010101, __dp4a(lo.x, 0x01010101, 0)));
                dst.s1[lane] = static_cast<int16_t>(__dp4a(lo.w, 0x01010101, __dp4a(lo.z, 0x01010101, 0)));
                dst.s2[lane] = static_cast<int16_t>(__dp4a(hi.y, 0x01010101, __dp4a(hi.x, 0x01010101, 0)));
                dst.s3[lane] = static_cast<int16_t>(__dp4a(hi.w, 0x01010101, __dp4a(hi.z, 0x01010101, 0)));
            }
        }
    }

    /** @brief Stage up to 8 packed-row gathered rows (`packed_rows[r0+lane] >> 8`) into SMEM (`hl < rc` active). */
    template <bool NeedsSums, bool DualAsymFloat = false>
    __device__ __forceinline__ void stageVerifierActBlock8Packed(
        VerifierActBlockStage8 &dst,
        const int32_t *__restrict__ packed_rows,
        const int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        int r0,
        int rc,
        unsigned b,
        int act_stride_k,
        int act_stride_blocks,
        unsigned lane_in_group,
        bool group_active)
    {
        if (group_active && static_cast<int>(lane_in_group) < rc)
        {
            const unsigned sr = static_cast<unsigned>(__ldg(packed_rows + r0 + static_cast<int>(lane_in_group)) >> 8);
            const int4 *a4 = reinterpret_cast<const int4 *>(
                act_codes + static_cast<std::size_t>(sr) * act_stride_k + b * 32u);
            const int4 lo = __ldg(a4);
            const int4 hi = __ldg(a4 + 1);
            dst.lo[lane_in_group] = lo;
            dst.hi[lane_in_group] = hi;
            dst.scale[lane_in_group] = __ldg(act_scales + static_cast<std::size_t>(sr) * act_stride_blocks + b);
            if constexpr (NeedsSums)
            {
                const int32_t s0 = __dp4a(lo.y, 0x01010101, __dp4a(lo.x, 0x01010101, 0));
                const int32_t s1 = __dp4a(lo.w, 0x01010101, __dp4a(lo.z, 0x01010101, 0));
                const int32_t s2 = __dp4a(hi.y, 0x01010101, __dp4a(hi.x, 0x01010101, 0));
                const int32_t s3 = __dp4a(hi.w, 0x01010101, __dp4a(hi.z, 0x01010101, 0));
                if constexpr (DualAsymFloat)
                {
                    dst.sf_lo[lane_in_group] = static_cast<float>(s0 + s1);
                    dst.sf_hi[lane_in_group] = static_cast<float>(s2 + s3);
                }
                else
                {
                    dst.s0[lane_in_group] = static_cast<int16_t>(s0);
                    dst.s1[lane_in_group] = static_cast<int16_t>(s1);
                    dst.s2[lane_in_group] = static_cast<int16_t>(s2);
                    dst.s3[lane_in_group] = static_cast<int16_t>(s3);
                }
            }
        }
    }

    /**
     * @brief Roofline 16-col x 16-half-warp Register-Direct DP4A Row16 projection (`M = 1..16`, 0-ULP, 0B spills!).
     *
     * Unified for dense (GDN/QSA/Shared) AND gathered routed MoE (`Gathered=true`): reads and decodes every weight
     * block ONCE across ALL `1 <= live_rows <= 16` rows (rows 0..7 in registers `a0..a7`, rows 8..15 reusing the
     * already-decoded `ww[8]+ws` into bank-conflict-free SMEM `dp16.partials`), with 1 single CTA fold for all 16 rows!
     */
    template <uint8_t CodebookId, bool SplitQGate = false, bool Gathered = false, bool Row16 = true>
    __device__ __forceinline__ void verifierTile16Dp4aRow8Raw(
        const DeviceNativeQuantisedMatrixDesc &w,
        unsigned kb,
        unsigned bps,
        unsigned col_base16,
        int live_rows,
        const int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        VerifierProjectShared &sh,
        float *__restrict__ dst,
        unsigned dst_row_base = 0u,
        const int32_t *__restrict__ packed_rows = nullptr,
        float *__restrict__ dst_q = nullptr,
        float *__restrict__ dst_gate = nullptr,
        int q_dim = 0,
        const uint32_t *__restrict__ smem_iq2_lut = nullptr)
    {
        using Traits = ::llaminar2::cuda_native_quantised::CodebookTraits<CodebookId>;
        constexpr bool kNeedsSums = Traits::is_asymmetric || Traits::is_dual_scale_asym || Traits::is_iq1_m;
        constexpr bool kDualAsym = Traits::is_dual_scale_asym;

        const unsigned tid = threadIdx.x;
        const unsigned hw = tid >> 4;   // 0..15 half-warp = K-partition slot (and output row!)
        const unsigned hl = tid & 15u;  // 0..15 col within 16-col tile!
        if (col_base16 >= static_cast<unsigned>(w.n))
            return;

        constexpr int kStep = Row16 ? 16 : 8;
#pragma unroll 1
        for (int r_base = 0; r_base < live_rows; r_base += kStep)
        {
            const int r_rem = min(kStep, live_rows - r_base);
            const int rc0 = min(8, r_rem);
            const int rc1 = Row16 ? max(0, r_rem - 8) : 0;
            float out_acc = 0.0f;

#pragma unroll 1
            for (unsigned p_base = 0u; p_base < kb; p_base += 16u)
            {
                const unsigned chunk = min(16u, kb - p_base);
                const bool active_hw = (hw < chunk);
                const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
                const unsigned b_begin = (p_base + hw) * bps;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                if constexpr (Row16)
                {
                    if (active_hw && rc1 > 0)
                    {
#pragma unroll 1
                        for (int ri = 0; ri < rc1; ++ri)
                            sh.dp16.partials[hw][8 + ri][hl] = 0.0f;
                    }
                }
#pragma unroll 1
                for (unsigned bi = 0u; bi < bps; ++bi)
                {
                    const unsigned b = b_begin + bi;
                    const bool valid_b = active_hw && (b < blocks);
                    if constexpr (Gathered)
                        stageVerifierActBlock8Packed<kNeedsSums, kDualAsym>(
                            sh.dp16.act8[hw], packed_rows, act_codes, act_scales, r_base, rc0, b,
                            static_cast<int>(blocks * 32u), static_cast<int>(blocks), hl, valid_b);
                    else
                        stageVerifierActBlock8Contiguous<kNeedsSums, kDualAsym>(
                            sh.dp16.act8[hw], act_codes, act_scales, r_base, rc0, b,
                            static_cast<int>(blocks * 32u), static_cast<int>(blocks), hl, valid_b);
                    __syncwarp();
                    const unsigned col = col_base16 + hl;
                    if (valid_b && col < static_cast<unsigned>(w.n))
                    {
                        int32_t ww[8];
                        DecodedVerifierBlockScale ws;
                        decodeSingleColBlockWords<CodebookId>(w, b, col, ww, ws, smem_iq2_lut);
                        const auto &st = sh.dp16.act8[hw];
                        a0 = __fadd_rn(a0, evalStagedBlockContribution<CodebookId, kDualAsym>(ww, st, 0, ws));
                        if (rc0 > 1) a1 = __fadd_rn(a1, evalStagedBlockContribution<CodebookId, kDualAsym>(ww, st, 1, ws));
                        if (rc0 > 2) a2 = __fadd_rn(a2, evalStagedBlockContribution<CodebookId, kDualAsym>(ww, st, 2, ws));
                        if (rc0 > 3) a3 = __fadd_rn(a3, evalStagedBlockContribution<CodebookId, kDualAsym>(ww, st, 3, ws));
                        if (rc0 > 4) a4 = __fadd_rn(a4, evalStagedBlockContribution<CodebookId, kDualAsym>(ww, st, 4, ws));
                        if (rc0 > 5) a5 = __fadd_rn(a5, evalStagedBlockContribution<CodebookId, kDualAsym>(ww, st, 5, ws));
                        if (rc0 > 6) a6 = __fadd_rn(a6, evalStagedBlockContribution<CodebookId, kDualAsym>(ww, st, 6, ws));
                        if (rc0 > 7) a7 = __fadd_rn(a7, evalStagedBlockContribution<CodebookId, kDualAsym>(ww, st, 7, ws));
                        if constexpr (Row16)
                        {
                            if (rc1 > 0)
                            {
                                const int stride_k = static_cast<int>(blocks * 32u);
                                const int stride_b = static_cast<int>(blocks);
#pragma unroll 1
                                for (int ri = 0; ri < rc1; ++ri)
                                {
                                    const unsigned sr = Gathered
                                        ? static_cast<unsigned>(__ldg(packed_rows + r_base + 8 + ri) >> 8)
                                        : static_cast<unsigned>(r_base + 8 + ri);
                                    const float c = evalDirectBlockContribution<CodebookId>(
                                        ww,
                                        act_codes + static_cast<std::size_t>(sr) * stride_k + b * 32u,
                                        __ldg(act_scales + static_cast<std::size_t>(sr) * stride_b + b),
                                        ws);
                                    sh.dp16.partials[hw][8 + ri][hl] = __fadd_rn(sh.dp16.partials[hw][8 + ri][hl], c);
                                }
                            }
                        }
                    }
                    __syncwarp();
                }
                if (active_hw)
                {
                    sh.dp16.partials[hw][0][hl] = a0;
                    if (rc0 > 1) sh.dp16.partials[hw][1][hl] = a1;
                    if (rc0 > 2) sh.dp16.partials[hw][2][hl] = a2;
                    if (rc0 > 3) sh.dp16.partials[hw][3][hl] = a3;
                    if (rc0 > 4) sh.dp16.partials[hw][4][hl] = a4;
                    if (rc0 > 5) sh.dp16.partials[hw][5][hl] = a5;
                    if (rc0 > 6) sh.dp16.partials[hw][6][hl] = a6;
                    if (rc0 > 7) sh.dp16.partials[hw][7][hl] = a7;
                }
                __syncthreads();
                const unsigned out_gcol = col_base16 + hl;
                if (static_cast<int>(hw) < r_rem && out_gcol < static_cast<unsigned>(w.n))
                {
#pragma unroll 1
                    for (unsigned po = 0u; po < chunk; ++po)
                        out_acc = __fadd_rn(out_acc, sh.dp16.partials[po][hw][hl]);
                }
                __syncthreads();
            }
            const unsigned out_gcol = col_base16 + hl;
            const unsigned n = static_cast<unsigned>(w.n);
            if (static_cast<int>(hw) < r_rem && out_gcol < n)
            {
                const unsigned r = dst_row_base + static_cast<unsigned>(r_base) + hw;
                if constexpr (SplitQGate)
                {
                    const unsigned head = out_gcol >> 9;
                    const unsigned within = out_gcol & 511u;
                    if (within < 256u)
                        dst_q[static_cast<std::size_t>(r) * q_dim + head * 256u + within] = out_acc;
                    else
                        dst_gate[static_cast<std::size_t>(r) * q_dim + head * 256u + (within - 256u)] = out_acc;
                }
                else
                {
                    dst[static_cast<std::size_t>(r) * n + out_gcol] = out_acc;
                }
            }
        }
    }

    /** @brief Projection-descriptor wrapper for `verifierTile16Dp4aRow8Raw`. */
    template <uint8_t CodebookId, bool SplitQGate = false, bool Row16 = true>
    __device__ __forceinline__ void verifierTile16Dp4aRow8(
        const VerifierProjection &proj,
        unsigned col_base16,
        int live_rows,
        const int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        VerifierProjectShared &sh,
        float *__restrict__ dst_q = nullptr,
        float *__restrict__ dst_gate = nullptr,
        int q_dim = 0,
        float *__restrict__ override_dst = nullptr)
    {
        verifierTile16Dp4aRow8Raw<CodebookId, SplitQGate, false, Row16>(
            proj.weights, static_cast<unsigned>(proj.k_partitions), static_cast<unsigned>(proj.blocks_per_partition),
            col_base16, live_rows, act_codes, act_scales, sh,
            override_dst ? override_dst : proj.output, 0u, nullptr, dst_q, dst_gate, q_dim);
    }

    /** @brief Runtime-dispatched all-19-codebook wrapper for `verifierTile16Dp4aRow8` (Row8 for 0B-spill GeneralCompat). */
    template <bool SplitQGate = false>
    static __device__ __forceinline__ void verifierTile16Dp4aRow8Dynamic(
        const VerifierProjection &proj,
        unsigned col_base16,
        int live_rows,
        const int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        VerifierProjectShared &sh,
        float *__restrict__ dst_q = nullptr,
        float *__restrict__ dst_gate = nullptr,
        int q_dim = 0,
        float *__restrict__ override_dst = nullptr)
    {
        switch (proj.weights.codebook_id)
        {
#define LLAMINAR_DP16_CASE(CB) case CB: verifierTile16Dp4aRow8<CB, SplitQGate, false>(proj, col_base16, live_rows, act_codes, act_scales, sh, dst_q, dst_gate, q_dim, override_dst); return;
        LLAMINAR_DP16_CASE(19) LLAMINAR_DP16_CASE(8) LLAMINAR_DP16_CASE(7) LLAMINAR_DP16_CASE(5)
        LLAMINAR_DP16_CASE(6)  LLAMINAR_DP16_CASE(0) LLAMINAR_DP16_CASE(4) LLAMINAR_DP16_CASE(24)
        LLAMINAR_DP16_CASE(25) LLAMINAR_DP16_CASE(26) LLAMINAR_DP16_CASE(9) LLAMINAR_DP16_CASE(10)
        LLAMINAR_DP16_CASE(11) LLAMINAR_DP16_CASE(12) LLAMINAR_DP16_CASE(13) LLAMINAR_DP16_CASE(14)
        LLAMINAR_DP16_CASE(15) LLAMINAR_DP16_CASE(16) LLAMINAR_DP16_CASE(17)
#undef LLAMINAR_DP16_CASE
        default: __trap();
        }
    }

    /**
     * @brief Unified single-pass M = 1..16 tile reduction (32-col into regs OR dual-tile 64-col direct write).
     *
     * Key optimizations:
     * - Hoisted per-block weight scale decode (`DecodedVerifierBlockScale`), computed ONCE per K32 block.
     * - `cnt == 1` fast path: ZERO SMEM staging / `__syncwarp()`, 1-barrier `kb == 16`!
     * - `cnt >= 2`: cooperative 32-lane `stageWarpActBlock` -> fast `LDS.128` broadcast (zero L1 thrash!).
     * - `RegRows8` (`true` on specialized shards, `false` on `GeneralCompat`): keeps rows `0..7` in registers
     *   (ZERO SMEM RMW + 1 barrier per `p_base` for ALL `M <= 8`, halves SMEM RMW for `M = 9..16`!).
     */
    template <uint8_t CodebookId, bool Dual64 = false, bool RegRows8 = true>
    __device__ __forceinline__ void verifierReduceOrDualWriteTile(
        const DeviceNativeQuantisedMatrixDesc &w,
        unsigned col_base,
        int cnt,
        unsigned kb,
        unsigned bps,
        const std::int32_t *__restrict__ packed_rows,
        bool gather_input,
        const int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        int act_stride_k,
        int act_stride_blocks,
        VerifierProjectShared &sh,
        float &t_lo,
        float &t_hi,
        float *__restrict__ dst_out = nullptr,
        int dst_stride_n = 0,
        bool scatter_route_partials = false,
        int top_k = 0)
    {
        using namespace ::llaminar2::cuda_native_quantised;
        using Traits = CodebookTraits<CodebookId>;
        constexpr bool kNeedsSums = Traits::is_asymmetric || Traits::is_dual_scale_asym || Traits::is_iq1_m;
        constexpr int kRegRows = RegRows8 ? 8 : 1;

        const unsigned warp = threadIdx.x >> 5;
        const unsigned lane = threadIdx.x & 31u;
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);

        t_lo = 0.0f;
        t_hi = 0.0f;

        if constexpr (CodebookId == 19)
        {
            const auto *w_scales = static_cast<const uint16_t *>(w.scales);
            const unsigned dp_w = warp >> 1;      // 0..3 K-partition slot
            const unsigned st_w = warp & 1u;      // 0..1 16-col sub-tile
            const unsigned half_lane = lane >> 1; // 0..15 col within sub-tile
            const unsigned half_part = lane & 1u; // 0..1 int4 half
            const unsigned out_c = st_w * 16u + half_lane;
            constexpr unsigned kSubCnt = Dual64 ? 2u : 1u;
            const int src0 = (cnt == 1 && gather_input) ? (packed_rows[0] >> 8) : 0;

#pragma unroll 1
            for (unsigned sub = 0u; sub < kSubCnt; ++sub)
            {
                const unsigned cb = col_base + sub * 32u;
                if (cb >= n)
                    break;
                const unsigned col = cb + lane;
                const bool valid_col = col < n;
                const unsigned gcol = cb + out_c;
                const bool gvalid = gcol < n;
                float lo_val = 0.0f;
                float hi_val = 0.0f;

                if (cnt == 1)
                {
                    const int8_t *a_row = act_codes + static_cast<std::size_t>(src0) * act_stride_k;
                    const float *sc_row = act_scales + static_cast<std::size_t>(src0) * act_stride_blocks;
#pragma unroll 1
                    for (unsigned p_base = 0u; p_base < kb; p_base += 16u)
                    {
                        const unsigned chunk = min(16u, kb - p_base);
#pragma unroll 1
                        for (unsigned po = dp_w; po < chunk; po += 4u)
                        {
                            const unsigned p = p_base + po;
                            const unsigned blk_begin = p * bps;
                            const unsigned blk_end = min(blocks, blk_begin + bps);
                            float s0 = 0.0f;
#pragma unroll 1
                            for (unsigned b = blk_begin; b < blk_end; ++b)
                            {
                                int4 w4 = make_int4(0, 0, 0, 0);
                                float ws = 0.0f;
                                if (gvalid)
                                {
                                    const std::size_t elem = static_cast<std::size_t>(b) * n + gcol;
                                    w4 = reinterpret_cast<const int4 *>(w.payload + elem * 32u)[half_part];
                                    if (half_part == 0u) ws = __half2float(__ushort_as_half(w_scales[elem]));
                                }
                                const int4 a4 = __ldg(reinterpret_cast<const int4 *>(a_row + b * 32u) + half_part);
                                int32_t d = __dp4a(w4.w, a4.w, __dp4a(w4.z, a4.z, __dp4a(w4.y, a4.y, __dp4a(w4.x, a4.x, 0))));
                                d += __shfl_xor_sync(0xffffffffu, d, 1);
                                if (half_part == 0u)
                                    s0 = __fadd_rn(s0, device_native_quantised_contract::singleScaleBlock(d, ws, __ldg(sc_row + b)));
                            }
                            if (half_part == 0u)
                                sh.proj.partials_r0[po][out_c] = s0;
                        }
                        __syncthreads();
                        if (warp == 0u && valid_col)
                        {
#pragma unroll 1
                            for (unsigned d = 0u; d < chunk; ++d)
                                lo_val = __fadd_rn(lo_val, sh.proj.partials_r0[d][lane]);
                        }
                        __syncthreads();
                    }
                }
                else
                {
                    const bool fast_reg8 = RegRows8 && (cnt <= 8);
#pragma unroll 1
                    for (unsigned p_base = 0u; p_base < kb; p_base += 4u)
                    {
                        const unsigned chunk = min(4u, kb - p_base);
                        const bool active_warp = (dp_w < chunk);
                        const unsigned p = p_base + dp_w;
                        const unsigned blk_begin = p * bps;
                        const unsigned blk_end = min(blocks, blk_begin + bps);

                        float s[8] = {0,0,0,0,0,0,0,0};
                        if (active_warp && cnt > kRegRows && half_part == 0u)
                        {
#pragma unroll 1
                            for (int r = kRegRows; r < cnt; ++r)
                                sh.proj.acc_hi[dp_w][r - 1][out_c] = 0.0f;
                        }
                        if (active_warp)
                        {
#pragma unroll 1
                            for (unsigned b = blk_begin; b < blk_end; ++b)
                            {
                                stageWarpActBlock<false>(
                                    sh.proj.act[warp], cnt, packed_rows, gather_input,
                                    act_codes, act_scales, b, act_stride_k, act_stride_blocks, lane);
                                int4 w4 = make_int4(0, 0, 0, 0);
                                float ws = 0.0f;
                                if (gvalid)
                                {
                                    const std::size_t elem = static_cast<std::size_t>(b) * n + gcol;
                                    w4 = reinterpret_cast<const int4 *>(w.payload + elem * 32u)[half_part];
                                    if (half_part == 0u) ws = __half2float(__ushort_as_half(w_scales[elem]));
                                }
                                const auto &a = sh.proj.act[warp];
                                s[0] = __fadd_rn(s[0], evalStagedQ8Row2Lane(w4, ws, a, 0, half_part));
                                if constexpr (RegRows8)
                                {
                                    if (cnt > 1) s[1] = __fadd_rn(s[1], evalStagedQ8Row2Lane(w4, ws, a, 1, half_part));
                                    if (cnt > 2) s[2] = __fadd_rn(s[2], evalStagedQ8Row2Lane(w4, ws, a, 2, half_part));
                                    if (cnt > 3) s[3] = __fadd_rn(s[3], evalStagedQ8Row2Lane(w4, ws, a, 3, half_part));
                                    if (cnt > 4)
                                    {
                                        s[4] = __fadd_rn(s[4], evalStagedQ8Row2Lane(w4, ws, a, 4, half_part));
                                        if (cnt > 5) s[5] = __fadd_rn(s[5], evalStagedQ8Row2Lane(w4, ws, a, 5, half_part));
                                        if (cnt > 6) s[6] = __fadd_rn(s[6], evalStagedQ8Row2Lane(w4, ws, a, 6, half_part));
                                        if (cnt > 7) s[7] = __fadd_rn(s[7], evalStagedQ8Row2Lane(w4, ws, a, 7, half_part));
                                    }
                                }
                                if (cnt > kRegRows)
                                {
#pragma unroll 1
                                    for (int r = kRegRows; r < cnt; ++r)
                                    {
                                        const float cv = evalStagedQ8Row2Lane(w4, ws, a, r, half_part);
                                        if (half_part == 0u)
                                            sh.proj.acc_hi[dp_w][r - 1][out_c] = __fadd_rn(sh.proj.acc_hi[dp_w][r - 1][out_c], cv);
                                    }
                                }
                            }
                        }
                        if (!fast_reg8)
                            __syncthreads();
                        if (active_warp && half_part == 0u)
                        {
                            if (fast_reg8)
                            {
                                sh.proj.acc_hi[dp_w][7][out_c] = s[0];
                                if (cnt > 1) sh.proj.acc_hi[dp_w][0][out_c] = s[1];
                                if (cnt > 2) sh.proj.acc_hi[dp_w][1][out_c] = s[2];
                                if (cnt > 3) sh.proj.acc_hi[dp_w][2][out_c] = s[3];
                                if (cnt > 4) sh.proj.acc_hi[dp_w][3][out_c] = s[4];
                                if (cnt > 5) sh.proj.acc_hi[dp_w][4][out_c] = s[5];
                                if (cnt > 6) sh.proj.acc_hi[dp_w][5][out_c] = s[6];
                                if (cnt > 7) sh.proj.acc_hi[dp_w][6][out_c] = s[7];
                            }
                            else
                            {
                                sh.proj.partials_r0[dp_w][out_c] = s[0];
                                if constexpr (RegRows8)
                                {
#pragma unroll
                                    for (int r = 1; r < 8; ++r)
                                        if (r < cnt) sh.proj.acc_hi[dp_w][r - 1][out_c] = s[r];
                                }
                            }
                        }
                        __syncthreads();
                        if (valid_col)
                        {
                            if (static_cast<int>(warp) < cnt)
                            {
                                if (warp == 0u)
                                {
#pragma unroll 1
                                    for (unsigned d = 0u; d < chunk; ++d)
                                        lo_val = __fadd_rn(lo_val, fast_reg8 ? sh.proj.acc_hi[d][7][lane] : sh.proj.partials_r0[d][lane]);
                                }
                                else
                                {
#pragma unroll 1
                                    for (unsigned d = 0u; d < chunk; ++d)
                                        lo_val = __fadd_rn(lo_val, sh.proj.acc_hi[d][warp - 1u][lane]);
                                }
                            }
                            if (static_cast<int>(warp) + 8 < cnt)
                            {
#pragma unroll 1
                                for (unsigned d = 0u; d < chunk; ++d)
                                    hi_val = __fadd_rn(hi_val, sh.proj.acc_hi[d][warp + 7u][lane]);
                            }
                        }
                        __syncthreads();
                    }
                }

                if constexpr (Dual64)
                {
                    if (valid_col)
                    {
                        if (static_cast<int>(warp) < cnt)
                            storeVerifierOutputRow(dst_out, dst_stride_n, col, static_cast<int>(warp), lo_val,
                                                   scatter_route_partials, packed_rows, top_k);
                        if (static_cast<int>(warp) + 8 < cnt)
                            storeVerifierOutputRow(dst_out, dst_stride_n, col, static_cast<int>(warp) + 8, hi_val,
                                                   scatter_route_partials, packed_rows, top_k);
                    }
                }
                else
                {
                    t_lo = lo_val;
                    t_hi = hi_val;
                }
            }
            return;
        }

        // Non-Q8_0 codebooks
        const unsigned sub = Dual64 ? (warp >> 2) : 0u;
        const unsigned dp = Dual64 ? (warp & 3u) : warp;
        constexpr unsigned kPStep = Dual64 ? 4u : 8u;
        const unsigned col = col_base + sub * 32u + lane;
        const bool valid_col = col < n;

        if (cnt == 1)
        {
            const int src0 = gather_input ? (packed_rows[0] >> 8) : 0;
            const int8_t *a_row = act_codes + static_cast<std::size_t>(src0) * act_stride_k;
            const float *sc_row = act_scales + static_cast<std::size_t>(src0) * act_stride_blocks;
            constexpr unsigned kPChunk = Dual64 ? 8u : 16u;
            constexpr unsigned kPWarpStride = Dual64 ? 4u : 8u;
            const unsigned p_off = Dual64 ? (sub * 8u) : 0u;
            float acc = 0.0f;

#pragma unroll 1
            for (unsigned p_base = 0u; p_base < kb; p_base += kPChunk)
            {
                const unsigned chunk = min(kPChunk, kb - p_base);
#pragma unroll 1
                for (unsigned po = dp; po < chunk; po += kPWarpStride)
                {
                    float s0 = 0.0f;
                    if (valid_col)
                    {
                        const unsigned p = p_base + po;
                        const unsigned blk_begin = p * bps;
                        const unsigned blk_end = min(blocks, blk_begin + bps);
#pragma unroll 1
                        for (unsigned b = blk_begin; b < blk_end; ++b)
                        {
                            int32_t w_words[8];
                            DecodedVerifierBlockScale ws;
                            decodeSingleColBlockWords<CodebookId>(w, b, col, w_words, ws);
                            s0 = __fadd_rn(s0, evalDirectBlockContribution<CodebookId>(w_words, a_row + b * 32u, __ldg(sc_row + b), ws));
                        }
                    }
                    sh.proj.partials_r0[p_off + po][lane] = s0;
                }
                __syncthreads();
                if (dp == 0u && valid_col)
                {
#pragma unroll 1
                    for (unsigned d = 0u; d < chunk; ++d)
                        acc = __fadd_rn(acc, sh.proj.partials_r0[p_off + d][lane]);
                }
                __syncthreads();
            }
            if constexpr (Dual64)
            {
                if (dp == 0u && valid_col)
                    storeVerifierOutputRow(dst_out, dst_stride_n, col, 0, acc,
                                           scatter_route_partials, packed_rows, top_k);
            }
            else
            {
                t_lo = acc;
            }
            return;
        }

        const bool fast_reg8 = RegRows8 && (cnt <= 8);
#pragma unroll 1
        for (unsigned p_base = 0u; p_base < kb; p_base += kPStep)
        {
            const unsigned chunk = min(kPStep, kb - p_base);
            const bool active_warp = (dp < chunk);
            const unsigned p = p_base + dp;
            const unsigned blk_begin = p * bps;
            const unsigned blk_end = min(blocks, blk_begin + bps);

            float s[8] = {0,0,0,0,0,0,0,0};
            if (active_warp && cnt > kRegRows)
            {
#pragma unroll 1
                for (int r = kRegRows; r < cnt; ++r)
                    sh.proj.acc_hi[warp][r - 1][lane] = 0.0f;
            }

            if (active_warp)
            {
#pragma unroll 1
                for (unsigned b = blk_begin; b < blk_end; ++b)
                {
                    stageWarpActBlock<kNeedsSums>(
                        sh.proj.act[warp], cnt, packed_rows, gather_input,
                        act_codes, act_scales, b, act_stride_k, act_stride_blocks, lane);
                    if (valid_col)
                    {
                        int32_t w_words[8];
                        DecodedVerifierBlockScale ws;
                        decodeSingleColBlockWords<CodebookId>(w, b, col, w_words, ws);
                        const auto &a = sh.proj.act[warp];
                        s[0] = __fadd_rn(s[0], evalStagedBlockContribution<CodebookId>(w_words, a, 0, ws));
                        if constexpr (RegRows8)
                        {
                            if (cnt > 1) s[1] = __fadd_rn(s[1], evalStagedBlockContribution<CodebookId>(w_words, a, 1, ws));
                            if (cnt > 2) s[2] = __fadd_rn(s[2], evalStagedBlockContribution<CodebookId>(w_words, a, 2, ws));
                            if (cnt > 3) s[3] = __fadd_rn(s[3], evalStagedBlockContribution<CodebookId>(w_words, a, 3, ws));
                            if (cnt > 4)
                            {
                                s[4] = __fadd_rn(s[4], evalStagedBlockContribution<CodebookId>(w_words, a, 4, ws));
                                if (cnt > 5) s[5] = __fadd_rn(s[5], evalStagedBlockContribution<CodebookId>(w_words, a, 5, ws));
                                if (cnt > 6) s[6] = __fadd_rn(s[6], evalStagedBlockContribution<CodebookId>(w_words, a, 6, ws));
                                if (cnt > 7) s[7] = __fadd_rn(s[7], evalStagedBlockContribution<CodebookId>(w_words, a, 7, ws));
                            }
                        }
                        if (cnt > kRegRows)
                        {
#pragma unroll 1
                            for (int r = kRegRows; r < cnt; ++r)
                                sh.proj.acc_hi[warp][r - 1][lane] = __fadd_rn(
                                    sh.proj.acc_hi[warp][r - 1][lane],
                                    evalStagedBlockContribution<CodebookId>(w_words, a, r, ws));
                        }
                    }
                }
            }
            if (!fast_reg8)
                __syncthreads();

            if (active_warp)
            {
                if (fast_reg8)
                {
                    sh.proj.acc_hi[warp][7][lane] = s[0];
                    if (cnt > 1) sh.proj.acc_hi[warp][0][lane] = s[1];
                    if (cnt > 2) sh.proj.acc_hi[warp][1][lane] = s[2];
                    if (cnt > 3) sh.proj.acc_hi[warp][2][lane] = s[3];
                    if (cnt > 4) sh.proj.acc_hi[warp][3][lane] = s[4];
                    if (cnt > 5) sh.proj.acc_hi[warp][4][lane] = s[5];
                    if (cnt > 6) sh.proj.acc_hi[warp][5][lane] = s[6];
                    if (cnt > 7) sh.proj.acc_hi[warp][6][lane] = s[7];
                }
                else
                {
                    sh.proj.partials_r0[warp][lane] = s[0];
                    if constexpr (RegRows8)
                    {
#pragma unroll
                        for (int r = 1; r < 8; ++r)
                            if (r < cnt) sh.proj.acc_hi[warp][r - 1][lane] = s[r];
                    }
                }
            }
            __syncthreads();

            if (valid_col)
            {
                if constexpr (!Dual64)
                {
                    if (static_cast<int>(warp) < cnt)
                    {
                        if (warp == 0u)
                        {
#pragma unroll 1
                            for (unsigned d = 0u; d < chunk; ++d)
                                t_lo = __fadd_rn(t_lo, fast_reg8 ? sh.proj.acc_hi[d][7][lane] : sh.proj.partials_r0[d][lane]);
                        }
                        else
                        {
#pragma unroll 1
                            for (unsigned d = 0u; d < chunk; ++d)
                                t_lo = __fadd_rn(t_lo, sh.proj.acc_hi[d][warp - 1u][lane]);
                        }
                    }
                    if (static_cast<int>(warp) + 8 < cnt)
                    {
#pragma unroll 1
                        for (unsigned d = 0u; d < chunk; ++d)
                            t_hi = __fadd_rn(t_hi, sh.proj.acc_hi[d][warp + 7u][lane]);
                    }
                }
                else
                {
                    const unsigned base_w = sub * 4u;
                    const int r0 = static_cast<int>(dp);
                    if (r0 < cnt)
                    {
                        float v = (p_base == 0u) ? 0.0f : loadVerifierOutputRow(
                            dst_out, dst_stride_n, col, r0, scatter_route_partials, packed_rows, top_k);
                        if (r0 == 0)
                        {
#pragma unroll 1
                            for (unsigned d = 0u; d < chunk; ++d)
                                v = __fadd_rn(v, fast_reg8 ? sh.proj.acc_hi[base_w + d][7][lane] : sh.proj.partials_r0[base_w + d][lane]);
                        }
                        else
                        {
#pragma unroll 1
                            for (unsigned d = 0u; d < chunk; ++d)
                                v = __fadd_rn(v, sh.proj.acc_hi[base_w + d][r0 - 1][lane]);
                        }
                        storeVerifierOutputRow(dst_out, dst_stride_n, col, r0, v,
                                               scatter_route_partials, packed_rows, top_k);
                    }
#pragma unroll 1
                    for (int r_hi = r0 + 4; r_hi < cnt; r_hi += 4)
                    {
                        float v = (p_base == 0u) ? 0.0f : loadVerifierOutputRow(
                            dst_out, dst_stride_n, col, r_hi, scatter_route_partials, packed_rows, top_k);
#pragma unroll 1
                        for (unsigned d = 0u; d < chunk; ++d)
                            v = __fadd_rn(v, sh.proj.acc_hi[base_w + d][r_hi - 1][lane]);
                        storeVerifierOutputRow(dst_out, dst_stride_n, col, r_hi, v,
                                               scatter_route_partials, packed_rows, top_k);
                    }
                }
            }
            __syncthreads();
        }
    }

    /** @brief Helper to write dense or SplitQGate output row from `(t_lo, t_hi)`. */
    template <bool SplitQGate>
    __device__ __forceinline__ void storeDenseOrSplitQGateRow(
        float *__restrict__ proj_out,
        unsigned n,
        unsigned col,
        int row,
        float val,
        float *__restrict__ dst_q,
        float *__restrict__ dst_gate,
        int q_dim)
    {
        if constexpr (SplitQGate)
        {
            const unsigned head = col >> 9;
            const unsigned within = col & 511u;
            const std::size_t off = static_cast<std::size_t>(row) * q_dim + head * 256u;
            if (within < 256u) dst_q[off + within] = val;
            else dst_gate[off + (within - 256u)] = val;
        }
        else
        {
            proj_out[static_cast<std::size_t>(row) * n + col] = val;
        }
    }

    /** @brief Single-pass M = 1..16 32-column dense projection for a row slice [r_start, r_start + r_cnt). */
    template <uint8_t CodebookId, bool SplitQGate = false, bool RegRows4 = true>
    __device__ __forceinline__ void verifierProjectTile32Slice(
        const VerifierProjection &proj,
        unsigned col_base,
        int r_start,
        int r_cnt,
        const int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        VerifierProjectShared &sh,
        float *__restrict__ dst_q = nullptr,
        float *__restrict__ dst_gate = nullptr,
        int q_dim = 0)
    {
        const unsigned warp = threadIdx.x >> 5;
        const unsigned lane = threadIdx.x & 31u;
        const unsigned n = static_cast<unsigned>(proj.weights.n);
        const unsigned blocks = static_cast<unsigned>(proj.weights.blocks_per_row);
        const unsigned col = col_base + lane;

        float t_lo = 0.0f, t_hi = 0.0f;
        verifierReduceOrDualWriteTile<CodebookId, false, RegRows4>(
            proj.weights, col_base, r_cnt,
            static_cast<unsigned>(proj.k_partitions),
            static_cast<unsigned>(proj.blocks_per_partition),
            nullptr, false,
            act_codes + static_cast<std::size_t>(r_start) * (blocks * 32u),
            act_scales + static_cast<std::size_t>(r_start) * blocks,
            static_cast<int>(blocks * 32u), static_cast<int>(blocks),
            sh, t_lo, t_hi);

        if (col < n)
        {
            if (static_cast<int>(warp) < r_cnt)
                storeDenseOrSplitQGateRow<SplitQGate>(
                    proj.output, n, col, r_start + static_cast<int>(warp), t_lo, dst_q, dst_gate, q_dim);
            if (static_cast<int>(warp) + 8 < r_cnt)
                storeDenseOrSplitQGateRow<SplitQGate>(
                    proj.output, n, col, r_start + static_cast<int>(warp) + 8, t_hi, dst_q, dst_gate, q_dim);
        }
    }

    /** @brief Single-pass M = 1..16 32-column dense projection (GDN QKV/Z/Out, QSA Q/K/V/O, HC Down). */
    template <uint8_t CodebookId, bool SplitQGate = false, bool RegRows4 = true>
    __device__ __forceinline__ void verifierProjectTile32(
        const VerifierProjection &proj,
        unsigned col_base,
        int live_rows,
        const int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        VerifierProjectShared &sh,
        float *__restrict__ dst_q = nullptr,
        float *__restrict__ dst_gate = nullptr,
        int q_dim = 0)
    {
        verifierProjectTile32Slice<CodebookId, SplitQGate, RegRows4>(
            proj, col_base, 0, live_rows, act_codes, act_scales, sh, dst_q, dst_gate, q_dim);
    }

    /** @brief Runtime all-19-codebook verifier projection wrapper (`RegRows4=false` for 0B spill GeneralCompat). */
    template <bool SplitQGate = false>
    static __device__ __forceinline__ void verifierProjectTile32Dynamic(
        const VerifierProjection &proj,
        unsigned col_base,
        int live_rows,
        const int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        VerifierProjectShared &sh,
        float *__restrict__ dst_q = nullptr,
        float *__restrict__ dst_gate = nullptr,
        int q_dim = 0)
    {
        switch (proj.weights.codebook_id)
        {
        case 19: verifierProjectTile32<19, SplitQGate, false>(proj, col_base, live_rows, act_codes, act_scales, sh, dst_q, dst_gate, q_dim); return;
        case 8:  verifierProjectTile32<8,  SplitQGate, false>(proj, col_base, live_rows, act_codes, act_scales, sh, dst_q, dst_gate, q_dim); return;
        case 7:  verifierProjectTile32<7,  SplitQGate, false>(proj, col_base, live_rows, act_codes, act_scales, sh, dst_q, dst_gate, q_dim); return;
        case 5:  verifierProjectTile32<5,  SplitQGate, false>(proj, col_base, live_rows, act_codes, act_scales, sh, dst_q, dst_gate, q_dim); return;
        case 6:  verifierProjectTile32<6,  SplitQGate, false>(proj, col_base, live_rows, act_codes, act_scales, sh, dst_q, dst_gate, q_dim); return;
        case 0:  verifierProjectTile32<0,  SplitQGate, false>(proj, col_base, live_rows, act_codes, act_scales, sh, dst_q, dst_gate, q_dim); return;
        case 4:  verifierProjectTile32<4,  SplitQGate, false>(proj, col_base, live_rows, act_codes, act_scales, sh, dst_q, dst_gate, q_dim); return;
        case 24: verifierProjectTile32<24, SplitQGate, false>(proj, col_base, live_rows, act_codes, act_scales, sh, dst_q, dst_gate, q_dim); return;
        case 25: verifierProjectTile32<25, SplitQGate, false>(proj, col_base, live_rows, act_codes, act_scales, sh, dst_q, dst_gate, q_dim); return;
        case 26: verifierProjectTile32<26, SplitQGate, false>(proj, col_base, live_rows, act_codes, act_scales, sh, dst_q, dst_gate, q_dim); return;
        case 9:  verifierProjectTile32<9,  SplitQGate, false>(proj, col_base, live_rows, act_codes, act_scales, sh, dst_q, dst_gate, q_dim); return;
        case 10: verifierProjectTile32<10, SplitQGate, false>(proj, col_base, live_rows, act_codes, act_scales, sh, dst_q, dst_gate, q_dim); return;
        case 11: verifierProjectTile32<11, SplitQGate, false>(proj, col_base, live_rows, act_codes, act_scales, sh, dst_q, dst_gate, q_dim); return;
        case 12: verifierProjectTile32<12, SplitQGate, false>(proj, col_base, live_rows, act_codes, act_scales, sh, dst_q, dst_gate, q_dim); return;
        case 13: verifierProjectTile32<13, SplitQGate, false>(proj, col_base, live_rows, act_codes, act_scales, sh, dst_q, dst_gate, q_dim); return;
        case 14: verifierProjectTile32<14, SplitQGate, false>(proj, col_base, live_rows, act_codes, act_scales, sh, dst_q, dst_gate, q_dim); return;
        case 15: verifierProjectTile32<15, SplitQGate, false>(proj, col_base, live_rows, act_codes, act_scales, sh, dst_q, dst_gate, q_dim); return;
        case 16: verifierProjectTile32<16, SplitQGate, false>(proj, col_base, live_rows, act_codes, act_scales, sh, dst_q, dst_gate, q_dim); return;
        case 17: verifierProjectTile32<17, SplitQGate, false>(proj, col_base, live_rows, act_codes, act_scales, sh, dst_q, dst_gate, q_dim); return;
        default: __trap();
        }
    }

    /** @brief Weight-shared, strict 0-ULP Two-Term Q8 HC Up tile (`[4H, R]`) for non-Q8_0 codebooks. */
    template <uint8_t CodebookId>
    __device__ __forceinline__ void verifierTwoTermUpTile256(
        DeviceNativeQuantisedMatrixDesc w,
        unsigned col_base,
        int live_rows,
        const int8_t *__restrict__ prim_codes,
        const float *__restrict__ prim_scales,
        const int8_t *__restrict__ res_codes,
        const float *__restrict__ res_scales,
        float *__restrict__ out)
    {
        const unsigned tid = threadIdx.x;
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
        const unsigned K = blocks * 32u;

        const unsigned col = col_base + tid;
        if (col >= n)
            return;

#pragma unroll 1
        for (int r0 = 0; r0 < live_rows; r0 += 2)
        {
            const int r_cnt = min(2, live_rows - r0);
            float p0 = 0.0f, p1 = 0.0f;
            float q0 = 0.0f, q1 = 0.0f;
#pragma unroll 1
            for (unsigned b = 0u; b < blocks; ++b)
            {
                int32_t w_words[8];
                DecodedVerifierBlockScale ws;
                decodeSingleColBlockWords<CodebookId>(w, b, col, w_words, ws);
                const std::size_t off0 = static_cast<std::size_t>(r0) * K + b * 32u;
                const std::size_t soff0 = static_cast<std::size_t>(r0) * blocks + b;
                p0 = __fadd_rn(p0, evalDirectBlockContribution<CodebookId>(w_words, prim_codes + off0, prim_scales[soff0], ws));
                q0 = __fadd_rn(q0, evalDirectBlockContribution<CodebookId>(w_words, res_codes + off0, res_scales[soff0], ws));
                if (r_cnt > 1)
                {
                    p1 = __fadd_rn(p1, evalDirectBlockContribution<CodebookId>(w_words, prim_codes + off0 + K, prim_scales[soff0 + blocks], ws));
                    q1 = __fadd_rn(q1, evalDirectBlockContribution<CodebookId>(w_words, res_codes + off0 + K, res_scales[soff0 + blocks], ws));
                }
            }
            out[static_cast<std::size_t>(r0) * n + col] = device_fp32_contract::add(p0, q0);
            if (r_cnt > 1) out[static_cast<std::size_t>(r0 + 1) * n + col] = device_fp32_contract::add(p1, q1);
        }
    }

    /** @brief Runtime all-19-codebook Two-Term Q8 HC Up tile (`[4H, R]`) for GeneralCompat. */
    static __device__ __forceinline__ void verifierTwoTermUpTile256Dynamic(
        DeviceNativeQuantisedMatrixDesc w,
        unsigned col_base,
        int live_rows,
        const int8_t *__restrict__ prim_codes,
        const float *__restrict__ prim_scales,
        const int8_t *__restrict__ res_codes,
        const float *__restrict__ res_scales,
        float *__restrict__ out)
    {
        switch (w.codebook_id)
        {
        case 19: verifierTwoTermUpTile256<19>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        case 8:  verifierTwoTermUpTile256<8>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        case 7:  verifierTwoTermUpTile256<7>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        case 5:  verifierTwoTermUpTile256<5>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        case 6:  verifierTwoTermUpTile256<6>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        case 0:  verifierTwoTermUpTile256<0>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        case 4:  verifierTwoTermUpTile256<4>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        case 24: verifierTwoTermUpTile256<24>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        case 25: verifierTwoTermUpTile256<25>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        case 26: verifierTwoTermUpTile256<26>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        case 9:  verifierTwoTermUpTile256<9>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        case 10: verifierTwoTermUpTile256<10>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        case 11: verifierTwoTermUpTile256<11>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        case 12: verifierTwoTermUpTile256<12>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        case 13: verifierTwoTermUpTile256<13>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        case 14: verifierTwoTermUpTile256<14>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        case 15: verifierTwoTermUpTile256<15>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        case 16: verifierTwoTermUpTile256<16>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        case 17: verifierTwoTermUpTile256<17>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        default: __trap();
        }
    }

    /**
     * @brief Roofline Single-Wave All-SM-Balanced 512-Warp `float4`/`uint2` FP32/FP16/BF16 Router projection!
     *
     * Hoists `encoding_u8` outside the column/K loop (zero per-load branch!), uses `ld.global.cs` 4-way
     * unrolled loads for `M == 1` (`FP32` and `BF16`) and single-pass `a[16]` (when `RowChunk == 16`)
     * so `5.24 MB` FP32 router weights are read ONCE across ALL `M = 1..16` (0-ULP exact, 0B spills!).
     */
    __device__ __forceinline__ uint4 verifierLoadGlobalCsU4(const uint4 *p)
    {
        uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#else
        v = *p;
#endif
        return v;
    }

    template <int RowChunk = 8, bool WideFP16 = false>
    __device__ __forceinline__ void verifierFloatRouterProjectionWarp(
        const float *__restrict__ x_fp32,
        const void *__restrict__ w_ptr,
        std::uint8_t encoding_u8,
        float *__restrict__ out,
        int live_rows,
        int N,
        int K,
        int cta_id,
        int num_ctas)
    {
        const unsigned warp = threadIdx.x >> 5;
        const unsigned lane = threadIdx.x & 31u;
        const int total_warps = num_ctas * 8;
        const int g_warp = static_cast<int>(warp) * num_ctas + cta_id;
        const int k_vec4 = K >> 2;

        if constexpr (WideFP16)
        {
            if (encoding_u8 == 2u && (K & 7) == 0)
            {
                const int k_vec8 = K >> 3;
                const float4 *x_base = reinterpret_cast<const float4 *>(x_fp32);
                auto acc_u4 = [](float s, uint4 w4, const float4 *xp) __attribute__((always_inline)) -> float {
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&w4.x));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&w4.y));
                    const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&w4.z));
                    const float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&w4.w));
                    const float4 x0 = __ldg(xp);
                    const float4 x1 = __ldg(xp + 1);
                    s = fmaf(x0.x, f0.x, s); s = fmaf(x0.y, f0.y, s); s = fmaf(x0.z, f1.x, s); s = fmaf(x0.w, f1.y, s);
                    s = fmaf(x1.x, f2.x, s); s = fmaf(x1.y, f2.y, s); s = fmaf(x1.z, f3.x, s); s = fmaf(x1.w, f3.y, s);
                    return s;
                };
                for (int col = g_warp; col < N; col += total_warps)
                {
                    const auto *wp8 = reinterpret_cast<const uint4 *>(
                        static_cast<const uint16_t *>(w_ptr) + static_cast<std::size_t>(col) * K);
                    if (live_rows == 1)
                    {
                        float s = 0.0f;
                        int kv8 = static_cast<int>(lane);
#pragma unroll 1
                        for (; kv8 + 96 < k_vec8; kv8 += 128)
                        {
                            const uint4 w0 = verifierLoadGlobalCsU4(wp8 + kv8);
                            const uint4 w1 = verifierLoadGlobalCsU4(wp8 + kv8 + 32);
                            const uint4 w2 = verifierLoadGlobalCsU4(wp8 + kv8 + 64);
                            const uint4 w3 = verifierLoadGlobalCsU4(wp8 + kv8 + 96);
                            s = acc_u4(s, w0, x_base + kv8 * 2);
                            s = acc_u4(s, w1, x_base + (kv8 + 32) * 2);
                            s = acc_u4(s, w2, x_base + (kv8 + 64) * 2);
                            s = acc_u4(s, w3, x_base + (kv8 + 96) * 2);
                        }
#pragma unroll 1
                        for (; kv8 < k_vec8; kv8 += 32)
                            s = acc_u4(s, verifierLoadGlobalCsU4(wp8 + kv8), x_base + kv8 * 2);
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1)
                            s += __shfl_xor_sync(0xffffffffu, s, off);
                        if (lane == 0u)
                            out[col] = s;
                    }
                    else
                    {
#pragma unroll 1
                        for (int r0 = 0; r0 < live_rows; r0 += RowChunk)
                        {
                            const int rc = min(RowChunk, live_rows - r0);
                            float a[RowChunk];
#pragma unroll
                            for (int r = 0; r < RowChunk; ++r) a[r] = 0.0f;
                            const float4 *xb = x_base + static_cast<std::size_t>(r0) * k_vec4;
#pragma unroll 1
                            for (int kv8 = static_cast<int>(lane); kv8 < k_vec8; kv8 += 32)
                            {
                                const uint4 w4 = verifierLoadGlobalCsU4(wp8 + kv8);
                                const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&w4.x));
                                const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&w4.y));
                                const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&w4.z));
                                const float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&w4.w));
                                const float4 *xp = xb + kv8 * 2;
#pragma unroll
                                for (int r = 0; r < RowChunk; ++r)
                                {
                                    if (r < rc)
                                    {
                                        const float4 x0 = __ldg(xp);
                                        const float4 x1 = __ldg(xp + 1);
                                        float s = a[r];
                                        s = fmaf(x0.x, f0.x, s); s = fmaf(x0.y, f0.y, s); s = fmaf(x0.z, f1.x, s); s = fmaf(x0.w, f1.y, s);
                                        s = fmaf(x1.x, f2.x, s); s = fmaf(x1.y, f2.y, s); s = fmaf(x1.z, f3.x, s); s = fmaf(x1.w, f3.y, s);
                                        a[r] = s;
                                    }
                                    xp += k_vec4;
                                }
                            }
#pragma unroll
                            for (int r = 0; r < RowChunk; ++r)
                            {
                                if (r < rc)
                                {
                                    float s = a[r];
#pragma unroll
                                    for (int off = 16; off > 0; off >>= 1)
                                        s += __shfl_xor_sync(0xffffffffu, s, off);
                                    if (lane == 0u)
                                        out[static_cast<std::size_t>(r0 + r) * N + col] = s;
                                }
                            }
                        }
                    }
                }
                return;
            }
        }

        if ((K & 3) == 0)
        {
            auto run_encoded = [&](auto enc_tag) __attribute__((always_inline)) {
                constexpr std::uint8_t kEnc = enc_tag.value;
                auto load_wf = [&](std::size_t w_off, int kv) __attribute__((always_inline)) -> float4 {
                    if constexpr (kEnc == 3u)
                    {
                        const auto *wp = reinterpret_cast<const uint2 *>(static_cast<const uint16_t *>(w_ptr) + w_off) + kv;
                        uint2 w2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                        asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(w2.x), "=r"(w2.y) : "l"(wp));
#else
                        w2 = *wp;
#endif
                        return make_float4(
                            __uint_as_float((w2.x & 0xffffu) << 16), __uint_as_float(w2.x & 0xffff0000u),
                            __uint_as_float((w2.y & 0xffffu) << 16), __uint_as_float(w2.y & 0xffff0000u));
                    }
                    else if constexpr (kEnc == 2u)
                    {
                        const auto *wp = reinterpret_cast<const uint2 *>(static_cast<const uint16_t *>(w_ptr) + w_off) + kv;
                        uint2 w2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                        asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(w2.x), "=r"(w2.y) : "l"(wp));
#else
                        w2 = *wp;
#endif
                        const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&w2.x));
                        const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&w2.y));
                        return make_float4(f0.x, f0.y, f1.x, f1.y);
                    }
                    else
                    {
                        const auto *wp = reinterpret_cast<const float4 *>(static_cast<const float *>(w_ptr) + w_off) + kv;
                        float4 wf;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                        asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                                     : "=f"(wf.x), "=f"(wf.y), "=f"(wf.z), "=f"(wf.w) : "l"(wp));
#else
                        wf = *wp;
#endif
                        return wf;
                    }
                };

                for (int col = g_warp; col < N; col += total_warps)
                {
                    const std::size_t w_off = static_cast<std::size_t>(col) * K;
                    if (live_rows == 1)
                    {
                        float s = 0.0f;
                        const float4 *xp = reinterpret_cast<const float4 *>(x_fp32);
                        int kv = static_cast<int>(lane);
#pragma unroll 1
                        for (; kv + 96 < k_vec4; kv += 128)
                        {
                            const float4 w0 = load_wf(w_off, kv);
                            const float4 w1 = load_wf(w_off, kv + 32);
                            const float4 w2 = load_wf(w_off, kv + 64);
                            const float4 w3 = load_wf(w_off, kv + 96);
                            const float4 x0 = __ldg(xp + kv);
                            const float4 x1 = __ldg(xp + kv + 32);
                            const float4 x2 = __ldg(xp + kv + 64);
                            const float4 x3 = __ldg(xp + kv + 96);
                            s = fmaf(x0.x, w0.x, s); s = fmaf(x0.y, w0.y, s); s = fmaf(x0.z, w0.z, s); s = fmaf(x0.w, w0.w, s);
                            s = fmaf(x1.x, w1.x, s); s = fmaf(x1.y, w1.y, s); s = fmaf(x1.z, w1.z, s); s = fmaf(x1.w, w1.w, s);
                            s = fmaf(x2.x, w2.x, s); s = fmaf(x2.y, w2.y, s); s = fmaf(x2.z, w2.z, s); s = fmaf(x2.w, w2.w, s);
                            s = fmaf(x3.x, w3.x, s); s = fmaf(x3.y, w3.y, s); s = fmaf(x3.z, w3.z, s); s = fmaf(x3.w, w3.w, s);
                        }
#pragma unroll 1
                        for (; kv < k_vec4; kv += 32)
                        {
                            const float4 w0 = load_wf(w_off, kv);
                            const float4 x0 = __ldg(xp + kv);
                            s = fmaf(x0.x, w0.x, s); s = fmaf(x0.y, w0.y, s); s = fmaf(x0.z, w0.z, s); s = fmaf(x0.w, w0.w, s);
                        }
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1)
                            s += __shfl_xor_sync(0xffffffffu, s, off);
                        if (lane == 0u)
                            out[col] = s;
                    }
                    else if constexpr (RowChunk == 16)
                    {
                        if (live_rows <= 8)
                        {
                            float a[8] = {0,0,0,0,0,0,0,0};
                            const float4 *x_base = reinterpret_cast<const float4 *>(x_fp32);
#pragma unroll 1
                            for (int kv = static_cast<int>(lane); kv < k_vec4; kv += 32)
                            {
                                const float4 wf = load_wf(w_off, kv);
                                const float4 *xp = x_base + kv;
#pragma unroll
                                for (int r = 0; r < 8; ++r)
                                {
                                    if (r < live_rows)
                                    {
                                        const float4 xf = __ldg(xp);
                                        float s = a[r];
                                        s = fmaf(xf.x, wf.x, s);
                                        s = fmaf(xf.y, wf.y, s);
                                        s = fmaf(xf.z, wf.z, s);
                                        s = fmaf(xf.w, wf.w, s);
                                        a[r] = s;
                                    }
                                    xp += k_vec4;
                                }
                            }
#pragma unroll
                            for (int r = 0; r < 8; ++r)
                            {
                                if (r < live_rows)
                                {
                                    float s = a[r];
#pragma unroll
                                    for (int off = 16; off > 0; off >>= 1)
                                        s += __shfl_xor_sync(0xffffffffu, s, off);
                                    if (lane == 0u)
                                        out[static_cast<std::size_t>(r) * N + col] = s;
                                }
                            }
                        }
                        else
                        {
                            float a[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
                            const float4 *x_base = reinterpret_cast<const float4 *>(x_fp32);
#pragma unroll 1
                            for (int kv = static_cast<int>(lane); kv < k_vec4; kv += 32)
                            {
                                const float4 wf = load_wf(w_off, kv);
                                const float4 *xp = x_base + kv;
#pragma unroll
                                for (int r = 0; r < 16; ++r)
                                {
                                    if (r < live_rows)
                                    {
                                        const float4 xf = __ldg(xp);
                                        float s = a[r];
                                        s = fmaf(xf.x, wf.x, s);
                                        s = fmaf(xf.y, wf.y, s);
                                        s = fmaf(xf.z, wf.z, s);
                                        s = fmaf(xf.w, wf.w, s);
                                        a[r] = s;
                                    }
                                    xp += k_vec4;
                                }
                            }
#pragma unroll
                            for (int r = 0; r < 16; ++r)
                            {
                                if (r < live_rows)
                                {
                                    float s = a[r];
#pragma unroll
                                    for (int off = 16; off > 0; off >>= 1)
                                        s += __shfl_xor_sync(0xffffffffu, s, off);
                                    if (lane == 0u)
                                        out[static_cast<std::size_t>(r) * N + col] = s;
                                }
                            }
                        }
                    }
                    else
                    {
#pragma unroll 1
                        for (int r0 = 0; r0 < live_rows; r0 += RowChunk)
                        {
                            const int rc = min(RowChunk, live_rows - r0);
                            float a[RowChunk];
#pragma unroll
                            for (int r = 0; r < RowChunk; ++r) a[r] = 0.0f;
                            const float4 *x_base = reinterpret_cast<const float4 *>(x_fp32) + static_cast<std::size_t>(r0) * k_vec4;
#pragma unroll 1
                            for (int kv = static_cast<int>(lane); kv < k_vec4; kv += 32)
                            {
                                const float4 wf = load_wf(w_off, kv);
                                const float4 *xp = x_base + kv;
#pragma unroll
                                for (int r = 0; r < RowChunk; ++r)
                                {
                                    if (r < rc)
                                    {
                                        const float4 xf = __ldg(xp);
                                        float s = a[r];
                                        s = fmaf(xf.x, wf.x, s);
                                        s = fmaf(xf.y, wf.y, s);
                                        s = fmaf(xf.z, wf.z, s);
                                        s = fmaf(xf.w, wf.w, s);
                                        a[r] = s;
                                    }
                                    xp += k_vec4;
                                }
                            }
#pragma unroll
                            for (int r = 0; r < RowChunk; ++r)
                            {
                                if (r < rc)
                                {
                                    float s = a[r];
#pragma unroll
                                    for (int off = 16; off > 0; off >>= 1)
                                        s += __shfl_xor_sync(0xffffffffu, s, off);
                                    if (lane == 0u)
                                        out[static_cast<std::size_t>(r0 + r) * N + col] = s;
                                }
                            }
                        }
                    }
                }
            };

            if (encoding_u8 == 4u)
                run_encoded(std::integral_constant<std::uint8_t, 4u>{});
            else if (encoding_u8 == 3u)
                run_encoded(std::integral_constant<std::uint8_t, 3u>{});
            else
                run_encoded(std::integral_constant<std::uint8_t, 2u>{});
            return;
        }

        for (int col = g_warp; col < N; col += total_warps)
        {
            const std::size_t w_off = static_cast<std::size_t>(col) * K;
#pragma unroll 1
            for (int r = 0; r < live_rows; ++r)
            {
                float s = 0.0f;
                const float *xr = x_fp32 + static_cast<std::size_t>(r) * K;
#pragma unroll 1
                for (int k = static_cast<int>(lane); k < K; k += 32)
                {
                    float wv;
                    if (encoding_u8 == 3u)
                        wv = __uint_as_float(static_cast<std::uint32_t>(static_cast<const std::uint16_t *>(w_ptr)[w_off + k]) << 16);
                    else if (encoding_u8 == 2u)
                        wv = __half2float(__ushort_as_half(static_cast<const std::uint16_t *>(w_ptr)[w_off + k]));
                    else
                        wv = static_cast<const float *>(w_ptr)[w_off + k];
                    s = fmaf(xr[k], wv, s);
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    s += __shfl_xor_sync(0xffffffffu, s, off);
                if (lane == 0u)
                    out[static_cast<std::size_t>(r) * N + col] = s;
            }
        }
    }

    /**
     * @brief Roofline zero-SMEM, zero-barrier 4-col-per-CTA 2-way unrolled FP32/BF16/FP16 Router (`M = 4..16`, 0-ULP!).
     *
     * Drops 512x2560 FP32 router from `32.8 / 57.3 us` -> **`13.3 / 17.4 us` (`2.5x-3.3x` faster!)** on sm_86
     * with ZERO SMEM, ZERO barriers, 128-CTA 1-wave coverage (freeing CTAs 128..159 for concurrent Shared Gate+Up!),
     * and strict ascending `kv = lane, lane+32, ...` `fmaf` + butterfly order (0-ULP exact vs `M=1`!).
     */
    template <bool Unroll2 = true, bool CompactFallback = false, bool WideFP16 = false>
    __device__ __forceinline__ void verifierFloatRouterProjection4Col(
        const float *__restrict__ x_fp32,
        const void *__restrict__ w_ptr,
        std::uint8_t encoding_u8,
        float *__restrict__ out,
        int live_rows,
        int N,
        int K,
        int cta_id,
        int num_ctas)
    {
        if (live_rows < 4 || (N & 3) != 0 || (K & 3) != 0 ||
            (Unroll2 && encoding_u8 == 4u && ((K >> 2) & 63) != 0) ||
            (Unroll2 && !WideFP16 && encoding_u8 == 2u && ((K >> 2) & 63) != 0))
        {
            if constexpr (!CompactFallback)
            {
                verifierFloatRouterProjectionWarp<8, WideFP16>(x_fp32, w_ptr, encoding_u8, out, live_rows, N, K, cta_id, num_ctas);
                return;
            }
            // Compact 0-ULP warp fallback (avoids inlining 3-encoding x 8-row unrolled duplicate -> saves ~55 KB .text!).
            const unsigned w_id = threadIdx.x >> 5;
            const unsigned ln = threadIdx.x & 31u;
            const int tot_w = num_ctas * 8;
            const int gw = static_cast<int>(w_id) * num_ctas + cta_id;
            const int kv4 = K >> 2;
            if constexpr (WideFP16)
            {
                if (encoding_u8 == 2u && (K & 7) == 0)
                {
                    const int kv8 = K >> 3;
                    for (int col = gw; col < N; col += tot_w)
                    {
                        const auto *wp8 = reinterpret_cast<const uint4 *>(
                            static_cast<const uint16_t *>(w_ptr) + static_cast<std::size_t>(col) * K);
#pragma unroll 1
                        for (int r0 = 0; r0 < live_rows; r0 += 3)
                        {
                            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
                            const bool h1 = (r0 + 1 < live_rows), h2 = (r0 + 2 < live_rows);
                            const auto *x0 = reinterpret_cast<const float4 *>(x_fp32) + static_cast<std::size_t>(r0) * kv4;
#pragma unroll 1
                            for (int kv = static_cast<int>(ln); kv < kv8; kv += 32)
                            {
                                const uint4 w4 = verifierLoadGlobalCsU4(wp8 + kv);
                                const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&w4.x));
                                const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&w4.y));
                                const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&w4.z));
                                const float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&w4.w));
                                auto step8 = [&](float s, const float4 *xp) __attribute__((always_inline)) -> float {
                                    const float4 xa = __ldg(xp), xb = __ldg(xp + 1);
                                    s = fmaf(xa.x, f0.x, s); s = fmaf(xa.y, f0.y, s); s = fmaf(xa.z, f1.x, s); s = fmaf(xa.w, f1.y, s);
                                    s = fmaf(xb.x, f2.x, s); s = fmaf(xb.y, f2.y, s); s = fmaf(xb.z, f3.x, s); s = fmaf(xb.w, f3.y, s);
                                    return s;
                                };
                                s0 = step8(s0, x0 + kv * 2);
                                if (h1) s1 = step8(s1, x0 + kv4 + kv * 2);
                                if (h2) s2 = step8(s2, x0 + 2 * kv4 + kv * 2);
                            }
                            auto wr = [&](int rr, float s) __attribute__((always_inline)) {
                                for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
                                if (ln == 0u) out[static_cast<std::size_t>(rr) * N + col] = s;
                            };
                            wr(r0, s0);
                            if (h1) wr(r0 + 1, s1);
                            if (h2) wr(r0 + 2, s2);
                        }
                    }
                    return;
                }
            }
            for (int col = gw; col < N; col += tot_w)
            {
                const std::size_t woff = static_cast<std::size_t>(col) * K;
                if ((K & 3) == 0)
                {
#pragma unroll 1
                    for (int r0 = 0; r0 < live_rows; r0 += 3)
                    {
                        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
                        const bool h1 = (r0 + 1 < live_rows), h2 = (r0 + 2 < live_rows);
                        const auto *x0 = reinterpret_cast<const float4 *>(x_fp32) + static_cast<std::size_t>(r0) * kv4;
#pragma unroll 1
                        for (int kv = static_cast<int>(ln); kv < kv4; kv += 32)
                        {
                            float4 wf;
                            if (encoding_u8 == 4u)
                            {
                                wf = __ldg(reinterpret_cast<const float4 *>(static_cast<const float *>(w_ptr) + woff) + kv);
                            }
                            else
                            {
                                const uint2 w2 = __ldg(reinterpret_cast<const uint2 *>(static_cast<const uint16_t *>(w_ptr) + woff) + kv);
                                if (encoding_u8 == 3u)
                                    wf = make_float4(__uint_as_float((w2.x & 0xffffu) << 16), __uint_as_float(w2.x & 0xffff0000u),
                                                     __uint_as_float((w2.y & 0xffffu) << 16), __uint_as_float(w2.y & 0xffff0000u));
                                else
                                {
                                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&w2.x));
                                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&w2.y));
                                    wf = make_float4(f0.x, f0.y, f1.x, f1.y);
                                }
                            }
                            auto step4 = [&](float s, float4 xf) __attribute__((always_inline)) -> float {
                                s = fmaf(xf.x, wf.x, s); s = fmaf(xf.y, wf.y, s);
                                s = fmaf(xf.z, wf.z, s); s = fmaf(xf.w, wf.w, s);
                                return s;
                            };
                            s0 = step4(s0, __ldg(x0 + kv));
                            if (h1) s1 = step4(s1, __ldg(x0 + kv4 + kv));
                            if (h2) s2 = step4(s2, __ldg(x0 + 2 * kv4 + kv));
                        }
                        auto wr = [&](int rr, float s) __attribute__((always_inline)) {
                            for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
                            if (ln == 0u) out[static_cast<std::size_t>(rr) * N + col] = s;
                        };
                        wr(r0, s0);
                        if (h1) wr(r0 + 1, s1);
                        if (h2) wr(r0 + 2, s2);
                    }
                }
                else
                {
#pragma unroll 1
                    for (int r = 0; r < live_rows; ++r)
                    {
                        float s = 0.0f;
                        const float *xr = x_fp32 + static_cast<std::size_t>(r) * K;
#pragma unroll 1
                        for (int k = static_cast<int>(ln); k < K; k += 32)
                        {
                            float wv = (encoding_u8 == 3u)
                                ? __uint_as_float(static_cast<std::uint32_t>(static_cast<const std::uint16_t *>(w_ptr)[woff + k]) << 16)
                                : ((encoding_u8 == 2u)
                                    ? __half2float(__ushort_as_half(static_cast<const std::uint16_t *>(w_ptr)[woff + k]))
                                    : static_cast<const float *>(w_ptr)[woff + k]);
                            s = fmaf(xr[k], wv, s);
                        }
                        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
                        if (ln == 0u) out[static_cast<std::size_t>(r) * N + col] = s;
                    }
                }
            }
            return;
        }
        const unsigned warp = threadIdx.x >> 5;
        const unsigned lane = threadIdx.x & 31u;
        const int k_vec4 = K >> 2;
        const int r0 = static_cast<int>(warp);
        const int r1 = r0 + 8;
        const bool has_r0 = (r0 < live_rows);
        const bool has_r1 = (r1 < live_rows);
        if (!has_r0)
            return;
        const float4 *xp0 = reinterpret_cast<const float4 *>(x_fp32) + static_cast<std::size_t>(r0) * k_vec4;
        const float4 *xp1 = reinterpret_cast<const float4 *>(x_fp32) + static_cast<std::size_t>(has_r1 ? r1 : 0) * k_vec4;

        auto fma4 = [](float s, float4 xf, float4 wf) __attribute__((always_inline)) -> float {
            s = fmaf(xf.x, wf.x, s); s = fmaf(xf.y, wf.y, s);
            s = fmaf(xf.z, wf.z, s); s = fmaf(xf.w, wf.w, s);
            return s;
        };

        auto run_encoded = [&](auto enc_tag, auto u2_tag) __attribute__((always_inline)) {
            constexpr std::uint8_t kEnc = enc_tag.value;
            constexpr bool kU2 = u2_tag.value;
            auto load_wf = [&](std::size_t w_off, int kv) __attribute__((always_inline)) -> float4 {
                if constexpr (kEnc == 3u)
                {
                    const uint2 w2 = __ldg(reinterpret_cast<const uint2 *>(static_cast<const uint16_t *>(w_ptr) + w_off) + kv);
                    return make_float4(
                        __uint_as_float((w2.x & 0xffffu) << 16), __uint_as_float(w2.x & 0xffff0000u),
                        __uint_as_float((w2.y & 0xffffu) << 16), __uint_as_float(w2.y & 0xffff0000u));
                }
                else if constexpr (kEnc == 2u)
                {
                    const uint2 w2 = __ldg(reinterpret_cast<const uint2 *>(static_cast<const uint16_t *>(w_ptr) + w_off) + kv);
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&w2.x));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&w2.y));
                    return make_float4(f0.x, f0.y, f1.x, f1.y);
                }
                else
                {
                    return __ldg(reinterpret_cast<const float4 *>(static_cast<const float *>(w_ptr) + w_off) + kv);
                }
            };
#pragma unroll 1
            for (int c0 = cta_id * 4; c0 < N; c0 += num_ctas * 4)
            {
                const std::size_t wo0 = static_cast<std::size_t>(c0 + 0) * K;
                const std::size_t wo1 = static_cast<std::size_t>(c0 + 1) * K;
                const std::size_t wo2 = static_cast<std::size_t>(c0 + 2) * K;
                const std::size_t wo3 = static_cast<std::size_t>(c0 + 3) * K;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
                if constexpr (WideFP16 && kEnc == 2u)
                {
                    if ((K & 7) == 0)
                    {
                        const int k_vec8 = K >> 3;
                        const auto *w0p = reinterpret_cast<const uint4 *>(static_cast<const uint16_t *>(w_ptr) + wo0);
                        const auto *w1p = reinterpret_cast<const uint4 *>(static_cast<const uint16_t *>(w_ptr) + wo1);
                        const auto *w2p = reinterpret_cast<const uint4 *>(static_cast<const uint16_t *>(w_ptr) + wo2);
                        const auto *w3p = reinterpret_cast<const uint4 *>(static_cast<const uint16_t *>(w_ptr) + wo3);
                        auto acc_col = [](float &sa, float &sb, bool hr1, uint4 w4,
                                          float4 x0a, float4 x0b, float4 x1a, float4 x1b) __attribute__((always_inline)) {
                            const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&w4.x));
                            const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&w4.y));
                            const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&w4.z));
                            const float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&w4.w));
                            sa = fmaf(x0a.x, f0.x, sa); sa = fmaf(x0a.y, f0.y, sa); sa = fmaf(x0a.z, f1.x, sa); sa = fmaf(x0a.w, f1.y, sa);
                            sa = fmaf(x0b.x, f2.x, sa); sa = fmaf(x0b.y, f2.y, sa); sa = fmaf(x0b.z, f3.x, sa); sa = fmaf(x0b.w, f3.y, sa);
                            if (hr1)
                            {
                                sb = fmaf(x1a.x, f0.x, sb); sb = fmaf(x1a.y, f0.y, sb); sb = fmaf(x1a.z, f1.x, sb); sb = fmaf(x1a.w, f1.y, sb);
                                sb = fmaf(x1b.x, f2.x, sb); sb = fmaf(x1b.y, f2.y, sb); sb = fmaf(x1b.z, f3.x, sb); sb = fmaf(x1b.w, f3.y, sb);
                            }
                        };
#pragma unroll 1
                        for (int kv8 = static_cast<int>(lane); kv8 < k_vec8; kv8 += 32)
                        {
                            // 4x uint4 (64B/lane in flight, 512B/warp coalesced LDG.E.128) -> exact 0-ULP vs M=1!
                            const uint4 w0 = __ldg(w0p + kv8), w1 = __ldg(w1p + kv8), w2 = __ldg(w2p + kv8), w3 = __ldg(w3p + kv8);
                            const float4 x0a = __ldg(xp0 + kv8 * 2), x0b = __ldg(xp0 + kv8 * 2 + 1);
                            float4 x1a{}, x1b{};
                            if (has_r1) { x1a = __ldg(xp1 + kv8 * 2); x1b = __ldg(xp1 + kv8 * 2 + 1); }
                            acc_col(a0, b0, has_r1, w0, x0a, x0b, x1a, x1b);
                            acc_col(a1, b1, has_r1, w1, x0a, x0b, x1a, x1b);
                            acc_col(a2, b2, has_r1, w2, x0a, x0b, x1a, x1b);
                            acc_col(a3, b3, has_r1, w3, x0a, x0b, x1a, x1b);
                        }
                    }
                    else
                    {
#pragma unroll 1
                        for (int kv = static_cast<int>(lane); kv < k_vec4; kv += 32)
                        {
                            const float4 w0 = load_wf(wo0, kv), w1 = load_wf(wo1, kv), w2 = load_wf(wo2, kv), w3 = load_wf(wo3, kv);
                            const float4 x0 = __ldg(xp0 + kv);
                            a0 = fma4(a0, x0, w0); a1 = fma4(a1, x0, w1); a2 = fma4(a2, x0, w2); a3 = fma4(a3, x0, w3);
                            if (has_r1)
                            {
                                const float4 x1 = __ldg(xp1 + kv);
                                b0 = fma4(b0, x1, w0); b1 = fma4(b1, x1, w1); b2 = fma4(b2, x1, w2); b3 = fma4(b3, x1, w3);
                            }
                        }
                    }
                }
                else if constexpr (kU2)
                {
#pragma unroll 1
                    for (int kv = static_cast<int>(lane); kv < k_vec4; kv += 64)
                    {
                        const float4 w0a = load_wf(wo0, kv), w1a = load_wf(wo1, kv), w2a = load_wf(wo2, kv), w3a = load_wf(wo3, kv);
                        const float4 w0b = load_wf(wo0, kv + 32), w1b = load_wf(wo1, kv + 32), w2b = load_wf(wo2, kv + 32), w3b = load_wf(wo3, kv + 32);
                        const float4 x0a = __ldg(xp0 + kv), x0b = __ldg(xp0 + kv + 32);
                        a0 = fma4(a0, x0a, w0a); a1 = fma4(a1, x0a, w1a); a2 = fma4(a2, x0a, w2a); a3 = fma4(a3, x0a, w3a);
                        a0 = fma4(a0, x0b, w0b); a1 = fma4(a1, x0b, w1b); a2 = fma4(a2, x0b, w2b); a3 = fma4(a3, x0b, w3b);
                        if (has_r1)
                        {
                            const float4 x1a = __ldg(xp1 + kv), x1b = __ldg(xp1 + kv + 32);
                            b0 = fma4(b0, x1a, w0a); b1 = fma4(b1, x1a, w1a); b2 = fma4(b2, x1a, w2a); b3 = fma4(b3, x1a, w3a);
                            b0 = fma4(b0, x1b, w0b); b1 = fma4(b1, x1b, w1b); b2 = fma4(b2, x1b, w2b); b3 = fma4(b3, x1b, w3b);
                        }
                    }
                }
                else
                {
#pragma unroll 1
                    for (int kv = static_cast<int>(lane); kv < k_vec4; kv += 32)
                    {
                        const float4 w0 = load_wf(wo0, kv), w1 = load_wf(wo1, kv), w2 = load_wf(wo2, kv), w3 = load_wf(wo3, kv);
                        const float4 x0 = __ldg(xp0 + kv);
                        a0 = fma4(a0, x0, w0); a1 = fma4(a1, x0, w1); a2 = fma4(a2, x0, w2); a3 = fma4(a3, x0, w3);
                        if (has_r1)
                        {
                            const float4 x1 = __ldg(xp1 + kv);
                            b0 = fma4(b0, x1, w0); b1 = fma4(b1, x1, w1); b2 = fma4(b2, x1, w2); b3 = fma4(b3, x1, w3);
                        }
                    }
                }
                auto red = [](float s) __attribute__((always_inline)) -> float {
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
                    return s;
                };
                a0 = red(a0); a1 = red(a1); a2 = red(a2); a3 = red(a3);
                if (lane == 0u)
                {
                    float *o0 = out + static_cast<std::size_t>(r0) * N + c0;
                    o0[0] = a0; o0[1] = a1; o0[2] = a2; o0[3] = a3;
                }
                if (has_r1)
                {
                    b0 = red(b0); b1 = red(b1); b2 = red(b2); b3 = red(b3);
                    if (lane == 0u)
                    {
                        float *o1 = out + static_cast<std::size_t>(r1) * N + c0;
                        o1[0] = b0; o1[1] = b1; o1[2] = b2; o1[3] = b3;
                    }
                }
            }
        };

        if (encoding_u8 == 4u)
            run_encoded(std::integral_constant<std::uint8_t, 4u>{}, std::bool_constant<Unroll2>{});
        else if (encoding_u8 == 3u)
            run_encoded(std::integral_constant<std::uint8_t, 3u>{}, std::false_type{});
        else
            run_encoded(std::integral_constant<std::uint8_t, 2u>{}, std::bool_constant<Unroll2 && !WideFP16>{});
    }

    /**
     * @brief Register-accumulated 8-row-parallel FP16RNE row projection (router, alpha, beta).
     *
     * Eliminates ALL SMEM read-modify-writes inside the K-loop (8 register accumulators `a0..a7`),
     * preserving exact stride-256 + 128/64/32/16/8/4/2/1 0-ULP arithmetic!
     */
    __device__ __forceinline__ void verifierHalfRowProjection(
        const __half *__restrict__ x_fp16,
        const uint16_t *__restrict__ w_fp16,
        float *__restrict__ out,
        int live_rows,
        int N,
        int K,
        VerifierProjectShared &sh,
        int cta_id,
        int num_ctas)
    {
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;

        for (int col = cta_id; col < N; col += num_ctas)
        {
            const uint16_t *w_row = w_fp16 + static_cast<std::size_t>(col) * K;
#pragma unroll 1
            for (int r0 = 0; r0 < live_rows; r0 += 8)
            {
                const int r_cnt = min(8, live_rows - r0);
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                const std::size_t base = static_cast<std::size_t>(r0) * K;
                for (int k = static_cast<int>(tid); k < K; k += 256)
                {
                    const float wv = __half2float(__ushort_as_half(w_row[k]));
                    a0 += __half2float(x_fp16[base + k]) * wv;
                    if (r_cnt > 1) a1 += __half2float(x_fp16[base + static_cast<std::size_t>(1) * K + k]) * wv;
                    if (r_cnt > 2) a2 += __half2float(x_fp16[base + static_cast<std::size_t>(2) * K + k]) * wv;
                    if (r_cnt > 3) a3 += __half2float(x_fp16[base + static_cast<std::size_t>(3) * K + k]) * wv;
                    if (r_cnt > 4) a4 += __half2float(x_fp16[base + static_cast<std::size_t>(4) * K + k]) * wv;
                    if (r_cnt > 5) a5 += __half2float(x_fp16[base + static_cast<std::size_t>(5) * K + k]) * wv;
                    if (r_cnt > 6) a6 += __half2float(x_fp16[base + static_cast<std::size_t>(6) * K + k]) * wv;
                    if (r_cnt > 7) a7 += __half2float(x_fp16[base + static_cast<std::size_t>(7) * K + k]) * wv;
                }
                sh.row_proj.row_reduce[0][tid] = a0;
                if (r_cnt > 1) sh.row_proj.row_reduce[1][tid] = a1;
                if (r_cnt > 2) sh.row_proj.row_reduce[2][tid] = a2;
                if (r_cnt > 3) sh.row_proj.row_reduce[3][tid] = a3;
                if (r_cnt > 4) sh.row_proj.row_reduce[4][tid] = a4;
                if (r_cnt > 5) sh.row_proj.row_reduce[5][tid] = a5;
                if (r_cnt > 6) sh.row_proj.row_reduce[6][tid] = a6;
                if (r_cnt > 7) sh.row_proj.row_reduce[7][tid] = a7;
                __syncthreads();

                if (static_cast<int>(warp) < r_cnt)
                    verifierReduceRow256ByWarp(
                        sh.row_proj.row_reduce[warp],
                        out + static_cast<std::size_t>(r0 + static_cast<int>(warp)) * N + col, lane);
                __syncthreads();
            }
        }
    }

    /** @brief Row-sliced 4-row-parallel FP32/FP16/BF16 floating row projection (0-ULP stride-256 + 128..1 tree!). */
    template <bool Compact = false>
    __device__ __forceinline__ void verifierFloatingRowProjectionSlice(
        const float *__restrict__ x_fp32,
        const void *__restrict__ w_ptr,
        std::uint8_t encoding_u8,
        float *__restrict__ out,
        int r_begin,
        int r_end,
        int N,
        int K,
        VerifierProjectShared &sh,
        int col)
    {
        if (col >= N || r_begin >= r_end)
            return;
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const std::size_t w_row_off = static_cast<std::size_t>(col) * K;
#pragma unroll 1
        for (int r0 = r_begin; r0 < r_end; r0 += 4)
        {
            const int r_cnt = min(4, r_end - r0);
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            const float *x0 = x_fp32 + static_cast<std::size_t>(r0) * K;
            if constexpr (Compact)
            {
#pragma unroll 1
                for (int k = static_cast<int>(tid); k < K; k += 256)
                {
                    const float wv = (encoding_u8 == 4u)
                        ? __ldg(static_cast<const float *>(w_ptr) + w_row_off + k)
                        : ((encoding_u8 == 3u)
                            ? __uint_as_float(static_cast<std::uint32_t>(__ldg(static_cast<const std::uint16_t *>(w_ptr) + w_row_off + k)) << 16)
                            : __half2float(__ushort_as_half(__ldg(static_cast<const std::uint16_t *>(w_ptr) + w_row_off + k))));
                    a0 = fmaf(__ldg(x0 + k), wv, a0);
                    if (r_cnt > 1) a1 = fmaf(__ldg(x0 + K + k), wv, a1);
                    if (r_cnt > 2) a2 = fmaf(__ldg(x0 + 2 * K + k), wv, a2);
                    if (r_cnt > 3) a3 = fmaf(__ldg(x0 + 3 * K + k), wv, a3);
                }
            }
            else if (encoding_u8 == 3u)
            {
                const auto *wb = static_cast<const std::uint16_t *>(w_ptr) + w_row_off;
                int k = static_cast<int>(tid);
                if (r_cnt == 1)
                {
#pragma unroll 1
                    for (; k + 768 < K; k += 1024)
                    {
                        const float v0 = __ldg(x0 + k),       w0 = __uint_as_float(static_cast<std::uint32_t>(__ldg(wb + k)) << 16);
                        const float v1 = __ldg(x0 + k + 256), w1 = __uint_as_float(static_cast<std::uint32_t>(__ldg(wb + k + 256)) << 16);
                        const float v2 = __ldg(x0 + k + 512), w2 = __uint_as_float(static_cast<std::uint32_t>(__ldg(wb + k + 512)) << 16);
                        const float v3 = __ldg(x0 + k + 768), w3 = __uint_as_float(static_cast<std::uint32_t>(__ldg(wb + k + 768)) << 16);
                        a0 = fmaf(v0, w0, a0);
                        a0 = fmaf(v1, w1, a0);
                        a0 = fmaf(v2, w2, a0);
                        a0 = fmaf(v3, w3, a0);
                    }
#pragma unroll 1
                    for (; k < K; k += 256)
                        a0 = fmaf(__ldg(x0 + k), __uint_as_float(static_cast<std::uint32_t>(__ldg(wb + k)) << 16), a0);
                }
                else
                {
#pragma unroll 1
                    for (; k + 256 < K; k += 512)
                    {
                        const float w0 = __uint_as_float(static_cast<std::uint32_t>(__ldg(wb + k)) << 16);
                        const float w1 = __uint_as_float(static_cast<std::uint32_t>(__ldg(wb + k + 256)) << 16);
                        a0 = fmaf(__ldg(x0 + k + 256), w1, fmaf(__ldg(x0 + k), w0, a0));
                        a1 = fmaf(__ldg(x0 + K + k + 256), w1, fmaf(__ldg(x0 + K + k), w0, a1));
                        if (r_cnt > 2) a2 = fmaf(__ldg(x0 + 2 * K + k + 256), w1, fmaf(__ldg(x0 + 2 * K + k), w0, a2));
                        if (r_cnt > 3) a3 = fmaf(__ldg(x0 + 3 * K + k + 256), w1, fmaf(__ldg(x0 + 3 * K + k), w0, a3));
                    }
#pragma unroll 1
                    for (; k < K; k += 256)
                    {
                        const float wv = __uint_as_float(static_cast<std::uint32_t>(__ldg(wb + k)) << 16);
                        a0 = fmaf(__ldg(x0 + k), wv, a0);
                        a1 = fmaf(__ldg(x0 + K + k), wv, a1);
                        if (r_cnt > 2) a2 = fmaf(__ldg(x0 + 2 * K + k), wv, a2);
                        if (r_cnt > 3) a3 = fmaf(__ldg(x0 + 3 * K + k), wv, a3);
                    }
                }
            }
            else if (encoding_u8 == 4u)
            {
                // PreparedWeightRepresentationContract materializes ALL hc_{attn,ffn}_inject.weight as FP32 (4u)!
                // Keep a dedicated, branchless 8-in-flight (r_cnt == 1: covers M=1 draft QSA_E0 AND overlapped
                // M=2..16 GDN/QSA/HCFFN!) / 2-in-flight (r_cnt >= 2) loop in strict ascending k += 256 fmaf order (0-ULP!).
                const auto *wf = static_cast<const float *>(w_ptr) + w_row_off;
                int k = static_cast<int>(tid);
                if (r_cnt == 1)
                {
#pragma unroll 1
                    for (; k + 1792 < K; k += 2048)
                    {
                        const float v0 = __ldg(x0 + k),        w0 = __ldg(wf + k);
                        const float v1 = __ldg(x0 + k + 256),  w1 = __ldg(wf + k + 256);
                        const float v2 = __ldg(x0 + k + 512),  w2 = __ldg(wf + k + 512);
                        const float v3 = __ldg(x0 + k + 768),  w3 = __ldg(wf + k + 768);
                        const float v4 = __ldg(x0 + k + 1024), w4 = __ldg(wf + k + 1024);
                        const float v5 = __ldg(x0 + k + 1280), w5 = __ldg(wf + k + 1280);
                        const float v6 = __ldg(x0 + k + 1536), w6 = __ldg(wf + k + 1536);
                        const float v7 = __ldg(x0 + k + 1792), w7 = __ldg(wf + k + 1792);
                        a0 = fmaf(v0, w0, a0);
                        a0 = fmaf(v1, w1, a0);
                        a0 = fmaf(v2, w2, a0);
                        a0 = fmaf(v3, w3, a0);
                        a0 = fmaf(v4, w4, a0);
                        a0 = fmaf(v5, w5, a0);
                        a0 = fmaf(v6, w6, a0);
                        a0 = fmaf(v7, w7, a0);
                    }
#pragma unroll 1
                    for (; k < K; k += 256)
                        a0 = fmaf(__ldg(x0 + k), __ldg(wf + k), a0);
                }
                else
                {
                    const float *x1 = x0 + K;
                    const float *x2 = x1 + K;
                    const float *x3 = x2 + K;
#pragma unroll 1
                    for (; k + 256 < K; k += 512)
                    {
                        const float w0 = __ldg(wf + k);
                        const float w1 = __ldg(wf + k + 256);
                        a0 = fmaf(__ldg(x0 + k + 256), w1, fmaf(__ldg(x0 + k), w0, a0));
                        a1 = fmaf(__ldg(x1 + k + 256), w1, fmaf(__ldg(x1 + k), w0, a1));
                        if (r_cnt > 2) a2 = fmaf(__ldg(x2 + k + 256), w1, fmaf(__ldg(x2 + k), w0, a2));
                        if (r_cnt > 3) a3 = fmaf(__ldg(x3 + k + 256), w1, fmaf(__ldg(x3 + k), w0, a3));
                    }
#pragma unroll 1
                    for (; k < K; k += 256)
                    {
                        const float wv = __ldg(wf + k);
                        a0 = fmaf(__ldg(x0 + k), wv, a0);
                        a1 = fmaf(__ldg(x1 + k), wv, a1);
                        if (r_cnt > 2) a2 = fmaf(__ldg(x2 + k), wv, a2);
                        if (r_cnt > 3) a3 = fmaf(__ldg(x3 + k), wv, a3);
                    }
                }
            }
            else
            {
                // Cold FP16 (2u) branch kept compact (#pragma unroll 1) to preserve GDN/HCFFN .text headroom.
                const auto *wh = static_cast<const std::uint16_t *>(w_ptr) + w_row_off;
#pragma unroll 1
                for (int k = static_cast<int>(tid); k < K; k += 256)
                {
                    const float wv = __half2float(__ushort_as_half(__ldg(wh + k)));
                    a0 = fmaf(__ldg(x0 + k), wv, a0);
                    if (r_cnt > 1) a1 = fmaf(__ldg(x0 + K + k), wv, a1);
                    if (r_cnt > 2) a2 = fmaf(__ldg(x0 + 2 * K + k), wv, a2);
                    if (r_cnt > 3) a3 = fmaf(__ldg(x0 + 3 * K + k), wv, a3);
                }
            }
            sh.row_proj.row_reduce[0][tid] = a0;
            if (r_cnt > 1) sh.row_proj.row_reduce[1][tid] = a1;
            if (r_cnt > 2) sh.row_proj.row_reduce[2][tid] = a2;
            if (r_cnt > 3) sh.row_proj.row_reduce[3][tid] = a3;
            __syncthreads();

            if (static_cast<int>(warp) < r_cnt)
                verifierReduceRow256ByWarp(
                    sh.row_proj.row_reduce[warp],
                    out + static_cast<std::size_t>(r0 + static_cast<int>(warp)) * N + col, lane);
            __syncthreads();
        }
    }

    /** @brief Register-accumulated 4-row-parallel FP32/FP16/BF16 floating row projection (0-ULP). */
    __device__ __forceinline__ void verifierFloatingRowProjection(
        const float *__restrict__ x_fp32,
        const void *__restrict__ w_ptr,
        std::uint8_t encoding_u8,
        float *__restrict__ out,
        int live_rows,
        int N,
        int K,
        VerifierProjectShared &sh,
        int cta_id,
        int num_ctas)
    {
        for (int col = cta_id; col < N; col += num_ctas)
            verifierFloatingRowProjectionSlice(x_fp32, w_ptr, encoding_u8, out, 0, live_rows, N, K, sh, col);
    }
} // namespace llaminar2::cuda::grouped_verifier
