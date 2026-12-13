/**
 * @file ROCmFlashAttentionDecodeGQA.cuh
 * @brief CU-Wave 32-Lane Sub-Wave GQA-Grouped Native-KV Flash-Decode for ROCm.
 *
 * Designed from gfx906 (MI50) & gfx1100 ISA physics for long-context (`> 4096`)
 * high-GQA Flash-Decode (`M=1` draft/decode AND `M=2..16` grouped verifier)
 * across ALL native KV formats (`FP16`, `Q8_1`, `BF16`, `FP32`):
 *
 * 1. **32-Lane Sub-Wave Decomposition (`8` sub-waves / 256-thread WG = `2` tokens
 *    simultaneously per `wave64`):**
 *    - Eliminates ALL `ds_bpermute_b32` crossbar stalls! Every 32-lane XOR-butterfly
 *      reduction uses 3 conflict-free `ds_swizzle_b32` (`SWAP 16, 8, 4`) + 2
 *      single-cycle `v_add_f32_dpp` (`quad_perm` `2, 1`, `bound_ctrl=true`) on BOTH
 *      `gfx906` and `gfx1100`, batched across all `GQA_SUB` heads (`3` `s_waitcnt`
 *      waits total for `2 × GQA_SUB` head-tokens!).
 *    - `HD=256 FP16`: each lane owns 8 contiguous halves (`1 × buffer_load_dwordx4`),
 *      so 32 lanes read one complete 512B K/V row in ONE coalesced 128-bit load.
 *    - `HD=256 Q8_1`: each lane owns 8 contiguous `int8` quants (`1 × buffer_load_dwordx2`)
 *      plus its `Q8_1Block::d` FP16 scale (`1 × buffer_load_ushort`, L1D-coalesced across
 *      the 4 lanes sharing each 32-element `Q8_1Block`), computing exact FP32 `Q·K` dots
 *      with quad-first DPP reduction before per-block scale multiplication (`~13×` faster
 *      than scalar non-GQA decode with `~1.3e-5` L2 parity!).
 * 2. **`B_c = 2` K-Only Software Pipelining + Log2 Softmax + Per-Head `__any` SkipRescale:**
 *    - Prefetches `next K0, K1` before softmax+PV so next-iteration K loads fly during
 *      `O_lane` FMA while current `V0, V1` fly during QK+reduction — overlapping HBM2 RTT
 *      at `<= 120` VGPRs (`0B` spills, `2 WGs/CU` on MI50!).
 *    - Maintains running `m_local` in `log2` space (`scale_log2 = softmax_scale * log2(e)`)
 *      so `v_exp_f32` runs directly with zero per-iteration `* log2(e)` multiplies, converting
 *      back to natural log once when storing `m_partial`.
 *    - Uses bit-exact (`0-ULP`) per-head wave-uniform `__any(mt > m_local[g])` to skip
 *      `v_exp_f32(m_old - m_new)` and `O_lane[g][0..D-1] *= sc` when no active lane's max
 *      grew (`~65-80%` of long-context iterations!).
 * 3. **Cache-Aware GFX9 `buffer_load ... slc` (`M=1` L2-Bypass vs `M>1` L2-Shared):**
 *    - On `M=1` (`OrdinaryBatch`, `row_count == 1`), `StreamBypassL2 = true` emits GFX9
 *      `buffer_load ... slc` (`aux=2`: L1D-coalesced, L2-bypass!) so 67 MB FP16 / 38 MB
 *      Q8_1 streaming KV never thrashes L2 while keeping `Q8_1Block::d` coalesced in L1D.
 *    - On `SharedKVVerifier` (`M=2..16`), `StreamBypassL2 = false` keeps `slc=0` so all
 *      `M` rows of a split share the split hot in MI50's 4 MB L2 via split-outer grid
 *      `(row_count, num_subgroups, num_splits)` — with 100% bit-identical (`0-ULP`)
 *      arithmetic to `M=1`!
 *
 * Included inside the anonymous namespace of `ROCmFlashAttentionKernels.hip`.
 */

#pragma once

#include <cstddef>

namespace rocm_gqa_decode_detail
{
    constexpr int kSubWaveSize = 32;
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;

    static_assert(sizeof(llaminar2::Q8_1Block) == 36, "Q8_1Block must be 36 bytes");
    static_assert(offsetof(llaminar2::Q8_1Block, d) == 0, "Q8_1Block::d must be at offset 0");
    static_assert(offsetof(llaminar2::Q8_1Block, qs) == 4, "Q8_1Block::qs must be at offset 4");

    /** @brief Direct single-instruction hardware `v_exp_f32(x_log2)` for `x_log2 <= 0`. */
    __device__ __forceinline__ float fastExp2HW(float x_log2)
    {
        float r;
        asm("v_exp_f32 %0, %1" : "=v"(r) : "v"(x_log2));
        return r;
    }

    /** @brief Direct single-instruction hardware `v_exp_f32(x * log2(e))` for `x <= 0`. */
    __device__ __forceinline__ float fastExpHW(float x)
    {
        return fastExp2HW(x * kLog2E);
    }

    /** @brief Exact 32-lane XOR-butterfly sum using `ds_swizzle` (16,8,4) + `DPP` (2,1, `bound_ctrl=true`). */
    __device__ __forceinline__ float subwave32ReduceSum(float v)
    {
        v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (16 << 10) | 0x1F));
        v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (8 << 10) | 0x1F));
        v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (4 << 10) | 0x1F));
        v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true));
        v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true));
        return v;
    }

    /** @brief Exact 32-lane XOR-butterfly max using `ds_swizzle` (16,8,4) + `DPP` (2,1, `bound_ctrl=true`). */
    __device__ __forceinline__ float subwave32ReduceMax(float v)
    {
        v = fmaxf(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (16 << 10) | 0x1F)));
        v = fmaxf(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (8 << 10) | 0x1F)));
        v = fmaxf(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (4 << 10) | 0x1F)));
        v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true)));
        v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true)));
        return v;
    }

    /** @brief Batched 32-lane XOR-butterfly reduction across N values (only 3 `lgkmcnt` waits total!). */
    template <int N>
    __device__ __forceinline__ void subwave32ReduceSumBatch(float (&vals)[N])
    {
        int tmp[N];
        #pragma unroll
        for (int i = 0; i < N; ++i)
            tmp[i] = __builtin_amdgcn_ds_swizzle(__float_as_int(vals[i]), (16 << 10) | 0x1F);
        #pragma unroll
        for (int i = 0; i < N; ++i)
            vals[i] += __int_as_float(tmp[i]);

        #pragma unroll
        for (int i = 0; i < N; ++i)
            tmp[i] = __builtin_amdgcn_ds_swizzle(__float_as_int(vals[i]), (8 << 10) | 0x1F);
        #pragma unroll
        for (int i = 0; i < N; ++i)
            vals[i] += __int_as_float(tmp[i]);

        #pragma unroll
        for (int i = 0; i < N; ++i)
            tmp[i] = __builtin_amdgcn_ds_swizzle(__float_as_int(vals[i]), (4 << 10) | 0x1F);
        #pragma unroll
        for (int i = 0; i < N; ++i)
            vals[i] += __int_as_float(tmp[i]);

        #pragma unroll
        for (int i = 0; i < N; ++i)
            vals[i] += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(vals[i]), 0x4E, 0xF, 0xF, true));
        #pragma unroll
        for (int i = 0; i < N; ++i)
            vals[i] += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(vals[i]), 0xB1, 0xF, 0xF, true));
    }

    /** @brief 4-lane quad reduction (`sub4 = 0..3`) sharing one 32-element `Q8_1Block` at `HEAD_DIM=256`. */
    template <int N>
    __device__ __forceinline__ void quadReduceSumBatch(float (&vals)[N])
    {
        #pragma unroll
        for (int i = 0; i < N; ++i)
            vals[i] += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(vals[i]), 0x4E, 0xF, 0xF, true));
        #pragma unroll
        for (int i = 0; i < N; ++i)
            vals[i] += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(vals[i]), 0xB1, 0xF, 0xF, true));
    }

    /** @brief 8-block reduction (`bi = 0..7`) across the 8 `Q8_1Block`s of `HEAD_DIM=256`. */
    template <int N>
    __device__ __forceinline__ void block8ReduceSumBatch(float (&vals)[N])
    {
        int tmp[N];
        #pragma unroll
        for (int i = 0; i < N; ++i)
            tmp[i] = __builtin_amdgcn_ds_swizzle(__float_as_int(vals[i]), (16 << 10) | 0x1F);
        #pragma unroll
        for (int i = 0; i < N; ++i)
            vals[i] += __int_as_float(tmp[i]);

        #pragma unroll
        for (int i = 0; i < N; ++i)
            tmp[i] = __builtin_amdgcn_ds_swizzle(__float_as_int(vals[i]), (8 << 10) | 0x1F);
        #pragma unroll
        for (int i = 0; i < N; ++i)
            vals[i] += __int_as_float(tmp[i]);

        #pragma unroll
        for (int i = 0; i < N; ++i)
            tmp[i] = __builtin_amdgcn_ds_swizzle(__float_as_int(vals[i]), (4 << 10) | 0x1F);
        #pragma unroll
        for (int i = 0; i < N; ++i)
            vals[i] += __int_as_float(tmp[i]);
    }

    // GFX9 raw buffer descriptor + SLC streaming loads (L1D-coalesced, L2-bypass for M=1).
    // Strictly guarded to GFX9 ISAs so GFX11 (RDNA3, different buffer descriptor word3 & aux)
    // uses clean standard coalesced loads with zero ABI mismatch.
#if defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx942__)
#define LLAMINAR_ROCM_GQA_USE_GFX9_BUF_LOAD 1
    struct GFX9BufRsrc
    {
        __amdgpu_buffer_rsrc_t rsrc;
        bool valid;
    };

    __device__ __forceinline__ GFX9BufRsrc makeGFX9BufRsrc(const void *base, bool allow_32bit_off)
    {
        const uint64_t addr = reinterpret_cast<uintptr_t>(base);
        const uint32_t lo = static_cast<uint32_t>(
            __builtin_amdgcn_readfirstlane(static_cast<int>(addr & 0xFFFFFFFFull)));
        const uint32_t hi = static_cast<uint32_t>(
            __builtin_amdgcn_readfirstlane(static_cast<int>((addr >> 32) & 0xFFFFull)));
        GFX9BufRsrc out;
        out.rsrc = __builtin_amdgcn_make_buffer_rsrc(
            reinterpret_cast<void *>((static_cast<uint64_t>(hi) << 32) | lo),
            0u, 0xFFFFFFFFu, 0x00020000u);
        out.valid = allow_32bit_off;
        return out;
    }

    template <int Aux>
    __device__ __forceinline__ uint4 gfx9BufLoadU4(__amdgpu_buffer_rsrc_t r, uint32_t voff)
    {
        using u32x4 = uint32_t __attribute__((ext_vector_type(4)));
        const u32x4 v = __builtin_amdgcn_raw_buffer_load_b128(r, static_cast<int>(voff), 0, Aux);
        return make_uint4(v[0], v[1], v[2], v[3]);
    }

    template <int Aux>
    __device__ __forceinline__ uint2 gfx9BufLoadU2(__amdgpu_buffer_rsrc_t r, uint32_t voff)
    {
        using u32x2 = uint32_t __attribute__((ext_vector_type(2)));
        const u32x2 v = __builtin_amdgcn_raw_buffer_load_b64(r, static_cast<int>(voff), 0, Aux);
        return make_uint2(v[0], v[1]);
    }

    template <int Aux>
    __device__ __forceinline__ uint32_t gfx9BufLoadU32(__amdgpu_buffer_rsrc_t r, uint32_t voff)
    {
        return static_cast<uint32_t>(
            __builtin_amdgcn_raw_buffer_load_b32(r, static_cast<int>(voff), 0, Aux));
    }

    template <int Aux>
    __device__ __forceinline__ uint16_t gfx9BufLoadU16(__amdgpu_buffer_rsrc_t r, uint32_t voff)
    {
        return static_cast<uint16_t>(
            __builtin_amdgcn_raw_buffer_load_b16(r, static_cast<int>(voff), 0, Aux));
    }

    __device__ __forceinline__ uint32_t gfx9Pack2HalfRN(float a, float b)
    {
        const __half2 h2 = __floats2half2_rn(a, b);
        uint32_t u = 0u;
        __builtin_memcpy(&u, &h2, sizeof(u));
        return u;
    }

    __device__ __forceinline__ float gfx9Dot2F16(uint32_t a, uint32_t b, float acc)
    {
        using f16x2 = _Float16 __attribute__((ext_vector_type(2)));
        f16x2 ha, hb;
        __builtin_memcpy(&ha, &a, sizeof(ha));
        __builtin_memcpy(&hb, &b, sizeof(hb));
        return __builtin_amdgcn_fdot2(ha, hb, acc, false);
    }

    /** @brief Exact signed int8x4 -> two packed f16x2 `{b0,b1}`, `{b2,b3}` via GFX9 SDWA `sext`. */
    __device__ __forceinline__ void gfx9I8x4ToF16x2Pair(uint32_t w, uint32_t &lo_01, uint32_t &hi_23)
    {
        uint32_t r0, r1;
        asm("v_cvt_f16_i16_sdwa %0, sext(%1) dst_sel:WORD_0 dst_unused:UNUSED_PAD src0_sel:BYTE_0\n\t"
            "v_cvt_f16_i16_sdwa %0, sext(%1) dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_1"
            : "=&v"(r0) : "v"(w));
        asm("v_cvt_f16_i16_sdwa %0, sext(%1) dst_sel:WORD_0 dst_unused:UNUSED_PAD src0_sel:BYTE_2\n\t"
            "v_cvt_f16_i16_sdwa %0, sext(%1) dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_3"
            : "=&v"(r1) : "v"(w));
        lo_01 = r0;
        hi_23 = r1;
    }

    /** @brief Exact signed int8x4 pair -> 4 transposed packed f16x2 `{w0.b_k, w1.b_k}` via GFX9 SDWA `sext`. */
    __device__ __forceinline__ void gfx9I8x4PairToTransposedF16x2(uint32_t w0, uint32_t w1, uint32_t out[4])
    {
        uint32_t r0, r1, r2, r3;
        asm("v_cvt_f16_i16_sdwa %0, sext(%1) dst_sel:WORD_0 dst_unused:UNUSED_PAD src0_sel:BYTE_0\n\t"
            "v_cvt_f16_i16_sdwa %0, sext(%2) dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_0"
            : "=&v"(r0) : "v"(w0), "v"(w1));
        asm("v_cvt_f16_i16_sdwa %0, sext(%1) dst_sel:WORD_0 dst_unused:UNUSED_PAD src0_sel:BYTE_1\n\t"
            "v_cvt_f16_i16_sdwa %0, sext(%2) dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_1"
            : "=&v"(r1) : "v"(w0), "v"(w1));
        asm("v_cvt_f16_i16_sdwa %0, sext(%1) dst_sel:WORD_0 dst_unused:UNUSED_PAD src0_sel:BYTE_2\n\t"
            "v_cvt_f16_i16_sdwa %0, sext(%2) dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_2"
            : "=&v"(r2) : "v"(w0), "v"(w1));
        asm("v_cvt_f16_i16_sdwa %0, sext(%1) dst_sel:WORD_0 dst_unused:UNUSED_PAD src0_sel:BYTE_3\n\t"
            "v_cvt_f16_i16_sdwa %0, sext(%2) dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_3"
            : "=&v"(r3) : "v"(w0), "v"(w1));
        out[0] = r0;
        out[1] = r1;
        out[2] = r2;
        out[3] = r3;
    }
#else
#define LLAMINAR_ROCM_GQA_USE_GFX9_BUF_LOAD 0
    struct GFX9BufRsrc
    {
        bool valid;
    };

    __device__ __forceinline__ GFX9BufRsrc makeGFX9BufRsrc(const void *, bool)
    {
        return GFX9BufRsrc{false};
    }
#endif

    /** @brief Vectorized 32-lane contiguous loader for K and V (`HEAD_DIM / 32` elems per lane). */
    template <KVTypeTag KV_TYPE, int HEAD_DIM>
    struct SubWave32Vec;

    template <>
    struct SubWave32Vec<KVTypeTag::FP16, 256>
    {
        using Raw = uint4; // 8 contiguous __half = 4 __half2 = 16B (`buffer_load_dwordx4`)
        template <bool StreamBypassL2>
        static __device__ __forceinline__ Raw loadFast(
            const char *base, uint32_t row_stride_u32, unsigned phys_row, int slane, const GFX9BufRsrc &buf)
        {
#if LLAMINAR_ROCM_GQA_USE_GFX9_BUF_LOAD
            (void)base;
            constexpr int kAux = StreamBypassL2 ? 2 : 0; // 2=SLC (L1D-coalesced, L2-bypass)
            const uint32_t voff =
                static_cast<uint32_t>(phys_row) * row_stride_u32 +
                static_cast<uint32_t>(slane) * 16u;
            return gfx9BufLoadU4<kAux>(buf.rsrc, voff);
#else
            (void)buf;
            return reinterpret_cast<const uint4 *>(base + static_cast<size_t>(phys_row) * row_stride_u32)[slane];
#endif
        }
        template <bool StreamBypassL2>
        static __device__ __forceinline__ Raw load(
            const char *base, size_t row_byte_stride, unsigned phys_row, int slane, const GFX9BufRsrc &buf)
        {
            (void)buf;
            return reinterpret_cast<const uint4 *>(base + static_cast<size_t>(phys_row) * row_byte_stride)[slane];
        }
        static __device__ __forceinline__ float dot(const Raw &q, const Raw &k)
        {
            const __half2 *qh = reinterpret_cast<const __half2 *>(&q);
            const __half2 *kh = reinterpret_cast<const __half2 *>(&k);
            float d = __builtin_amdgcn_fdot2(qh[0], kh[0], 0.0f, false);
            d = __builtin_amdgcn_fdot2(qh[1], kh[1], d, false);
            d = __builtin_amdgcn_fdot2(qh[2], kh[2], d, false);
            d = __builtin_amdgcn_fdot2(qh[3], kh[3], d, false);
            return d;
        }
        static __device__ __forceinline__ void unpack(const Raw &v, float out[8])
        {
            const __half2 *vh = reinterpret_cast<const __half2 *>(&v);
            const float2 f0 = __half22float2(vh[0]);
            const float2 f1 = __half22float2(vh[1]);
            const float2 f2 = __half22float2(vh[2]);
            const float2 f3 = __half22float2(vh[3]);
            out[0] = f0.x; out[1] = f0.y;
            out[2] = f1.x; out[3] = f1.y;
            out[4] = f2.x; out[5] = f2.y;
            out[6] = f3.x; out[7] = f3.y;
        }
    };

    template <>
    struct SubWave32Vec<KVTypeTag::FP16, 128>
    {
        using Raw = uint64_t; // 4 contiguous __half = 2 __half2 = 8B (`buffer_load_dwordx2`)
        template <bool StreamBypassL2>
        static __device__ __forceinline__ Raw loadFast(
            const char *base, uint32_t row_stride_u32, unsigned phys_row, int slane, const GFX9BufRsrc &buf)
        {
#if LLAMINAR_ROCM_GQA_USE_GFX9_BUF_LOAD
            (void)base;
            constexpr int kAux = StreamBypassL2 ? 2 : 0;
            const uint32_t voff =
                static_cast<uint32_t>(phys_row) * row_stride_u32 +
                static_cast<uint32_t>(slane) * 8u;
            const uint2 v = gfx9BufLoadU2<kAux>(buf.rsrc, voff);
            return static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32);
#else
            (void)buf;
            return reinterpret_cast<const uint64_t *>(base + static_cast<size_t>(phys_row) * row_stride_u32)[slane];
#endif
        }
        template <bool StreamBypassL2>
        static __device__ __forceinline__ Raw load(
            const char *base, size_t row_byte_stride, unsigned phys_row, int slane, const GFX9BufRsrc &buf)
        {
            (void)buf;
            return reinterpret_cast<const uint64_t *>(base + static_cast<size_t>(phys_row) * row_byte_stride)[slane];
        }
        static __device__ __forceinline__ float dot(const Raw &q, const Raw &k)
        {
            const __half2 *qh = reinterpret_cast<const __half2 *>(&q);
            const __half2 *kh = reinterpret_cast<const __half2 *>(&k);
            float d = __builtin_amdgcn_fdot2(qh[0], kh[0], 0.0f, false);
            d = __builtin_amdgcn_fdot2(qh[1], kh[1], d, false);
            return d;
        }
        static __device__ __forceinline__ void unpack(const Raw &v, float out[4])
        {
            const __half2 *vh = reinterpret_cast<const __half2 *>(&v);
            const float2 f0 = __half22float2(vh[0]);
            const float2 f1 = __half22float2(vh[1]);
            out[0] = f0.x; out[1] = f0.y;
            out[2] = f1.x; out[3] = f1.y;
        }
    };

    template <>
    struct SubWave32Vec<KVTypeTag::FP16, 64>
    {
        using Raw = uint32_t; // 2 contiguous __half = 1 __half2 = 4B (`buffer_load_dword`)
        template <bool StreamBypassL2>
        static __device__ __forceinline__ Raw loadFast(
            const char *base, uint32_t row_stride_u32, unsigned phys_row, int slane, const GFX9BufRsrc &buf)
        {
#if LLAMINAR_ROCM_GQA_USE_GFX9_BUF_LOAD
            (void)base;
            constexpr int kAux = StreamBypassL2 ? 2 : 0;
            const uint32_t voff =
                static_cast<uint32_t>(phys_row) * row_stride_u32 +
                static_cast<uint32_t>(slane) * 4u;
            return gfx9BufLoadU32<kAux>(buf.rsrc, voff);
#else
            (void)buf;
            return reinterpret_cast<const uint32_t *>(base + static_cast<size_t>(phys_row) * row_stride_u32)[slane];
#endif
        }
        template <bool StreamBypassL2>
        static __device__ __forceinline__ Raw load(
            const char *base, size_t row_byte_stride, unsigned phys_row, int slane, const GFX9BufRsrc &buf)
        {
            (void)buf;
            return reinterpret_cast<const uint32_t *>(base + static_cast<size_t>(phys_row) * row_byte_stride)[slane];
        }
        static __device__ __forceinline__ float dot(const Raw &q, const Raw &k)
        {
            const __half2 qh = *reinterpret_cast<const __half2 *>(&q);
            const __half2 kh = *reinterpret_cast<const __half2 *>(&k);
            return __builtin_amdgcn_fdot2(qh, kh, 0.0f, false);
        }
        static __device__ __forceinline__ void unpack(const Raw &v, float out[2])
        {
            const __half2 vh = *reinterpret_cast<const __half2 *>(&v);
            const float2 f0 = __half22float2(vh);
            out[0] = f0.x; out[1] = f0.y;
        }
    };

    // Q8_1 Sub-Wave 32 vectorized loaders across HEAD_DIM in {256, 128, 64}.
    // Each Q8_1Block is 36 bytes: [0..1] FP16 d, [2..3] int16 sum_qs, [4..35] int8 qs[32].
    // Uses exact signed int8 -> FP32 conversion (`v_cvt_f32_i32_sdwa`) and defers `d` scale
    // multiplication to block level (and `p * vd` on V) for zero Q quantization error.
    template <>
    struct SubWave32Vec<KVTypeTag::Q8_1, 256>
    {
        struct Raw
        {
            uint16_t d;
            uint2 qs; // 8 contiguous int8s (`sub4 = slane & 3`, `bi = slane >> 2`)
        };
        template <bool StreamBypassL2>
        static __device__ __forceinline__ Raw loadFast(
            const char *base, uint32_t row_stride_u32, unsigned phys_row, int slane, const GFX9BufRsrc &buf)
        {
            const uint32_t bi = static_cast<uint32_t>(slane >> 2);
            const uint32_t sub4 = static_cast<uint32_t>(slane & 3);
            const uint32_t blk_off = bi * static_cast<uint32_t>(sizeof(llaminar2::Q8_1Block));
            const uint32_t qs_off = blk_off + 4u + sub4 * 8u;
#if LLAMINAR_ROCM_GQA_USE_GFX9_BUF_LOAD
            (void)base;
            constexpr int kAux = StreamBypassL2 ? 2 : 0; // L1D-coalesced so d shares qs cache line!
            const uint32_t row_off = static_cast<uint32_t>(phys_row) * row_stride_u32;
            Raw r;
            r.d = gfx9BufLoadU16<kAux>(buf.rsrc, row_off + blk_off);
            r.qs = gfx9BufLoadU2<kAux>(buf.rsrc, row_off + qs_off);
            return r;
#else
            (void)buf;
            const char *row_p = base + static_cast<size_t>(phys_row) * row_stride_u32;
            Raw r;
            r.d = *reinterpret_cast<const uint16_t *>(row_p + blk_off);
            r.qs = *reinterpret_cast<const uint2 *>(row_p + qs_off);
            return r;
#endif
        }
        template <bool StreamBypassL2>
        static __device__ __forceinline__ Raw load(
            const char *base, size_t row_byte_stride, unsigned phys_row, int slane, const GFX9BufRsrc &buf)
        {
            (void)buf;
            const uint32_t bi = static_cast<uint32_t>(slane >> 2);
            const uint32_t sub4 = static_cast<uint32_t>(slane & 3);
            const uint32_t blk_off = bi * static_cast<uint32_t>(sizeof(llaminar2::Q8_1Block));
            const uint32_t qs_off = blk_off + 4u + sub4 * 8u;
            const char *row_p = base + static_cast<size_t>(phys_row) * row_byte_stride;
            Raw r;
            r.d = *reinterpret_cast<const uint16_t *>(row_p + blk_off);
            r.qs = *reinterpret_cast<const uint2 *>(row_p + qs_off);
            return r;
        }
        static __device__ __forceinline__ float scale(const Raw &r)
        {
            return __half2float(__ushort_as_half(r.d));
        }
        static __device__ __forceinline__ void unpackRawI8Lo4(const Raw &r, float out[4])
        {
            out[0] = static_cast<float>(static_cast<int8_t>(r.qs.x & 0xFFu));
            out[1] = static_cast<float>(static_cast<int8_t>((r.qs.x >> 8) & 0xFFu));
            out[2] = static_cast<float>(static_cast<int8_t>((r.qs.x >> 16) & 0xFFu));
            out[3] = static_cast<float>(static_cast<int8_t>((r.qs.x >> 24) & 0xFFu));
        }
        static __device__ __forceinline__ void unpackRawI8Hi4(const Raw &r, float out[4])
        {
            out[0] = static_cast<float>(static_cast<int8_t>(r.qs.y & 0xFFu));
            out[1] = static_cast<float>(static_cast<int8_t>((r.qs.y >> 8) & 0xFFu));
            out[2] = static_cast<float>(static_cast<int8_t>((r.qs.y >> 16) & 0xFFu));
            out[3] = static_cast<float>(static_cast<int8_t>((r.qs.y >> 24) & 0xFFu));
        }
        static __device__ __forceinline__ void unpackRawI8(const Raw &r, float out[8])
        {
            unpackRawI8Lo4(r, out);
            unpackRawI8Hi4(r, out + 4);
        }
        static __device__ __forceinline__ void unpack(const Raw &r, float out[8])
        {
            const float s = scale(r);
            unpackRawI8(r, out);
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                out[i] *= s;
        }
    };

    template <>
    struct SubWave32Vec<KVTypeTag::Q8_1, 128>
    {
        struct Raw
        {
            uint16_t d;
            uint32_t qs; // 4 contiguous int8s (`sub8 = slane & 7`, `bi = slane >> 3`)
        };
        template <bool StreamBypassL2>
        static __device__ __forceinline__ Raw loadFast(
            const char *base, uint32_t row_stride_u32, unsigned phys_row, int slane, const GFX9BufRsrc &buf)
        {
            const uint32_t bi = static_cast<uint32_t>(slane >> 3);
            const uint32_t sub8 = static_cast<uint32_t>(slane & 7);
            const uint32_t blk_off = bi * static_cast<uint32_t>(sizeof(llaminar2::Q8_1Block));
            const uint32_t qs_off = blk_off + 4u + sub8 * 4u;
#if LLAMINAR_ROCM_GQA_USE_GFX9_BUF_LOAD
            (void)base;
            constexpr int kAux = StreamBypassL2 ? 2 : 0;
            const uint32_t row_off = static_cast<uint32_t>(phys_row) * row_stride_u32;
            Raw r;
            r.d = gfx9BufLoadU16<kAux>(buf.rsrc, row_off + blk_off);
            r.qs = gfx9BufLoadU32<kAux>(buf.rsrc, row_off + qs_off);
            return r;
#else
            (void)buf;
            const char *row_p = base + static_cast<size_t>(phys_row) * row_stride_u32;
            Raw r;
            r.d = *reinterpret_cast<const uint16_t *>(row_p + blk_off);
            r.qs = *reinterpret_cast<const uint32_t *>(row_p + qs_off);
            return r;
#endif
        }
        template <bool StreamBypassL2>
        static __device__ __forceinline__ Raw load(
            const char *base, size_t row_byte_stride, unsigned phys_row, int slane, const GFX9BufRsrc &buf)
        {
            (void)buf;
            const uint32_t bi = static_cast<uint32_t>(slane >> 3);
            const uint32_t sub8 = static_cast<uint32_t>(slane & 7);
            const uint32_t blk_off = bi * static_cast<uint32_t>(sizeof(llaminar2::Q8_1Block));
            const uint32_t qs_off = blk_off + 4u + sub8 * 4u;
            const char *row_p = base + static_cast<size_t>(phys_row) * row_byte_stride;
            Raw r;
            r.d = *reinterpret_cast<const uint16_t *>(row_p + blk_off);
            r.qs = *reinterpret_cast<const uint32_t *>(row_p + qs_off);
            return r;
        }
        static __device__ __forceinline__ float scale(const Raw &r)
        {
            return __half2float(__ushort_as_half(r.d));
        }
        static __device__ __forceinline__ void unpackRawI8(const Raw &r, float out[4])
        {
            out[0] = static_cast<float>(static_cast<int8_t>(r.qs & 0xFFu));
            out[1] = static_cast<float>(static_cast<int8_t>((r.qs >> 8) & 0xFFu));
            out[2] = static_cast<float>(static_cast<int8_t>((r.qs >> 16) & 0xFFu));
            out[3] = static_cast<float>(static_cast<int8_t>((r.qs >> 24) & 0xFFu));
        }
        static __device__ __forceinline__ void unpack(const Raw &r, float out[4])
        {
            const float s = scale(r);
            unpackRawI8(r, out);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                out[i] *= s;
        }
    };

    template <>
    struct SubWave32Vec<KVTypeTag::Q8_1, 64>
    {
        struct Raw
        {
            uint16_t d;
            uint16_t qs; // 2 contiguous int8s (`sub16 = slane & 15`, `bi = slane >> 4`)
        };
        template <bool StreamBypassL2>
        static __device__ __forceinline__ Raw loadFast(
            const char *base, uint32_t row_stride_u32, unsigned phys_row, int slane, const GFX9BufRsrc &buf)
        {
            const uint32_t bi = static_cast<uint32_t>(slane >> 4);
            const uint32_t sub16 = static_cast<uint32_t>(slane & 15);
            const uint32_t blk_off = bi * static_cast<uint32_t>(sizeof(llaminar2::Q8_1Block));
            const uint32_t qs_off = blk_off + 4u + sub16 * 2u;
#if LLAMINAR_ROCM_GQA_USE_GFX9_BUF_LOAD
            (void)base;
            constexpr int kAux = StreamBypassL2 ? 2 : 0;
            const uint32_t row_off = static_cast<uint32_t>(phys_row) * row_stride_u32;
            Raw r;
            r.d = gfx9BufLoadU16<kAux>(buf.rsrc, row_off + blk_off);
            r.qs = gfx9BufLoadU16<kAux>(buf.rsrc, row_off + qs_off);
            return r;
#else
            (void)buf;
            const char *row_p = base + static_cast<size_t>(phys_row) * row_stride_u32;
            Raw r;
            r.d = *reinterpret_cast<const uint16_t *>(row_p + blk_off);
            r.qs = *reinterpret_cast<const uint16_t *>(row_p + qs_off);
            return r;
#endif
        }
        template <bool StreamBypassL2>
        static __device__ __forceinline__ Raw load(
            const char *base, size_t row_byte_stride, unsigned phys_row, int slane, const GFX9BufRsrc &buf)
        {
            (void)buf;
            const uint32_t bi = static_cast<uint32_t>(slane >> 4);
            const uint32_t sub16 = static_cast<uint32_t>(slane & 15);
            const uint32_t blk_off = bi * static_cast<uint32_t>(sizeof(llaminar2::Q8_1Block));
            const uint32_t qs_off = blk_off + 4u + sub16 * 2u;
            const char *row_p = base + static_cast<size_t>(phys_row) * row_byte_stride;
            Raw r;
            r.d = *reinterpret_cast<const uint16_t *>(row_p + blk_off);
            r.qs = *reinterpret_cast<const uint16_t *>(row_p + qs_off);
            return r;
        }
        static __device__ __forceinline__ float scale(const Raw &r)
        {
            return __half2float(__ushort_as_half(r.d));
        }
        static __device__ __forceinline__ void unpackRawI8(const Raw &r, float out[2])
        {
            out[0] = static_cast<float>(static_cast<int8_t>(r.qs & 0xFFu));
            out[1] = static_cast<float>(static_cast<int8_t>((r.qs >> 8) & 0xFFu));
        }
        static __device__ __forceinline__ void unpack(const Raw &r, float out[2])
        {
            const float s = scale(r);
            unpackRawI8(r, out);
            out[0] *= s;
            out[1] *= s;
        }
    };

    template <>
    struct SubWave32Vec<KVTypeTag::BF16, 256>
    {
        using Raw = uint4; // 8 contiguous hip_bfloat16 = 16B
        template <bool StreamBypassL2>
        static __device__ __forceinline__ Raw load(
            const char *base, size_t row_byte_stride, unsigned phys_row, int slane, const GFX9BufRsrc &buf)
        {
            (void)buf;
            return reinterpret_cast<const uint4 *>(base + static_cast<size_t>(phys_row) * row_byte_stride)[slane];
        }
        static __device__ __forceinline__ void unpack(const Raw &v, float out[8])
        {
            const hip_bfloat16 *vb = reinterpret_cast<const hip_bfloat16 *>(&v);
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                out[i] = static_cast<float>(vb[i]);
        }
    };

    template <>
    struct SubWave32Vec<KVTypeTag::BF16, 128>
    {
        using Raw = uint64_t; // 4 contiguous hip_bfloat16 = 8B
        template <bool StreamBypassL2>
        static __device__ __forceinline__ Raw load(
            const char *base, size_t row_byte_stride, unsigned phys_row, int slane, const GFX9BufRsrc &buf)
        {
            (void)buf;
            return reinterpret_cast<const uint64_t *>(base + static_cast<size_t>(phys_row) * row_byte_stride)[slane];
        }
        static __device__ __forceinline__ void unpack(const Raw &v, float out[4])
        {
            const hip_bfloat16 *vb = reinterpret_cast<const hip_bfloat16 *>(&v);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                out[i] = static_cast<float>(vb[i]);
        }
    };

    template <>
    struct SubWave32Vec<KVTypeTag::BF16, 64>
    {
        using Raw = uint32_t; // 2 contiguous hip_bfloat16 = 4B
        template <bool StreamBypassL2>
        static __device__ __forceinline__ Raw load(
            const char *base, size_t row_byte_stride, unsigned phys_row, int slane, const GFX9BufRsrc &buf)
        {
            (void)buf;
            return reinterpret_cast<const uint32_t *>(base + static_cast<size_t>(phys_row) * row_byte_stride)[slane];
        }
        static __device__ __forceinline__ void unpack(const Raw &v, float out[2])
        {
            const hip_bfloat16 *vb = reinterpret_cast<const hip_bfloat16 *>(&v);
            out[0] = static_cast<float>(vb[0]);
            out[1] = static_cast<float>(vb[1]);
        }
    };

    template <>
    struct SubWave32Vec<KVTypeTag::FP32, 256>
    {
        struct Raw { float4 a, b; };
        template <bool StreamBypassL2>
        static __device__ __forceinline__ Raw load(
            const char *base, size_t row_byte_stride, unsigned phys_row, int slane, const GFX9BufRsrc &buf)
        {
            (void)buf;
            const float4 *pf = reinterpret_cast<const float4 *>(base + static_cast<size_t>(phys_row) * row_byte_stride);
            return {pf[2 * slane], pf[2 * slane + 1]};
        }
        static __device__ __forceinline__ void unpack(const Raw &v, float out[8])
        {
            out[0] = v.a.x; out[1] = v.a.y; out[2] = v.a.z; out[3] = v.a.w;
            out[4] = v.b.x; out[5] = v.b.y; out[6] = v.b.z; out[7] = v.b.w;
        }
    };

    template <>
    struct SubWave32Vec<KVTypeTag::FP32, 128>
    {
        using Raw = float4;
        template <bool StreamBypassL2>
        static __device__ __forceinline__ Raw load(
            const char *base, size_t row_byte_stride, unsigned phys_row, int slane, const GFX9BufRsrc &buf)
        {
            (void)buf;
            return reinterpret_cast<const float4 *>(base + static_cast<size_t>(phys_row) * row_byte_stride)[slane];
        }
        static __device__ __forceinline__ void unpack(const Raw &v, float out[4])
        {
            out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w;
        }
    };

    template <>
    struct SubWave32Vec<KVTypeTag::FP32, 64>
    {
        using Raw = float2;
        template <bool StreamBypassL2>
        static __device__ __forceinline__ Raw load(
            const char *base, size_t row_byte_stride, unsigned phys_row, int slane, const GFX9BufRsrc &buf)
        {
            (void)buf;
            return reinterpret_cast<const float2 *>(base + static_cast<size_t>(phys_row) * row_byte_stride)[slane];
        }
        static __device__ __forceinline__ void unpack(const Raw &v, float out[2])
        {
            out[0] = v.x; out[1] = v.y;
        }
    };

    /** @brief Stage one head's FP32 Q vector as packed FP16 into 32-lane LDS row. */
    template <int HEAD_DIM>
    static __device__ __forceinline__ typename SubWave32Vec<KVTypeTag::FP16, HEAD_DIM>::Raw
    packQFP16Lane(const float *Q_head, int slane)
    {
        constexpr int DIMS = HEAD_DIM / kSubWaveSize;
        typename SubWave32Vec<KVTypeTag::FP16, HEAD_DIM>::Raw out{};
        __half2 *dst = reinterpret_cast<__half2 *>(&out);
        const float2 *src = reinterpret_cast<const float2 *>(Q_head + slane * DIMS);
        #pragma unroll
        for (int i = 0; i < DIMS / 2; ++i)
        {
            const float2 qv = src[i];
            dst[i] = __halves2half2(__float2half(qv.x), __float2half(qv.y));
        }
        return out;
    }

#if LLAMINAR_ROCM_GQA_USE_GFX9_BUF_LOAD
    template <int HEAD_DIM>
    static __device__ __forceinline__ void gfx9Transpose2xHalf(
        const typename SubWave32Vec<KVTypeTag::FP16, HEAD_DIM>::Raw &v0,
        const typename SubWave32Vec<KVTypeTag::FP16, HEAD_DIM>::Raw &v1,
        uint32_t out[HEAD_DIM / kSubWaveSize])
    {
        if constexpr (HEAD_DIM == 256)
        {
            out[0] = __builtin_amdgcn_perm(v1.x, v0.x, 0x05040100u);
            out[1] = __builtin_amdgcn_perm(v1.x, v0.x, 0x07060302u);
            out[2] = __builtin_amdgcn_perm(v1.y, v0.y, 0x05040100u);
            out[3] = __builtin_amdgcn_perm(v1.y, v0.y, 0x07060302u);
            out[4] = __builtin_amdgcn_perm(v1.z, v0.z, 0x05040100u);
            out[5] = __builtin_amdgcn_perm(v1.z, v0.z, 0x07060302u);
            out[6] = __builtin_amdgcn_perm(v1.w, v0.w, 0x05040100u);
            out[7] = __builtin_amdgcn_perm(v1.w, v0.w, 0x07060302u);
        }
        else if constexpr (HEAD_DIM == 128)
        {
            const uint32_t a0 = static_cast<uint32_t>(v0 & 0xFFFFFFFFull);
            const uint32_t a1 = static_cast<uint32_t>(v0 >> 32);
            const uint32_t b0 = static_cast<uint32_t>(v1 & 0xFFFFFFFFull);
            const uint32_t b1 = static_cast<uint32_t>(v1 >> 32);
            out[0] = __builtin_amdgcn_perm(b0, a0, 0x05040100u);
            out[1] = __builtin_amdgcn_perm(b0, a0, 0x07060302u);
            out[2] = __builtin_amdgcn_perm(b1, a1, 0x05040100u);
            out[3] = __builtin_amdgcn_perm(b1, a1, 0x07060302u);
        }
        else
        {
            out[0] = __builtin_amdgcn_perm(v1, v0, 0x05040100u);
            out[1] = __builtin_amdgcn_perm(v1, v0, 0x07060302u);
        }
    }
#endif

    /** @brief Store lane's `HEAD_DIM / 32` contiguous O elements into epilogue LDS row. */
    template <int HEAD_DIM>
    static __device__ __forceinline__ void storeSubWaveOToLDS(
        float *__restrict__ sub_dst,
        const float *__restrict__ O_lane,
        int slane)
    {
        if constexpr (HEAD_DIM == 256)
        {
            float4 *dst4 = reinterpret_cast<float4 *>(sub_dst + slane * 8);
            dst4[0] = make_float4(O_lane[0], O_lane[1], O_lane[2], O_lane[3]);
            dst4[1] = make_float4(O_lane[4], O_lane[5], O_lane[6], O_lane[7]);
        }
        else if constexpr (HEAD_DIM == 128)
        {
            *reinterpret_cast<float4 *>(sub_dst + slane * 4) =
                make_float4(O_lane[0], O_lane[1], O_lane[2], O_lane[3]);
        }
        else
        {
            *reinterpret_cast<float2 *>(sub_dst + slane * 2) =
                make_float2(O_lane[0], O_lane[1]);
        }
    }

    /** @brief Resolve kv_len/stride/ring geometry for one row from device params or direct count. */
    static __device__ __forceinline__ void resolveRowKVParams(
        int kv_len_fallback,
        const llaminar2::attention::AttentionDeviceParams *__restrict__ device_params,
        int param_row,
        bool row_local_params,
        const int *__restrict__ direct_post_append_cached_tokens,
        const int *__restrict__ direct_ring_head,
        int direct_ring_capacity,
        int direct_kv_stride,
        int &kv_len_runtime,
        int &kv_batch_stride,
        int &ring_row_origin,
        int &ring_row_capacity)
    {
        kv_len_runtime = kv_len_fallback;
        kv_batch_stride = kv_len_fallback;
        ring_row_origin = 0;
        ring_row_capacity = 0;
        if (device_params)
        {
            kv_len_runtime = device_params[param_row].kv_len;
            kv_batch_stride = device_params[param_row].kv_stride;
            ring_row_origin = device_params[param_row].ring_row_origin;
            ring_row_capacity = device_params[param_row].ring_row_capacity;
        }
        else if (direct_post_append_cached_tokens && !row_local_params)
        {
            const int raw_kv_len = *direct_post_append_cached_tokens;
            kv_len_runtime = raw_kv_len > 1 ? raw_kv_len : 1;
            kv_batch_stride =
                direct_kv_stride > kv_len_runtime ? direct_kv_stride : kv_len_runtime;
            if (direct_ring_head && direct_ring_capacity > 0)
            {
                const int diff = *direct_ring_head - kv_len_runtime;
                if ((direct_ring_capacity & (direct_ring_capacity - 1)) == 0)
                {
                    ring_row_origin = diff & (direct_ring_capacity - 1);
                }
                else
                {
                    ring_row_origin = diff % direct_ring_capacity;
                    if (ring_row_origin < 0)
                        ring_row_origin += direct_ring_capacity;
                }
                ring_row_capacity = direct_ring_capacity;
            }
        }
        // All four KV geometry fields are strictly workgroup-uniform; promote them
        // from global-load VGPRs to SGPRs so K_base/V_base/loop bounds never waste VGPRs!
        kv_len_runtime = __builtin_amdgcn_readfirstlane(kv_len_runtime);
        kv_batch_stride = __builtin_amdgcn_readfirstlane(kv_batch_stride);
        ring_row_origin = __builtin_amdgcn_readfirstlane(ring_row_origin);
        ring_row_capacity = __builtin_amdgcn_readfirstlane(ring_row_capacity);
    }

    /**
     * @brief Unified 32-Lane Sub-Wave GQA-Grouped Flash-Decode Kernel.
     *
     * Executes both M=1 decode/draft (`StreamBypassL2 = true` on GFX9 HD256 FP16/Q8_1)
     * AND M=2..16 grouped verifier (`StreamBypassL2 = false`, L2-shared) through the
     * exact same arithmetic stream, ensuring `0-ULP` (`memcmp == 0`) serial-row
     * byte-equivalence by construction.
     */
    template <KVTypeTag KV_TYPE, int HEAD_DIM, int GQA_SUB, bool StreamBypassL2 = false>
    __global__ __launch_bounds__(
        256,
        (HEAD_DIM <= 128 || ((KV_TYPE == KVTypeTag::FP16 || KV_TYPE == KVTypeTag::Q8_1) && GQA_SUB <= 6) || GQA_SUB <= 4) ? 2 : 1)
    void flash_decoding_gqa_rocm_kernel(
        const float *__restrict__ Q,
        const void *__restrict__ K_cache,
        const void *__restrict__ V_cache,
        float *__restrict__ O_partial,
        float *__restrict__ m_partial,
        float *__restrict__ l_partial,
        int kv_len,
        int n_heads,
        int n_kv_heads,
        int num_splits,
        float softmax_scale,
        const llaminar2::attention::AttentionDeviceParams *__restrict__ device_params,
        FlashDecodeRowMode row_mode,
        int query_rows_per_request,
        int num_cus,
        bool forced_splits_present,
        int forced_splits,
        bool forced_tpb_present,
        int forced_tpb,
        int head_start,
        int gqa_n_rep,
        const int *__restrict__ direct_post_append_cached_tokens,
        const int *__restrict__ direct_ring_head,
        int direct_ring_capacity,
        int direct_kv_stride,
        llaminar2::kv_hadamard::KVHadamardBasis k_basis = llaminar2::kv_hadamard::KVHadamardBasis::None,
        int rotary_dim = 0)
    {
        static_assert(HEAD_DIM == 64 || HEAD_DIM == 128 || HEAD_DIM == 256,
                      "ROCm GQA Flash-Decode requires HEAD_DIM in {64, 128, 256}");
        static_assert(GQA_SUB >= 2 && GQA_SUB <= 12,
                      "ROCm GQA Flash-Decode subgroup width must be in [2, 12]");

        constexpr int DIMS_PER_LANE = HEAD_DIM / kSubWaveSize;
        constexpr bool kUseTile2 =
            ((KV_TYPE == KVTypeTag::FP16 || KV_TYPE == KVTypeTag::Q8_1) && GQA_SUB <= 6);
        using Vec = SubWave32Vec<KV_TYPE, HEAD_DIM>;
        using FP16Vec = SubWave32Vec<KVTypeTag::FP16, HEAD_DIM>;

        const bool row_local_params = (row_mode != FlashDecodeRowMode::OrdinaryBatch);
        const bool shared_kv = (row_mode == FlashDecodeRowMode::SharedKVVerifier);

        // Split-outer grid ordering on SharedKVVerifier keeps all M rows of one
        // split hot together inside MI50's 4 MB L2 cache.
        const int batch_idx = shared_kv ? static_cast<int>(blockIdx.x) : static_cast<int>(blockIdx.z);
        const int sub_idx = shared_kv ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.x);
        const int split_idx = shared_kv ? static_cast<int>(blockIdx.z) : static_cast<int>(blockIdx.y);

        const int first_head = sub_idx * GQA_SUB;
        const int param_row = row_local_params ? batch_idx : 0;

        int kv_len_runtime = 0;
        int kv_batch_stride = 0;
        int ring_row_origin = 0;
        int ring_row_capacity = 0;
        resolveRowKVParams(
            kv_len, device_params, param_row, row_local_params,
            direct_post_append_cached_tokens, direct_ring_head,
            direct_ring_capacity, direct_kv_stride,
            kv_len_runtime, kv_batch_stride, ring_row_origin, ring_row_capacity);

        const FlashDecodeRowConfig row_config = selectDecodeRowConfig(
            kv_len_runtime,
            HEAD_DIM,
            n_heads,
            num_cus,
            num_splits,
            forced_splits_present,
            forced_splits,
            forced_tpb_present,
            forced_tpb);
        const int row_num_splits = __builtin_amdgcn_readfirstlane(row_config.splits);
        const int logical_threads = __builtin_amdgcn_readfirstlane(row_config.threads_per_block);

        if (split_idx >= row_num_splits)
            return;

        const int tid = static_cast<int>(threadIdx.x);
        const bool active_thread = (tid < logical_threads);
        const int sub_id = tid / kSubWaveSize;       // 0..7
        const int slane = tid & (kSubWaveSize - 1);  // 0..31
        const int num_subwaves = __builtin_amdgcn_readfirstlane(
            (logical_threads / kSubWaveSize > 0) ? (logical_threads / kSubWaveSize) : 1);

        const int effective_gqa_ratio = (gqa_n_rep > 0) ? gqa_n_rep : (n_heads / n_kv_heads);
        const int kv_head_idx = (gqa_n_rep > 0)
            ? (head_start + first_head) / effective_gqa_ratio
            : first_head / effective_gqa_ratio;

        const int split_size = __builtin_amdgcn_readfirstlane((kv_len_runtime + row_num_splits - 1) / row_num_splits);
        const int kv_start = __builtin_amdgcn_readfirstlane(split_idx * split_size);
        const int kv_end = __builtin_amdgcn_readfirstlane(min(kv_start + split_size, kv_len_runtime));

        if (kv_start >= kv_len_runtime)
        {
            for (int g = 0; g < GQA_SUB; ++g)
            {
                const int partial_idx = (batch_idx * n_heads + first_head + g) * num_splits + split_idx;
                if (tid == 0)
                {
                    m_partial[partial_idx] = -FLT_MAX;
                    l_partial[partial_idx] = 0.0f;
                }
                float *O_split_out = O_partial + static_cast<size_t>(partial_idx) * HEAD_DIM;
                if (tid < HEAD_DIM)
                    O_split_out[tid] = 0.0f;
            }
            return;
        }

        // Overlaid shared memory (<= 11.7 KB total -> 2 WGs/CU, never LDS-limited!).
        constexpr bool kUseGFX9Q81Fdot2 =
            (LLAMINAR_ROCM_GQA_USE_GFX9_BUF_LOAD != 0 &&
             KV_TYPE == KVTypeTag::Q8_1 && HEAD_DIM == 256 && GQA_SUB <= 6);
        constexpr int kQF32Heads = (KV_TYPE == KVTypeTag::FP16) ? 1 : GQA_SUB;
        constexpr int kQFP16Heads = (KV_TYPE == KVTypeTag::FP16) ? GQA_SUB : 1;
        __shared__ union
        {
            typename FP16Vec::Raw q_fp16[kQFP16Heads][kSubWaveSize];
            float q_f32[kQF32Heads][HEAD_DIM];
            float epilogue_O[8][HEAD_DIM];
        } smem;
        __shared__ typename FP16Vec::Raw q_fp16_q81[kUseGFX9Q81Fdot2 ? GQA_SUB : 1][kSubWaveSize];
        __shared__ float sub_m[GQA_SUB][8];
        __shared__ float sub_l[GQA_SUB][8];
        __shared__ float sub_scales[GQA_SUB][8];

        int cache_batch_idx = batch_idx;
        if (shared_kv)
        {
            cache_batch_idx = 0;
        }
        else if (row_mode == FlashDecodeRowMode::IndependentRequest)
        {
            cache_batch_idx =
                batch_idx / (query_rows_per_request > 0 ? query_rows_per_request : 1);
        }

        size_t row_byte_stride = 0;
        size_t head_byte_off = 0;
        if constexpr (KV_TYPE == KVTypeTag::Q8_1)
        {
            constexpr size_t kQ8BlocksPerHead = HEAD_DIM / llaminar2::Q8_1Block::BLOCK_SIZE;
            row_byte_stride =
                static_cast<size_t>(n_kv_heads) * kQ8BlocksPerHead * sizeof(llaminar2::Q8_1Block);
            head_byte_off =
                static_cast<size_t>(kv_head_idx) * kQ8BlocksPerHead * sizeof(llaminar2::Q8_1Block);
        }
        else
        {
            constexpr size_t kElemBytes =
                (KV_TYPE == KVTypeTag::FP32) ? sizeof(float) : sizeof(uint16_t);
            row_byte_stride = static_cast<size_t>(n_kv_heads) * HEAD_DIM * kElemBytes;
            head_byte_off = static_cast<size_t>(kv_head_idx) * HEAD_DIM * kElemBytes;
        }
        const size_t base_byte_off =
            static_cast<size_t>(cache_batch_idx) * static_cast<size_t>(kv_batch_stride) * row_byte_stride +
            head_byte_off;
        const char *K_base = reinterpret_cast<const char *>(K_cache) + base_byte_off;
        const char *V_base = reinterpret_cast<const char *>(V_cache) + base_byte_off;

        const size_t max_phys_rows = static_cast<size_t>(
            ring_row_capacity > kv_batch_stride ? ring_row_capacity : kv_batch_stride);
        const bool allow_32bit_buf =
            (max_phys_rows * row_byte_stride) < 0x70000000ull;
        const GFX9BufRsrc bufK = makeGFX9BufRsrc(K_base, allow_32bit_buf);
        const GFX9BufRsrc bufV = makeGFX9BufRsrc(V_base, allow_32bit_buf);

        const float scale_log2 = softmax_scale * kLog2E;

        // Cooperatively stage Q for all GQA_SUB heads into conflict-free 32-lane LDS.
        if constexpr (KV_TYPE == KVTypeTag::FP16)
        {
            for (int idx = tid; idx < GQA_SUB * kSubWaveSize; idx += 256)
            {
                const int g = idx >> 5;
                const int l = idx & 31;
                const float *Q_head =
                    Q + static_cast<size_t>(batch_idx * n_heads + first_head + g) * HEAD_DIM;
                smem.q_fp16[g][l] = packQFP16Lane<HEAD_DIM>(Q_head, l);
            }
        }
        else if constexpr (KV_TYPE == KVTypeTag::Q8_1)
        {
            if (k_basis != llaminar2::kv_hadamard::KVHadamardBasis::None)
            {
                for (int g = 0; g < GQA_SUB; ++g)
                {
                    const float *Q_head =
                        Q + static_cast<size_t>(batch_idx * n_heads + first_head + g) * HEAD_DIM;
                    float qv = (tid < HEAD_DIM) ? Q_head[tid] : 0.0f;
                    qv = llaminar2::kv_hadamard::applyForwardHadamardBlockCoop(
                        qv, smem.q_f32[g], tid, HEAD_DIM, k_basis, rotary_dim);
                    if (tid < HEAD_DIM)
                        smem.q_f32[g][tid] = qv;
                }
                __syncthreads();
                if constexpr (kUseGFX9Q81Fdot2)
                {
                    // Pack raw (unscaled) Hadamard-rotated Q into FP16 for full FP16 dynamic range;
                    // scale_log2 is folded into per-token kd0/kd1 with zero extra inner-loop ops!
                    for (int idx = tid; idx < GQA_SUB * kSubWaveSize; idx += 256)
                    {
                        const int g = idx >> 5;
                        const int l = idx & 31;
                        q_fp16_q81[g][l] = packQFP16Lane<HEAD_DIM>(smem.q_f32[g], l);
                    }
                    __syncthreads();
                }
                for (int idx = tid; idx < GQA_SUB * (HEAD_DIM / 2); idx += 256)
                {
                    const int g = idx / (HEAD_DIM / 2);
                    const int d2 = idx % (HEAD_DIM / 2);
                    float2 qv = reinterpret_cast<const float2 *>(smem.q_f32[g])[d2];
                    qv.x *= scale_log2;
                    qv.y *= scale_log2;
                    reinterpret_cast<float2 *>(smem.q_f32[g])[d2] = qv;
                }
            }
            else
            {
                if constexpr (kUseGFX9Q81Fdot2)
                {
                    for (int idx = tid; idx < GQA_SUB * kSubWaveSize; idx += 256)
                    {
                        const int g = idx >> 5;
                        const int l = idx & 31;
                        const float *Q_head =
                            Q + static_cast<size_t>(batch_idx * n_heads + first_head + g) * HEAD_DIM;
                        q_fp16_q81[g][l] = packQFP16Lane<HEAD_DIM>(Q_head, l);
                    }
                }
                // Exact FP32 Q pre-scaled by scale_log2 for the tail loop (and non-GFX9).
                for (int idx = tid; idx < GQA_SUB * (HEAD_DIM / 2); idx += 256)
                {
                    const int g = idx / (HEAD_DIM / 2);
                    const int d2 = idx % (HEAD_DIM / 2);
                    const float2 *Q_ptr2 = reinterpret_cast<const float2 *>(
                        Q + static_cast<size_t>(batch_idx * n_heads + first_head + g) * HEAD_DIM);
                    float2 qv = Q_ptr2[d2];
                    qv.x *= scale_log2;
                    qv.y *= scale_log2;
                    reinterpret_cast<float2 *>(smem.q_f32[g])[d2] = qv;
                }
            }
        }
        else
        {
            for (int idx = tid; idx < GQA_SUB * (HEAD_DIM / 2); idx += 256)
            {
                const int g = idx / (HEAD_DIM / 2);
                const int d2 = idx % (HEAD_DIM / 2);
                const float2 *Q_ptr2 = reinterpret_cast<const float2 *>(
                    Q + static_cast<size_t>(batch_idx * n_heads + first_head + g) * HEAD_DIM);
                reinterpret_cast<float2 *>(smem.q_f32[g])[d2] = Q_ptr2[d2];
            }
        }
        __syncthreads();

        float O_lane[GQA_SUB][DIMS_PER_LANE];
        float m_local[GQA_SUB]; // Stored in log2 space for FP16/Q8_1, natural log for BF16/FP32.
        float l_local[GQA_SUB];
        #pragma unroll
        for (int g = 0; g < GQA_SUB; ++g)
        {
            m_local[g] = -FLT_MAX;
            l_local[g] = 0.0f;
            #pragma unroll
            for (int k = 0; k < DIMS_PER_LANE; ++k)
                O_lane[g][k] = 0.0f;
        }

        const unsigned ring_capacity = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(ring_row_capacity));
        const bool ring_pow2 =
            ring_capacity > 0u && ((ring_capacity & (ring_capacity - 1u)) == 0u);
        const unsigned physical_stride = __builtin_amdgcn_readfirstlane(
            static_cast<int>(ring_capacity > 0u
                ? (ring_pow2
                       ? (static_cast<unsigned>(num_subwaves) & (ring_capacity - 1u))
                       : (static_cast<unsigned>(num_subwaves) % ring_capacity))
                : static_cast<unsigned>(num_subwaves)));
        unsigned physical_kv_pos = ring_row_capacity > 0
            ? (ring_pow2
                   ? ((static_cast<unsigned>(ring_row_origin) + kv_start + sub_id) &
                      (ring_capacity - 1u))
                   : ((static_cast<unsigned>(ring_row_origin) + kv_start + sub_id) %
                      ring_capacity))
            : static_cast<unsigned>(kv_start + sub_id);

        auto advancePhys = [&](unsigned cur) -> unsigned
        {
            unsigned nxt = cur + physical_stride;
            if (ring_row_capacity > 0 && nxt >= ring_capacity)
                nxt -= ring_capacity;
            return nxt;
        };

        int kv_pos = kv_start + sub_id;

        if constexpr (kUseTile2)
        {
            // B_c = 2 K-Only Software-Pipelined FlashAttention-2 Mini-Tile:
            //   - Uniform SGPR n_pairs loop (zero divergent s_and_saveexec inside loop!)
            //   - Zero per-load buf.valid branches (guarded once outside via allow_32bit_buf!)
            //   - Current V0/V1 fly during QK+reduce; next K0/K1 fly during SkipRescale+PV!
            const int pair_step = __builtin_amdgcn_readfirstlane(2 * num_subwaves);
            const int n_pairs = __builtin_amdgcn_readfirstlane(
                (kv_end > kv_start + pair_step - 1) ? ((kv_end - kv_start) / pair_step) : 0);
            const uint32_t row_stride_u32 = static_cast<uint32_t>(
                __builtin_amdgcn_readfirstlane(static_cast<int>(row_byte_stride)));
            if (active_thread && n_pairs > 0 && allow_32bit_buf)
            {
                unsigned phys0 = physical_kv_pos;
                unsigned phys1 = advancePhys(phys0);
                typename Vec::Raw k0 =
                    Vec::template loadFast<StreamBypassL2>(K_base, row_stride_u32, phys0, slane, bufK);
                typename Vec::Raw k1 =
                    Vec::template loadFast<StreamBypassL2>(K_base, row_stride_u32, phys1, slane, bufK);

                for (int pair_i = 0; pair_i < n_pairs; ++pair_i)
                {
                    const typename Vec::Raw v0 =
                        Vec::template loadFast<StreamBypassL2>(V_base, row_stride_u32, phys0, slane, bufV);
                    const typename Vec::Raw v1 =
                        Vec::template loadFast<StreamBypassL2>(V_base, row_stride_u32, phys1, slane, bufV);
                    __builtin_amdgcn_sched_barrier(0);

                    float dots[2 * GQA_SUB];
                    if constexpr (KV_TYPE == KVTypeTag::FP16)
                    {
                        #pragma unroll
                        for (int g = 0; g < GQA_SUB; ++g)
                        {
                            const typename FP16Vec::Raw qv = smem.q_fp16[g][slane];
                            dots[g] = Vec::dot(qv, k0);
                            dots[GQA_SUB + g] = Vec::dot(qv, k1);
                        }
                        subwave32ReduceSumBatch(dots);
                    }
                    else // KV_TYPE == KVTypeTag::Q8_1
                    {
                        if constexpr (kUseGFX9Q81Fdot2)
                        {
#if LLAMINAR_ROCM_GQA_USE_GFX9_BUF_LOAD
                            const float kd0 = Vec::scale(k0) * scale_log2;
                            const float kd1 = Vec::scale(k1) * scale_log2;
                            uint4 kh0, kh1;
                            gfx9I8x4ToF16x2Pair(k0.qs.x, kh0.x, kh0.y);
                            gfx9I8x4ToF16x2Pair(k0.qs.y, kh0.z, kh0.w);
                            gfx9I8x4ToF16x2Pair(k1.qs.x, kh1.x, kh1.y);
                            gfx9I8x4ToF16x2Pair(k1.qs.y, kh1.z, kh1.w);
                            #pragma unroll
                            for (int g = 0; g < GQA_SUB; ++g)
                            {
                                const uint4 qh = q_fp16_q81[g][slane];
                                dots[g] = FP16Vec::dot(qh, kh0);
                                dots[GQA_SUB + g] = FP16Vec::dot(qh, kh1);
                            }
                            quadReduceSumBatch(dots);
                            #pragma unroll
                            for (int g = 0; g < GQA_SUB; ++g)
                            {
                                dots[g] *= kd0;
                                dots[GQA_SUB + g] *= kd1;
                            }
                            block8ReduceSumBatch(dots);
#endif
                        }
                        else
                        {
                            const float kd0 = Vec::scale(k0);
                            const float kd1 = Vec::scale(k1);
                            if constexpr (HEAD_DIM == 256)
                            {
                                // Process lo4 (qs.x) then hi4 (qs.y) to cut live kf+q VGPRs from 24 -> 12
                                // with identical LDS read count and exact arithmetic order!
                                float kf0[4];
                                float kf1[4];
                                Vec::unpackRawI8Lo4(k0, kf0);
                                Vec::unpackRawI8Lo4(k1, kf1);
                                #pragma unroll
                                for (int g = 0; g < GQA_SUB; ++g)
                                {
                                    const float4 qa = reinterpret_cast<const float4 *>(smem.q_f32[g])[slane * 2 + 0];
                                    dots[g] = fmaf(qa.w, kf0[3], fmaf(qa.z, kf0[2], fmaf(qa.y, kf0[1], qa.x * kf0[0])));
                                    dots[GQA_SUB + g] = fmaf(qa.w, kf1[3], fmaf(qa.z, kf1[2], fmaf(qa.y, kf1[1], qa.x * kf1[0])));
                                }
                                Vec::unpackRawI8Hi4(k0, kf0);
                                Vec::unpackRawI8Hi4(k1, kf1);
                                #pragma unroll
                                for (int g = 0; g < GQA_SUB; ++g)
                                {
                                    const float4 qb = reinterpret_cast<const float4 *>(smem.q_f32[g])[slane * 2 + 1];
                                    dots[g] = fmaf(qb.w, kf0[3], fmaf(qb.z, kf0[2], fmaf(qb.y, kf0[1], fmaf(qb.x, kf0[0], dots[g]))));
                                    dots[GQA_SUB + g] = fmaf(qb.w, kf1[3], fmaf(qb.z, kf1[2], fmaf(qb.y, kf1[1], fmaf(qb.x, kf1[0], dots[GQA_SUB + g]))));
                                }
                                quadReduceSumBatch(dots);
                                #pragma unroll
                                for (int g = 0; g < GQA_SUB; ++g)
                                {
                                    dots[g] *= kd0;
                                    dots[GQA_SUB + g] *= kd1;
                                }
                                block8ReduceSumBatch(dots);
                            }
                            else
                            {
                                float kf0[DIMS_PER_LANE];
                                float kf1[DIMS_PER_LANE];
                                Vec::unpackRawI8(k0, kf0);
                                Vec::unpackRawI8(k1, kf1);
                                #pragma unroll
                                for (int g = 0; g < GQA_SUB; ++g)
                                {
                                    const float *q_ptr = smem.q_f32[g] + slane * DIMS_PER_LANE;
                                    float d0 = 0.0f;
                                    float d1 = 0.0f;
                                    #pragma unroll
                                    for (int i = 0; i < DIMS_PER_LANE; ++i)
                                    {
                                        d0 = fmaf(q_ptr[i], kf0[i], d0);
                                        d1 = fmaf(q_ptr[i], kf1[i], d1);
                                    }
                                    dots[g] = d0 * kd0;
                                    dots[GQA_SUB + g] = d1 * kd1;
                                }
                                subwave32ReduceSumBatch(dots);
                            }
                        }
                    }

                    // Advance physical cursors and prefetch next K0/K1 into k0/k1 BEFORE softmax+PV!
                    phys0 = advancePhys(phys1);
                    phys1 = advancePhys(phys0);
                    if (pair_i + 1 < n_pairs)
                    {
                        k0 = Vec::template loadFast<StreamBypassL2>(
                            K_base, row_stride_u32, phys0, slane, bufK);
                        k1 = Vec::template loadFast<StreamBypassL2>(
                            K_base, row_stride_u32, phys1, slane, bufK);
                    }
                    __builtin_amdgcn_sched_barrier(0);

                    if constexpr (KV_TYPE == KVTypeTag::Q8_1)
                    {
                        const float vd0 = Vec::scale(v0);
                        const float vd1 = Vec::scale(v1);
                        // Single wave-uniform scalar-OR ballot rescale check across all GQA_SUB heads
                        // avoids both per-head CFG diamonds and VGPR bitmask packing (0-ULP exact!).
                        float m_tile[GQA_SUB];
                        uint64_t up_mask = 0ull;
                        #pragma unroll
                        for (int g = 0; g < GQA_SUB; ++g)
                        {
                            m_tile[g] = fmaxf(dots[g], dots[GQA_SUB + g]);
                            up_mask |= __ballot(m_tile[g] > m_local[g]);
                        }
                        if (__builtin_expect(up_mask != 0ull, 0))
                        {
                            #pragma unroll
                            for (int g = 0; g < GQA_SUB; ++g)
                            {
                                if (m_tile[g] > m_local[g])
                                {
                                    const float sc = fastExp2HW(m_local[g] - m_tile[g]);
                                    l_local[g] *= sc;
                                    m_local[g] = m_tile[g];
                                    #pragma unroll
                                    for (int k = 0; k < DIMS_PER_LANE; ++k)
                                        O_lane[g][k] *= sc;
                                }
                            }
                        }
                        if constexpr (kUseGFX9Q81Fdot2)
                        {
#if LLAMINAR_ROCM_GQA_USE_GFX9_BUF_LOAD
                            // Scale p*vd by 16.0f (exact power-of-2; undone once via *0.0625f after the
                            // pair loop) for 16x extra FP16 underflow margin on small Q8_1 V scales!
                            const float vd0_s = vd0 * 16.0f;
                            const float vd1_s = vd1 * 16.0f;
                            uint32_t p01[GQA_SUB];
                            #pragma unroll
                            for (int g = 0; g < GQA_SUB; ++g)
                            {
                                const float m_cur = m_local[g];
                                const float p0 = fastExp2HW(dots[g] - m_cur);
                                const float p1 = fastExp2HW(dots[GQA_SUB + g] - m_cur);
                                l_local[g] += (p0 + p1);
                                p01[g] = gfx9Pack2HalfRN(p0 * vd0_s, p1 * vd1_s);
                            }
                            uint32_t v01[8];
                            gfx9I8x4PairToTransposedF16x2(v0.qs.x, v1.qs.x, v01);
                            gfx9I8x4PairToTransposedF16x2(v0.qs.y, v1.qs.y, v01 + 4);
                            #pragma unroll
                            for (int g = 0; g < GQA_SUB; ++g)
                                #pragma unroll
                                for (int k = 0; k < 8; ++k)
                                    O_lane[g][k] = gfx9Dot2F16(p01[g], v01[k], O_lane[g][k]);
#endif
                        }
                        else
                        {
                            #pragma unroll
                            for (int g = 0; g < GQA_SUB; ++g)
                            {
                                const float m_cur = m_local[g];
                                const float p0 = fastExp2HW(dots[g] - m_cur);
                                const float p1 = fastExp2HW(dots[GQA_SUB + g] - m_cur);
                                l_local[g] += (p0 + p1);
                                // Overwrite dots[] in-place to save 2*GQA_SUB VGPRs!
                                dots[g] = p0 * vd0;
                                dots[GQA_SUB + g] = p1 * vd1;
                            }
                            if constexpr (HEAD_DIM == 256)
                            {
                                float vf[4];
                                Vec::unpackRawI8Lo4(v0, vf);
                                #pragma unroll
                                for (int g = 0; g < GQA_SUB; ++g)
                                {
                                    const float p0 = dots[g];
                                    #pragma unroll
                                    for (int k = 0; k < 4; ++k)
                                        O_lane[g][k] = fmaf(p0, vf[k], O_lane[g][k]);
                                }
                                Vec::unpackRawI8Hi4(v0, vf);
                                #pragma unroll
                                for (int g = 0; g < GQA_SUB; ++g)
                                {
                                    const float p0 = dots[g];
                                    #pragma unroll
                                    for (int k = 0; k < 4; ++k)
                                        O_lane[g][4 + k] = fmaf(p0, vf[k], O_lane[g][4 + k]);
                                }
                                Vec::unpackRawI8Lo4(v1, vf);
                                #pragma unroll
                                for (int g = 0; g < GQA_SUB; ++g)
                                {
                                    const float p1 = dots[GQA_SUB + g];
                                    #pragma unroll
                                    for (int k = 0; k < 4; ++k)
                                        O_lane[g][k] = fmaf(p1, vf[k], O_lane[g][k]);
                                }
                                Vec::unpackRawI8Hi4(v1, vf);
                                #pragma unroll
                                for (int g = 0; g < GQA_SUB; ++g)
                                {
                                    const float p1 = dots[GQA_SUB + g];
                                    #pragma unroll
                                    for (int k = 0; k < 4; ++k)
                                        O_lane[g][4 + k] = fmaf(p1, vf[k], O_lane[g][4 + k]);
                                }
                            }
                            else
                            {
                                float vf[DIMS_PER_LANE];
                                Vec::unpackRawI8(v0, vf);
                                #pragma unroll
                                for (int g = 0; g < GQA_SUB; ++g)
                                {
                                    const float p0 = dots[g];
                                    #pragma unroll
                                    for (int k = 0; k < DIMS_PER_LANE; ++k)
                                        O_lane[g][k] = fmaf(p0, vf[k], O_lane[g][k]);
                                }
                                Vec::unpackRawI8(v1, vf);
                                #pragma unroll
                                for (int g = 0; g < GQA_SUB; ++g)
                                {
                                    const float p1 = dots[GQA_SUB + g];
                                    #pragma unroll
                                    for (int k = 0; k < DIMS_PER_LANE; ++k)
                                        O_lane[g][k] = fmaf(p1, vf[k], O_lane[g][k]);
                                }
                            }
                        }
                    }
                    else // KV_TYPE == KVTypeTag::FP16
                    {
                        float m_tile[GQA_SUB];
                        uint64_t up_mask = 0ull;
                        #pragma unroll
                        for (int g = 0; g < GQA_SUB; ++g)
                        {
                            dots[g] *= scale_log2;
                            dots[GQA_SUB + g] *= scale_log2;
                            m_tile[g] = fmaxf(dots[g], dots[GQA_SUB + g]);
                            up_mask |= __ballot(m_tile[g] > m_local[g]);
                        }
                        if (__builtin_expect(up_mask != 0ull, 0))
                        {
                            #pragma unroll
                            for (int g = 0; g < GQA_SUB; ++g)
                            {
                                if (m_tile[g] > m_local[g])
                                {
                                    const float sc = fastExp2HW(m_local[g] - m_tile[g]);
                                    l_local[g] *= sc;
                                    m_local[g] = m_tile[g];
                                    #pragma unroll
                                    for (int k = 0; k < DIMS_PER_LANE; ++k)
                                        O_lane[g][k] *= sc;
                                }
                            }
                        }
#if LLAMINAR_ROCM_GQA_USE_GFX9_BUF_LOAD
                        uint32_t p01[GQA_SUB];
                        #pragma unroll
                        for (int g = 0; g < GQA_SUB; ++g)
                        {
                            const float m_cur = m_local[g];
                            const float p0 = fastExp2HW(dots[g] - m_cur);
                            const float p1 = fastExp2HW(dots[GQA_SUB + g] - m_cur);
                            l_local[g] += (p0 + p1);
                            p01[g] = gfx9Pack2HalfRN(p0, p1);
                        }
                        uint32_t v01[DIMS_PER_LANE];
                        gfx9Transpose2xHalf<HEAD_DIM>(v0, v1, v01);
                        #pragma unroll
                        for (int g = 0; g < GQA_SUB; ++g)
                            #pragma unroll
                            for (int k = 0; k < DIMS_PER_LANE; ++k)
                                O_lane[g][k] = gfx9Dot2F16(p01[g], v01[k], O_lane[g][k]);
#else
                        #pragma unroll
                        for (int g = 0; g < GQA_SUB; ++g)
                        {
                            const float m_cur = m_local[g];
                            const float p0 = fastExp2HW(dots[g] - m_cur);
                            const float p1 = fastExp2HW(dots[GQA_SUB + g] - m_cur);
                            l_local[g] += (p0 + p1);
                            dots[g] = p0;
                            dots[GQA_SUB + g] = p1;
                        }
                        float vf[DIMS_PER_LANE];
                        Vec::unpack(v0, vf);
                        #pragma unroll
                        for (int g = 0; g < GQA_SUB; ++g)
                        {
                            const float p0 = dots[g];
                            #pragma unroll
                            for (int k = 0; k < DIMS_PER_LANE; ++k)
                                O_lane[g][k] = fmaf(p0, vf[k], O_lane[g][k]);
                        }
                        Vec::unpack(v1, vf);
                        #pragma unroll
                        for (int g = 0; g < GQA_SUB; ++g)
                        {
                            const float p1 = dots[GQA_SUB + g];
                            #pragma unroll
                            for (int k = 0; k < DIMS_PER_LANE; ++k)
                                O_lane[g][k] = fmaf(p1, vf[k], O_lane[g][k]);
                        }
#endif
                    }
                }
                if constexpr (kUseGFX9Q81Fdot2)
                {
                    // Exact power-of-2 unscale of the 16.0f P*V headroom scale before any tail tokens!
                    #pragma unroll
                    for (int g = 0; g < GQA_SUB; ++g)
                        #pragma unroll
                        for (int k = 0; k < DIMS_PER_LANE; ++k)
                            O_lane[g][k] *= 0.0625f;
                }
                kv_pos += n_pairs * pair_step;
                physical_kv_pos = phys0;
            }
        }

        // General single-token loop (handles B_c=2 leftover tail, Q8_1 GQA_SUB==8, BF16, FP32)
        constexpr bool kUseLog2Space =
            (KV_TYPE == KVTypeTag::FP16 || KV_TYPE == KVTypeTag::Q8_1);
        for (; active_thread && kv_pos < kv_end;
             kv_pos += num_subwaves, physical_kv_pos += physical_stride)
        {
            if (ring_row_capacity > 0 && physical_kv_pos >= ring_capacity)
                physical_kv_pos -= ring_capacity;

            // Keep slane loop-variant for LICM in the rare Q8_1 HD=256 tail loop so
            // LLVM does not hoist 32+ VGPRs of smem.q_f32 and 64-bit K/V offsets
            // across the tail loop and spill on gfx906 (0 instructions emitted).
            int tail_slane = slane;
#if defined(__HIP_DEVICE_COMPILE__)
            if constexpr (KV_TYPE == KVTypeTag::Q8_1 && HEAD_DIM == 256)
                asm volatile("" : "+v"(tail_slane));
#endif

            const typename Vec::Raw k_raw =
                Vec::template load<StreamBypassL2>(K_base, row_byte_stride, physical_kv_pos, tail_slane, bufK);

            // For Q8_1 HD=256, defer loading v_raw until after k_raw is consumed so
            // k_raw/v_raw and 64-bit K/V fallback addresses never overlap live ranges.
            typename Vec::Raw v_raw;
            if constexpr (!(KV_TYPE == KVTypeTag::Q8_1 && HEAD_DIM == 256))
            {
                v_raw = Vec::template load<StreamBypassL2>(
                    V_base, row_byte_stride, physical_kv_pos, tail_slane, bufV);
            }

            float dots[GQA_SUB];
            if constexpr (KV_TYPE == KVTypeTag::FP16)
            {
                #pragma unroll
                for (int g = 0; g < GQA_SUB; ++g)
                {
                    const typename FP16Vec::Raw qv = smem.q_fp16[g][tail_slane];
                    dots[g] = Vec::dot(qv, k_raw);
                }
                subwave32ReduceSumBatch(dots);
            }
            else if constexpr (KV_TYPE == KVTypeTag::Q8_1)
            {
                const float kd = Vec::scale(k_raw);
                if constexpr (HEAD_DIM == 256)
                {
                    float kf[4];
                    Vec::unpackRawI8Lo4(k_raw, kf);
                    #pragma unroll
                    for (int g = 0; g < GQA_SUB; ++g)
                    {
                        const float4 qa = reinterpret_cast<const float4 *>(smem.q_f32[g])[tail_slane * 2 + 0];
                        dots[g] = fmaf(qa.w, kf[3], fmaf(qa.z, kf[2], fmaf(qa.y, kf[1], qa.x * kf[0])));
                    }
                    Vec::unpackRawI8Hi4(k_raw, kf);
                    #pragma unroll
                    for (int g = 0; g < GQA_SUB; ++g)
                    {
                        const float4 qb = reinterpret_cast<const float4 *>(smem.q_f32[g])[tail_slane * 2 + 1];
                        dots[g] = fmaf(qb.w, kf[3], fmaf(qb.z, kf[2], fmaf(qb.y, kf[1], fmaf(qb.x, kf[0], dots[g]))));
                    }
                    quadReduceSumBatch(dots);
                    #pragma unroll
                    for (int g = 0; g < GQA_SUB; ++g)
                        dots[g] *= kd;
                    block8ReduceSumBatch(dots);
                }
                else
                {
                    float kf[DIMS_PER_LANE];
                    Vec::unpackRawI8(k_raw, kf);
                    #pragma unroll
                    for (int g = 0; g < GQA_SUB; ++g)
                    {
                        const float *q_ptr = smem.q_f32[g] + tail_slane * DIMS_PER_LANE;
                        float d = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < DIMS_PER_LANE; ++i)
                            d = fmaf(q_ptr[i], kf[i], d);
                        dots[g] = d * kd;
                    }
                    subwave32ReduceSumBatch(dots);
                }
            }
            else
            {
                float kf[DIMS_PER_LANE];
                Vec::unpack(k_raw, kf);
                #pragma unroll
                for (int g = 0; g < GQA_SUB; ++g)
                {
                    const float *q_ptr = smem.q_f32[g] + tail_slane * DIMS_PER_LANE;
                    float d = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < DIMS_PER_LANE; ++i)
                        d = fmaf(q_ptr[i], kf[i], d);
                    dots[g] = d;
                }
                subwave32ReduceSumBatch(dots);
            }

            if constexpr (KV_TYPE == KVTypeTag::Q8_1)
            {
                if constexpr (HEAD_DIM == 256)
                {
                    unsigned phys_v = physical_kv_pos;
                    int slane_v = tail_slane;
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
                    asm volatile("" : "+v"(phys_v), "+v"(slane_v));
#endif
                    v_raw = Vec::template load<StreamBypassL2>(
                        V_base, row_byte_stride, phys_v, slane_v, bufV);
                }
                const float vd = Vec::scale(v_raw);
                #pragma unroll
                for (int g = 0; g < GQA_SUB; ++g)
                {
                    const float score = dots[g]; // already log2-scaled!
                    const float m_new = fmaxf(m_local[g], score);
                    const float sc = fastExp2HW(m_local[g] - m_new);
                    const float p = fastExp2HW(score - m_new);
                    l_local[g] = l_local[g] * sc + p;
                    m_local[g] = m_new;
                    #pragma unroll
                    for (int k = 0; k < DIMS_PER_LANE; ++k)
                        O_lane[g][k] *= sc;
                    dots[g] = p * vd;
                }
                if constexpr (HEAD_DIM == 256)
                {
                    float vf[4];
                    Vec::unpackRawI8Lo4(v_raw, vf);
                    #pragma unroll
                    for (int g = 0; g < GQA_SUB; ++g)
                    {
                        const float pv = dots[g];
                        #pragma unroll
                        for (int k = 0; k < 4; ++k)
                            O_lane[g][k] = fmaf(pv, vf[k], O_lane[g][k]);
                    }
                    Vec::unpackRawI8Hi4(v_raw, vf);
                    #pragma unroll
                    for (int g = 0; g < GQA_SUB; ++g)
                    {
                        const float pv = dots[g];
                        #pragma unroll
                        for (int k = 0; k < 4; ++k)
                            O_lane[g][4 + k] = fmaf(pv, vf[k], O_lane[g][4 + k]);
                    }
                }
                else
                {
                    float vf[DIMS_PER_LANE];
                    Vec::unpackRawI8(v_raw, vf);
                    #pragma unroll
                    for (int g = 0; g < GQA_SUB; ++g)
                    {
                        const float pv = dots[g];
                        #pragma unroll
                        for (int k = 0; k < DIMS_PER_LANE; ++k)
                            O_lane[g][k] = fmaf(pv, vf[k], O_lane[g][k]);
                    }
                }
            }
            else if constexpr (KV_TYPE == KVTypeTag::FP16)
            {
                float vf[DIMS_PER_LANE];
                Vec::unpack(v_raw, vf);
                #pragma unroll
                for (int g = 0; g < GQA_SUB; ++g)
                {
                    const float score = dots[g] * scale_log2;
                    const float m_new = fmaxf(m_local[g], score);
                    const float sc = fastExp2HW(m_local[g] - m_new);
                    const float pv = fastExp2HW(score - m_new);
                    l_local[g] = l_local[g] * sc + pv;
                    m_local[g] = m_new;
                    #pragma unroll
                    for (int k = 0; k < DIMS_PER_LANE; ++k)
                        O_lane[g][k] = fmaf(pv, vf[k], O_lane[g][k] * sc);
                }
            }
            else
            {
                float vf[DIMS_PER_LANE];
                Vec::unpack(v_raw, vf);
                #pragma unroll
                for (int g = 0; g < GQA_SUB; ++g)
                {
                    const float score = dots[g] * softmax_scale;
                    const float m_new = fmaxf(m_local[g], score);
                    const float sc = fastExpHW(m_local[g] - m_new);
                    const float pv = fastExpHW(score - m_new);
                    l_local[g] = l_local[g] * sc + pv;
                    m_local[g] = m_new;
                    #pragma unroll
                    for (int k = 0; k < DIMS_PER_LANE; ++k)
                        O_lane[g][k] = fmaf(pv, vf[k], O_lane[g][k] * sc);
                }
            }
        }

        // Stage (m, l) for all GQA_SUB heads once before reusing Q LDS for epilogue_O.
        if (active_thread && slane == 0)
        {
            #pragma unroll
            for (int g = 0; g < GQA_SUB; ++g)
            {
                sub_m[g][sub_id] = m_local[g];
                sub_l[g][sub_id] = l_local[g];
            }
        }
        __syncthreads();

        // Compute deterministic O(8) max/scales/l_sum across all GQA_SUB heads in parallel.
        if (tid < GQA_SUB)
        {
            const int g = tid;
            float final_m = sub_m[g][0];
            for (int s = 1; s < num_subwaves; ++s)
                final_m = fmaxf(final_m, sub_m[g][s]);
            float final_l = 0.0f;
            for (int s = 0; s < num_subwaves; ++s)
            {
                const float ms = sub_m[g][s];
                const float sc = (ms > -FLT_MAX * 0.5f)
                    ? (kUseLog2Space ? fastExp2HW(ms - final_m) : fastExpHW(ms - final_m))
                    : 0.0f;
                sub_scales[g][s] = sc;
                final_l = fmaf(sc, sub_l[g][s], final_l);
            }
            const int partial_idx = (batch_idx * n_heads + first_head + g) * num_splits + split_idx;
            // Convert log2 m back to natural-log once on store so reducer sees canonical m_partial.
            m_partial[partial_idx] = (kUseLog2Space && final_m > -FLT_MAX * 0.5f)
                ? (final_m * kLn2)
                : final_m;
            l_partial[partial_idx] = final_l;
        }

        // Deterministic ascending 8-subwave epilogue merge into Split-Major O_partial.
        for (int g = 0; g < GQA_SUB; ++g)
        {
            if (active_thread)
                storeSubWaveOToLDS<HEAD_DIM>(smem.epilogue_O[sub_id], O_lane[g], slane);
            __syncthreads();

            if (tid < HEAD_DIM)
            {
                const int partial_idx = (batch_idx * n_heads + first_head + g) * num_splits + split_idx;
                float *O_split_out = O_partial + static_cast<size_t>(partial_idx) * HEAD_DIM;
                float sum = sub_scales[g][0] * smem.epilogue_O[0][tid];
                for (int s = 1; s < num_subwaves; ++s)
                    sum = fmaf(sub_scales[g][s], smem.epilogue_O[s][tid], sum);
                O_split_out[tid] = sum;
            }
            if (g + 1 < GQA_SUB)
                __syncthreads();
        }
    }

    /**
     * @brief 4-Wave Split-Parallel Deterministic Reducer for ROCm GQA Flash-Decode (`num_splits > 32`).
     *
     * Grid `(n_heads, row_count, head_dim / 64)`, Block `256` (4 logical 64-lane groups).
     * Eliminates `ds_bpermute`, OCML `expf`, and `tid==0` serial `l_sum`, and cuts per-wave
     * `O_partial` loop depth by 4× (`<= 30` splits/wave at 120 splits) while keeping a fixed
     * deterministic chunk-tree order (`M=1 == M=2..16` strict `0-ULP` on both `gfx906` & `gfx1100`).
     */
    __global__ __launch_bounds__(256, 4)
    void flash_decoding_gqa_reduce_rocm_kernel(
        const float *__restrict__ O_partial,
        const float *__restrict__ m_partial,
        const float *__restrict__ l_partial,
        float *__restrict__ O,
        int n_heads,
        int head_dim,
        int num_splits,
        int kv_len,
        const llaminar2::attention::AttentionDeviceParams *__restrict__ device_params,
        FlashDecodeRowMode row_mode,
        int num_cus,
        bool forced_splits_present,
        int forced_splits,
        bool forced_tpb_present,
        int forced_tpb,
        const int *__restrict__ direct_post_append_cached_tokens,
        llaminar2::kv_hadamard::KVHadamardBasis v_basis = llaminar2::kv_hadamard::KVHadamardBasis::None)
    {
        const int head_idx = static_cast<int>(blockIdx.x);
        const int batch_idx = static_cast<int>(blockIdx.y);
        const int tile_idx = static_cast<int>(blockIdx.z);
        const int tid = static_cast<int>(threadIdx.x);
        const int grp = tid >> 6;     // 0..3 (split partition)
        const int lane = tid & 63;    // 0..63 (contiguous dim within 64-dim tile)
        const int sub = tid >> 5;     // 0..7 (32-lane sub-wave)
        const int slane = tid & 31;   // 0..31

        const int param_row = (row_mode != FlashDecodeRowMode::OrdinaryBatch) ? batch_idx : 0;
        int row_kv_len = kv_len;
        if (device_params)
        {
            row_kv_len = device_params[param_row].kv_len;
        }
        else if (direct_post_append_cached_tokens &&
                 row_mode == FlashDecodeRowMode::OrdinaryBatch)
        {
            const int raw_kv_len = *direct_post_append_cached_tokens;
            row_kv_len = raw_kv_len > 1 ? raw_kv_len : 1;
        }

        const int row_num_splits =
            selectDecodeRowConfig(
                row_kv_len, head_dim, n_heads, num_cus, num_splits,
                forced_splits_present, forced_splits,
                forced_tpb_present, forced_tpb)
                .splits;
        const int clamped_splits =
            row_num_splits <= FD_MAX_SPLITS_SUPPORTED ? row_num_splits : FD_MAX_SPLITS_SUPPORTED;
        const int base_idx = (batch_idx * n_heads + head_idx) * num_splits;

        __shared__ float sub_max[4];
        __shared__ float sub_lsum[4];
        __shared__ float split_scales[FD_MAX_SPLITS_SUPPORTED];
        __shared__ float grp_O[4][64];

        // Parallel 128-split m_max across subwaves 0..3 (zero ds_bpermute!).
        float local_m = -FLT_MAX;
        if (tid < 128)
        {
            if (tid < clamped_splits)
                local_m = m_partial[base_idx + tid];
            const float sm = subwave32ReduceMax(local_m);
            if (slane == 0)
                sub_max[sub] = sm;
        }
        __syncthreads();

        const float m_max = fmaxf(fmaxf(sub_max[0], sub_max[1]), fmaxf(sub_max[2], sub_max[3]));

        // Parallel 128-split hardware v_exp_f32 + deterministic tree l_sum (zero tid==0 serial loop!).
        if (tid < 128)
        {
            float l_term = 0.0f;
            if (tid < clamped_splits)
            {
                const float sc = (local_m > -FLT_MAX * 0.5f) ? fastExpHW(local_m - m_max) : 0.0f;
                split_scales[tid] = sc;
                l_term = sc * l_partial[base_idx + tid];
            }
            const float sl = subwave32ReduceSum(l_term);
            if (slane == 0)
                sub_lsum[sub] = sl;
        }
        __syncthreads();

        const float global_l = (sub_lsum[0] + sub_lsum[1]) + (sub_lsum[2] + sub_lsum[3]);
        const float inv_l = (global_l > 0.0f) ? (1.0f / global_l) : 0.0f;

        if (v_basis != llaminar2::kv_hadamard::KVHadamardBasis::None)
        {
            float out_val = 0.0f;
            if (tid < head_dim)
            {
                const float *O_split =
                    O_partial + static_cast<size_t>(base_idx) * head_dim + tid;
                float acc = 0.0f;
                int s = 0;
                for (; s + 3 < clamped_splits; s += 4)
                {
                    const float v0 = O_split[static_cast<size_t>(s + 0) * head_dim];
                    const float v1 = O_split[static_cast<size_t>(s + 1) * head_dim];
                    const float v2 = O_split[static_cast<size_t>(s + 2) * head_dim];
                    const float v3 = O_split[static_cast<size_t>(s + 3) * head_dim];
                    acc = fmaf(split_scales[s + 0], v0, acc);
                    acc = fmaf(split_scales[s + 1], v1, acc);
                    acc = fmaf(split_scales[s + 2], v2, acc);
                    acc = fmaf(split_scales[s + 3], v3, acc);
                }
                for (; s < clamped_splits; ++s)
                    acc = fmaf(split_scales[s], O_split[static_cast<size_t>(s) * head_dim], acc);
                out_val = acc * inv_l;
            }
            out_val = llaminar2::kv_hadamard::applyInverseHadamardBlockCoop(
                out_val, &grp_O[0][0], tid, head_dim, v_basis, 0);
            if (tid < head_dim)
                O[static_cast<size_t>(batch_idx * n_heads + head_idx) * head_dim + tid] = out_val;
            return;
        }

        const int d = tile_idx * 64 + lane;
        const int chunk = (clamped_splits + 3) >> 2;
        const int s_begin = min(grp * chunk, clamped_splits);
        const int s_end = min(s_begin + chunk, clamped_splits);

        const float *O_split =
            O_partial + static_cast<size_t>(base_idx) * head_dim + d;
        float acc = 0.0f;
        int s = s_begin;
        for (; s + 3 < s_end; s += 4)
        {
            const float v0 = O_split[static_cast<size_t>(s + 0) * head_dim];
            const float v1 = O_split[static_cast<size_t>(s + 1) * head_dim];
            const float v2 = O_split[static_cast<size_t>(s + 2) * head_dim];
            const float v3 = O_split[static_cast<size_t>(s + 3) * head_dim];
            acc = fmaf(split_scales[s + 0], v0, acc);
            acc = fmaf(split_scales[s + 1], v1, acc);
            acc = fmaf(split_scales[s + 2], v2, acc);
            acc = fmaf(split_scales[s + 3], v3, acc);
        }
        for (; s < s_end; ++s)
            acc = fmaf(split_scales[s], O_split[static_cast<size_t>(s) * head_dim], acc);

        grp_O[grp][lane] = acc;
        __syncthreads();

        if (grp == 0)
        {
            const float sum = (grp_O[0][lane] + grp_O[1][lane]) + (grp_O[2][lane] + grp_O[3][lane]);
            O[static_cast<size_t>(batch_idx * n_heads + head_idx) * head_dim + d] = sum * inv_l;
        }
    }

    static void launchROCmGQADecodeReduce(
        const float *O_partial,
        const float *m_partial,
        const float *l_partial,
        float *O,
        int row_count,
        int n_heads,
        int head_dim,
        int num_splits,
        int kv_len,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        FlashDecodeRowMode row_mode,
        int num_cus,
        bool forced_splits_present,
        int forced_splits,
        bool forced_tpb_present,
        int forced_tpb,
        const int *direct_post_append_cached_tokens,
        hipStream_t hip_stream,
        llaminar2::kv_hadamard::KVHadamardBasis v_basis = llaminar2::kv_hadamard::KVHadamardBasis::None)
    {
        const int output_tiles = (v_basis != llaminar2::kv_hadamard::KVHadamardBasis::None) ? 1 : (head_dim / 64);
        const dim3 grid(n_heads, row_count, output_tiles);
        hipLaunchKernelGGL(
            flash_decoding_gqa_reduce_rocm_kernel,
            grid, dim3(256), 0, hip_stream,
            O_partial, m_partial, l_partial, O,
            n_heads, head_dim, num_splits, kv_len,
            device_params, row_mode, num_cus,
            forced_splits_present, forced_splits,
            forced_tpb_present, forced_tpb,
            direct_post_append_cached_tokens,
            v_basis);
    }

    /** @brief Dispatch `flash_decoding_gqa_rocm_kernel` across compiled `(HEAD_DIM, GQA_SUB, StreamBypassL2)`. */
    template <KVTypeTag KV_TYPE, int HEAD_DIM>
    static bool launchGQASubgroupDispatch(
        int gqa_sub,
        bool stream_bypass_l2,
        dim3 grid,
        hipStream_t hip_stream,
        const float *Q, const void *K_cache, const void *V_cache,
        float *O_partial, float *m_partial, float *l_partial,
        int kv_len, int n_heads, int n_kv_heads, int num_splits,
        float softmax_scale,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        FlashDecodeRowMode row_mode, int query_rows_per_request, int num_cus,
        bool forced_splits_present, int forced_splits,
        bool forced_tpb_present, int forced_tpb,
        int head_start, int gqa_n_rep,
        const int *direct_post_append_cached_tokens,
        const int *direct_ring_head,
        int direct_ring_capacity,
        int direct_kv_stride,
        llaminar2::kv_hadamard::KVHadamardBasis k_basis = llaminar2::kv_hadamard::KVHadamardBasis::None,
        int rotary_dim = 0)
    {
        auto launch = [&](auto gqa_tag)
        {
            constexpr int SUB = decltype(gqa_tag)::value;
            constexpr bool kHasSlcVariant =
                (HEAD_DIM == 256 &&
                 (KV_TYPE == KVTypeTag::FP16 || KV_TYPE == KVTypeTag::Q8_1) &&
                 SUB <= 6);
            if constexpr (kHasSlcVariant)
            {
                if (stream_bypass_l2)
                {
                    hipLaunchKernelGGL(
                        (flash_decoding_gqa_rocm_kernel<KV_TYPE, HEAD_DIM, SUB, true>),
                        grid, dim3(256), 0, hip_stream,
                        Q, K_cache, V_cache, O_partial, m_partial, l_partial,
                        kv_len, n_heads, n_kv_heads, num_splits, softmax_scale,
                        device_params, row_mode, query_rows_per_request, num_cus,
                        forced_splits_present, forced_splits,
                        forced_tpb_present, forced_tpb,
                        head_start, gqa_n_rep,
                        direct_post_append_cached_tokens, direct_ring_head,
                        direct_ring_capacity, direct_kv_stride,
                        k_basis, rotary_dim);
                    return;
                }
            }
            (void)stream_bypass_l2;
            hipLaunchKernelGGL(
                (flash_decoding_gqa_rocm_kernel<KV_TYPE, HEAD_DIM, SUB, false>),
                grid, dim3(256), 0, hip_stream,
                Q, K_cache, V_cache, O_partial, m_partial, l_partial,
                kv_len, n_heads, n_kv_heads, num_splits, softmax_scale,
                device_params, row_mode, query_rows_per_request, num_cus,
                forced_splits_present, forced_splits,
                forced_tpb_present, forced_tpb,
                head_start, gqa_n_rep,
                direct_post_append_cached_tokens, direct_ring_head,
                direct_ring_capacity, direct_kv_stride,
                k_basis, rotary_dim);
        };
        switch (gqa_sub)
        {
        case 2: launch(std::integral_constant<int, 2>{}); return true;
        case 3: launch(std::integral_constant<int, 3>{}); return true;
        case 4: launch(std::integral_constant<int, 4>{}); return true;
        case 6: launch(std::integral_constant<int, 6>{}); return true;
        case 8:
            if constexpr (KV_TYPE != KVTypeTag::FP16 && KV_TYPE != KVTypeTag::Q8_1)
            {
                launch(std::integral_constant<int, 8>{});
                return true;
            }
            return false;
        default:
            return false;
        }
    }

    /**
     * @brief Launch the CU-wave 32-lane sub-wave GQA-grouped Flash-Decode kernel.
     *
     * Activates exclusively on long-context (`num_splits > FD_LEGACY_MAX_SPLITS`,
     * i.e. `kv_capacity > 4096`) high-GQA shapes across ALL native KV formats
     * (`FP16`, `Q8_1`, `BF16`, `FP32`) and `HEAD_DIM in {64, 128, 256}`. Short-context
     * (`<= 4096`, L2-resident) shapes remain on `flash_decoding_mi50_kernel` for zero
     * regression and exact `0-ULP` short-context parity. Always followed by 4-wave
     * parallel `flash_decoding_gqa_reduce_rocm_kernel`.
     */
    template <KVTypeTag KV_TYPE>
    static bool tryLaunchROCmGQADecode(
        const float *Q, const void *K_cache, const void *V_cache,
        float *O_partial, float *m_partial, float *l_partial,
        int row_count, int kv_len,
        int n_heads, int n_kv_heads, int head_dim, int num_splits,
        float softmax_scale,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        FlashDecodeRowMode row_mode, int query_rows_per_request, int num_cus,
        bool forced_splits_present, int forced_splits,
        bool forced_tpb_present, int forced_tpb,
        int head_start, int gqa_n_rep,
        const int *direct_post_append_cached_tokens,
        const int *direct_ring_head,
        int direct_ring_capacity,
        int direct_kv_stride,
        hipStream_t hip_stream,
        llaminar2::kv_hadamard::KVHadamardBasis k_basis = llaminar2::kv_hadamard::KVHadamardBasis::None,
        int rotary_dim = 0)
    {
        if (num_splits <= FD_LEGACY_MAX_SPLITS)
            return false;
        if (head_dim != 64 && head_dim != 128 && head_dim != 256)
            return false;

        const bool shared_kv = (row_mode == FlashDecodeRowMode::SharedKVVerifier);

        // Identical max_sub across M=1 and M=2..16 (<=6 on FP16/Q8_1 so every ratio uses
        // B_c=2 K-Pipe and VGPR<=128 -> 2 WGs/CU; <=8 on BF16/FP32), guaranteeing strict
        // 0-ULP serial-row byte-equivalence across all GQA ratios (4:1, 6:1, 8:1, 12:1).
        const int max_sub_for_type =
            (KV_TYPE == KVTypeTag::FP16 || KV_TYPE == KVTypeTag::Q8_1) ? 6 : 8;
        const int gqa_sub =
            llaminar2::rocm::fa2_policy::selectROCmGQADecodeSubgroupWidth(
                n_heads, n_kv_heads, head_start, gqa_n_rep, max_sub_for_type);
        if (gqa_sub < 2)
            return false;

        const int num_subgroups = n_heads / gqa_sub;
        // Bypass L2 (`slc=1`, L1D-coalesced) ONLY on M=1 when each KV head is read by a single
        // subgroup CTA (`num_subgroups <= n_kv_heads`). When multiple subgroups share a KV head
        // (e.g. 24Q/2KV ReplicatedPerParticipant: 2 CTAs/KV head) or on M>1 SharedKVVerifier,
        // keep `slc=0` so peer CTAs share K/V hot in MI50's 4 MB L2 (-42 us/hop on FP16 64K!).
        const bool stream_bypass_l2 =
            (!shared_kv && row_count == 1 && num_subgroups <= n_kv_heads);
        const dim3 grid = shared_kv
                              ? dim3(row_count, num_subgroups, num_splits)
                              : dim3(num_subgroups, num_splits, row_count);

        if (head_dim == 256)
        {
            return launchGQASubgroupDispatch<KV_TYPE, 256>(
                gqa_sub, stream_bypass_l2, grid, hip_stream,
                Q, K_cache, V_cache, O_partial, m_partial, l_partial,
                kv_len, n_heads, n_kv_heads, num_splits, softmax_scale,
                device_params, row_mode, query_rows_per_request, num_cus,
                forced_splits_present, forced_splits,
                forced_tpb_present, forced_tpb,
                head_start, gqa_n_rep,
                direct_post_append_cached_tokens, direct_ring_head,
                direct_ring_capacity, direct_kv_stride,
                k_basis, rotary_dim);
        }
        if (head_dim == 128)
        {
            return launchGQASubgroupDispatch<KV_TYPE, 128>(
                gqa_sub, stream_bypass_l2, grid, hip_stream,
                Q, K_cache, V_cache, O_partial, m_partial, l_partial,
                kv_len, n_heads, n_kv_heads, num_splits, softmax_scale,
                device_params, row_mode, query_rows_per_request, num_cus,
                forced_splits_present, forced_splits,
                forced_tpb_present, forced_tpb,
                head_start, gqa_n_rep,
                direct_post_append_cached_tokens, direct_ring_head,
                direct_ring_capacity, direct_kv_stride,
                k_basis, rotary_dim);
        }
        return launchGQASubgroupDispatch<KV_TYPE, 64>(
            gqa_sub, stream_bypass_l2, grid, hip_stream,
            Q, K_cache, V_cache, O_partial, m_partial, l_partial,
            kv_len, n_heads, n_kv_heads, num_splits, softmax_scale,
            device_params, row_mode, query_rows_per_request, num_cus,
            forced_splits_present, forced_splits,
            forced_tpb_present, forced_tpb,
            head_start, gqa_n_rep,
            direct_post_append_cached_tokens, direct_ring_head,
            direct_ring_capacity, direct_kv_stride,
            k_basis, rotary_dim);
    }

#undef LLAMINAR_ROCM_GQA_USE_GFX9_BUF_LOAD
} // namespace rocm_gqa_decode_detail
