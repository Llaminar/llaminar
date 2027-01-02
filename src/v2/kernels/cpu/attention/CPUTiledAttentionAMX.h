/**
 * @file CPUTiledAttentionAMX.h
 * @brief Portable declarations for Intel AMX (BF16 & INT8 TMUL) tiled attention & indexer kernels.
 *
 * Zero AMX or x86-only SIMD intrinsics appear in this header — all AMX tile code lives
 * exclusively in `CPUTiledAttentionAMX.cpp` guarded by `#if LLAMINAR_COMPILED_WITH_AMX`.
 *
 * Interoperates seamlessly with `AMXWorkerRegionGuard` in
 * `CPUNativeQuantisedCodebookPanelsAMX.h` so single-OpenMP-team megakernels can run AMX
 * linear projections AND AMX attention inside ONE OpenMP parallel region with zero extra
 * forks and deferred `_tile_release()`.
 */
#pragma once

#include "CPUTiledAttentionConfig.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedCodebookPanelsAMX.h"
#include "utils/CPUFeatures.h"

#include <cstddef>
#include <cstdint>

namespace llaminar2::cpu::tiled_attention::amx
{
    /** @brief True when AMX-BF16 is compiled in, enabled, and OS-ready. */
    [[nodiscard]] inline bool availableBF16(ISALevel isa) noexcept
    {
        return llaminar2::cpu::native_quantised::codebook_panels_amx::canUseAMXBF16(isa);
    }

    /** @brief True when AMX-INT8 is compiled in, enabled, and OS-ready. */
    [[nodiscard]] inline bool availableINT8(ISALevel isa) noexcept
    {
        return llaminar2::cpu::native_quantised::codebook_panels_amx::canUseAMXInt8(isa);
    }

    /**
     * @brief Pack `rows` FP32 vectors (`[rows, dim]` accessed via `row_ptrs[r]`) scaled by `scale`
     *        into AMX tile-contiguous BF16 A-layout: `[m_tiles][k_tiles][16][32]` (`stride = 64 B`).
     * @param row_ptrs Array of `rows` FP32 pointers (each length `dim`, multiple of 32).
     * @param rows Live query rows (`rows >= 1`). Tail rows up to `ceil(rows/16)*16` are zero-padded.
     * @param dim Head dimension (positive multiple of 32).
     * @param scale Scalar multiplier applied before RNE BF16 conversion (e.g., `1/sqrt(d)` or `1.0f`).
     * @param dst_a Output buffer of size `((rows + 15) / 16) * (dim / 32) * 512` uint16_t elements.
     */
    void packQueryRowsToBF16TilesAMX(
        const float *const *row_ptrs,
        int rows,
        int dim,
        float scale,
        std::uint16_t *dst_a) noexcept;

    /**
     * @brief Pack `rows` FP32 vectors into 2-term compensated BF16 (`Q_hi + Q_lo`) AMX A-tiles.
     *        Provides ~15-bit mantissa accuracy (~1e-5 relative error) when paired with BF16 K.
     */
    void packQueryRowsToBF16CompensatedTilesAMX(
        const float *const *row_ptrs,
        int rows,
        int dim,
        float scale,
        std::uint16_t *dst_a_hi,
        std::uint16_t *dst_a_lo) noexcept;

    /**
     * @brief Pack `n_keys` FP32 key rows (`row_ptrs[0..n_keys)`, each length `dim`) into AMX BF16
     *        VNNI-2 B-tiles: `[n_tiles][k_tiles][16][32]` (`stride = 64 B`), zero-padded to 16 keys.
     */
    void packFP32KeysToBF16VNNI2AMX(
        const float *const *row_ptrs,
        int n_keys,
        int dim,
        std::uint16_t *dst_b) noexcept;

    /**
     * @brief Pack `n_keys` contiguous BF16 key rows (`src[k * src_stride + 0..dim)`) into AMX BF16
     *        VNNI-2 B-tiles: `[n_tiles][k_tiles][16][32]` (`stride = 64 B`), zero-padded to 16 keys.
     */
    void packBF16KeysToVNNI2AMX(
        const std::uint16_t *src,
        int n_keys,
        int dim,
        std::size_t src_stride,
        std::uint16_t *dst_b) noexcept;

    /**
     * @brief Pack `n_keys` FP32 value rows (`row_ptrs[0..n_keys)`, each length `dim`) into AMX BF16
     *        VNNI-2 B-tiles for `O = P * V`: `[d_tiles][bk_tiles][16][32]` (`stride = 64 B`),
     *        where `d_tiles = dim / 16` and `bk_tiles = (n_keys + 31) / 32`.
     */
    void packFP32ValuesToBF16VNNI2AMX(
        const float *const *row_ptrs,
        int n_keys,
        int dim,
        std::uint16_t *dst_b) noexcept;

    /**
     * @brief Pack `n_keys` contiguous BF16 value rows (`src[k * src_stride + 0..dim)`) into AMX BF16
     *        VNNI-2 B-tiles for `O = P * V`: `[d_tiles][bk_tiles][16][32]` (`stride = 64 B`).
     */
    void packBF16ValuesToVNNI2AMX(
        const std::uint16_t *src,
        int n_keys,
        int dim,
        std::size_t src_stride,
        std::uint16_t *dst_b) noexcept;

    /**
     * @brief Dual-tile (`32x32` C-accumulator) AMX BF16 GEMM:
     *        `C[0..M, 0..N] = (accumulate ? C : 0) + A_tiles[M, K] * B_vnni2[K, N]`.
     * @param A_tiles Packed A-tiles `[ceil(M/16)][K/32][16][32]` BF16.
     * @param B_vnni2 Packed B-tiles `[ceil(N/16)][K/32][16][32]` BF16 VNNI-2.
     * @param M Logical rows (`>= 1`).
     * @param N Logical columns (`>= 1`).
     * @param K Reduction dimension (positive multiple of 32).
     * @param C Output FP32 matrix `[M, ldc]`.
     * @param ldc Row stride of `C` in floats (`>= N`).
     * @param accumulate If true, loads existing `C` before accumulating; if false, zeroes accumulators.
     */
    void gemmBF16AMX(
        const std::uint16_t *A_tiles,
        const std::uint16_t *B_vnni2,
        int M,
        int N,
        int K,
        float *C,
        int ldc,
        bool accumulate) noexcept;

    /**
     * @brief Online softmax update + fused BF16 A-tile packing of `P` for AMX `O = P * V`.
     *
     * For each row `r in [0, M)`:
     *   - Applies optional causal limit (`key_pos > max_key_pos[r]` -> `-inf`) and optional
     *     per-row additive mask if provided.
     *   - Updates `row_max[r]`, `row_sum[r]`, rescales `O[r, 0..D)` by `exp(m_old - m_new)`.
     *   - Evaluates vectorized `p = exp(S[r, k] - m_new)` in AVX-512 FP32, accumulates `row_sum[r]`,
     *     and packs `p` into AMX A-tiles `P_tiles[ceil(M/16)][ceil(BK/32)][16][32]` BF16.
     *
     * @param S Score block `[M, lds]` FP32 (may be modified in-place).
     * @param lds Stride of `S` in floats (`>= BK`).
     * @param M Logical stacked query rows.
     * @param BK Live keys in this tile (`1..128`).
     * @param key_base_pos Logical position of key `k = 0` (used only when `row_max_key_pos != nullptr`).
     * @param row_max_key_pos Optional `[M]` inclusive max visible key position per row (causal mask).
     * @param row_min_key_pos Optional `[M]` inclusive min visible key position per row (sliding window).
     * @param row_max In/out `[M]` running softmax max (initialized to `-inf` or sink logit).
     * @param row_sum In/out `[M]` running softmax denominator (initialized to `0.0f` or `1.0f` for sink).
     * @param O In/out `[M, ldo]` running unnormalized FP32 output accumulator.
     * @param ldo Stride of `O` in floats (`>= dim`).
     * @param dim Head dimension (multiple of 16).
     * @param P_tiles Output `[ceil(M/16)][ceil(BK/32)][16][32]` BF16 packed probability tiles.
     */
    void onlineSoftmaxAndPackPAMX(
        float *S,
        int lds,
        int M,
        int BK,
        int key_base_pos,
        const int *row_max_key_pos,
        const int *row_min_key_pos,
        float *row_max,
        float *row_sum,
        float *O,
        int ldo,
        int dim,
        std::uint16_t *P_tiles) noexcept;

    /**
     * @brief L1d-fused AMX attention step over ONE packed `(K_b, V_b)` tile (`BK <= 128`):
     *        processes `M` stacked query rows in 32-row L1d-resident sub-strips so `S_sub` (16 KiB)
     *        and `P_sub` (8 KiB) stay 100% L1d-hot between QK, online softmax, and PV while
     *        amortizing `K_b`/`V_b` across all `M` rows with ZERO heap scratch.
     * @param Q_a_hi Packed primary BF16 A-tiles `[ceil(M/16)][D_qk/32][16][32]`.
     * @param Q_a_lo Optional secondary compensated BF16 A-tiles (pass `nullptr` for 1-term Hopper mode).
     * @param K_b Packed BF16 VNNI-2 keys `[ceil(BK/16)][D_qk/32][16][32]`.
     * @param V_b Packed BF16 VNNI-2 values `[D_v/16][ceil(BK/32)][16][32]`.
     */
    void fusedAttentionKVTileAMX(
        const std::uint16_t *Q_a_hi,
        const std::uint16_t *Q_a_lo,
        const std::uint16_t *K_b,
        const std::uint16_t *V_b,
        int M,
        int BK,
        int D_qk,
        int D_v,
        int key_base_pos,
        const int *row_max_key_pos,
        const int *row_min_key_pos,
        float *row_max,
        float *row_sum,
        float *O,
        int ldo) noexcept;

    /**
     * @brief Exact 0-ULP AMX-INT8 `_tile_dpbssd` GEMM for `K = 32` INT8 blocks (`DSv4` MXFP4 indexer):
     *        `C_i32[0..M, 0..N] = A_i8[M, 32] * B_vnni4[32, N]`.
     * @param A_i8 Packed `[ceil(M/16)][16][32]` signed int8 (stride 32 B per row inside each tile).
     * @param B_vnni4 Packed `[ceil(N/16)][8][64]` signed int8 VNNI-4 (stride 64 B).
     * @param M Logical rows (`>= 1`).
     * @param N Logical columns (`>= 1`).
     * @param C_i32 Output INT32 matrix `[M, ldc]`.
     * @param ldc Stride of `C_i32` in int32_t (`>= N`).
     */
    void gemmINT8Block32AMX(
        const std::int8_t *A_i8,
        const std::int8_t *B_vnni4,
        int M,
        int N,
        std::int32_t *C_i32,
        int ldc) noexcept;

    /**
     * @brief Exact 0-ULP AMX-INT8 `_tile_dpbssd` GEMM for `K = 64 * k_tiles` INT8 (`QFN` 2-Slice Q8 screener):
     *        `C_i32[0..M, 0..N] = A_i8[M, K] * B_vnni4[K, N]`.
     * @param A_i8 Packed `[ceil(M/16)][K/64][16][64]` signed int8.
     * @param B_vnni4 Packed `[ceil(N/16)][K/64][16][64]` signed int8 VNNI-4.
     * @param M Logical rows (`>= 1`).
     * @param N Logical columns (`>= 1`).
     * @param K Reduction dimension (positive multiple of 64, e.g., 128).
     * @param C_i32 Output INT32 matrix `[M, ldc]`.
     * @param ldc Stride of `C_i32` in int32_t (`>= N`).
     */
    void gemmINT8Block64AMX(
        const std::int8_t *A_i8,
        const std::int8_t *B_vnni4,
        int M,
        int N,
        int K,
        std::int32_t *C_i32,
        int ldc) noexcept;

    /**
     * @brief Pack `n_keys` signed int8 key blocks (`src[k * src_stride + 0..32)`) into
     *        AMX VNNI-4 B-tiles `[ceil(n_keys/16)][8][64]` for `gemmINT8Block32AMX`.
     */
    void packINT8KeysBlock32ToVNNI4AMX(
        const std::int8_t *src,
        int n_keys,
        std::size_t src_stride,
        std::int8_t *dst_b) noexcept;

    /**
     * @brief Pack `n_keys` signed int8 keys (`src[k * src_stride + 0..K)`, K multiple of 64) into
     *        AMX VNNI-4 B-tiles `[ceil(n_keys/16)][K/64][16][64]` for `gemmINT8Block64AMX`.
     */
    void packINT8KeysBlock64ToVNNI4AMX(
        const std::int8_t *src,
        int n_keys,
        int K,
        std::size_t src_stride,
        std::int8_t *dst_b) noexcept;

    /** @brief Release AMX tile state on the calling thread if not inside an outer AMX worker region. */
    void releaseAttentionAMXIfOutsideRegion() noexcept;

    /** @brief Enter/leave a thread-local AMX tile-config caching scope for attention loops. */
    void enterAttentionAMXRegion() noexcept;
    void leaveAttentionAMXRegion() noexcept;

    /**
     * @brief RAII scope caching `ldtilecfg` across all `BK` attention tiles and deferring
     *        `_tile_release()` to worker exit. Composes cleanly with `AMXWorkerRegionGuard`.
     */
    struct AttentionAMXRegionGuard
    {
        AttentionAMXRegionGuard() noexcept
        {
#if LLAMINAR_COMPILED_WITH_AMX
            enterAttentionAMXRegion();
#endif
        }
        ~AttentionAMXRegionGuard() noexcept
        {
#if LLAMINAR_COMPILED_WITH_AMX
            leaveAttentionAMXRegion();
#endif
        }
        AttentionAMXRegionGuard(const AttentionAMXRegionGuard &) = delete;
        AttentionAMXRegionGuard &operator=(const AttentionAMXRegionGuard &) = delete;
    };

} // namespace llaminar2::cpu::tiled_attention::amx
