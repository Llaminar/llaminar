/**
 * @file CPUDeepSeekV4GroupedFast.h
 * @brief Fast 0-ULP M-invariant CPU grouped projection for DeepSeek-V4 (`wo_a`, DSpark).
 *
 * Keeps `CPUDeepSeekV4Kernels::groupedProjection` untouched for exact `Step::Separate`
 * replay contracts (`Test__CPUSerialColumnDotReplay`) while giving `DeepSeekV4PrimitiveStage`
 * cache-adaptive AMX-INT8 (`_tile_dpbssd`), AVX-512 VNNI (`vpdpbusd`), AVX2 (`vpmaddubsw`),
 * and fixed-tree FP32 paths that are bit-for-bit identical across M=1 decode, M=2..8
 * grouped DSpark verification, M>=64 prefill, all thread counts, and all CPU ISAs.
 *
 * This header intentionally contains ZERO AMX intrinsics so it compiles cleanly on all
 * ISA builds (AMX, AVX-512, AVX2, AArch64, CUDA, ROCm).
 */
#pragma once

#include "kernels/deepseek4/DeepSeekV4Kernels.h"

#include <cstdint>
#include <vector>

namespace llaminar2::deepseek4::cpu_grouped_fast
{
    /**
     * @brief Reusable scratch storage owned by a CPU `DeepSeekV4PrimitiveStage`.
     *
     * Preallocated before entering a retained OpenMP team (`prepareScratch`) so
     * execution inside a single-team megakernel performs zero heap allocations.
     */
    struct Scratch
    {
        std::vector<std::int8_t> a_q8;       ///< Padded [rows_cap, stride_blocks * 32] signed int8 in [-127, 127].
        std::vector<std::int32_t> a_bias128; ///< Padded [rows_cap, stride_blocks] exact `128 * sum(a_q8)` for VNNI.
        std::vector<float> a_scale;          ///< Padded [rows_cap, stride_blocks] FP32 block scales.
        std::vector<float> a_scale_t;        ///< Pre-transposed [row_tiles, stride_blocks, 16] FP32 scales for AMX.
        std::vector<std::int32_t> a_q8_p6;   ///< Prepacked [row_tiles6, stride_blocks, 6, 8] int32 words for AVX-512 6x32.
        std::vector<std::int32_t> a_nbias_p6;///< Prepacked [row_tiles6, stride_blocks, 6] pre-negated `-128*sum(a_q8)` for AVX-512.
        std::vector<float> a_scale_p6;       ///< Prepacked [row_tiles6, stride_blocks, 6] FP32 block scales for AVX-512.
        std::vector<float> fp_in;            ///< Contiguous [rows_cap, group_width] gather buffer for multi-group BF16/FP32.
        std::vector<float> fp_out;           ///< Contiguous [rows_cap, rank] output buffer for multi-group BF16/FP32.
        int stride_blocks = 0;               ///< Padded blocks per row (avoids 4 KiB L1d aliasing on AMX tile loads).
        int row_capacity = 0;                ///< Admitted row slots prepared in `a_q8` / `a_bias128` / `a_scale`.
    };

    /**
     * @brief Preallocate activation scratch for a CPU `GroupedProjection` stage (`Q8_0`, `BF16`, `FP32`).
     *
     * Must be called outside any parallel region (e.g. during stage construction or
     * `prepareForRetainedTeam`).
     */
    void prepareScratch(Scratch &scratch, int max_rows, int groups, int group_width, WeightFormat format, int rank = 0);

    /**
     * @brief Execute fast CPU grouped projection when supported by weight format and geometry.
     * @return True if executed; false to fall back to `IDeepSeekV4Kernels::groupedProjection`.
     */
    bool execute(const GroupedProjectionArgs &args, Scratch &scratch);
} // namespace llaminar2::deepseek4::cpu_grouped_fast
