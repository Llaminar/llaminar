/**
 * @file CUDANativeQuantisedDecodeCommon.cuh
 * @brief Shared byte-exact CUDA NativeQuantised decode and contribution primitives.
 *
 * CUDA GEMV, grouped verifier, and prefill kernels include this header so that
 * every execution regime decodes quantized weights and publishes FP32 block
 * contributions with the same arithmetic order. IQ lookup tables are copied
 * once during backend initialization and remain immutable device-owned state
 * throughout graph capture and replay. Q6_K metadata preserves the original
 * half base and signed coefficients; IQ2_S retains its half base and scale
 * nibble byte. Every execution family reconstructs these source scales before
 * applying its established contribution tree.
 * IQ4_XS physical format 24 preserves the original half base and raw six-bit
 * coefficient in separate 16-bit planes. Its LUT payload and source4 reduction
 * schedule are unchanged; the coefficient is storage metadata, never a minimum.
 * IQ3_S physical11 similarly widens its original base and multiplies the raw
 * source odd coefficient in FP32 before the unchanged single-dot contribution.
 *
 * The tables live in one relocatable device image. A whole-program translation
 * unit (`-rdc=false`) cannot link to them: nvcc would turn each `extern` table
 * into a private zero-filled copy that no initializer reaches. Such a unit
 * therefore gets no table at all, and instantiating an IQ grid lookup there
 * fails to compile.
 */

#pragma once

#include "tensors/IQQuantTables.h"
#include "tensors/NativeQuantisedFormatInfo.h"
#include "tensors/NativeQuantisedQ6Scale.h"
#include "tensors/NativeQuantisedIQ2SScale.h"
#include "tensors/NativeQuantisedIQ4XSScale.h"
#include "tensors/NativeQuantisedIQ3SScale.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "kernels/common/DeviceNativeQuantisedContributionContract.h"
#include "kernels/common/NativeQuantisedPackedBits.h"
#include "kernels/common/NativeQuantisedScaleLoad.h"

#include <cstdint>
#include <iterator>

namespace llaminar2::cuda_native_quantised
{
#if defined(__CUDACC_RDC__)
    extern __device__ uint32_t d_iq3s_grid[512];
    extern __device__ uint32_t d_iq3xxs_grid[256];
    extern __device__ uint64_t d_iq2s_grid[1024];
    extern __device__ uint64_t d_iq2xs_grid[512];
    extern __device__ uint64_t d_iq2xxs_grid[256];
    extern __device__ uint64_t d_iq1s_grid[2048];
    extern __device__ uint16_t d_iq1s_ternary_grid[2048];

    template <typename T, size_t N>
    inline bool copyHostArrayToDeviceSymbol(T (&symbol)[N], const T *src, size_t count)
    {
        void *dst = nullptr;
        size_t bytes = 0;
        cudaError_t err = cudaGetSymbolAddress(&dst, symbol);
        if (err != cudaSuccess)
            return false;
        err = cudaGetSymbolSize(&bytes, symbol);
        if (err != cudaSuccess || bytes < count * sizeof(T))
            return false;
        err = cudaMemcpy(dst, src, count * sizeof(T), cudaMemcpyHostToDevice);
        return err == cudaSuccess;
    }

    inline bool initIQGridTables()
    {
        if (!copyHostArrayToDeviceSymbol(d_iq3s_grid, iq3s_grid, std::size(iq3s_grid)))
            return false;
        if (!copyHostArrayToDeviceSymbol(d_iq3xxs_grid, iq3xxs_grid, std::size(iq3xxs_grid)))
            return false;
        if (!copyHostArrayToDeviceSymbol(d_iq2s_grid, iq2s_grid, std::size(iq2s_grid)))
            return false;

        if (!copyHostArrayToDeviceSymbol(d_iq2xs_grid, iq2xs_grid, std::size(iq2xs_grid)))
            return false;
        if (!copyHostArrayToDeviceSymbol(d_iq2xxs_grid, iq2xxs_grid, std::size(iq2xxs_grid)))
            return false;
        if (!copyHostArrayToDeviceSymbol(d_iq1s_grid, iq1s_grid, std::size(iq1s_grid)))
            return false;
        if (!copyHostArrayToDeviceSymbol(d_iq1s_ternary_grid, iq1s_ternary_grid, std::size(iq1s_ternary_grid)))
            return false;
        return true;
    }

#define LLAMINAR_CUDA_HAS_IQ1S_TERNARY_GRID 1

    /** @return The linked table of an IQ3 codebook. */
    template <uint8_t CODEBOOK_ID>
    __device__ __forceinline__ const uint32_t *iq3_grid_table()
    {
        return CODEBOOK_ID == 11 ? d_iq3s_grid : d_iq3xxs_grid;
    }
#else
    /** @brief Reject the IQ3 tables in a unit that cannot link them. */
    template <uint8_t CODEBOOK_ID>
    __device__ __forceinline__ const uint32_t *iq3_grid_table()
    {
        static_assert(CODEBOOK_ID != CODEBOOK_ID, "IQ3 grids need relocatable device code (-rdc=true)");
        return nullptr;
    }

    /** @brief Reject an IQ3 lookup in a unit that cannot link the shared tables. */
    template <uint8_t CODEBOOK_ID>
    __device__ __forceinline__ uint32_t iq3_grid_lookup(int)
    {
        static_assert(CODEBOOK_ID != CODEBOOK_ID, "IQ3 grids need relocatable device code (-rdc=true)");
        return 0u;
    }

    /** @brief Reject an IQ2 lookup in a unit that cannot link the shared tables. */
    template <uint8_t CODEBOOK_ID>
    __device__ __forceinline__ uint64_t iq2_grid_lookup(int)
    {
        static_assert(CODEBOOK_ID != CODEBOOK_ID, "IQ2 grids need relocatable device code (-rdc=true)");
        return 0u;
    }

    /** @brief Reject an IQ1 lookup in a unit that cannot link the shared tables. */
    template <class Index>
    __device__ __forceinline__ uint64_t iq1_grid_lookup(Index)
    {
        static_assert(sizeof(Index) == 0, "IQ1 grids need relocatable device code (-rdc=true)");
        return 0u;
    }
#define LLAMINAR_DECODE_IQ_GRID_LOOKUPS_PROVIDED 1
#endif
#include "kernels/common/DeviceNativeQuantisedDecodeBody.cuh"
#undef LLAMINAR_CUDA_HAS_IQ1S_TERNARY_GRID
#undef LLAMINAR_DECODE_IQ_GRID_LOOKUPS_PROVIDED

    /** @brief Default grid source in the ordinary CUDA backend's linked image. */
    struct SymbolBackedIQGrids
    {
        template <uint8_t Codebook>
        __device__ __forceinline__ uint32_t iq3(int idx) const { return iq3_grid_lookup<Codebook>(idx); }
        template <uint8_t Codebook>
        __device__ __forceinline__ uint64_t iq2(int idx) const { return iq2_grid_lookup<Codebook>(idx); }
        template <class Index>
        __device__ __forceinline__ uint64_t iq1(Index idx) const { return iq1_grid_lookup(idx); }
    };
}
