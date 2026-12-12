/**
 * @file CUDANativeQuantisedResidentLeaf0.cu
 * @brief Factored resident-leaf-only build for physical shard 0 (fixture/probe use).
 *
 * Compiles only the device-callable resident BK64 leaf of shard 0, without
 * the standalone host dispatch/shard exports of CUDANativeQuantisedPrefillShard0.cu.
 * Guarded by LLAMINAR_CUDA_NATIVE_QUANTISED_PREFILL_LEAF_ONLY in the shared impl.
 */
#define LLAMINAR_CUDA_NATIVE_QUANTISED_PREFILL_SHARD 0
#define LLAMINAR_CUDA_NATIVE_QUANTISED_PREFILL_SHARD_SYMBOL(NAME) \
    LLAMINAR_CUDA_NATIVE_QUANTISED_PREFILL_SHARD_INDEXED_SYMBOL(NAME, 0)
#define LLAMINAR_CUDA_NATIVE_QUANTISED_PREFILL_LEAF_ONLY 1
#include "CUDANativeQuantisedPrefillShardImpl.cu.inc"
