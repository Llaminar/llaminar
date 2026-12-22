/**
 * @file CUDANativeQuantisedResidentLeaf1.cu
 * @brief Factored resident-leaf-only build for physical shard 1 (fixture/probe use).
 *
 * Compiles only the device-callable resident BK64 leaf of shard 1, without
 * the standalone host dispatch/shard exports of CUDANativeQuantisedPrefillShard1.cu.
 * Guarded by LLAMINAR_CUDA_NATIVE_QUANTISED_PREFILL_LEAF_ONLY in the shared impl.
 */
#define LLAMINAR_CUDA_NATIVE_QUANTISED_PREFILL_SHARD 1
#define LLAMINAR_CUDA_NATIVE_QUANTISED_PREFILL_SHARD_SYMBOL(NAME) \
    LLAMINAR_CUDA_NATIVE_QUANTISED_PREFILL_SHARD_INDEXED_SYMBOL(NAME, 1)
#define LLAMINAR_CUDA_NATIVE_QUANTISED_PREFILL_LEAF_ONLY 1
#include "CUDANativeQuantisedPrefillShardImpl.cu.inc"
