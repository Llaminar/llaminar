/**
 * @file CUDANativeQuantisedGemvShard17.cu
 * @brief CUDA NativeQuantised GEMV instantiations for MXFP4 (25) and Q2_0 (26).
 */
#define LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD 17
#define LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD_SYMBOL_IMPL(NAME) NAME##_shard_17
#define LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD_SYMBOL(NAME) \
    LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_SHARD_SYMBOL_IMPL(NAME)
#define LLAMINAR_CUDA_NATIVE_QUANTISED_GEMV_FOR_EACH_CODEBOOK(MACRO) \
    MACRO(llaminar2::kNativeQuantisedMXFP4Codebook); \
    MACRO(llaminar2::kNativeQuantisedQ2_0Codebook)
#include "CUDANativeQuantisedGemvShardImpl.cu.inc"
