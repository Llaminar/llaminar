/**
 * @file NativeFixedHeadPipelineInventoryMain.cpp
 * @brief Host-portable build-time GTest listing emitter for NativeFixedHeadPipelineFormats.
 *
 * Cross-ISA builds (such as compiling an AVX-512 test-runner image on a cloud
 * runner whose CPU only supports AVX2) cannot execute the full
 * v2_integration_captured_transfer_channel binary during POST_BUILD because it
 * links AVX-512-compiled libllaminar2_core.so.
 *
 * This standalone tool is compiled with baseline host-portable CPU instructions
 * and zero runtime library dependencies, from the exact same
 * CanonicalVerifierFormatLabels.h single source of truth and HAVE_CUDA /
 * HAVE_NCCL / HAVE_ROCM / HAVE_RCCL preprocessor guards as
 * NativeFixedHeadPipelineReplay.inc. Every generated CTest entry still executes
 * the real v2_integration_captured_transfer_channel binary with a strict
 * --gtest_filter and zero-test failure regex.
 */

#include "utils/CanonicalVerifierFormatLabels.h"

#include <cstdio>
#include <cstring>

int main(int argc, char **argv)
{
    if (argc != 2 || std::strcmp(argv[1], "--gtest_list_tests") != 0)
    {
        std::fprintf(
            stderr,
            "v2_native_fixed_head_pipeline_inventory only supports --gtest_list_tests\n");
        return 2;
    }

#if (defined(HAVE_CUDA) && defined(HAVE_NCCL)) || (defined(HAVE_ROCM) && defined(HAVE_RCCL))
    std::printf("AllNativeCodecs/NativeFixedHeadPipelineFormats.\n");
#if defined(HAVE_CUDA) && defined(HAVE_NCCL)
    for (const char *label : llaminar2::test::kCanonicalEmbeddingVerifierFormatLabels)
    {
        std::printf("  CUDA2/%s\n", label);
    }
#endif
#if defined(HAVE_ROCM) && defined(HAVE_RCCL)
    for (const char *label : llaminar2::test::kCanonicalEmbeddingVerifierFormatLabels)
    {
        std::printf("  ROCm2/%s\n", label);
    }
#endif
#endif

    return 0;
}
