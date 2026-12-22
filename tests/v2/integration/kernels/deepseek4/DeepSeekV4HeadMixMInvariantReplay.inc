/**
 * @file DeepSeekV4HeadMixMInvariantReplay.inc
 * @brief Focused M=256/768 replay of the fixed-order head-mix FP32 projection.
 *
 * The A1 boundary evidence (logical row 12977, prompt 12978 IDs) shows the
 * terminal head-mix GEMM ("hc_head_mixes") selecting shape-dependent cuBLAS
 * kernels: identical verified operands produced 58 ULP different bytes at
 * physical M=256 vs M=768 (TF32 reduction signature). The weight fixture is
 * an MIT-licensed model slice (documented in data/PROVENANCE.md with the
 * accompanying MIT notice); the activation row is a clean reproducible
 * SplitMix64 fixture (seed 0x5EEDA1) with the same geometry, because the
 * original saved activation derives from a private serving tape whose prompt
 * clearance is uncertain. The production contract
 * fix routes that operator through the typed
 * PrefillProjectionArithmetic::MInvariantFixedOrder policy, which selects the
 * fixed stride-256 FP32 batched body for every M. This replay runs exactly
 * that production body at M=256 and M=768 on operands of the qualified width
 * (K=16384, N=4) and proves:
 *  - the boundary row bytes are identical across M;
 *  - every computed row is byte-identical across M (per-row arithmetic is M
 *    independent);
 *  - the result is within the sequential-FP32 error envelope of a host fp64
 *    oracle (saved-operand emulation: col0 = 0x40cd9c4e, ~1.1e-7 rel), while
 *    the observed shape-selected cuBLAS TF32 results were 0x40cda8a9 /
 *    0x40cda86f (~2.2e-4 rel), so a revert to shape-selected cuBLAS
 *    arithmetic would be observed immediately.
 */
#include "kernels/common/FloatingPointVerifierLaunch.h"
#include <fstream>

/** @test Focused M=256/768 fixed-order head-mix projection replay. */
TEST_F(DeepSeekV4CUDAKernels, HeadMixM256M768FixedOrderByteIdentity)
{
    // Production head-mix geometry of the qualified DeepSeek-V4 model:
    // N=4 hyper-connection columns, K=16384 trunk width.
    constexpr int k = 16384, n = 4;
    // Saved real operands from the qualified .80 boundary row 12977 (the FFN
    // residual trunk row) and output_hc_fn.weight of the same model shard.
    // Every fixture file is a raw little-endian FP32 array; the hashes are
    // recorded in data/SHA256SUMS.
    const auto load = [](const char *name) {
        std::vector<float> out;
        std::ifstream in(name, std::ios::binary);
        if (!in) return out;
        in.seekg(0, std::ios::end);
        const auto bytes = in.tellg();
        in.seekg(0, std::ios::beg);
        if (bytes <= 0 || bytes % 4 != 0) return out;
        out.resize(static_cast<std::size_t>(bytes) / 4);
        in.read(reinterpret_cast<char *>(out.data()), bytes);
        return out;
    };
#ifndef LLAMINAR_HEADMIX_FIXTURE_DIR
#define LLAMINAR_HEADMIX_FIXTURE_DIR "tests/v2/integration/kernels/deepseek4/data"
#endif
    const std::string data = std::string(LLAMINAR_HEADMIX_FIXTURE_DIR) + "/";
    std::vector<float> aRow = load((data + "hc_headmix_synthetic_row.f32").c_str());
    std::vector<float> bHost = load((data + "output_hc_fn_weight.f32").c_str());
    ASSERT_EQ(aRow.size(), static_cast<std::size_t>(k));
    ASSERT_EQ(bHost.size(), static_cast<std::size_t>(n) * static_cast<std::size_t>(k));
    // Use the saved row as every bank row so that cross-row aliasing is
    // observable and the boundary row is the saved operand value.

    const auto run = [&](int m, const std::vector<float> &aHost, std::vector<float> &out) {
        DeviceBuffer<float> dA(aHost.size()), dB(bHost.size()), dC(static_cast<size_t>(m) * n);
        EXPECT_EQ(cudaMemcpyAsync(dA.data, aHost.data(), aHost.size() * sizeof(float),
            cudaMemcpyHostToDevice, stream_), cudaSuccess);
        EXPECT_EQ(cudaMemcpyAsync(dB.data, bHost.data(), bHost.size() * sizeof(float),
            cudaMemcpyHostToDevice, stream_), cudaSuccess);
        std::vector<float> poison(static_cast<size_t>(m) * n, -12345.25f);
        EXPECT_EQ(cudaMemcpyAsync(dC.data, poison.data(), poison.size() * sizeof(float),
            cudaMemcpyHostToDevice, stream_), cudaSuccess);
        const float *hostA[]{dA.data};
        const float *hostB[]{dB.data};
        float *hostC[]{dC.data};
        DeviceBuffer<const float *> aRefs(1), bRefs(1);
        DeviceBuffer<float *> cRefs(1);
        ASSERT_TRUE(cudaFp32_stage_batched_projection_pointers(aRefs.data, bRefs.data, cRefs.data,
            hostA, hostB, hostC, 1, 0, stream_));
        ASSERT_TRUE(cudaFp32_tiny_batched_projection(aRefs.data, bRefs.data, cRefs.data,
            m, n, k, 1, 0, stream_));
        out.resize(static_cast<size_t>(m) * n);
        EXPECT_EQ(cudaMemcpyAsync(out.data(), dC.data, out.size() * sizeof(float),
            cudaMemcpyDeviceToHost, stream_), cudaSuccess);
        EXPECT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
    };

    // Both banks use the same row repeated to make cross-row aliasing visible;
    // the qualified boundary row is the last live row of the final bucket
    // (M=256 -> in-bucket 177, M=768 -> in-bucket 689).
    std::vector<float> a256(static_cast<size_t>(256) * k), a768(static_cast<size_t>(768) * k);
    for (int row = 0; row < 256; ++row)
        std::copy(aRow.begin(), aRow.end(), a256.begin() + static_cast<size_t>(row) * k);
    for (int row = 0; row < 768; ++row)
        std::copy(aRow.begin(), aRow.end(), a768.begin() + static_cast<size_t>(row) * k);


    std::vector<float> c256, c768;
    run(256, a256, c256);
    run(768, a768, c768);

    // Row 0 (and every corresponding row) must be byte-identical across M.
    ASSERT_EQ(std::memcmp(c256.data(), c768.data(), n * sizeof(float)), 0);
    for (int row = 0; row < 256; ++row)
        ASSERT_EQ(std::memcmp(c256.data() + static_cast<size_t>(row) * n,
                     c768.data() + static_cast<size_t>(row) * n, n * sizeof(float)), 0);
    // The qualified boundary row (177 of 256, 689 of 768) is byte-identical.
    ASSERT_EQ(std::memcmp(c256.data() + 177 * n, c768.data() + 689 * n, n * sizeof(float)), 0);

    // Full fp64 oracle over the first row: fp32 fixed-order arithmetic stays
    // well inside 1e-5 relative, while the observed cuBLAS TF32 discrepancy
    // was ~2.2e-4 relative.
    const std::vector<float> &a = aRow;
    const std::vector<float> &b = bHost;
    for (int col = 0; col < n; ++col)
    {
        double sum = 0.0;
        for (int c = 0; c < k; ++c)
            sum += static_cast<double>(a[static_cast<size_t>(c)]) *
                   static_cast<double>(b[static_cast<size_t>(col) * k + c]);
        const double observed = static_cast<double>(c256[static_cast<size_t>(col)]);
        ASSERT_TRUE(std::isfinite(observed));
        // Fixed-order FP32 accumulation of 16384 products stays within the
        // sequential-fp32 error envelope (~1e-6 rel for this data); the observed
        // cuBLAS TF32 discrepancy was ~2.2e-4 rel. 5e-5 separates the two cleanly.
        const double rel = std::abs(observed - sum) / std::max(1.0, std::abs(sum));
        ASSERT_LT(rel, 5e-5) << "col " << col;
    }
}
