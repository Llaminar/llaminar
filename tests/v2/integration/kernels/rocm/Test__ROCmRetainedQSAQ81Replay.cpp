/**
 * @file Test__ROCmRetainedQSAQ81Replay.cpp
 * @brief GPU replay parity and HIP-graph capture certification for Stage 2A ROCm
 *        Decode QSA + blk.48 MTP Native Always-On Hadamard Q8_1 KV megakernels.
 *
 * Verifies strict 0-ULP bitwise equivalence against `kv_hadamard::quantizeHeadToQ81Host`
 * and FP16 non-regression across every specialized and general ROCm QSA decode kernel:
 *   1. `ROCmGroupedVerifierQSAPre` (`Compact1`, `Compact8` f7, `Compact16` f15,
 *      `Pre1024`, `DenseFAM1` blk.48 with inline ring advance, and `ShardGen` 256-thread)
 *      under both `FullHead` and `SplitNoPE64` K bases + `FullHead` V basis, replayed
 *      through captured HIP graphs with pre-poisoned KV ring banks.
 *   2. `ROCmRetainedQSAPreAttention` (`M=1`) and `ROCmRetainedQSAPostAttention` (`M=1`)
 *      paired with `rocmQwenSparseAttention` on native Hadamard `Q8_1` KV.
 */

#include <gtest/gtest.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "backends/GPUDeviceContextPool.h"
#include "backends/rocm/ROCmHardwareMetadata.h"
#include "kernels/common/AcceptedRequestPrefixes.h"
#include "kernels/common/KVHadamardQ81Contract.h"
#include "kernels/rocm/attention/ROCmQwenSparseAttention.h"
#include "kernels/rocm/gemm/ROCmPersistentHCRead.h"
#include "kernels/rocm/gemm/ROCmQuantisedGemmKernel.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierQSA.h"
#include "kernels/rocm/qwen4exp/ROCmRetainedQSA.h"

#include "../../../utils/GpuPreparedGemmHarness.h"
#include "../../../utils/QuantizedVerifierFormats.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace
{
    using namespace llaminar2;
    using namespace llaminar2::test;
    namespace kh = llaminar2::kv_hadamard;
    namespace vqsa = llaminar2::rocm::grouped_verifier_qsa;
    namespace rqsa = llaminar2::rocm::retained_qsa;

    constexpr int kTestDeviceOrdinal = 0;
    constexpr int kHidden = 2560;
    constexpr int kLowRank = 320;
    constexpr int kHeadDim = 256;
    constexpr int kBlocksPerHead = kHeadDim / Q8_1Block::BLOCK_SIZE; // 8

    struct ScopedHipStream
    {
        hipStream_t stream = nullptr;
        ScopedHipStream()
        {
            const hipError_t st = hipStreamCreateWithFlags(&stream, hipStreamNonBlocking);
            if (st != hipSuccess || !stream)
                throw std::runtime_error("hipStreamCreateWithFlags failed");
        }
        ~ScopedHipStream()
        {
            if (stream)
            {
                (void)hipStreamSynchronize(stream);
                (void)hipStreamDestroy(stream);
            }
        }
        ScopedHipStream(const ScopedHipStream &) = delete;
        ScopedHipStream &operator=(const ScopedHipStream &) = delete;
    };

    template <typename T>
    struct DeviceBuf
    {
        T *ptr = nullptr;
        std::size_t count = 0;

        DeviceBuf() = default;
        explicit DeviceBuf(std::size_t n) : count(n)
        {
            if (n > 0)
            {
                const hipError_t st = hipMalloc(&ptr, n * sizeof(T));
                if (st != hipSuccess || !ptr)
                    throw std::runtime_error("hipMalloc failed");
            }
        }
        ~DeviceBuf()
        {
            if (ptr)
                (void)hipFree(ptr);
        }
        DeviceBuf(DeviceBuf &&o) noexcept : ptr(o.ptr), count(o.count)
        {
            o.ptr = nullptr;
            o.count = 0;
        }
        DeviceBuf &operator=(DeviceBuf &&o) noexcept
        {
            if (this != &o)
            {
                if (ptr)
                    (void)hipFree(ptr);
                ptr = o.ptr;
                count = o.count;
                o.ptr = nullptr;
                o.count = 0;
            }
            return *this;
        }
        DeviceBuf(const DeviceBuf &) = delete;
        DeviceBuf &operator=(const DeviceBuf &) = delete;

        void zero(hipStream_t stream) const
        {
            if (ptr && count > 0)
                ASSERT_EQ(hipMemsetAsync(ptr, 0, count * sizeof(T), stream), hipSuccess);
        }
        void fillByte(int byte_val, hipStream_t stream) const
        {
            if (ptr && count > 0)
                ASSERT_EQ(hipMemsetAsync(ptr, byte_val, count * sizeof(T), stream), hipSuccess);
        }
        void upload(const std::vector<T> &host, hipStream_t stream) const
        {
            ASSERT_EQ(host.size(), count);
            if (count > 0)
                ASSERT_EQ(hipMemcpyAsync(ptr, host.data(), count * sizeof(T), hipMemcpyHostToDevice, stream), hipSuccess);
        }
        std::vector<T> download(hipStream_t stream) const
        {
            std::vector<T> out(count);
            if (count > 0)
            {
                EXPECT_EQ(hipMemcpyAsync(out.data(), ptr, count * sizeof(T), hipMemcpyDeviceToHost, stream), hipSuccess);
                EXPECT_EQ(hipStreamSynchronize(stream), hipSuccess);
            }
            return out;
        }
    };

    struct PreparedMatrix
    {
        std::unique_ptr<TensorBase> host_tensor;
        GpuPreparedGemm prepared;
        DeviceNativeQuantisedMatrixDesc desc{};
    };

    PreparedMatrix prepareMatrix(
        std::string_view format_label,
        int n,
        int k,
        uint32_t seed,
        DeviceId device,
        const std::string &name)
    {
        const auto &fmt = quantizedMoEVerifierFormat(format_label);
        PreparedMatrix out;
        out.host_tensor = fmt.create({static_cast<size_t>(n), static_cast<size_t>(k)}, seed);
        out.prepared = makeGpuPreparedGemm(
            out.host_tensor.get(), device, name, ModelContextId{seed},
            GPUPreparedWeightPoolLayout::SourceNative);
        auto *rocm_kernel = dynamic_cast<llaminar2::rocm::ROCmQuantisedGemmKernel *>(out.prepared.kernel);
        if (!rocm_kernel || !rocm_kernel->exportNativeQuantisedMatrixDesc(out.desc))
            throw std::runtime_error("exportNativeQuantisedMatrixDesc failed for " + std::string(format_label));
        return out;
    }

    std::vector<float> makeFloats(std::size_t n, uint32_t seed, float scale)
    {
        std::vector<float> out(n);
        uint32_t s = seed ^ 0x9E3779B9u;
        for (std::size_t i = 0; i < n; ++i)
        {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            const float u = static_cast<float>(static_cast<int32_t>(s & 0xFFFFu) - 32768) * (1.0f / 32768.0f);
            out[i] = u * scale;
        }
        return out;
    }

    std::vector<std::uint16_t> makeBF16(std::size_t n, uint32_t seed, float scale)
    {
        const auto f = makeFloats(n, seed, scale);
        std::vector<std::uint16_t> out(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            std::uint32_t bits = 0;
            std::memcpy(&bits, &f[i], sizeof(bits));
            out[i] = static_cast<std::uint16_t>(bits >> 16);
        }
        return out;
    }

    vqsa::VerifierMatrixOperand makeQOp(
        const DeviceNativeQuantisedMatrixDesc &desc, int n, int k, int kp)
    {
        vqsa::VerifierMatrixOperand op{};
        op.encoding = vqsa::WeightEncoding::NativeQuantised;
        op.quantised = desc;
        op.n = n;
        op.k = k;
        op.k_partitions = kp;
        return op;
    }

    vqsa::VerifierMatrixOperand makeBF16Op(const void *ptr, int n, int k)
    {
        vqsa::VerifierMatrixOperand op{};
        op.encoding = vqsa::WeightEncoding::BF16;
        op.floating_weights = ptr;
        op.n = n;
        op.k = k;
        return op;
    }

    void verifyQ81BlocksBitExact(
        const std::vector<float> &spatial_rows,
        const std::vector<Q8_1Block> &actual_ring,
        int live_rows,
        int local_kv_heads,
        int ring_head,
        int ring_cap,
        kh::KVHadamardBasis basis,
        int rotary_dim,
        const std::string &tag)
    {
        std::vector<float> scratch(kHeadDim);
        std::vector<Q8_1Block> expected(kBlocksPerHead);
        for (int row = 0; row < live_rows; ++row)
        {
            const int slot = (ring_head + row) % ring_cap;
            for (int kh_idx = 0; kh_idx < local_kv_heads; ++kh_idx)
            {
                const float *src = spatial_rows.data() +
                                   (static_cast<std::size_t>(row) * static_cast<std::size_t>(local_kv_heads) +
                                    static_cast<std::size_t>(kh_idx)) *
                                       kHeadDim;
                kh::quantizeHeadToQ81Host(src, expected.data(), scratch.data(), kHeadDim, basis, rotary_dim);
                const std::size_t ring_off =
                    (static_cast<std::size_t>(slot) * static_cast<std::size_t>(local_kv_heads) +
                     static_cast<std::size_t>(kh_idx)) *
                    kBlocksPerHead;
                ASSERT_EQ(
                    std::memcmp(actual_ring.data() + ring_off, expected.data(),
                                kBlocksPerHead * sizeof(Q8_1Block)),
                    0)
                    << tag << " row=" << row << " kh=" << kh_idx << " slot=" << slot
                    << " basis=" << kh::kvHadamardBasisName(basis);
            }
        }
    }

    void verifyFP16BitsExact(
        const std::vector<float> &spatial_rows,
        const std::vector<std::uint16_t> &actual_ring,
        int live_rows,
        int local_kv_heads,
        int ring_head,
        int ring_cap,
        const std::string &tag)
    {
        for (int row = 0; row < live_rows; ++row)
        {
            const int slot = (ring_head + row) % ring_cap;
            for (int kh_idx = 0; kh_idx < local_kv_heads; ++kh_idx)
            {
                const float *src = spatial_rows.data() +
                                   (static_cast<std::size_t>(row) * static_cast<std::size_t>(local_kv_heads) +
                                    static_cast<std::size_t>(kh_idx)) *
                                       kHeadDim;
                const std::size_t ring_off =
                    (static_cast<std::size_t>(slot) * static_cast<std::size_t>(local_kv_heads) +
                     static_cast<std::size_t>(kh_idx)) *
                    kHeadDim;
                for (int d = 0; d < kHeadDim; ++d)
                {
                    const std::uint16_t expected = kh::encodeHalfRN(src[d]);
                    ASSERT_EQ(actual_ring[ring_off + static_cast<std::size_t>(d)], expected)
                        << tag << " FP16 mismatch row=" << row << " kh=" << kh_idx << " d=" << d;
                }
            }
        }
    }
} // namespace

TEST(ROCmRetainedQSAQ81Replay, GroupedVerifierQSAPre_AllKernels_Q81Hadamard0ULPAndCapturedReplay)
{
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count <= kTestDeviceOrdinal)
        GTEST_SKIP() << "No ROCm device available";
    ASSERT_EQ(hipSetDevice(kTestDeviceOrdinal), hipSuccess);
    ScopedHipStream stream;
    const DeviceId dev = DeviceId::rocm(kTestDeviceOrdinal);

    struct VerifierCase
    {
        const char *label;
        const char *qkv_fmt;
        int row_capacity;
        int live_rows;
        int local_q_heads;
        int local_kv_heads;
        bool has_qsa_indexer;
        bool has_dense_kv_append;
        int init_ring_head;
        int init_cached;
        bool expect_fast_1024;
    };

    const VerifierCase cases[] = {
        {"Compact1_Q8_M1",       "Q8_0", 1,  1, 6,  2, true,  false, 5,  5,  true},
        {"Compact8_Q8_f7_M8",    "Q8_0", 8,  6, 6,  2, true,  false, 11, 11, true},
        {"Compact16_Q8_f15_M16", "Q8_0", 16, 9, 6,  2, true,  false, 19, 19, true},
        {"Pre1024_Q8_M4_Q12",    "Q8_0", 4,  3, 12, 2, true,  false, 7,  7,  true},
        {"DenseFAM1_blk48_M1",   "Q8_0", 1,  1, 6,  2, false, true,  29, 29, true},
        {"ShardGen_Q4K_M4",      "Q4_K", 4,  3, 6,  2, true,  false, 3,  3,  false},
    };

    constexpr int kCap = 32;
    const bool is_60cu_gfx9 = vqsa::supportsROCm60CUWave64GFX9InlinePeerPush(kTestDeviceOrdinal);

    // Shared HC weights (Q8_0 for fast cases, Q4_K for ShardGen)
    const auto hc_dn_q8 = prepareMatrix("Q8_0", kLowRank, 4 * kHidden, 101, dev, "qsa_q81_hc_dn_q8");
    const auto hc_up_q8 = prepareMatrix("Q8_0", 4 * kHidden, kLowRank, 102, dev, "qsa_q81_hc_up_q8");
    const auto hc_dn_q4 = prepareMatrix("Q4_K", kLowRank, 4 * kHidden, 103, dev, "qsa_q81_hc_dn_q4");
    const auto hc_up_q4 = prepareMatrix("Q4_K", 4 * kHidden, kLowRank, 104, dev, "qsa_q81_hc_up_q4");

    DeviceBuf<float> d_hc_gamma(4u * kHidden);
    d_hc_gamma.upload(makeFloats(4u * kHidden, 201, 0.2f), stream.stream);
    DeviceBuf<float> d_q_gamma(kHeadDim), d_k_gamma(kHeadDim);
    d_q_gamma.upload(makeFloats(kHeadDim, 202, 0.5f), stream.stream);
    d_k_gamma.upload(makeFloats(kHeadDim, 203, 0.5f), stream.stream);

    DeviceBuf<std::uint16_t> d_qsa_key_bf16(128u * kHidden);
    d_qsa_key_bf16.upload(makeBF16(128u * kHidden, 204, 0.1f), stream.stream);

    uint32_t seed_base = 300;
    for (const auto &c : cases)
    {
        SCOPED_TRACE(c.label);
        const int M = c.row_capacity;
        const int n_q_proj = c.local_q_heads * 2 * kHeadDim;
        const int feature_dim = c.local_q_heads * kHeadDim;
        const int kv_dim = c.local_kv_heads * kHeadDim;
        const bool use_q4 = (std::string_view(c.qkv_fmt) == "Q4_K");

        const auto wq = prepareMatrix(c.qkv_fmt, n_q_proj, kHidden, seed_base + 1, dev, std::string(c.label) + "_wq");
        const auto wk = prepareMatrix(c.qkv_fmt, kv_dim, kHidden, seed_base + 2, dev, std::string(c.label) + "_wk");
        const auto wv = prepareMatrix(c.qkv_fmt, kv_dim, kHidden, seed_base + 3, dev, std::string(c.label) + "_wv");
        seed_base += 10;

        DeviceBuf<float> d_trunk(static_cast<std::size_t>(M) * 4u * kHidden);
        d_trunk.upload(makeFloats(d_trunk.count, seed_base + 1, 0.4f), stream.stream);
        DeviceBuf<float> d_norm_out(static_cast<std::size_t>(M) * 4u * kHidden);
        DeviceBuf<float> d_raw_dn(static_cast<std::size_t>(M) * kLowRank);
        DeviceBuf<float> d_act_dn(static_cast<std::size_t>(M) * kLowRank);
        DeviceBuf<float> d_read_logits(static_cast<std::size_t>(M) * 4u * kHidden);
        DeviceBuf<float> d_mixed(static_cast<std::size_t>(M) * kHidden);
        DeviceBuf<float> d_q(static_cast<std::size_t>(M) * feature_dim);
        DeviceBuf<float> d_gate(static_cast<std::size_t>(M) * feature_dim);
        DeviceBuf<float> d_k(static_cast<std::size_t>(M) * kv_dim);
        DeviceBuf<float> d_v(static_cast<std::size_t>(M) * kv_dim);
        DeviceBuf<float> d_raw_key(static_cast<std::size_t>(M) * 128u);

        DeviceBuf<std::int32_t> d_live(1), d_pos(static_cast<std::size_t>(M));
        d_live.upload({c.live_rows}, stream.stream);
        std::vector<std::int32_t> h_pos(static_cast<std::size_t>(M));
        for (int r = 0; r < M; ++r)
            h_pos[static_cast<std::size_t>(r)] = c.init_cached + r;
        d_pos.upload(h_pos, stream.stream);

        DeviceBuf<std::int32_t> d_ring_head(1), d_cached(1);
        DeviceBuf<qwen4exp::QwenSparseReplay> d_replay(1);
        DeviceBuf<attention::AttentionDeviceParams> d_row_params(static_cast<std::size_t>(M));

        const std::size_t scratch_bytes = vqsa::groupedVerifierQSAPreScratchBytes(M, kHidden, kLowRank);
        DeviceBuf<std::uint8_t> d_scratch(scratch_bytes);

        // FP16 and Q8_1 KV rings
        DeviceBuf<std::uint16_t> d_kv_k_fp16(static_cast<std::size_t>(kCap) * kv_dim);
        DeviceBuf<std::uint16_t> d_kv_v_fp16(static_cast<std::size_t>(kCap) * kv_dim);
        DeviceBuf<Q8_1Block> d_kv_k_q81(static_cast<std::size_t>(kCap) * c.local_kv_heads * kBlocksPerHead);
        DeviceBuf<Q8_1Block> d_kv_v_q81(static_cast<std::size_t>(kCap) * c.local_kv_heads * kBlocksPerHead);

        vqsa::GroupedVerifierQSAPreInvocation base_inv{};
        base_inv.row_capacity = M;
        base_inv.live_rows = d_live.ptr;
        base_inv.hc.has_previous_write = false;
        base_inv.hc.trunk_out = d_trunk.ptr;
        base_inv.hc.norm_gain = d_hc_gamma.ptr;
        base_inv.hc.normalized_out = d_norm_out.ptr;
        base_inv.hc.hc_down = makeQOp(use_q4 ? hc_dn_q4.desc : hc_dn_q8.desc, kLowRank, 4 * kHidden, 16);
        base_inv.hc.raw_down_out = d_raw_dn.ptr;
        base_inv.hc.activated_down_out = d_act_dn.ptr;
        base_inv.hc.hc_up = makeQOp(use_q4 ? hc_up_q4.desc : hc_up_q8.desc, 4 * kHidden, kLowRank, 1);
        base_inv.hc.read_logits_out = d_read_logits.ptr;
        base_inv.hc.mixed_out = d_mixed.ptr;
        base_inv.hc.hidden = kHidden;
        base_inv.hc.low_rank = kLowRank;
        base_inv.hc.hc_eps = 1e-6f;
        base_inv.hc.optional_read_logits_omittable = true;

        base_inv.has_qsa_indexer = c.has_qsa_indexer;
        base_inv.has_dense_kv_append = c.has_dense_kv_append;
        base_inv.d_ring_head = d_ring_head.ptr;
        base_inv.d_cached_tokens = d_cached.ptr;
        if (c.has_dense_kv_append)
        {
            base_inv.d_ring_head_mut = d_ring_head.ptr;
            base_inv.d_cached_tokens_mut = d_cached.ptr;
        }
        base_inv.position_ids_device = d_pos.ptr;
        base_inv.kv_token_capacity = kCap;
        if (c.has_qsa_indexer)
        {
            base_inv.replay_out = d_replay.ptr;
            base_inv.row_params_out = d_row_params.ptr;
            base_inv.qsa_key = makeBF16Op(d_qsa_key_bf16.ptr, 128, kHidden);
            base_inv.raw_key_out = d_raw_key.ptr;
        }

        base_inv.wq = makeQOp(wq.desc, n_q_proj, kHidden, 16);
        base_inv.wk = makeQOp(wk.desc, kv_dim, kHidden, 16);
        base_inv.wv = makeQOp(wv.desc, kv_dim, kHidden, 16);
        base_inv.Q_out = d_q.ptr;
        base_inv.fa_gate_out = d_gate.ptr;
        base_inv.K_out = d_k.ptr;
        base_inv.V_out = d_v.ptr;
        base_inv.q_norm_gamma = d_q_gamma.ptr;
        base_inv.k_norm_gamma = d_k_gamma.ptr;
        base_inv.qk_norm_eps = 1e-6f;
        base_inv.local_q_heads = c.local_q_heads;
        base_inv.local_kv_heads = c.local_kv_heads;
        base_inv.rotary_dim = 64;
        base_inv.rope_neg_log_theta = -std::log(1000000.0f);
        base_inv.scratch = d_scratch.ptr;
        base_inv.scratch_bytes = scratch_bytes;

        // 1) FP16 non-regression run (skip_k_rope = false)
        {
            auto inv_fp16 = base_inv;
            inv_fp16.skip_k_rope = false;
            inv_fp16.kv_is_q8_1 = false;
            inv_fp16.kv_keys_data = d_kv_k_fp16.ptr;
            inv_fp16.kv_values_data = d_kv_v_fp16.ptr;
            inv_fp16.kv_token_stride_bytes = static_cast<std::size_t>(kv_dim) * sizeof(std::uint16_t);
            inv_fp16.kv_head_stride_bytes = static_cast<std::size_t>(kHeadDim) * sizeof(std::uint16_t);

            vqsa::GroupedVerifierQSAPreAdmission adm{};
            ASSERT_EQ(vqsa::prepareROCmGroupedVerifierQSAPre(inv_fp16, kTestDeviceOrdinal, adm), hipSuccess);
            if (is_60cu_gfx9)
                EXPECT_EQ(adm.block_threads, c.expect_fast_1024 ? 1024u : 256u);

            d_scratch.zero(stream.stream);
            d_kv_k_fp16.fillByte(0xA5, stream.stream);
            d_kv_v_fp16.fillByte(0xA5, stream.stream);
            d_ring_head.upload({c.init_ring_head}, stream.stream);
            d_cached.upload({c.init_cached}, stream.stream);
            ASSERT_EQ(vqsa::launchROCmGroupedVerifierQSAPre(adm, stream.stream), hipSuccess);

            const auto h_k = d_k.download(stream.stream);
            const auto h_v = d_v.download(stream.stream);
            const auto h_kv_k = d_kv_k_fp16.download(stream.stream);
            const auto h_kv_v = d_kv_v_fp16.download(stream.stream);
            verifyFP16BitsExact(h_k, h_kv_k, c.live_rows, c.local_kv_heads, c.init_ring_head, kCap, std::string(c.label) + " FP16 K");
            verifyFP16BitsExact(h_v, h_kv_v, c.live_rows, c.local_kv_heads, c.init_ring_head, kCap, std::string(c.label) + " FP16 V");
        }

        // 2) Native Q8_1 Always-On Hadamard runs: FullHead (PostRotary K) & SplitNoPE64 (PreRotary K)
        for (const bool pre_rotary : {false, true})
        {
            const kh::KVHadamardBasis k_basis =
                pre_rotary ? kh::KVHadamardBasis::SplitNoPE64 : kh::KVHadamardBasis::FullHead;
            const kh::KVHadamardBasis v_basis = kh::KVHadamardBasis::FullHead;

            auto inv_q81 = base_inv;
            inv_q81.skip_k_rope = pre_rotary;
            inv_q81.kv_is_q8_1 = true;
            inv_q81.kv_k_hadamard_basis = k_basis;
            inv_q81.kv_v_hadamard_basis = v_basis;
            inv_q81.kv_keys_data = d_kv_k_q81.ptr;
            inv_q81.kv_values_data = d_kv_v_q81.ptr;
            constexpr std::size_t kQ81HeadBytes = kBlocksPerHead * sizeof(Q8_1Block);
            inv_q81.kv_head_stride_bytes = kQ81HeadBytes;
            inv_q81.kv_token_stride_bytes = static_cast<std::size_t>(c.local_kv_heads) * kQ81HeadBytes;

            vqsa::GroupedVerifierQSAPreAdmission adm{};
            ASSERT_EQ(vqsa::prepareROCmGroupedVerifierQSAPre(inv_q81, kTestDeviceOrdinal, adm), hipSuccess);
            if (is_60cu_gfx9)
                EXPECT_EQ(adm.block_threads, c.expect_fast_1024 ? 1024u : 256u);

            // Capture and replay twice through a real HIP graph with pre-poisoned KV buffers
            hipGraph_t graph = nullptr;
            hipGraphExec_t exec = nullptr;
            ASSERT_EQ(hipStreamBeginCapture(stream.stream, hipStreamCaptureModeThreadLocal), hipSuccess);
            ASSERT_EQ(vqsa::launchROCmGroupedVerifierQSAPre(adm, stream.stream), hipSuccess);
            ASSERT_EQ(hipStreamEndCapture(stream.stream, &graph), hipSuccess);
            ASSERT_EQ(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), hipSuccess);

            std::vector<Q8_1Block> first_k, first_v;
            for (int rep = 0; rep < 2; ++rep)
            {
                d_scratch.zero(stream.stream);
                d_kv_k_q81.fillByte(0xA5, stream.stream);
                d_kv_v_q81.fillByte(0xA5, stream.stream);
                d_ring_head.upload({c.init_ring_head}, stream.stream);
                d_cached.upload({c.init_cached}, stream.stream);
                ASSERT_EQ(hipGraphLaunch(exec, stream.stream), hipSuccess);

                const auto h_k = d_k.download(stream.stream);
                const auto h_v = d_v.download(stream.stream);
                const auto h_kv_k = d_kv_k_q81.download(stream.stream);
                const auto h_kv_v = d_kv_v_q81.download(stream.stream);
                const auto h_head_after = d_ring_head.download(stream.stream);
                const auto h_cached_after = d_cached.download(stream.stream);

                const std::string tag = std::string(c.label) + (pre_rotary ? "_SplitNoPE64" : "_FullHead");
                verifyQ81BlocksBitExact(h_k, h_kv_k, c.live_rows, c.local_kv_heads, c.init_ring_head, kCap, k_basis, 64, tag + "_K");
                verifyQ81BlocksBitExact(h_v, h_kv_v, c.live_rows, c.local_kv_heads, c.init_ring_head, kCap, v_basis, 0, tag + "_V");

                if (c.has_dense_kv_append)
                {
                    EXPECT_EQ(h_head_after[0], (c.init_ring_head + c.live_rows) % kCap) << tag;
                    EXPECT_EQ(h_cached_after[0], std::min(kCap, c.init_cached + c.live_rows)) << tag;
                }
                else
                {
                    EXPECT_EQ(h_head_after[0], c.init_ring_head) << tag;
                    EXPECT_EQ(h_cached_after[0], c.init_cached) << tag;
                }

                if (rep == 0)
                {
                    first_k = h_kv_k;
                    first_v = h_kv_v;
                }
                else
                {
                    ASSERT_EQ(std::memcmp(first_k.data(), h_kv_k.data(), first_k.size() * sizeof(Q8_1Block)), 0) << tag;
                    ASSERT_EQ(std::memcmp(first_v.data(), h_kv_v.data(), first_v.size() * sizeof(Q8_1Block)), 0) << tag;
                }
            }
            (void)hipGraphExecDestroy(exec);
            (void)hipGraphDestroy(graph);
        }
    }
}

TEST(ROCmRetainedQSAQ81Replay, RetainedM1QSA_PreAndPost_Q81Hadamard0ULP)
{
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count <= kTestDeviceOrdinal)
        GTEST_SKIP() << "No ROCm device available";
    ASSERT_EQ(hipSetDevice(kTestDeviceOrdinal), hipSuccess);
    if (!vqsa::supportsROCm60CUWave64GFX9InlinePeerPush(kTestDeviceOrdinal))
    {
        const auto &hw = llaminar2::rocmHardwareMetadata().at(kTestDeviceOrdinal);
        if (hw.native_wave_width != 64)
            GTEST_SKIP() << "ROCmRetainedQSA requires wave64 ROCm device";
    }

    ScopedHipStream stream;
    const DeviceId dev = DeviceId::rocm(kTestDeviceOrdinal);

    constexpr int kQHeads = 12;
    constexpr int kKVHeads = 1; // 12:1 GQA ratio required by rocmQwenSparseAttention
    constexpr int kCap = 32;
    constexpr int kInitCached = 8;
    constexpr int kInitHead = 8;

    const auto hc_dn = prepareMatrix("Q8_0", kLowRank, 4 * kHidden, 501, dev, "rqsa_q81_hc_dn");
    const auto hc_up = prepareMatrix("Q8_0", 4 * kHidden, kLowRank, 502, dev, "rqsa_q81_hc_up");
    const auto wq = prepareMatrix("Q8_0", kQHeads * 2 * kHeadDim, kHidden, 503, dev, "rqsa_q81_wq");
    const auto wk = prepareMatrix("Q8_0", kKVHeads * kHeadDim, kHidden, 504, dev, "rqsa_q81_wk");
    const auto wv = prepareMatrix("Q8_0", kKVHeads * kHeadDim, kHidden, 505, dev, "rqsa_q81_wv");
    const auto wo = prepareMatrix("Q8_0", kHidden, kQHeads * kHeadDim, 506, dev, "rqsa_q81_wo");

    DeviceBuf<float> d_trunk(4u * kHidden);
    d_trunk.upload(makeFloats(4u * kHidden, 601, 0.35f), stream.stream);
    DeviceBuf<float> d_hc_gamma(4u * kHidden);
    d_hc_gamma.upload(makeFloats(4u * kHidden, 602, 0.25f), stream.stream);
    DeviceBuf<float> d_norm_out(4u * kHidden), d_raw_dn(kLowRank), d_act_dn(kLowRank), d_logits(4u * kHidden), d_mixed(kHidden);
    DeviceBuf<std::int8_t> d_in_codes(4u * kHidden), d_pri_codes(kLowRank), d_res_codes(kLowRank);
    DeviceBuf<float> d_in_scales((4u * kHidden) / 32u), d_pri_scales(kLowRank / 32u), d_res_scales(kLowRank / 32u);
    DeviceBuf<float> d_down_partials(32u * kLowRank);
    DeviceBuf<float> d_q(kQHeads * kHeadDim), d_gate(kQHeads * kHeadDim);
    DeviceBuf<float> d_k(kKVHeads * kHeadDim), d_v(kKVHeads * kHeadDim);
    DeviceBuf<float> d_q_gamma(kHeadDim), d_k_gamma(kHeadDim);
    d_q_gamma.upload(makeFloats(kHeadDim, 603, 0.5f), stream.stream);
    d_k_gamma.upload(makeFloats(kHeadDim, 604, 0.5f), stream.stream);
    DeviceBuf<std::uint16_t> d_qsa_key_bf16(128u * kHidden);
    d_qsa_key_bf16.upload(makeBF16(128u * kHidden, 605, 0.1f), stream.stream);
    DeviceBuf<float> d_raw_key(128u);

    DeviceBuf<std::int32_t> d_pos(1), d_ring_head(1), d_cached(1);
    d_pos.upload({kInitCached}, stream.stream);
    DeviceBuf<qwen4exp::QwenSparseReplay> d_replay(1);
    DeviceBuf<attention::AttentionDeviceParams> d_row_params(1);
    DeviceBuf<std::uint8_t> d_scratch(rqsa::retainedROCmQSAScratchBytes());

    constexpr std::size_t kQ81HeadBytes = kBlocksPerHead * sizeof(Q8_1Block);
    DeviceBuf<Q8_1Block> d_kv_k(static_cast<std::size_t>(kCap) * kKVHeads * kBlocksPerHead);
    DeviceBuf<Q8_1Block> d_kv_v(static_cast<std::size_t>(kCap) * kKVHeads * kBlocksPerHead);

    // 1) Test M=1 ROCmRetainedQSAPreAttention for both FullHead and SplitNoPE64
    for (const bool pre_rotary : {false, true})
    {
        const kh::KVHadamardBasis k_basis =
            pre_rotary ? kh::KVHadamardBasis::SplitNoPE64 : kh::KVHadamardBasis::FullHead;
        const kh::KVHadamardBasis v_basis = kh::KVHadamardBasis::FullHead;

        const auto rows_one = DeviceRowRange::fullyActive(1);
        qwen4exp::BranchRMSNormArgs norm_args{
            .extent = {1, nullptr},
            .hidden = kHidden,
            .epsilon = 1e-6f,
            .input = d_trunk.ptr,
            .gain = d_hc_gamma.ptr,
            .output = d_norm_out.ptr};
        GPUHCDownOutputView pub_view{
            .rows = rows_one,
            .columns = kLowRank,
            .activated = d_act_dn.ptr,
            .primary = d_in_codes.ptr,
            .residual = d_res_codes.ptr,
            .primaryScales = d_in_scales.ptr,
            .residualScales = d_res_scales.ptr};
        rocm::PersistentHCReadArgs hc_args{
            .norm = norm_args,
            .down_weights = {},
            .input_codes = d_in_codes.ptr,
            .input_scales = d_in_scales.ptr,
            .down_partials = d_down_partials.ptr,
            .raw_down = d_raw_dn.ptr,
            .publication = pub_view,
            .up = {{}, rows_one, Q8ResidualQuantizerPolicy::ROCmFiniteHalfNativeReciprocal,
                   d_act_dn.ptr, d_logits.ptr, d_in_codes.ptr, d_res_codes.ptr,
                   d_in_scales.ptr, d_res_scales.ptr},
            .mixed = d_mixed.ptr,
            .injection = {nullptr, nullptr, rows_one, 8},
            .partitions = 0,
            .grid_policy = rocm::PersistentHCGridPolicy::OnePerProcessor};
        rocm::resolvePersistentHCReadSources(hc_args, *hc_dn.prepared.kernel, *hc_up.prepared.kernel, nullptr);

        rocm::FullNativeHCFFNPrefixArgs prefix_args{
            .hc = hc_args,
            .write = {},
            .barrier_state = nullptr,
            .output_demand = FullNativeHCFFNOutputDemand::none()};
        rqsa::ROCmRetainedQSAPreInvocation pre_inv{.prefix = prefix_args};

        pre_inv.wq = {wq.desc, nullptr, 16};
        pre_inv.wk = {wk.desc, d_k.ptr, 16};
        pre_inv.wv = {wv.desc, d_v.ptr, 16};
        pre_inv.qsa_key.format = rqsa::ROCmRetainedQSAIndexerFormat::BF16;
        pre_inv.qsa_key.floating_weights = d_qsa_key_bf16.ptr;
        pre_inv.qsa_key.floating_output = d_raw_key.ptr;
        pre_inv.qsa_key.n = 128;

        pre_inv.Q = d_q.ptr;
        pre_inv.fa_gate = d_gate.ptr;
        pre_inv.q_norm_gamma = d_q_gamma.ptr;
        pre_inv.k_norm_gamma = d_k_gamma.ptr;
        pre_inv.qk_norm_eps = 1e-6f;
        pre_inv.local_q_heads = kQHeads;
        pre_inv.local_kv_heads = kKVHeads;
        pre_inv.rotary_dim = 64;
        pre_inv.rope_neg_log_theta = -std::log(1000000.0f);
        pre_inv.skip_k_rope = pre_rotary;
        pre_inv.position_ids_device = d_pos.ptr;
        pre_inv.d_ring_head = d_ring_head.ptr;
        pre_inv.d_cached_tokens = d_cached.ptr;
        pre_inv.kv_token_capacity = kCap;
        pre_inv.kv_keys_data = d_kv_k.ptr;
        pre_inv.kv_values_data = d_kv_v.ptr;
        pre_inv.kv_token_stride_bytes = static_cast<std::size_t>(kKVHeads) * kQ81HeadBytes;
        pre_inv.kv_head_stride_bytes = kQ81HeadBytes;
        pre_inv.kv_is_q8_1 = true;
        pre_inv.kv_k_hadamard_basis = k_basis;
        pre_inv.kv_v_hadamard_basis = v_basis;
        pre_inv.replay_out = d_replay.ptr;
        pre_inv.row_params_out = d_row_params.ptr;
        pre_inv.scratch = d_scratch.ptr;
        pre_inv.scratch_bytes = d_scratch.count;
        pre_inv.has_previous_write = false;
        pre_inv.reserve_coresidency = false;

        rqsa::ROCmRetainedQSAPreAdmission pre_adm{.invocation = pre_inv};
        ASSERT_EQ(rqsa::prepareROCmRetainedQSAPreAttention(pre_inv, kTestDeviceOrdinal, pre_adm), hipSuccess);

        d_scratch.zero(stream.stream);
        d_kv_k.fillByte(0xA5, stream.stream);
        d_kv_v.fillByte(0xA5, stream.stream);
        d_ring_head.upload({kInitHead}, stream.stream);
        d_cached.upload({kInitCached}, stream.stream);
        ASSERT_EQ(rqsa::launchROCmRetainedQSAPreAttention(pre_adm, stream.stream), hipSuccess);

        const auto h_k = d_k.download(stream.stream);
        const auto h_v = d_v.download(stream.stream);
        const auto h_kv_k = d_kv_k.download(stream.stream);
        const auto h_kv_v = d_kv_v.download(stream.stream);
        const auto h_head_after = d_ring_head.download(stream.stream);
        const auto h_cached_after = d_cached.download(stream.stream);

        const std::string tag = pre_rotary ? "RetainedM1_SplitNoPE64" : "RetainedM1_FullHead";
        verifyQ81BlocksBitExact(h_k, h_kv_k, 1, kKVHeads, kInitHead, kCap, k_basis, 64, tag + "_K");
        verifyQ81BlocksBitExact(h_v, h_kv_v, 1, kKVHeads, kInitHead, kCap, v_basis, 0, tag + "_V");
        EXPECT_EQ(h_head_after[0], (kInitHead + 1) % kCap) << tag;
        EXPECT_EQ(h_cached_after[0], kInitCached + 1) << tag;
    }

    // 2) Test M=1 rocmQwenSparseAttention (Q8_1 FullHead) + ROCmRetainedQSAPostAttention
    {
        // Populate ring slots [0..kInitCached] with canonical Q8_1 FullHead blocks
        std::vector<Q8_1Block> h_ring_k(static_cast<std::size_t>(kCap) * kKVHeads * kBlocksPerHead);
        std::vector<Q8_1Block> h_ring_v(static_cast<std::size_t>(kCap) * kKVHeads * kBlocksPerHead);
        const auto raw_k_all = makeFloats(static_cast<std::size_t>(kInitCached + 1) * kKVHeads * kHeadDim, 701, 0.4f);
        const auto raw_v_all = makeFloats(static_cast<std::size_t>(kInitCached + 1) * kKVHeads * kHeadDim, 702, 0.4f);
        std::vector<float> scratch(kHeadDim);
        for (int t = 0; t <= kInitCached; ++t)
        {
            const std::size_t f_off = static_cast<std::size_t>(t) * kHeadDim;
            const std::size_t b_off = static_cast<std::size_t>(t) * kBlocksPerHead;
            kh::quantizeHeadToQ81Host(raw_k_all.data() + f_off, h_ring_k.data() + b_off, scratch.data(), kHeadDim, kh::KVHadamardBasis::FullHead, 0);
            kh::quantizeHeadToQ81Host(raw_v_all.data() + f_off, h_ring_v.data() + b_off, scratch.data(), kHeadDim, kh::KVHadamardBasis::FullHead, 0);
        }
        d_kv_k.upload(h_ring_k, stream.stream);
        d_kv_v.upload(h_ring_v, stream.stream);

        const auto h_q = makeFloats(kQHeads * kHeadDim, 703, 0.35f);
        const auto h_gate = makeFloats(kQHeads * kHeadDim, 704, 0.5f);
        d_q.upload(h_q, stream.stream);
        d_gate.upload(h_gate, stream.stream);

        qwen4exp::QwenSparseReplay h_rep{kInitCached, 1, 0};
        d_replay.upload({h_rep}, stream.stream);
        DeviceBuf<std::int32_t> d_sel(2051), d_sel_cnt(1);
        std::vector<std::int32_t> h_sel(2051, 0);
        for (int t = 0; t <= kInitCached; ++t)
            h_sel[static_cast<std::size_t>(t)] = t;
        d_sel.upload(h_sel, stream.stream);
        d_sel_cnt.upload({kInitCached + 1}, stream.stream);

        DeviceBuf<float> d_attn_out(kQHeads * kHeadDim), d_attn_ref(kQHeads * kHeadDim), d_wo_out(kHidden);
        DeviceBuf<qwen4exp::QwenSparseAttentionPartial> d_partials(static_cast<std::size_t>(kQHeads) * 8u);

        qwen4exp::QwenSparseAttention attn{};
        attn.replay = d_replay.ptr;
        attn.query = d_q.ptr;
        attn.selected = d_sel.ptr;
        attn.selected_count = d_sel_cnt.ptr;
        attn.output = d_attn_ref.ptr;
        attn.gpu_partials = d_partials.ptr;
        attn.row_capacity = 1;
        attn.token_capacity = kCap;
        attn.query_heads = kQHeads;
        attn.kv_heads = kKVHeads;
        attn.arithmetic = qwen4exp::QwenSparseAttentionArithmetic::FixedFP32;
        attn.kv.addressing = qwen4exp::QwenSparseKVAddressing::Contiguous;
        attn.kv.keys.data = d_kv_k.ptr;
        attn.kv.keys.codec = TensorType::Q8_1;
        attn.kv.keys.layout = qwen4exp::QwenSparseNativeLayout::TokenMajor;
        attn.kv.keys.token_stride_bytes = kKVHeads * kQ81HeadBytes;
        attn.kv.keys.head_stride_bytes = kQ81HeadBytes;
        attn.kv.keys.q81_hadamard_basis = kh::KVHadamardBasis::FullHead;
        attn.kv.values = attn.kv.keys;
        attn.kv.values.data = d_kv_v.ptr;

        // First run standalone rocmQwenSparseAttention to get exact ungated attention output
        qwen4exp::rocmQwenSparseAttention(attn, stream.stream);
        const auto h_attn_ungated = d_attn_ref.download(stream.stream);

        // Now run full Q8_1 RetainedM1 Post path: rocmQwenSparseAttention + ROCmRetainedQSAPostAttention
        attn.output = d_attn_out.ptr;
        qwen4exp::QwenSparsePartialCommit commit_args{
            .replay = nullptr,
            .prior_partial = nullptr,
            .raw_keys = nullptr,
            .acceptance = AcceptedRequestPrefixes::fixed(DeviceRequestRowRanges::fullyActive(1), 1),
            .partial_keys = nullptr};
        rqsa::ROCmRetainedQSAPostInvocation post_inv{
            .attention = attn,
            .commit = commit_args,
            .has_commit = false,
            .fa_gate = d_gate.ptr,
            .wo = {wo.desc, d_wo_out.ptr, 16},
            .scratch = d_scratch.ptr,
            .scratch_bytes = d_scratch.count,
            .reserve_coresidency = false};

        rqsa::ROCmRetainedQSAPostAdmission post_adm{.invocation = post_inv};
        ASSERT_EQ(rqsa::prepareROCmRetainedQSAPostAttention(post_inv, kTestDeviceOrdinal, post_adm), hipSuccess);

        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        ASSERT_EQ(hipStreamBeginCapture(stream.stream, hipStreamCaptureModeThreadLocal), hipSuccess);
        qwen4exp::rocmQwenSparseAttention(post_adm.invocation.attention, stream.stream);
        ASSERT_EQ(rqsa::launchROCmRetainedQSAPostAttention(post_adm, stream.stream), hipSuccess);
        ASSERT_EQ(hipStreamEndCapture(stream.stream, &graph), hipSuccess);
        ASSERT_EQ(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), hipSuccess);

        std::vector<float> first_wo;
        for (int rep = 0; rep < 2; ++rep)
        {
            d_scratch.zero(stream.stream);
            d_attn_out.fillByte(0xA5, stream.stream);
            d_wo_out.fillByte(0xA5, stream.stream);
            ASSERT_EQ(hipGraphLaunch(exec, stream.stream), hipSuccess);

            const auto h_gated_actual = d_attn_out.download(stream.stream);
            const auto h_wo_actual = d_wo_out.download(stream.stream);
            for (std::size_t i = 0; i < h_attn_ungated.size(); ++i)
            {
                const float sig = 1.0f / (1.0f + std::exp(-h_gate[i]));
                const float expected = sig * h_attn_ungated[i];
                EXPECT_NEAR(h_gated_actual[i], expected, 1e-6f) << "gated elem=" << i;
            }
            bool any_nonzero = false;
            for (float x : h_wo_actual)
            {
                ASSERT_TRUE(std::isfinite(x));
                if (x != 0.0f)
                    any_nonzero = true;
            }
            EXPECT_TRUE(any_nonzero);
            if (rep == 0)
                first_wo = h_wo_actual;
            else
                ASSERT_EQ(std::memcmp(first_wo.data(), h_wo_actual.data(), first_wo.size() * sizeof(float)), 0);
        }
        (void)hipGraphExecDestroy(exec);
        (void)hipGraphDestroy(graph);
    }
}

TEST(ROCmRetainedQSAQ81Replay, Qwen4_35B_StandardM1CursorAdvanceAndGQA8Replay)
{
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count <= kTestDeviceOrdinal)
        GTEST_SKIP() << "No ROCm device available";
    ASSERT_EQ(hipSetDevice(kTestDeviceOrdinal), hipSuccess);
    ScopedHipStream stream;
    const DeviceId dev = DeviceId::rocm(kTestDeviceOrdinal);

    constexpr int kQ4Hidden = 2048;
    constexpr int kQ4LowRank = 256;
    constexpr int kCap = 32;
    constexpr int kInitHead = 5;
    constexpr int kInitCached = 5;
    constexpr std::size_t kQ81HeadBytes = kBlocksPerHead * sizeof(Q8_1Block);
    const bool is_60cu_gfx9 = vqsa::supportsROCm60CUWave64GFX9InlinePeerPush(kTestDeviceOrdinal);

    const auto hc_dn_q8 = prepareMatrix("Q8_0", kQ4LowRank, 4 * kQ4Hidden, 801, dev, "q4_qsa_hc_dn_q8");
    const auto hc_up_q8 = prepareMatrix("Q8_0", 4 * kQ4Hidden, kQ4LowRank, 802, dev, "q4_qsa_hc_up_q8");
    const auto hc_dn_q5 = prepareMatrix("Q5_K", kQ4LowRank, 4 * kQ4Hidden, 803, dev, "q4_qsa_hc_dn_q5");
    const auto hc_up_q5 = prepareMatrix("Q5_K", 4 * kQ4Hidden, kQ4LowRank, 804, dev, "q4_qsa_hc_up_q5");
    const auto hc_dn_q40 = prepareMatrix("Q4_0", kQ4LowRank, 4 * kQ4Hidden, 805, dev, "q4_qsa_hc_dn_q40");
    const auto hc_up_q40 = prepareMatrix("Q4_0", 4 * kQ4Hidden, kQ4LowRank, 806, dev, "q4_qsa_hc_up_q40");

    DeviceBuf<float> d_hc_gamma(4u * kQ4Hidden);
    d_hc_gamma.upload(makeFloats(4u * kQ4Hidden, 811, 0.2f), stream.stream);
    DeviceBuf<float> d_q_gamma(kHeadDim), d_k_gamma(kHeadDim);
    d_q_gamma.upload(makeFloats(kHeadDim, 812, 0.5f), stream.stream);
    d_k_gamma.upload(makeFloats(kHeadDim, 813, 0.5f), stream.stream);
    DeviceBuf<std::uint16_t> d_qsa_key_bf16(128u * kQ4Hidden);
    d_qsa_key_bf16.upload(makeBF16(128u * kQ4Hidden, 814, 0.1f), stream.stream);

    struct Q4Case
    {
        const char *label;
        const char *qkv_fmt;
        int row_capacity;
        int live_rows;
        int local_q_heads;
        int local_kv_heads;
        bool advance_cursors;
        bool expect_fast_1024;
    };

    const Q4Case cases[] = {
        // M=1 Standard QSA decode with has_qsa_indexer=true must advance ring_head & cached_tokens
        // across repeated captured launches on Compact1 (TP1 & TP4), Pre1024 (Q8_0 & Q5_K), and ShardGen (Q4_0).
        {"Q4_35B_TP1_Compact1_Q8_M1_Standard",  "Q8_0", 1, 1, 16, 2, true,  true},
        {"Q4_35B_TP4_Compact1_Q8_M1_Standard",  "Q8_0", 1, 1, 4,  1, true,  true},
        {"Q4_35B_TP2_Pre1024_Q8_M1_Standard",   "Q8_0", 1, 1, 8,  1, true,  true},
        {"Q4_35B_TP2_Pre1024_Q5K_M1_Standard",  "Q5_K", 1, 1, 8,  1, true,  true},
        // M=2 DecodeEquivalentVerifier leaves cursors unmodified.
        {"Q4_35B_TP2_Pre1024_Q5K_M2_Verifier",  "Q5_K", 2, 2, 8,  1, false, true},
        // Unspecialized codebook exercises ShardGen (256-thread) cursor advance.
        {"Q4_35B_TP2_ShardGen_Q40_M1_Standard", "Q4_0", 1, 1, 8,  1, true,  false},
    };

    uint32_t seed_base = 850;
    for (const auto &c : cases)
    {
        SCOPED_TRACE(c.label);
        const int M = c.row_capacity;
        const int n_q_proj = c.local_q_heads * 2 * kHeadDim;
        const int feature_dim = c.local_q_heads * kHeadDim;
        const int kv_dim = c.local_kv_heads * kHeadDim;
        const bool use_q5 = (std::string_view(c.qkv_fmt) == "Q5_K");
        const bool use_q40 = (std::string_view(c.qkv_fmt) == "Q4_0");
        const auto &hc_dn = use_q5 ? hc_dn_q5 : (use_q40 ? hc_dn_q40 : hc_dn_q8);
        const auto &hc_up = use_q5 ? hc_up_q5 : (use_q40 ? hc_up_q40 : hc_up_q8);

        const auto wq = prepareMatrix(c.qkv_fmt, n_q_proj, kQ4Hidden, seed_base + 1, dev, std::string(c.label) + "_wq");
        const auto wk = prepareMatrix(c.qkv_fmt, kv_dim, kQ4Hidden, seed_base + 2, dev, std::string(c.label) + "_wk");
        const auto wv = prepareMatrix(c.qkv_fmt, kv_dim, kQ4Hidden, seed_base + 3, dev, std::string(c.label) + "_wv");
        seed_base += 10;

        DeviceBuf<float> d_trunk(static_cast<std::size_t>(M) * 4u * kQ4Hidden);
        DeviceBuf<float> d_norm_out(static_cast<std::size_t>(M) * 4u * kQ4Hidden);
        DeviceBuf<float> d_raw_dn(static_cast<std::size_t>(M) * kQ4LowRank);
        DeviceBuf<float> d_act_dn(static_cast<std::size_t>(M) * kQ4LowRank);
        DeviceBuf<float> d_read_logits(static_cast<std::size_t>(M) * 4u * kQ4Hidden);
        DeviceBuf<float> d_mixed(static_cast<std::size_t>(M) * kQ4Hidden);
        DeviceBuf<float> d_q(static_cast<std::size_t>(M) * feature_dim);
        DeviceBuf<float> d_gate(static_cast<std::size_t>(M) * feature_dim);
        DeviceBuf<float> d_k(static_cast<std::size_t>(M) * kv_dim);
        DeviceBuf<float> d_v(static_cast<std::size_t>(M) * kv_dim);
        DeviceBuf<float> d_raw_key(static_cast<std::size_t>(M) * 128u);

        DeviceBuf<std::int32_t> d_live(1), d_pos(static_cast<std::size_t>(M));
        d_live.upload({c.live_rows}, stream.stream);
        DeviceBuf<std::int32_t> d_ring_head(1), d_cached(1);
        DeviceBuf<qwen4exp::QwenSparseReplay> d_replay(1);
        DeviceBuf<attention::AttentionDeviceParams> d_row_params(static_cast<std::size_t>(M));

        const std::size_t scratch_bytes = vqsa::groupedVerifierQSAPreScratchBytes(M, kQ4Hidden, kQ4LowRank);
        DeviceBuf<std::uint8_t> d_scratch(scratch_bytes);
        DeviceBuf<Q8_1Block> d_kv_k_q81(static_cast<std::size_t>(kCap) * c.local_kv_heads * kBlocksPerHead);
        DeviceBuf<Q8_1Block> d_kv_v_q81(static_cast<std::size_t>(kCap) * c.local_kv_heads * kBlocksPerHead);

        vqsa::GroupedVerifierQSAPreInvocation inv{};
        inv.row_capacity = M;
        inv.live_rows = d_live.ptr;
        inv.hc.has_previous_write = false;
        inv.hc.trunk_out = d_trunk.ptr;
        inv.hc.norm_gain = d_hc_gamma.ptr;
        inv.hc.normalized_out = d_norm_out.ptr;
        inv.hc.hc_down = makeQOp(hc_dn.desc, kQ4LowRank, 4 * kQ4Hidden, 16);
        inv.hc.raw_down_out = d_raw_dn.ptr;
        inv.hc.activated_down_out = d_act_dn.ptr;
        inv.hc.hc_up = makeQOp(hc_up.desc, 4 * kQ4Hidden, kQ4LowRank, 1);
        inv.hc.read_logits_out = d_read_logits.ptr;
        inv.hc.mixed_out = d_mixed.ptr;
        inv.hc.hidden = kQ4Hidden;
        inv.hc.low_rank = kQ4LowRank;
        inv.hc.hc_eps = 1e-6f;
        inv.hc.optional_read_logits_omittable = true;

        inv.has_qsa_indexer = true;
        inv.has_dense_kv_append = false;
        inv.d_ring_head = d_ring_head.ptr;
        inv.d_cached_tokens = d_cached.ptr;
        if (c.advance_cursors)
        {
            inv.d_ring_head_mut = d_ring_head.ptr;
            inv.d_cached_tokens_mut = d_cached.ptr;
        }
        inv.position_ids_device = d_pos.ptr;
        inv.kv_token_capacity = kCap;
        inv.replay_out = d_replay.ptr;
        inv.row_params_out = d_row_params.ptr;
        inv.qsa_key = makeBF16Op(d_qsa_key_bf16.ptr, 128, kQ4Hidden);
        inv.raw_key_out = d_raw_key.ptr;
        inv.wq = makeQOp(wq.desc, n_q_proj, kQ4Hidden, 16);
        inv.wk = makeQOp(wk.desc, kv_dim, kQ4Hidden, 16);
        inv.wv = makeQOp(wv.desc, kv_dim, kQ4Hidden, 16);
        inv.Q_out = d_q.ptr;
        inv.fa_gate_out = d_gate.ptr;
        inv.K_out = d_k.ptr;
        inv.V_out = d_v.ptr;
        inv.q_norm_gamma = d_q_gamma.ptr;
        inv.k_norm_gamma = d_k_gamma.ptr;
        inv.qk_norm_eps = 1e-6f;
        inv.local_q_heads = c.local_q_heads;
        inv.local_kv_heads = c.local_kv_heads;
        inv.rotary_dim = 64;
        inv.rope_neg_log_theta = -std::log(1000000.0f);
        inv.skip_k_rope = false;
        inv.kv_is_q8_1 = true;
        inv.kv_k_hadamard_basis = kh::KVHadamardBasis::FullHead;
        inv.kv_v_hadamard_basis = kh::KVHadamardBasis::FullHead;
        inv.kv_keys_data = d_kv_k_q81.ptr;
        inv.kv_values_data = d_kv_v_q81.ptr;
        inv.kv_head_stride_bytes = kQ81HeadBytes;
        inv.kv_token_stride_bytes = static_cast<std::size_t>(c.local_kv_heads) * kQ81HeadBytes;
        inv.scratch = d_scratch.ptr;
        inv.scratch_bytes = scratch_bytes;

        vqsa::GroupedVerifierQSAPreAdmission adm{};
        ASSERT_EQ(vqsa::prepareROCmGroupedVerifierQSAPre(inv, kTestDeviceOrdinal, adm), hipSuccess);
        if (is_60cu_gfx9)
            EXPECT_EQ(adm.block_threads, c.expect_fast_1024 ? 1024u : 256u);

        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        ASSERT_EQ(hipStreamBeginCapture(stream.stream, hipStreamCaptureModeThreadLocal), hipSuccess);
        ASSERT_EQ(vqsa::launchROCmGroupedVerifierQSAPre(adm, stream.stream), hipSuccess);
        ASSERT_EQ(hipStreamEndCapture(stream.stream, &graph), hipSuccess);
        ASSERT_EQ(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), hipSuccess);

        d_kv_k_q81.fillByte(0xA5, stream.stream);
        d_kv_v_q81.fillByte(0xA5, stream.stream);
        d_ring_head.upload({kInitHead}, stream.stream);
        d_cached.upload({kInitCached}, stream.stream);

        const int steps = c.advance_cursors ? 3 : 1;
        std::vector<std::vector<float>> step_k(static_cast<std::size_t>(steps));
        std::vector<std::vector<float>> step_v(static_cast<std::size_t>(steps));
        for (int step = 0; step < steps; ++step)
        {
            d_scratch.zero(stream.stream);
            d_trunk.upload(makeFloats(d_trunk.count, seed_base + 100u + static_cast<uint32_t>(step), 0.35f), stream.stream);
            std::vector<std::int32_t> h_pos(static_cast<std::size_t>(M));
            for (int r = 0; r < M; ++r)
                h_pos[static_cast<std::size_t>(r)] = kInitCached + step + r;
            d_pos.upload(h_pos, stream.stream);

            ASSERT_EQ(hipGraphLaunch(exec, stream.stream), hipSuccess);
            step_k[static_cast<std::size_t>(step)] = d_k.download(stream.stream);
            step_v[static_cast<std::size_t>(step)] = d_v.download(stream.stream);
            const auto h_head_after = d_ring_head.download(stream.stream);
            const auto h_cached_after = d_cached.download(stream.stream);
            if (c.advance_cursors)
            {
                EXPECT_EQ(h_head_after[0], (kInitHead + step + 1) % kCap) << c.label << " step=" << step;
                EXPECT_EQ(h_cached_after[0], kInitCached + step + 1) << c.label << " step=" << step;
            }
            else
            {
                EXPECT_EQ(h_head_after[0], kInitHead) << c.label;
                EXPECT_EQ(h_cached_after[0], kInitCached) << c.label;
            }
        }
        const auto h_kv_k = d_kv_k_q81.download(stream.stream);
        const auto h_kv_v = d_kv_v_q81.download(stream.stream);
        for (int step = 0; step < steps; ++step)
        {
            const int expected_slot = (kInitHead + step) % kCap;
            verifyQ81BlocksBitExact(step_k[static_cast<std::size_t>(step)], h_kv_k, c.live_rows, c.local_kv_heads,
                                    expected_slot, kCap, kh::KVHadamardBasis::FullHead, 64,
                                    std::string(c.label) + "_step" + std::to_string(step) + "_K");
            verifyQ81BlocksBitExact(step_v[static_cast<std::size_t>(step)], h_kv_v, c.live_rows, c.local_kv_heads,
                                    expected_slot, kCap, kh::KVHadamardBasis::FullHead, 0,
                                    std::string(c.label) + "_step" + std::to_string(step) + "_V");
        }
        (void)hipGraphExecDestroy(exec);
        (void)hipGraphDestroy(graph);
    }

    // Verify rocmQwenSparseAttention at Qwen4-35B GQA 8:1 (16Q/2KV and 8Q/1KV) for both FP16 & Q8_1 FullHead.
    for (const int kv_heads : {1, 2})
    {
        const int q_heads = kv_heads * 8;
        constexpr int kTokens = 12;
        const auto h_q = makeFloats(static_cast<std::size_t>(q_heads) * kHeadDim, 910u + kv_heads, 0.35f);
        const auto h_k = makeFloats(static_cast<std::size_t>(kTokens) * kv_heads * kHeadDim, 920u + kv_heads, 0.35f);
        const auto h_v = makeFloats(static_cast<std::size_t>(kTokens) * kv_heads * kHeadDim, 930u + kv_heads, 0.35f);

        DeviceBuf<float> d_q(h_q.size()), d_out(h_q.size());
        d_q.upload(h_q, stream.stream);
        DeviceBuf<qwen4exp::QwenSparseReplay> d_replay(1);
        d_replay.upload({qwen4exp::QwenSparseReplay{kTokens - 1, 1, 0}}, stream.stream);
        DeviceBuf<std::int32_t> d_sel(2051), d_sel_cnt(1);
        std::vector<std::int32_t> h_sel(2051, 0);
        for (int t = 0; t < kTokens; ++t)
            h_sel[static_cast<std::size_t>(t)] = t;
        d_sel.upload(h_sel, stream.stream);
        d_sel_cnt.upload({kTokens}, stream.stream);
        DeviceBuf<qwen4exp::QwenSparseAttentionPartial> d_partials(static_cast<std::size_t>(q_heads) * 8u);

        // Compute exact FP64 softmax reference directly from dequantized FP16 K/V
        std::vector<std::uint16_t> h_k_fp16(h_k.size()), h_v_fp16(h_v.size());
        std::vector<float> h_k_ref(h_k.size()), h_v_ref(h_v.size());
        for (std::size_t i = 0; i < h_k.size(); ++i)
        {
            h_k_fp16[i] = kh::encodeHalfRN(h_k[i]);
            h_v_fp16[i] = kh::encodeHalfRN(h_v[i]);
            __half hk{}, hv{};
            std::memcpy(&hk, &h_k_fp16[i], sizeof(hk));
            std::memcpy(&hv, &h_v_fp16[i], sizeof(hv));
            h_k_ref[i] = __half2float(hk);
            h_v_ref[i] = __half2float(hv);
        }
        std::vector<float> ref_out(h_q.size(), 0.0f);
        const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(kHeadDim));
        for (int qh = 0; qh < q_heads; ++qh)
        {
            const int kh_idx = qh / 8;
            std::vector<double> scores(kTokens, 0.0);
            double max_s = -1e30;
            for (int t = 0; t < kTokens; ++t)
            {
                double dot = 0.0;
                for (int d = 0; d < kHeadDim; ++d)
                    dot += static_cast<double>(h_q[static_cast<std::size_t>(qh) * kHeadDim + d]) *
                           static_cast<double>(h_k_ref[(static_cast<std::size_t>(t) * kv_heads + kh_idx) * kHeadDim + d]);
                scores[static_cast<std::size_t>(t)] = dot * inv_sqrt_d;
                max_s = std::max(max_s, scores[static_cast<std::size_t>(t)]);
            }
            double denom = 0.0;
            for (int t = 0; t < kTokens; ++t)
            {
                scores[static_cast<std::size_t>(t)] = std::exp(scores[static_cast<std::size_t>(t)] - max_s);
                denom += scores[static_cast<std::size_t>(t)];
            }
            for (int d = 0; d < kHeadDim; ++d)
            {
                double acc = 0.0;
                for (int t = 0; t < kTokens; ++t)
                    acc += (scores[static_cast<std::size_t>(t)] / denom) *
                           static_cast<double>(h_v_ref[(static_cast<std::size_t>(t) * kv_heads + kh_idx) * kHeadDim + d]);
                ref_out[static_cast<std::size_t>(qh) * kHeadDim + d] = static_cast<float>(acc);
            }
        }

        // FP16 path
        {
            DeviceBuf<std::uint16_t> d_k16(h_k_fp16.size()), d_v16(h_v_fp16.size());
            d_k16.upload(h_k_fp16, stream.stream);
            d_v16.upload(h_v_fp16, stream.stream);
            qwen4exp::QwenSparseAttention attn{};
            attn.replay = d_replay.ptr;
            attn.query = d_q.ptr;
            attn.selected = d_sel.ptr;
            attn.selected_count = d_sel_cnt.ptr;
            attn.output = d_out.ptr;
            attn.gpu_partials = d_partials.ptr;
            attn.row_capacity = 1;
            attn.token_capacity = kTokens;
            attn.query_heads = q_heads;
            attn.kv_heads = kv_heads;
            attn.gqa_group_size = 8;
            attn.arithmetic = qwen4exp::QwenSparseAttentionArithmetic::FixedFP32;
            attn.kv.addressing = qwen4exp::QwenSparseKVAddressing::Contiguous;
            attn.kv.keys.data = d_k16.ptr;
            attn.kv.keys.codec = TensorType::FP16;
            attn.kv.keys.layout = qwen4exp::QwenSparseNativeLayout::TokenMajor;
            attn.kv.keys.token_stride_bytes = static_cast<std::size_t>(kv_heads) * kHeadDim * sizeof(std::uint16_t);
            attn.kv.keys.head_stride_bytes = kHeadDim * sizeof(std::uint16_t);
            attn.kv.values = attn.kv.keys;
            attn.kv.values.data = d_v16.ptr;

            d_out.zero(stream.stream);
            qwen4exp::rocmQwenSparseAttention(attn, stream.stream);
            const auto got = d_out.download(stream.stream);
            for (std::size_t i = 0; i < got.size(); ++i)
                EXPECT_NEAR(got[i], ref_out[i], 2e-4f) << "FP16 gqa=8 kv=" << kv_heads << " i=" << i;
        }

        // Q8_1 FullHead path
        {
            std::vector<Q8_1Block> h_kq8(static_cast<std::size_t>(kTokens) * kv_heads * kBlocksPerHead);
            std::vector<Q8_1Block> h_vq8(static_cast<std::size_t>(kTokens) * kv_heads * kBlocksPerHead);
            std::vector<float> scratch(kHeadDim);
            for (int t = 0; t < kTokens; ++t)
            {
                for (int kh_idx = 0; kh_idx < kv_heads; ++kh_idx)
                {
                    const std::size_t f_off = (static_cast<std::size_t>(t) * kv_heads + kh_idx) * kHeadDim;
                    const std::size_t b_off = (static_cast<std::size_t>(t) * kv_heads + kh_idx) * kBlocksPerHead;
                    kh::quantizeHeadToQ81Host(h_k.data() + f_off, h_kq8.data() + b_off, scratch.data(), kHeadDim, kh::KVHadamardBasis::FullHead, 0);
                    kh::quantizeHeadToQ81Host(h_v.data() + f_off, h_vq8.data() + b_off, scratch.data(), kHeadDim, kh::KVHadamardBasis::FullHead, 0);
                }
            }
            DeviceBuf<Q8_1Block> d_kq8(h_kq8.size()), d_vq8(h_vq8.size());
            d_kq8.upload(h_kq8, stream.stream);
            d_vq8.upload(h_vq8, stream.stream);

            qwen4exp::QwenSparseAttention attn{};
            attn.replay = d_replay.ptr;
            attn.query = d_q.ptr;
            attn.selected = d_sel.ptr;
            attn.selected_count = d_sel_cnt.ptr;
            attn.output = d_out.ptr;
            attn.gpu_partials = d_partials.ptr;
            attn.row_capacity = 1;
            attn.token_capacity = kTokens;
            attn.query_heads = q_heads;
            attn.kv_heads = kv_heads;
            attn.gqa_group_size = 8;
            attn.arithmetic = qwen4exp::QwenSparseAttentionArithmetic::FixedFP32;
            attn.kv.addressing = qwen4exp::QwenSparseKVAddressing::Contiguous;
            attn.kv.keys.data = d_kq8.ptr;
            attn.kv.keys.codec = TensorType::Q8_1;
            attn.kv.keys.layout = qwen4exp::QwenSparseNativeLayout::TokenMajor;
            attn.kv.keys.token_stride_bytes = static_cast<std::size_t>(kv_heads) * kQ81HeadBytes;
            attn.kv.keys.head_stride_bytes = kQ81HeadBytes;
            attn.kv.keys.q81_hadamard_basis = kh::KVHadamardBasis::FullHead;
            attn.kv.values = attn.kv.keys;
            attn.kv.values.data = d_vq8.ptr;

            hipGraph_t graph = nullptr;
            hipGraphExec_t exec = nullptr;
            ASSERT_EQ(hipStreamBeginCapture(stream.stream, hipStreamCaptureModeThreadLocal), hipSuccess);
            qwen4exp::rocmQwenSparseAttention(attn, stream.stream);
            ASSERT_EQ(hipStreamEndCapture(stream.stream, &graph), hipSuccess);
            ASSERT_EQ(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), hipSuccess);

            d_out.fillByte(0xA5, stream.stream);
            ASSERT_EQ(hipGraphLaunch(exec, stream.stream), hipSuccess);
            const auto got1 = d_out.download(stream.stream);
            d_out.fillByte(0xA5, stream.stream);
            ASSERT_EQ(hipGraphLaunch(exec, stream.stream), hipSuccess);
            const auto got2 = d_out.download(stream.stream);
            ASSERT_EQ(std::memcmp(got1.data(), got2.data(), got1.size() * sizeof(float)), 0);
            for (std::size_t i = 0; i < got1.size(); ++i)
                EXPECT_NEAR(got1[i], ref_out[i], 2e-2f) << "Q8_1 gqa=8 kv=" << kv_heads << " i=" << i;
            (void)hipGraphExecDestroy(exec);
            (void)hipGraphDestroy(graph);
        }
    }
}
