/**
 * @file Test__NemoChonk_Megakernel_Replay.cpp
 * @brief Focused CPU/CUDA/ROCm replay, 0-ULP MTP serial-row equivalence,
 *        dirty-scratch, and captured-graph tests for all 4 NemoChonk persistent
 *        cooperative megakernels (GDP, MQA+DSA, FFN/MoE, Head/MTP).
 */
#include <gtest/gtest.h>

#include "backends/BackendManager.h"
#include "execution/compute_stages/stages/nemochonk/NemoChonkMegakernelStages.h"
#include "kernels/cpu/CPURingKVCache.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedGemmKernel.h"
#include "kernels/nemochonk/NemoChonkMegakernelABI.h"
#include "kernels/cpu/nemochonk/CPUNemoChonkMegakernels.h"
#include "tensors/FP16Utils.h"
#include "tensors/Tensors.h"
#include "utils/OpenMPUtils.h"
#ifdef HAVE_CUDA
#include "kernels/cuda/nemochonk/CUDANemoChonkMegakernels.h"
#include "backends/GPUDeviceProcessLifetime.h"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include <cuda_runtime.h>
#elif defined(HAVE_ROCM)
#include "kernels/rocm/nemochonk/ROCmNemoChonkMegakernels.h"
#include "backends/GPUDeviceProcessLifetime.h"
#include "backends/rocm/ROCmHardwareMetadata.h"
#include <hip/hip_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>
#if defined(__F16C__)
#include <immintrin.h>
#endif

namespace llaminar2::nemochonk::test
{
    namespace
    {
        std::vector<float> randVec(std::size_t n, std::mt19937 &rng, float scale = 0.25f)
        {
            std::uniform_real_distribution<float> dist(-scale, scale);
            std::vector<float> v(n);
            for (auto &x : v)
                x = dist(rng);
            return v;
        }

        float maxAbsDiff(const std::vector<float> &a, const std::vector<float> &b)
        {
            EXPECT_EQ(a.size(), b.size());
            float mx = 0.0f;
            for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i)
            {
                EXPECT_FALSE(std::isnan(a[i])) << "NaN in a[" << i << "]";
                EXPECT_FALSE(std::isnan(b[i])) << "NaN in b[" << i << "]";
                mx = std::max(mx, std::fabs(a[i] - b[i]));
            }
            return mx;
        }

        void expectBitwiseEqual(const std::vector<float> &a, const std::vector<float> &b, const char *label)
        {
            ASSERT_EQ(a.size(), b.size()) << label;
            for (std::size_t i = 0; i < a.size(); ++i)
            {
                std::uint32_t ua = 0, ub = 0;
                std::memcpy(&ua, &a[i], sizeof(float));
                std::memcpy(&ub, &b[i], sizeof(float));
                ASSERT_EQ(ua, ub) << label << " mismatch at idx=" << i
                                  << " (" << a[i] << " vs " << b[i] << ")";
            }
        }

        MatrixDesc fp32Desc(const void *ptr, int rows, int cols)
        {
            MatrixDesc d{};
            d.encoding = MatrixEncoding::FP32;
            d.floating_data = ptr;
            d.rows = rows;
            d.cols = cols;
            return d;
        }

#if defined(HAVE_CUDA) || defined(HAVE_ROCM)
        struct GpuBuf
        {
            void *ptr = nullptr;
            std::size_t bytes = 0;

            GpuBuf() = default;
            explicit GpuBuf(std::size_t nbytes) : bytes(nbytes)
            {
                if (nbytes == 0)
                    return;
#ifdef HAVE_CUDA
                EXPECT_EQ(cudaMalloc(&ptr, nbytes), cudaSuccess);
#else
                EXPECT_EQ(hipMalloc(&ptr, nbytes), hipSuccess);
#endif
            }
            ~GpuBuf()
            {
                if (ptr)
                {
#ifdef HAVE_CUDA
                    (void)cudaFree(ptr);
#else
                    (void)hipFree(ptr);
#endif
                }
            }
            GpuBuf(const GpuBuf &) = delete;
            GpuBuf &operator=(const GpuBuf &) = delete;
            GpuBuf(GpuBuf &&o) noexcept : ptr(o.ptr), bytes(o.bytes) { o.ptr = nullptr; o.bytes = 0; }
            GpuBuf &operator=(GpuBuf &&o) noexcept
            {
                if (this != &o)
                {
                    if (ptr)
                    {
#ifdef HAVE_CUDA
                        (void)cudaFree(ptr);
#else
                        (void)hipFree(ptr);
#endif
                    }
                    ptr = o.ptr;
                    bytes = o.bytes;
                    o.ptr = nullptr;
                    o.bytes = 0;
                }
                return *this;
            }

            template <typename T>
            void upload(const std::vector<T> &host)
            {
                ASSERT_GE(bytes, host.size() * sizeof(T));
#ifdef HAVE_CUDA
                cudaStream_t st = nullptr;
                ASSERT_EQ(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), cudaSuccess);
                ASSERT_EQ(cudaMemcpyAsync(ptr, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice, st), cudaSuccess);
                ASSERT_EQ(cudaStreamSynchronize(st), cudaSuccess);
                ASSERT_EQ(cudaStreamDestroy(st), cudaSuccess);
#else
                hipStream_t st = nullptr;
                ASSERT_EQ(hipStreamCreateWithFlags(&st, hipStreamNonBlocking), hipSuccess);
                ASSERT_EQ(hipMemcpyAsync(ptr, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice, st), hipSuccess);
                ASSERT_EQ(hipStreamSynchronize(st), hipSuccess);
                ASSERT_EQ(hipStreamDestroy(st), hipSuccess);
#endif
            }

            template <typename T>
            std::vector<T> download(std::size_t count) const
            {
                std::vector<T> out(count);
#ifdef HAVE_CUDA
                cudaStream_t st = nullptr;
                EXPECT_EQ(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), cudaSuccess);
                EXPECT_EQ(cudaMemcpyAsync(out.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost, st), cudaSuccess);
                EXPECT_EQ(cudaStreamSynchronize(st), cudaSuccess);
                EXPECT_EQ(cudaStreamDestroy(st), cudaSuccess);
#else
                hipStream_t st = nullptr;
                EXPECT_EQ(hipStreamCreateWithFlags(&st, hipStreamNonBlocking), hipSuccess);
                EXPECT_EQ(hipMemcpyAsync(out.data(), ptr, count * sizeof(T), hipMemcpyDeviceToHost, st), hipSuccess);
                EXPECT_EQ(hipStreamSynchronize(st), hipSuccess);
                EXPECT_EQ(hipStreamDestroy(st), hipSuccess);
#endif
                return out;
            }

            void poisonNaN()
            {
                std::vector<std::uint32_t> nan_buf((bytes + 3) / 4, 0x7FC00000u);
#ifdef HAVE_CUDA
                cudaStream_t st = nullptr;
                ASSERT_EQ(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), cudaSuccess);
                ASSERT_EQ(cudaMemcpyAsync(ptr, nan_buf.data(), bytes, cudaMemcpyHostToDevice, st), cudaSuccess);
                ASSERT_EQ(cudaStreamSynchronize(st), cudaSuccess);
                ASSERT_EQ(cudaStreamDestroy(st), cudaSuccess);
#else
                hipStream_t st = nullptr;
                ASSERT_EQ(hipStreamCreateWithFlags(&st, hipStreamNonBlocking), hipSuccess);
                ASSERT_EQ(hipMemcpyAsync(ptr, nan_buf.data(), bytes, hipMemcpyHostToDevice, st), hipSuccess);
                ASSERT_EQ(hipStreamSynchronize(st), hipSuccess);
                ASSERT_EQ(hipStreamDestroy(st), hipSuccess);
#endif
            }

            template <typename T>
            T *as() const { return static_cast<T *>(ptr); }
        };

        struct GpuStream
        {
#ifdef HAVE_CUDA
            cudaStream_t s = nullptr;
            GpuStream() { EXPECT_EQ(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), cudaSuccess); }
            ~GpuStream() { if (s) (void)cudaStreamDestroy(s); }
            void sync() { EXPECT_EQ(cudaStreamSynchronize(s), cudaSuccess); }
#else
            hipStream_t s = nullptr;
            GpuStream() { EXPECT_EQ(hipStreamCreateWithFlags(&s, hipStreamNonBlocking), hipSuccess); }
            ~GpuStream() { if (s) (void)hipStreamDestroy(s); }
            void sync() { EXPECT_EQ(hipStreamSynchronize(s), hipSuccess); }
#endif
        };

        class GpuProcessLifetimeEnvironment final : public ::testing::Environment
        {
        public:
            void SetUp() override
            {
                lifetime_ = std::make_unique<llaminar2::GPUDeviceProcessLifetime>();
            }
            void TearDown() override
            {
                if (lifetime_)
                {
                    lifetime_->retire();
                    lifetime_.reset();
                }
            }
        private:
            std::unique_ptr<llaminar2::GPUDeviceProcessLifetime> lifetime_;
        };

        [[maybe_unused]] ::testing::Environment *const g_gpu_process_lifetime_env =
            ::testing::AddGlobalTestEnvironment(new GpuProcessLifetimeEnvironment());

        bool hasGpuDevice()
        {
            int count = 0;
#ifdef HAVE_CUDA
            if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0)
                return false;
            // Launchers size persistent grids from the immutable startup hardware authority.
            llaminar2::initializeCUDAHardwareMetadata();
            return true;
#else
            if (hipGetDeviceCount(&count) != hipSuccess || count <= 0)
                return false;
            llaminar2::initializeROCmHardwareMetadata();
            return true;
#endif
        }
#endif // HAVE_CUDA || HAVE_ROCM

    } // namespace

    TEST(NemoChonkMegakernelReplay, GDP_CPUvsGPU_0ULP_And_CapturedGraph)
    {
        std::mt19937 rng(42);
        constexpr int M = 4;
        constexpr int H = 256;
        constexpr int hl = 6;
        constexpr int dk = 128;
        constexpr int dv = 64;
        constexpr int q_dim = hl * dk;
        constexpr int v_dim = hl * dv;
        constexpr int local_ch = q_dim + 3 * (q_dim + v_dim);

        auto embed = randVec(M * H, rng);
        auto hc_attn_read = randVec(3, rng, 0.5f);
        auto attn_norm = randVec(H, rng, 1.0f);
        auto hc_moe_read = randVec(3, rng, 0.5f);
        auto ffn_pre_exp_norm = randVec(H, rng, 1.0f);

        auto wq = randVec(q_dim * H, rng, 0.08f);
        std::vector<float> wk[3], wv[3], ssm_beta[3], conv_k[3], conv_v[3];
        for (int p = 0; p < 3; ++p)
        {
            wk[p] = randVec(q_dim * H, rng, 0.08f);
            wv[p] = randVec(v_dim * H, rng, 0.08f);
            ssm_beta[p] = randVec(hl * H, rng, 0.08f);
            conv_k[p] = randVec(q_dim * 4, rng, 0.2f);
            conv_v[p] = randVec(v_dim * 4, rng, 0.2f);
        }
        auto wg = randVec(v_dim * H, rng, 0.08f);
        auto ssm_alpha = randVec(hl * H, rng, 0.08f);
        auto wo = randVec(H * v_dim, rng, 0.08f);
        auto conv_q = randVec(q_dim * 4, rng, 0.2f);
        auto ssm_a = randVec(hl, rng, 0.5f);
        for (auto &a : ssm_a)
            a = -std::fabs(a) - 0.1f; // negative -exp(A_log)
        auto ssm_dt_bias = randVec(hl, rng, 0.2f);
        auto ssm_norm = randVec(v_dim, rng, 1.0f);
        auto init_conv = randVec(3 * local_ch, rng, 0.1f);
        auto init_ssm = randVec(hl * dk * dv, rng, 0.05f);

        // CPU reference (grouped M=4)
        std::vector<float> cpu_streams(M * 3 * H, 0.0f);
        std::vector<float> cpu_shortcut(M * H, 0.0f);
        std::vector<float> cpu_out(M * H, 0.0f);
        auto cpu_conv = init_conv;
        auto cpu_ssm = init_ssm;
        GDPMegakernelInvocation cpu_inv{};
        cpu_inv.prev_epilogue.kind = PrevEpilogueKind::InitWideResFromEmbed;
        cpu_inv.prev_epilogue.prev_ar_buf = embed.data();
        cpu_inv.streams = cpu_streams.data();
        cpu_inv.shortcut_out = cpu_shortcut.data();
        cpu_inv.mixer_out = cpu_out.data();
        cpu_inv.hc_attn_read = hc_attn_read.data();
        cpu_inv.attn_norm_w = attn_norm.data();
        cpu_inv.hc_moe_read = hc_moe_read.data();
        cpu_inv.ffn_pre_exp_norm_w = ffn_pre_exp_norm.data();
        cpu_inv.has_moe_shortcut = true;
        cpu_inv.wq = fp32Desc(wq.data(), q_dim, H);
        cpu_inv.wg = fp32Desc(wg.data(), v_dim, H);
        cpu_inv.ssm_alpha = fp32Desc(ssm_alpha.data(), hl, H);
        cpu_inv.wo = fp32Desc(wo.data(), H, v_dim);
        cpu_inv.conv_q_w = conv_q.data();
        for (int p = 0; p < 3; ++p)
        {
            cpu_inv.wk[p] = fp32Desc(wk[p].data(), q_dim, H);
            cpu_inv.wv[p] = fp32Desc(wv[p].data(), v_dim, H);
            cpu_inv.ssm_beta[p] = fp32Desc(ssm_beta[p].data(), hl, H);
            cpu_inv.conv_k_w[p] = conv_k[p].data();
            cpu_inv.conv_v_w[p] = conv_v[p].data();
        }
        cpu_inv.ssm_a = ssm_a.data();
        cpu_inv.ssm_dt_bias = ssm_dt_bias.data();
        cpu_inv.ssm_norm_w = ssm_norm.data();
        cpu_inv.conv_state = cpu_conv.data();
        cpu_inv.ssm_state = cpu_ssm.data();
        cpu_inv.d_model = H;
        cpu_inv.h_local = hl;
        cpu_inv.d_k = dk;
        cpu_inv.d_v = dv;
        cpu_inv.max_rows = M;
        cpu_inv.rms_eps = 1e-5f;
        cpu_inv.decay_min = -100.0f;

        cpu::nemochonk::executeGDP(cpu_inv);

#if defined(HAVE_CUDA) || defined(HAVE_ROCM)
        if (!hasGpuDevice())
            GTEST_SKIP() << "No GPU device available";

        GpuStream stream;
        GpuBuf d_embed(embed.size() * 4); d_embed.upload(embed);
        GpuBuf d_streams(M * 3 * H * 4);
        GpuBuf d_shortcut(M * H * 4);
        GpuBuf d_out(M * H * 4);
        GpuBuf d_hc_attn(3 * 4); d_hc_attn.upload(hc_attn_read);
        GpuBuf d_attn_norm(H * 4); d_attn_norm.upload(attn_norm);
        GpuBuf d_hc_moe(3 * 4); d_hc_moe.upload(hc_moe_read);
        GpuBuf d_ffn_pre(H * 4); d_ffn_pre.upload(ffn_pre_exp_norm);
        GpuBuf d_wq(wq.size() * 4); d_wq.upload(wq);
        GpuBuf d_wg(wg.size() * 4); d_wg.upload(wg);
        GpuBuf d_alpha(ssm_alpha.size() * 4); d_alpha.upload(ssm_alpha);
        GpuBuf d_wo(wo.size() * 4); d_wo.upload(wo);
        GpuBuf d_conv_q(conv_q.size() * 4); d_conv_q.upload(conv_q);
        GpuBuf d_wk[3], d_wv[3], d_beta[3], d_ck[3], d_cv[3];
        for (int p = 0; p < 3; ++p)
        {
            d_wk[p] = GpuBuf(wk[p].size() * 4); d_wk[p].upload(wk[p]);
            d_wv[p] = GpuBuf(wv[p].size() * 4); d_wv[p].upload(wv[p]);
            d_beta[p] = GpuBuf(ssm_beta[p].size() * 4); d_beta[p].upload(ssm_beta[p]);
            d_ck[p] = GpuBuf(conv_k[p].size() * 4); d_ck[p].upload(conv_k[p]);
            d_cv[p] = GpuBuf(conv_v[p].size() * 4); d_cv[p].upload(conv_v[p]);
        }
        GpuBuf d_ssm_a(ssm_a.size() * 4); d_ssm_a.upload(ssm_a);
        GpuBuf d_dt_b(ssm_dt_bias.size() * 4); d_dt_b.upload(ssm_dt_bias);
        GpuBuf d_ssm_norm(ssm_norm.size() * 4); d_ssm_norm.upload(ssm_norm);
        GpuBuf d_conv_state(init_conv.size() * 4); d_conv_state.upload(init_conv);
        GpuBuf d_ssm_state(init_ssm.size() * 4); d_ssm_state.upload(init_ssm);
        const std::size_t sbytes = gdpScratchBytes(M, H, hl, dk, dv);
        GpuBuf d_scratch(sbytes);
        d_scratch.poisonNaN();

        GDPMegakernelInvocation gpu_inv = cpu_inv;
        gpu_inv.prev_epilogue.prev_ar_buf = d_embed.as<const float>();
        gpu_inv.streams = d_streams.as<float>();
        gpu_inv.shortcut_out = d_shortcut.as<float>();
        gpu_inv.mixer_out = d_out.as<float>();
        gpu_inv.hc_attn_read = d_hc_attn.as<const float>();
        gpu_inv.attn_norm_w = d_attn_norm.as<const float>();
        gpu_inv.hc_moe_read = d_hc_moe.as<const float>();
        gpu_inv.ffn_pre_exp_norm_w = d_ffn_pre.as<const float>();
        gpu_inv.wq = fp32Desc(d_wq.ptr, q_dim, H);
        gpu_inv.wg = fp32Desc(d_wg.ptr, v_dim, H);
        gpu_inv.ssm_alpha = fp32Desc(d_alpha.ptr, hl, H);
        gpu_inv.wo = fp32Desc(d_wo.ptr, H, v_dim);
        gpu_inv.conv_q_w = d_conv_q.as<const float>();
        for (int p = 0; p < 3; ++p)
        {
            gpu_inv.wk[p] = fp32Desc(d_wk[p].ptr, q_dim, H);
            gpu_inv.wv[p] = fp32Desc(d_wv[p].ptr, v_dim, H);
            gpu_inv.ssm_beta[p] = fp32Desc(d_beta[p].ptr, hl, H);
            gpu_inv.conv_k_w[p] = d_ck[p].as<const float>();
            gpu_inv.conv_v_w[p] = d_cv[p].as<const float>();
        }
        gpu_inv.ssm_a = d_ssm_a.as<const float>();
        gpu_inv.ssm_dt_bias = d_dt_b.as<const float>();
        gpu_inv.ssm_norm_w = d_ssm_norm.as<const float>();
        gpu_inv.conv_state = d_conv_state.as<float>();
        GpuBuf d_grid_barrier(16 * sizeof(std::uint32_t));
        d_grid_barrier.upload(std::vector<std::uint32_t>(16, 0u));
        gpu_inv.ssm_state = d_ssm_state.as<float>();
        gpu_inv.scratch = d_scratch.ptr;
        gpu_inv.scratch_bytes = sbytes;
        gpu_inv.grid_barrier = d_grid_barrier.as<std::uint32_t>();

        // 1. Capture and replay grouped M=4 inside a real GPU graph!
#ifdef HAVE_CUDA
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ASSERT_EQ(cudaStreamBeginCapture(stream.s, cudaStreamCaptureModeGlobal), cudaSuccess);
        cuda::nemochonk::launchNemoChonkGDP(gpu_inv, stream.s);
        ASSERT_EQ(cudaStreamEndCapture(stream.s, &graph), cudaSuccess);
        ASSERT_EQ(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), cudaSuccess);
        ASSERT_EQ(cudaGraphLaunch(exec, stream.s), cudaSuccess);
        stream.sync();
        ASSERT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
        ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
#else
        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        ASSERT_EQ(hipStreamBeginCapture(stream.s, hipStreamCaptureModeGlobal), hipSuccess);
        rocm::nemochonk::launchNemoChonkGDP(gpu_inv, stream.s);
        ASSERT_EQ(hipStreamEndCapture(stream.s, &graph), hipSuccess);
        ASSERT_EQ(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), hipSuccess);
        ASSERT_EQ(hipGraphLaunch(exec, stream.s), hipSuccess);
        stream.sync();
        ASSERT_EQ(hipGraphExecDestroy(exec), hipSuccess);
        ASSERT_EQ(hipGraphDestroy(graph), hipSuccess);
#endif

        auto gpu_grouped_out = d_out.download<float>(M * H);
        auto gpu_grouped_shortcut = d_shortcut.download<float>(M * H);
        auto gpu_grouped_ssm = d_ssm_state.download<float>(init_ssm.size());
        EXPECT_LT(maxAbsDiff(cpu_out, gpu_grouped_out), 1e-4f);
        EXPECT_LT(maxAbsDiff(cpu_shortcut, gpu_grouped_shortcut), 1e-4f);
        EXPECT_LT(maxAbsDiff(cpu_ssm, gpu_grouped_ssm), 1e-4f);

        // 2. Serial M=1 x4 on GPU -> assert 0-ULP bitwise equivalence vs grouped M=4!
        d_conv_state.upload(init_conv);
        d_ssm_state.upload(init_ssm);
        std::vector<float> serial_out(M * H, 0.0f);
        for (int t = 0; t < M; ++t)
        {
            d_scratch.poisonNaN();
            GDPMegakernelInvocation s_inv = gpu_inv;
            s_inv.max_rows = 1;
            s_inv.prev_epilogue.prev_ar_buf = d_embed.as<const float>() + static_cast<std::size_t>(t) * H;
            s_inv.streams = d_streams.as<float>() + static_cast<std::size_t>(t) * 3 * H;
            s_inv.shortcut_out = d_shortcut.as<float>() + static_cast<std::size_t>(t) * H;
            s_inv.mixer_out = d_out.as<float>() + static_cast<std::size_t>(t) * H;
#ifdef HAVE_CUDA
            cuda::nemochonk::launchNemoChonkGDP(s_inv, stream.s);
#else
            rocm::nemochonk::launchNemoChonkGDP(s_inv, stream.s);
#endif
            stream.sync();
        }
        serial_out = d_out.download<float>(M * H);
        auto serial_ssm = d_ssm_state.download<float>(init_ssm.size());
        expectBitwiseEqual(serial_out, gpu_grouped_out, "GDP mixer_out serial M=1 vs grouped M=4");
        expectBitwiseEqual(serial_ssm, gpu_grouped_ssm, "GDP ssm_state serial M=1 vs grouped M=4");
#endif
    }

    TEST(NemoChonkMegakernelReplay, MQADSA_SparseAndDense_CPUvsGPU_0ULP)
    {
        std::mt19937 rng(123);
        constexpr int M = 4;
        constexpr int past = 24;
        constexpr int max_ctx = 64;
        constexpr int top_k = 16; // Forces sparse DSA selection since past+M = 28 > 16!
        constexpr int H = 256;
        constexpr int qh = 4;
        constexpr int hd = 256;
        constexpr int q_dim = qh * hd;
        constexpr int idx_h = 4;
        constexpr int idx_d = 128;

        auto embed = randVec(M * H, rng);
        auto hc_read = randVec(3, rng, 0.5f);
        auto attn_norm = randVec(H, rng, 1.0f);
        auto wq = randVec(q_dim * H, rng, 0.06f);
        auto wk = randVec(hd * H, rng, 0.06f);
        auto wv = randVec(hd * H, rng, 0.06f);
        auto wo = randVec(H * q_dim, rng, 0.06f);
        auto iq_nw = randVec(H, rng, 1.0f);
        auto iq_nb = randVec(H, rng, 0.1f);
        auto ik_nw = randVec(idx_d, rng, 1.0f);
        auto ik_nb = randVec(idx_d, rng, 0.1f);
        auto iq_b = randVec(idx_h * idx_d * H, rng, 0.06f);
        auto ik_w = randVec(idx_d * H, rng, 0.06f);
        auto iproj = randVec(idx_h * H, rng, 0.06f);
        auto init_kv_k = randVec(max_ctx * hd, rng, 0.15f);
        auto init_kv_v = randVec(max_ctx * hd, rng, 0.15f);
        auto init_idx_k = randVec(max_ctx * idx_d, rng, 0.15f);

        std::vector<float> cpu_streams(M * 3 * H, 0.0f);
        std::vector<float> cpu_out(M * H, 0.0f);
        auto cpu_k = init_kv_k;
        auto cpu_v = init_kv_v;
        auto cpu_ik = init_idx_k;

        MQADSAMegakernelInvocation cpu_inv{};
        cpu_inv.prev_epilogue.kind = PrevEpilogueKind::InitWideResFromEmbed;
        cpu_inv.prev_epilogue.prev_ar_buf = embed.data();
        cpu_inv.streams = cpu_streams.data();
        cpu_inv.mixer_out = cpu_out.data();
        cpu_inv.hc_attn_read = hc_read.data();
        cpu_inv.attn_norm_w = attn_norm.data();
        cpu_inv.wq = fp32Desc(wq.data(), q_dim, H);
        cpu_inv.wk = fp32Desc(wk.data(), hd, H);
        cpu_inv.wv = fp32Desc(wv.data(), hd, H);
        cpu_inv.wo = fp32Desc(wo.data(), H, q_dim);
        cpu_inv.idx_q_norm_w = iq_nw.data();
        cpu_inv.idx_q_norm_b = iq_nb.data();
        cpu_inv.idx_k_norm_w = ik_nw.data();
        cpu_inv.idx_k_norm_b = ik_nb.data();
        cpu_inv.idx_q_b = fp32Desc(iq_b.data(), idx_h * idx_d, H);
        cpu_inv.idx_k = fp32Desc(ik_w.data(), idx_d, H);
        cpu_inv.idx_proj = fp32Desc(iproj.data(), idx_h, H);
        cpu_inv.kv_k_cache = cpu_k.data();
        cpu_inv.kv_v_cache = cpu_v.data();
        cpu_inv.idx_k_cache = cpu_ik.data();
        cpu_inv.d_model = H;
        cpu_inv.local_q_heads = qh;
        cpu_inv.head_dim = hd;
        cpu_inv.idx_heads = idx_h;
        cpu_inv.idx_dim = idx_d;
        cpu_inv.idx_top_k = top_k;
        cpu_inv.max_ctx = max_ctx;
        cpu_inv.max_rows = M;
        cpu_inv.past_len = past;
        cpu_inv.rms_eps = 1e-5f;
        cpu_inv.ln_eps = 1e-6f;

        cpu::nemochonk::executeMQADSA(cpu_inv);

#if defined(HAVE_CUDA) || defined(HAVE_ROCM)
        if (!hasGpuDevice())
            GTEST_SKIP() << "No GPU device available";

        GpuStream stream;
        GpuBuf d_embed(embed.size() * 4); d_embed.upload(embed);
        GpuBuf d_streams(M * 3 * H * 4);
        GpuBuf d_out(M * H * 4);
        GpuBuf d_hc_read(3 * 4); d_hc_read.upload(hc_read);
        GpuBuf d_attn_norm(H * 4); d_attn_norm.upload(attn_norm);
        GpuBuf d_wq(wq.size() * 4); d_wq.upload(wq);
        GpuBuf d_wk(wk.size() * 4); d_wk.upload(wk);
        GpuBuf d_wv(wv.size() * 4); d_wv.upload(wv);
        GpuBuf d_wo(wo.size() * 4); d_wo.upload(wo);
        GpuBuf d_iq_nw(iq_nw.size() * 4); d_iq_nw.upload(iq_nw);
        GpuBuf d_iq_nb(iq_nb.size() * 4); d_iq_nb.upload(iq_nb);
        GpuBuf d_ik_nw(ik_nw.size() * 4); d_ik_nw.upload(ik_nw);
        GpuBuf d_ik_nb(ik_nb.size() * 4); d_ik_nb.upload(ik_nb);
        GpuBuf d_iq_b(iq_b.size() * 4); d_iq_b.upload(iq_b);
        GpuBuf d_ik_w(ik_w.size() * 4); d_ik_w.upload(ik_w);
        GpuBuf d_iproj(iproj.size() * 4); d_iproj.upload(iproj);
        GpuBuf d_kv_k(init_kv_k.size() * 4); d_kv_k.upload(init_kv_k);
        GpuBuf d_kv_v(init_kv_v.size() * 4); d_kv_v.upload(init_kv_v);
        GpuBuf d_idx_k(init_idx_k.size() * 4); d_idx_k.upload(init_idx_k);
        const std::size_t sbytes = mqaDsaScratchBytes(M, H, qh, hd, idx_h, idx_d, max_ctx, top_k);
        GpuBuf d_scratch(sbytes);
        d_scratch.poisonNaN();

        MQADSAMegakernelInvocation gpu_inv = cpu_inv;
        gpu_inv.prev_epilogue.prev_ar_buf = d_embed.as<const float>();
        gpu_inv.streams = d_streams.as<float>();
        gpu_inv.mixer_out = d_out.as<float>();
        gpu_inv.hc_attn_read = d_hc_read.as<const float>();
        gpu_inv.attn_norm_w = d_attn_norm.as<const float>();
        gpu_inv.wq = fp32Desc(d_wq.ptr, q_dim, H);
        gpu_inv.wk = fp32Desc(d_wk.ptr, hd, H);
        gpu_inv.wv = fp32Desc(d_wv.ptr, hd, H);
        gpu_inv.wo = fp32Desc(d_wo.ptr, H, q_dim);
        gpu_inv.idx_q_norm_w = d_iq_nw.as<const float>();
        gpu_inv.idx_q_norm_b = d_iq_nb.as<const float>();
        gpu_inv.idx_k_norm_w = d_ik_nw.as<const float>();
        gpu_inv.idx_k_norm_b = d_ik_nb.as<const float>();
        gpu_inv.idx_q_b = fp32Desc(d_iq_b.ptr, idx_h * idx_d, H);
        gpu_inv.idx_k = fp32Desc(d_ik_w.ptr, idx_d, H);
        gpu_inv.idx_proj = fp32Desc(d_iproj.ptr, idx_h, H);
        gpu_inv.kv_k_cache = d_kv_k.as<float>();
        gpu_inv.kv_v_cache = d_kv_v.as<float>();
        GpuBuf d_grid_barrier(16 * sizeof(std::uint32_t));
        d_grid_barrier.upload(std::vector<std::uint32_t>(16, 0u));
        gpu_inv.idx_k_cache = d_idx_k.as<float>();
        gpu_inv.scratch = d_scratch.ptr;
        gpu_inv.scratch_bytes = sbytes;
        gpu_inv.grid_barrier = d_grid_barrier.as<std::uint32_t>();

#ifdef HAVE_CUDA
        cuda::nemochonk::launchNemoChonkMQADSA(gpu_inv, stream.s);
#else
        rocm::nemochonk::launchNemoChonkMQADSA(gpu_inv, stream.s);
#endif
        stream.sync();
        auto gpu_grouped_out = d_out.download<float>(M * H);
        EXPECT_LT(maxAbsDiff(cpu_out, gpu_grouped_out), 2e-4f);

        // Serial M=1 x4 -> 0-ULP equivalence!
        d_kv_k.upload(init_kv_k);
        d_kv_v.upload(init_kv_v);
        d_idx_k.upload(init_idx_k);
        for (int t = 0; t < M; ++t)
        {
            d_scratch.poisonNaN();
            MQADSAMegakernelInvocation s_inv = gpu_inv;
            s_inv.max_rows = 1;
            s_inv.past_len = past + t;
            s_inv.prev_epilogue.prev_ar_buf = d_embed.as<const float>() + static_cast<std::size_t>(t) * H;
            s_inv.streams = d_streams.as<float>() + static_cast<std::size_t>(t) * 3 * H;
            s_inv.mixer_out = d_out.as<float>() + static_cast<std::size_t>(t) * H;
#ifdef HAVE_CUDA
            cuda::nemochonk::launchNemoChonkMQADSA(s_inv, stream.s);
#else
            rocm::nemochonk::launchNemoChonkMQADSA(s_inv, stream.s);
#endif
            stream.sync();
        }
        auto serial_out = d_out.download<float>(M * H);
        expectBitwiseEqual(serial_out, gpu_grouped_out, "MQADSA sparse mixer_out serial M=1 vs grouped M=4");
#endif
    }

    TEST(NemoChonkMegakernelReplay, LatentShortcutMoE_And_HeadMTP_CPUvsGPU_0ULP)
    {
        std::mt19937 rng(777);
        constexpr int M = 4;
        constexpr int H = 256;
        constexpr int D = 128;
        constexpr int E = 32;
        constexpr int K = 4;
        constexpr int F_sh = 256;
        constexpr int F_exp = 256;

        auto streams = randVec(M * 3 * H, rng, 0.2f);
        auto attn_out = randVec(M * H, rng, 0.2f);
        auto shortcut = randVec(M * H, rng, 0.2f);
        auto hc_mix = randVec(9, rng, 0.4f);
        auto hc_write = randVec(3, rng, 0.5f);
        auto hc_read = randVec(3, rng, 0.5f);
        auto ffn_norm = randVec(H, rng, 1.0f);
        auto sh_up = randVec(F_sh * H, rng, 0.08f);
        auto sh_dn = randVec(H * F_sh, rng, 0.08f);
        auto router_w = randVec(E * H, rng, 0.1f);
        auto router_b = randVec(E, rng, 0.05f);
        auto lat_dn = randVec(D * H, rng, 0.08f);
        auto lat_up = randVec(H * D, rng, 0.08f);
        auto routed_norm = randVec(D, rng, 1.0f);
        auto hc_head_read = randVec(3, rng, 0.5f);
        auto out_norm = randVec(H, rng, 1.0f);

        std::vector<std::vector<float>> exp_up(E), exp_dn(E);
        std::vector<MatrixDesc> cpu_up_desc(E), cpu_dn_desc(E);
        for (int e = 0; e < E; ++e)
        {
            exp_up[e] = randVec(F_exp * D, rng, 0.08f);
            exp_dn[e] = randVec(D * F_exp, rng, 0.08f);
            cpu_up_desc[e] = fp32Desc(exp_up[e].data(), F_exp, D);
            cpu_dn_desc[e] = fp32Desc(exp_dn[e].data(), D, F_exp);
        }

        auto cpu_streams = streams;
        std::vector<float> cpu_ar(M * (H + D), 0.0f);
        FFNMoEMegakernelInvocation cpu_inv{};
        cpu_inv.streams = cpu_streams.data();
        cpu_inv.attn_out = attn_out.data();
        cpu_inv.shortcut_in = shortcut.data();
        cpu_inv.output_buf = cpu_ar.data();
        cpu_inv.hc_attn_mix = hc_mix.data();
        cpu_inv.hc_attn_write = hc_write.data();
        cpu_inv.hc_ffn_read = hc_read.data();
        cpu_inv.ffn_norm_w = ffn_norm.data();
        cpu_inv.is_moe = true;
        cpu_inv.shared_up = fp32Desc(sh_up.data(), F_sh, H);
        cpu_inv.shared_down = fp32Desc(sh_dn.data(), H, F_sh);
        cpu_inv.router_w = fp32Desc(router_w.data(), E, H);
        cpu_inv.router_bias = router_b.data();
        cpu_inv.latent_down = fp32Desc(lat_dn.data(), D, H);
        cpu_inv.routed_up_exps = cpu_up_desc.data();
        cpu_inv.routed_down_exps = cpu_dn_desc.data();
        cpu_inv.d_model = H;
        cpu_inv.d_latent = D;
        cpu_inv.num_experts = E;
        cpu_inv.top_k = K;
        cpu_inv.expert_intermediate = F_exp;
        cpu_inv.max_rows = M;
        cpu_inv.rms_eps = 1e-5f;
        cpu_inv.relu_clamp = 16.0f;
        cpu_inv.expert_scale = 3.16f;
        cpu_inv.expert_norm = true;

        cpu::nemochonk::executeFFNMoE(cpu_inv);

        // Now fold MoE AR epilogue into TrunkFinalReadout!
        std::vector<float> cpu_final(M * H, 0.0f);
        HeadMTPMegakernelInvocation cpu_head{};
        cpu_head.mode = HeadMTPMegakernelInvocation::Mode::TrunkFinalReadout;
        cpu_head.prev_epilogue.kind = PrevEpilogueKind::MoELatentUpWideResWrite;
        cpu_head.prev_epilogue.prev_ar_buf = cpu_ar.data();
        cpu_head.prev_epilogue.hc_mix = hc_mix.data();
        cpu_head.prev_epilogue.hc_write = hc_write.data();
        cpu_head.prev_epilogue.routed_norm_w = routed_norm.data();
        cpu_head.prev_epilogue.latent_up = fp32Desc(lat_up.data(), H, D);
        cpu_head.prev_epilogue.rms_eps = 1e-5f;
        cpu_head.streams = cpu_streams.data();
        cpu_head.output = cpu_final.data();
        cpu_head.hc_head_read = hc_head_read.data();
        cpu_head.norm_w = out_norm.data();
        cpu_head.d_model = H;
        cpu_head.d_latent = D;
        cpu_head.max_rows = M;
        cpu_head.rms_eps = 1e-5f;
        cpu::nemochonk::executeHeadMTP(cpu_head);

#if defined(HAVE_CUDA) || defined(HAVE_ROCM)
        if (!hasGpuDevice())
            GTEST_SKIP() << "No GPU device available";

        GpuStream stream;
        GpuBuf d_streams(streams.size() * 4); d_streams.upload(streams);
        GpuBuf d_attn_out(attn_out.size() * 4); d_attn_out.upload(attn_out);
        GpuBuf d_shortcut(shortcut.size() * 4); d_shortcut.upload(shortcut);
        GpuBuf d_ar(M * (H + D) * 4);
        GpuBuf d_final(M * H * 4);
        GpuBuf d_hc_mix(9 * 4); d_hc_mix.upload(hc_mix);
        GpuBuf d_hc_write(3 * 4); d_hc_write.upload(hc_write);
        GpuBuf d_hc_read(3 * 4); d_hc_read.upload(hc_read);
        GpuBuf d_ffn_norm(H * 4); d_ffn_norm.upload(ffn_norm);
        GpuBuf d_sh_up(sh_up.size() * 4); d_sh_up.upload(sh_up);
        GpuBuf d_sh_dn(sh_dn.size() * 4); d_sh_dn.upload(sh_dn);
        GpuBuf d_router_w(router_w.size() * 4); d_router_w.upload(router_w);
        GpuBuf d_router_b(router_b.size() * 4); d_router_b.upload(router_b);
        GpuBuf d_lat_dn(lat_dn.size() * 4); d_lat_dn.upload(lat_dn);
        GpuBuf d_lat_up(lat_up.size() * 4); d_lat_up.upload(lat_up);
        GpuBuf d_routed_norm(routed_norm.size() * 4); d_routed_norm.upload(routed_norm);
        GpuBuf d_hc_head_read(3 * 4); d_hc_head_read.upload(hc_head_read);
        GpuBuf d_out_norm(H * 4); d_out_norm.upload(out_norm);

        std::vector<GpuBuf> d_exp_up(E), d_exp_dn(E);
        std::vector<MatrixDesc> h_up_desc(E), h_dn_desc(E);
        for (int e = 0; e < E; ++e)
        {
            d_exp_up[e] = GpuBuf(exp_up[e].size() * 4); d_exp_up[e].upload(exp_up[e]);
            d_exp_dn[e] = GpuBuf(exp_dn[e].size() * 4); d_exp_dn[e].upload(exp_dn[e]);
            h_up_desc[e] = fp32Desc(d_exp_up[e].ptr, F_exp, D);
            h_dn_desc[e] = fp32Desc(d_exp_dn[e].ptr, D, F_exp);
        }
        GpuBuf d_up_tbl(E * sizeof(MatrixDesc)); d_up_tbl.upload(h_up_desc);
        GpuBuf d_dn_tbl(E * sizeof(MatrixDesc)); d_dn_tbl.upload(h_dn_desc);

        const std::size_t sbytes = std::max(
            ffnMoeScratchBytes(M, H, true, F_sh, D, E, K, F_exp),
            headMtpScratchBytes(M, H, D));
        GpuBuf d_scratch(sbytes);
        d_scratch.poisonNaN();

        FFNMoEMegakernelInvocation gpu_inv = cpu_inv;
        gpu_inv.streams = d_streams.as<float>();
        gpu_inv.attn_out = d_attn_out.as<const float>();
        gpu_inv.shortcut_in = d_shortcut.as<const float>();
        gpu_inv.output_buf = d_ar.as<float>();
        gpu_inv.hc_attn_mix = d_hc_mix.as<const float>();
        gpu_inv.hc_attn_write = d_hc_write.as<const float>();
        gpu_inv.hc_ffn_read = d_hc_read.as<const float>();
        gpu_inv.ffn_norm_w = d_ffn_norm.as<const float>();
        gpu_inv.shared_up = fp32Desc(d_sh_up.ptr, F_sh, H);
        gpu_inv.shared_down = fp32Desc(d_sh_dn.ptr, H, F_sh);
        gpu_inv.router_w = fp32Desc(d_router_w.ptr, E, H);
        gpu_inv.router_bias = d_router_b.as<const float>();
        gpu_inv.latent_down = fp32Desc(d_lat_dn.ptr, D, H);
        gpu_inv.routed_up_exps = d_up_tbl.as<const MatrixDesc>();
        GpuBuf d_grid_barrier(16 * sizeof(std::uint32_t));
        d_grid_barrier.upload(std::vector<std::uint32_t>(16, 0u));
        gpu_inv.routed_down_exps = d_dn_tbl.as<const MatrixDesc>();
        gpu_inv.scratch = d_scratch.ptr;
        gpu_inv.scratch_bytes = sbytes;
        gpu_inv.grid_barrier = d_grid_barrier.as<std::uint32_t>();

        HeadMTPMegakernelInvocation gpu_head = cpu_head;
        gpu_head.prev_epilogue.prev_ar_buf = d_ar.as<const float>();
        gpu_head.prev_epilogue.hc_mix = d_hc_mix.as<const float>();
        gpu_head.prev_epilogue.hc_write = d_hc_write.as<const float>();
        gpu_head.prev_epilogue.routed_norm_w = d_routed_norm.as<const float>();
        gpu_head.prev_epilogue.latent_up = fp32Desc(d_lat_up.ptr, H, D);
        gpu_head.streams = d_streams.as<float>();
        gpu_head.output = d_final.as<float>();
        gpu_head.hc_head_read = d_hc_head_read.as<const float>();
        gpu_head.norm_w = d_out_norm.as<const float>();
        gpu_head.scratch = d_scratch.ptr;
        gpu_head.scratch_bytes = sbytes;
        gpu_head.grid_barrier = d_grid_barrier.as<std::uint32_t>();

#ifdef HAVE_CUDA
        cuda::nemochonk::launchNemoChonkFFNMoE(gpu_inv, stream.s);
        cuda::nemochonk::launchNemoChonkHeadMTP(gpu_head, stream.s);
#else
        rocm::nemochonk::launchNemoChonkFFNMoE(gpu_inv, stream.s);
        rocm::nemochonk::launchNemoChonkHeadMTP(gpu_head, stream.s);
#endif
        stream.sync();

        auto gpu_ar = d_ar.download<float>(M * (H + D));
        auto gpu_final = d_final.download<float>(M * H);
        EXPECT_LT(maxAbsDiff(cpu_ar, gpu_ar), 1e-4f);
        EXPECT_LT(maxAbsDiff(cpu_final, gpu_final), 1e-4f);

        // Serial M=1 x4 -> 0-ULP equivalence!
        d_streams.upload(streams);
        for (int t = 0; t < M; ++t)
        {
            d_scratch.poisonNaN();
            FFNMoEMegakernelInvocation s_inv = gpu_inv;
            s_inv.max_rows = 1;
            s_inv.streams = d_streams.as<float>() + static_cast<std::size_t>(t) * 3 * H;
            s_inv.attn_out = d_attn_out.as<const float>() + static_cast<std::size_t>(t) * H;
            s_inv.shortcut_in = d_shortcut.as<const float>() + static_cast<std::size_t>(t) * H;
            s_inv.output_buf = d_ar.as<float>() + static_cast<std::size_t>(t) * (H + D);

            HeadMTPMegakernelInvocation s_head = gpu_head;
            s_head.max_rows = 1;
            s_head.prev_epilogue.prev_ar_buf = d_ar.as<const float>() + static_cast<std::size_t>(t) * (H + D);
            s_head.streams = d_streams.as<float>() + static_cast<std::size_t>(t) * 3 * H;
            s_head.output = d_final.as<float>() + static_cast<std::size_t>(t) * H;
#ifdef HAVE_CUDA
            cuda::nemochonk::launchNemoChonkFFNMoE(s_inv, stream.s);
            cuda::nemochonk::launchNemoChonkHeadMTP(s_head, stream.s);
#else
            rocm::nemochonk::launchNemoChonkFFNMoE(s_inv, stream.s);
            rocm::nemochonk::launchNemoChonkHeadMTP(s_head, stream.s);
#endif
            stream.sync();
        }
        auto serial_final = d_final.download<float>(M * H);
        expectBitwiseEqual(serial_final, gpu_final, "MoE+HeadMTP final_out serial M=1 vs grouped M=4");
#endif
    }

    TEST(NemoChonkMegakernelReplay, GDP_MTPSnapshot_SaveAndRollback_0ULP)
    {
        std::mt19937 rng(9001);
        constexpr int M = 4;
        constexpr int H = 256;
        constexpr int hl = 6;
        constexpr int dk = 128;
        constexpr int dv = 64;
        constexpr int q_dim = hl * dk;
        constexpr int v_dim = hl * dv;
        constexpr int local_ch = q_dim + 3 * (q_dim + v_dim);

        auto embed = randVec(M * H, rng);
        auto hc_attn_read = randVec(3, rng, 0.5f);
        auto attn_norm = randVec(H, rng, 1.0f);
        auto wq = randVec(q_dim * H, rng, 0.08f);
        std::vector<float> wk[3], wv[3], ssm_beta[3], conv_k[3], conv_v[3];
        for (int p = 0; p < 3; ++p)
        {
            wk[p] = randVec(q_dim * H, rng, 0.08f);
            wv[p] = randVec(v_dim * H, rng, 0.08f);
            ssm_beta[p] = randVec(hl * H, rng, 0.08f);
            conv_k[p] = randVec(q_dim * 4, rng, 0.2f);
            conv_v[p] = randVec(v_dim * 4, rng, 0.2f);
        }
        auto wg = randVec(v_dim * H, rng, 0.08f);
        auto ssm_alpha = randVec(hl * H, rng, 0.08f);
        auto wo = randVec(H * v_dim, rng, 0.08f);
        auto conv_q = randVec(q_dim * 4, rng, 0.2f);
        auto ssm_a = randVec(hl, rng, 0.5f);
        for (auto &a : ssm_a)
            a = -std::fabs(a) - 0.1f;
        auto ssm_dt_bias = randVec(hl, rng, 0.2f);
        auto ssm_norm = randVec(v_dim, rng, 1.0f);
        auto init_conv = randVec(3 * local_ch, rng, 0.1f);
        auto init_ssm = randVec(hl * dk * dv, rng, 0.05f);

#if defined(HAVE_CUDA) || defined(HAVE_ROCM)
        if (!hasGpuDevice())
            GTEST_SKIP() << "No GPU device available";

        GpuStream stream;
        GpuBuf d_embed(embed.size() * 4); d_embed.upload(embed);
        GpuBuf d_streams(M * 3 * H * 4);
        GpuBuf d_out(M * H * 4);
        GpuBuf d_hc_attn(3 * 4); d_hc_attn.upload(hc_attn_read);
        GpuBuf d_attn_norm(H * 4); d_attn_norm.upload(attn_norm);
        GpuBuf d_wq(wq.size() * 4); d_wq.upload(wq);
        GpuBuf d_wg(wg.size() * 4); d_wg.upload(wg);
        GpuBuf d_alpha(ssm_alpha.size() * 4); d_alpha.upload(ssm_alpha);
        GpuBuf d_wo(wo.size() * 4); d_wo.upload(wo);
        GpuBuf d_conv_q(conv_q.size() * 4); d_conv_q.upload(conv_q);
        GpuBuf d_wk[3], d_wv[3], d_beta[3], d_ck[3], d_cv[3];
        for (int p = 0; p < 3; ++p)
        {
            d_wk[p] = GpuBuf(wk[p].size() * 4); d_wk[p].upload(wk[p]);
            d_wv[p] = GpuBuf(wv[p].size() * 4); d_wv[p].upload(wv[p]);
            d_beta[p] = GpuBuf(ssm_beta[p].size() * 4); d_beta[p].upload(ssm_beta[p]);
            d_ck[p] = GpuBuf(conv_k[p].size() * 4); d_ck[p].upload(conv_k[p]);
            d_cv[p] = GpuBuf(conv_v[p].size() * 4); d_cv[p].upload(conv_v[p]);
        }
        GpuBuf d_ssm_a(ssm_a.size() * 4); d_ssm_a.upload(ssm_a);
        GpuBuf d_dt_b(ssm_dt_bias.size() * 4); d_dt_b.upload(ssm_dt_bias);
        GpuBuf d_ssm_norm(ssm_norm.size() * 4); d_ssm_norm.upload(ssm_norm);
        GpuBuf d_conv_state(init_conv.size() * 4); d_conv_state.upload(init_conv);
        GpuBuf d_ssm_state(init_ssm.size() * 4); d_ssm_state.upload(init_ssm);
        GpuBuf d_conv_snap(static_cast<std::size_t>(M) * init_conv.size() * 4); d_conv_snap.poisonNaN();
        GpuBuf d_ssm_snap(static_cast<std::size_t>(M) * init_ssm.size() * 4); d_ssm_snap.poisonNaN();
        const std::size_t sbytes = gdpScratchBytes(M, H, hl, dk, dv);
        GpuBuf d_scratch(sbytes);
        d_scratch.poisonNaN();
        GpuBuf d_grid_barrier(16 * sizeof(std::uint32_t));
        d_grid_barrier.upload(std::vector<std::uint32_t>(16, 0u));

        GDPMegakernelInvocation inv{};
        inv.prev_epilogue.kind = PrevEpilogueKind::InitWideResFromEmbed;
        inv.prev_epilogue.prev_ar_buf = d_embed.as<const float>();
        inv.streams = d_streams.as<float>();
        inv.mixer_out = d_out.as<float>();
        inv.hc_attn_read = d_hc_attn.as<const float>();
        inv.attn_norm_w = d_attn_norm.as<const float>();
        inv.wq = fp32Desc(d_wq.ptr, q_dim, H);
        inv.wg = fp32Desc(d_wg.ptr, v_dim, H);
        inv.ssm_alpha = fp32Desc(d_alpha.ptr, hl, H);
        inv.wo = fp32Desc(d_wo.ptr, H, v_dim);
        inv.conv_q_w = d_conv_q.as<const float>();
        for (int p = 0; p < 3; ++p)
        {
            inv.wk[p] = fp32Desc(d_wk[p].ptr, q_dim, H);
            inv.wv[p] = fp32Desc(d_wv[p].ptr, v_dim, H);
            inv.ssm_beta[p] = fp32Desc(d_beta[p].ptr, hl, H);
            inv.conv_k_w[p] = d_ck[p].as<const float>();
            inv.conv_v_w[p] = d_cv[p].as<const float>();
        }
        inv.ssm_a = d_ssm_a.as<const float>();
        inv.ssm_dt_bias = d_dt_b.as<const float>();
        inv.ssm_norm_w = d_ssm_norm.as<const float>();
        inv.conv_state = d_conv_state.as<float>();
        inv.ssm_state = d_ssm_state.as<float>();
        inv.conv_snapshot = d_conv_snap.as<float>();
        inv.ssm_snapshot = d_ssm_snap.as<float>();
        inv.save_mtp_snapshot = true;
        inv.d_model = H;
        inv.h_local = hl;
        inv.d_k = dk;
        inv.d_v = dv;
        inv.max_rows = M;
        inv.rms_eps = 1e-5f;
        inv.decay_min = -100.0f;
        inv.scratch = d_scratch.ptr;
        inv.scratch_bytes = sbytes;
        inv.grid_barrier = d_grid_barrier.as<std::uint32_t>();

#ifdef HAVE_CUDA
        cuda::nemochonk::launchNemoChonkGDP(inv, stream.s);
#else
        rocm::nemochonk::launchNemoChonkGDP(inv, stream.s);
#endif
        stream.sync();

        auto all_snap_conv = d_conv_snap.download<float>(static_cast<std::size_t>(M) * init_conv.size());
        auto all_snap_ssm = d_ssm_snap.download<float>(static_cast<std::size_t>(M) * init_ssm.size());
        auto first_conv = d_conv_state.download<float>(init_conv.size());
        auto first_ssm = d_ssm_state.download<float>(init_ssm.size());

        // Last step snapshot (t = M-1) MUST match final post-transaction state to 0-ULP!
        std::vector<float> snap_last_conv(
            all_snap_conv.begin() + static_cast<std::ptrdiff_t>((M - 1) * init_conv.size()),
            all_snap_conv.end());
        std::vector<float> snap_last_ssm(
            all_snap_ssm.begin() + static_cast<std::ptrdiff_t>((M - 1) * init_ssm.size()),
            all_snap_ssm.end());
        expectBitwiseEqual(first_conv, snap_last_conv, "GDP conv_snapshot[M-1] vs final conv_state");
        expectBitwiseEqual(first_ssm, snap_last_ssm, "GDP ssm_snapshot[M-1] vs final ssm_state");

        // Partial-accept rollback: step t=1 snapshot MUST match serial M=1 x2 state to 0-ULP!
        d_conv_state.upload(init_conv);
        d_ssm_state.upload(init_ssm);
        for (int t = 0; t < 2; ++t)
        {
            d_scratch.poisonNaN();
            GDPMegakernelInvocation s_inv = inv;
            s_inv.max_rows = 1;
            s_inv.save_mtp_snapshot = false;
            s_inv.prev_epilogue.prev_ar_buf = d_embed.as<const float>() + static_cast<std::size_t>(t) * H;
            s_inv.streams = d_streams.as<float>() + static_cast<std::size_t>(t) * 3 * H;
            s_inv.mixer_out = d_out.as<float>() + static_cast<std::size_t>(t) * H;
#ifdef HAVE_CUDA
            cuda::nemochonk::launchNemoChonkGDP(s_inv, stream.s);
#else
            rocm::nemochonk::launchNemoChonkGDP(s_inv, stream.s);
#endif
            stream.sync();
        }
        std::vector<float> snap_t1_conv(
            all_snap_conv.begin() + static_cast<std::ptrdiff_t>(1 * init_conv.size()),
            all_snap_conv.begin() + static_cast<std::ptrdiff_t>(2 * init_conv.size()));
        std::vector<float> snap_t1_ssm(
            all_snap_ssm.begin() + static_cast<std::ptrdiff_t>(1 * init_ssm.size()),
            all_snap_ssm.begin() + static_cast<std::ptrdiff_t>(2 * init_ssm.size()));
        expectBitwiseEqual(d_conv_state.download<float>(init_conv.size()), snap_t1_conv, "GDP conv_snapshot[1] vs serial M=1 x2");
        expectBitwiseEqual(d_ssm_state.download<float>(init_ssm.size()), snap_t1_ssm, "GDP ssm_snapshot[1] vs serial M=1 x2");
#endif
    }

    namespace
    {
        std::uint16_t floatToFp16Bits(float v)
        {
            std::uint32_t bits = 0;
            std::memcpy(&bits, &v, sizeof(float));
            const std::uint32_t sign = (bits >> 16) & 0x8000u;
            int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127 + 15;
            std::uint32_t mant = bits & 0x7FFFFFu;
            if (exp <= 0)
                return static_cast<std::uint16_t>(sign);
            if (exp >= 31)
                return static_cast<std::uint16_t>(sign | 0x7C00u);
            return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | (mant >> 13));
        }

        struct QuantisedMatrixHost
        {
            std::vector<std::uint8_t> payload;
            std::vector<std::uint8_t> scales_bytes;
            int rows = 0;
            int cols = 0;
            std::uint8_t codebook_id = 19u;

            MatrixDesc makeDesc(const void *dev_payload, const void *dev_scales) const
            {
                MatrixDesc d{};
                d.encoding = MatrixEncoding::NativeQuantised;
                d.rows = rows;
                d.cols = cols;
                d.nq.payload = static_cast<const std::uint8_t *>(dev_payload);
                d.nq.scales = dev_scales;
                d.nq.n = rows;
                d.nq.k = cols;
                d.nq.blocks_per_row = static_cast<std::uint32_t>(cols / 32);
                d.nq.codebook_id = codebook_id;
                return d;
            }
        };

        // Construct genuine NativeQuantised Q8_0 (cb=19): 32B int8 payload + 2B FP16 scale per block.
        QuantisedMatrixHost makeRandomQ8_0(int N, int K, std::mt19937 &rng)
        {
            QuantisedMatrixHost m{};
            m.rows = N;
            m.cols = K;
            m.codebook_id = 19u;
            const std::size_t nb = static_cast<std::size_t>(K / 32);
            const std::size_t total_blocks = nb * static_cast<std::size_t>(N);
            m.payload.resize(total_blocks * 32u);
            m.scales_bytes.resize(total_blocks * 2u);
            std::uniform_int_distribution<int> qdist(-127, 127);
            std::uniform_real_distribution<float> sdist(0.0002f, 0.0008f);
            auto *sc16 = reinterpret_cast<std::uint16_t *>(m.scales_bytes.data());
            for (std::size_t lin = 0; lin < total_blocks; ++lin)
            {
                sc16[lin] = floatToFp16Bits(sdist(rng));
                auto *q = reinterpret_cast<std::int8_t *>(m.payload.data() + lin * 32u);
                for (int i = 0; i < 32; ++i)
                    q[i] = static_cast<std::int8_t>(qdist(rng));
            }
            return m;
        }

        // Construct genuine NativeQuantised MXFP4 (cb=25): 16B packed E2M1 nibbles + 1-byte E8M0 scale per block.
        // Note: GGML block_mxfp4 stores elements 0..15 in the low nibbles of bytes 0..15 and elements 16..31 in the
        // high nibbles of bytes 0..15 (non-interleaved). Use asymmetric lo/hi nibbles and realistic E8M0 scales
        // (2^-5 .. 2^-3, e = 122..124) so any nibble-ordering or scale-width bug produces a large (> 0.5) error.
        QuantisedMatrixHost makeRandomMXFP4(int N, int K, std::mt19937 &rng)
        {
            QuantisedMatrixHost m{};
            m.rows = N;
            m.cols = K;
            m.codebook_id = 25u;
            const std::size_t nb = static_cast<std::size_t>(K / 32);
            const std::size_t total_blocks = nb * static_cast<std::size_t>(N);
            m.payload.resize(total_blocks * 16u);
            m.scales_bytes.resize(total_blocks);
            std::uniform_int_distribution<int> lo_dist(0, 7);   // positive E2M1 codes for elements 0..15
            std::uniform_int_distribution<int> hi_dist(8, 15);  // negative E2M1 codes for elements 16..31
            std::uniform_int_distribution<int> exp_dist(122, 124);
            for (std::size_t lin = 0; lin < total_blocks; ++lin)
            {
                m.scales_bytes[lin] = static_cast<std::uint8_t>(exp_dist(rng));
                for (int i = 0; i < 16; ++i)
                {
                    const std::uint8_t lo = static_cast<std::uint8_t>(lo_dist(rng));
                    const std::uint8_t hi = static_cast<std::uint8_t>(hi_dist(rng));
                    m.payload[lin * 16u + i] = static_cast<std::uint8_t>(lo | (hi << 4));
                }
            }
            return m;
        }
    } // namespace

    TEST(NemoChonkMegakernelReplay, FFNMoE_Quantised_Q8_0_And_MXFP4_E8M0_CPUvsGPU_0ULP)
    {
        std::mt19937 rng(202612);
        constexpr int M = 4;
        constexpr int H = 256;
        constexpr int D = 128;
        constexpr int E = 32;
        constexpr int K = 4;
        constexpr int F_sh = 256;
        constexpr int F_exp = 256;

        auto streams = randVec(M * 3 * H, rng, 0.25f);
        auto attn_out = randVec(M * H, rng, 0.25f);
        auto shortcut = randVec(M * H, rng, 0.25f);
        auto hc_mix = randVec(9, rng, 0.4f);
        auto hc_write = randVec(3, rng, 0.5f);
        auto hc_read = randVec(3, rng, 0.5f);
        auto ffn_norm = randVec(H, rng, 1.0f);
        auto router_w = randVec(E * H, rng, 0.1f);
        auto router_b = randVec(E, rng, 0.05f);

        auto sh_up = makeRandomQ8_0(F_sh, H, rng);
        auto sh_dn = makeRandomQ8_0(H, F_sh, rng);
        auto lat_dn = makeRandomQ8_0(D, H, rng);

        std::vector<QuantisedMatrixHost> exp_up(E), exp_dn(E);
        std::vector<MatrixDesc> cpu_up_desc(E), cpu_dn_desc(E);
        for (int e = 0; e < E; ++e)
        {
            exp_up[e] = makeRandomMXFP4(F_exp, D, rng);
            exp_dn[e] = makeRandomMXFP4(D, F_exp, rng);
            cpu_up_desc[e] = exp_up[e].makeDesc(exp_up[e].payload.data(), exp_up[e].scales_bytes.data());
            cpu_dn_desc[e] = exp_dn[e].makeDesc(exp_dn[e].payload.data(), exp_dn[e].scales_bytes.data());
        }

        auto cpu_streams = streams;
        std::vector<float> cpu_ar(M * (H + D), 0.0f);
        FFNMoEMegakernelInvocation cpu_inv{};
        cpu_inv.streams = cpu_streams.data();
        cpu_inv.attn_out = attn_out.data();
        cpu_inv.shortcut_in = shortcut.data();
        cpu_inv.output_buf = cpu_ar.data();
        cpu_inv.hc_attn_mix = hc_mix.data();
        cpu_inv.hc_attn_write = hc_write.data();
        cpu_inv.hc_ffn_read = hc_read.data();
        cpu_inv.ffn_norm_w = ffn_norm.data();
        cpu_inv.is_moe = true;
        cpu_inv.routed_fast_q8_mxfp4 = true;
        cpu_inv.routed_fast_cuda_hot = true;
        cpu_inv.shared_up = sh_up.makeDesc(sh_up.payload.data(), sh_up.scales_bytes.data());
        cpu_inv.shared_down = sh_dn.makeDesc(sh_dn.payload.data(), sh_dn.scales_bytes.data());
        cpu_inv.router_w = fp32Desc(router_w.data(), E, H);
        cpu_inv.router_bias = router_b.data();
        cpu_inv.latent_down = lat_dn.makeDesc(lat_dn.payload.data(), lat_dn.scales_bytes.data());
        cpu_inv.routed_up_exps = cpu_up_desc.data();
        cpu_inv.routed_down_exps = cpu_dn_desc.data();
        cpu_inv.d_model = H;
        cpu_inv.d_latent = D;
        cpu_inv.num_experts = E;
        cpu_inv.top_k = K;
        cpu_inv.expert_intermediate = F_exp;
        cpu_inv.max_rows = M;
        cpu_inv.rms_eps = 1e-5f;
        cpu_inv.relu_clamp = 16.0f;
        cpu_inv.expert_scale = 3.16f;
        cpu_inv.expert_norm = true;

        cpu::nemochonk::executeFFNMoE(cpu_inv);

#if defined(HAVE_CUDA) || defined(HAVE_ROCM)
        if (!hasGpuDevice())
            GTEST_SKIP() << "No GPU device available";

        GpuStream stream;
        GpuBuf d_streams(streams.size() * 4); d_streams.upload(streams);
        GpuBuf d_attn_out(attn_out.size() * 4); d_attn_out.upload(attn_out);
        GpuBuf d_shortcut(shortcut.size() * 4); d_shortcut.upload(shortcut);
        GpuBuf d_ar(M * (H + D) * 4);
        GpuBuf d_hc_mix(9 * 4); d_hc_mix.upload(hc_mix);
        GpuBuf d_hc_write(3 * 4); d_hc_write.upload(hc_write);
        GpuBuf d_hc_read(3 * 4); d_hc_read.upload(hc_read);
        GpuBuf d_ffn_norm(H * 4); d_ffn_norm.upload(ffn_norm);
        GpuBuf d_router_w(router_w.size() * 4); d_router_w.upload(router_w);
        GpuBuf d_router_b(router_b.size() * 4); d_router_b.upload(router_b);

        GpuBuf d_sh_up_p(sh_up.payload.size()), d_sh_up_s(sh_up.scales_bytes.size());
        d_sh_up_p.upload(sh_up.payload); d_sh_up_s.upload(sh_up.scales_bytes);
        GpuBuf d_sh_dn_p(sh_dn.payload.size()), d_sh_dn_s(sh_dn.scales_bytes.size());
        d_sh_dn_p.upload(sh_dn.payload); d_sh_dn_s.upload(sh_dn.scales_bytes);
        GpuBuf d_lat_dn_p(lat_dn.payload.size()), d_lat_dn_s(lat_dn.scales_bytes.size());
        d_lat_dn_p.upload(lat_dn.payload); d_lat_dn_s.upload(lat_dn.scales_bytes);

        std::vector<GpuBuf> d_up_p(E), d_up_s(E), d_dn_p(E), d_dn_s(E);
        std::vector<MatrixDesc> h_up_desc(E), h_dn_desc(E);
        for (int e = 0; e < E; ++e)
        {
            d_up_p[e] = GpuBuf(exp_up[e].payload.size()); d_up_p[e].upload(exp_up[e].payload);
            d_up_s[e] = GpuBuf(exp_up[e].scales_bytes.size()); d_up_s[e].upload(exp_up[e].scales_bytes);
            d_dn_p[e] = GpuBuf(exp_dn[e].payload.size()); d_dn_p[e].upload(exp_dn[e].payload);
            d_dn_s[e] = GpuBuf(exp_dn[e].scales_bytes.size()); d_dn_s[e].upload(exp_dn[e].scales_bytes);
            h_up_desc[e] = exp_up[e].makeDesc(d_up_p[e].ptr, d_up_s[e].ptr);
            h_dn_desc[e] = exp_dn[e].makeDesc(d_dn_p[e].ptr, d_dn_s[e].ptr);
        }
        GpuBuf d_up_tbl(E * sizeof(MatrixDesc)); d_up_tbl.upload(h_up_desc);
        GpuBuf d_dn_tbl(E * sizeof(MatrixDesc)); d_dn_tbl.upload(h_dn_desc);

        const std::size_t sbytes = ffnMoeScratchBytes(M, H, true, F_sh, D, E, K, F_exp);
        GpuBuf d_scratch(sbytes);
        d_scratch.poisonNaN();
        GpuBuf d_grid_barrier(16 * sizeof(std::uint32_t));
        d_grid_barrier.upload(std::vector<std::uint32_t>(16, 0u));

        FFNMoEMegakernelInvocation gpu_inv = cpu_inv;
        gpu_inv.streams = d_streams.as<float>();
        gpu_inv.attn_out = d_attn_out.as<const float>();
        gpu_inv.shortcut_in = d_shortcut.as<const float>();
        gpu_inv.output_buf = d_ar.as<float>();
        gpu_inv.hc_attn_mix = d_hc_mix.as<const float>();
        gpu_inv.hc_attn_write = d_hc_write.as<const float>();
        gpu_inv.hc_ffn_read = d_hc_read.as<const float>();
        gpu_inv.ffn_norm_w = d_ffn_norm.as<const float>();
        gpu_inv.shared_up = sh_up.makeDesc(d_sh_up_p.ptr, d_sh_up_s.ptr);
        gpu_inv.shared_down = sh_dn.makeDesc(d_sh_dn_p.ptr, d_sh_dn_s.ptr);
        gpu_inv.router_w = fp32Desc(d_router_w.ptr, E, H);
        gpu_inv.router_bias = d_router_b.as<const float>();
        gpu_inv.latent_down = lat_dn.makeDesc(d_lat_dn_p.ptr, d_lat_dn_s.ptr);
        gpu_inv.routed_up_exps = d_up_tbl.as<const MatrixDesc>();
        gpu_inv.routed_down_exps = d_dn_tbl.as<const MatrixDesc>();
        gpu_inv.scratch = d_scratch.ptr;
        gpu_inv.scratch_bytes = sbytes;
        gpu_inv.grid_barrier = d_grid_barrier.as<std::uint32_t>();

#ifdef HAVE_CUDA
        cuda::nemochonk::launchNemoChonkFFNMoE(gpu_inv, stream.s);
#else
        rocm::nemochonk::launchNemoChonkFFNMoE(gpu_inv, stream.s);
#endif
        stream.sync();
        auto gpu_ar = d_ar.download<float>(M * (H + D));
        // Prove routed MXFP4 latent slice [H .. H+D) has substantial signal AND tight parity
        // (catches E8M0 scale misreads and interleaved-vs-split MXFP4 nibble-ordering bugs!).
        float routed_max_abs = 0.0f;
        float routed_max_diff = 0.0f;
        for (int r = 0; r < M; ++r)
        {
            for (int c = H; c < H + D; ++c)
            {
                const std::size_t idx = static_cast<std::size_t>(r) * (H + D) + static_cast<std::size_t>(c);
                routed_max_abs = std::max(routed_max_abs, std::fabs(cpu_ar[idx]));
                routed_max_diff = std::max(routed_max_diff, std::fabs(cpu_ar[idx] - gpu_ar[idx]));
            }
        }
        EXPECT_GT(routed_max_abs, 0.2f);
        EXPECT_LT(routed_max_diff, std::max(3e-2f, 0.02f * routed_max_abs));
        EXPECT_LT(maxAbsDiff(cpu_ar, gpu_ar), std::max(3e-2f, 0.02f * routed_max_abs));

        // Serial M=1 x4 -> strict 0-ULP bitwise equivalence on Q8_0 + MXFP4 Fast path!
        d_streams.upload(streams);
        for (int t = 0; t < M; ++t)
        {
            d_scratch.poisonNaN();
            FFNMoEMegakernelInvocation s_inv = gpu_inv;
            s_inv.max_rows = 1;
            s_inv.streams = d_streams.as<float>() + static_cast<std::size_t>(t) * 3 * H;
            s_inv.attn_out = d_attn_out.as<const float>() + static_cast<std::size_t>(t) * H;
            s_inv.shortcut_in = d_shortcut.as<const float>() + static_cast<std::size_t>(t) * H;
            s_inv.output_buf = d_ar.as<float>() + static_cast<std::size_t>(t) * (H + D);
#ifdef HAVE_CUDA
            cuda::nemochonk::launchNemoChonkFFNMoE(s_inv, stream.s);
#else
            rocm::nemochonk::launchNemoChonkFFNMoE(s_inv, stream.s);
#endif
            stream.sync();
        }
        auto serial_ar = d_ar.download<float>(M * (H + D));
        expectBitwiseEqual(serial_ar, gpu_ar, "MoE Q8_0+MXFP4 E8M0 output serial M=1 vs grouped M=4");
#endif
    }

    TEST(NemoChonkMegakernelReplay, FFNMoE_Prefill_M32_Q8_0_MXFP4_HeavyAndLight_Replay)
    {
        // Exercises the M > 16 prefill MoE megakernel path on both heavy (cnt >= 16) and light
        // (1 <= cnt < 16) routed experts: CUDA Warp-Local INT8 Tensor Core m16n8k32 + fused
        // Routed UP->Q8 overlay, and ROCm 2-WG/CU flat batched 64x64 + SGPR light-expert MXFP4!
        std::mt19937 rng(31415);
        constexpr int M = 32;
        constexpr int H = 256;
        constexpr int D = 128;
        constexpr int E = 32;
        constexpr int K = 4;
        constexpr int F_sh = 256;
        constexpr int F_exp = 256;

        auto streams = randVec(M * 3 * H, rng, 0.2f);
        auto attn_out = randVec(M * H, rng, 0.2f);
        auto shortcut = randVec(M * H, rng, 0.2f);
        auto hc_mix = randVec(9, rng, 0.4f);
        auto hc_write = randVec(3, rng, 0.5f);
        auto hc_read = randVec(3, rng, 0.5f);
        auto ffn_norm = randVec(H, rng, 1.0f);
        auto router_w = randVec(E * H, rng, 0.08f);
        auto router_b = randVec(E, rng, 0.05f);
        // Bias experts 0..1 high so they reliably hit heavy (cnt >= 16) while others hit light (1..15)!
        router_b[0] = 3.5f;
        router_b[1] = 3.2f;

        auto sh_up = makeRandomQ8_0(F_sh, H, rng);
        auto sh_dn = makeRandomQ8_0(H, F_sh, rng);
        auto lat_dn = makeRandomQ8_0(D, H, rng);

        std::vector<QuantisedMatrixHost> exp_up(E), exp_dn(E);
        std::vector<MatrixDesc> cpu_up_desc(E), cpu_dn_desc(E);
        for (int e = 0; e < E; ++e)
        {
            exp_up[e] = makeRandomMXFP4(F_exp, D, rng);
            exp_dn[e] = makeRandomMXFP4(D, F_exp, rng);
            cpu_up_desc[e] = exp_up[e].makeDesc(exp_up[e].payload.data(), exp_up[e].scales_bytes.data());
            cpu_dn_desc[e] = exp_dn[e].makeDesc(exp_dn[e].payload.data(), exp_dn[e].scales_bytes.data());
        }

        auto cpu_streams = streams;
        std::vector<float> cpu_ar(M * (H + D), 0.0f);
        FFNMoEMegakernelInvocation cpu_inv{};
        cpu_inv.streams = cpu_streams.data();
        cpu_inv.attn_out = attn_out.data();
        cpu_inv.shortcut_in = shortcut.data();
        cpu_inv.output_buf = cpu_ar.data();
        cpu_inv.hc_attn_mix = hc_mix.data();
        cpu_inv.hc_attn_write = hc_write.data();
        cpu_inv.hc_ffn_read = hc_read.data();
        cpu_inv.ffn_norm_w = ffn_norm.data();
        cpu_inv.is_moe = true;
        cpu_inv.routed_fast_q8_mxfp4 = true;
        cpu_inv.routed_fast_cuda_hot = true;
        cpu_inv.shared_up = sh_up.makeDesc(sh_up.payload.data(), sh_up.scales_bytes.data());
        cpu_inv.shared_down = sh_dn.makeDesc(sh_dn.payload.data(), sh_dn.scales_bytes.data());
        cpu_inv.router_w = fp32Desc(router_w.data(), E, H);
        cpu_inv.router_bias = router_b.data();
        cpu_inv.latent_down = lat_dn.makeDesc(lat_dn.payload.data(), lat_dn.scales_bytes.data());
        cpu_inv.routed_up_exps = cpu_up_desc.data();
        cpu_inv.routed_down_exps = cpu_dn_desc.data();
        cpu_inv.d_model = H;
        cpu_inv.d_latent = D;
        cpu_inv.num_experts = E;
        cpu_inv.top_k = K;
        cpu_inv.expert_intermediate = F_exp;
        cpu_inv.max_rows = M;
        cpu_inv.rms_eps = 1e-5f;
        cpu_inv.relu_clamp = 16.0f;
        cpu_inv.expert_scale = 3.16f;
        cpu_inv.expert_norm = true;

        cpu::nemochonk::executeFFNMoE(cpu_inv);

#if defined(HAVE_CUDA) || defined(HAVE_ROCM)
        if (!hasGpuDevice())
            GTEST_SKIP() << "No GPU device available";

        GpuStream stream;
        GpuBuf d_streams(streams.size() * 4); d_streams.upload(streams);
        GpuBuf d_attn_out(attn_out.size() * 4); d_attn_out.upload(attn_out);
        GpuBuf d_shortcut(shortcut.size() * 4); d_shortcut.upload(shortcut);
        GpuBuf d_ar(M * (H + D) * 4);
        GpuBuf d_hc_mix(9 * 4); d_hc_mix.upload(hc_mix);
        GpuBuf d_hc_write(3 * 4); d_hc_write.upload(hc_write);
        GpuBuf d_hc_read(3 * 4); d_hc_read.upload(hc_read);
        GpuBuf d_ffn_norm(H * 4); d_ffn_norm.upload(ffn_norm);
        GpuBuf d_router_w(router_w.size() * 4); d_router_w.upload(router_w);
        GpuBuf d_router_b(router_b.size() * 4); d_router_b.upload(router_b);

        GpuBuf d_sh_up_p(sh_up.payload.size()), d_sh_up_s(sh_up.scales_bytes.size());
        d_sh_up_p.upload(sh_up.payload); d_sh_up_s.upload(sh_up.scales_bytes);
        GpuBuf d_sh_dn_p(sh_dn.payload.size()), d_sh_dn_s(sh_dn.scales_bytes.size());
        d_sh_dn_p.upload(sh_dn.payload); d_sh_dn_s.upload(sh_dn.scales_bytes);
        GpuBuf d_lat_dn_p(lat_dn.payload.size()), d_lat_dn_s(lat_dn.scales_bytes.size());
        d_lat_dn_p.upload(lat_dn.payload); d_lat_dn_s.upload(lat_dn.scales_bytes);

        std::vector<GpuBuf> d_up_p(E), d_up_s(E), d_dn_p(E), d_dn_s(E);
        std::vector<MatrixDesc> h_up_desc(E), h_dn_desc(E);
        for (int e = 0; e < E; ++e)
        {
            d_up_p[e] = GpuBuf(exp_up[e].payload.size()); d_up_p[e].upload(exp_up[e].payload);
            d_up_s[e] = GpuBuf(exp_up[e].scales_bytes.size()); d_up_s[e].upload(exp_up[e].scales_bytes);
            d_dn_p[e] = GpuBuf(exp_dn[e].payload.size()); d_dn_p[e].upload(exp_dn[e].payload);
            d_dn_s[e] = GpuBuf(exp_dn[e].scales_bytes.size()); d_dn_s[e].upload(exp_dn[e].scales_bytes);
            h_up_desc[e] = exp_up[e].makeDesc(d_up_p[e].ptr, d_up_s[e].ptr);
            h_dn_desc[e] = exp_dn[e].makeDesc(d_dn_p[e].ptr, d_dn_s[e].ptr);
        }
        GpuBuf d_up_tbl(E * sizeof(MatrixDesc)); d_up_tbl.upload(h_up_desc);
        GpuBuf d_dn_tbl(E * sizeof(MatrixDesc)); d_dn_tbl.upload(h_dn_desc);

        const std::size_t sbytes = ffnMoeScratchBytes(M, H, true, F_sh, D, E, K, F_exp);
        GpuBuf d_scratch(sbytes);
        d_scratch.poisonNaN();
        GpuBuf d_grid_barrier(16 * sizeof(std::uint32_t));
        d_grid_barrier.upload(std::vector<std::uint32_t>(16, 0u));

        FFNMoEMegakernelInvocation gpu_inv = cpu_inv;
        gpu_inv.streams = d_streams.as<float>();
        gpu_inv.attn_out = d_attn_out.as<const float>();
        gpu_inv.shortcut_in = d_shortcut.as<const float>();
        gpu_inv.output_buf = d_ar.as<float>();
        gpu_inv.hc_attn_mix = d_hc_mix.as<const float>();
        gpu_inv.hc_attn_write = d_hc_write.as<const float>();
        gpu_inv.hc_ffn_read = d_hc_read.as<const float>();
        gpu_inv.ffn_norm_w = d_ffn_norm.as<const float>();
        gpu_inv.shared_up = sh_up.makeDesc(d_sh_up_p.ptr, d_sh_up_s.ptr);
        gpu_inv.shared_down = sh_dn.makeDesc(d_sh_dn_p.ptr, d_sh_dn_s.ptr);
        gpu_inv.router_w = fp32Desc(d_router_w.ptr, E, H);
        gpu_inv.router_bias = d_router_b.as<const float>();
        gpu_inv.latent_down = lat_dn.makeDesc(d_lat_dn_p.ptr, d_lat_dn_s.ptr);
        gpu_inv.routed_up_exps = d_up_tbl.as<const MatrixDesc>();
        gpu_inv.routed_down_exps = d_dn_tbl.as<const MatrixDesc>();
        gpu_inv.scratch = d_scratch.ptr;
        gpu_inv.scratch_bytes = sbytes;
        gpu_inv.grid_barrier = d_grid_barrier.as<std::uint32_t>();

#ifdef HAVE_CUDA
        cuda::nemochonk::launchNemoChonkFFNMoE(gpu_inv, stream.s);
#else
        rocm::nemochonk::launchNemoChonkFFNMoE(gpu_inv, stream.s);
#endif
        stream.sync();
        auto gpu_ar1 = d_ar.download<float>(M * (H + D));
        // Verify BOTH heavy (cnt >= 9) and light (1 <= cnt < 9) routed MXFP4 experts produce
        // substantial non-trivial latent output matching CPU FP32 reference (catches split-vs-interleaved
        // MXFP4 nibble-order regressions in both heavy GEMM and light GEMV paths!).
        float routed_max_abs = 0.0f;
        float routed_max_diff = 0.0f;
        for (int r = 0; r < M; ++r)
        {
            for (int c = H; c < H + D; ++c)
            {
                const std::size_t idx = static_cast<std::size_t>(r) * (H + D) + static_cast<std::size_t>(c);
                routed_max_abs = std::max(routed_max_abs, std::fabs(cpu_ar[idx]));
                routed_max_diff = std::max(routed_max_diff, std::fabs(cpu_ar[idx] - gpu_ar1[idx]));
            }
        }
        EXPECT_GT(routed_max_abs, 0.2f);
        EXPECT_LT(routed_max_diff, std::max(5e-2f, 0.02f * routed_max_abs));
        EXPECT_LT(maxAbsDiff(cpu_ar, gpu_ar1), std::max(5e-2f, 0.02f * routed_max_abs));

        // Repeat replay with NaN-poisoned scratch must be 0-ULP bitwise identical!
        d_streams.upload(streams);
        d_scratch.poisonNaN();
#ifdef HAVE_CUDA
        cuda::nemochonk::launchNemoChonkFFNMoE(gpu_inv, stream.s);
#else
        rocm::nemochonk::launchNemoChonkFFNMoE(gpu_inv, stream.s);
#endif
        stream.sync();
        auto gpu_ar2 = d_ar.download<float>(M * (H + D));
        expectBitwiseEqual(gpu_ar1, gpu_ar2, "MoE Prefill M=32 repeat replay determinism");
#endif
    }

    TEST(NemoChonkMegakernelReplay, GDP_Prefill_M32_SMEMStagedAndChunkedConv_0ULP)
    {
        // Exercises M = 32 prefill GDP megakernel (CUDA SMEM-staged B=8 recurrence + chunked
        // conv1d + parallel decay/beta precompute + batched kABRT=8 ssm_alpha/beta, and ROCm
        // parallel decay/beta + chunked conv1d) against CPU FP32 reference AND serial M=1 x 32!
        std::mt19937 rng(27182);
        constexpr int M = 32;
        constexpr int H = 256;
        constexpr int hl = 2;
        constexpr int dk = 128;
        constexpr int dv = 64;
        constexpr int q_dim = hl * dk;
        constexpr int v_dim = hl * dv;
        constexpr int local_ch = q_dim + 3 * (q_dim + v_dim);

        auto embed = randVec(M * H, rng, 0.15f);
        auto hc_read = randVec(3, rng, 0.5f);
        auto attn_norm = randVec(H, rng, 1.0f);
        auto ssm_norm = randVec(v_dim, rng, 1.0f);
        auto ssm_dt = randVec(hl, rng, 0.1f);
        std::vector<float> ssm_a(hl, -0.5f);
        auto conv_q = randVec(q_dim * 4, rng, 0.25f);
        std::vector<float> conv_k[3], conv_v[3];
        for (int p = 0; p < 3; ++p)
        {
            conv_k[p] = randVec(q_dim * 4, rng, 0.25f);
            conv_v[p] = randVec(v_dim * 4, rng, 0.25f);
        }
        auto wq = makeRandomQ8_0(q_dim, H, rng);
        auto wg = makeRandomQ8_0(v_dim, H, rng);
        auto wo = makeRandomQ8_0(H, v_dim, rng);
        auto w_alpha = makeRandomQ8_0(hl, H, rng);
        QuantisedMatrixHost wk[3], wv[3], w_beta[3];
        for (int p = 0; p < 3; ++p)
        {
            wk[p] = makeRandomQ8_0(q_dim, H, rng);
            wv[p] = makeRandomQ8_0(v_dim, H, rng);
            w_beta[p] = makeRandomQ8_0(hl, H, rng);
        }
        auto init_conv = randVec(3 * local_ch, rng, 0.1f);
        auto init_ssm = randVec(hl * dk * dv, rng, 0.1f);

        std::vector<float> cpu_streams(M * 3 * H, 0.0f);
        std::vector<float> cpu_out(M * H, 0.0f);
        auto cpu_conv = init_conv;
        auto cpu_ssm = init_ssm;

        GDPMegakernelInvocation cpu_inv{};
        cpu_inv.prev_epilogue.kind = PrevEpilogueKind::InitWideResFromEmbed;
        cpu_inv.prev_epilogue.prev_ar_buf = embed.data();
        cpu_inv.streams = cpu_streams.data();
        cpu_inv.mixer_out = cpu_out.data();
        cpu_inv.hc_attn_read = hc_read.data();
        cpu_inv.attn_norm_w = attn_norm.data();
        cpu_inv.wq = wq.makeDesc(wq.payload.data(), wq.scales_bytes.data());
        cpu_inv.wg = wg.makeDesc(wg.payload.data(), wg.scales_bytes.data());
        cpu_inv.wo = wo.makeDesc(wo.payload.data(), wo.scales_bytes.data());
        cpu_inv.ssm_alpha = w_alpha.makeDesc(w_alpha.payload.data(), w_alpha.scales_bytes.data());
        cpu_inv.conv_q_w = conv_q.data();
        for (int p = 0; p < 3; ++p)
        {
            cpu_inv.wk[p] = wk[p].makeDesc(wk[p].payload.data(), wk[p].scales_bytes.data());
            cpu_inv.wv[p] = wv[p].makeDesc(wv[p].payload.data(), wv[p].scales_bytes.data());
            cpu_inv.ssm_beta[p] = w_beta[p].makeDesc(w_beta[p].payload.data(), w_beta[p].scales_bytes.data());
            cpu_inv.conv_k_w[p] = conv_k[p].data();
            cpu_inv.conv_v_w[p] = conv_v[p].data();
        }
        cpu_inv.ssm_a = ssm_a.data();
        cpu_inv.ssm_dt_bias = ssm_dt.data();
        cpu_inv.ssm_norm_w = ssm_norm.data();
        cpu_inv.conv_state = cpu_conv.data();
        cpu_inv.ssm_state = cpu_ssm.data();
        cpu_inv.d_model = H;
        cpu_inv.h_local = hl;
        cpu_inv.d_k = dk;
        cpu_inv.d_v = dv;
        cpu_inv.max_rows = M;
        cpu_inv.rms_eps = 1e-5f;
        cpu_inv.decay_min = -4.0f;

        cpu::nemochonk::executeGDP(cpu_inv);

#if defined(HAVE_CUDA) || defined(HAVE_ROCM)
        if (!hasGpuDevice())
            GTEST_SKIP() << "No GPU device available";

        GpuStream stream;
        GpuBuf d_embed(embed.size() * 4); d_embed.upload(embed);
        GpuBuf d_streams(M * 3 * H * 4);
        GpuBuf d_out(M * H * 4);
        GpuBuf d_hc_read(3 * 4); d_hc_read.upload(hc_read);
        GpuBuf d_attn_norm(H * 4); d_attn_norm.upload(attn_norm);
        GpuBuf d_ssm_norm(v_dim * 4); d_ssm_norm.upload(ssm_norm);
        GpuBuf d_ssm_dt(hl * 4); d_ssm_dt.upload(ssm_dt);
        GpuBuf d_ssm_a(hl * 4); d_ssm_a.upload(ssm_a);
        GpuBuf d_conv_q(conv_q.size() * 4); d_conv_q.upload(conv_q);
        GpuBuf d_conv_k[3], d_conv_v[3];
        GpuBuf d_wq_p(wq.payload.size()), d_wq_s(wq.scales_bytes.size());
        d_wq_p.upload(wq.payload); d_wq_s.upload(wq.scales_bytes);
        GpuBuf d_wg_p(wg.payload.size()), d_wg_s(wg.scales_bytes.size());
        d_wg_p.upload(wg.payload); d_wg_s.upload(wg.scales_bytes);
        GpuBuf d_wo_p(wo.payload.size()), d_wo_s(wo.scales_bytes.size());
        d_wo_p.upload(wo.payload); d_wo_s.upload(wo.scales_bytes);
        GpuBuf d_wa_p(w_alpha.payload.size()), d_wa_s(w_alpha.scales_bytes.size());
        d_wa_p.upload(w_alpha.payload); d_wa_s.upload(w_alpha.scales_bytes);
        GpuBuf d_wk_p[3], d_wk_s[3], d_wv_p[3], d_wv_s[3], d_wb_p[3], d_wb_s[3];
        for (int p = 0; p < 3; ++p)
        {
            d_conv_k[p] = GpuBuf(conv_k[p].size() * 4); d_conv_k[p].upload(conv_k[p]);
            d_conv_v[p] = GpuBuf(conv_v[p].size() * 4); d_conv_v[p].upload(conv_v[p]);
            d_wk_p[p] = GpuBuf(wk[p].payload.size()); d_wk_p[p].upload(wk[p].payload);
            d_wk_s[p] = GpuBuf(wk[p].scales_bytes.size()); d_wk_s[p].upload(wk[p].scales_bytes);
            d_wv_p[p] = GpuBuf(wv[p].payload.size()); d_wv_p[p].upload(wv[p].payload);
            d_wv_s[p] = GpuBuf(wv[p].scales_bytes.size()); d_wv_s[p].upload(wv[p].scales_bytes);
            d_wb_p[p] = GpuBuf(w_beta[p].payload.size()); d_wb_p[p].upload(w_beta[p].payload);
            d_wb_s[p] = GpuBuf(w_beta[p].scales_bytes.size()); d_wb_s[p].upload(w_beta[p].scales_bytes);
        }
        GpuBuf d_conv_state(init_conv.size() * 4); d_conv_state.upload(init_conv);
        GpuBuf d_ssm_state(init_ssm.size() * 4); d_ssm_state.upload(init_ssm);
        const std::size_t sbytes = gdpScratchBytes(M, H, hl, dk, dv);
        GpuBuf d_scratch(sbytes);
        d_scratch.poisonNaN();
        GpuBuf d_grid_barrier(16 * sizeof(std::uint32_t));
        d_grid_barrier.upload(std::vector<std::uint32_t>(16, 0u));

        GDPMegakernelInvocation gpu_inv = cpu_inv;
        gpu_inv.prev_epilogue.prev_ar_buf = d_embed.as<const float>();
        gpu_inv.streams = d_streams.as<float>();
        gpu_inv.mixer_out = d_out.as<float>();
        gpu_inv.hc_attn_read = d_hc_read.as<const float>();
        gpu_inv.attn_norm_w = d_attn_norm.as<const float>();
        gpu_inv.wq = wq.makeDesc(d_wq_p.ptr, d_wq_s.ptr);
        gpu_inv.wg = wg.makeDesc(d_wg_p.ptr, d_wg_s.ptr);
        gpu_inv.wo = wo.makeDesc(d_wo_p.ptr, d_wo_s.ptr);
        gpu_inv.ssm_alpha = w_alpha.makeDesc(d_wa_p.ptr, d_wa_s.ptr);
        gpu_inv.conv_q_w = d_conv_q.as<const float>();
        for (int p = 0; p < 3; ++p)
        {
            gpu_inv.wk[p] = wk[p].makeDesc(d_wk_p[p].ptr, d_wk_s[p].ptr);
            gpu_inv.wv[p] = wv[p].makeDesc(d_wv_p[p].ptr, d_wv_s[p].ptr);
            gpu_inv.ssm_beta[p] = w_beta[p].makeDesc(d_wb_p[p].ptr, d_wb_s[p].ptr);
            gpu_inv.conv_k_w[p] = d_conv_k[p].as<const float>();
            gpu_inv.conv_v_w[p] = d_conv_v[p].as<const float>();
        }
        gpu_inv.ssm_a = d_ssm_a.as<const float>();
        gpu_inv.ssm_dt_bias = d_ssm_dt.as<const float>();
        gpu_inv.ssm_norm_w = d_ssm_norm.as<const float>();
        gpu_inv.conv_state = d_conv_state.as<float>();
        gpu_inv.ssm_state = d_ssm_state.as<float>();
        gpu_inv.scratch = d_scratch.ptr;
        gpu_inv.scratch_bytes = sbytes;
        gpu_inv.grid_barrier = d_grid_barrier.as<std::uint32_t>();

#ifdef HAVE_CUDA
        cuda::nemochonk::launchNemoChonkGDP(gpu_inv, stream.s);
#else
        rocm::nemochonk::launchNemoChonkGDP(gpu_inv, stream.s);
#endif
        stream.sync();
        auto gpu_out1 = d_out.download<float>(M * H);
        auto gpu_ssm1 = d_ssm_state.download<float>(init_ssm.size());
        auto gpu_conv1 = d_conv_state.download<float>(init_conv.size());
        EXPECT_LT(maxAbsDiff(cpu_out, gpu_out1), 3e-2f);
        EXPECT_LT(maxAbsDiff(cpu_ssm, gpu_ssm1), 3e-2f);
        EXPECT_LT(maxAbsDiff(cpu_conv, gpu_conv1), 3e-2f);

        // Repeat replay with NaN-poisoned scratch must be 0-ULP bitwise identical!
        d_conv_state.upload(init_conv);
        d_ssm_state.upload(init_ssm);
        d_scratch.poisonNaN();
#ifdef HAVE_CUDA
        cuda::nemochonk::launchNemoChonkGDP(gpu_inv, stream.s);
#else
        rocm::nemochonk::launchNemoChonkGDP(gpu_inv, stream.s);
#endif
        stream.sync();
        expectBitwiseEqual(gpu_out1, d_out.download<float>(M * H), "GDP Prefill M=32 repeat replay mixer_out");
        expectBitwiseEqual(gpu_ssm1, d_ssm_state.download<float>(init_ssm.size()), "GDP Prefill M=32 repeat replay ssm_state");
        expectBitwiseEqual(gpu_conv1, d_conv_state.download<float>(init_conv.size()), "GDP Prefill M=32 repeat replay conv_state");
#endif
    }

    /**
     * @brief Wave 4 focused decode regression: verifies BOTH Q8_0 and FP32 `ssm_alpha`/`ssm_beta[0..2]`
     *        decode paths and proves exact 0-ULP serial (`4 x M=1`) == grouped (`M=4` RT=4) equivalence
     *        plus CPU reference parity with NaN-poisoned scratch.
     */
    TEST(NemoChonkMegakernelReplay, GDP_Decode_SSMAlphaBeta_M1vsM4_0ULP_Parity)
    {
#if defined(HAVE_CUDA) || defined(HAVE_ROCM)
        if (!hasGpuDevice())
            GTEST_SKIP() << "No GPU device available";
        constexpr int M = 4;
        constexpr int H = 256;
        constexpr int hl = 6;
        constexpr int dk = 128;
        constexpr int dv = 64;
        constexpr int q_dim = hl * dk;
        constexpr int v_dim = hl * dv;
        constexpr int local_ch = q_dim + 3 * (q_dim + v_dim);

        std::mt19937 rng(4242);
        auto makeFp32 = [](const float *p, int r, int c) {
            MatrixDesc d{};
            d.encoding = MatrixEncoding::FP32;
            d.rows = r;
            d.cols = c;
            d.floating_data = p;
            return d;
        };
        auto embed = randVec(M * H, rng, 0.35f);
        auto hc_read = randVec(3, rng, 0.4f);
        auto attn_norm = randVec(H, rng, 0.5f);
        auto ssm_a = randVec(hl, rng, 0.5f);
        for (float &x : ssm_a) x = -std::fabs(x) - 0.1f;
        auto ssm_dt = randVec(hl, rng, 0.2f);
        auto ssm_norm = randVec(v_dim, rng, 0.5f);
        auto conv_q = randVec(q_dim * 4, rng, 0.25f);
        std::vector<float> conv_k[3], conv_v[3];
        for (int p = 0; p < 3; ++p)
        {
            conv_k[p] = randVec(q_dim * 4, rng, 0.25f);
            conv_v[p] = randVec(v_dim * 4, rng, 0.25f);
        }
        auto init_conv = randVec(3 * local_ch, rng, 0.2f);
        auto init_ssm = randVec(hl * dk * dv, rng, 0.15f);

        auto wq = makeRandomQ8_0(q_dim, H, rng);
        auto wg = makeRandomQ8_0(v_dim, H, rng);
        auto wo = makeRandomQ8_0(H, v_dim, rng);
        QuantisedMatrixHost wk[3], wv[3];
        for (int p = 0; p < 3; ++p)
        {
            wk[p] = makeRandomQ8_0(q_dim, H, rng);
            wv[p] = makeRandomQ8_0(v_dim, H, rng);
        }
        auto w_alpha_q8 = makeRandomQ8_0(hl, H, rng);
        QuantisedMatrixHost w_beta_q8[3];
        for (int p = 0; p < 3; ++p)
            w_beta_q8[p] = makeRandomQ8_0(hl, H, rng);
        auto w_alpha_f32 = randVec(hl * H, rng, 0.1f);
        std::vector<float> w_beta_f32[3];
        for (int p = 0; p < 3; ++p)
            w_beta_f32[p] = randVec(hl * H, rng, 0.1f);

        GpuStream stream;
        GpuBuf d_embed(embed.size() * 4); d_embed.upload(embed);
        GpuBuf d_streams(M * 3 * H * 4);
        GpuBuf d_out(M * H * 4);
        GpuBuf d_hc_read(hc_read.size() * 4); d_hc_read.upload(hc_read);
        GpuBuf d_attn_norm(attn_norm.size() * 4); d_attn_norm.upload(attn_norm);
        GpuBuf d_ssm_a(ssm_a.size() * 4); d_ssm_a.upload(ssm_a);
        GpuBuf d_ssm_dt(ssm_dt.size() * 4); d_ssm_dt.upload(ssm_dt);
        GpuBuf d_ssm_norm(ssm_norm.size() * 4); d_ssm_norm.upload(ssm_norm);
        GpuBuf d_conv_q(conv_q.size() * 4); d_conv_q.upload(conv_q);
        GpuBuf d_wq_p(wq.payload.size()); d_wq_p.upload(wq.payload);
        GpuBuf d_wq_s(wq.scales_bytes.size()); d_wq_s.upload(wq.scales_bytes);
        GpuBuf d_wg_p(wg.payload.size()); d_wg_p.upload(wg.payload);
        GpuBuf d_wg_s(wg.scales_bytes.size()); d_wg_s.upload(wg.scales_bytes);
        GpuBuf d_wo_p(wo.payload.size()); d_wo_p.upload(wo.payload);
        GpuBuf d_wo_s(wo.scales_bytes.size()); d_wo_s.upload(wo.scales_bytes);
        GpuBuf d_wa_p(w_alpha_q8.payload.size()); d_wa_p.upload(w_alpha_q8.payload);
        GpuBuf d_wa_s(w_alpha_q8.scales_bytes.size()); d_wa_s.upload(w_alpha_q8.scales_bytes);
        GpuBuf d_wa_f32(w_alpha_f32.size() * 4); d_wa_f32.upload(w_alpha_f32);
        GpuBuf d_conv_k[3], d_conv_v[3], d_wk_p[3], d_wk_s[3], d_wv_p[3], d_wv_s[3], d_wb_p[3], d_wb_s[3], d_wb_f32[3];
        for (int p = 0; p < 3; ++p)
        {
            d_conv_k[p] = GpuBuf(conv_k[p].size() * 4); d_conv_k[p].upload(conv_k[p]);
            d_conv_v[p] = GpuBuf(conv_v[p].size() * 4); d_conv_v[p].upload(conv_v[p]);
            d_wk_p[p] = GpuBuf(wk[p].payload.size()); d_wk_p[p].upload(wk[p].payload);
            d_wk_s[p] = GpuBuf(wk[p].scales_bytes.size()); d_wk_s[p].upload(wk[p].scales_bytes);
            d_wv_p[p] = GpuBuf(wv[p].payload.size()); d_wv_p[p].upload(wv[p].payload);
            d_wv_s[p] = GpuBuf(wv[p].scales_bytes.size()); d_wv_s[p].upload(wv[p].scales_bytes);
            d_wb_p[p] = GpuBuf(w_beta_q8[p].payload.size()); d_wb_p[p].upload(w_beta_q8[p].payload);
            d_wb_s[p] = GpuBuf(w_beta_q8[p].scales_bytes.size()); d_wb_s[p].upload(w_beta_q8[p].scales_bytes);
            d_wb_f32[p] = GpuBuf(w_beta_f32[p].size() * 4); d_wb_f32[p].upload(w_beta_f32[p]);
        }
        GpuBuf d_conv_state(init_conv.size() * 4);
        GpuBuf d_ssm_state(init_ssm.size() * 4);
        const std::size_t sbytes = gdpScratchBytes(M, H, hl, dk, dv);
        GpuBuf d_scratch(sbytes);
        GpuBuf d_grid_barrier(16 * sizeof(std::uint32_t));
        d_grid_barrier.upload(std::vector<std::uint32_t>(16, 0u));

        for (bool use_q8_ab : {true, false})
        {
            const std::string tag = use_q8_ab ? "Q8_0_ab" : "FP32_ab";
            // 1. CPU reference
            std::vector<float> cpu_streams(M * 3 * H, 0.0f), cpu_out(M * H, 0.0f);
            std::vector<float> cpu_conv = init_conv, cpu_ssm = init_ssm;
            GDPMegakernelInvocation cpu_inv{};
            cpu_inv.prev_epilogue.kind = PrevEpilogueKind::InitWideResFromEmbed;
            cpu_inv.prev_epilogue.prev_ar_buf = embed.data();
            cpu_inv.streams = cpu_streams.data();
            cpu_inv.mixer_out = cpu_out.data();
            cpu_inv.hc_attn_read = hc_read.data();
            cpu_inv.attn_norm_w = attn_norm.data();
            cpu_inv.wq = wq.makeDesc(wq.payload.data(), wq.scales_bytes.data());
            cpu_inv.wg = wg.makeDesc(wg.payload.data(), wg.scales_bytes.data());
            cpu_inv.wo = wo.makeDesc(wo.payload.data(), wo.scales_bytes.data());
            cpu_inv.ssm_alpha = use_q8_ab ? w_alpha_q8.makeDesc(w_alpha_q8.payload.data(), w_alpha_q8.scales_bytes.data())
                                          : makeFp32(w_alpha_f32.data(), hl, H);
            cpu_inv.conv_q_w = conv_q.data();
            for (int p = 0; p < 3; ++p)
            {
                cpu_inv.wk[p] = wk[p].makeDesc(wk[p].payload.data(), wk[p].scales_bytes.data());
                cpu_inv.wv[p] = wv[p].makeDesc(wv[p].payload.data(), wv[p].scales_bytes.data());
                cpu_inv.ssm_beta[p] = use_q8_ab ? w_beta_q8[p].makeDesc(w_beta_q8[p].payload.data(), w_beta_q8[p].scales_bytes.data())
                                                : makeFp32(w_beta_f32[p].data(), hl, H);
                cpu_inv.conv_k_w[p] = conv_k[p].data();
                cpu_inv.conv_v_w[p] = conv_v[p].data();
            }
            cpu_inv.ssm_a = ssm_a.data();
            cpu_inv.ssm_dt_bias = ssm_dt.data();
            cpu_inv.ssm_norm_w = ssm_norm.data();
            cpu_inv.conv_state = cpu_conv.data();
            cpu_inv.ssm_state = cpu_ssm.data();
            cpu_inv.d_model = H; cpu_inv.h_local = hl; cpu_inv.d_k = dk; cpu_inv.d_v = dv;
            cpu_inv.max_rows = M; cpu_inv.rms_eps = 1e-5f; cpu_inv.decay_min = -4.0f;
            cpu::nemochonk::executeGDP(cpu_inv);

            // 2. GPU M=4 grouped decode (exercises RT=4 weight reuse + ssm_alpha/beta decode!)
            d_conv_state.upload(init_conv);
            d_ssm_state.upload(init_ssm);
            d_scratch.poisonNaN();
            GDPMegakernelInvocation gpu_inv = cpu_inv;
            gpu_inv.prev_epilogue.prev_ar_buf = d_embed.as<const float>();
            gpu_inv.streams = d_streams.as<float>();
            gpu_inv.mixer_out = d_out.as<float>();
            gpu_inv.hc_attn_read = d_hc_read.as<const float>();
            gpu_inv.attn_norm_w = d_attn_norm.as<const float>();
            gpu_inv.wq = wq.makeDesc(d_wq_p.ptr, d_wq_s.ptr);
            gpu_inv.wg = wg.makeDesc(d_wg_p.ptr, d_wg_s.ptr);
            gpu_inv.wo = wo.makeDesc(d_wo_p.ptr, d_wo_s.ptr);
            gpu_inv.ssm_alpha = use_q8_ab ? w_alpha_q8.makeDesc(d_wa_p.ptr, d_wa_s.ptr)
                                          : makeFp32(d_wa_f32.as<const float>(), hl, H);
            gpu_inv.conv_q_w = d_conv_q.as<const float>();
            for (int p = 0; p < 3; ++p)
            {
                gpu_inv.wk[p] = wk[p].makeDesc(d_wk_p[p].ptr, d_wk_s[p].ptr);
                gpu_inv.wv[p] = wv[p].makeDesc(d_wv_p[p].ptr, d_wv_s[p].ptr);
                gpu_inv.ssm_beta[p] = use_q8_ab ? w_beta_q8[p].makeDesc(d_wb_p[p].ptr, d_wb_s[p].ptr)
                                                : makeFp32(d_wb_f32[p].as<const float>(), hl, H);
                gpu_inv.conv_k_w[p] = d_conv_k[p].as<const float>();
                gpu_inv.conv_v_w[p] = d_conv_v[p].as<const float>();
            }
            gpu_inv.ssm_a = d_ssm_a.as<const float>();
            gpu_inv.ssm_dt_bias = d_ssm_dt.as<const float>();
            gpu_inv.ssm_norm_w = d_ssm_norm.as<const float>();
            gpu_inv.conv_state = d_conv_state.as<float>();
            gpu_inv.ssm_state = d_ssm_state.as<float>();
            gpu_inv.scratch = d_scratch.ptr;
            gpu_inv.scratch_bytes = sbytes;
            gpu_inv.grid_barrier = d_grid_barrier.as<std::uint32_t>();

#ifdef HAVE_CUDA
            cuda::nemochonk::launchNemoChonkGDP(gpu_inv, stream.s);
#else
            rocm::nemochonk::launchNemoChonkGDP(gpu_inv, stream.s);
#endif
            stream.sync();
            auto grouped_out = d_out.download<float>(M * H);
            auto grouped_ssm = d_ssm_state.download<float>(init_ssm.size());
            auto grouped_conv = d_conv_state.download<float>(init_conv.size());
            EXPECT_LT(maxAbsDiff(cpu_out, grouped_out), 2e-2f) << tag;
            EXPECT_LT(maxAbsDiff(cpu_ssm, grouped_ssm), 2e-2f) << tag;
            EXPECT_LT(maxAbsDiff(cpu_conv, grouped_conv), 2e-2f) << tag;

            // 3. GPU 4 x M=1 serial decode — MUST be 0-ULP bitwise identical to M=4 grouped!
            d_conv_state.upload(init_conv);
            d_ssm_state.upload(init_ssm);
            for (int t = 0; t < M; ++t)
            {
                d_scratch.poisonNaN();
                GDPMegakernelInvocation s_inv = gpu_inv;
                s_inv.max_rows = 1;
                s_inv.prev_epilogue.prev_ar_buf = d_embed.as<const float>() + static_cast<std::size_t>(t) * H;
                s_inv.streams = d_streams.as<float>() + static_cast<std::size_t>(t) * 3 * H;
                s_inv.mixer_out = d_out.as<float>() + static_cast<std::size_t>(t) * H;
#ifdef HAVE_CUDA
                cuda::nemochonk::launchNemoChonkGDP(s_inv, stream.s);
#else
                rocm::nemochonk::launchNemoChonkGDP(s_inv, stream.s);
#endif
                stream.sync();
            }
            const std::string l_out = "GDP M=4 vs 4xM=1 mixer_out (" + tag + ")";
            const std::string l_ssm = "GDP M=4 vs 4xM=1 ssm_state (" + tag + ")";
            const std::string l_conv = "GDP M=4 vs 4xM=1 conv_state (" + tag + ")";
            expectBitwiseEqual(grouped_out, d_out.download<float>(M * H), l_out.c_str());
            expectBitwiseEqual(grouped_ssm, d_ssm_state.download<float>(init_ssm.size()), l_ssm.c_str());
            expectBitwiseEqual(grouped_conv, d_conv_state.download<float>(init_conv.size()), l_conv.c_str());
        }
#endif
    }

    /**
     * @brief Wave 5 long-context replay: sparse DSA with causal length > 4096 and idx_top_k = 2048.
     *
     * Exercises (1) the prefill megakernel (M = 32 > 16) with the tiled 16x16 DSA scorer, the exact
     * 4-pass order-preserving radix top-k + deterministic prefix scatter, and the BK = 8 shared-KV
     * FlashAttention tile; (2) the decode megakernel's multi-CTA L2-resident radix top-k
     * (causal_len > 4096) for grouped M = 4 versus serial 4 x M = 1 (strict byte equivalence);
     * (3) CPU FP32 reference parity and NaN-poisoned-scratch bitwise replay for both paths.
     */
    TEST(NemoChonkMegakernelReplay, MQADSA_LongContext_RadixTopK_PrefillM32_DecodeM4_Replay)
    {
        std::mt19937 rng(4099);
        constexpr int max_ctx = 4672;
        constexpr int top_k = 2048;
        constexpr int H = 256;
        constexpr int qh = 4;
        constexpr int hd = 256;
        constexpr int q_dim = qh * hd;
        constexpr int idx_h = 4;
        constexpr int idx_d = 128;
        constexpr int kMaxRows = 32;

        auto hc_read = randVec(3, rng, 0.5f);
        auto attn_norm = randVec(H, rng, 1.0f);
        auto wq = randVec(q_dim * H, rng, 0.06f);
        auto wk = randVec(hd * H, rng, 0.06f);
        auto wv = randVec(hd * H, rng, 0.06f);
        auto wo = randVec(H * q_dim, rng, 0.06f);
        auto iq_nw = randVec(H, rng, 1.0f);
        auto iq_nb = randVec(H, rng, 0.1f);
        auto ik_nw = randVec(idx_d, rng, 1.0f);
        auto ik_nb = randVec(idx_d, rng, 0.1f);
        auto iq_b = randVec(idx_h * idx_d * H, rng, 0.06f);
        auto ik_w = randVec(idx_d * H, rng, 0.06f);
        auto iproj = randVec(idx_h * H, rng, 0.06f);
        auto embed = randVec(kMaxRows * H, rng);
        auto init_kv_k = randVec(max_ctx * hd, rng, 0.15f);
        auto init_kv_v = randVec(max_ctx * hd, rng, 0.15f);
        auto init_idx_k = randVec(max_ctx * idx_d, rng, 0.15f);

        auto baseInv = [&](int M, int past) {
            MQADSAMegakernelInvocation inv{};
            inv.prev_epilogue.kind = PrevEpilogueKind::InitWideResFromEmbed;
            inv.d_model = H;
            inv.local_q_heads = qh;
            inv.head_dim = hd;
            inv.idx_heads = idx_h;
            inv.idx_dim = idx_d;
            inv.idx_top_k = top_k;
            inv.max_ctx = max_ctx;
            inv.max_rows = M;
            inv.past_len = past;
            inv.rms_eps = 1e-5f;
            inv.ln_eps = 1e-6f;
            return inv;
        };

        struct Case { int M; int past; float tol; const char *tag; };
        const Case cases[] = {
            {kMaxRows, 4500, 2e-3f, "prefill M=32 past=4500"},
            {4, 4600, 2e-3f, "decode M=4 past=4600"},
        };

        for (const Case &c : cases)
        {
            std::vector<float> cpu_streams(c.M * 3 * H, 0.0f);
            std::vector<float> cpu_out(c.M * H, 0.0f);
            auto cpu_k = init_kv_k;
            auto cpu_v = init_kv_v;
            auto cpu_ik = init_idx_k;
            MQADSAMegakernelInvocation cpu_inv = baseInv(c.M, c.past);
            cpu_inv.prev_epilogue.prev_ar_buf = embed.data();
            cpu_inv.streams = cpu_streams.data();
            cpu_inv.mixer_out = cpu_out.data();
            cpu_inv.hc_attn_read = hc_read.data();
            cpu_inv.attn_norm_w = attn_norm.data();
            cpu_inv.wq = fp32Desc(wq.data(), q_dim, H);
            cpu_inv.wk = fp32Desc(wk.data(), hd, H);
            cpu_inv.wv = fp32Desc(wv.data(), hd, H);
            cpu_inv.wo = fp32Desc(wo.data(), H, q_dim);
            cpu_inv.idx_q_norm_w = iq_nw.data();
            cpu_inv.idx_q_norm_b = iq_nb.data();
            cpu_inv.idx_k_norm_w = ik_nw.data();
            cpu_inv.idx_k_norm_b = ik_nb.data();
            cpu_inv.idx_q_b = fp32Desc(iq_b.data(), idx_h * idx_d, H);
            cpu_inv.idx_k = fp32Desc(ik_w.data(), idx_d, H);
            cpu_inv.idx_proj = fp32Desc(iproj.data(), idx_h, H);
            cpu_inv.kv_k_cache = cpu_k.data();
            cpu_inv.kv_v_cache = cpu_v.data();
            cpu_inv.idx_k_cache = cpu_ik.data();
            cpu::nemochonk::executeMQADSA(cpu_inv);

#if defined(HAVE_CUDA) || defined(HAVE_ROCM)
            if (!hasGpuDevice())
                GTEST_SKIP() << "No GPU device available";

            GpuStream stream;
            GpuBuf d_embed(embed.size() * 4); d_embed.upload(embed);
            GpuBuf d_streams(c.M * 3 * H * 4);
            GpuBuf d_out(c.M * H * 4);
            GpuBuf d_hc_read(3 * 4); d_hc_read.upload(hc_read);
            GpuBuf d_attn_norm(H * 4); d_attn_norm.upload(attn_norm);
            GpuBuf d_wq(wq.size() * 4); d_wq.upload(wq);
            GpuBuf d_wk(wk.size() * 4); d_wk.upload(wk);
            GpuBuf d_wv(wv.size() * 4); d_wv.upload(wv);
            GpuBuf d_wo(wo.size() * 4); d_wo.upload(wo);
            GpuBuf d_iq_nw(iq_nw.size() * 4); d_iq_nw.upload(iq_nw);
            GpuBuf d_iq_nb(iq_nb.size() * 4); d_iq_nb.upload(iq_nb);
            GpuBuf d_ik_nw(ik_nw.size() * 4); d_ik_nw.upload(ik_nw);
            GpuBuf d_ik_nb(ik_nb.size() * 4); d_ik_nb.upload(ik_nb);
            GpuBuf d_iq_b(iq_b.size() * 4); d_iq_b.upload(iq_b);
            GpuBuf d_ik_w(ik_w.size() * 4); d_ik_w.upload(ik_w);
            GpuBuf d_iproj(iproj.size() * 4); d_iproj.upload(iproj);
            GpuBuf d_kv_k(init_kv_k.size() * 4); d_kv_k.upload(init_kv_k);
            GpuBuf d_kv_v(init_kv_v.size() * 4); d_kv_v.upload(init_kv_v);
            GpuBuf d_idx_k(init_idx_k.size() * 4); d_idx_k.upload(init_idx_k);
            const std::size_t sbytes = mqaDsaScratchBytes(c.M, H, qh, hd, idx_h, idx_d, max_ctx, top_k);
            GpuBuf d_scratch(sbytes);
            d_scratch.poisonNaN();
            GpuBuf d_grid_barrier(16 * sizeof(std::uint32_t));
            d_grid_barrier.upload(std::vector<std::uint32_t>(16, 0u));

            MQADSAMegakernelInvocation gpu_inv = cpu_inv;
            gpu_inv.prev_epilogue.prev_ar_buf = d_embed.as<const float>();
            gpu_inv.streams = d_streams.as<float>();
            gpu_inv.mixer_out = d_out.as<float>();
            gpu_inv.hc_attn_read = d_hc_read.as<const float>();
            gpu_inv.attn_norm_w = d_attn_norm.as<const float>();
            gpu_inv.wq = fp32Desc(d_wq.ptr, q_dim, H);
            gpu_inv.wk = fp32Desc(d_wk.ptr, hd, H);
            gpu_inv.wv = fp32Desc(d_wv.ptr, hd, H);
            gpu_inv.wo = fp32Desc(d_wo.ptr, H, q_dim);
            gpu_inv.idx_q_norm_w = d_iq_nw.as<const float>();
            gpu_inv.idx_q_norm_b = d_iq_nb.as<const float>();
            gpu_inv.idx_k_norm_w = d_ik_nw.as<const float>();
            gpu_inv.idx_k_norm_b = d_ik_nb.as<const float>();
            gpu_inv.idx_q_b = fp32Desc(d_iq_b.ptr, idx_h * idx_d, H);
            gpu_inv.idx_k = fp32Desc(d_ik_w.ptr, idx_d, H);
            gpu_inv.idx_proj = fp32Desc(d_iproj.ptr, idx_h, H);
            gpu_inv.kv_k_cache = d_kv_k.as<float>();
            gpu_inv.kv_v_cache = d_kv_v.as<float>();
            gpu_inv.idx_k_cache = d_idx_k.as<float>();
            gpu_inv.scratch = d_scratch.ptr;
            gpu_inv.scratch_bytes = sbytes;
            gpu_inv.grid_barrier = d_grid_barrier.as<std::uint32_t>();

            auto launch = [&](const MQADSAMegakernelInvocation &inv) {
#ifdef HAVE_CUDA
                cuda::nemochonk::launchNemoChonkMQADSA(inv, stream.s);
#else
                rocm::nemochonk::launchNemoChonkMQADSA(inv, stream.s);
#endif
                stream.sync();
            };
            launch(gpu_inv);
            const auto gpu_out1 = d_out.download<float>(c.M * H);
            EXPECT_LT(maxAbsDiff(cpu_out, gpu_out1), c.tol) << c.tag;

            // NaN-poisoned scratch replay from identical initial caches must be byte identical.
            d_kv_k.upload(init_kv_k);
            d_kv_v.upload(init_kv_v);
            d_idx_k.upload(init_idx_k);
            d_scratch.poisonNaN();
            launch(gpu_inv);
            const std::string l_replay = std::string("MQADSA long-context replay (") + c.tag + ")";
            expectBitwiseEqual(gpu_out1, d_out.download<float>(c.M * H), l_replay.c_str());

            if (c.M <= 16)
            {
                // Decode-family grouped verifier rows must equal serial M=1 rows byte for byte.
                d_kv_k.upload(init_kv_k);
                d_kv_v.upload(init_kv_v);
                d_idx_k.upload(init_idx_k);
                for (int t = 0; t < c.M; ++t)
                {
                    d_scratch.poisonNaN();
                    MQADSAMegakernelInvocation s_inv = gpu_inv;
                    s_inv.max_rows = 1;
                    s_inv.past_len = c.past + t;
                    s_inv.prev_epilogue.prev_ar_buf = d_embed.as<const float>() + static_cast<std::size_t>(t) * H;
                    s_inv.streams = d_streams.as<float>() + static_cast<std::size_t>(t) * 3 * H;
                    s_inv.mixer_out = d_out.as<float>() + static_cast<std::size_t>(t) * H;
                    launch(s_inv);
                }
                const std::string l_serial = std::string("MQADSA long-context serial M=1 vs grouped (") + c.tag + ")";
                expectBitwiseEqual(gpu_out1, d_out.download<float>(c.M * H), l_serial.c_str());
            }
#endif
        }
    }

    namespace
    {
        using cpu::native_quantised::CPUNativeQuantisedGemmKernel;
        using cpu::native_quantised::CPUNativeQuantisedPackedWeights;

        struct PackedCPUMatrix
        {
            std::unique_ptr<CPUNativeQuantisedGemmKernel> kernel;
            MatrixDesc desc{};
        };

        PackedCPUMatrix makePackedQ8Matrix(int N, int K, std::mt19937 &rng)
        {
            const std::size_t blocks_per_row = static_cast<std::size_t>(K) / 32u;
            const std::size_t row_bytes = blocks_per_row * 34u;
            std::vector<std::uint8_t> raw(static_cast<std::size_t>(N) * row_bytes);
            std::uniform_real_distribution<float> sdist(0.002f, 0.015f);
            std::uniform_int_distribution<int> qdist(-48, 48);
            for (int r = 0; r < N; ++r)
            {
                std::uint8_t *rp = raw.data() + static_cast<std::size_t>(r) * row_bytes;
                for (std::size_t b = 0; b < blocks_per_row; ++b)
                {
                    const std::uint16_t d = fp32_to_fp16(sdist(rng));
                    std::memcpy(rp + b * 34u, &d, 2u);
                    auto *qs = reinterpret_cast<std::int8_t *>(rp + b * 34u + 2u);
                    for (int i = 0; i < 32; ++i)
                        qs[i] = static_cast<std::int8_t>(qdist(rng));
                }
            }
            Q8_0Tensor q8({static_cast<std::size_t>(N), static_cast<std::size_t>(K)}, raw);
            PackedCPUMatrix out;
            out.kernel = std::make_unique<CPUNativeQuantisedGemmKernel>(
                &q8, 0, -1, CPUProjectionNumericalPolicy::BackendNative);
            const auto *packed = out.kernel->exportCPUNativeQuantisedPackedWeights();
            EXPECT_NE(packed, nullptr);
            out.desc.encoding = MatrixEncoding::CPUNativeQuantised;
            out.desc.floating_data = packed;
            out.desc.rows = N;
            out.desc.cols = K;
            return out;
        }

        PackedCPUMatrix makePackedMXFP4Matrix(int N, int K, std::mt19937 &rng)
        {
            const std::size_t blocks_per_row = static_cast<std::size_t>(K) / 32u;
            const std::size_t row_bytes = blocks_per_row * sizeof(MXFP4Block);
            std::vector<std::uint8_t> raw(static_cast<std::size_t>(N) * row_bytes);
            std::uniform_int_distribution<int> edist(121, 130);
            std::uniform_int_distribution<int> bdist(0, 255);
            for (int r = 0; r < N; ++r)
            {
                std::uint8_t *rp = raw.data() + static_cast<std::size_t>(r) * row_bytes;
                for (std::size_t b = 0; b < blocks_per_row; ++b)
                {
                    MXFP4Block blk{};
                    blk.e = static_cast<std::uint8_t>(edist(rng));
                    for (int i = 0; i < 16; ++i)
                        blk.qs[i] = static_cast<std::uint8_t>(bdist(rng));
                    std::memcpy(rp + b * sizeof(MXFP4Block), &blk, sizeof(blk));
                }
            }
            MXFP4Tensor mxfp4({static_cast<std::size_t>(N), static_cast<std::size_t>(K)}, raw);
            PackedCPUMatrix out;
            out.kernel = std::make_unique<CPUNativeQuantisedGemmKernel>(
                &mxfp4, 0, -1, CPUProjectionNumericalPolicy::BackendNative);
            const auto *packed = out.kernel->exportCPUNativeQuantisedPackedWeights();
            EXPECT_NE(packed, nullptr);
            out.desc.encoding = MatrixEncoding::CPUNativeQuantised;
            out.desc.floating_data = packed;
            out.desc.rows = N;
            out.desc.cols = K;
            return out;
        }
    } // namespace

    TEST(NemoChonkMegakernelReplay, CPU_NativeQuantised_AllFourMegakernels_M4VerifierVsSerialM1_0ULP)
    {
        initCPUBackend(-1);
        std::mt19937 rng(777);
        constexpr int M = 4;
        constexpr int H = 256;
        constexpr int hl = 4;
        constexpr int dk = 128;
        constexpr int dv = 64;
        constexpr int q_dim = hl * dk;
        constexpr int v_dim = hl * dv;
        constexpr int local_ch = q_dim + 3 * (q_dim + v_dim);
        constexpr int D_latent = 128;
        constexpr int F_sh = 256;
        constexpr int F_exp = 192;
        constexpr int E = 12;
        constexpr int K_top = 4;
        constexpr int qh = 4;
        constexpr int hd = 128;
        constexpr int mqa_q_dim = qh * hd;
        constexpr int idx_h = 4;
        constexpr int idx_d = 64;
        constexpr int max_ctx = 64;
        constexpr int past = 12;

        std::vector<std::uint8_t> scratch_buf(16u * 1024u * 1024u, 0u);

        // 1. GDP megakernel: mixed Q8_0 (Q/K/V/G/wo) + FP32 (ssm_alpha/ssm_beta) inside retained OMP team
        {
            auto embed = randVec(M * H, rng);
            auto hc_attn_read = randVec(3, rng, 0.5f);
            auto attn_norm = randVec(H, rng, 1.0f);
            auto wq = makePackedQ8Matrix(q_dim, H, rng);
            PackedCPUMatrix wk[3], wv[3];
            std::vector<float> ssm_beta[3], conv_k[3], conv_v[3];
            for (int p = 0; p < 3; ++p)
            {
                wk[p] = makePackedQ8Matrix(q_dim, H, rng);
                wv[p] = makePackedQ8Matrix(v_dim, H, rng);
                ssm_beta[p] = randVec(hl * H, rng, 0.08f);
                conv_k[p] = randVec(q_dim * 4, rng, 0.2f);
                conv_v[p] = randVec(v_dim * 4, rng, 0.2f);
            }
            auto wg = makePackedQ8Matrix(v_dim, H, rng);
            auto ssm_alpha = randVec(hl * H, rng, 0.08f);
            auto wo = makePackedQ8Matrix(H, v_dim, rng);
            auto conv_q = randVec(q_dim * 4, rng, 0.2f);
            auto ssm_a = randVec(hl, rng, 0.5f);
            for (auto &a : ssm_a) a = -std::fabs(a) - 0.1f;
            auto ssm_dt = randVec(hl, rng, 0.2f);
            auto ssm_norm = randVec(v_dim, rng, 1.0f);
            auto init_conv = randVec(3 * local_ch, rng, 0.1f);
            auto init_ssm = randVec(hl * dk * dv, rng, 0.05f);

            std::vector<float> v_streams(M * 3 * H, 0.0f), v_out(M * H, 0.0f);
            auto v_conv = init_conv, v_ssm = init_ssm;
            GDPMegakernelInvocation v_inv{};
            v_inv.prev_epilogue.kind = PrevEpilogueKind::InitWideResFromEmbed;
            v_inv.prev_epilogue.prev_ar_buf = embed.data();
            v_inv.streams = v_streams.data();
            v_inv.mixer_out = v_out.data();
            v_inv.scratch = scratch_buf.data();
            v_inv.scratch_bytes = scratch_buf.size();
            v_inv.hc_attn_read = hc_attn_read.data();
            v_inv.attn_norm_w = attn_norm.data();
            v_inv.wq = wq.desc;
            v_inv.wg = wg.desc;
            v_inv.ssm_alpha = fp32Desc(ssm_alpha.data(), hl, H);
            v_inv.wo = wo.desc;
            v_inv.conv_q_w = conv_q.data();
            for (int p = 0; p < 3; ++p)
            {
                v_inv.wk[p] = wk[p].desc;
                v_inv.wv[p] = wv[p].desc;
                v_inv.ssm_beta[p] = fp32Desc(ssm_beta[p].data(), hl, H);
                v_inv.conv_k_w[p] = conv_k[p].data();
                v_inv.conv_v_w[p] = conv_v[p].data();
            }
            v_inv.ssm_a = ssm_a.data();
            v_inv.ssm_dt_bias = ssm_dt.data();
            v_inv.ssm_norm_w = ssm_norm.data();
            v_inv.conv_state = v_conv.data();
            v_inv.ssm_state = v_ssm.data();
            v_inv.d_model = H; v_inv.h_local = hl; v_inv.d_k = dk; v_inv.d_v = dv;
            v_inv.max_rows = M; v_inv.rms_eps = 1e-5f; v_inv.decay_min = -100.0f;
            v_inv.verifier_serial_mode = true;
            cpu::nemochonk::executeGDP(v_inv);

            std::vector<float> s_streams(M * 3 * H, 0.0f), s_out(M * H, 0.0f);
            auto s_conv = init_conv, s_ssm = init_ssm;
            for (int t = 0; t < M; ++t)
            {
                GDPMegakernelInvocation s_inv = v_inv;
                s_inv.max_rows = 1;
                s_inv.verifier_serial_mode = false;
                s_inv.prev_epilogue.prev_ar_buf = embed.data() + static_cast<std::size_t>(t) * H;
                s_inv.streams = s_streams.data() + static_cast<std::size_t>(t) * 3 * H;
                s_inv.mixer_out = s_out.data() + static_cast<std::size_t>(t) * H;
                s_inv.conv_state = s_conv.data();
                s_inv.ssm_state = s_ssm.data();
                cpu::nemochonk::executeGDP(s_inv);
            }
            expectBitwiseEqual(s_out, v_out, "CPU NQ GDP mixer_out M=4 verifier vs 4xM=1");
            expectBitwiseEqual(s_ssm, v_ssm, "CPU NQ GDP ssm_state M=4 verifier vs 4xM=1");
            expectBitwiseEqual(s_conv, v_conv, "CPU NQ GDP conv_state M=4 verifier vs 4xM=1");
        }

        // 2. MQA+DSA megakernel: Q8_0 Q/K/V/idx_k/wo inside retained OMP team
        {
            auto embed = randVec(M * H, rng);
            auto hc_read = randVec(3, rng, 0.5f);
            auto attn_norm = randVec(H, rng, 1.0f);
            auto wq = makePackedQ8Matrix(mqa_q_dim, H, rng);
            auto wk = makePackedQ8Matrix(hd, H, rng);
            auto wv = makePackedQ8Matrix(hd, H, rng);
            auto wo = makePackedQ8Matrix(H, mqa_q_dim, rng);
            auto idx_k = makePackedQ8Matrix(idx_d, H, rng);
            auto ik_nw = randVec(idx_d, rng, 1.0f);
            auto ik_nb = randVec(idx_d, rng, 0.1f);
            auto init_k = randVec(max_ctx * hd, rng, 0.15f);
            auto init_v = randVec(max_ctx * hd, rng, 0.15f);
            auto init_ik = randVec(max_ctx * idx_d, rng, 0.15f);

            std::vector<float> v_streams(M * 3 * H, 0.0f), v_out(M * H, 0.0f);
            auto v_k = init_k, v_v = init_v, v_ik = init_ik;
            MQADSAMegakernelInvocation v_inv{};
            v_inv.prev_epilogue.kind = PrevEpilogueKind::InitWideResFromEmbed;
            v_inv.prev_epilogue.prev_ar_buf = embed.data();
            v_inv.streams = v_streams.data();
            v_inv.mixer_out = v_out.data();
            v_inv.scratch = scratch_buf.data();
            v_inv.scratch_bytes = scratch_buf.size();
            v_inv.hc_attn_read = hc_read.data();
            v_inv.attn_norm_w = attn_norm.data();
            v_inv.wq = wq.desc; v_inv.wk = wk.desc; v_inv.wv = wv.desc;
            v_inv.wo = wo.desc; v_inv.idx_k = idx_k.desc;
            v_inv.idx_k_norm_w = ik_nw.data(); v_inv.idx_k_norm_b = ik_nb.data();
            v_inv.kv_k_cache = v_k.data(); v_inv.kv_v_cache = v_v.data(); v_inv.idx_k_cache = v_ik.data();
            v_inv.d_model = H; v_inv.local_q_heads = qh; v_inv.head_dim = hd;
            v_inv.idx_heads = idx_h; v_inv.idx_dim = idx_d; v_inv.idx_top_k = 2048;
            v_inv.max_ctx = max_ctx; v_inv.max_rows = M; v_inv.past_len = past;
            v_inv.rms_eps = 1e-5f; v_inv.ln_eps = 1e-6f; v_inv.verifier_serial_mode = true;
            cpu::nemochonk::executeMQADSA(v_inv);

            std::vector<float> s_streams(M * 3 * H, 0.0f), s_out(M * H, 0.0f);
            auto s_k = init_k, s_v = init_v, s_ik = init_ik;
            for (int t = 0; t < M; ++t)
            {
                MQADSAMegakernelInvocation s_inv = v_inv;
                s_inv.max_rows = 1;
                s_inv.past_len = past + t;
                s_inv.verifier_serial_mode = false;
                s_inv.prev_epilogue.prev_ar_buf = embed.data() + static_cast<std::size_t>(t) * H;
                s_inv.streams = s_streams.data() + static_cast<std::size_t>(t) * 3 * H;
                s_inv.mixer_out = s_out.data() + static_cast<std::size_t>(t) * H;
                s_inv.kv_k_cache = s_k.data(); s_inv.kv_v_cache = s_v.data(); s_inv.idx_k_cache = s_ik.data();
                cpu::nemochonk::executeMQADSA(s_inv);
            }
            expectBitwiseEqual(s_out, v_out, "CPU NQ MQADSA mixer_out M=4 verifier vs 4xM=1");
            expectBitwiseEqual(s_k, v_k, "CPU NQ MQADSA kv_k_cache M=4 verifier vs 4xM=1");
            expectBitwiseEqual(s_v, v_v, "CPU NQ MQADSA kv_v_cache M=4 verifier vs 4xM=1");
        }

        // 3. Latent Shortcut MoE megakernel: Q8_0 shared+latent_down + FP32 router + MXFP4 routed experts!
        {
            auto init_streams = randVec(M * 3 * H, rng, 0.3f);
            auto attn_out = randVec(M * H, rng, 0.2f);
            auto shortcut_in = randVec(M * H, rng, 0.3f);
            auto hc_mix = randVec(9, rng, 0.4f);
            auto hc_write = randVec(3, rng, 0.4f);
            auto hc_read = randVec(3, rng, 0.4f);
            auto ffn_norm = randVec(H, rng, 1.0f);
            auto router_w = randVec(E * H, rng, 0.1f);
            auto router_b = randVec(E, rng, 0.05f);

            auto sh_up = makePackedQ8Matrix(F_sh, H, rng);
            auto sh_dn = makePackedQ8Matrix(H, F_sh, rng);
            auto lat_dn = makePackedQ8Matrix(D_latent, H, rng);
            std::vector<PackedCPUMatrix> up_exps(E), dn_exps(E);
            std::vector<MatrixDesc> up_descs(E), dn_descs(E);
            for (int e = 0; e < E; ++e)
            {
                up_exps[e] = makePackedMXFP4Matrix(F_exp, D_latent, rng);
                dn_exps[e] = makePackedMXFP4Matrix(D_latent, F_exp, rng);
                up_descs[e] = up_exps[e].desc;
                dn_descs[e] = dn_exps[e].desc;
            }

            const int stride = H + D_latent;
            auto v_streams = init_streams;
            std::vector<float> v_out(M * stride, 0.0f);
            FFNMoEMegakernelInvocation v_inv{};
            v_inv.streams = v_streams.data();
            v_inv.attn_out = attn_out.data();
            v_inv.shortcut_in = shortcut_in.data();
            v_inv.output_buf = v_out.data();
            v_inv.scratch = scratch_buf.data();
            v_inv.scratch_bytes = scratch_buf.size();
            v_inv.hc_attn_mix = hc_mix.data();
            v_inv.hc_attn_write = hc_write.data();
            v_inv.hc_ffn_read = hc_read.data();
            v_inv.ffn_norm_w = ffn_norm.data();
            v_inv.is_moe = true;
            v_inv.shared_up = sh_up.desc;
            v_inv.shared_down = sh_dn.desc;
            v_inv.router_w = fp32Desc(router_w.data(), E, H);
            v_inv.router_bias = router_b.data();
            v_inv.latent_down = lat_dn.desc;
            v_inv.routed_up_exps = up_descs.data();
            v_inv.routed_down_exps = dn_descs.data();
            v_inv.d_model = H; v_inv.d_latent = D_latent;
            v_inv.num_experts = E; v_inv.top_k = K_top; v_inv.expert_intermediate = F_exp;
            v_inv.max_rows = M; v_inv.rms_eps = 1e-5f; v_inv.relu_clamp = 16.0f;
            v_inv.expert_scale = 3.16f; v_inv.expert_norm = true;
            v_inv.verifier_serial_mode = true;
            cpu::nemochonk::executeFFNMoE(v_inv);

            auto s_streams = init_streams;
            std::vector<float> s_out(M * stride, 0.0f);
            for (int t = 0; t < M; ++t)
            {
                FFNMoEMegakernelInvocation s_inv = v_inv;
                s_inv.max_rows = 1;
                s_inv.verifier_serial_mode = false;
                s_inv.streams = s_streams.data() + static_cast<std::size_t>(t) * 3 * H;
                s_inv.attn_out = attn_out.data() + static_cast<std::size_t>(t) * H;
                s_inv.shortcut_in = shortcut_in.data() + static_cast<std::size_t>(t) * H;
                s_inv.output_buf = s_out.data() + static_cast<std::size_t>(t) * stride;
                cpu::nemochonk::executeFFNMoE(s_inv);
            }
            expectBitwiseEqual(s_out, v_out, "CPU NQ LatentMoE output M=4 verifier vs 4xM=1");

            // Also verify M=8 prefill (mixing n_tok<=2 fused slices + n_tok>=3 LPT panels) matches serial M=1 closely
            constexpr int M_pf = 8;
            auto pf_streams = randVec(M_pf * 3 * H, rng, 0.3f);
            auto pf_attn = randVec(M_pf * H, rng, 0.2f);
            auto pf_sc = randVec(M_pf * H, rng, 0.3f);
            auto pf_s_streams = pf_streams;
            std::vector<float> pf_out(M_pf * stride, 0.0f), pf_ref(M_pf * stride, 0.0f);
            FFNMoEMegakernelInvocation pf_inv = v_inv;
            pf_inv.max_rows = M_pf;
            pf_inv.verifier_serial_mode = false;
            pf_inv.streams = pf_streams.data();
            pf_inv.attn_out = pf_attn.data();
            pf_inv.shortcut_in = pf_sc.data();
            pf_inv.output_buf = pf_out.data();
            cpu::nemochonk::executeFFNMoE(pf_inv);

            for (int t = 0; t < M_pf; ++t)
            {
                FFNMoEMegakernelInvocation s_inv = v_inv;
                s_inv.max_rows = 1;
                s_inv.verifier_serial_mode = false;
                s_inv.streams = pf_s_streams.data() + static_cast<std::size_t>(t) * 3 * H;
                s_inv.attn_out = pf_attn.data() + static_cast<std::size_t>(t) * H;
                s_inv.shortcut_in = pf_sc.data() + static_cast<std::size_t>(t) * H;
                s_inv.output_buf = pf_ref.data() + static_cast<std::size_t>(t) * stride;
                cpu::nemochonk::executeFFNMoE(s_inv);
            }
            EXPECT_LT(maxAbsDiff(pf_ref, pf_out), 1e-3f) << "CPU NQ LatentMoE prefill M=8 vs 8xM=1";
        }
    }

    // Enforces the single-OpenMP-team CPU megakernel contract (AGENTS.md):
    // Every compute-only NemoChonk CPU megakernel (GDP, MQA+DSA, Dense FFN, Resident MoE,
    // Head/MTP TrunkFinalReadout and MTPInputMix) executes with strictly <= 1 OpenMP team
    // fork across BOTH decode (M=1), MTP verifier (M=4), AND prefill (M=16), while preserving
    // numerical parity vs serial M=1 replay.
    TEST(NemoChonkMegakernelReplay, CPU_SingleOpenMPTeam_ForkBudget_DecodeAndPrefill_AllFourMegakernels)
    {
        initCPUBackend(-1);
        std::mt19937 rng(2026);
        constexpr int H = 256;
        constexpr int hl = 4;
        constexpr int dk = 128;
        constexpr int dv = 64;
        constexpr int q_dim = hl * dk;
        constexpr int v_dim = hl * dv;
        constexpr int local_ch = q_dim + 3 * (q_dim + v_dim);
        constexpr int D_latent = 128;
        constexpr int F_dense = 256;
        constexpr int F_sh = 256;
        constexpr int F_exp = 192;
        constexpr int E = 12;
        constexpr int K_top = 4;
        constexpr int qh = 4;
        constexpr int hd = 128;
        constexpr int mqa_q_dim = qh * hd;
        constexpr int idx_h = 4;
        constexpr int idx_d = 64;
        constexpr int max_ctx = 96;
        constexpr int past = 16;

        std::vector<std::uint8_t> scratch_buf(32u * 1024u * 1024u, 0u);

        // 1. GDP megakernel (mixed Q8_0 + FP32 ssm_alpha/ssm_beta): M=1, M=4 verifier, M=16 prefill -> <= 1 fork!
        {
            auto hc_attn_read = randVec(3, rng, 0.5f);
            auto attn_norm = randVec(H, rng, 1.0f);
            auto wq = makePackedQ8Matrix(q_dim, H, rng);
            PackedCPUMatrix wk[3], wv[3];
            std::vector<float> ssm_beta[3], conv_k[3], conv_v[3];
            for (int p = 0; p < 3; ++p)
            {
                wk[p] = makePackedQ8Matrix(q_dim, H, rng);
                wv[p] = makePackedQ8Matrix(v_dim, H, rng);
                ssm_beta[p] = randVec(hl * H, rng, 0.08f);
                conv_k[p] = randVec(q_dim * 4, rng, 0.2f);
                conv_v[p] = randVec(v_dim * 4, rng, 0.2f);
            }
            auto wg = makePackedQ8Matrix(v_dim, H, rng);
            auto ssm_alpha = randVec(hl * H, rng, 0.08f);
            auto wo = makePackedQ8Matrix(H, v_dim, rng);
            auto conv_q = randVec(q_dim * 4, rng, 0.2f);
            auto ssm_a = randVec(hl, rng, 0.5f);
            for (auto &a : ssm_a) a = -std::fabs(a) - 0.1f;
            auto ssm_dt = randVec(hl, rng, 0.2f);
            auto ssm_norm = randVec(v_dim, rng, 1.0f);
            auto init_conv = randVec(3 * local_ch, rng, 0.1f);
            auto init_ssm = randVec(hl * dk * dv, rng, 0.05f);

            for (const auto &[M, verifier] : std::array<std::pair<int, bool>, 3>{{{1, false}, {4, true}, {16, false}}})
            {
                auto embed = randVec(static_cast<std::size_t>(M) * H, rng);
                std::vector<float> streams(static_cast<std::size_t>(M) * 3u * H, 0.0f);
                std::vector<float> out(static_cast<std::size_t>(M) * H, 0.0f);
                auto conv = init_conv, ssm = init_ssm;

                GDPMegakernelInvocation inv{};
                inv.prev_epilogue.kind = PrevEpilogueKind::InitWideResFromEmbed;
                inv.prev_epilogue.prev_ar_buf = embed.data();
                inv.streams = streams.data();
                inv.mixer_out = out.data();
                inv.scratch = scratch_buf.data();
                inv.scratch_bytes = scratch_buf.size();
                inv.hc_attn_read = hc_attn_read.data();
                inv.attn_norm_w = attn_norm.data();
                inv.wq = wq.desc;
                inv.wg = wg.desc;
                inv.ssm_alpha = fp32Desc(ssm_alpha.data(), hl, H);
                inv.wo = wo.desc;
                inv.conv_q_w = conv_q.data();
                for (int p = 0; p < 3; ++p)
                {
                    inv.wk[p] = wk[p].desc;
                    inv.wv[p] = wv[p].desc;
                    inv.ssm_beta[p] = fp32Desc(ssm_beta[p].data(), hl, H);
                    inv.conv_k_w[p] = conv_k[p].data();
                    inv.conv_v_w[p] = conv_v[p].data();
                }
                inv.ssm_a = ssm_a.data();
                inv.ssm_dt_bias = ssm_dt.data();
                inv.ssm_norm_w = ssm_norm.data();
                inv.conv_state = conv.data();
                inv.ssm_state = ssm.data();
                inv.d_model = H; inv.h_local = hl; inv.d_k = dk; inv.d_v = dv;
                inv.max_rows = M; inv.rms_eps = 1e-5f; inv.decay_min = -100.0f;
                inv.verifier_serial_mode = verifier;

                const llaminar::v2::OpenMPTeamForkScope scope;
                cpu::nemochonk::executeGDP(inv);
                EXPECT_LE(scope.forks(), 1u) << "executeGDP M=" << M << " verifier=" << verifier;

                if (M == 16)
                {
                    std::vector<float> s_streams(static_cast<std::size_t>(M) * 3u * H, 0.0f);
                    std::vector<float> s_out(static_cast<std::size_t>(M) * H, 0.0f);
                    auto s_conv = init_conv, s_ssm = init_ssm;
                    for (int t = 0; t < M; ++t)
                    {
                        GDPMegakernelInvocation s_inv = inv;
                        s_inv.max_rows = 1;
                        s_inv.prev_epilogue.prev_ar_buf = embed.data() + static_cast<std::size_t>(t) * H;
                        s_inv.streams = s_streams.data() + static_cast<std::size_t>(t) * 3u * H;
                        s_inv.mixer_out = s_out.data() + static_cast<std::size_t>(t) * H;
                        s_inv.conv_state = s_conv.data();
                        s_inv.ssm_state = s_ssm.data();
                        cpu::nemochonk::executeGDP(s_inv);
                    }
                    EXPECT_LT(maxAbsDiff(s_out, out), 2e-3f) << "executeGDP prefill M=16 parity";
                }
            }
        }

        // 2. MQA+DSA megakernel (sparse indexer active, Q8_0 + FP32 idx_proj): M=1, M=4 verifier, M=16 prefill -> <= 1 fork!
        {
            auto hc_read = randVec(3, rng, 0.5f);
            auto attn_norm = randVec(H, rng, 1.0f);
            auto wq = makePackedQ8Matrix(mqa_q_dim, H, rng);
            auto wk = makePackedQ8Matrix(hd, H, rng);
            auto wv = makePackedQ8Matrix(hd, H, rng);
            auto wo = makePackedQ8Matrix(H, mqa_q_dim, rng);
            auto idx_k = makePackedQ8Matrix(idx_d, H, rng);
            auto idx_q_b = makePackedQ8Matrix(idx_h * idx_d, H, rng);
            auto idx_proj = randVec(idx_h * H, rng, 0.1f);
            auto iq_nw = randVec(H, rng, 1.0f), iq_nb = randVec(H, rng, 0.1f);
            auto ik_nw = randVec(idx_d, rng, 1.0f), ik_nb = randVec(idx_d, rng, 0.1f);
            auto init_k = randVec(max_ctx * hd, rng, 0.15f);
            auto init_v = randVec(max_ctx * hd, rng, 0.15f);
            auto init_ik = randVec(max_ctx * idx_d, rng, 0.15f);

            for (const auto &[M, verifier] : std::array<std::pair<int, bool>, 3>{{{1, false}, {4, true}, {16, false}}})
            {
                auto embed = randVec(static_cast<std::size_t>(M) * H, rng);
                std::vector<float> streams(static_cast<std::size_t>(M) * 3u * H, 0.0f);
                std::vector<float> out(static_cast<std::size_t>(M) * H, 0.0f);
                auto k_c = init_k, v_c = init_v, ik_c = init_ik;

                MQADSAMegakernelInvocation inv{};
                inv.prev_epilogue.kind = PrevEpilogueKind::InitWideResFromEmbed;
                inv.prev_epilogue.prev_ar_buf = embed.data();
                inv.streams = streams.data();
                inv.mixer_out = out.data();
                inv.scratch = scratch_buf.data();
                inv.scratch_bytes = scratch_buf.size();
                inv.hc_attn_read = hc_read.data();
                inv.attn_norm_w = attn_norm.data();
                inv.wq = wq.desc; inv.wk = wk.desc; inv.wv = wv.desc; inv.wo = wo.desc;
                inv.idx_k = idx_k.desc; inv.idx_q_b = idx_q_b.desc;
                inv.idx_proj = fp32Desc(idx_proj.data(), idx_h, H);
                inv.idx_q_norm_w = iq_nw.data(); inv.idx_q_norm_b = iq_nb.data();
                inv.idx_k_norm_w = ik_nw.data(); inv.idx_k_norm_b = ik_nb.data();
                inv.kv_k_cache = k_c.data(); inv.kv_v_cache = v_c.data(); inv.idx_k_cache = ik_c.data();
                inv.d_model = H; inv.local_q_heads = qh; inv.head_dim = hd;
                inv.idx_heads = idx_h; inv.idx_dim = idx_d; inv.idx_top_k = 8; // Forces sparse indexer!
                inv.max_ctx = max_ctx; inv.max_rows = M; inv.past_len = past;
                inv.rms_eps = 1e-5f; inv.ln_eps = 1e-6f; inv.verifier_serial_mode = verifier;

                const llaminar::v2::OpenMPTeamForkScope scope;
                cpu::nemochonk::executeMQADSA(inv);
                EXPECT_LE(scope.forks(), 1u) << "executeMQADSA sparse M=" << M << " verifier=" << verifier;
            }
        }

        // 3A. Dense FFN megakernel (Q8_0): M=1, M=4 verifier, M=16 prefill -> <= 1 fork!
        {
            auto hc_mix = randVec(9, rng, 0.4f);
            auto hc_write = randVec(3, rng, 0.4f);
            auto hc_read = randVec(3, rng, 0.4f);
            auto ffn_norm = randVec(H, rng, 1.0f);
            auto d_up = makePackedQ8Matrix(F_dense, H, rng);
            auto d_dn = makePackedQ8Matrix(H, F_dense, rng);

            for (const auto &[M, verifier] : std::array<std::pair<int, bool>, 3>{{{1, false}, {4, true}, {16, false}}})
            {
                auto streams = randVec(static_cast<std::size_t>(M) * 3u * H, rng, 0.25f);
                auto attn_out = randVec(static_cast<std::size_t>(M) * H, rng, 0.2f);
                std::vector<float> out(static_cast<std::size_t>(M) * H, 0.0f);

                FFNMoEMegakernelInvocation inv{};
                inv.streams = streams.data();
                inv.attn_out = attn_out.data();
                inv.output_buf = out.data();
                inv.scratch = scratch_buf.data();
                inv.scratch_bytes = scratch_buf.size();
                inv.hc_attn_mix = hc_mix.data();
                inv.hc_attn_write = hc_write.data();
                inv.hc_ffn_read = hc_read.data();
                inv.ffn_norm_w = ffn_norm.data();
                inv.is_moe = false;
                inv.dense_up = d_up.desc;
                inv.dense_down = d_dn.desc;
                inv.d_model = H; inv.max_rows = M;
                inv.rms_eps = 1e-5f; inv.relu_clamp = 16.0f;
                inv.verifier_serial_mode = verifier;

                const llaminar::v2::OpenMPTeamForkScope scope;
                cpu::nemochonk::executeFFNMoE(inv);
                EXPECT_LE(scope.forks(), 1u) << "executeFFNMoE dense M=" << M << " verifier=" << verifier;
            }
        }

        // 3B. Resident Latent Shortcut MoE (Q8_0 shared+latent + FP32 router + MXFP4 routed):
        //     M=1, M=4 verifier, M=16 prefill -> <= 1 fork AND parity vs 16x serial M=1!
        {
            auto hc_mix = randVec(9, rng, 0.4f);
            auto hc_write = randVec(3, rng, 0.4f);
            auto hc_read = randVec(3, rng, 0.4f);
            auto ffn_norm = randVec(H, rng, 1.0f);
            auto router_w = randVec(E * H, rng, 0.1f);
            auto router_b = randVec(E, rng, 0.05f);
            auto sh_up = makePackedQ8Matrix(F_sh, H, rng);
            auto sh_dn = makePackedQ8Matrix(H, F_sh, rng);
            auto lat_dn = makePackedQ8Matrix(D_latent, H, rng);
            std::vector<PackedCPUMatrix> up_exps(E), dn_exps(E);
            std::vector<MatrixDesc> up_descs(E), dn_descs(E);
            for (int e = 0; e < E; ++e)
            {
                up_exps[e] = makePackedMXFP4Matrix(F_exp, D_latent, rng);
                dn_exps[e] = makePackedMXFP4Matrix(D_latent, F_exp, rng);
                up_descs[e] = up_exps[e].desc;
                dn_descs[e] = dn_exps[e].desc;
            }

            const int stride = H + D_latent;
            for (const auto &[M, verifier] : std::array<std::pair<int, bool>, 3>{{{1, false}, {4, true}, {16, false}}})
            {
                auto init_streams = randVec(static_cast<std::size_t>(M) * 3u * H, rng, 0.3f);
                auto attn_out = randVec(static_cast<std::size_t>(M) * H, rng, 0.2f);
                auto sc_in = randVec(static_cast<std::size_t>(M) * H, rng, 0.3f);
                auto streams = init_streams;
                std::vector<float> out(static_cast<std::size_t>(M) * stride, 0.0f);

                FFNMoEMegakernelInvocation inv{};
                inv.streams = streams.data();
                inv.attn_out = attn_out.data();
                inv.shortcut_in = sc_in.data();
                inv.output_buf = out.data();
                inv.scratch = scratch_buf.data();
                inv.scratch_bytes = scratch_buf.size();
                inv.hc_attn_mix = hc_mix.data();
                inv.hc_attn_write = hc_write.data();
                inv.hc_ffn_read = hc_read.data();
                inv.ffn_norm_w = ffn_norm.data();
                inv.is_moe = true;
                inv.shared_up = sh_up.desc;
                inv.shared_down = sh_dn.desc;
                inv.router_w = fp32Desc(router_w.data(), E, H);
                inv.router_bias = router_b.data();
                inv.latent_down = lat_dn.desc;
                inv.routed_up_exps = up_descs.data();
                inv.routed_down_exps = dn_descs.data();
                inv.d_model = H; inv.d_latent = D_latent;
                inv.num_experts = E; inv.top_k = K_top; inv.expert_intermediate = F_exp;
                inv.max_rows = M; inv.rms_eps = 1e-5f; inv.relu_clamp = 16.0f;
                inv.expert_scale = 3.16f; inv.expert_norm = true;
                inv.verifier_serial_mode = verifier;

                const llaminar::v2::OpenMPTeamForkScope scope;
                cpu::nemochonk::executeFFNMoE(inv);
                EXPECT_LE(scope.forks(), 1u) << "executeFFNMoE resident MoE M=" << M << " verifier=" << verifier;

                if (M == 16)
                {
                    auto ref_streams = init_streams;
                    std::vector<float> ref_out(static_cast<std::size_t>(M) * stride, 0.0f);
                    for (int t = 0; t < M; ++t)
                    {
                        FFNMoEMegakernelInvocation s_inv = inv;
                        s_inv.max_rows = 1;
                        s_inv.verifier_serial_mode = false;
                        s_inv.streams = ref_streams.data() + static_cast<std::size_t>(t) * 3u * H;
                        s_inv.attn_out = attn_out.data() + static_cast<std::size_t>(t) * H;
                        s_inv.shortcut_in = sc_in.data() + static_cast<std::size_t>(t) * H;
                        s_inv.output_buf = ref_out.data() + static_cast<std::size_t>(t) * stride;
                        cpu::nemochonk::executeFFNMoE(s_inv);
                    }
                    EXPECT_LT(maxAbsDiff(ref_out, out), 1e-3f) << "executeFFNMoE expert-parallel prefill M=16 parity";
                }
            }
        }

        // 4. Head / MTP megakernel (TrunkFinalReadout with MoELatentUp epilogue + MTPInputMix): M=1 & M=16 -> <= 1 fork!
        {
            auto hc_mix = randVec(9, rng, 0.4f);
            auto hc_write = randVec(3, rng, 0.4f);
            auto hc_head_read = randVec(3, rng, 0.5f);
            auto routed_norm = randVec(D_latent, rng, 1.0f);
            auto out_norm = randVec(H, rng, 1.0f);
            auto hnorm = randVec(H, rng, 1.0f);
            auto lat_up = makePackedQ8Matrix(H, D_latent, rng);
            auto eh_proj = makePackedQ8Matrix(H, 2 * H, rng);

            for (const int M : {1, 16})
            {
                auto streams = randVec(static_cast<std::size_t>(M) * 3u * H, rng, 0.2f);
                auto prev_ar = randVec(static_cast<std::size_t>(M) * (H + D_latent), rng, 0.2f);
                std::vector<float> final_out(static_cast<std::size_t>(M) * H, 0.0f);
                std::vector<float> pre_norm_out(static_cast<std::size_t>(M) * H, 0.0f);

                HeadMTPMegakernelInvocation head_inv{};
                head_inv.mode = HeadMTPMegakernelInvocation::Mode::TrunkFinalReadout;
                head_inv.prev_epilogue.kind = PrevEpilogueKind::MoELatentUpWideResWrite;
                head_inv.prev_epilogue.prev_ar_buf = prev_ar.data();
                head_inv.prev_epilogue.hc_mix = hc_mix.data();
                head_inv.prev_epilogue.hc_write = hc_write.data();
                head_inv.prev_epilogue.routed_norm_w = routed_norm.data();
                head_inv.prev_epilogue.latent_up = lat_up.desc;
                head_inv.prev_epilogue.rms_eps = 1e-5f;
                head_inv.streams = streams.data();
                head_inv.output = final_out.data();
                head_inv.pre_norm_hidden_out = pre_norm_out.data();
                head_inv.scratch = scratch_buf.data();
                head_inv.scratch_bytes = scratch_buf.size();
                head_inv.hc_head_read = hc_head_read.data();
                head_inv.norm_w = out_norm.data();
                head_inv.d_model = H; head_inv.d_latent = D_latent;
                head_inv.max_rows = M; head_inv.rms_eps = 1e-5f;

                {
                    const llaminar::v2::OpenMPTeamForkScope scope;
                    cpu::nemochonk::executeHeadMTP(head_inv);
                    EXPECT_LE(scope.forks(), 1u) << "executeHeadMTP TrunkFinalReadout M=" << M;
                }

                auto embd = randVec(static_cast<std::size_t>(M) * H, rng, 0.2f);
                auto hid = randVec(static_cast<std::size_t>(M) * H, rng, 0.2f);
                std::vector<float> mix_out(static_cast<std::size_t>(M) * H, 0.0f);
                HeadMTPMegakernelInvocation mix_inv{};
                mix_inv.mode = HeadMTPMegakernelInvocation::Mode::MTPInputMix;
                mix_inv.embd_in = embd.data();
                mix_inv.hidden_in = hid.data();
                mix_inv.output = mix_out.data();
                mix_inv.scratch = scratch_buf.data();
                mix_inv.scratch_bytes = scratch_buf.size();
                mix_inv.norm_w = out_norm.data();
                mix_inv.hnorm_w = hnorm.data();
                mix_inv.eh_proj = eh_proj.desc;
                mix_inv.d_model = H; mix_inv.max_rows = M; mix_inv.rms_eps = 1e-5f;

                {
                    const llaminar::v2::OpenMPTeamForkScope scope;
                    cpu::nemochonk::executeHeadMTP(mix_inv);
                    EXPECT_LE(scope.forks(), 1u) << "executeHeadMTP MTPInputMix M=" << M;
                }
            }
        }
    }

    TEST(NemoChonkMegakernelReplay, CPU_MTP_GDPStateRestorePlan_DynamicParams_And_RingKVCacheAdvance)
    {
        initCPUBackend(-1);
        constexpr int M = 4;
        constexpr int H = 64;
        constexpr int hl = 2;
        constexpr int dk = 32;
        constexpr int dv = 16;
        constexpr int q_dim = hl * dk;
        constexpr int v_dim = hl * dv;
        constexpr std::size_t conv_elems = 3u * (q_dim + 3u * (q_dim + v_dim));
        constexpr std::size_t ssm_elems = static_cast<std::size_t>(hl) * dk * dv;

        // 1. Verify NemoChonkGDPMegakernelStage::planCPUVerifierStateRestoreRows
        //    - Last row (row == live_rows - 1): zero-copy NativeAcceptedPrefixCommit
        //    - Earlier row (row == 1): exact 2-region Copy restoring conv_state and ssm_state bit-identically
        FP32Tensor conv_state({conv_elems});
        FP32Tensor ssm_state({ssm_elems});
        FP32Tensor conv_snap({static_cast<std::size_t>(M) * conv_elems});
        FP32Tensor ssm_snap({static_cast<std::size_t>(M) * ssm_elems});
        for (int r = 0; r < M; ++r)
        {
            for (std::size_t i = 0; i < conv_elems; ++i)
                conv_snap.mutable_data()[static_cast<std::size_t>(r) * conv_elems + i] = static_cast<float>(r * 1000 + static_cast<int>(i));
            for (std::size_t i = 0; i < ssm_elems; ++i)
                ssm_snap.mutable_data()[static_cast<std::size_t>(r) * ssm_elems + i] = static_cast<float>(r * 5000 + static_cast<int>(i));
        }
        std::memset(conv_state.mutable_data(), 0, conv_state.size_bytes());
        std::memset(ssm_state.mutable_data(), 0, ssm_state.size_bytes());

        FP32Tensor dummy_ctrl({static_cast<std::size_t>(std::max({H, q_dim, v_dim, 16}))});
        std::fill_n(dummy_ctrl.mutable_data(), dummy_ctrl.numel(), 1.0f);
        int live_rows = M;

        NemoChonkGDPMegakernelStage::Params gdp_p;
        gdp_p.layer_idx = 0;
        gdp_p.gdp_layer_ordinal = 0;
        gdp_p.device = DeviceId::cpu();
        gdp_p.hc_attn_read = &dummy_ctrl;
        gdp_p.attn_norm_w = &dummy_ctrl;
        gdp_p.conv_q_w = &dummy_ctrl;
        gdp_p.ssm_a = &dummy_ctrl;
        gdp_p.ssm_dt_bias = &dummy_ctrl;
        gdp_p.ssm_norm_w = &dummy_ctrl;
        for (int p = 0; p < 3; ++p)
        {
            gdp_p.conv_k_w[p] = &dummy_ctrl;
            gdp_p.conv_v_w[p] = &dummy_ctrl;
        }
        gdp_p.conv_state = &conv_state;
        gdp_p.ssm_state = &ssm_state;
        gdp_p.conv_snapshot = &conv_snap;
        gdp_p.ssm_snapshot = &ssm_snap;
        gdp_p.save_mtp_snapshot = true;
        gdp_p.snapshot_slots = M;
        gdp_p.d_model = H;
        gdp_p.h_local = hl;
        gdp_p.d_k = dk;
        gdp_p.d_v = dv;
        gdp_p.max_rows = M;
        gdp_p.device_live_rows = &live_rows;

        NemoChonkGDPMegakernelStage gdp_stage(std::move(gdp_p));

        // Full-accept fast path: row == live_rows - 1 -> zero-copy NativeAcceptedPrefixCommit
        {
            const int last_row = M - 1;
            std::vector<CPUVerifierStateRestorePlan> plans;
            ASSERT_TRUE(gdp_stage.planCPUVerifierStateRestoreRows(&last_row, 1, plans));
            ASSERT_EQ(plans.size(), 1u);
            EXPECT_EQ(plans[0].status, CPUVerifierStateRestorePlanStatus::Ready);
            EXPECT_EQ(plans[0].kind, CPUVerifierStateRestorePlanKind::NativeAcceptedPrefixCommit);
            EXPECT_EQ(plans[0].bytes, 0u);
        }

        // Dynamic live_rows shrink (live_rows = 3 < max_rows = 4): row 2 is zero-copy, row 3 rejected, row -1 is NoOp
        {
            live_rows = 3;
            const int dyn_last = 2;
            std::vector<CPUVerifierStateRestorePlan> plans;
            ASSERT_TRUE(gdp_stage.planCPUVerifierStateRestoreRows(&dyn_last, 1, plans));
            ASSERT_EQ(plans.size(), 1u);
            EXPECT_EQ(plans[0].kind, CPUVerifierStateRestorePlanKind::NativeAcceptedPrefixCommit);

            const int oob_row = 3;
            plans.clear();
            EXPECT_FALSE(gdp_stage.planCPUVerifierStateRestoreRows(&oob_row, 1, plans));

            const int noop_row = -1;
            plans.clear();
            ASSERT_TRUE(gdp_stage.planCPUVerifierStateRestoreRows(&noop_row, 1, plans));
            ASSERT_EQ(plans.size(), 1u);
            EXPECT_EQ(plans[0].status, CPUVerifierStateRestorePlanStatus::NoOp);
            live_rows = M;
        }

        // Partial-accept rollback path: row == 1 -> exact 2-region memcpy restoring conv_state + ssm_state
        {
            const int mid_row = 1;
            std::vector<CPUVerifierStateRestorePlan> plans;
            ASSERT_TRUE(gdp_stage.planCPUVerifierStateRestoreRows(&mid_row, 1, plans));
            ASSERT_EQ(plans.size(), 2u);
            EXPECT_EQ(plans[0].bytes, conv_elems * sizeof(float));
            EXPECT_EQ(plans[1].bytes, ssm_elems * sizeof(float));
            for (const auto &p : plans)
            {
                EXPECT_EQ(p.status, CPUVerifierStateRestorePlanStatus::Ready);
                ASSERT_NE(p.destination, nullptr);
                ASSERT_NE(p.source, nullptr);
                std::memcpy(p.destination, p.source, p.bytes);
            }
            EXPECT_EQ(std::memcmp(conv_state.data(), conv_snap.data() + mid_row * conv_elems,
                                  conv_elems * sizeof(float)), 0);
            EXPECT_EQ(std::memcmp(ssm_state.data(), ssm_snap.data() + mid_row * ssm_elems,
                                  ssm_elems * sizeof(float)), 0);
        }

        // 2. Verify CPURingKVCache::advanceExternalSequenceMetadata + truncateSequence
        //    (keeps prefix harvest and MTP KV rollback coherent with NemoChonk arena KV banks)
        MPIContext mpi(0, 1, MPI_COMM_NULL);
        auto kv = createCPURingKVCache(
            ActivationPrecision::FP32, mpi, /*n_layers=*/2, /*batch_size=*/1,
            /*max_seq_len=*/64, /*n_kv_heads=*/1, /*head_dim=*/32, DeviceId::cpu());
        ASSERT_NE(kv, nullptr);
        EXPECT_EQ(kv->sequenceState(0, 0).cached_tokens, 0u);
        ASSERT_TRUE(kv->advanceExternalSequenceMetadata(/*seq_idx=*/0, /*added_tokens=*/19));
        EXPECT_EQ(kv->sequenceState(0, 0).cached_tokens, 19u);
        EXPECT_EQ(kv->sequenceState(1, 0).cached_tokens, 19u);
        ASSERT_TRUE(kv->advanceExternalSequenceMetadata(/*seq_idx=*/0, /*added_tokens=*/4));
        EXPECT_EQ(kv->sequenceState(0, 0).cached_tokens, 23u);
        ASSERT_TRUE(kv->truncateSequence(/*seq_idx=*/0, /*new_length=*/20));
        EXPECT_EQ(kv->sequenceState(0, 0).cached_tokens, 20u);
        EXPECT_EQ(kv->sequenceState(1, 0).cached_tokens, 20u);
    }

    TEST(NemoChonkMegakernelReplay, CPU_FP16SubnormalRNE_And_SparseReLUSqrQ8QuantizationParity)
    {
        // Exact IEEE-754 binary16 round-to-nearest-even boundaries in the subnormal regime:
        // sparse ReLU^2 MoE expert activations routinely produce Q8_1 scales d = max_abs / 127
        // below 2^-14 (6.1035e-5), so software fp32_to_fp16() MUST match hardware F16C 0-ULP!
        struct Case { std::uint32_t f32_bits; std::uint16_t expected_f16; };
        const Case cases[] = {
            {0x00000000u, 0x0000u}, // +0.0
            {0x80000000u, 0x8000u}, // -0.0
            {0x33000000u, 0x0000u}, // +2^-25 (exact halfway to 0x0001 -> ties-to-even 0x0000)
            {0x33000001u, 0x0001u}, // +2^-25 + 1 ULP -> rounds up to min subnormal 0x0001
            {0xB3000001u, 0x8001u}, // -2^-25 - 1 ULP -> -min subnormal 0x8001
            {0x33C00000u, 0x0002u}, // +1.5 * 2^-24 (exact halfway between 1 and 2 -> ties-to-even 2)
            {0x34200000u, 0x0002u}, // +2.5 * 2^-24 (exact halfway between 2 and 3 -> ties-to-even 2)
            {0x34600000u, 0x0004u}, // +3.5 * 2^-24 (exact halfway between 3 and 4 -> ties-to-even 4)
            {0x387FA000u, 0x03FEu}, // 0x03FE.5 -> ties-to-even 0x03FE
            {0x387FE000u, 0x0400u}, // 0x03FF.5 -> ties-to-even carries to min normal 0x0400 (2^-14)
            {0x387FF000u, 0x0400u}, // 0x03FF.75 -> rounds up to min normal 0x0400
            {0x477FE000u, 0x7BFFu}, // max finite FP16 65504.0
            {0x477FF000u, 0x7C00u}, // 65520.0 -> overflows to +Inf
        };
        for (const auto &tc : cases)
        {
            float f = 0.0f;
            std::memcpy(&f, &tc.f32_bits, sizeof(float));
            const std::uint16_t sw = fp32_to_fp16(f);
            EXPECT_EQ(sw, tc.expected_f16) << "f32_bits=0x" << std::hex << tc.f32_bits;
#if defined(__F16C__)
            const std::uint16_t hw = static_cast<std::uint16_t>(
                _mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT)));
            EXPECT_EQ(sw, hw) << "F16C mismatch for f32_bits=0x" << std::hex << tc.f32_bits;
#endif
        }

        // Verify Q8_1 activation quantization across 64 blocks spanning the entire FP16 subnormal
        // scale regime (d in [5e-7, 6.1e-5], matching sparse ReLU^2 expert outputs): every block's
        // published `d` must equal exact IEEE-754 RNE `fp32_to_fp16(max_abs / 127.0f)` across all ISAs.
        constexpr int kBlocks = 64;
        constexpr int kDim = kBlocks * 32;
        std::vector<float> act(kDim, 0.0f);
        for (int b = 0; b < kBlocks; ++b)
        {
            const float peak = 1.0e-4f + static_cast<float>(b) * 1.2e-4f; // d = peak/127 in [7.87e-7, 6.03e-5]
            act[static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(b % 32)] = peak;
            act[static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>((b + 7) % 32)] = peak * 0.37f;
        }
        std::vector<Q8_1Block> q8(kBlocks);
        cpu::native_quantised::CPUNativeQuantisedGemmKernel::quantizeRowsQ8_1(act.data(), q8.data(), 1, kDim);
        for (int b = 0; b < kBlocks; ++b)
        {
            const float peak = 1.0e-4f + static_cast<float>(b) * 1.2e-4f;
            const std::uint16_t expected_d = fp32_to_fp16(peak / 127.0f);
            EXPECT_EQ(q8[static_cast<std::size_t>(b)].d, expected_d) << "block=" << b;
            EXPECT_GT(q8[static_cast<std::size_t>(b)].sum_qs, 0) << "block=" << b;
        }
    }

} // namespace llaminar2::nemochonk::test
