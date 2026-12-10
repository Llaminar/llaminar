/**
 * @file DeepSeekV4PrefillIngressSplitReplay.inc
 * @brief Single-term ingress arithmetic and dirty device-count replay on tight operand tails.
 */
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/deepseek4/DeepSeekV4PrefillIngressWorkspace.h"

TEST_F(DeepSeekV4CUDAKernels, CountedPrefillSplitIngressReplay)
{
#if CUDART_VERSION < 13000
    GTEST_SKIP() << "Counted work-node import requires CUDA 13";
#else
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    cudaDeviceProp hardware{};
    CUDA_OK(cudaGetDeviceProperties(&hardware, ordinal));
    if (hardware.major != 9 || hardware.minor != 0) GTEST_SKIP() << "Hopper ingress member";
    // This standalone fixture has no device context factory to admit the
    // physical inventory before the cold ingress seal queries residency.
    llaminar2::initializeCUDAHardwareMetadata();
    namespace backend = llaminar2::deepseek4::cuda;
    using Fp = llaminar2::cuda::FloatingDecodeProjection;
    // A wide live row-finish wave exceeds one CTA per SM. Keep tight
    // K/N operands to exercise the original ragged TMA/packing contracts.
    constexpr int M = 513, H = 131, HC = 2, Mix = (2 + HC) * HC, F = 65, Dh = 128, Hq = 3;
    constexpr int K0 = HC * H, Nq = Hq * Dh;
    constexpr float guard = -317.25f, eps = 1.e-6f;
    const auto device = llaminar2::DeviceId::cuda(ordinal);
    DeviceBuffer<std::int32_t> count(3);
    const RowExtent extent{M, count.data + 1};
    const auto hostTrunk = randomVector(M * K0, 781, .06f);
    const auto hostMix = randomVector(Mix * K0, 789, .03f); // Original FP32, not widened BF16.
    const std::vector<float> ones(H, 1.f), scale{.25f,.5f,.375f}, base(Mix, .0125f);
    DeviceBuffer<float> trunk(hostTrunk.size()), mixW(hostMix.size()), s(scale.size()), b(base.size()), g(H);
    DeviceBuffer<float> mix(M * Mix + 2), norm(M * H + 2), post(M * HC + 2), comb(M * HC * HC + 2);
    DeviceBuffer<float> qa(M * F + 2), kv(M * Dh + 2), qb(M * Nq + 2);
    DeviceBuffer<std::uint16_t> qaW(F * H), kvW(Dh * H), qbW(Nq * F);
    const auto bits = [](std::size_t n, unsigned seed) {
        std::vector<std::uint16_t> out(n);
        const auto v = randomVector(n, seed, .035f);
        for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<std::uint16_t>(qat::bitsOf(v[i]) >> 16);
        return out;
    };
    const auto qaHost = bits(qaW.count, 802), kvHost = bits(kvW.count, 800), qbHost = bits(qbW.count, 807);
    upload(trunk, hostTrunk); upload(mixW, hostMix); upload(s, scale); upload(b, base); upload(g, ones);
    upload(qaW, qaHost); upload(qbW, qbHost); upload(kvW, kvHost);
    const auto project = [](const auto &w, int n, int k, auto &out) {
        return backend::DecodeProjectionOutput{Fp{Fp::Encoding::BF16,w.data,n,k},out.data+1,n};
    };
    backend::DecodeIngressBinding inv{
        .mixes = {Fp{Fp::Encoding::FP32,mixW.data,Mix,K0},mix.data+1,Mix},
        .read = {.extent=extent,.hc=HC,.hidden=H,.trunk=trunk.data,.mixes=mix.data+1,.scale=s.data,.base=b.data,
            .gain=g.data,.output=norm.data+1,.post=post.data+1,.comb=comb.data+1},
        .queryA = project(qaW,F,H,qa), .queryBottleneck = {extent,1,F,true,eps,nullptr,{.ropeDim=0},false,ActivationQuant::None,nullptr,qa.data+1},
        .queryB = project(qbW,Nq,F,qb), .queryFinish = {extent,Hq,Dh,true,eps,nullptr,{.ropeDim=0},false,ActivationQuant::None,nullptr,qb.data+1},
        .rawKV = project(kvW,Dh,H,kv), .rawFinish = {extent,1,Dh,true,eps,nullptr,{.ropeDim=0},false,ActivationQuant::None,nullptr,kv.data+1}};
    const auto bytes = prefillIngressSplitLayout(M,K0,H,F,Mix).bytes();
    const auto words = bytes / sizeof(std::uint16_t);
    DeviceBuffer<std::uint16_t> planes(words + 128u);
    backend::PrefillIngressBinding binding{.rows=llaminar2::DeviceRowRange::deviceCounted(M,count.data+1),.operators=inv,
        .queryArithmetic=PrefillQueryArithmetic::CountedDenseTensorParallel};
    EXPECT_THROW(backend::PrefillIngressProgram::prepare(device,binding,3u),std::invalid_argument);
    binding.splitPlanes={planes.data,words-1u};
    EXPECT_THROW((void)backend::PrefillIngressProgram::prepare(device,binding,3u),std::invalid_argument);
    binding.splitPlanes={planes.data,words};
    const auto program=backend::PrefillIngressProgram::prepare(device,binding,3u);
    llaminar2::CUDAGraphCapture graph(stream_,ordinal);
    ASSERT_TRUE(graph.beginCapture());
    program.record(stream_,3u);
    ASSERT_TRUE(graph.endCapture());
    ASSERT_EQ(graph.computeNodeCount(),2u);
    ASSERT_TRUE(graph.instantiate());
    ASSERT_EQ(graph.loweredLiveLaunchSiteCount(),1u);

    const std::array buffers{&mix,&norm,&post,&comb,&qa,&kv,&qb};
    const std::array widths{Mix,H,HC,HC*HC,F,Dh,Nq};
    std::array<std::vector<float>, buffers.size()> full;
    DenseReplayWords replayWords("ingress.f32");
    for (const int active : {M,0,1,65,257,M})
    {
        SCOPED_TRACE(active);
        const std::vector<std::int32_t> counter{19,active,21};
        upload(count,counter);
        CUDA_OK(cudaMemsetAsync(planes.data,0xff,planes.count*sizeof(std::uint16_t),stream_));
        std::array<std::vector<float>,buffers.size()> poison;
        for (std::size_t i=0;i<buffers.size();++i)
        {
            poison[i].assign(buffers[i]->count,guard);
            upload(*buffers[i],poison[i]);
        }
        ASSERT_TRUE(graph.launch());
        EXPECT_EQ(download(count),counter);
        const auto scratch=download(planes);
        EXPECT_TRUE(std::all_of(scratch.begin()+(active ? words : 0u),scratch.end(),
            [](std::uint16_t v){return v==0xffffu;}));
        for (std::size_t i=0;i<buffers.size();++i)
        {
            const auto v=download(*buffers[i]);
            if (full[i].empty()) full[i]=v;
            const auto live=static_cast<std::size_t>(active)*widths[i];
            replayWords.append(std::span(v).subspan(1,live));
            EXPECT_EQ(std::memcmp(v.data()+1,full[i].data()+1,live*sizeof(float)),0) << i;
            EXPECT_EQ(v.front(),guard) << i;
            EXPECT_TRUE(std::all_of(v.begin()+1+live,v.end(),[=](float x){return x==guard;})) << i;
        }
    }
    replayWords.finish();
    // Use the offered FP32 HC operands and round both once. Check that the
    // fixture distinguishes rounded B from the original FP32 weight.
    unsigned distinguishesHc=0;
    for (int r=0;r<M;++r)
        for (int n=0;n<Mix;++n)
        {
            float sum=0.f, unroundedB=0.f;
            for (int k=0;k<K0;++k)
            {
                const float a=replayBf16(hostTrunk[r*K0+k]), b=hostMix[n*K0+k];
                sum=std::fma(a,replayBf16(b),sum);
                unroundedB=std::fma(a,b,unroundedB);
            }
            constexpr float tolerance=2.e-6f;
            distinguishesHc+=std::abs(sum-unroundedB)>2*tolerance;
            ASSERT_NEAR(sum,full[0][1+r*Mix+n],tolerance);
        }
    EXPECT_GT(distinguishesHc,0u);
    // Start from the actual received FP32 publication at each wave boundary.
    // Compare all outputs through the original fixed head transforms.
    const auto compare=[&](const auto &x,int k,const auto &w,int n,const auto &y,HeadNormRopeArgs finish) {
        std::vector<float> z(M*n);
        for (int r=0;r<M;++r) for (int c=0;c<n;++c)
        {
            z[r*n+c]=replaySingleTermDot(x.data()+1+r*k,w.data()+c*k,k);
        }
        finish.extent={M,nullptr}; finish.data=z.data();
        cpu_->headNormRope(finish,nullptr);
        for (std::size_t i=0;i<z.size();++i) ASSERT_NEAR(y[1+i],z[i],3.e-5) << i;
    };
    ASSERT_NO_FATAL_FAILURE(compare(full[1],H,qaHost,F,full[4],inv.queryBottleneck));
    ASSERT_NO_FATAL_FAILURE(compare(full[1],H,kvHost,Dh,full[5],inv.rawFinish));
    ASSERT_NO_FATAL_FAILURE(compare(full[4],F,qbHost,Nq,full[6],inv.queryFinish));
#endif
}
