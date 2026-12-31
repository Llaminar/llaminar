/**
 * @file DeepSeekV4PrefillIngressSplitReplay.inc
 * @brief Single-term ingress arithmetic and dirty device-count replay on tight operand tails.
 */
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/deepseek4/DeepSeekV4PrefillIngressWorkspace.h"
#include "../../../utils/Q8ResidualAllFormatOracle.h"

/** @brief Reconstruct rounded native scale words directly from original IQ/Q8_K source blocks.
 * The original CPU row decoder provides the integer/eighth-grid witness;
 * stage coefficients independently without downloading GPU-prepared metadata. */
static double originalPackedIngressCoefficient(const llaminar2::TensorBase &source, std::size_t j, double weight)
{
    using namespace llaminar2;
    const auto *raw=static_cast<const std::uint8_t *>(source.raw_data());
    const auto b=j/256u, i=j%256u, sub=i/32u;
    const auto half=[](float v){return fp16_to_fp32(fp32_to_fp16(v));};
    float scale=0.f, delta=0.f;
    switch(source.native_type())
    {
    case TensorType::IQ3_XXS:
    {
        const auto &s=reinterpret_cast<const IQ3_XXSBlock *>(raw)[b];
        scale=fp16_to_fp32(s.d)*(0.5f+float(s.qs[64u+4u*sub+3u]>>4u))*0.5f;
        break;
    }
    case TensorType::IQ2_XXS:
    {
        const auto &s=reinterpret_cast<const IQ2_XXSBlock *>(raw)[b];
        const auto *bytes=reinterpret_cast<const std::uint8_t *>(s.qs);
        scale=fp16_to_fp32(s.d)*(0.5f+float(bytes[8u*sub+7u]>>4u))*0.25f;
        break;
    }
    case TensorType::IQ2_XS:
    {
        const auto &s=reinterpret_cast<const IQ2_XSBlock *>(raw)[b];
        const auto coeff=(s.scales[sub] >> (i%32u>=16u ? 4u : 0u)) & 15u;
        scale=fp16_to_fp32(s.d)*(0.5f+float(coeff))*0.25f;
        break;
    }
    case TensorType::IQ1_S:
    {
        const auto &s=reinterpret_cast<const IQ1_SBlock *>(raw)[b];
        const auto qh=s.qh[sub];
        scale=fp16_to_fp32(s.d)*float(2u*((qh>>12u)&7u)+1u);
        delta=(qh&0x8000u) ? -0.125f : 0.125f;
        break;
    }
    case TensorType::IQ1_M:
    {
        const auto &s=reinterpret_cast<const IQ1_MBlock *>(raw)[b];
        std::uint16_t sc[4]; std::memcpy(sc,s.scales,sizeof(sc));
        const auto d=std::uint16_t((sc[0]>>12u)|((sc[1]>>8u)&0xf0u)|((sc[2]>>4u)&0xf00u)|(sc[3]&0xf000u));
        const auto k=6u*(sub%2u)+(i%32u>=16u ? 3u : 0u);
        scale=fp16_to_fp32(d)*float(2u*((sc[sub/2u]>>k)&7u)+1u);
        break;
    }
    case TensorType::Q8_K:
    {
        const auto &s=reinterpret_cast<const Q8_KBlock *>(raw)[b];
        scale=s.d;
        break;
    }
    default: return weight;
    }
    const double factor=scale ? std::nearbyint((weight/scale-delta)*8.)/8. : 0.;
    if (static_cast<float>((factor+delta)*scale)!=static_cast<float>(weight))
        throw std::logic_error("Packed ingress CPU source coefficient does not match the original grid");
    return factor*half(scale)+half(scale*delta);
}

/** @brief Exercise the original counted Hopper native program with guarded replay and external projection oracles. */
template<bool Packed, bool PairedQuery>
void DeepSeekV4CUDAKernels::replayHopperPrefillIngress(llaminar2::cuda::FloatingDecodeProjection::Encoding qaEncoding,
    llaminar2::cuda::FloatingDecodeProjection::Encoding qbEncoding,
    const llaminar2::test::QuantizedVerifierFormatCase *packedQA,
    const llaminar2::test::QuantizedVerifierFormatCase *packedQB, bool smoke,
    const llaminar2::test::QuantizedVerifierFormatCase *packedHC,
    const llaminar2::test::QuantizedVerifierFormatCase *packedKV,
    llaminar2::cuda::FloatingDecodeProjection::Encoding kvEncoding)
{
#if CUDART_VERSION < 13000
    (void)qaEncoding;
    (void)qbEncoding;
    (void)packedQA;
    (void)packedQB;
    (void)packedHC;
    (void)packedKV;
    (void)kvEncoding;
    (void)smoke;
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
    constexpr int H = Packed ? 256 : 131, HC = 2, Mix = (2 + HC) * HC, F = PairedQuery ? 128 : Packed ? 256 : 65, Dh = 128, Hq = PairedQuery ? 12 : 3;
    const int M = Packed ? (smoke ? 2 : 67) : PairedQuery ? 640 : 513;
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
    const auto qaFP32 = randomVector(qaW.count, 812, .035f), qbFP32 = randomVector(qbW.count, 817, .035f);
    const auto fp16Bits = [](std::size_t n, unsigned seed) {
        std::vector<std::uint16_t> result(n);
        for (auto &word : result)
        {
            seed = 1664525u * seed + 1013904223u;
            word = static_cast<std::uint16_t>((seed & 0x8000u) | 0x2800u | ((seed >> 16u) & 0x3ffu));
        }
        return result;
    };
    const auto qa16 = fp16Bits(qaW.count, 811), qb16 = fp16Bits(qbW.count, 815);
    using Enc = Fp::Encoding;
    const bool originalKV = kvEncoding != Enc::BF16;
    const bool originalQA = qaEncoding != Enc::BF16, originalQB = qbEncoding != Enc::BF16;
    namespace ref = llaminar2::test;
    std::array<std::unique_ptr<llaminar2::TensorBase>, 4> nativeSource;
    std::array<std::optional<ref::GpuPreparedGemm>, 4> nativePrepared;
    std::array<llaminar2::DeviceNativeQuantisedMatrixDesc, 4> nativeDesc{};
    std::array<std::vector<double>, 4> nativeOriginal, nativeInputCoefficients;
    if constexpr (Packed)
    {
        ASSERT_TRUE(packedQA || packedQB || packedHC || packedKV);
        const std::array cases{packedQA, packedQB, packedHC, packedKV};
        constexpr std::array columns{F,Nq,Mix,Dh}, reductions{H,F,K0,H};
        for (std::size_t i = 0; i < cases.size(); ++i)
            if (const auto *f = cases[i])
            {
                ASSERT_TRUE(isHopperIngressPackedSource(f->tensor_type));
                nativeSource[i] = ref::q8_all_formats::source(*f, columns[i], reductions[i]);
                if (!smoke)
                {
                    nativeOriginal[i] = ref::q8_all_formats::originalWeights(*nativeSource[i]);
                    nativeInputCoefficients[i] = nativeOriginal[i];
                    // Q3_K stages two separately rounded FP16 scales for each
                    // K32 block. Derive those scales from original source
                    // metadata, never from the GPU's prepared descriptor.
                    if (f->tensor_type == llaminar2::TensorType::Q3_K)
                    {
                        const auto *raw = static_cast<const llaminar2::Q3_KBlock *>(nativeSource[i]->raw_data());
                        ASSERT_NE(raw, nullptr);
                        for (std::size_t j = 0; j < nativeOriginal[i].size(); ++j)
                        {
                            const auto &block = raw[j / 256u];
                            const auto subgroup = j % 256u / 16u;
                            const unsigned lo = (block.scales[subgroup % 8u] >> (subgroup >= 8u ? 4u : 0u)) & 15u;
                            const unsigned hi = (block.scales[8u + subgroup % 4u] >> (2u * (subgroup / 4u))) & 3u;
                            const float rawScale = llaminar2::fp16_to_fp32(block.d) * float(int(lo + 16u * hi) - 32);
                            const double weight = nativeOriginal[i][j];
                            const auto digit = rawScale ? std::nearbyint(weight / rawScale) : 0.;
                            ASSERT_EQ(digit * rawScale, weight);
                            ASSERT_GE(digit, -4.);
                            ASSERT_LE(digit, 3.);
                            nativeInputCoefficients[i][j] = digit * llaminar2::fp16_to_fp32(llaminar2::fp32_to_fp16(rawScale));
                        }
                    }
                    else for (std::size_t j = 0; j < nativeOriginal[i].size(); ++j)
                        nativeInputCoefficients[i][j] = originalPackedIngressCoefficient(*nativeSource[i], j, nativeOriginal[i][j]);
                }
                nativePrepared[i].emplace(ref::makeGpuPreparedGemm(nativeSource[i].get(), device,
                    std::string("dsv4.counted_ingress.role") + std::to_string(i) + "." + f->label));
                ASSERT_TRUE(nativePrepared[i]->kernel->inspectPreparedNativeQuantisedMatrixDesc(nativeDesc[i]));
                ASSERT_EQ(nativeDesc[i].codebook_id, f->device_execution_codebook_id);
            }
    }
    DeviceBuffer<float> qaF(qaEncoding == Enc::FP32 ? qaFP32.size() : 1u), qbF(qbEncoding == Enc::FP32 ? qbFP32.size() : 1u);
    if (qaEncoding == Enc::FP32) upload(qaF, qaFP32);
    if (qbEncoding == Enc::FP32) upload(qbF, qbFP32);
    upload(trunk, hostTrunk); upload(mixW, hostMix); upload(s, scale); upload(b, base); upload(g, ones);
    upload(qaW, qaEncoding == Enc::FP16 ? qa16 : qaHost);
    upload(qbW, qbEncoding == Enc::FP16 ? qb16 : qbHost);
    // A non-Q floating role owns its actual encoding, not relabeled BF16 bytes.
    const auto kv16 = fp16Bits(kvW.count, 823);
    const auto kvFP32 = randomVector(kvW.count, 824, .035f);
    DeviceBuffer<float> kvF(kvEncoding == Enc::FP32 ? kvFP32.size() : 1u);
    if (kvEncoding == Enc::FP32) upload(kvF, kvFP32);
    else upload(kvW, kvEncoding == Enc::FP16 ? kv16 : kvHost);
    const void *kvWeight = kvEncoding == Enc::FP32 ? static_cast<const void *>(kvF.data) : kvW.data;
    const auto project = [](const void *w, int n, int k, auto &out, Enc encoding) {
        return backend::DecodeProjectionOutput{Fp{encoding,w,n,k},out.data+1,n};
    };
    const void *queryAWeight = qaEncoding == Enc::FP32 ? static_cast<const void *>(qaF.data) : qaW.data;
    const void *queryBWeight = qbEncoding == Enc::FP32 ? static_cast<const void *>(qbF.data) : qbW.data;
    backend::DecodeIngressBinding inv{
        .mixes = {Fp{Fp::Encoding::FP32,mixW.data,Mix,K0},mix.data+1,Mix},
        .read = {.extent=extent,.hc=HC,.hidden=H,.trunk=trunk.data,.mixes=mix.data+1,.scale=s.data,.base=b.data,
            .gain=g.data,.output=norm.data+1,.post=post.data+1,.comb=comb.data+1},
        .queryA = project(queryAWeight,F,H,qa,qaEncoding), .queryBottleneck = {extent,1,F,true,eps,nullptr,{.ropeDim=0},false,ActivationQuant::None,nullptr,qa.data+1},
        .queryB = project(queryBWeight,Nq,F,qb,qbEncoding), .queryFinish = {extent,Hq,Dh,true,eps,nullptr,{.ropeDim=0},false,ActivationQuant::None,nullptr,qb.data+1},
        .rawKV = project(kvWeight,Dh,H,kv,kvEncoding), .rawFinish = {extent,1,Dh,true,eps,nullptr,{.ropeDim=0},false,ActivationQuant::None,nullptr,kv.data+1}};
    if (packedQA) inv.queryA.weights = llaminar2::cuda::NativeDecodeProjection{nativeDesc[0]};
    if (packedQB) inv.queryB.weights = llaminar2::cuda::NativeDecodeProjection{nativeDesc[1]};
    if (packedHC) inv.mixes.weights = llaminar2::cuda::NativeDecodeProjection{nativeDesc[2]};
    if (packedKV) inv.rawKV.weights = llaminar2::cuda::NativeDecodeProjection{nativeDesc[3]};
    const auto bytes = prefillIngressSplitLayout(M,K0,H,F,Mix).bytes();
    const auto words = bytes / sizeof(std::uint16_t);
    DeviceBuffer<std::uint16_t> planes(words + 128u);
    backend::PrefillIngressBinding binding{.rows=llaminar2::DeviceRowRange::deviceCounted(M,count.data+1),.operators=inv,
        .queryArithmetic=PrefillQueryArithmetic::CountedDenseTensorParallel};
    EXPECT_THROW((void)backend::PrefillIngressProgram::prepare(device,binding,3u),std::invalid_argument);
    binding.splitPlanes={planes.data,words-1u};
    EXPECT_THROW((void)backend::PrefillIngressProgram::prepare(device,binding,3u),std::invalid_argument);
    binding.splitPlanes={planes.data,words};
    if constexpr (Packed)
    {
        auto rejected = binding;
        rejected.operators.rawFinish.data = qa.data + 1; // Foreign output lineage, unrelated to codebook validity.
        EXPECT_THROW((void)backend::PrefillIngressProgram::prepare(device,rejected,3u),std::invalid_argument);
        rejected = binding;
        rejected.splitPlanes = {planes.data + 1, words};
        EXPECT_THROW((void)backend::PrefillIngressProgram::prepare(device,rejected,3u),std::invalid_argument);
    }
    const auto image=backend::PrefillIngressProgram::prepare(device,binding,3u);
    EXPECT_THROW(image.record(stream_,3u),std::logic_error); // Only its pre-sum grid launches a Hopper member.
    const auto program=backend::test::StandaloneIngress::prepare(image);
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
    // Keep the historical BF16 tensor witness unaltered; the mixed suite
    // has its own independent CPU oracle and dirty replay checks.
    std::optional<DenseReplayWords> replayWords;
    if (!Packed && !PairedQuery && !originalQA && !originalQB && !originalKV) replayWords.emplace("ingress.f32");
    const std::vector<int> activeCases = Packed ? (smoke ? std::vector<int>{1} : std::vector<int>{M,0,1,31,65,M})
        : PairedQuery ? std::vector<int>{M,0,1,513,639,M} : std::vector<int>{M,0,1,65,257,M};
    for (const int active : activeCases)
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
            if (replayWords) replayWords->append(std::span(v).subspan(1,live));
            EXPECT_EQ(std::memcmp(v.data()+1,full[i].data()+1,live*sizeof(float)),0) << i;
            EXPECT_EQ(v.front(),guard) << i;
            EXPECT_TRUE(std::all_of(v.begin()+1+live,v.end(),[=](float x){return x==guard;})) << i;
        }
    }
    if (replayWords) replayWords->finish();
    if (smoke)
    {
        for (std::size_t i = 0; i < buffers.size(); ++i)
            EXPECT_TRUE(std::all_of(full[i].begin() + 1, full[i].begin() + 1 + widths[i],
                [=](float x) { return std::isfinite(x) && x != guard; }));
        return;
    }
    // Use the offered FP32 HC operands and round both once. Check that the
    // fixture distinguishes rounded B from the original FP32 weight.
    unsigned distinguishesHc=0;
    for (int r=0;!packedHC && r<M;++r)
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
    if (!packedHC) EXPECT_GT(distinguishesHc,0u);
    // Start from the actual received FP32 publication at each wave boundary.
    // Compare all outputs through the original fixed head transforms.
    unsigned distinguishesFP32 = 0;
    const auto originalDot = [](const float *x, const float *w, int k) {
        std::array<float, 256> partial{};
        for (int lane = 0; lane < 256; ++lane)
            for (int i = lane; i < k; i += 256) partial[lane] = std::fma(x[i], w[i], partial[lane]);
        for (int stride = 128; stride; stride /= 2)
            for (int lane = 0; lane < stride; ++lane) partial[lane] += partial[lane + stride];
        return partial[0];
    };
    const auto compare=[&](const auto &x,int k,const auto &w,int n,const auto &y,HeadNormRopeArgs finish,
        const float *fp32 = nullptr) {
        std::vector<float> z(M*n), rounded(fp32 ? M*n : 0u);
        for (int r=0;r<M;++r) for (int c=0;c<n;++c)
        {
            const auto *row = x.data()+1+r*k;
            z[r*n+c] = fp32 ? originalDot(row, fp32 + c*k, k) : replaySingleTermDot(row,w.data()+c*k,k);
            if (fp32)
                for (int i = 0; i < k; ++i)
                    rounded[r*n+c] = std::fma(replayBf16(row[i]), replayBf16(fp32[c*k+i]), rounded[r*n+c]);
        }
        finish.extent={M,nullptr}; finish.data=z.data();
        cpu_->headNormRope(finish,nullptr);
        if (fp32)
        {
            finish.data=rounded.data();
            cpu_->headNormRope(finish,nullptr);
        }
        for (std::size_t i=0;i<z.size();++i)
        {
            ASSERT_NEAR(y[1+i],z[i],3.e-5) << i;
            if (fp32) distinguishesFP32 += std::abs(z[i]-rounded[i]) > 6.e-5f;
        }
    };
    const auto decodeFP16 = [](const auto &bits) {
        std::vector<float> result;
        result.reserve(bits.size());
        for (auto v : bits) result.push_back(math::halfToFloat(v));
        return result;
    };
    const auto qaExpanded = qaEncoding == Enc::FP16 ? decodeFP16(qa16) : qaFP32;
    const auto qbExpanded = qbEncoding == Enc::FP16 ? decodeFP16(qb16) : qbFP32;
    const auto comparePacked = [&](std::size_t role, const std::vector<float> &input, int k, int n,
                                   const std::vector<float> &observed, std::optional<HeadNormRopeArgs> finish) {
        SCOPED_TRACE(role);
        const auto &weights = nativeDesc[role];
        const auto &original = nativeOriginal[role];
        const auto &inputCoefficients = nativeInputCoefficients[role];
        const std::size_t blocks = std::size_t(M) * k / 32u;
        DeviceBuffer<float> in(std::size_t(M) * k), scales(blocks), raw(std::size_t(M) * n);
        DeviceBuffer<float> partial(blocks * n);
        DeviceBuffer<std::int8_t> codes(std::size_t(M) * k);
        DeviceBuffer<std::int32_t> sums(blocks);
        upload(in, std::vector<float>(input.begin() + 1, input.begin() + 1 + in.count));
        const int deviceOrdinal = device.ordinal;
        const std::unique_ptr<CUDAPrefillContext, decltype(&cudaPrefillContext_destroy)> context(
            cudaPrefillContext_create(deviceOrdinal), cudaPrefillContext_destroy);
        ASSERT_TRUE(context);
        cudaPrefillContext_bindWorkspace(context.get(), partial.data, partial.count * sizeof(float));
        ASSERT_TRUE(cudaQuantGemm_quantizeActivationsBlockwiseWithSums(in.data, codes.data, scales.data, sums.data,
            M, k, deviceOrdinal, stream_));
        ASSERT_TRUE(cudaNativeQuantisedPrefill_fp32_withPolicy(codes.data, weights.payload,
            llaminar2::native_quantised_scale::metadataPlanes(weights), raw.data, scales.data, sums.data,
            M, n, k, 1.0f, 0.0f, nullptr, nullptr, weights.codebook_id, weights.arithmeticPolicyCodebookId(),
            deviceOrdinal, stream_, context.get()));
        auto expected = download(raw);
        const auto q = download(codes);
        const auto d = download(scales);
        const auto s = download(sums);
        // Independent source-space witness: reconstruct the K32 packet from
        // original FP32 inputs, then dot against the original native tensor's
        // CPU decoder, not against the CUDA prepared metadata.
        for (std::size_t block = 0; block < blocks; ++block)
        {
            float max = 0.f;
            for (std::size_t lane = 0; lane < 32u; ++lane) max = std::max(max, std::abs(input[1 + block * 32u + lane]));
            const float scale = max > 0.f ? max / 127.f : 1.f;
            ASSERT_LE(std::abs(d[block] - scale), 2.f * std::numeric_limits<float>::epsilon() * scale);
            const float inv = 1.f / scale;
            int sum = 0;
            for (std::size_t lane = 0; lane < 32u; ++lane)
            {
                const float val = std::clamp(input[1 + block * 32u + lane] * inv, -127.f, 127.f);
                const auto code = static_cast<std::int8_t>(std::nearbyint(val));
                const auto actual = q[block * 32u + lane];
                if (actual != code) // CUDA fast reciprocal may tip a value within a few ULP of a half-integer.
                    ASSERT_LE(std::abs(val - actual), .50003f);
                sum += actual;
            }
            // Legacy control's sums are K32-block-major [K/32, M].
            // Its codes and scales are row-major; do not compare this
            // auxiliary compensation ledger using their linear index.
            const auto stripes = std::size_t(k) / 32u;
            ASSERT_EQ(s[(block % stripes) * M + block / stripes], sum);
        }
        for (int r = 0; r < M; ++r)
            for (int col = 0; col < n; ++col)
            {
                double dot = 0., mass = 0., originalDot = 0., metadataRoundingMass = 0.;
                for (int i = 0; i < k; ++i)
                {
                    const auto pos = std::size_t(r) * k + i;
                    const auto w = std::size_t(col) * k + i;
                    const double x = double(q[pos]) * d[pos / 32u];
                    const double term = x * inputCoefficients[w];
                    dot += term;
                    originalDot += x * original[w];
                    mass += std::abs(term);
                    metadataRoundingMass += std::abs(x * (inputCoefficients[w] - original[w]));
                }
                const auto actual = expected[std::size_t(r) * n + col];
                const double rounding = 6.e-6 * mass + 1.e-8;
                ASSERT_NEAR(actual, dot, rounding) << r << ',' << col;
                ASSERT_NEAR(actual, originalDot, rounding + metadataRoundingMass) << r << ',' << col;
            }
        if (finish)
        {
            finish->extent = {M, nullptr}; finish->data = expected.data();
            cpu_->headNormRope(*finish, nullptr);
        }
        for (std::size_t i = 0; i < expected.size(); ++i)
            ASSERT_NEAR(observed[1 + i], expected[i], 3.e-5) << i;
    };
    if (packedQA) ASSERT_NO_FATAL_FAILURE(comparePacked(0,full[1],H,F,full[4],inv.queryBottleneck));
    else ASSERT_NO_FATAL_FAILURE(compare(full[1],H,qaHost,F,full[4],inv.queryBottleneck,originalQA ? qaExpanded.data() : nullptr));
    if (packedKV) ASSERT_NO_FATAL_FAILURE(comparePacked(3,full[1],H,Dh,full[5],inv.rawFinish));
    else
    {
        const auto kvExpanded = kvEncoding == Enc::FP16 ? decodeFP16(kv16) : kvFP32;
        const auto before = distinguishesFP32;
        ASSERT_NO_FATAL_FAILURE(compare(full[1],H,kvHost,Dh,full[5],inv.rawFinish,
                                        originalKV ? kvExpanded.data() : nullptr));
        if (originalKV) EXPECT_GT(distinguishesFP32, before);
    }
    if (packedHC)
    {
        std::vector<float> guardedTrunk{guard};
        guardedTrunk.insert(guardedTrunk.end(),hostTrunk.begin(),hostTrunk.end());
        ASSERT_NO_FATAL_FAILURE(comparePacked(2,guardedTrunk,K0,Mix,full[0],std::nullopt));
    }
    if (packedQB) ASSERT_NO_FATAL_FAILURE(comparePacked(1,full[4],F,Nq,full[6],inv.queryFinish));
    else ASSERT_NO_FATAL_FAILURE(compare(full[4],F,qbHost,Nq,full[6],inv.queryFinish,originalQB ? qbExpanded.data() : nullptr));
    if (originalQA || originalQB) EXPECT_GT(distinguishesFP32, 0u);
#endif
}

TEST_F(DeepSeekV4CUDAKernels, CountedPrefillSplitIngressReplay)
{
    using Enc = llaminar2::cuda::FloatingDecodeProjection::Encoding;
    ASSERT_NO_FATAL_FAILURE(replayHopperPrefillIngress(Enc::BF16, Enc::BF16));
    ASSERT_NO_FATAL_FAILURE((replayHopperPrefillIngress<false, true>(Enc::BF16, Enc::BF16)));
}

TEST_F(DeepSeekV4CUDAKernels, CountedHopperTPFP32QueryIngressReplay)
{
    using Enc = llaminar2::cuda::FloatingDecodeProjection::Encoding;
    ASSERT_NO_FATAL_FAILURE(replayHopperPrefillIngress(Enc::FP32, Enc::BF16));
    ASSERT_NO_FATAL_FAILURE(replayHopperPrefillIngress(Enc::BF16, Enc::FP32));
    ASSERT_NO_FATAL_FAILURE(replayHopperPrefillIngress(Enc::FP32, Enc::FP32));
    ASSERT_NO_FATAL_FAILURE(replayHopperPrefillIngress(Enc::BF16, Enc::BF16, nullptr, nullptr,
                                                      false, nullptr, nullptr, Enc::FP32));
}

TEST_F(DeepSeekV4CUDAKernels, CountedHopperTPFP16QueryIngressReplay)
{
    using Enc = llaminar2::cuda::FloatingDecodeProjection::Encoding;
    ASSERT_NO_FATAL_FAILURE(replayHopperPrefillIngress(Enc::FP16, Enc::BF16));
    ASSERT_NO_FATAL_FAILURE(replayHopperPrefillIngress(Enc::BF16, Enc::FP16));
    ASSERT_NO_FATAL_FAILURE(replayHopperPrefillIngress(Enc::FP16, Enc::FP32));
    ASSERT_NO_FATAL_FAILURE(replayHopperPrefillIngress(Enc::BF16, Enc::BF16, nullptr, nullptr,
                                                      false, nullptr, nullptr, Enc::FP16));
}

class CountedHopperPackedQueryIngress : public DeepSeekV4CUDAKernels,
    public ::testing::WithParamInterface<llaminar2::test::QuantizedVerifierFormatCase> {};

TEST_P(CountedHopperPackedQueryIngress, PaddedOneRowSmoke)
{
    using Enc = llaminar2::cuda::FloatingDecodeProjection::Encoding;
    const auto &format = GetParam();
    ASSERT_NO_FATAL_FAILURE(replayHopperPrefillIngress<true>(Enc::BF16, Enc::BF16, &format, &format, true));
}

TEST_P(CountedHopperPackedQueryIngress, OracleAndDirtyReplay)
{
    using Enc = llaminar2::cuda::FloatingDecodeProjection::Encoding;
    const auto &format = GetParam();
    ASSERT_NO_FATAL_FAILURE(replayHopperPrefillIngress<true>(Enc::BF16, Enc::BF16, &format, nullptr));
    ASSERT_NO_FATAL_FAILURE(replayHopperPrefillIngress<true>(Enc::BF16, Enc::BF16, nullptr, &format));
    ASSERT_NO_FATAL_FAILURE(replayHopperPrefillIngress<true>(Enc::BF16, Enc::BF16, &format, &format));
}

TEST_P(CountedHopperPackedQueryIngress, PackedTrunkAndRawKVPaddedSmoke)
{
    using Enc = llaminar2::cuda::FloatingDecodeProjection::Encoding;
    const auto &format=GetParam();
    ASSERT_NO_FATAL_FAILURE(replayHopperPrefillIngress<true>(Enc::BF16,Enc::BF16,nullptr,nullptr,true,&format,&format));
}

TEST_P(CountedHopperPackedQueryIngress, PackedTrunkAndRawKVOracleAndDirtyReplay)
{
    using Enc = llaminar2::cuda::FloatingDecodeProjection::Encoding;
    const auto &format=GetParam();
    ASSERT_NO_FATAL_FAILURE(replayHopperPrefillIngress<true>(Enc::BF16,Enc::BF16,nullptr,nullptr,false,&format,&format));
}

INSTANTIATE_TEST_SUITE_P(PreparedNativeSources, CountedHopperPackedQueryIngress,
    ::testing::ValuesIn(llaminar2::test::quantizedVerifierFormats()),
    [](const auto &info) { return std::string(info.param.label); });
