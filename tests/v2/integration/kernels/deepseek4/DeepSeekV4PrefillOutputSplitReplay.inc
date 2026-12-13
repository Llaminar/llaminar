/**
 * @file DeepSeekV4PrefillOutputSplitReplay.inc
 * @brief Counted Wo replay against the independently expressed host arithmetic.
 */
#include "backends/BackendManager.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillPostAttention.h"
#include "kernels/deepseek4/DeepSeekV4PrefillOutputWorkspace.h"
#include <bit>
#include <cstdlib>
#include <filesystem>
#include <fstream>

namespace
{
/** @brief Optional terminal dump for comparing identical registered replays across sealed cores. */
class DenseReplayWords
{
public:
    explicit DenseReplayWords(const char *file)
    {
        if (const auto *dir = std::getenv("LLAMINAR_TEST_DENSE_REPLAY_WORD_DIR"); dir && *dir)
        {
            stream_.open(std::filesystem::path(dir) / file, std::ios::binary);
            stream_.exceptions(std::ios::failbit | std::ios::badbit);
        }
    }

    void append(std::span<const float> words)
    {
        if (stream_.is_open() && !words.empty())
            stream_.write(reinterpret_cast<const char *>(words.data()), words.size_bytes());
    }

    void finish()
    {
        if (stream_.is_open()) stream_.close();
    }

private:
    std::ofstream stream_;
};

/** @brief Host BF16 RNE bit rounding, independent of CUDA split code. */
float replayBf16(float x)
{
    const auto u=std::bit_cast<std::uint32_t>(x);
    return std::bit_cast<float>((u+0x7fffu+((u>>16)&1u))&0xffff0000u);
}

/** @brief Independent scalar FP32 oracle with one BF16 rounding per operand.
 * The scalar FMA chain does not model the tensor reduction tree; only exactly
 * representable fixtures compare both forms by bytes. */
float replaySingleTermDot(const float *a,const std::uint16_t *w,int k)
{
    float f=0.f;
    for (int i=0;i<k;++i)
        f=std::fma(replayBf16(a[i]),std::bit_cast<float>(std::uint32_t{w[i]}<<16),f);
    return f;
}
}

TEST_F(DeepSeekV4CUDAKernels, CountedPrefillSplitOutputReplay)
{
    namespace backend = llaminar2::deepseek4::cuda;
    int ordinal=-1;
    CUDA_OK(cudaGetDevice(&ordinal));
    cudaDeviceProp hardware{};
    CUDA_OK(cudaGetDeviceProperties(&hardware,ordinal));
    if (hardware.major!=9 || hardware.minor!=0) GTEST_SKIP()<<"Hopper split Wo requires sm_90a";
    // Ranked shape admits paired projections at 128-row multiples;
    // unpaired, short and empty replays reuse the same graph and banks.
    constexpr int capacity=4096, groups=2;
    constexpr float guard=-333.25f;
    constexpr std::uint64_t generation=42;
    const auto device=llaminar2::DeviceId::cuda(ordinal);
    ASSERT_NE(llaminar2::getBackendFor(device), nullptr);
    DenseReplayWords words("wo.f32");
    for (int rank:{128,129,256})
    {
        SCOPED_TRACE(rank);
        const int groupWidth=rank==256 ? 64 : 80;
        const int columns=rank==256 ? 256 : 537;
        const int fullK=groups*rank;
        DeviceBuffer<int> live(3);
        DeviceBuffer<float> input(capacity*groups*groupWidth), low(capacity*fullK+1u), out(capacity*columns+1u);
        DeviceBuffer<std::uint16_t> wa(groups*rank*groupWidth), wb(columns*fullK);
        const auto scratchWords=prefillOutputSplitBytes(capacity,groups,groupWidth,fullK)/sizeof(std::uint16_t);
        DeviceBuffer<std::uint16_t> scratch(scratchWords+128u);
        std::vector<float> x(input.count);
        for (std::size_t i=0;i<x.size();++i)
            x[i]=(1.0f+float(i%7)*0x1p-4f+float(i%19+1)*0x1p-13f+float(i%5+1)*0x1p-22f)*
                ((i&16u)?-1.0f:1.0f);
        auto weights=[](std::size_t n,unsigned s) {
            std::vector<std::uint16_t> w(n);
            for (std::size_t i=0;i<n;++i)
            {
                // Small dyadic weights keep the rounded products and their
                // whole-K sum exactly representable in FP32 on this tape.
                const float v=float(int((i%13+s)%7)-3)*0x1p-8f;
                w[i]=static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(v)>>16);
            }
            return w;
        };
        const auto a=weights(wa.count,3u), b=weights(wb.count,5u);
        upload(input,x); upload(wa,a); upload(wb,b);
        const auto rows=llaminar2::DeviceRowRange::deviceCounted(capacity,live.data+1);
        const RowExtent extent{capacity,live.data+1};
        backend::AttentionOutputPartialBinding binding{
            .lowRank={extent,groups,rank,groupWidth,WeightFormat::BF16,wa.data,input.data,low.data},
            .outputWeights=backend::FloatingDecodeProjection{
                backend::FloatingDecodeProjection::Encoding::BF16,wb.data,columns,fullK},
            .partial={out.data,out.count-1u},.columns=columns,
            .splitPlanes={scratch.data,scratchWords}};
        auto shortBank=binding;
        shortBank.splitPlanes=shortBank.splitPlanes.first(scratchWords-1u);
        using Placement = llaminar2::deepseek4::PrefillWoPlacement;
        EXPECT_THROW((void)backend::PrefillAttentionPartialProgram::prepare(
            device,rows,shortBank,Placement::LocalTensorParallel,generation),std::invalid_argument);
        EXPECT_THROW((void)backend::PrefillAttentionPartialProgram::prepare(
            device,rows,binding,Placement::WholeProjection,generation),std::invalid_argument);
        const auto program=backend::PrefillAttentionPartialProgram::prepare(
            device,rows,binding,Placement::LocalTensorParallel,generation);
        EXPECT_THROW(program.record(stream_,generation+1u),std::invalid_argument);
        llaminar2::CUDAGraphCapture graph(stream_,ordinal);
        ASSERT_TRUE(graph.beginCapture());
        program.record(stream_,generation);
        ASSERT_TRUE(graph.endCapture());
        EXPECT_EQ(graph.computeNodeCount(),2u);
        ASSERT_TRUE(graph.instantiate());
        EXPECT_EQ(graph.loweredLiveLaunchSiteCount(),1u);

        std::vector<float> firstLow, firstOut;
        for (int m:{4096,0,1,16,31,32,63,64,65,127,128,129,511,512,513,4095,4096})
        {
            SCOPED_TRACE(m);
            upload(live,std::vector{567,m,997});
            upload(low,std::vector<float>(low.count,guard));
            upload(out,std::vector<float>(out.count,guard));
            CUDA_OK(cudaMemsetAsync(scratch.data,m&1?0x83:0x7f,scratch.count*sizeof(std::uint16_t),stream_));
            ASSERT_TRUE(graph.launch());
            auto actualLow=download(low), actualOut=download(out);
            ASSERT_EQ(download(live),(std::vector{567,m,997}));
            const auto tailIsGuard=[&](const auto &v,int n) {
                return std::all_of(v.begin()+m*n,v.end(),[&](float v){return v==guard;});
            };
            ASSERT_TRUE(tailIsGuard(actualLow,fullK));
            ASSERT_TRUE(tailIsGuard(actualOut,columns));
            words.append(std::span(actualLow).first(std::size_t(m)*fullK));
            words.append(std::span(actualOut).first(std::size_t(m)*columns));
            const auto planes=download(scratch);
            const auto poison=std::uint16_t(m&1?0x8383:0x7f7f);
            ASSERT_TRUE(std::all_of(planes.begin()+(m?scratchWords:0u),planes.end(),[&](auto v){return v==poison;}));
            if (!m) continue;
            if (firstLow.empty()) { firstLow=actualLow; firstOut=actualOut; }
            else {
                EXPECT_EQ(std::memcmp(firstLow.data(),actualLow.data(),std::size_t(m)*fullK*sizeof(float)),0);
                EXPECT_EQ(std::memcmp(firstOut.data(),actualOut.data(),std::size_t(m)*columns*sizeof(float)),0);
            }
            for (int r : {0,m/2,m-1})
            {
                std::vector<float> wantLow(fullK);
                for (int g=0;g<groups;++g)
                    for (int n=0;n<rank;++n)
                    {
                        auto &oracle=wantLow[g*rank+n];
                        oracle=replaySingleTermDot(x.data()+(r*groups+g)*groupWidth,a.data()+(g*rank+n)*groupWidth,groupWidth);
                        EXPECT_EQ(std::bit_cast<std::uint32_t>(actualLow[r*fullK+g*rank+n]),std::bit_cast<std::uint32_t>(oracle));
                    }
                for (int n=0;n<columns;++n)
                    EXPECT_NEAR(actualOut[r*columns+n],replaySingleTermDot(wantLow.data(),b.data()+n*fullK,fullK),5e-8f);
            }
        }
    }
    words.finish();
}
