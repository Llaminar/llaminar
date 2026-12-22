/**
 * @file CUDADeepSeekV4DecodeSeam.cuh
 * @brief Cooperative HCA completion inside the resident fixed-row ingress.
 */
#pragma once
#include "CUDADeepSeekV4DecodeIngress.h"
#include <cfloat>
#include <stdexcept>

namespace llaminar2::deepseek4::cuda::hca_seam
{
    inline constexpr unsigned kTileChannels = 4;
    inline constexpr unsigned kTileWords = 2 * 128 * kTileChannels;

    /**
     * @brief Exclusive phase-local loan from the admitted future Q-B output.
     * @details RetainedAttentionIngress binds this original FP32 output as a
     * disjoint arena view. The optional completion join publishes its folded
     * prefix to the packing CTA; the ordinary pre-bottleneck join retires the
     * loan before Q-B overwrites all those words. It is never a stage output
     * itself, never read off-seam, and adds no persistent storage.
     */
    class QueryBPrefixLoan
    {
    public:
        QueryBPrefixLoan() = default;
        [[nodiscard]] static QueryBPrefixLoan admit(const DecodeProjectionOutput &queryB,
            const HeadNormRopeArgs &queryFinish, const CompressorGeometry &geometry)
        {
            if (geometry.ratio != 128 || geometry.stream != CompressedStream::Attention ||
                geometry.headDim <= 0 || geometry.headDim > kMaxHeadDim ||
                queryB.output == nullptr || queryB.output != queryFinish.data ||
                queryB.columns < geometry.headDim)
                throw std::invalid_argument("DeepSeek-V4 HCA seam requires its disjoint, full Q-B output prefix");
            return QueryBPrefixLoan(queryB.output, static_cast<unsigned>(geometry.headDim));
        }
        [[nodiscard]] __device__ bool bound() const { return folded_ != nullptr; }
        [[nodiscard]] __device__ unsigned channels() const { return channels_; }
        [[nodiscard]] __device__ float *folded() const { return folded_; }
    private:
        QueryBPrefixLoan(float *folded, unsigned channels) : folded_(folded), channels_(channels) {}
        float *folded_ = nullptr;
        unsigned channels_ = 0;
    };

    /**
     * @brief Cooperatively prepare 128 weights per channel using the existing CTA tile bank.
     * @details Independent max/exp work is distributed over the CTA. Each
     * output lane replays all entries in ascending order, preserving the
     * leading zeros and original FP32 sum, FMA, and divide sequence.
     */
    __device__ __forceinline__ void foldTile(const CompressorPoolArgs &a, int pos,
        unsigned tile, float (&scratch)[1024], float *folded)
    {
        constexpr unsigned channels=4, entries=128, half=64;
        const auto lane=threadIdx.x;
        const unsigned local=lane%channels;
        const unsigned channel=tile*channels+local;
        const auto &g=a.geometry;
        const auto width=g.projectionWidth();
        const unsigned e0=lane/channels, e1=e0+half;
        const int first=pos-127;
        const auto read=[&](unsigned entry, float &score, float &kv){
            if(channel>=static_cast<unsigned>(g.headDim)) { score=-FLT_MAX; kv=0.f; return; }
            const int p=first+static_cast<int>(entry);
            if(p==pos)
            {
                score=a.score[channel]+a.ape[static_cast<std::size_t>(pos%g.ratio)*width+channel];
                kv=a.kv[channel];
            }
            else
            {
                const auto at=static_cast<std::size_t>(p%g.stateRows())*width+channel;
                score=a.stateScore[at];
                kv=a.stateKV[at];
            }
        };
        float score0,score1,kv0,kv1;
        read(e0,score0,kv0); read(e1,score1,kv1);
        float maximum=fmaxf(fmaxf(-FLT_MAX,score0),score1);
#pragma unroll
        for(int step=16;step>=4;step>>=1)
            maximum=fmaxf(maximum,__shfl_xor_sync(0xffffffffu,maximum,step));
        if(lane%32u<channels) scratch[(lane/32u)*channels+local]=maximum;
        __syncthreads();
        maximum=-FLT_MAX;
#pragma unroll
        for(unsigned warp=0;warp<8u;++warp) maximum=fmaxf(maximum,scratch[warp*channels+local]);
        __syncthreads(); // all threads retire the maxima before overlaying the fold planes
        const auto packed0=e0*channels+local,packed1=e1*channels+local;
        scratch[packed0]=expf(score0-maximum);
        scratch[packed1]=expf(score1-maximum);
        scratch[entries*channels+packed0]=kv0;
        scratch[entries*channels+packed1]=kv1;
        __syncthreads();
        if(lane<channels && channel<static_cast<unsigned>(g.headDim))
        {
            float sum=0.f,acc=0.f;
            // Fixed original entry order and leading zero for both accumulators.
#pragma unroll 1
            for(unsigned e=0;e<entries;++e)
            {
                const auto at=e*channels+local;
                const float weight=scratch[at];
                sum+=weight;
                acc=fmaf(weight,scratch[entries*channels+at],acc);
            }
            folded[channel]=acc/sum;
        }
        __syncthreads(); // possible next tile borrows the same CTA-local scratch
    }

}
