/**
 * @file CUDADeepSeekV4DSparkMegakernel.cu
 * @brief Single-launch persistent cooperative CUDA DSpark block drafter (Track 113).
 *
 * Executes the entire single-GPU DSpark block draft in ONE cooperative kernel launch:
 *   Phase 0: Compact dynamic-depth map (from serving_step::Window or fixed proposals) + Embedding Ingress
 *   Phase 1-3 (layers 0..L-1): Pre-HC, single-pass Q8_0 KV & QueryA, Bottleneck/RawFinish, single-pass
 *              Q8_0 QueryB, QueryFinish, Block Attention, 16-row Q8_0 OutA, single-pass Q8_0 OutB,
 *              Post-HC, 4x2 BF16 Router, Scored Top-6, LPT 8-row Static Grouping, 2-ahead streaming
 *              MXFP4 Gate/Up & Down (IMMA c=2..8, DP4A c=1), single-pass Q8_0 Shared FFN, FFN Fold+HC
 *              — with exact terminal-layer dead-row trimming (R = M = sum depth[s] on layer L-1)
 *   Phase 4: Exit HC Mix & OutputNorm (M compact rows)
 *   Phase 5: Single-pass DraftHead (Q6_K cp.async+m16n8k16 OR INT8 CUDADraftHeadPlane K-slab m16n8k32)
 *   Phase 6: L2-resident INT8 Greedy Markov (maxK hops with ragged seat masks) + parallel Confidence
 *
 * Invariants: 0 B spills, 0 B stack/LOCAL, <= 48 KiB static SMEM, <= 512 KiB .text,
 *             0-ULP M=1 == M=P batch invariance, zero host sync, zero hot-path allocations.
 */
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>

#include "CUDADeepSeekV4DSparkMegakernel.h"
#include "CUDADeepSeekV4DraftHead.cuh"
#include "kernels/deepseek4/CUDADeepSeekV4RowPrimitives.cuh"
#include "CUDADeepSeekV4GroupedPostExperts.cuh"
#include "CUDADeepSeekV4PostAttentionRouting.cuh"
#include "CUDADeepSeekV4PrefillQueryNormRope.cuh"
#include "CUDADeepSeekV4PrefillRouterTile.cuh"
#include "CUDADeepSeekV4PrefillRowFinish.cuh"
#include "CUDADeepSeekV4VerifierRowTile.cuh"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/common/DeviceFP32NumericalContract.h"
#include "kernels/common/DeviceNativeQuantisedContributionContract.h"
#include "kernels/common/DeviceSwiGLUNumericalContract.h"
#include "kernels/common/NativeCooperativeKernel.cuh"
#include "kernels/common/NativeEmbeddingDecode.h"
#include "kernels/common/ServingStepRules.h"
#include "kernels/cuda/gemm/CUDADenseK32Activation.cuh"
#include "kernels/cuda/gemm/CUDANativeQuantisedDirectPublishFast.cuh"
#include "kernels/cuda/gemm/CUDANativeQuantisedResidentBK64.h"
#include "kernels/cuda/moe/CUDAMoEBatchInvariantPolicy.h"
#include "kernels/cuda/moe/CUDAMoENativeQuantisedDecodeHelpers.cuh"
#include "kernels/cuda/moe/CUDAStaticExpertRouteGrouping.cuh"
#include "kernels/cuda/ops/CUDASamplingCommon.cuh"
#include "tensors/MXFP4Format.h"
#include "tensors/NativeQuantisedFormatInfo.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace llaminar2::deepseek4::cuda
{
namespace
{
    namespace bk = ::llaminar2::cuda::prefill;
    namespace dense = ::llaminar2::cuda::retained_projection;
    namespace moe = ::llaminar2::cuda::moe;
    namespace nqf = ::llaminar2::native_quantised_formats;
    namespace post = ::llaminar2::deepseek4::cuda::post_attention;
    using Boundary = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>;

    constexpr unsigned kThreads = 256u;
    constexpr unsigned kWarps = 8u;
    constexpr unsigned kMaxRows = static_cast<unsigned>(kDSparkMegaMaxTotalRows); // 40
    constexpr unsigned kMaxReq = static_cast<unsigned>(kDSparkMegaMaxRequests);   // 8
    constexpr unsigned kMaxHeadBanks = (kMaxRows + 7u) / 8u;                      // 5
    constexpr unsigned kHidden = 4096u;
    constexpr unsigned kHc = 4u;
    constexpr unsigned kHcWidth = 16384u;
    constexpr unsigned kHcMix = 24u;
    constexpr unsigned kQueryRank = 1024u;
    constexpr unsigned kHeads = 64u;
    constexpr unsigned kHeadDim = 512u;
    constexpr unsigned kRopeDim = 64u;
    constexpr unsigned kNopeDim = 448u;
    constexpr unsigned kOutGroups = 8u;
    constexpr unsigned kOutRank = 1024u;
    constexpr unsigned kOutWidth = 8192u;
    constexpr unsigned kSharedWidth = 2048u;
    constexpr unsigned kExpertWidth = 2048u;
    constexpr unsigned kExperts = 256u;
    constexpr unsigned kTopK = 6u;
    constexpr unsigned kMarkovRank = 256u;
    constexpr unsigned kWindow = 128u;
    constexpr unsigned kChunkRows = 8u;
    constexpr int kHeldConfidence = 4608;
    constexpr std::uint8_t kMXFP4 = nqf::MXFP4.codebook_id;
    constexpr std::uint8_t kQ8_0 = 19u;
    constexpr std::uint8_t kQ6_K = 8u;

    /** @brief Device-resident per-layer weight table (uploaded once during cold prepareGraphLaunch). */
    struct alignas(16) DeviceMegaLayer
    {
        const float *hcAttnFn;
        const float *hcAttnScale;
        const float *hcAttnBase;
        const float *attnNorm;
        const float *queryANorm;
        const float *kvNorm;
        const float *attnSinks;
        bk::ResidentBK64Projection queryA;
        bk::ResidentBK64Projection kv;
        bk::ResidentBK64Projection queryB;
        const void *outA;
        bk::ResidentBK64Projection outB;
        const float *hcFfnFn;
        const float *hcFfnScale;
        const float *hcFfnBase;
        const float *ffnNorm;
        const __nv_bfloat16 *routerBf16;
        const float *routerBias;
        bk::ResidentBK64Projection sharedGate;
        bk::ResidentBK64Projection sharedUp;
        bk::ResidentBK64Projection sharedDown;
        float sharedOperandLimit;
        const DeviceNativeQuantisedMatrixDesc *expertGate;
        const DeviceNativeQuantisedMatrixDesc *expertUp;
        const DeviceNativeQuantisedMatrixDesc *expertDown;
        float routedOperandLimit;
        const std::uint8_t *ring;
    };

    /** @brief Compact grid-constant kernel descriptor (<= 1 KB, zero per-layer bloat). */
    struct MegaArgs
    {
        const DeviceMegaLayer *layers;
        unsigned stages;
        unsigned blockRows;
        unsigned requests;
        unsigned proposals;
        int contextLimit;
        int vocab;
        int noiseToken;
        int supportStride;
        int sinkhornIters;
        float normEps;
        float hcEps;
        float routeScale;
        float attnScale;
        PackedKVEntryFormat kvFormat;
        RopePolicy rope;

        const std::int32_t *committedFrontier;
        const std::int32_t *anchor;
        const std::uint32_t *seat;
        const serving_step::Window *servingWindow;

        const void *embeddingSource;
        TensorType embeddingType;
        std::size_t embeddingRowStride;

        const float *hcHeadFn;
        const float *hcHeadScale;
        const float *hcHeadBase;
        const float *outputNorm;
        bk::ResidentBK64Projection headQ6;
        CUDADraftHeadPlane headPlane;
        const void *markovW1;
        TensorType markovW1Type;
        std::size_t markovW1Stride;
        CUDADraftHeadPlane markovW2Plane;
        const void *confidenceWeight;
        WeightFormat confidenceFormat;

        std::int32_t *positions;
        std::int32_t *tokens;
        float *embedding;
        float *trunk;
        float *hcMixOut;
        float *hcPost;
        float *hcComb;
        float *normalized;
        float *queryRankOut;
        float *query;
        float *kv;
        float *attn;
        float *outRank;
        float *out;
        float *routeIds;
        float *routeWeights;
        float *routed;
        float *shared;
        float *combined;
        float *sharedGateOut;
        float *sharedUpOut;
        float *headMixOut;
        float *headRaw;
        float *logits;
        float *markovW1Out;
        float *markovBiasOut;
        float *confInput;
        float *confidence;
        std::int32_t *support;
        std::int32_t *proposal;
        float *probability;

        std::int8_t *denseCodes;
        float *denseScales;
        std::int8_t *hiddenCodes;
        float *hiddenScales;
        float *routerLogits;
        int *expertCounts;
        int *expertOffsets;
        int *origToGrouped;
        int *groupedSlots;
        float *groupedWeights;
        std::int8_t *swigluCodes;
        float *swigluScales;
        float *downOut;
        std::uint32_t *liveTileIds;
        std::uint32_t *liveTileExtent;
        std::int32_t *partialIds;
        float *partialValues;
        std::int8_t *headActCodes;  ///< [kMaxHeadBanks][128][32] uint2 -> 32768 B/bank (for INT8 head plane).
        float *headActScales;       ///< [kMaxHeadBanks][128][8] float -> 4096 B/bank.
    };

    /** @brief Persistent per-CTA SMEM header surviving across all 7 phases (~336 B). */
    struct alignas(16) MegaHeader
    {
        unsigned long long argsAddr;
        unsigned curLayer;
        unsigned curStep;
        std::uint8_t depth[kMaxReq];
        std::uint8_t off[kMaxReq + 1u];
        std::uint8_t phys[kMaxRows];
        std::uint8_t owner[kMaxRows];
        std::uint8_t localRow[kMaxRows];
        std::uint8_t M;
        std::uint8_t maxK;
        std::int32_t compactPos[kMaxRows];
    };

    /** @brief Reload MegaArgs pointer from SMEM with volatile barrier to prevent cross-phase ptxas LICM register hoarding. */
    __device__ __forceinline__ const MegaArgs *parkedArgs(const MegaHeader &hdr)
    {
        unsigned long long v;
        asm volatile("ld.shared.u64 %0,[%1];" : "=l"(v) : "r"(static_cast<unsigned>(__cvta_generic_to_shared(&hdr.argsAddr))) : "memory");
        return reinterpret_cast<const MegaArgs *>(v);
    }

    __device__ __forceinline__ unsigned parkedLayer(const MegaHeader &hdr)
    {
        unsigned v;
        asm volatile("ld.shared.u32 %0,[%1];" : "=r"(v) : "r"(static_cast<unsigned>(__cvta_generic_to_shared(&hdr.curLayer))) : "memory");
        return v;
    }

    __device__ __forceinline__ unsigned parkedStep(const MegaHeader &hdr)
    {
        unsigned v;
        asm volatile("ld.shared.u32 %0,[%1];" : "=r"(v) : "r"(static_cast<unsigned>(__cvta_generic_to_shared(&hdr.curStep))) : "memory");
        return v;
    }

    /** @brief Attention SMEM bank (45.3 KiB <= 48 KiB: pre-split Q stays in registers, oHi[4..7] stages in SMEM -> 0 spills!). */
    struct alignas(16) MegaAttnScratch
    {
        static constexpr int kHeadTile = 16;
        static constexpr int kKeyTile = 16;
        static constexpr int kSliceDims = 64;
        static constexpr int kKeyStride = kSliceDims + 8;   // 72
        static constexpr int kScoreStride = kKeyTile + 4;   // 20 (16B aligned, float2 bank-conflict-free)
        static constexpr int kSteps = kSliceDims / 16;      // 4
        std::uint16_t keys[kWarps][kKeyTile][kKeyStride];   // 18,432 B
        float partial[kWarps][kHeadTile][kScoreStride];     // 10,240 B
        float probs[kHeadTile][kScoreStride];               //  1,280 B
        float rowScale[kHeadTile];                          //     64 B
        alignas(16) float oHi[kWarps][4][4][32];            // 16,384 B (o[4..7] across k0 -> -20 live regs!)
    };
    static_assert(sizeof(MegaAttnScratch) <= 46u * 1024u);

    /** @brief Single-pass Tensor-Core Q8_0 OutA scratch (22.75 KiB: 3-stage 544B cp.async.cg, 0 extraSum SMEM!). */
    struct alignas(16) MegaOutAScratch
    {
        alignas(16) std::uint32_t w[3][8][136];       // 13,056 B (3-stage x 8 rows x 16 Q8_0 blocks = 544 B/row)
        float partials[kMaxRows][kWarps][8];          // 10,240 B (8-warp deterministic K reduction)
    };
    static_assert(sizeof(MegaOutAScratch) <= 24u * 1024u);

    /** @brief 8-warp K-parallel float4 HC mixer scratch (128 B). */
    struct alignas(16) MegaMixScratch
    {
        float warpSums[4][kWarps];
    };

    /** @brief Single-pass 16-col 40-row Q8_0 scratch (44.0 KiB: double-buffered 512B cp.async.cg, 4-reg sum0 + extra!). */
    struct alignas(16) MegaQ8Scratch
    {
        alignas(16) float extra[kWarps][4][4][32];    // 16,384 B ([0]: p0-g1, [1]: p1-g0, [2]: p1-g1, [3]: p2-g0[0..1],g1[2..3])
        union
        {
            struct
            {
                union
                {
                    alignas(16) std::uint32_t w[2][kWarps][128]; //  8,192 B (active during k-loop)
                    float partials[kMaxRows][kWarps][16];        // 20,480 B (active during CTA reduce after k-loop)
                } wp;
                float tot[kMaxRows][16];                         //  2,560 B (survives across p_base iterations)
            } cta;
            struct
            {
                alignas(16) std::uint32_t w[2][kWarps][128];     //  8,192 B (same offset 0 as cta.wp.w!)
                alignas(16) float tot[kWarps][2][10][32];        // 20,480 B (survives across warp-indep parts)
            } wi;
        } u;
    };
    static_assert(sizeof(MegaQ8Scratch) <= 45u * 1024u);

    /** @brief Routed MXFP4 Gate/Up + Down scratch (17.4 KiB: 8-row IMMA + c==1 DP4A). */
    union alignas(16) MegaMXFP4Scratch
    {
        struct
        {
            float part[kChunkRows][16][32]; // 16,384 B
            float gate[kChunkRows][32];     //  1,024 B
        } gu;
        struct
        {
            float part1[2][16][32];         //  4,096 B
        } gu1;
        struct
        {
            float part1[16][128];           //  8,192 B
        } dn1;
    };
    static_assert(sizeof(MegaMXFP4Scratch) <= 18u * 1024u);

    /** @brief Single-pass 32-col/warp Q6_K LM head scratch (42.0 KiB: 3-stage 768B cp.async.cg, 0 bank conflicts!). */
    struct alignas(16) MegaQ6HeadScratch
    {
        alignas(16) std::uint32_t pay[kWarps][3][192]; // 18,432 B (3-stage ring x 8 warps x 32 cols x 24 B)
        union
        {
            alignas(16) float tot[kWarps][16][32];     // 16,384 B (split-K tot for M <= 16 -> zero L2 writes)
            alignas(16) float accHi[kWarps][24][32];   // 24,576 B (rows 16..39 accumulators for M = 17..40)
        } hi;
    };
    static_assert(sizeof(MegaQ6HeadScratch) <= 44u * 1024u);

    /** @brief Single-pass K-slab INT8 CUDADraftHeadPlane scratch (16 KiB, all M=1..40 in 1 HBM pass!). */
    struct alignas(16) MegaInt8HeadScratch
    {
        alignas(16) uint2 codes[2][4][kMaxHeadBanks][32];   // 10,240 B
        alignas(16) float scales[2][4][kMaxHeadBanks][8];   //  1,280 B
    };
    static_assert(sizeof(MegaInt8HeadScratch) <= 16u * 1024u);

    /** @brief L2-resident INT8 Markov + parallel Confidence scratch (<= 38 KiB). */
    union alignas(16) MegaMarkovScratch
    {
        struct
        {
            uint2 embedding[8][32];
            float embeddingScale[8][kMaxReq];
            float warpValues[kMaxReq][kWarps];
            int warpIds[kMaxReq][kWarps];
            CudaArgmaxPair blockBest[kMaxReq];
        } work;
        struct
        {
            float confidenceInput[kHeldConfidence];
            float confidenceWeight[kHeldConfidence];
        } conf;
    };
    static_assert(sizeof(MegaMarkovScratch) <= 40u * 1024u);

    /** @brief LPT 8-row static grouping scratch (~4.5 KiB). */
    struct alignas(16) MegaGroupPlanScratch
    {
        device_integer_scan::Scratch<kThreads> scan;
        unsigned bucketCnt[kMaxRows + 1u];
        unsigned bucketOff[kMaxRows + 1u];
        unsigned lptExp[kExperts];
    };

    /** @brief Complete static SMEM union (40.9 KiB <= 48 KiB default hardware budget on all sm_80+!). */
    struct alignas(16) MegaSmem
    {
        MegaHeader hdr;
        union
        {
            MegaMixScratch mix;
            cuda_detail::HCReadScratch hcRead;
            MegaQ8Scratch q8;
            MegaAttnScratch attn;
            MegaOutAScratch outA;
            prefill_router::FoldBank<4u, 2u> router;
            post::ScoredPostAttentionScratch<1024, 16, kThreads> routing;
            MegaGroupPlanScratch grouping;
            MegaMXFP4Scratch mx;
            MegaQ6HeadScratch q6Head;
            MegaInt8HeadScratch int8Head;
            MegaMarkovScratch markov;
        } u;
    };
    static_assert(sizeof(MegaSmem) <= 47u * 1024u, "MegaSmem must fit <= 48 KiB default static SMEM on all sm_80+!");

    // =========================================================================
    // Low-level memory / math helpers
    // =========================================================================
    __device__ __noinline__ void gridSync()
    {
        cooperative_groups::this_grid().sync();
    }

    __device__ __forceinline__ float4 ldCsF4(const float4 *ptr)
    {
        float4 v;
        asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
        return v;
    }

    __device__ __forceinline__ int4 ldCsInt4(const int4 *ptr)
    {
        int4 v;
        asm volatile("ld.global.cs.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
        return v;
    }

    __device__ __forceinline__ unsigned ldCsU32(const unsigned *ptr)
    {
        unsigned v;
        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
        return v;
    }

    __device__ __forceinline__ void immaM16N8K32(int (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
        unsigned b0, unsigned b1)
    {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
                     : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
    }

    __device__ __forceinline__ void mmaBF16(float (&c)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1)
    {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }

    __device__ __forceinline__ void splitBF16(float x0, float x1, std::uint32_t (&terms)[3])
    {
#pragma unroll
        for (int k = 0; k < 3; ++k)
        {
            const std::uint16_t h0 = qat::encodeBF16(x0), h1 = qat::encodeBF16(x1);
            terms[k] = static_cast<std::uint32_t>(h0) | (static_cast<std::uint32_t>(h1) << 16);
            x0 = qat::subRn(x0, qat::decodeBF16(h0));
            x1 = qat::subRn(x1, qat::decodeBF16(h1));
        }
    }

    __device__ __forceinline__ std::uint16_t exactKeyBF16(float value, bool chunk)
    {
        const std::uint32_t bits = __float_as_uint(value);
        if (chunk && (bits & 0xFFFFu) != 0u) cuda_detail::invalidDeviceState();
        return static_cast<std::uint16_t>(bits >> 16);
    }

    __device__ __forceinline__ float mxWeightScale(unsigned exponent)
    {
        return ::llaminar2::native_quantised_scale::stagedNativeScale(
            mxfp4::powerOfTwoBF16Word(static_cast<std::uint8_t>(exponent)));
    }

    __device__ __forceinline__ float foldMxBlock(float acc, int dot, float actScale, float weightScale)
    {
        return __fadd_rn(acc, ::llaminar2::device_native_quantised_contract::singleScaleBlock(dot, weightScale, actScale));
    }

    // =========================================================================
    // Phase 0: Compact map + Embedding Ingress
    // =========================================================================
    __device__ __forceinline__ float decodeEmbeddingCol(const MegaArgs &a, int token, unsigned col)
    {
        const auto *row = static_cast<const unsigned char *>(a.embeddingSource) + std::size_t(token) * a.embeddingRowStride;
        switch (a.embeddingType)
        {
        case TensorType::Q6_K: return native_embedding::decode<TensorType::Q6_K>(row, col, {});
        case TensorType::Q8_0: return native_embedding::decode<TensorType::Q8_0>(row, col, {});
        case TensorType::BF16: return __uint_as_float(static_cast<unsigned>(reinterpret_cast<const std::uint16_t *>(row)[col]) << 16u);
        case TensorType::FP16: return __half2float(__ushort_as_half(reinterpret_cast<const std::uint16_t *>(row)[col]));
        case TensorType::FP32: return reinterpret_cast<const float *>(row)[col];
        default: __trap(); return 0.f;
        }
    }

    __device__ __forceinline__ void phase0Ingress(const MegaArgs &a, MegaHeader &hdr)
    {
        const unsigned tid = threadIdx.x;
        if (tid == 0u)
        {
            unsigned m = 0u, maxK = 0u;
            for (unsigned req = 0u; req < a.requests; ++req)
            {
                unsigned k = a.proposals;
                if (a.servingWindow)
                {
                    const unsigned member = a.servingWindow->member[req];
                    if (member >= serving_step::kMaxSeats) __trap();
                    const unsigned d = a.servingWindow->step.drafts[member];
                    if (d == 0u || d > a.proposals) __trap();
                    k = d;
                }
                hdr.depth[req] = static_cast<std::uint8_t>(k);
                hdr.off[req] = static_cast<std::uint8_t>(m);
                if (k > maxK) maxK = k;
                const int frontier = a.committedFrontier[req];
                for (unsigned j = 0u; j < k; ++j)
                {
                    hdr.phys[m] = static_cast<std::uint8_t>(req * a.blockRows + j);
                    hdr.owner[m] = static_cast<std::uint8_t>(req);
                    hdr.localRow[m] = static_cast<std::uint8_t>(j);
                    hdr.compactPos[m] = frontier + static_cast<int>(j);
                    ++m;
                }
            }
            hdr.off[a.requests] = static_cast<std::uint8_t>(m);
            hdr.M = static_cast<std::uint8_t>(m);
            hdr.maxK = static_cast<std::uint8_t>(maxK);
        }
        __syncthreads();

        const unsigned totalRows = a.requests * a.blockRows;
        const std::size_t totalVals = std::size_t(totalRows) * kHidden;
        const std::size_t stride = std::size_t(gridDim.x) * kThreads;
#pragma unroll 1
        for (std::size_t idx = std::size_t(blockIdx.x) * kThreads + tid; idx < totalVals; idx += stride)
        {
            const unsigned row = static_cast<unsigned>(idx / kHidden);
            const unsigned col = static_cast<unsigned>(idx % kHidden);
            const unsigned req = row / a.blockRows;
            const unsigned loc = row % a.blockRows;
            const int frontier = a.committedFrontier[req], anchor = a.anchor[req];
            if (frontier <= 0 || frontier > a.contextLimit - static_cast<int>(a.blockRows) ||
                anchor < 0 || anchor >= a.vocab) __trap();
            const int token = loc == 0u ? anchor : a.noiseToken;
            const float value = decodeEmbeddingCol(a, token, col);
            a.embedding[idx] = value;
#pragma unroll
            for (unsigned j = 0u; j < kHc; ++j)
                a.trunk[(std::size_t(row) * kHc + j) * kHidden + col] = value;
            if (col == 0u)
            {
                a.positions[row] = frontier + static_cast<int>(loc);
                a.tokens[row] = token;
            }
        }
        gridSync();
    }

    // =========================================================================
    // Shared Phase Helpers: FP32 HC Mixer, K32 Quantizer, Single-Pass Q8_0 MMA
    // =========================================================================

    /** @brief 8-warp K-parallel float4 4-row weight-reusing FP32 HC mixer (0-ULP M=1 == M=P batch invariant!). */
    __device__ __forceinline__ void publishMegaMixer4(const float *weight, const float *trunk, float *output,
        unsigned rank, unsigned rows, const std::uint8_t *physMap, MegaMixScratch &sc)
    {
        const unsigned tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
        const unsigned passes = (rows + 3u) / 4u;
        const unsigned total = rank * passes;
        constexpr unsigned kVecs = kHcWidth / 4u; // 4096 float4s
#pragma unroll 1
        for (unsigned task = blockIdx.x; task < total; task += gridDim.x)
        {
            const unsigned outCol = task / passes;
            const unsigned firstRow = (task % passes) * 4u;
            const unsigned live = min(rows - firstRow, 4u);
            const auto *wRow = reinterpret_cast<const float4 *>(weight + std::size_t(outCol) * kHcWidth);
            const unsigned pr0 = physMap ? physMap[firstRow] : firstRow;
            const unsigned pr1 = live > 1u ? (physMap ? physMap[firstRow + 1u] : firstRow + 1u) : pr0;
            const unsigned pr2 = live > 2u ? (physMap ? physMap[firstRow + 2u] : firstRow + 2u) : pr0;
            const unsigned pr3 = live > 3u ? (physMap ? physMap[firstRow + 3u] : firstRow + 3u) : pr0;
            const auto *x0 = reinterpret_cast<const float4 *>(trunk + std::size_t(pr0) * kHcWidth);
            const auto *x1 = reinterpret_cast<const float4 *>(trunk + std::size_t(pr1) * kHcWidth);
            const auto *x2 = reinterpret_cast<const float4 *>(trunk + std::size_t(pr2) * kHcWidth);
            const auto *x3 = reinterpret_cast<const float4 *>(trunk + std::size_t(pr3) * kHcWidth);
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            auto dot4 = [](float acc, const float4 &a, const float4 &b) __attribute__((always_inline)) -> float {
                acc = fmaf(a.x, b.x, acc);
                acc = fmaf(a.y, b.y, acc);
                acc = fmaf(a.z, b.z, acc);
                return fmaf(a.w, b.w, acc);
            };
#pragma unroll 4
            for (unsigned c = tid; c < kVecs; c += kThreads)
            {
                const float4 w = ldCsF4(wRow + c);
                s0 = dot4(s0, w, __ldg(x0 + c));
                if (live > 1u) s1 = dot4(s1, w, __ldg(x1 + c));
                if (live > 2u) s2 = dot4(s2, w, __ldg(x2 + c));
                if (live > 3u) s3 = dot4(s3, w, __ldg(x3 + c));
            }
            const float o0 = cuda_detail::warpSum(s0);
            const float o1 = live > 1u ? cuda_detail::warpSum(s1) : 0.0f;
            const float o2 = live > 2u ? cuda_detail::warpSum(s2) : 0.0f;
            const float o3 = live > 3u ? cuda_detail::warpSum(s3) : 0.0f;
            if (!lane)
            {
                sc.warpSums[0][warp] = o0;
                sc.warpSums[1][warp] = o1;
                sc.warpSums[2][warp] = o2;
                sc.warpSums[3][warp] = o3;
            }
            __syncthreads();
            if (tid < live)
            {
                float sum = 0.0f;
#pragma unroll
                for (unsigned w = 0u; w < kWarps; ++w) sum += sc.warpSums[tid][w];
                output[std::size_t(firstRow + tid) * rank + outCol] = sum;
            }
            __syncthreads();
        }
    }

    /** @brief Exact HCRead with optional physical-row trunk indirection (writes compact outputs [0..rows-1]). */
    template <bool Head>
    __device__ __forceinline__ void publishMegaHCRead(const float *trunk, const float *mixes,
        const float *scale, const float *base, const float *gain, float normEps, float hcEps, int sinkhornIters,
        float *mixedOut, float *output, float *postOut, float *combOut, unsigned rows, const std::uint8_t *physMap,
        cuda_detail::HCReadScratch &scratch)
    {
        HCReadArgs baseArgs{};
        baseArgs.extent = {1, nullptr};
        baseArgs.hc = static_cast<int>(kHc);
        baseArgs.hidden = static_cast<int>(kHidden);
        baseArgs.head = Head;
        baseArgs.normEps = normEps;
        baseArgs.hcEps = hcEps;
        baseArgs.outputEps = normEps;
        baseArgs.sinkhornIters = sinkhornIters;
        baseArgs.scale = scale;
        baseArgs.base = base;
        baseArgs.gain = gain;
#pragma unroll 1
        for (unsigned m = blockIdx.x; m < rows; m += gridDim.x)
        {
            const unsigned pr = physMap ? physMap[m] : m;
            HCReadArgs r = baseArgs;
            r.trunk = trunk + std::size_t(pr) * kHcWidth;
            r.mixes = mixes + std::size_t(m) * (Head ? kHc : kHcMix);
            r.mixed = Head ? (mixedOut + std::size_t(m) * kHidden) : nullptr;
            r.output = output + std::size_t(m) * kHidden;
            r.post = Head ? nullptr : (postOut + std::size_t(m) * kHc);
            r.comb = Head ? nullptr : (combOut + std::size_t(m) * (kHc * kHc));
            cuda_detail::executeHCReadRow<false, cuda_detail::HCCoefficientOwnership::Cell,
                cuda_detail::HCReadSchedule::DecodeIngress>(r, 0, scratch);
            __syncthreads();
        }
    }

    /** @brief Quantize @p rows x @p width FP32 rows into dense K32 bank using exact quantizeDenseK32Warp. */
    __device__ __forceinline__ void publishMegaPackK32(const float *input, unsigned width, unsigned rows,
        std::int8_t *codes, float *scales)
    {
        const unsigned blocks = rows * (width / 32u);
        const unsigned warp = blockIdx.x * kWarps + (threadIdx.x >> 5u);
        const unsigned stride = gridDim.x * kWarps;
        const unsigned lane = threadIdx.x & 31u;
#pragma unroll 1
        for (unsigned k = warp; k < blocks; k += stride)
        {
            const std::size_t off = std::size_t(k) * 32u;
            dense::quantizeDenseK32Warp(input[off + lane], codes + off, scales + k, lane);
        }
    }

    /** @brief Single-pass 0-ULP 16-col Q8_0 MMA16x8 projection (4-stage 512B cp.async.cg, register accumulators for all 1..40 rows!). */
    __device__ __forceinline__ void publishMegaQ8One(const bk::ResidentBK64Projection &p,
        const std::int8_t *codes, const float *scales, unsigned rows, unsigned taskOffset,
        MegaQ8Scratch &scratch)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const auto &w = p.weights;
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
        const auto *w_scales = static_cast<const std::uint16_t *>(w.scales);
        const unsigned colTiles = (n + 15u) / 16u;
        const unsigned passes = (rows + 15u) / 16u; // 1..3
        const unsigned tid = threadIdx.x;
        const unsigned lane = tid & 31u;
        const unsigned warp = tid >> 5u;
        const unsigned lane_row = lane >> 2u;
        const unsigned kword = lane & 3u;
        const unsigned c_lo = kword * 2u;
        const unsigned c_hi = c_lo + 1u;
        const auto *act_w = reinterpret_cast<const std::uint32_t *>(codes);

        auto issueW16 = [&](unsigned col0, unsigned blk, unsigned stage) __attribute__((always_inline)) {
            const std::size_t elem0 = std::size_t(blk) * n + col0;
            const void *gptr = w.payload + elem0 * 32u + std::size_t(lane) * 16u;
            const std::uint32_t smem = static_cast<std::uint32_t>(__cvta_generic_to_shared(scratch.u.wi.w[stage][warp] + lane * 4u));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem), "l"(gptr) : "memory");
            asm volatile("cp.async.commit_group;" ::: "memory");
        };
        auto ldWs16 = [&](unsigned col0, unsigned blk) __attribute__((always_inline)) -> std::uint16_t {
            std::uint16_t v = 0u;
            if (lane < 16u)
                asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(w_scales + std::size_t(blk) * n + col0 + lane));
            return v;
        };

        auto stepBlock16 = [&](unsigned b, unsigned stage, std::uint16_t wsRaw,
            float (&sum0)[4]) __attribute__((always_inline)) {
            const float my_ws = (lane < 16u) ? __half2float(__ushort_as_half(wsRaw)) : 0.0f;
            const std::uint32_t *wp = scratch.u.wi.w[stage][warp];
            const std::size_t k_words = std::size_t(blocks) * 8u;
            const unsigned a_off = b * 8u + kword;

#pragma unroll 1
            for (unsigned pass = 0u; pass < passes; ++pass)
            {
                const unsigned firstRow = pass * 16u;
                const unsigned live = min(rows - firstRow, 16u);
                const bool has_hi = live > 8u;
                const unsigned r0 = firstRow + (lane_row < live ? lane_row : (live - 1u));
                const unsigned r1 = has_hi ? (firstRow + ((lane_row + 8u) < live ? (lane_row + 8u) : (live - 1u))) : r0;
                const std::uint32_t a0 = __ldg(act_w + std::size_t(r0) * k_words + a_off);
                const std::uint32_t a1 = has_hi ? __ldg(act_w + std::size_t(r1) * k_words + a_off) : 0u;
                const std::uint32_t a2 = __ldg(act_w + std::size_t(r0) * k_words + a_off + 4u);
                const std::uint32_t a3 = has_hi ? __ldg(act_w + std::size_t(r1) * k_words + a_off + 4u) : 0u;
                const float sc0 = __ldg(scales + std::size_t(r0) * blocks + b);
                const float sc1 = has_hi ? __ldg(scales + std::size_t(r1) * blocks + b) : 0.0f;

#pragma unroll 1
                for (unsigned g = 0u; g < 2u; ++g)
                {
                    const std::uint32_t gb0 = wp[(g * 8u + lane_row) * 8u + kword];
                    const std::uint32_t gb1 = wp[(g * 8u + lane_row) * 8u + kword + 4u];
                    const float ws0 = __shfl_sync(0xffffffffu, my_ws, static_cast<int>(g * 8u + c_lo));
                    const float ws1 = __shfl_sync(0xffffffffu, my_ws, static_cast<int>(g * 8u + c_hi));
                    int32_t dot[4] = {0, 0, 0, 0};
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                        : "+r"(dot[0]), "+r"(dot[1]), "+r"(dot[2]), "+r"(dot[3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(gb0), "r"(gb1));
                    const float d0 = device_native_quantised_contract::singleScaleBlock(dot[0], ws0, sc0);
                    const float d1 = device_native_quantised_contract::singleScaleBlock(dot[1], ws1, sc0);
                    if (pass == 0u && g == 0u)
                    {
                        sum0[0] = __fadd_rn(sum0[0], d0);
                        sum0[1] = __fadd_rn(sum0[1], d1);
                        if (has_hi)
                        {
                            sum0[2] = __fadd_rn(sum0[2], device_native_quantised_contract::singleScaleBlock(dot[2], ws0, sc1));
                            sum0[3] = __fadd_rn(sum0[3], device_native_quantised_contract::singleScaleBlock(dot[3], ws1, sc1));
                        }
                    }
                    else if (pass < 2u)
                    {
                        const unsigned slot = pass == 0u ? 0u : (1u + g);
                        scratch.extra[warp][slot][0][lane] = __fadd_rn(scratch.extra[warp][slot][0][lane], d0);
                        scratch.extra[warp][slot][1][lane] = __fadd_rn(scratch.extra[warp][slot][1][lane], d1);
                        if (has_hi)
                        {
                            scratch.extra[warp][slot][2][lane] = __fadd_rn(scratch.extra[warp][slot][2][lane], device_native_quantised_contract::singleScaleBlock(dot[2], ws0, sc1));
                            scratch.extra[warp][slot][3][lane] = __fadd_rn(scratch.extra[warp][slot][3][lane], device_native_quantised_contract::singleScaleBlock(dot[3], ws1, sc1));
                        }
                    }
                    else
                    {
                        scratch.extra[warp][3][g * 2u + 0u][lane] = __fadd_rn(scratch.extra[warp][3][g * 2u + 0u][lane], d0);
                        scratch.extra[warp][3][g * 2u + 1u][lane] = __fadd_rn(scratch.extra[warp][3][g * 2u + 1u][lane], d1);
                    }
                }
            }
        };

        // Unified single-instantiation loop for BOTH CTA split-K and warp-independent 16-col modes!
        auto getLoopCfg = [&](unsigned &numPartsOut, unsigned &groupWarpsOut, unsigned &tilesPerCtaOut,
                              bool &orderedOut, bool &warpIndepOut) __attribute__((always_inline)) {
            const unsigned kb_ = static_cast<unsigned>(p.serial.count);
            orderedOut = (p.orderedReducer != 0);
            warpIndepOut = (!orderedOut || kb_ <= 1u || colTiles >= gridDim.x * 4u);
            numPartsOut = orderedOut ? kb_ : 1u;
            groupWarpsOut = warpIndepOut ? 1u : (kb_ <= 2u ? 2u : (kb_ <= 4u ? 4u : kWarps));
            tilesPerCtaOut = kWarps / groupWarpsOut;
        };

        unsigned initNumParts, initGroupWarps, initTilesPerCta;
        bool initOrdered, initWarpIndep;
        getLoopCfg(initNumParts, initGroupWarps, initTilesPerCta, initOrdered, initWarpIndep);
        const unsigned totalOuter = initWarpIndep ? colTiles : ((colTiles + initTilesPerCta - 1u) / initTilesPerCta);
        const unsigned outerStride = initWarpIndep ? (gridDim.x * kWarps) : gridDim.x;
        const unsigned outerMine = initWarpIndep ? (blockIdx.x * kWarps + warp) : blockIdx.x;
        const unsigned lead = taskOffset % outerStride;
        const unsigned firstOuter = outerMine >= lead ? outerMine - lead : outerMine + outerStride - lead;

#pragma unroll 1
        for (unsigned outer = firstOuter; outer < totalOuter; outer += outerStride)
        {
            unsigned numParts, groupWarps, tilesPerCta;
            bool ordered, warpIndep;
            getLoopCfg(numParts, groupWarps, tilesPerCta, ordered, warpIndep);
            const unsigned tile = warpIndep ? outer : (outer * tilesPerCta + (warp / groupWarps));
            const bool validTile = tile < colTiles;
            const unsigned col0 = validTile ? (tile * 16u) : 0u;

            if (warpIndep && numParts > 1u)
            {
#pragma unroll
                for (unsigned g = 0u; g < 2u; ++g)
#pragma unroll
                    for (unsigned idx = 0u; idx < 10u; ++idx)
                        scratch.u.wi.tot[warp][g][idx][lane] = 0.0f;
            }

#pragma unroll 1
            for (unsigned p_base = 0u; p_base < numParts; p_base += groupWarps)
            {
                const unsigned bps = static_cast<unsigned>(p.serial.blocks_per_partition);
                const unsigned subWarp = warp % groupWarps;
                const unsigned part = p_base + subWarp;
                const unsigned blk_begin = (ordered ? part * bps : 0u);
                const unsigned blk_end = (!validTile || part >= numParts || blk_begin >= blocks)
                    ? blk_begin
                    : (ordered ? min(blk_begin + bps, blocks) : blocks);

                float sum0[4] = {};
#pragma unroll
                for (unsigned slot = 0u; slot < 4u; ++slot)
                    if (slot == 0u || passes > 1u)
#pragma unroll
                        for (unsigned i = 0u; i < 4u; ++i)
                            scratch.extra[warp][slot][i][lane] = 0.0f;
                if (blk_begin < blk_end)
                {
                    issueW16(col0, blk_begin, 0u);
                    std::uint16_t wsCur = ldWs16(col0, blk_begin);
#pragma unroll 1
                    for (unsigned b = blk_begin; b < blk_end; ++b)
                    {
                        const unsigned stage = (b - blk_begin) & 1u;
                        const std::uint16_t curWs = wsCur;
                        if (b + 1u < blk_end)
                        {
                            issueW16(col0, b + 1u, stage ^ 1u);
                            asm volatile("cp.async.wait_group 1;" ::: "memory");
                            wsCur = ldWs16(col0, b + 1u);
                        }
                        else
                        {
                            asm volatile("cp.async.wait_group 0;" ::: "memory");
                        }
                        __syncwarp();
                        stepBlock16(b, stage, curWs, sum0);
                        __syncwarp();
                    }
                }
                getLoopCfg(numParts, groupWarps, tilesPerCta, ordered, warpIndep);

                if (warpIndep)
                {
                    if (numParts > 1u)
                    {
                        if (blk_begin < blocks)
                        {
#pragma unroll
                            for (unsigned i = 0u; i < 4u; ++i)
                            {
                                scratch.u.wi.tot[warp][0][i][lane] = __fadd_rn(scratch.u.wi.tot[warp][0][i][lane], __fmul_rn(1.0f, sum0[i]));
                                scratch.u.wi.tot[warp][1][i][lane] = __fadd_rn(scratch.u.wi.tot[warp][1][i][lane], __fmul_rn(1.0f, scratch.extra[warp][0][i][lane]));
                            }
                            if (passes > 1u)
                            {
#pragma unroll
                                for (unsigned g = 0u; g < 2u; ++g)
#pragma unroll
                                    for (unsigned i = 0u; i < 4u; ++i)
                                        scratch.u.wi.tot[warp][g][4u + i][lane] = __fadd_rn(scratch.u.wi.tot[warp][g][4u + i][lane], __fmul_rn(1.0f, scratch.extra[warp][1u + g][i][lane]));
                            }
                            if (passes > 2u)
                            {
#pragma unroll
                                for (unsigned g = 0u; g < 2u; ++g)
#pragma unroll
                                    for (unsigned i = 0u; i < 2u; ++i)
                                        scratch.u.wi.tot[warp][g][8u + i][lane] = __fadd_rn(scratch.u.wi.tot[warp][g][8u + i][lane], __fmul_rn(1.0f, scratch.extra[warp][3][g * 2u + i][lane]));
                            }
                        }
                    }
                    else
                    {
                        const auto fin = [&](float v) { return ordered ? __fadd_rn(0.0f, __fmul_rn(1.0f, v)) : v; };
                        auto storePair = [&](unsigned r, float v00, float v01, float v10, float v11) __attribute__((always_inline)) {
                            if (r < rows)
                            {
                                const std::size_t out_r = std::size_t(r) * n + col0;
                                p.output[out_r + c_lo] = fin(v00);
                                p.output[out_r + c_hi] = fin(v01);
                                p.output[out_r + 8u + c_lo] = fin(v10);
                                p.output[out_r + 8u + c_hi] = fin(v11);
                            }
                        };
                        storePair(lane_row, sum0[0], sum0[1], scratch.extra[warp][0][0][lane], scratch.extra[warp][0][1][lane]);
                        storePair(lane_row + 8u, sum0[2], sum0[3], scratch.extra[warp][0][2][lane], scratch.extra[warp][0][3][lane]);
                        if (passes > 1u)
                        {
                            storePair(16u + lane_row, scratch.extra[warp][1][0][lane], scratch.extra[warp][1][1][lane],
                                scratch.extra[warp][2][0][lane], scratch.extra[warp][2][1][lane]);
                            storePair(24u + lane_row, scratch.extra[warp][1][2][lane], scratch.extra[warp][1][3][lane],
                                scratch.extra[warp][2][2][lane], scratch.extra[warp][2][3][lane]);
                        }
                        if (passes > 2u)
                            storePair(32u + lane_row, scratch.extra[warp][3][0][lane], scratch.extra[warp][3][1][lane],
                                scratch.extra[warp][3][2][lane], scratch.extra[warp][3][3][lane]);
                    }
                }
                else
                {
                    // Ensure all warps finish reading cta.wp.w before repurposing the union as cta.wp.partials!
                    __syncthreads();
                    if (validTile)
                    {
                        auto putPart = [&](unsigned r, float v00, float v01, float v10, float v11) __attribute__((always_inline)) {
                            if (r < rows)
                            {
                                scratch.u.cta.wp.partials[r][warp][c_lo] = v00;
                                scratch.u.cta.wp.partials[r][warp][c_hi] = v01;
                                scratch.u.cta.wp.partials[r][warp][8u + c_lo] = v10;
                                scratch.u.cta.wp.partials[r][warp][8u + c_hi] = v11;
                            }
                        };
                        putPart(lane_row, sum0[0], sum0[1], scratch.extra[warp][0][0][lane], scratch.extra[warp][0][1][lane]);
                        putPart(lane_row + 8u, sum0[2], sum0[3], scratch.extra[warp][0][2][lane], scratch.extra[warp][0][3][lane]);
                        if (passes > 1u)
                        {
                            putPart(16u + lane_row, scratch.extra[warp][1][0][lane], scratch.extra[warp][1][1][lane],
                                scratch.extra[warp][2][0][lane], scratch.extra[warp][2][1][lane]);
                            putPart(24u + lane_row, scratch.extra[warp][1][2][lane], scratch.extra[warp][1][3][lane],
                                scratch.extra[warp][2][2][lane], scratch.extra[warp][2][3][lane]);
                        }
                        if (passes > 2u)
                            putPart(32u + lane_row, scratch.extra[warp][3][0][lane], scratch.extra[warp][3][1][lane],
                                scratch.extra[warp][3][2][lane], scratch.extra[warp][3][3][lane]);
                    }
                    __syncthreads();
                    if (validTile)
                    {
                        const bool isLast = (p_base + groupWarps >= numParts);
                        const unsigned count = min(numParts - p_base, groupWarps);
                        const unsigned groupThreads = groupWarps * 32u;
                        const unsigned warpBase = (warp / groupWarps) * groupWarps;
                        for (unsigned idx = subWarp * 32u + lane; idx < rows * 16u; idx += groupThreads)
                        {
                            const unsigned r = idx >> 4u;
                            const unsigned c = idx & 15u;
                            float acc = (p_base == 0u) ? 0.0f : scratch.u.cta.tot[r][c];
#pragma unroll 1
                            for (unsigned dp = 0u; dp < count; ++dp)
                            {
                                if ((p_base + dp) * bps >= blocks) break;
                                acc = __fadd_rn(acc, __fmul_rn(1.0f, scratch.u.cta.wp.partials[r][warpBase + dp][c]));
                            }
                            if (isLast) p.output[std::size_t(r) * n + col0 + c] = acc;
                            else scratch.u.cta.tot[r][c] = acc;
                        }
                    }
                    __syncthreads();
                }
            }

            if (warpIndep && numParts > 1u)
            {
                auto emitWarpTot = [&](unsigned r, unsigned baseIdx) __attribute__((always_inline)) {
                    if (r < rows)
                    {
                        const std::size_t out_r = std::size_t(r) * n + col0;
                        p.output[out_r + c_lo] = scratch.u.wi.tot[warp][0][baseIdx][lane];
                        p.output[out_r + c_hi] = scratch.u.wi.tot[warp][0][baseIdx + 1u][lane];
                        p.output[out_r + 8u + c_lo] = scratch.u.wi.tot[warp][1][baseIdx][lane];
                        p.output[out_r + 8u + c_hi] = scratch.u.wi.tot[warp][1][baseIdx + 1u][lane];
                    }
                };
                emitWarpTot(lane_row, 0u);
                emitWarpTot(lane_row + 8u, 2u);
                if (passes > 1u)
                {
                    emitWarpTot(16u + lane_row, 4u);
                    emitWarpTot(24u + lane_row, 6u);
                }
                if (passes > 2u)
                    emitWarpTot(32u + lane_row, 8u);
            }
        }
#else
        (void)p; (void)codes; (void)scales; (void)rows; (void)taskOffset; (void)scratch;
        __trap();
#endif
    }

    // =========================================================================
    // Phase 2: Block Attention (exact 3-term BF16 split Q/P, noncausal ring + 5 block KV)
    // =========================================================================
    __device__ __forceinline__ void phase2BlockAttention(const MegaArgs &a, const DeviceMegaLayer &L,
        const MegaHeader &hdr, unsigned R, bool trimmed, MegaAttnScratch &sc)
    {
        constexpr int kHeadTile = MegaAttnScratch::kHeadTile;
        constexpr int kKeyTile = MegaAttnScratch::kKeyTile;
        constexpr int kSliceDims = MegaAttnScratch::kSliceDims;
        constexpr int kSteps = MegaAttnScratch::kSteps;
        constexpr int kGroups = static_cast<int>(kHeads) / kHeadTile; // 4
        constexpr int kKvRopeOff = static_cast<int>(kNopeDim);        // 448
        constexpr int kKvScaleOff = static_cast<int>(kNopeDim + 2u * kRopeDim); // 576
        constexpr std::size_t kKvEntryBytes = 584u;
        static_assert(PackedKVEntryFormat{512, 64}.ropeOffset() == kKvRopeOff);
        static_assert(PackedKVEntryFormat{512, 64}.scaleOffset() == kKvScaleOff);
        static_assert(PackedKVEntryFormat{512, 64}.entryBytes() == static_cast<int>(kKvEntryBytes));

        const unsigned totalTasks = R * static_cast<unsigned>(kGroups);
        const unsigned utid = threadIdx.x;
        unsigned warpU = utid >> 5u;
        asm volatile("" : "+r"(warpU)); // Keep &sc.keys[warp] local to phase2 instead of hoisting across the state machine.
        const int warp = static_cast<int>(warpU);
        const int lane = static_cast<int>(utid & 31u);
        const int g = lane >> 2, t = lane & 3;
        const int slice0 = warp * kSliceDims;
        const int si = static_cast<int>(utid >> 4u);
        const int sj = static_cast<int>(utid & 15u);
        const float attnScale = a.attnScale;

#pragma unroll 1
        for (unsigned task = blockIdx.x; task < totalTasks; task += gridDim.x)
        {
            const unsigned m = task / static_cast<unsigned>(kGroups);
            const int h0 = static_cast<int>(task % static_cast<unsigned>(kGroups)) * kHeadTile;
            const unsigned draftReq = trimmed ? hdr.owner[m] : (m / a.blockRows);
            const unsigned localR = trimmed ? hdr.localRow[m] : (m % a.blockRows);
            const int start = a.positions[draftReq * a.blockRows];
            const int rawCount = min(start, static_cast<int>(kWindow));
            const int total = rawCount + static_cast<int>(a.blockRows);
            const std::uint32_t seatId = a.seat ? a.seat[draftReq] : 0u;
            const std::uint8_t *seatRing = L.ring + std::size_t(seatId) * kWindow * kKvEntryBytes;
            const float *reqBlockKV = a.kv + std::size_t(draftReq * a.blockRows) * kHeadDim;
            const float *qRowBase = a.query + (std::size_t(m) * kHeads + h0) * kHeadDim;

            float mVal = L.attnSinks[h0 + si];
            float lVal = 1.0f;
            float oLo[4][4] = {};
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int i = 0; i < 4; ++i) sc.oHi[warp][nt][i][lane] = 0.0f;

#pragma unroll 1
            for (int k0 = 0; k0 < total; k0 += kKeyTile)
            {
                const int kt = k0 + (lane & (kKeyTile - 1));
                const bool valid = kt < total;
                __syncwarp();
                const int d = slice0 + 2 * lane;
#pragma unroll 1
                for (int jj = 0; jj < kKeyTile; ++jj)
                {
                    const int index = k0 + jj;
                    std::uint32_t pair = 0u;
                    if (index < total)
                    {
                        const bool pending = index >= rawCount;
                        if (pending)
                        {
                            const float2 kv2 = __ldg(reinterpret_cast<const float2 *>(reqBlockKV + std::size_t(index - rawCount) * kHeadDim + d));
                            pair = static_cast<std::uint32_t>(exactKeyBF16(kv2.x, true)) |
                                   (static_cast<std::uint32_t>(exactKeyBF16(kv2.y, true)) << 16u);
                        }
                        else
                        {
                            const std::uint8_t *entry = seatRing + std::size_t(index) * kKvEntryBytes;
                            if (d < static_cast<int>(kNopeDim))
                            {
                                const float scE = qat::exp2i(static_cast<int>(__ldg(entry + kKvScaleOff + warp)) - 127);
                                const std::uint16_t raw2 = __ldg(reinterpret_cast<const std::uint16_t *>(entry + d));
                                const float x = qat::mulRn(qat::decodeE4M3(static_cast<std::uint8_t>(raw2 & 0xFFu)), scE);
                                const float y = qat::mulRn(qat::decodeE4M3(static_cast<std::uint8_t>(raw2 >> 8u)), scE);
                                pair = static_cast<std::uint32_t>(exactKeyBF16(x, false)) |
                                       (static_cast<std::uint32_t>(exactKeyBF16(y, false)) << 16u);
                            }
                            else
                            {
                                const int rOff = kKvRopeOff + 2 * (d - static_cast<int>(kNopeDim));
                                pair = __ldg(reinterpret_cast<const std::uint32_t *>(entry + rOff));
                            }
                        }
                    }
                    reinterpret_cast<std::uint32_t *>(sc.keys[warp][jj])[lane] = pair;
                }
                __syncwarp();

                float s[2][4] = {};
#pragma unroll 1
                for (int ks = 0; ks < kSteps; ++ks)
                {
                    std::uint32_t qStep[3][4];
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                    {
                        const int hOff = g + 8 * (i & 1);
                        const int d = slice0 + ks * 16 + 2 * t + 8 * (i >> 1);
                        const float2 qv = __ldg(reinterpret_cast<const float2 *>(qRowBase + std::size_t(hOff) * kHeadDim + d));
                        std::uint32_t terms[3];
                        splitBF16(qv.x, qv.y, terms);
                        qStep[0][i] = terms[0]; qStep[1][i] = terms[1]; qStep[2][i] = terms[2];
                    }
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt)
                    {
                        const auto *row = reinterpret_cast<const std::uint32_t *>(sc.keys[warp][nt * 8 + g]);
                        const std::uint32_t b0 = row[ks * 8 + t], b1 = row[ks * 8 + 4 + t];
#pragma unroll
                        for (int k = 0; k < 3; ++k) mmaBF16(s[nt], qStep[k], b0, b1);
                    }
                }
#pragma unroll
                for (int nt = 0; nt < 2; ++nt)
                {
                    *reinterpret_cast<float2 *>(&sc.partial[warp][g][nt * 8 + 2 * t]) = make_float2(s[nt][0], s[nt][1]);
                    *reinterpret_cast<float2 *>(&sc.partial[warp][g + 8][nt * 8 + 2 * t]) = make_float2(s[nt][2], s[nt][3]);
                }
                __syncthreads();

                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) sum += sc.partial[w][si][sj];
                const float logit = sum * attnScale;
                float tileMax = valid ? logit : -FLT_MAX;
#pragma unroll
                for (int stride = kKeyTile / 2; stride > 0; stride >>= 1)
                    tileMax = fmaxf(tileMax, __shfl_xor_sync(0xffffffffu, tileMax, stride));
                const float mNew = fmaxf(mVal, tileMax);
                const float p = valid ? expf(logit - mNew) : 0.0f;
                float rowSum = p;
#pragma unroll
                for (int stride = kKeyTile / 2; stride > 0; stride >>= 1)
                    rowSum += __shfl_xor_sync(0xffffffffu, rowSum, stride);
                const float correction = expf(mVal - mNew);
                lVal = lVal * correction + rowSum;
                mVal = mNew;
                sc.probs[si][sj] = p;
                if (sj == 0) sc.rowScale[si] = correction;
                __syncthreads();

                const float c0 = sc.rowScale[g], c1 = sc.rowScale[g + 8];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
                {
                    oLo[nt][0] *= c0; oLo[nt][1] *= c0;
                    oLo[nt][2] *= c1; oLo[nt][3] *= c1;
                }
                std::uint32_t pf[3][4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    const int h = g + 8 * (i & 1), key = 2 * t + 8 * (i >> 1);
                    const float2 pv = *reinterpret_cast<const float2 *>(&sc.probs[h][key]);
                    std::uint32_t terms[3];
                    splitBF16(pv.x, pv.y, terms);
                    pf[0][i] = terms[0]; pf[1][i] = terms[1]; pf[2][i] = terms[2];
                }
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
                {
                    const int c = nt * 8 + g;
                    const std::uint32_t b0 = static_cast<std::uint32_t>(sc.keys[warp][2 * t][c]) |
                                             (static_cast<std::uint32_t>(sc.keys[warp][2 * t + 1][c]) << 16u);
                    const std::uint32_t b1 = static_cast<std::uint32_t>(sc.keys[warp][2 * t + 8][c]) |
                                             (static_cast<std::uint32_t>(sc.keys[warp][2 * t + 9][c]) << 16u);
#pragma unroll
                    for (int k = 0; k < 3; ++k) mmaBF16(oLo[nt], pf[k], b0, b1);
                }
#pragma unroll 1
                for (int hi = 0; hi < 4; ++hi)
                {
                    float acc[4] = {
                        sc.oHi[warp][hi][0][lane] * c0, sc.oHi[warp][hi][1][lane] * c0,
                        sc.oHi[warp][hi][2][lane] * c1, sc.oHi[warp][hi][3][lane] * c1};
                    const int c = (hi + 4) * 8 + g;
                    const std::uint32_t b0 = static_cast<std::uint32_t>(sc.keys[warp][2 * t][c]) |
                                             (static_cast<std::uint32_t>(sc.keys[warp][2 * t + 1][c]) << 16u);
                    const std::uint32_t b1 = static_cast<std::uint32_t>(sc.keys[warp][2 * t + 8][c]) |
                                             (static_cast<std::uint32_t>(sc.keys[warp][2 * t + 9][c]) << 16u);
#pragma unroll
                    for (int k = 0; k < 3; ++k) mmaBF16(acc, pf[k], b0, b1);
#pragma unroll
                    for (int i = 0; i < 4; ++i) sc.oHi[warp][hi][i][lane] = acc[i];
                }
            }

            // sc.keys (18,432 B) is dead after the k0 loop: stage oLo (16,384 B) into it for a single rolled epilogue!
            __syncthreads();
            if (sj == 0) sc.rowScale[si] = lVal;
            auto *oLoMem = reinterpret_cast<float (*)[4][4][32]>(sc.keys);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int i = 0; i < 4; ++i) oLoMem[warp][nt][i][lane] = oLo[nt][i];
            __syncthreads();

            const float denom0 = sc.rowScale[g];
            const float denom1 = sc.rowScale[g + 8];
            const int pos = start + static_cast<int>(localR);
            const MegaArgs *pa = parkedArgs(hdr);
            float *out0 = pa->attn + (std::size_t(m) * kHeads + (h0 + g)) * kHeadDim;
            float *out1 = pa->attn + (std::size_t(m) * kHeads + (h0 + g + 8)) * kHeadDim;
            const auto &rope = pa->rope;
#pragma unroll 1
            for (int nt = 0; nt < 8; ++nt)
            {
                const float v0 = nt < 4 ? oLoMem[warp][nt][0][lane] : sc.oHi[warp][nt - 4][0][lane];
                const float v1 = nt < 4 ? oLoMem[warp][nt][1][lane] : sc.oHi[warp][nt - 4][1][lane];
                const float v2 = nt < 4 ? oLoMem[warp][nt][2][lane] : sc.oHi[warp][nt - 4][2][lane];
                const float v3 = nt < 4 ? oLoMem[warp][nt][3][lane] : sc.oHi[warp][nt - 4][3][lane];
                const int d = slice0 + nt * 8 + 2 * t;
                float x0 = v0 / denom0, x1 = v1 / denom0;
                float z0 = v2 / denom1, z1 = v3 / denom1;
                if (d >= static_cast<int>(kNopeDim))
                {
                    const float angle = static_cast<float>(pos) * math::ropeFrequency(rope, (d - static_cast<int>(kNopeDim)) / 2);
                    float sVal, cVal;
                    __sincosf(angle, &sVal, &cVal);
                    const float sNeg = -sVal;
                    const float nx0 = x0 * cVal - x1 * sNeg, nx1 = x0 * sNeg + x1 * cVal;
                    const float nz0 = z0 * cVal - z1 * sNeg, nz1 = z0 * sNeg + z1 * cVal;
                    x0 = nx0; x1 = nx1; z0 = nz0; z1 = nz1;
                }
                *reinterpret_cast<float2 *>(out0 + d) = make_float2(x0, x1);
                *reinterpret_cast<float2 *>(out1 + d) = make_float2(z0, z1);
            }
            __syncthreads();
        }
        gridSync();
    }

    // =========================================================================
    // Phase 3: 16-row Q8_0 OutA, 8-row IMMA / c==1 DP4A MXFP4 MoE
    // =========================================================================

    /** @brief Single-pass Tensor-Core m16n8k32.s8 Q8_0 OutA (3-stage 544B cp.async.cg, 8 barriers/tile, 0 extraSum SMEM!). */
    __device__ __forceinline__ void publishMegaOutAQ8(const void *weight, const std::int8_t *attnCodes,
        const float *attnScales, float *output, unsigned rows, MegaOutAScratch &sc)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        constexpr unsigned kGroupBlocks = 128u; // 4096 / 32
        constexpr std::size_t kWRowStrideBytes = kGroupBlocks * math::kQ8BlockBytes; // 4352 B = 8 * 544 B (16B aligned!)
        constexpr unsigned kTiles = kOutWidth / 8u; // 1024 tiles (128 per group x 8 groups)
        const unsigned tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
        const unsigned lane_row = lane >> 2u, kword = lane & 3u;
        const unsigned c_lo = kword * 2u, c_hi = c_lo + 1u;
        const unsigned passes = (rows + 15u) / 16u; // 1..3
        const auto *act_w = reinterpret_cast<const std::uint32_t *>(attnCodes);
        const std::size_t k_row_words = std::size_t(kOutGroups * kGroupBlocks) * 8u;
        const std::size_t k_row_blocks = std::size_t(kOutGroups * kGroupBlocks);

#pragma unroll 1
        for (unsigned tile = blockIdx.x; tile < kTiles; tile += gridDim.x)
        {
            const unsigned col0 = tile * 8u;
            const unsigned grp = tile >> 7u;
            const std::uint8_t *wRow = static_cast<const std::uint8_t *>(weight) + std::size_t(col0 + warp) * kWRowStrideBytes;
            const std::size_t grpWordOff = std::size_t(grp) * (kGroupBlocks * 8u);
            const std::size_t grpBlkOff = std::size_t(grp) * kGroupBlocks;

            float sum[3][4] = {};

            auto issueStage = [&](unsigned sIdx, unsigned buf) __attribute__((always_inline)) {
                const std::uint8_t *src = wRow + std::size_t(sIdx) * 544u;
                std::uint32_t *dst = sc.w[buf][warp];
                const std::uint32_t smem0 = static_cast<std::uint32_t>(__cvta_generic_to_shared(dst + lane * 4u));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem0), "l"(src + std::size_t(lane) * 16u) : "memory");
                if (lane < 2u)
                {
                    const std::uint32_t smem1 = static_cast<std::uint32_t>(__cvta_generic_to_shared(dst + (32u + lane) * 4u));
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem1), "l"(src + std::size_t(32u + lane) * 16u) : "memory");
                }
                asm volatile("cp.async.commit_group;" ::: "memory");
            };

            // 3-stage pipeline: 2 full 544B stages (1088 B/warp -> 17.4 KB/SM) in flight!
            issueStage(0u, 0u);
            issueStage(1u, 1u);
            unsigned curBuf = 0u, nxt2Buf = 2u;

#pragma unroll 1
            for (unsigned step = 0u; step < 8u; ++step)
            {
                if (step + 2u < 8u)
                {
                    issueStage(step + 2u, nxt2Buf);
                    asm volatile("cp.async.wait_group 2;" ::: "memory");
                }
                else if (step + 1u < 8u)
                    asm volatile("cp.async.wait_group 1;" ::: "memory");
                else
                    asm volatile("cp.async.wait_group 0;" ::: "memory");
                __syncthreads();

                // Warp w computes 2 consecutive K32 blocks (sub=0,1) in strict ascending order!
#pragma unroll
                for (unsigned sub = 0u; sub < 2u; ++sub)
                {
                    const unsigned localBlk = warp * 2u + sub;
                    const unsigned blk = step * 16u + localBlk;
                    const float my_ws = (lane < 8u)
                        ? __half2float(__ushort_as_half(*reinterpret_cast<const std::uint16_t *>(
                            reinterpret_cast<const std::uint8_t *>(sc.w[curBuf][lane]) + localBlk * math::kQ8BlockBytes)))
                        : 0.0f;
                    const float ws0 = __shfl_sync(0xffffffffu, my_ws, static_cast<int>(c_lo));
                    const float ws1 = __shfl_sync(0xffffffffu, my_ws, static_cast<int>(c_hi));
                    const auto *blk16 = reinterpret_cast<const std::uint16_t *>(
                        reinterpret_cast<const std::uint8_t *>(sc.w[curBuf][lane_row]) + localBlk * math::kQ8BlockBytes);
                    const std::uint32_t b0 = static_cast<std::uint32_t>(blk16[1u + kword * 2u]) |
                                             (static_cast<std::uint32_t>(blk16[2u + kword * 2u]) << 16u);
                    const std::uint32_t b1 = static_cast<std::uint32_t>(blk16[9u + kword * 2u]) |
                                             (static_cast<std::uint32_t>(blk16[10u + kword * 2u]) << 16u);
                    const std::size_t a_off = grpWordOff + std::size_t(blk) * 8u + kword;
                    const std::size_t s_off = grpBlkOff + blk;

                    auto runPass = [&](auto passTag) __attribute__((always_inline)) {
                        constexpr unsigned kPass = passTag.value;
                        constexpr unsigned firstRow = kPass * 16u;
                        const unsigned live = min(rows - firstRow, 16u);
                        const bool has_hi = live > 8u;
                        const unsigned r0 = firstRow + (lane_row < live ? lane_row : (live - 1u));
                        const unsigned r1 = has_hi ? (firstRow + ((lane_row + 8u) < live ? (lane_row + 8u) : (live - 1u))) : r0;
                        const std::uint32_t a0 = __ldg(act_w + std::size_t(r0) * k_row_words + a_off);
                        const std::uint32_t a1 = has_hi ? __ldg(act_w + std::size_t(r1) * k_row_words + a_off) : 0u;
                        const std::uint32_t a2 = __ldg(act_w + std::size_t(r0) * k_row_words + a_off + 4u);
                        const std::uint32_t a3 = has_hi ? __ldg(act_w + std::size_t(r1) * k_row_words + a_off + 4u) : 0u;
                        int32_t dot[4] = {0, 0, 0, 0};
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                            : "+r"(dot[0]), "+r"(dot[1]), "+r"(dot[2]), "+r"(dot[3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                        const float sc0 = __ldg(attnScales + std::size_t(r0) * k_row_blocks + s_off);
                        sum[kPass][0] = __fadd_rn(sum[kPass][0], device_native_quantised_contract::singleScaleBlock(dot[0], ws0, sc0));
                        sum[kPass][1] = __fadd_rn(sum[kPass][1], device_native_quantised_contract::singleScaleBlock(dot[1], ws1, sc0));
                        if (has_hi)
                        {
                            const float sc1 = __ldg(attnScales + std::size_t(r1) * k_row_blocks + s_off);
                            sum[kPass][2] = __fadd_rn(sum[kPass][2], device_native_quantised_contract::singleScaleBlock(dot[2], ws0, sc1));
                            sum[kPass][3] = __fadd_rn(sum[kPass][3], device_native_quantised_contract::singleScaleBlock(dot[3], ws1, sc1));
                        }
                    };
                    runPass(std::integral_constant<unsigned, 0u>{});
                    if (passes > 1u) runPass(std::integral_constant<unsigned, 1u>{});
                    if (passes > 2u) runPass(std::integral_constant<unsigned, 2u>{});
                }
                curBuf = (curBuf == 2u) ? 0u : (curBuf + 1u);
                nxt2Buf = (nxt2Buf == 2u) ? 0u : (nxt2Buf + 1u);
                __syncthreads();
            }

            // Deterministic ascending 8-warp reduction into output[r, col0..col0+7].
#pragma unroll
            for (unsigned pass = 0u; pass < 3u; ++pass)
            {
                if (pass >= passes) break;
                const unsigned r0 = pass * 16u + lane_row, r1 = r0 + 8u;
                if (r0 < rows) { sc.partials[r0][warp][c_lo] = sum[pass][0]; sc.partials[r0][warp][c_hi] = sum[pass][1]; }
                if (r1 < rows) { sc.partials[r1][warp][c_lo] = sum[pass][2]; sc.partials[r1][warp][c_hi] = sum[pass][3]; }
            }
            __syncthreads();
            for (unsigned idx = tid; idx < rows * 8u; idx += kThreads)
            {
                const unsigned r = idx >> 3u, c = idx & 7u;
                float acc = 0.0f;
#pragma unroll
                for (unsigned w = 0u; w < kWarps; ++w) acc = __fadd_rn(acc, sc.partials[r][w][c]);
                output[std::size_t(r) * kOutWidth + col0 + c] = acc;
            }
            __syncthreads();
        }
        gridSync();
#else
        (void)weight; (void)attnCodes; (void)attnScales; (void)output; (void)rows; (void)sc;
        __trap();
#endif
    }

    /** @brief Continuous 2x-MLP DP4A c==1 32-col MXFP4 Gate+Up+SwiGLU (zero cold stalls, 0-ULP). */
    __device__ __forceinline__ void megaMXFP4GateUp1(const DeviceNativeQuantisedMatrixDesc &gateDesc,
        const DeviceNativeQuantisedMatrixDesc &upDesc, const std::int8_t *hiddenCodes, const float *hiddenScales,
        unsigned firstCol, float operandLimit, unsigned r0, unsigned g0,
        std::int8_t *swigluCodes, float *swigluScales, MegaMXFP4Scratch &sc)
    {
        const unsigned warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
        const unsigned col = firstCol + lane;
        const auto *gPay = reinterpret_cast<const int4 *>(gateDesc.payload);
        const auto *uPay = reinterpret_cast<const int4 *>(upDesc.payload);
        const auto *gExp = static_cast<const std::uint8_t *>(gateDesc.scales);
        const auto *uExp = static_cast<const std::uint8_t *>(upDesc.scales);
        const auto *rowCodes = hiddenCodes + std::size_t(r0) * kHidden;
        const auto *rowScales = hiddenScales + std::size_t(r0) * (kHidden / 32u);
        const auto stepOff = [&](unsigned s) -> std::size_t {
            return std::size_t((warp + (s >> 3u) * 8u) * 8u + (s & 7u)) * kExpertWidth + col;
        };
        std::size_t off0 = stepOff(0u), off1 = stepOff(1u);
        int4 pG0 = ldCsInt4(gPay + off0), pU0 = ldCsInt4(uPay + off0);
        unsigned eG0 = __ldg(gExp + off0), eU0 = __ldg(uExp + off0);
        int4 pG1 = ldCsInt4(gPay + off1), pU1 = ldCsInt4(uPay + off1);
        unsigned eG1 = __ldg(gExp + off1), eU1 = __ldg(uExp + off1);
        float psG = 0.0f, psU = 0.0f;

        auto dot1 = [&](unsigned kBlk, const int4 &pk, unsigned expByte, float sa) __attribute__((always_inline)) -> float {
            const auto *ap = reinterpret_cast<const int4 *>(rowCodes + std::size_t(kBlk) * 32u);
            const int4 lo = __ldg(ap), hi = __ldg(ap + 1);
            unsigned w[8];
            ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<kMXFP4>(static_cast<unsigned>(pk.x), w[0], w[4]);
            ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<kMXFP4>(static_cast<unsigned>(pk.y), w[1], w[5]);
            ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<kMXFP4>(static_cast<unsigned>(pk.z), w[2], w[6]);
            ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<kMXFP4>(static_cast<unsigned>(pk.w), w[3], w[7]);
            int d = __dp4a(lo.x, static_cast<int>(w[0]), 0);
            d = __dp4a(lo.y, static_cast<int>(w[1]), d);
            d = __dp4a(lo.z, static_cast<int>(w[2]), d);
            d = __dp4a(lo.w, static_cast<int>(w[3]), d);
            d = __dp4a(hi.x, static_cast<int>(w[4]), d);
            d = __dp4a(hi.y, static_cast<int>(w[5]), d);
            d = __dp4a(hi.z, static_cast<int>(w[6]), d);
            d = __dp4a(hi.w, static_cast<int>(w[7]), d);
            return ::llaminar2::device_native_quantised_contract::singleScaleBlock(d, mxWeightScale(expByte), sa);
        };

#pragma unroll 1
        for (unsigned step = 0u; step < 16u; ++step)
        {
            const unsigned half = step >> 3u, h = step & 7u;
            const unsigned part = warp + half * 8u, kBlk = part * 8u + h;
            const float sa = __ldg(rowScales + kBlk);
            const std::size_t off2 = (step + 2u < 16u) ? stepOff(step + 2u) : 0u;
            int4 nG{}; unsigned neG = 0u;
            if (step + 2u < 16u) { nG = ldCsInt4(gPay + off2); neG = __ldg(gExp + off2); }
            psG = __fadd_rn(psG, dot1(kBlk, pG0, eG0, sa));
            pG0 = pG1; eG0 = eG1; pG1 = nG; eG1 = neG;
            int4 nU{}; unsigned neU = 0u;
            if (step + 2u < 16u) { nU = ldCsInt4(uPay + off2); neU = __ldg(uExp + off2); }
            psU = __fadd_rn(psU, dot1(kBlk, pU0, eU0, sa));
            pU0 = pU1; eU0 = eU1; pU1 = nU; eU1 = neU;
            if (h == 7u)
            {
                sc.gu1.part1[0][part][lane] = psG;
                sc.gu1.part1[1][part][lane] = psU;
                psG = 0.0f; psU = 0.0f;
            }
        }
        __syncthreads();
        if (warp == 0u)
        {
            float vG = 0.0f, vU = 0.0f;
#pragma unroll
            for (int p = 0; p < 16; ++p)
            {
                vG = moe_accumulate_rn(vG, sc.gu1.part1[0][p][lane]);
                vU = moe_accumulate_rn(vU, sc.gu1.part1[1][p][lane]);
            }
            const std::size_t outOff = std::size_t(g0) * kExpertWidth + firstCol;
            moe::publishExpertDecodeSwiGLUK32(vG, vU, swigluCodes + outOff, swigluScales + outOff / 32u, lane, operandLimit);
        }
        __syncthreads();
    }

    /** @brief Continuous 2-step-ahead Tensor-Core IMMA (m16n8k32.s8) 32-col MXFP4 Gate/Up for c=2..8 rows (0-ULP). */
    __device__ __forceinline__ void megaMXFP4GateUpImma8(const DeviceNativeQuantisedMatrixDesc &gateDesc,
        const DeviceNativeQuantisedMatrixDesc &upDesc, const std::int8_t *hiddenCodes, const float *hiddenScales,
        const int *groupedSlots, unsigned firstCol, float operandLimit, unsigned g0, unsigned c,
        std::int8_t *swigluCodes, float *swigluScales, MegaMXFP4Scratch &sc)
    {
        const unsigned utid = threadIdx.x;
        const unsigned warp = utid >> 5u, lane = utid & 31u;
        const unsigned g = lane >> 2u, j = lane & 3u, r0 = 2u * j, r1 = r0 + 1u;
        const unsigned rowG = g < c ? static_cast<unsigned>(groupedSlots[g0 + g]) / kTopK : 0u;
        const unsigned rowR0 = r0 < c ? static_cast<unsigned>(groupedSlots[g0 + r0]) / kTopK : 0u;
        const unsigned rowR1 = r1 < c ? static_cast<unsigned>(groupedSlots[g0 + r1]) / kTopK : 0u;
        const unsigned *actG = reinterpret_cast<const unsigned *>(hiddenCodes + std::size_t(rowG) * kHidden);
        const float *scR0 = hiddenScales + std::size_t(rowR0) * (kHidden / 32u);
        const float *scR1 = hiddenScales + std::size_t(rowR1) * (kHidden / 32u);

#pragma unroll 1
        for (int branch = 0; branch < 2; ++branch)
        {
            const DeviceNativeQuantisedMatrixDesc &desc = (branch == 0) ? gateDesc : upDesc;
            const auto *wpBase = reinterpret_cast<const unsigned *>(
                reinterpret_cast<const int4 *>(desc.payload) + std::size_t(warp * 8u) * kExpertWidth + firstCol);
            const auto *epBase = static_cast<const std::uint8_t *>(desc.scales) + std::size_t(warp * 8u) * kExpertWidth + firstCol;
            const auto stepOff = [](unsigned s) -> std::size_t {
                return std::size_t((s >> 3u) * 64u + (s & 7u)) * kExpertWidth;
            };
            unsigned w0L = ldCsU32(wpBase + g * 4u + j);
            unsigned w0H = ldCsU32(wpBase + (g + 8u) * 4u + j);
            unsigned w1L = ldCsU32(wpBase + (g + 16u) * 4u + j);
            unsigned w1H = ldCsU32(wpBase + (g + 24u) * 4u + j);
            unsigned e0 = __ldg(epBase + lane);
            const unsigned *wp1 = wpBase + std::size_t(kExpertWidth) * 4u;
            const std::uint8_t *ep1 = epBase + kExpertWidth;
            unsigned m0L = ldCsU32(wp1 + g * 4u + j);
            unsigned m0H = ldCsU32(wp1 + (g + 8u) * 4u + j);
            unsigned m1L = ldCsU32(wp1 + (g + 16u) * 4u + j);
            unsigned m1H = ldCsU32(wp1 + (g + 24u) * 4u + j);
            unsigned e1 = __ldg(ep1 + lane);
            float acc0[4] = {}, acc1[4] = {};
#pragma unroll 1
            for (unsigned step = 0u; step < 16u; ++step)
            {
                const unsigned half = step >> 3u, h = step & 7u;
                const unsigned part = warp + half * 8u, kBlk = part * 8u + h;
                unsigned n0L = 0u, n0H = 0u, n1L = 0u, n1H = 0u, e2 = 0u;
                if (step + 2u < 16u)
                {
                    const std::size_t off2 = stepOff(step + 2u);
                    const unsigned *wp2 = wpBase + off2 * 4u;
                    n0L = ldCsU32(wp2 + g * 4u + j);
                    n0H = ldCsU32(wp2 + (g + 8u) * 4u + j);
                    n1L = ldCsU32(wp2 + (g + 16u) * 4u + j);
                    n1H = ldCsU32(wp2 + (g + 24u) * 4u + j);
                    e2 = __ldg(epBase + off2 + lane);
                }
                const unsigned in0 = g < c ? __ldg(actG + kBlk * 8u + j) : 0u;
                const unsigned in1 = g < c ? __ldg(actG + kBlk * 8u + 4u + j) : 0u;
                const float s0 = r0 < c ? __ldg(scR0 + kBlk) : 0.0f;
                const float s1 = r1 < c ? __ldg(scR1 + kBlk) : 0.0f;
                const float ws = mxWeightScale(e0);
                unsigned a0, a1, a2, a3;
                int d[4];
                ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<kMXFP4>(w0L, a0, a2);
                ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<kMXFP4>(w0H, a1, a3);
                immaM16N8K32(d, a0, a1, a2, a3, in0, in1);
                {
                    const float ws0L = __shfl_sync(0xffffffffu, ws, g);
                    acc0[0] = foldMxBlock(acc0[0], d[0], s0, ws0L);
                    acc0[1] = foldMxBlock(acc0[1], d[1], s1, ws0L);
                    const float ws0H = __shfl_sync(0xffffffffu, ws, g + 8u);
                    acc0[2] = foldMxBlock(acc0[2], d[2], s0, ws0H);
                    acc0[3] = foldMxBlock(acc0[3], d[3], s1, ws0H);
                }
                ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<kMXFP4>(w1L, a0, a2);
                ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<kMXFP4>(w1H, a1, a3);
                immaM16N8K32(d, a0, a1, a2, a3, in0, in1);
                {
                    const float ws1L = __shfl_sync(0xffffffffu, ws, g + 16u);
                    acc1[0] = foldMxBlock(acc1[0], d[0], s0, ws1L);
                    acc1[1] = foldMxBlock(acc1[1], d[1], s1, ws1L);
                    const float ws1H = __shfl_sync(0xffffffffu, ws, g + 24u);
                    acc1[2] = foldMxBlock(acc1[2], d[2], s0, ws1H);
                    acc1[3] = foldMxBlock(acc1[3], d[3], s1, ws1H);
                }
                w0L = m0L; w0H = m0H; w1L = m1L; w1H = m1H; e0 = e1;
                m0L = n0L; m0H = n0H; m1L = n1L; m1H = n1H; e1 = e2;
                if (h == 7u)
                {
                    if (r0 < c)
                    {
                        sc.gu.part[r0][part][g] = acc0[0];
                        sc.gu.part[r0][part][g + 8u] = acc0[2];
                        sc.gu.part[r0][part][g + 16u] = acc1[0];
                        sc.gu.part[r0][part][g + 24u] = acc1[2];
                    }
                    if (r1 < c)
                    {
                        sc.gu.part[r1][part][g] = acc0[1];
                        sc.gu.part[r1][part][g + 8u] = acc0[3];
                        sc.gu.part[r1][part][g + 16u] = acc1[1];
                        sc.gu.part[r1][part][g + 24u] = acc1[3];
                    }
                    acc0[0] = acc0[1] = acc0[2] = acc0[3] = 0.0f;
                    acc1[0] = acc1[1] = acc1[2] = acc1[3] = 0.0f;
                }
            }
            __syncthreads();
            if (branch == 0)
            {
                if (warp < c)
                {
                    float v = 0.0f;
#pragma unroll
                    for (unsigned p = 0u; p < 16u; ++p) v = moe_accumulate_rn(v, sc.gu.part[warp][p][lane]);
                    sc.gu.gate[warp][lane] = v;
                }
                __syncthreads();
            }
        }
        if (warp < c)
        {
            float vU = 0.0f;
#pragma unroll
            for (unsigned p = 0u; p < 16u; ++p) vU = moe_accumulate_rn(vU, sc.gu.part[warp][p][lane]);
            const std::size_t outOff = std::size_t(g0 + warp) * kExpertWidth + firstCol;
            moe::publishExpertDecodeSwiGLUK32(sc.gu.gate[warp][lane], vU,
                swigluCodes + outOff, swigluScales + outOff / 32u, lane, operandLimit);
        }
        __syncthreads();
    }

    /** @brief Continuous 2-step-ahead 128-col MXFP4 Down (DP4A c==1, Tensor-Core IMMA c=2..8; K=2048 = 16 parts x 4 K32). */
    __device__ __forceinline__ void megaMXFP4Down128(const DeviceNativeQuantisedMatrixDesc &downDesc,
        const std::int8_t *swigluCodes, const float *swigluScales, const float *weights, float *output,
        unsigned firstCol128, unsigned g0, unsigned c, MegaMXFP4Scratch &sc)
    {
        const unsigned tid = threadIdx.x;
        const auto *dPay = reinterpret_cast<const int4 *>(downDesc.payload);
        const auto *dExp = static_cast<const std::uint8_t *>(downDesc.scales);
        if (c == 1u)
        {
            const unsigned half = tid >> 7u, colOff = tid & 127u, col = firstCol128 + colOff;
            const unsigned part0 = half * 8u;
            const auto *rowCodes = swigluCodes + std::size_t(g0) * kExpertWidth;
            const auto *rowScales = swigluScales + std::size_t(g0) * (kExpertWidth / 32u);
            std::size_t off = std::size_t(part0 * 4u) * kHidden + col;
            int4 p0 = ldCsInt4(dPay + off);
            unsigned e0 = __ldg(dExp + off);
            int4 p1 = ldCsInt4(dPay + off + kHidden);
            unsigned e1 = __ldg(dExp + off + kHidden);
            auto dot1 = [&](unsigned kBlk, const int4 &pk, unsigned expByte) __attribute__((always_inline)) -> float {
                const auto *ap = reinterpret_cast<const int4 *>(rowCodes + std::size_t(kBlk) * 32u);
                const int4 lo = __ldg(ap), hi = __ldg(ap + 1);
                const float sa = __ldg(rowScales + kBlk);
                unsigned w[8];
                ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<kMXFP4>(static_cast<unsigned>(pk.x), w[0], w[4]);
                ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<kMXFP4>(static_cast<unsigned>(pk.y), w[1], w[5]);
                ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<kMXFP4>(static_cast<unsigned>(pk.z), w[2], w[6]);
                ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<kMXFP4>(static_cast<unsigned>(pk.w), w[3], w[7]);
                int d = __dp4a(lo.x, static_cast<int>(w[0]), 0);
                d = __dp4a(lo.y, static_cast<int>(w[1]), d);
                d = __dp4a(lo.z, static_cast<int>(w[2]), d);
                d = __dp4a(lo.w, static_cast<int>(w[3]), d);
                d = __dp4a(hi.x, static_cast<int>(w[4]), d);
                d = __dp4a(hi.y, static_cast<int>(w[5]), d);
                d = __dp4a(hi.z, static_cast<int>(w[6]), d);
                d = __dp4a(hi.w, static_cast<int>(w[7]), d);
                return ::llaminar2::device_native_quantised_contract::singleScaleBlock(d, mxWeightScale(expByte), sa);
            };
#pragma unroll 1
            for (unsigned q = 0u; q < 8u; ++q)
            {
                const unsigned part = part0 + q;
                float acc = 0.0f;
#pragma unroll
                for (unsigned h = 0u; h < 4u; ++h)
                {
                    const unsigned kBlk = part * 4u + h;
                    const bool even = (h & 1u) == 0u;
                    const int4 curP = even ? p0 : p1;
                    const unsigned curE = even ? e0 : e1;
                    if (q * 4u + h + 2u < 32u)
                    {
                        const std::size_t nOff = off + std::size_t(h + 2u) * kHidden;
                        if (even) { p0 = ldCsInt4(dPay + nOff); e0 = __ldg(dExp + nOff); }
                        else { p1 = ldCsInt4(dPay + nOff); e1 = __ldg(dExp + nOff); }
                    }
                    acc = __fadd_rn(acc, dot1(kBlk, curP, curE));
                }
                off += 4u * kHidden;
                sc.dn1.part1[part][colOff] = acc;
            }
            __syncthreads();
            if (tid < 128u)
            {
                float val = 0.0f;
#pragma unroll
                for (unsigned p = 0u; p < 16u; ++p) val = moe_accumulate_rn(val, sc.dn1.part1[p][tid]);
                output[std::size_t(g0) * kHidden + firstCol128 + tid] = moe_weight_route_rn(weights[g0], val);
            }
            __syncthreads();
            return;
        }

        // c = 2..8: 8 warps x 16 cols/warp, zero SMEM, zero CTA barriers, 2-step-ahead streaming HBM3!
        const unsigned warp = tid >> 5u, lane = tid & 31u;
        const unsigned g = lane >> 2u, j = lane & 3u, r0 = 2u * j, r1 = r0 + 1u;
        const unsigned colBase = firstCol128 + warp * 16u;
        const unsigned *actG = reinterpret_cast<const unsigned *>(swigluCodes + std::size_t(g < c ? (g0 + g) : g0) * kExpertWidth);
        const float *scR0 = swigluScales + std::size_t(r0 < c ? (g0 + r0) : g0) * (kExpertWidth / 32u);
        const float *scR1 = swigluScales + std::size_t(r1 < c ? (g0 + r1) : g0) * (kExpertWidth / 32u);
        const unsigned *wpBase = reinterpret_cast<const unsigned *>(dPay + colBase);
        const std::uint8_t *epBase = dExp + colBase;

        unsigned wL0 = ldCsU32(wpBase + g * 4u + j);
        unsigned wH0 = ldCsU32(wpBase + (g + 8u) * 4u + j);
        unsigned e0 = lane < 16u ? __ldg(epBase + lane) : 0u;
        const unsigned *wp1 = wpBase + std::size_t(kHidden) * 4u;
        unsigned wL1 = ldCsU32(wp1 + g * 4u + j);
        unsigned wH1 = ldCsU32(wp1 + (g + 8u) * 4u + j);
        unsigned e1 = lane < 16u ? __ldg(epBase + kHidden + lane) : 0u;

        float acc[4] = {}, tp[4] = {};
#pragma unroll 1
        for (unsigned kBlk = 0u; kBlk < 64u; ++kBlk)
        {
            unsigned nL = 0u, nH = 0u, nE = 0u;
            if (kBlk + 2u < 64u)
            {
                const std::size_t off2 = std::size_t(kBlk + 2u) * kHidden;
                const unsigned *wp2 = wpBase + off2 * 4u;
                nL = ldCsU32(wp2 + g * 4u + j);
                nH = ldCsU32(wp2 + (g + 8u) * 4u + j);
                if (lane < 16u) nE = __ldg(epBase + off2 + lane);
            }
            const unsigned in0 = g < c ? __ldg(actG + kBlk * 8u + j) : 0u;
            const unsigned in1 = g < c ? __ldg(actG + kBlk * 8u + 4u + j) : 0u;
            const float s0 = r0 < c ? __ldg(scR0 + kBlk) : 0.0f;
            const float s1 = r1 < c ? __ldg(scR1 + kBlk) : 0.0f;
            const float ws = lane < 16u ? mxWeightScale(e0) : 0.0f;
            unsigned a0, a1, a2, a3;
            int d[4];
            ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<kMXFP4>(wL0, a0, a2);
            ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<kMXFP4>(wH0, a1, a3);
            immaM16N8K32(d, a0, a1, a2, a3, in0, in1);
            const float wsL = __shfl_sync(0xffffffffu, ws, g);
            const float wsH = __shfl_sync(0xffffffffu, ws, g + 8u);
            tp[0] = foldMxBlock(tp[0], d[0], s0, wsL);
            tp[1] = foldMxBlock(tp[1], d[1], s1, wsL);
            tp[2] = foldMxBlock(tp[2], d[2], s0, wsH);
            tp[3] = foldMxBlock(tp[3], d[3], s1, wsH);

            wL0 = wL1; wH0 = wH1; e0 = e1;
            wL1 = nL;  wH1 = nH;  e1 = nE;
            if ((kBlk & 3u) == 3u)
            {
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    acc[i] = moe_accumulate_rn(acc[i], tp[i]);
                    tp[i] = 0.0f;
                }
            }
        }
        if (r0 < c)
        {
            const float wr0 = weights[g0 + r0];
            float *dst = output + std::size_t(g0 + r0) * kHidden + colBase;
            dst[g] = moe_weight_route_rn(wr0, acc[0]);
            dst[g + 8u] = moe_weight_route_rn(wr0, acc[2]);
        }
        if (r1 < c)
        {
            const float wr1 = weights[g0 + r1];
            float *dst = output + std::size_t(g0 + r1) * kHidden + colBase;
            dst[g] = moe_weight_route_rn(wr1, acc[1]);
            dst[g + 8u] = moe_weight_route_rn(wr1, acc[3]);
        }
    }

    // =========================================================================
    // Phase 5A: Single-Pass 32-Col/Warp DP4A Q6_K DraftHead (3-stage cp.async.cg, 0 bank conflicts!)
    // Matches nativeQuantisedGemvDirectPublishQ6M1Coalesced bit-for-bit across all M=1..40!
    // =========================================================================
    __device__ __forceinline__ void phase5HeadQ6K(const MegaHeader &hdr, MegaQ6HeadScratch &sc)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        using namespace ::llaminar2::cuda_native_quantised;
        using namespace ::llaminar2::native_quantised_scale;
        using ::llaminar2::cuda_native_quantised_dp_fast::dpExpandQ6HighByte;

        {
            const MegaArgs &ap = *parkedArgs(hdr);
            publishMegaPackK32(ap.normalized, kHidden, hdr.M, ap.denseCodes, ap.denseScales);
        }
        gridSync();

        const MegaArgs &a = *parkedArgs(hdr);
        const unsigned M = hdr.M;

        const auto &w = a.headQ6.weights;
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned blocks_per_row = static_cast<unsigned>(w.k >> 5);
        const int kb = a.headQ6.serial.count;
        const unsigned blocks_per_split = (blocks_per_row + static_cast<unsigned>(kb) - 1u) / static_cast<unsigned>(kb);
        const auto d_meta = metadataPlanes(w);
        const auto *d_payload = w.payload;
        const auto *code_plane = static_cast<const std::uint16_t *>(static_cast<const void *>(d_meta.primary));
        const auto *sb_plane = static_cast<const std::uint16_t *>(d_meta.secondary);

        const unsigned tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
        const unsigned colBlocks = n / 256u; // vocab % 256 == 0 (131072 / 256 = 512 = 1.94 waves on H100!)

#pragma unroll 1
        for (unsigned cb = blockIdx.x; cb < colBlocks; cb += gridDim.x)
        {
            const unsigned col_base32 = cb * 256u + warp * 32u;
            const unsigned col = col_base32 + lane;

            if (M <= 16u)
            {
#pragma unroll
                for (unsigned r = 0u; r < 16u; ++r)
                {
                    if (r >= M) break;
                    sc.hi.tot[warp][r][lane] = 0.0f;
                }
            }

            auto ldCode = [&](unsigned blk) __attribute__((always_inline)) -> std::uint16_t {
                std::uint16_t v;
                asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(code_plane + std::size_t(blk) * n + col));
                return v;
            };
            auto ldSb = [&](unsigned sbIdx) __attribute__((always_inline)) -> std::uint16_t {
                std::uint16_t v;
                asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(sb_plane + std::size_t(sbIdx) * n + col));
                return v;
            };
            auto issue_pay_async = [&](unsigned blk, unsigned buf) __attribute__((always_inline)) {
                const std::size_t elem0 = std::size_t(blk) * n + col_base32;
                const char *base = reinterpret_cast<const char *>(d_payload + elem0 * 24u);
                std::uint32_t *dst = sc.pay[warp][buf];
                const std::uint32_t smem0 = static_cast<std::uint32_t>(__cvta_generic_to_shared(dst + lane * 4u));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem0), "l"(base + std::size_t(lane) * 16u) : "memory");
                if (lane < 16u)
                {
                    const std::uint32_t smem1 = static_cast<std::uint32_t>(__cvta_generic_to_shared(dst + (32u + lane) * 4u));
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem1), "l"(base + std::size_t(32u + lane) * 16u) : "memory");
                }
                asm volatile("cp.async.commit_group;" ::: "memory");
            };

            // 3-stage pipeline: 2 full 768-B Q6_K blocks in flight per warp (24.6 KB/SM)!
            unsigned b = 0u, curBuf = 0u;
            issue_pay_async(0u, 0u);
            if (blocks_per_row > 1u) issue_pay_async(1u, 1u);
            std::uint32_t codePack = static_cast<std::uint32_t>(ldCode(0u)) |
                (blocks_per_row > 1u ? (static_cast<std::uint32_t>(ldCode(1u)) << 16u) : 0u);
            std::uint32_t sbPack = static_cast<std::uint32_t>(ldSb(0u)) |
                (blocks_per_row > 8u ? (static_cast<std::uint32_t>(ldSb(1u)) << 16u) : 0u);

#pragma unroll 1
            for (int split_index = 0; split_index < kb; ++split_index)
            {
                const unsigned b_end = min(blocks_per_row, static_cast<unsigned>(split_index + 1) * blocks_per_split);
                float acc[16] = {};
                if (M > 16u)
                {
#pragma unroll 1
                    for (unsigned r = 16u; r < M; ++r) sc.hi.accHi[warp][r - 16u][lane] = 0.0f;
                }
#pragma unroll 1
                for (; b < b_end; ++b)
                {
                    const std::uint16_t cur_code = static_cast<std::uint16_t>(codePack & 0xFFFFu);
                    const std::uint16_t cur_sb = static_cast<std::uint16_t>(sbPack & 0xFFFFu);
                    const unsigned nxt2Buf = (curBuf == 0u) ? 2u : (curBuf - 1u);
                    if (b + 2u < blocks_per_row)
                    {
                        issue_pay_async(b + 2u, nxt2Buf);
                        asm volatile("cp.async.wait_group 2;" ::: "memory");
                    }
                    else if (b + 1u < blocks_per_row)
                        asm volatile("cp.async.wait_group 1;" ::: "memory");
                    else
                        asm volatile("cp.async.wait_group 0;" ::: "memory");
                    __syncwarp();

                    codePack >>= 16u;
                    if (b + 2u < blocks_per_row) codePack |= (static_cast<std::uint32_t>(ldCode(b + 2u)) << 16u);
                    if ((b & 7u) == 7u && (b + 1u) < blocks_per_row)
                    {
                        sbPack >>= 16u;
                        if (b + 9u < blocks_per_row) sbPack |= (static_cast<std::uint32_t>(ldSb((b + 9u) >> 3u)) << 16u);
                    }

                    const std::uint32_t *const w_pay = sc.pay[warp][curBuf];
                    const uint2 q0 = *reinterpret_cast<const uint2 *>(w_pay + lane * 6u + 0u);
                    const uint2 q1 = *reinterpret_cast<const uint2 *>(w_pay + lane * 6u + 2u);
                    const uint2 qh = *reinterpret_cast<const uint2 *>(w_pay + lane * 6u + 4u);
                    const auto ds = native_quantised_dual_scales_rn<8>(cur_sb, cur_code);
                    const std::uint32_t raw[4] = {q0.x, q0.y, q1.x, q1.y};
                    int32_t ww[8];
#pragma unroll
                    for (int g = 0; g < 4; ++g)
                    {
                        const std::uint32_t qhl = (qh.x >> (g * 8)) & 0xFFu;
                        const std::uint32_t qhh = (qh.y >> (g * 8)) & 0xFFu;
                        ww[g]     = static_cast<int32_t>(__vsub4((raw[g] & 0x0F0F0F0Fu) | dpExpandQ6HighByte(qhl), 0x20202020u));
                        ww[g + 4] = static_cast<int32_t>(__vsub4(((raw[g] >> 4) & 0x0F0F0F0Fu) | dpExpandQ6HighByte(qhh), 0x20202020u));
                    }

                    const unsigned bOff = b * 32u;
                    auto stepQ6Row = [&](unsigned r, float &dstAcc) __attribute__((always_inline)) {
                        const int4 *a_ptr = reinterpret_cast<const int4 *>(a.denseCodes + std::size_t(r) * kHidden + bOff);
                        const int4 al = __ldg(a_ptr);
                        const int4 ah = __ldg(a_ptr + 1);
                        const float sa = __ldg(a.denseScales + std::size_t(r) * blocks_per_row + b);
                        const int32_t dl = __dp4a(ww[3], al.w, __dp4a(ww[2], al.z, __dp4a(ww[1], al.y, __dp4a(ww[0], al.x, 0))));
                        const int32_t dh = __dp4a(ww[7], ah.w, __dp4a(ww[6], ah.z, __dp4a(ww[5], ah.y, __dp4a(ww[4], ah.x, 0))));
                        dstAcc = __fadd_rn(dstAcc, device_native_quantised_contract::dualScaleBlock(dl, dh, ds.low, ds.high, sa));
                    };
#pragma unroll
                    for (unsigned r = 0u; r < 16u; ++r)
                    {
                        if (r >= M) break;
                        if (r != 0u && (r & 1u) == 0u) __syncwarp();
                        stepQ6Row(r, acc[r]);
                    }
                    if (M > 16u)
                    {
                        __syncwarp();
#pragma unroll 1
                        for (unsigned r = 16u; r < M; ++r)
                        {
                            float v = sc.hi.accHi[warp][r - 16u][lane];
                            stepQ6Row(r, v);
                            sc.hi.accHi[warp][r - 16u][lane] = v;
                        }
                    }
                    curBuf = (curBuf == 2u) ? 0u : (curBuf + 1u);
                    __syncwarp();
                }

                if (M <= 16u)
                {
#pragma unroll
                    for (unsigned r = 0u; r < 16u; ++r)
                    {
                        if (r >= M) break;
                        sc.hi.tot[warp][r][lane] = __fadd_rn(sc.hi.tot[warp][r][lane], __fmul_rn(1.0f, acc[r]));
                    }
                }
                else
                {
#pragma unroll
                    for (unsigned r = 0u; r < 16u; ++r)
                    {
                        float *dst = a.logits + std::size_t(r) * n + col;
                        const float prev = split_index == 0 ? 0.0f : *dst;
                        *dst = __fadd_rn(prev, __fmul_rn(1.0f, acc[r]));
                    }
#pragma unroll 1
                    for (unsigned r = 16u; r < M; ++r)
                    {
                        float *dst = a.logits + std::size_t(r) * n + col;
                        const float prev = split_index == 0 ? 0.0f : *dst;
                        *dst = __fadd_rn(prev, __fmul_rn(1.0f, sc.hi.accHi[warp][r - 16u][lane]));
                    }
                }
            }
            if (M <= 16u)
            {
#pragma unroll
                for (unsigned r = 0u; r < 16u; ++r)
                {
                    if (r >= M) break;
                    a.logits[std::size_t(r) * n + col] = sc.hi.tot[warp][r][lane];
                }
            }
            __syncthreads();
        }
        gridSync();
#else
        (void)hdr; (void)sc;
        __trap();
#endif
    }

    // =========================================================================
    // Phase 5B: Single-Pass K-Slab INT8 CUDADraftHeadPlane (for BF16 targets!)
    // =========================================================================
    __device__ __forceinline__ void phase5HeadInt8Plane(const MegaArgs &a, unsigned M, MegaInt8HeadScratch &sc)
    {
        const unsigned numBanks = (M + 7u) / 8u;
        const unsigned tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
        auto *gCodes = reinterpret_cast<uint2 *>(a.headActCodes); // [bank][128][32]
        float *gScales = a.headActScales;                         // [bank][128][8]
        const unsigned totalBankBlocks = numBanks * 128u;
        const unsigned warpIdx = blockIdx.x * kWarps + warp;
        const unsigned warpStride = gridDim.x * kWarps;

        // Pack all M normalized rows into L2-resident swizzled m16n8k32 B-operand banks.
#pragma unroll 1
        for (unsigned bb = warpIdx; bb < totalBankBlocks; bb += warpStride)
        {
            const unsigned bank = bb >> 7u, blk = bb & 127u;
            uint2 *dstC = gCodes + (std::size_t(bank) * 128u + blk) * 32u;
            float *dstS = gScales + (std::size_t(bank) * 128u + blk) * 8u;
            dstC[lane] = make_uint2(0u, 0u);
            if (lane < 8u) dstS[lane] = 0.0f;
            __syncwarp();
#pragma unroll 1
            for (unsigned r = 0u; r < 8u; ++r)
            {
                const unsigned row = bank * 8u + r;
                if (row >= M) break;
                const float x = a.normalized[std::size_t(row) * kHidden + blk * 32u + lane];
                float scale;
                const int code = draft_head::roundBlock(x, scale);
                reinterpret_cast<std::int8_t *>(&dstC[4u * r + ((lane & 15u) >> 2u)])[(lane & 3u) + ((lane >> 4u) << 2u)] =
                    static_cast<std::int8_t>(code);
                if (lane == 0u) dstS[r] = scale * draft_head::kPerScaleUnit;
            }
        }
        gridSync();

        const auto &plane = a.headPlane;
        const unsigned groups = static_cast<unsigned>((plane.columns + 15) / 16);
        const unsigned colTiles = (groups + 7u) / 8u;
        const unsigned g = lane >> 2u, t4 = lane & 3u;

        auto loadSlab = [&](unsigned slab, unsigned buf) __attribute__((always_inline)) {
            const unsigned blk0 = slab * 4u;
            const unsigned totalU2 = 4u * numBanks * 32u;
            for (unsigned idx = tid; idx < totalU2; idx += kThreads)
            {
                const unsigned b = idx / (numBanks * 32u);
                const unsigned rem = idx % (numBanks * 32u);
                const unsigned bank = rem >> 5u, l = rem & 31u;
                sc.codes[buf][b][bank][l] = __ldg(gCodes + (std::size_t(bank) * 128u + blk0 + b) * 32u + l);
            }
            const unsigned totalSc = 4u * numBanks * 8u;
            for (unsigned idx = tid; idx < totalSc; idx += kThreads)
            {
                const unsigned b = idx / (numBanks * 8u);
                const unsigned rem = idx % (numBanks * 8u);
                const unsigned bank = rem >> 3u, r = rem & 7u;
                sc.scales[buf][b][bank][r] = __ldg(gScales + (std::size_t(bank) * 128u + blk0 + b) * 8u + r);
            }
        };

#pragma unroll 1
        for (unsigned tile = blockIdx.x; tile < colTiles; tile += gridDim.x)
        {
            const unsigned group = tile * 8u + warp;
            const bool active = group < groups;
            float sum[kMaxHeadBanks][4] = {};
            loadSlab(0u, 0u);
            __syncthreads();
#pragma unroll 1
            for (unsigned slab = 0u; slab < 32u; ++slab)
            {
                const unsigned buf = slab & 1u;
                if (slab + 1u < 32u) loadSlab(slab + 1u, buf ^ 1u);
                if (active)
                {
                    const std::size_t blkBase = std::size_t(group) * 128u + slab * 4u;
                    const auto *wCodes = plane.codes + blkBase * 512u + 16u * lane;
                    const auto *wScales = reinterpret_cast<const std::uint8_t *>(plane.scales) + blkBase * 32u + 16u * g;
                    const uint4 s4 = draft_head::issue(wScales);
                    uint4 curC = draft_head::issue(wCodes);
#pragma unroll 1
                    for (int b = 0; b < 4; ++b)
                    {
                        const uint4 nxtC = (b + 1 < 4) ? draft_head::issue(wCodes + 512 * (b + 1)) : make_uint4(0u, 0u, 0u, 0u);
                        const unsigned pair = b == 0 ? s4.x : b == 1 ? s4.y : b == 2 ? s4.z : s4.w;
                        const float w0 = draft_head::halfOf(pair & 0xffffu), w1 = draft_head::halfOf(pair >> 16u);
#pragma unroll
                        for (unsigned bank = 0u; bank < kMaxHeadBanks; ++bank)
                        {
                            if (bank >= numBanks) break;
                            const uint2 x = sc.codes[buf][b][bank][lane];
                            int dot[4];
                            immaM16N8K32(dot, curC.x, curC.y, curC.z, curC.w, x.x, x.y);
                            const float2 s2 = *reinterpret_cast<const float2 *>(&sc.scales[buf][b][bank][2u * t4]);
                            sum[bank][0] = fmaf(static_cast<float>(dot[0]), s2.x * w0, sum[bank][0]);
                            sum[bank][1] = fmaf(static_cast<float>(dot[1]), s2.y * w0, sum[bank][1]);
                            sum[bank][2] = fmaf(static_cast<float>(dot[2]), s2.x * w1, sum[bank][2]);
                            sum[bank][3] = fmaf(static_cast<float>(dot[3]), s2.y * w1, sum[bank][3]);
                            asm volatile("" ::: "memory");
                        }
                        curC = nxtC;
                    }
                }
                __syncthreads();
            }
            if (active)
            {
                const int col0 = static_cast<int>(group * 16u + g);
                const int col1 = col0 + 8;
#pragma unroll
                for (unsigned bank = 0u; bank < kMaxHeadBanks; ++bank)
                {
                    if (bank >= numBanks) break;
                    const unsigned r0 = bank * 8u + 2u * t4, r1 = r0 + 1u;
                    if (r0 < M)
                    {
                        if (col0 < plane.columns) a.logits[std::size_t(r0) * plane.columns + col0] = sum[bank][0];
                        if (col1 < plane.columns) a.logits[std::size_t(r0) * plane.columns + col1] = sum[bank][2];
                    }
                    if (r1 < M)
                    {
                        if (col0 < plane.columns) a.logits[std::size_t(r1) * plane.columns + col0] = sum[bank][1];
                        if (col1 < plane.columns) a.logits[std::size_t(r1) * plane.columns + col1] = sum[bank][3];
                    }
                }
            }
        }
        gridSync();
    }

    // =========================================================================
    // Phase 6: L2-Resident INT8 Markov (maxK hops, ragged seat masks) + Confidence
    // =========================================================================

    __device__ __forceinline__ float w1Column(const MegaArgs &a, int token, int col)
    {
        const auto *row = static_cast<const unsigned char *>(a.markovW1) + std::size_t(token) * a.markovW1Stride;
        return a.markovW1Type == TensorType::BF16
            ? math::bf16ToFloat(reinterpret_cast<const std::uint16_t *>(row)[col])
            : reinterpret_cast<const float *>(row)[col];
    }

    __device__ __forceinline__ void phase6MarkovAndConfidence(MegaHeader &hdr,
        MegaMarkovScratch &sc)
    {
        if (threadIdx.x == 0u) hdr.curLayer = 0u;
        __syncthreads();

#pragma unroll 1
        for (;;)
        {
            const unsigned row = parkedLayer(hdr);
            if (row >= hdr.maxK) break;
            const MegaArgs &a = *parkedArgs(hdr);
            const unsigned t = threadIdx.x, warp = t >> 5u, lane = t & 31u;
            const unsigned g = lane >> 2u, t4 = lane & 3u, r0 = 2u * t4, r1 = r0 + 1u;
            const unsigned columns = static_cast<unsigned>(a.vocab);
            const unsigned groups = (columns + 15u) / 16u;
            const unsigned warpStride = gridDim.x * kWarps;

            sc.work.embedding[warp][lane] = make_uint2(0u, 0u);
            if (t < 64u) sc.work.embeddingScale[t >> 3u][t & 7u] = 0.0f;
            __syncthreads();
#pragma unroll 1
            for (unsigned req = 0u; req < a.requests; ++req)
            {
                if (row >= hdr.depth[req]) continue;
                const int token = row == 0u ? a.anchor[req] : a.proposal[req * a.proposals + row - 1u];
                if (token < 0 || token >= a.vocab) __trap();
                const float value = w1Column(a, token, static_cast<int>(t));
                if (!blockIdx.x && a.requests == 1u) a.markovW1Out[t] = value;
                float scale;
                const int code = draft_head::roundBlock(value, scale);
                reinterpret_cast<std::int8_t *>(&sc.work.embedding[warp][4u * req + ((lane & 15u) >> 2u)])[(lane & 3u) + ((lane >> 4u) << 2u)] =
                    static_cast<std::int8_t>(code);
                if (!lane) sc.work.embeddingScale[warp][req] = scale * draft_head::kPerScaleUnit;
            }
            __syncthreads();

            CudaArgmaxPair best[2] = {{-FLT_MAX, INT_MAX}, {-FLT_MAX, INT_MAX}};
            unsigned group = blockIdx.x * kWarps + warp;

            auto accumPair = [&](const uint4 &c0, const uint4 &c1, unsigned p0, unsigned p1, int block0, float (&sum)[4]) __attribute__((always_inline)) {
                auto stepOne = [&](const uint4 &w, unsigned pair, int blk) __attribute__((always_inline)) {
                    const uint2 x = sc.work.embedding[blk][lane];
                    int dot[4];
                    immaM16N8K32(dot, w.x, w.y, w.z, w.w, x.x, x.y);
                    const float w0 = draft_head::halfOf(pair & 0xffffu), w1 = draft_head::halfOf(pair >> 16u);
                    const float s0 = sc.work.embeddingScale[blk][r0];
                    const float s1 = sc.work.embeddingScale[blk][r1];
                    sum[0] = fmaf(static_cast<float>(dot[0]), s0 * w0, sum[0]);
                    sum[1] = fmaf(static_cast<float>(dot[1]), s1 * w0, sum[1]);
                    sum[2] = fmaf(static_cast<float>(dot[2]), s0 * w1, sum[2]);
                    sum[3] = fmaf(static_cast<float>(dot[3]), s1 * w1, sum[3]);
                };
                stepOne(c0, p0, block0);
                stepOne(c1, p1, block0 + 1);
            };

#pragma unroll 1
            for (; group < groups; group += warpStride)
            {
                float sum[4] = {};
                const std::size_t baseBlk = std::size_t(group) * 8u;
                const auto *wCodes = a.markovW2Plane.codes + baseBlk * 512u + 16u * lane;
                const auto *wScales = reinterpret_cast<const std::uint8_t *>(a.markovW2Plane.scales) + baseBlk * 32u + 16u * g;
                const uint4 sLo = draft_head::issue(wScales);
                const uint4 sHi = draft_head::issue(wScales + 4 * 32);
                uint4 cA = draft_head::issue(wCodes);
                uint4 cB = draft_head::issue(wCodes + 512);
                uint4 cC = draft_head::issue(wCodes + 2 * 512);
                uint4 cD = draft_head::issue(wCodes + 3 * 512);
                accumPair(cA, cB, sLo.x, sLo.y, 0, sum);
                cA = draft_head::issue(wCodes + 4 * 512);
                cB = draft_head::issue(wCodes + 5 * 512);
                accumPair(cC, cD, sLo.z, sLo.w, 2, sum);
                cC = draft_head::issue(wCodes + 6 * 512);
                cD = draft_head::issue(wCodes + 7 * 512);
                accumPair(cA, cB, sHi.x, sHi.y, 4, sum);
                accumPair(cC, cD, sHi.z, sHi.w, 6, sum);

                const unsigned c0 = group * 16u + g, c1 = c0 + 8u;
                if (r0 < a.requests && row < hdr.depth[r0])
                {
                    float *const logits0 = a.logits + std::size_t(hdr.off[r0] + row) * columns;
                    if (c0 < columns)
                    {
                        if (a.requests == 1u) a.markovBiasOut[c0] = sum[0];
                        const float v = __fadd_rn(logits0[c0], sum[0]);
                        logits0[c0] = v;
                        if (argmax_better(v, static_cast<int>(c0), best[0].value, best[0].index)) best[0] = {v, static_cast<int>(c0)};
                    }
                    if (c1 < columns)
                    {
                        if (a.requests == 1u) a.markovBiasOut[c1] = sum[2];
                        const float v = __fadd_rn(logits0[c1], sum[2]);
                        logits0[c1] = v;
                        if (argmax_better(v, static_cast<int>(c1), best[0].value, best[0].index)) best[0] = {v, static_cast<int>(c1)};
                    }
                }
                if (r1 < a.requests && row < hdr.depth[r1])
                {
                    float *const logits1 = a.logits + std::size_t(hdr.off[r1] + row) * columns;
                    if (c0 < columns)
                    {
                        const float v = __fadd_rn(logits1[c0], sum[1]);
                        logits1[c0] = v;
                        if (argmax_better(v, static_cast<int>(c0), best[1].value, best[1].index)) best[1] = {v, static_cast<int>(c0)};
                    }
                    if (c1 < columns)
                    {
                        const float v = __fadd_rn(logits1[c1], sum[3]);
                        logits1[c1] = v;
                        if (argmax_better(v, static_cast<int>(c1), best[1].value, best[1].index)) best[1] = {v, static_cast<int>(c1)};
                    }
                }
            }

#pragma unroll
            for (unsigned k = 0u; k < 2u; ++k)
#pragma unroll
                for (int stride = 16; stride >= 4; stride >>= 1)
                {
                    const float ov = __shfl_xor_sync(0xffffffffu, best[k].value, stride);
                    const int oi = __shfl_xor_sync(0xffffffffu, best[k].index, stride);
                    if (argmax_better(ov, oi, best[k].value, best[k].index)) best[k] = {ov, oi};
                }
            if (lane < 4u)
            {
                sc.work.warpValues[2u * lane][warp] = best[0].value;
                sc.work.warpIds[2u * lane][warp] = best[0].index;
                sc.work.warpValues[2u * lane + 1u][warp] = best[1].value;
                sc.work.warpIds[2u * lane + 1u][warp] = best[1].index;
            }
            __syncthreads();
            if (t < a.requests)
            {
                CudaArgmaxPair reqBest{-FLT_MAX, INT_MAX};
#pragma unroll
                for (unsigned w = 0u; w < kWarps; ++w)
                    if (argmax_better(sc.work.warpValues[t][w], sc.work.warpIds[t][w], reqBest.value, reqBest.index))
                        reqBest = {sc.work.warpValues[t][w], sc.work.warpIds[t][w]};
                a.partialIds[std::size_t(t) * gridDim.x + blockIdx.x] = reqBest.index;
                a.partialValues[std::size_t(t) * gridDim.x + blockIdx.x] = reqBest.value;
            }
            gridSync();
            {
                const MegaArgs &a2 = *parkedArgs(hdr);
                const unsigned row2 = parkedLayer(hdr);
                if (blockIdx.x == 0u)
                {
#pragma unroll 1
                    for (unsigned req = 0u; req < a2.requests; ++req)
                    {
                        if (row2 >= hdr.depth[req]) continue;
                        CudaArgmaxPair final{-FLT_MAX, INT_MAX};
                        const std::size_t off = std::size_t(req) * gridDim.x;
                        for (unsigned b = threadIdx.x; b < gridDim.x; b += kThreads)
                            if (argmax_better(a2.partialValues[off + b], a2.partialIds[off + b], final.value, final.index))
                                final = {a2.partialValues[off + b], a2.partialIds[off + b]};
                        final = cuda_argmax_block_reduce(final, sc.work.warpValues[0], sc.work.warpIds[0]);
                        if (!threadIdx.x) sc.work.blockBest[req] = final;
                        __syncthreads();
                    }
                    if (threadIdx.x < a2.requests && row2 < hdr.depth[threadIdx.x])
                    {
                        const int win = sc.work.blockBest[threadIdx.x].index;
                        if (win < 0 || win >= a2.vocab) __trap();
                        const std::size_t idx = std::size_t(threadIdx.x) * a2.proposals + row2;
                        const std::size_t slot = idx * static_cast<std::size_t>(a2.supportStride);
                        a2.support[slot] = win;
                        a2.probability[slot] = 1.0f;
                        a2.proposal[idx] = win;
                    }
                }
                if (threadIdx.x == 0u) hdr.curLayer = row2 + 1u;
            }
            gridSync();
        }

        // Parallel calibrated confidence logits over all M compact rows!
        const MegaArgs &ac = *parkedArgs(hdr);
        const unsigned tc = threadIdx.x;
        const int confWidth = static_cast<int>(kHidden + kMarkovRank);
#pragma unroll 1
        for (unsigned m = blockIdx.x; m < hdr.M; m += gridDim.x)
        {
            const unsigned req = hdr.owner[m], row = hdr.localRow[m];
            const int token = row ? ac.proposal[req * ac.proposals + row - 1u] : ac.anchor[req];
            const float *preNorm = ac.headRaw + std::size_t(m) * kHidden;
#pragma unroll 1
            for (int c = static_cast<int>(tc); c < confWidth; c += static_cast<int>(kThreads))
            {
                const float input = c < static_cast<int>(kHidden) ? preNorm[c] : w1Column(ac, token, c - static_cast<int>(kHidden));
                const float w = ac.confidenceFormat == WeightFormat::BF16
                    ? math::bf16ToFloat(static_cast<const std::uint16_t *>(ac.confidenceWeight)[c])
                    : static_cast<const float *>(ac.confidenceWeight)[c];
                sc.conf.confidenceWeight[c] = w;
                sc.conf.confidenceInput[c] = input;
            }
            __syncthreads();
            if (tc < 32u)
            {
                float sum = 0.0f;
                for (int c = static_cast<int>(tc); c < confWidth; c += 32)
                    sum = fmaf(sc.conf.confidenceWeight[c], sc.conf.confidenceInput[c], sum);
#pragma unroll
                for (int stride = 16; stride > 0; stride >>= 1)
                    sum += __shfl_xor_sync(0xffffffffu, sum, stride);
                if (!tc) ac.confidence[std::size_t(req) * ac.proposals + row] = sum;
            }
            if (ac.requests == 1u && row + 1u == hdr.depth[0])
            {
                for (int c = static_cast<int>(tc); c < confWidth; c += static_cast<int>(kThreads))
                    ac.confInput[c] = sc.conf.confidenceInput[c];
            }
            __syncthreads();
        }
    }

    // =========================================================================
    // Unified Single-Launch Cooperative DSpark Megakernel (State-Machine Dispatch)
    // Shares ONE instantiation each of Q8_0 MMA, Mixer4, HCRead, PackK32, and
    // isolates every heavy phase behind a volatile SMEM step reload so zero
    // registers cross phase boundaries (0 B spills, 0 B stack, compact .text!).
    // =========================================================================
    enum MegaStep : unsigned
    {
        kStep_Ingress = 0u,
        kStep_MixPreAttn,
        kStep_HCPreAttn,
        kStep_PackAttnIn,
        kStep_Q8QueryA,
        kStep_Q8KV,
        kStep_BottleAndRaw,
        kStep_PackQueryRank,
        kStep_Q8QueryB,
        kStep_QueryFinish,
        kStep_Attention,
        kStep_PackAttnOut,
        kStep_OutA,
        kStep_PackOutRank,
        kStep_Q8OutB,
        kStep_AttnHCWrite,
        kStep_MixFfn,
        kStep_HCFfn,
        kStep_Router,
        kStep_TopK,
        kStep_GroupPlan,
        kStep_GroupScatter,
        kStep_MXFP4GateUp,
        kStep_MXFP4Down,
        kStep_Q8SharedGate,
        kStep_Q8SharedUp,
        kStep_SharedSwiGLU,
        kStep_Q8SharedDown,
        kStep_FfnFoldHC,
        kStep_MixExit,
        kStep_HCExit,
        kStep_Head,
        kStep_MarkovConf,
        kStep_Done
    };

    template <bool Q6KHead>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    __global__ __launch_bounds__(kThreads, 2) void draftDSparkMegakernel(const MegaArgs * __restrict__ argsDev)
#else
    __global__ __launch_bounds__(kThreads) void draftDSparkMegakernel(const MegaArgs * __restrict__ argsDev)
#endif
    {
        __shared__ MegaSmem smem;
        if (threadIdx.x == 0u)
        {
            smem.hdr.argsAddr = reinterpret_cast<unsigned long long>(argsDev);
            smem.hdr.curLayer = 0u;
            smem.hdr.curStep = kStep_MixPreAttn;
        }
        __syncthreads();

        // Phase 0: Compact dynamic-depth map + Embedding Ingress (outside layer loop)
        phase0Ingress(*parkedArgs(smem.hdr), smem.hdr);

        // Phases 1-3 (layers 0..L-1) + Exit HC Mixer (state-machine loop: 1 copy of Q8/Mixer/HC/Pack)
#pragma unroll 1
        for (;;)
        {
            const unsigned step = parkedStep(smem.hdr);
            if (step >= kStep_HCExit) break;

            if (step == kStep_Q8QueryA || step == kStep_Q8KV || step == kStep_Q8QueryB || step == kStep_Q8OutB ||
                step == kStep_Q8SharedGate || step == kStep_Q8SharedUp || step == kStep_Q8SharedDown)
            {
                const MegaArgs &a = *parkedArgs(smem.hdr);
                const unsigned layer = parkedLayer(smem.hdr);
                const DeviceMegaLayer &L = a.layers[layer];
                const unsigned N = a.requests * a.blockRows;
                const bool lastLayer = (layer + 1u == a.stages);
                const unsigned R = lastLayer ? static_cast<unsigned>(smem.hdr.M) : N;
                const bool trimmed = lastLayer && (R < N);
                const bk::ResidentBK64Projection *proj = nullptr;
                const std::int8_t *codes = a.denseCodes;
                const float *scales = a.denseScales;
                unsigned rows = R;
                unsigned taskOff = 0u;
                bool syncGrid = true;
                if (step == kStep_Q8QueryA)
                {
                    proj = &L.queryA;
                    if (trimmed) { codes = a.hiddenCodes; scales = a.hiddenScales; }
                    syncGrid = false;
                }
                else if (step == kStep_Q8KV)         { proj = &L.kv; rows = N; taskOff = (kQueryRank + 15u) / 16u; }
                else if (step == kStep_Q8QueryB)     { proj = &L.queryB; }
                else if (step == kStep_Q8OutB)       { proj = &L.outB; }
                else if (step == kStep_Q8SharedGate) { proj = &L.sharedGate; codes = a.hiddenCodes; scales = a.hiddenScales; syncGrid = false; }
                else if (step == kStep_Q8SharedUp)   { proj = &L.sharedUp; codes = a.hiddenCodes; scales = a.hiddenScales; taskOff = (kSharedWidth + 15u) / 16u; }
                else                                 { proj = &L.sharedDown; }
                publishMegaQ8One(*proj, codes, scales, rows, taskOff, smem.u.q8);
                if (syncGrid) gridSync();
                else __syncthreads();
            }
            else if (step == kStep_MixPreAttn || step == kStep_MixFfn || step == kStep_MixExit)
            {
                const MegaArgs &a = *parkedArgs(smem.hdr);
                const unsigned layer = parkedLayer(smem.hdr);
                const unsigned N = a.requests * a.blockRows;
                const unsigned M = smem.hdr.M;
                const float *w = nullptr;
                float *dst = a.hcMixOut;
                unsigned rank = kHcMix;
                unsigned rows = N;
                const std::uint8_t *physMap = nullptr;
                if (step == kStep_MixPreAttn)
                {
                    w = a.layers[layer].hcAttnFn;
                }
                else if (step == kStep_MixFfn)
                {
                    w = a.layers[layer].hcFfnFn;
                    const bool lastLayer = (layer + 1u == a.stages);
                    rows = lastLayer ? M : N;
                    if (lastLayer && M < N) physMap = smem.hdr.phys;
                }
                else
                {
                    w = a.hcHeadFn;
                    dst = a.headMixOut;
                    rank = kHc;
                    rows = M;
                    if (M < N) physMap = smem.hdr.phys;
                }
                publishMegaMixer4(w, a.trunk, dst, rank, rows, physMap, smem.u.mix);
                gridSync();
            }
            else if (step == kStep_HCPreAttn || step == kStep_HCFfn)
            {
                const MegaArgs &a = *parkedArgs(smem.hdr);
                const unsigned layer = parkedLayer(smem.hdr);
                const DeviceMegaLayer &L = a.layers[layer];
                const unsigned N = a.requests * a.blockRows;
                const bool isFfn = (step == kStep_HCFfn);
                const bool lastLayer = (layer + 1u == a.stages);
                const unsigned rows = (isFfn && lastLayer) ? static_cast<unsigned>(smem.hdr.M) : N;
                const std::uint8_t *physMap = (isFfn && lastLayer && rows < N) ? smem.hdr.phys : nullptr;
                publishMegaHCRead<false>(a.trunk, a.hcMixOut,
                    isFfn ? L.hcFfnScale : L.hcAttnScale,
                    isFfn ? L.hcFfnBase : L.hcAttnBase,
                    isFfn ? L.ffnNorm : L.attnNorm,
                    a.normEps, a.hcEps, a.sinkhornIters, nullptr, a.normalized, a.hcPost, a.hcComb,
                    rows, physMap, smem.u.hcRead);
                gridSync();
            }
            else if (step == kStep_PackAttnIn || step == kStep_PackQueryRank ||
                     step == kStep_PackAttnOut || step == kStep_PackOutRank)
            {
                const MegaArgs &a = *parkedArgs(smem.hdr);
                const unsigned layer = parkedLayer(smem.hdr);
                const unsigned N = a.requests * a.blockRows;
                const bool lastLayer = (layer + 1u == a.stages);
                const unsigned R = lastLayer ? static_cast<unsigned>(smem.hdr.M) : N;
                const float *src = a.normalized;
                std::int8_t *dstCodes = a.denseCodes;
                float *dstScales = a.denseScales;
                unsigned width = kHidden;
                unsigned rows = (step == kStep_PackAttnIn) ? N : R;
                if (step == kStep_PackQueryRank) { src = a.queryRankOut; width = kQueryRank; }
                else if (step == kStep_PackAttnOut)
                {
                    src = a.attn;
                    width = kOutGroups * 4096u;
                    dstCodes = reinterpret_cast<std::int8_t *>(a.downOut);
                    dstScales = reinterpret_cast<float *>(dstCodes + std::size_t(R) * width);
                }
                else if (step == kStep_PackOutRank) { src = a.outRank; width = kOutWidth; }
                publishMegaPackK32(src, width, rows, dstCodes, dstScales);
                gridSync();
                if (step == kStep_PackAttnIn && lastLayer && R < N)
                {
                    const unsigned tid = threadIdx.x;
                    const unsigned stride = gridDim.x * kThreads;
                    const unsigned totalVecs = R * (kHidden / 16u);
                    for (unsigned idx = blockIdx.x * kThreads + tid; idx < totalVecs; idx += stride)
                    {
                        const unsigned m = idx / (kHidden / 16u), v = idx % (kHidden / 16u);
                        const unsigned pr = smem.hdr.phys[m];
                        reinterpret_cast<int4 *>(a.hiddenCodes)[idx] =
                            __ldg(reinterpret_cast<const int4 *>(a.denseCodes) + std::size_t(pr) * (kHidden / 16u) + v);
                    }
                    const unsigned totalSc = R * (kHidden / 32u);
                    for (unsigned idx = blockIdx.x * kThreads + tid; idx < totalSc; idx += stride)
                    {
                        const unsigned m = idx / (kHidden / 32u), b = idx % (kHidden / 32u);
                        a.hiddenScales[idx] = __ldg(a.denseScales + std::size_t(smem.hdr.phys[m]) * (kHidden / 32u) + b);
                    }
                    gridSync();
                }
            }
            else if (step == kStep_BottleAndRaw)
            {
                const MegaArgs &a = *parkedArgs(smem.hdr);
                const unsigned layer = parkedLayer(smem.hdr);
                const DeviceMegaLayer &L = a.layers[layer];
                const unsigned N = a.requests * a.blockRows;
                const unsigned R = (layer + 1u == a.stages) ? static_cast<unsigned>(smem.hdr.M) : N;
                const unsigned warp = blockIdx.x * kWarps + (threadIdx.x >> 5u);
                const unsigned stride = gridDim.x * kWarps;
#pragma unroll 1
                for (unsigned task = warp; task < R; task += stride)
                {
                    const HeadNormRopeArgs bottle{{static_cast<int>(R), nullptr}, 1, static_cast<int>(kQueryRank), true,
                        a.normEps, L.queryANorm, {.ropeDim = 0}, false, ActivationQuant::None, nullptr, a.queryRankOut};
                    ingress::warp_rows::finishRow<1024, false>(bottle, task);
                }
#pragma unroll 1
                for (unsigned task = warp; task < N; task += stride)
                {
                    const HeadNormRopeArgs rawFin{{static_cast<int>(N), nullptr}, 1, static_cast<int>(kHeadDim), true,
                        a.normEps, L.kvNorm, a.rope, false, ActivationQuant::FP8NopeBF16Rope, a.positions, a.kv};
                    ingress::warp_rows::finishRow<512, true>(rawFin, task);
                }
                gridSync();
            }
            else if (step == kStep_QueryFinish)
            {
                const MegaArgs &a = *parkedArgs(smem.hdr);
                const unsigned layer = parkedLayer(smem.hdr);
                const unsigned N = a.requests * a.blockRows;
                const bool lastLayer = (layer + 1u == a.stages);
                const unsigned R = lastLayer ? static_cast<unsigned>(smem.hdr.M) : N;
                const unsigned warp = blockIdx.x * kWarps + (threadIdx.x >> 5u);
                const unsigned stride = gridDim.x * kWarps;
                const unsigned totalHeads = R * kHeads;
#pragma unroll 1
                for (unsigned task = warp; task < totalHeads; task += stride)
                {
                    const HeadNormRopeArgs qFin{{static_cast<int>(R), nullptr}, static_cast<int>(kHeads), static_cast<int>(kHeadDim),
                        true, a.normEps, nullptr, a.rope, false, ActivationQuant::None,
                        (lastLayer && R < N) ? smem.hdr.compactPos : a.positions, a.query};
                    counted_query::publishHead512Rotary64(qFin, task);
                }
                gridSync();
            }
            else if (step == kStep_Attention)
            {
                const MegaArgs &a = *parkedArgs(smem.hdr);
                const unsigned layer = parkedLayer(smem.hdr);
                const unsigned N = a.requests * a.blockRows;
                const bool lastLayer = (layer + 1u == a.stages);
                const unsigned R = lastLayer ? static_cast<unsigned>(smem.hdr.M) : N;
                phase2BlockAttention(a, a.layers[layer], smem.hdr, R, lastLayer && (R < N), smem.u.attn);
            }
            else if (step == kStep_OutA)
            {
                const MegaArgs &a = *parkedArgs(smem.hdr);
                const unsigned layer = parkedLayer(smem.hdr);
                const unsigned N = a.requests * a.blockRows;
                const unsigned R = (layer + 1u == a.stages) ? static_cast<unsigned>(smem.hdr.M) : N;
                const auto *attnCodes = reinterpret_cast<const std::int8_t *>(a.downOut);
                const auto *attnScales = reinterpret_cast<const float *>(attnCodes + std::size_t(R) * (kOutGroups * 4096u));
                publishMegaOutAQ8(a.layers[layer].outA, attnCodes, attnScales, a.outRank, R, smem.u.outA);
            }
            else if (step == kStep_AttnHCWrite)
            {
                const MegaArgs &a = *parkedArgs(smem.hdr);
                const unsigned layer = parkedLayer(smem.hdr);
                const unsigned N = a.requests * a.blockRows;
                const bool lastLayer = (layer + 1u == a.stages);
                const unsigned R = lastLayer ? static_cast<unsigned>(smem.hdr.M) : N;
                const bool trimmed = lastLayer && (R < N);
                const std::size_t total = std::size_t(R) * kHidden;
                const std::size_t stride = std::size_t(gridDim.x) * kThreads;
                for (std::size_t idx = std::size_t(blockIdx.x) * kThreads + threadIdx.x; idx < total; idx += stride)
                {
                    const unsigned m = static_cast<unsigned>(idx / kHidden);
                    const unsigned col = static_cast<unsigned>(idx % kHidden);
                    const unsigned pr = trimmed ? smem.hdr.phys[m] : m;
                    const float val = a.out[idx];
                    const float *postW = a.hcPost + std::size_t(pr) * kHc;
                    const float *combW = a.hcComb + std::size_t(pr) * (kHc * kHc);
                    float *tr = a.trunk + std::size_t(pr) * kHcWidth + col;
                    float x[kHc];
#pragma unroll
                    for (unsigned j = 0u; j < kHc; ++j) x[j] = tr[std::size_t(j) * kHidden];
#pragma unroll
                    for (unsigned k = 0u; k < kHc; ++k)
                    {
                        float y = postW[k] * val;
#pragma unroll
                        for (unsigned j = 0u; j < kHc; ++j) y = fmaf(combW[j * kHc + k], x[j], y);
                        tr[std::size_t(k) * kHidden] = y;
                    }
                }
                gridSync();
            }
            else if (step == kStep_Router)
            {
                const MegaArgs &a = *parkedArgs(smem.hdr);
                const unsigned layer = parkedLayer(smem.hdr);
                const DeviceMegaLayer &L = a.layers[layer];
                const unsigned N = a.requests * a.blockRows;
                const unsigned R = (layer + 1u == a.stages) ? static_cast<unsigned>(smem.hdr.M) : N;
                const unsigned routerCols = kExperts / 2u; // 128
                const unsigned routerWork = ((R + 3u) / 4u) * routerCols;
                for (unsigned task = blockIdx.x; task < routerWork; task += gridDim.x)
                {
                    const unsigned row = (task / routerCols) * 4u;
                    const unsigned exp = (task % routerCols) * 2u;
                    prefill_router::publish<4u, 2u>(
                        a.normalized + std::size_t(row) * kHidden,
                        L.routerBf16 + std::size_t(exp) * kHidden,
                        a.routerLogits + std::size_t(row) * kExperts + exp,
                        kHidden, kExperts, min(R - row, 4u), min(kExperts - exp, 2u), smem.u.router);
                }
                gridSync();
            }
            else if (step == kStep_TopK)
            {
                const MegaArgs &a = *parkedArgs(smem.hdr);
                const unsigned layer = parkedLayer(smem.hdr);
                const DeviceMegaLayer &L = a.layers[layer];
                const unsigned N = a.requests * a.blockRows;
                const unsigned R = (layer + 1u == a.stages) ? static_cast<unsigned>(smem.hdr.M) : N;
                const post::ScoredPostAttentionRoutes routes{
                    {static_cast<int>(kExperts), static_cast<int>(kTopK), L.routerBias, nullptr, 0, nullptr, nullptr, 0, 0},
                    a.routeScale, a.routerLogits, a.routeIds, a.routeWeights};
                post::publishScoredPostAttentionRoutes(routes, R, smem.u.routing, cooperative_groups::this_grid());
            }
            else if (step == kStep_GroupPlan)
            {
                const MegaArgs &a = *parkedArgs(smem.hdr);
                const unsigned layer = parkedLayer(smem.hdr);
                const unsigned tid = threadIdx.x;
                const unsigned N = a.requests * a.blockRows;
                const unsigned R = (layer + 1u == a.stages) ? static_cast<unsigned>(smem.hdr.M) : N;
                const unsigned slots = R * kTopK;
                const unsigned stride = gridDim.x * kThreads;
                const unsigned lane = tid & 31u;
                const unsigned warpFirst = blockIdx.x * kThreads + tid - lane;
                for (unsigned base = warpFirst; base < kExperts; base += stride)
                    if (const unsigned e = base + lane; e < kExperts) a.expertCounts[e] = 0;
                __syncwarp();
                gridSync();
                for (unsigned base = warpFirst; base < slots; base += stride)
                    if (const unsigned route = base + lane; route < slots)
                    {
                        const float code = a.routeIds[route];
                        if (!(code >= 0.f && code < static_cast<float>(kExperts))) __trap();
                        const int exp = static_cast<int>(code);
                        if (static_cast<float>(exp) != code) __trap();
                        atomicAdd(a.expertCounts + exp, 1);
                    }
                __syncwarp();
                gridSync();
                if (blockIdx.x == 0u)
                {
                    const int c = a.expertCounts[tid];
                    if (c < 0 || c > static_cast<int>(kMaxRows)) __trap();
                    const auto offSc = llaminar2::device_integer_scan::exclusive(c, smem.u.grouping.scan);
                    a.expertOffsets[tid] = offSc.exclusive;
                    if (offSc.total != static_cast<int>(slots)) __trap();
                    if (tid <= kMaxRows) smem.u.grouping.bucketCnt[tid] = 0u;
                    __syncthreads();
                    if (c > 0) atomicAdd(&smem.u.grouping.bucketCnt[c], 1u);
                    __syncthreads();
                    if (tid == 0u)
                    {
                        unsigned running = 0u;
                        for (int b = static_cast<int>(kMaxRows); b >= 1; --b)
                        {
                            smem.u.grouping.bucketOff[b] = running;
                            running += smem.u.grouping.bucketCnt[b];
                        }
                        smem.u.grouping.bucketOff[0] = running;
                    }
                    __syncthreads();
                    if (c > 0)
                    {
                        const unsigned pos = atomicAdd(&smem.u.grouping.bucketOff[c], 1u);
                        smem.u.grouping.lptExp[pos] = tid;
                    }
                    __syncthreads();
                    const unsigned numUnique = smem.u.grouping.bucketOff[0];
                    const int chunks = tid < numUnique ? ((a.expertCounts[smem.u.grouping.lptExp[tid]] + 7) >> 3) : 0;
                    const auto chSc = llaminar2::device_integer_scan::exclusive(chunks, smem.u.grouping.scan);
                    if (tid < numUnique)
                    {
                        const unsigned exp = smem.u.grouping.lptExp[tid];
                        for (int p = 0; p < chunks; ++p)
                            a.liveTileIds[chSc.exclusive + p] = (exp << 16u) | static_cast<unsigned>(p);
                    }
                    if (tid == 0u) *a.liveTileExtent = static_cast<std::uint32_t>(chSc.total);
                    __syncthreads();
                }
                post::packResidentExpertHidden(a.normalized, a.hiddenCodes, a.hiddenScales, R,
                    kHidden, a.origToGrouped, kTopK, true);
                gridSync();
            }
            else if (step == kStep_GroupScatter)
            {
                const MegaArgs &a = *parkedArgs(smem.hdr);
                const unsigned layer = parkedLayer(smem.hdr);
                const unsigned N = a.requests * a.blockRows;
                const unsigned R = (layer + 1u == a.stages) ? static_cast<unsigned>(smem.hdr.M) : N;
                const unsigned slots = R * kTopK;
                const moe::StaticExpertRoutePlanes plan{
                    a.routeIds, a.routeWeights, a.expertCounts, a.expertOffsets,
                    a.origToGrouped, a.groupedSlots, a.groupedWeights,
                    static_cast<int>(kExperts), static_cast<int>(kTopK)};
                for (unsigned e = blockIdx.x; e < kExperts; e += gridDim.x)
                {
                    if (!a.expertCounts[e]) continue;
                    moe::scatterStableExpertRoutePlanes<kThreads, false, 1>(
                        plan, a.origToGrouped, static_cast<int>(slots), static_cast<int>(slots),
                        static_cast<int>(e), a.expertOffsets[e], smem.u.grouping.scan, [](int, int) { __trap(); });
                    __syncthreads();
                }
                gridSync();
            }
            else if (step == kStep_MXFP4GateUp)
            {
                const MegaArgs &a = *parkedArgs(smem.hdr);
                const DeviceMegaLayer &L = a.layers[parkedLayer(smem.hdr)];
                const unsigned numChunks = *a.liveTileExtent;
                constexpr unsigned kGateStripes = kExpertWidth / 32u; // 64
                const std::size_t gateJobs = std::size_t(numChunks) * kGateStripes;
#pragma unroll 1
                for (std::size_t job = blockIdx.x; job < gateJobs; job += gridDim.x)
                {
                    const unsigned chIdx = static_cast<unsigned>(job / kGateStripes);
                    const unsigned firstCol = static_cast<unsigned>(job % kGateStripes) * 32u;
                    const std::uint32_t entry = a.liveTileIds[chIdx];
                    const unsigned exp = entry >> 16u;
                    const unsigned localChunk = entry & 0xffffu;
                    const unsigned g0 = static_cast<unsigned>(a.expertOffsets[exp]) + localChunk * kChunkRows;
                    const unsigned live = min(static_cast<unsigned>(a.expertCounts[exp]) - localChunk * kChunkRows, kChunkRows);
                    if (live == 1u)
                    {
                        const unsigned r0 = static_cast<unsigned>(a.groupedSlots[g0]) / kTopK;
                        megaMXFP4GateUp1(L.expertGate[exp], L.expertUp[exp], a.hiddenCodes, a.hiddenScales,
                            firstCol, L.routedOperandLimit, r0, g0, a.swigluCodes, a.swigluScales, smem.u.mx);
                    }
                    else
                    {
                        megaMXFP4GateUpImma8(L.expertGate[exp], L.expertUp[exp], a.hiddenCodes, a.hiddenScales,
                            a.groupedSlots, firstCol, L.routedOperandLimit, g0, live, a.swigluCodes, a.swigluScales, smem.u.mx);
                    }
                }
                gridSync();
            }
            else if (step == kStep_MXFP4Down)
            {
                const MegaArgs &a = *parkedArgs(smem.hdr);
                const DeviceMegaLayer &L = a.layers[parkedLayer(smem.hdr)];
                const unsigned numChunks = *a.liveTileExtent;
                constexpr unsigned kDownStripes = kHidden / 128u; // 32
                const std::size_t downJobs = std::size_t(numChunks) * kDownStripes;
#pragma unroll 1
                for (std::size_t job = blockIdx.x; job < downJobs; job += gridDim.x)
                {
                    const unsigned chIdx = static_cast<unsigned>(job / kDownStripes);
                    const unsigned firstCol128 = static_cast<unsigned>(job % kDownStripes) * 128u;
                    const std::uint32_t entry = a.liveTileIds[chIdx];
                    const unsigned exp = entry >> 16u;
                    const unsigned localChunk = entry & 0xffffu;
                    const unsigned g0 = static_cast<unsigned>(a.expertOffsets[exp]) + localChunk * kChunkRows;
                    const unsigned live = min(static_cast<unsigned>(a.expertCounts[exp]) - localChunk * kChunkRows, kChunkRows);
                    megaMXFP4Down128(L.expertDown[exp], a.swigluCodes, a.swigluScales, a.groupedWeights,
                        a.downOut, firstCol128, g0, live, smem.u.mx);
                }
                gridSync();
            }
            else if (step == kStep_SharedSwiGLU)
            {
                const MegaArgs &a = *parkedArgs(smem.hdr);
                const unsigned layer = parkedLayer(smem.hdr);
                const float limit = a.layers[layer].sharedOperandLimit;
                const unsigned N = a.requests * a.blockRows;
                const unsigned R = (layer + 1u == a.stages) ? static_cast<unsigned>(smem.hdr.M) : N;
                const unsigned tid = threadIdx.x;
                const unsigned first = blockIdx.x * kThreads + tid;
                const unsigned stride = gridDim.x * kThreads;
                const unsigned lane = tid & 31u;
                const std::size_t cells = std::size_t(R) * kSharedWidth;
                for (std::size_t k = first >> 5u; k < cells / 32u; k += stride >> 5u)
                {
                    const std::size_t i = k * 32u + lane;
                    float gVal = a.sharedGateOut[i], uVal = a.sharedUpOut[i];
                    if (limit > 0.0f)
                    {
                        device_swiglu_contract::clampOperands(gVal, uVal, limit);
                        a.sharedGateOut[i] = gVal;
                        a.sharedUpOut[i] = uVal;
                    }
                    const float sw = (gVal / (1.0f + expf(-gVal))) * uVal;
                    dense::quantizeDenseK32Warp(sw, a.denseCodes + i - lane, a.denseScales + k, lane);
                }
                gridSync();
            }
            else if (step == kStep_FfnFoldHC)
            {
                const MegaArgs &a = *parkedArgs(smem.hdr);
                const unsigned layer = parkedLayer(smem.hdr);
                const unsigned N = a.requests * a.blockRows;
                const bool lastLayer = (layer + 1u == a.stages);
                const unsigned R = lastLayer ? static_cast<unsigned>(smem.hdr.M) : N;
                const bool trimmed = lastLayer && (R < N);
                const std::size_t total = std::size_t(R) * kHidden;
                const std::size_t stride = std::size_t(gridDim.x) * kThreads;
                const std::size_t routeCap = std::size_t(R) * kTopK;
                for (std::size_t idx = std::size_t(blockIdx.x) * kThreads + threadIdx.x; idx < total; idx += stride)
                {
                    const unsigned m = static_cast<unsigned>(idx / kHidden);
                    const unsigned col = static_cast<unsigned>(idx % kHidden);
                    const int *route = a.origToGrouped + std::size_t(m) * kTopK;
                    float routedSum = 0.0f;
#pragma unroll
                    for (unsigned k = 0u; k < kTopK; ++k)
                    {
                        const int slot = route[k];
                        if (slot < -1 || (slot >= 0 && static_cast<std::size_t>(slot) >= routeCap)) __trap();
                        routedSum = device_fp32_contract::add(routedSum,
                            slot < 0 ? 0.0f : a.downOut[std::size_t(slot) * kHidden + col]);
                    }
                    a.routed[idx] = routedSum;
                    const float comb = device_fp32_contract::add(routedSum, a.shared[idx]);
                    a.combined[idx] = comb;
                    const unsigned pr = trimmed ? smem.hdr.phys[m] : m;
                    const float *postW = a.hcPost + std::size_t(m) * kHc;
                    const float *combW = a.hcComb + std::size_t(m) * (kHc * kHc);
                    float *tr = a.trunk + std::size_t(pr) * kHcWidth + col;
                    float x[kHc];
#pragma unroll
                    for (unsigned j = 0u; j < kHc; ++j) x[j] = tr[std::size_t(j) * kHidden];
#pragma unroll
                    for (unsigned k = 0u; k < kHc; ++k)
                    {
                        float y = postW[k] * comb;
#pragma unroll
                        for (unsigned j = 0u; j < kHc; ++j) y = fmaf(combW[j * kHc + k], x[j], y);
                        tr[std::size_t(k) * kHidden] = y;
                    }
                }
                gridSync();
            }

            if (threadIdx.x == 0u)
            {
                const unsigned cur = parkedStep(smem.hdr);
                if (cur == kStep_FfnFoldHC)
                {
                    const unsigned nextL = parkedLayer(smem.hdr) + 1u;
                    smem.hdr.curLayer = nextL;
                    smem.hdr.curStep = (nextL < parkedArgs(smem.hdr)->stages) ? kStep_MixPreAttn : kStep_MixExit;
                }
                else
                {
                    smem.hdr.curStep = cur + 1u;
                }
            }
            __syncthreads();
        }

        // Phase 4b: Exit HC Read + OutputNorm (M compact rows, outside layer loop)
        {
            const MegaArgs &a = *parkedArgs(smem.hdr);
            const unsigned N = a.requests * a.blockRows;
            const unsigned M = smem.hdr.M;
            const std::uint8_t *physMap = M < N ? smem.hdr.phys : nullptr;
            publishMegaHCRead<true>(a.trunk, a.headMixOut, a.hcHeadScale, a.hcHeadBase, a.outputNorm,
                a.normEps, a.hcEps, a.sinkhornIters, a.headRaw, a.normalized, nullptr, nullptr,
                M, physMap, smem.u.hcRead);
            gridSync();
        }

        // Phase 5: Single-Pass DraftHead (M compact rows in ONE HBM weight pass!)
        if constexpr (Q6KHead)
            phase5HeadQ6K(smem.hdr, smem.u.q6Head);
        else
            phase5HeadInt8Plane(*parkedArgs(smem.hdr), smem.hdr.M, smem.u.int8Head);

        // Phase 6: L2-Resident INT8 Markov (maxK hops) + Parallel Confidence (M rows)
        phase6MarkovAndConfidence(smem.hdr, smem.u.markov);
    }
} // namespace

struct CUDADSparkMegakernelProgram::Impl
{
    const MegaArgs *deviceArgs;
    NativeCooperativeKernelAdmission native;
    unsigned blocks;
};

CUDADSparkMegakernelProgram::CUDADSparkMegakernelProgram(std::shared_ptr<const Impl> impl)
    : impl_(std::move(impl)) {}

std::size_t CUDADSparkMegakernelProgram::deviceLayerBankBytes(std::size_t stages) noexcept
{
    const std::size_t layersBytes = ((stages * sizeof(DeviceMegaLayer) + 15u) / 16u) * 16u;
    return layersBytes + sizeof(MegaArgs);
}

std::size_t CUDADSparkMegakernelProgram::headActStorageBytes(int maxRows) noexcept
{
    const std::size_t banks = maxRows > 0 ? static_cast<std::size_t>((maxRows + 7) / 8) : 1u;
    return banks * (128u * 32u * sizeof(uint2) + 128u * 8u * sizeof(float));
}

std::size_t CUDADSparkMegakernelProgram::liveTileCapacity(int maxSlots, int experts) noexcept
{
    if (maxSlots <= 0 || experts <= 0) return 0u;
    return std::min<std::size_t>(static_cast<std::size_t>(maxSlots),
        static_cast<std::size_t>(experts) + (static_cast<std::size_t>(maxSlots) + 7u) / 8u);
}

bool CUDADSparkMegakernelProgram::supportsEmbeddingFormat(TensorType type) noexcept
{
    return type == TensorType::Q6_K || type == TensorType::Q8_0 ||
        type == TensorType::BF16 || type == TensorType::FP16 || type == TensorType::FP32;
}

CUDADSparkMegakernelProgram CUDADSparkMegakernelProgram::prepare(DeviceId device,
    const CUDADSparkMegaBinding &b, std::uint64_t workspaceGeneration, void *stream)
{
    const auto require = [](bool ok, const char *why) {
        if (!ok) throw std::invalid_argument(std::string("DeepSeek-V4 DSpark megakernel: ") + why);
    };
    const auto cudaStream = static_cast<cudaStream_t>(stream);
    require(device.is_cuda() && cudaStream && cudaStream != cudaStreamLegacy && cudaStream != cudaStreamPerThread,
        "requires admitted CUDA device and explicit stream");
    require(b.stages > 0 && static_cast<std::size_t>(b.stages) <= kDSparkMegaMaxStages &&
        b.blockRows > 0 && b.blockRows <= kDSparkMegaMaxBlockRows &&
        b.requests > 0 && b.requests <= kDSparkMegaMaxRequests &&
        b.proposals > 0 && b.proposals <= b.blockRows &&
        b.hidden == static_cast<int>(kHidden) && b.hc == static_cast<int>(kHc) && b.hcMix == static_cast<int>(kHcMix) &&
        b.queryRank == static_cast<int>(kQueryRank) && b.heads == static_cast<int>(kHeads) &&
        b.kvFormat.headDim == static_cast<int>(kHeadDim) && b.kvFormat.ropeDim == static_cast<int>(kRopeDim) &&
        b.rope.ropeDim == static_cast<int>(kRopeDim) && b.kvFormat.valid() &&
        b.outputGroups == static_cast<int>(kOutGroups) && b.outputRank == static_cast<int>(kOutRank) &&
        b.sharedWidth == static_cast<int>(kSharedWidth) && b.expertWidth == static_cast<int>(kExpertWidth) &&
        b.experts == static_cast<int>(kExperts) && b.topK == static_cast<int>(kTopK) &&
        b.markovRank == static_cast<int>(kMarkovRank) && b.window == static_cast<int>(kWindow) &&
        b.vocab >= 32768 && (b.vocab % 64) == 0 && b.supportStride > 0 && b.supportStride <= b.vocab &&
        b.contextLimit >= b.blockRows && b.noiseToken >= 0 && b.noiseToken < b.vocab &&
        b.normEps > 0.f && b.hcEps > 0.f && std::isfinite(b.routeScale) && b.routeScale > 0.f,
        "unsupported DSpark geometry for single-launch megakernel");
    require(b.committedFrontier && b.anchor && b.committedFrontier != b.anchor &&
        (b.requests == 1 || b.seat != nullptr), "missing serving controls");
    require(b.embeddingSource && supportsEmbeddingFormat(b.embeddingType), "unsupported embedding format");
    std::size_t embStride = 0u;
    if (b.embeddingType == TensorType::Q6_K || b.embeddingType == TensorType::Q8_0)
    {
        const auto expected = NativeEmbeddingLayout::forSource(b.embeddingType, static_cast<std::size_t>(b.vocab), b.hidden);
        require(b.embeddingLayout == expected, "embedding layout mismatch");
        embStride = b.embeddingLayout.row_stride_bytes;
    }
    else
        embStride = static_cast<std::size_t>(b.hidden) * (b.embeddingType == TensorType::FP32 ? sizeof(float) : sizeof(std::uint16_t));

    require(b.hcHeadFn && b.hcHeadScale && b.hcHeadBase && b.outputNorm &&
        b.markovW1 && (b.markovW1Type == TensorType::BF16 || b.markovW1Type == TensorType::FP32) &&
        b.markovW2Plane.codes && b.markovW2Plane.scales && b.markovW2Plane.first == 0 &&
        b.markovW2Plane.columns == b.vocab && b.markovW2Plane.width == static_cast<int>(kMarkovRank) &&
        b.confidenceWeight && (b.confidenceFormat == WeightFormat::BF16 || b.confidenceFormat == WeightFormat::FP32),
        "incomplete exit/Markov/confidence weights");

    const std::size_t maxRows = static_cast<std::size_t>(b.requests * b.blockRows);
    const std::size_t maxSlots = maxRows * kTopK;
    require(b.positions && b.tokens && b.embedding && b.trunk && b.hcMixOut && b.hcPost && b.hcComb &&
        b.normalized && b.queryRankOut && b.query && b.kv && b.attn && b.outRank && b.out &&
        b.routeIds && b.routeWeights && b.routed && b.shared && b.combined && b.sharedGateOut &&
        b.sharedUpOut && b.headMixOut && b.headRaw && b.logits && b.markovW1Out && b.markovBiasOut &&
        b.confInput && b.confidence && b.support && b.proposal && b.probability,
        "missing activation roots");
    require(b.denseCodes.size() >= maxRows * kOutWidth && b.denseScales.size() >= maxRows * (kOutWidth / 32u) &&
        b.hiddenCodes.size() >= maxRows * kHidden && b.hiddenScales.size() >= maxRows * (kHidden / 32u) &&
        reinterpret_cast<std::uintptr_t>(b.denseCodes.data()) % 16u == 0u &&
        reinterpret_cast<std::uintptr_t>(b.hiddenCodes.data()) % 16u == 0u &&
        b.routerLogits.size() >= maxRows * kExperts &&
        b.expertCounts.size() >= kExperts && b.expertOffsets.size() >= kExperts &&
        b.origToGrouped.size() >= maxSlots && b.groupedSlots.size() >= maxSlots &&
        b.groupedWeights.size() >= maxSlots &&
        b.swigluCodes.size() >= maxSlots * kExpertWidth && b.swigluScales.size() >= maxSlots * (kExpertWidth / 32u) &&
        b.downOut.size() >= maxSlots * kHidden &&
        b.liveTileIds.size() >= liveTileCapacity(static_cast<int>(maxSlots), b.experts) &&
        b.liveTileExtent.size() >= 1u &&
        b.deviceLayerBank.size() >= deviceLayerBankBytes(static_cast<std::size_t>(b.stages)) &&
        reinterpret_cast<std::uintptr_t>(b.deviceLayerBank.data()) % 16u == 0u,
        "insufficient serial workspace capacity");

    bk::ResidentBK64Projection headQ6{};
    std::int8_t *headActCodes = nullptr;
    float *headActScales = nullptr;
    if (b.headIsQ6K)
    {
        require(b.headQ6.valid() && b.headQ6.codebook_id == kQ6_K && b.headQ6.n == b.vocab && b.headQ6.k == static_cast<int>(kHidden) &&
            (b.vocab % 256) == 0 && (reinterpret_cast<std::uintptr_t>(b.headQ6.payload) & 15u) == 0u, "invalid Q6_K target LM head");
        const auto d_meta = ::llaminar2::native_quantised_scale::metadataPlanes(b.headQ6);
        require(d_meta.coded() && d_meta.secondary && d_meta.code_bit_shift == 0u && d_meta.superblock_phase == 0u,
            "Q6_K target LM head metadata layout unsupported");
        headQ6 = bk::prepareResidentBK64Projection(device, b.headQ6, b.logits);
        require(headQ6.orderedReducer != 0 && headQ6.serial.count > 0, "Q6_K LM head missing canonical M1 schedule");
    }
    else
    {
        require(b.headPlane.codes && b.headPlane.scales && b.headPlane.first == 0 &&
            b.headPlane.columns == b.vocab && b.headPlane.width == static_cast<int>(kHidden) &&
            b.headActStorage.size() >= headActStorageBytes(static_cast<int>(maxRows)) &&
            reinterpret_cast<std::uintptr_t>(b.headActStorage.data()) % 16u == 0u,
            "invalid INT8 head plane or activation storage");
        const std::size_t banks = (maxRows + 7u) / 8u;
        headActCodes = reinterpret_cast<std::int8_t *>(b.headActStorage.data());
        headActScales = reinterpret_cast<float *>(b.headActStorage.data() + banks * 128u * 32u * sizeof(uint2));
    }

    auto prepareQ8 = [&](const DeviceNativeQuantisedMatrixDesc &desc, float *dst, int n, int k) -> bk::ResidentBK64Projection {
        require(desc.valid() && desc.codebook_id == kQ8_0 && desc.arithmeticPolicyCodebookId() == kQ8_0 &&
            desc.n == n && desc.k == k && (n % 16) == 0 && bk::canUseResidentQ8Tile(desc) && desc.scales != nullptr &&
            (reinterpret_cast<std::uintptr_t>(desc.payload) & 15u) == 0u,
            "expected 16B-aligned Q8_0 dense matrix");
        return bk::prepareResidentBK64Projection(device, desc, dst);
    };

    std::vector<DeviceMegaLayer> hostLayers(static_cast<std::size_t>(b.stages));
    for (int s = 0; s < b.stages; ++s)
    {
        const auto &src = b.layers[s];
        require(src.hcAttnFn && src.hcAttnScale && src.hcAttnBase && src.attnNorm && src.queryANorm &&
            src.kvNorm && src.attnSinks && src.outA && (reinterpret_cast<std::uintptr_t>(src.outA) % 16u == 0u) &&
            src.hcFfnFn && src.hcFfnScale && src.hcFfnBase && src.ffnNorm && src.routerBf16 && src.routerBias &&
            src.expertGate && src.expertUp && src.expertDown && src.ring,
            "incomplete layer weights or ring");
        hostLayers[static_cast<std::size_t>(s)] = DeviceMegaLayer{
            .hcAttnFn = src.hcAttnFn, .hcAttnScale = src.hcAttnScale, .hcAttnBase = src.hcAttnBase,
            .attnNorm = src.attnNorm, .queryANorm = src.queryANorm, .kvNorm = src.kvNorm, .attnSinks = src.attnSinks,
            .queryA = prepareQ8(src.queryA, b.queryRankOut, static_cast<int>(kQueryRank), static_cast<int>(kHidden)),
            .kv = prepareQ8(src.kv, b.kv, static_cast<int>(kHeadDim), static_cast<int>(kHidden)),
            .queryB = prepareQ8(src.queryB, b.query, static_cast<int>(kHeads * kHeadDim), static_cast<int>(kQueryRank)),
            .outA = src.outA,
            .outB = prepareQ8(src.outB, b.out, static_cast<int>(kHidden), static_cast<int>(kOutWidth)),
            .hcFfnFn = src.hcFfnFn, .hcFfnScale = src.hcFfnScale, .hcFfnBase = src.hcFfnBase,
            .ffnNorm = src.ffnNorm, .routerBf16 = static_cast<const __nv_bfloat16 *>(src.routerBf16), .routerBias = src.routerBias,
            .sharedGate = prepareQ8(src.sharedGate, b.sharedGateOut, static_cast<int>(kSharedWidth), static_cast<int>(kHidden)),
            .sharedUp = prepareQ8(src.sharedUp, b.sharedUpOut, static_cast<int>(kSharedWidth), static_cast<int>(kHidden)),
            .sharedDown = prepareQ8(src.sharedDown, b.shared, static_cast<int>(kHidden), static_cast<int>(kSharedWidth)),
            .sharedOperandLimit = src.sharedOperandLimit,
            .expertGate = src.expertGate, .expertUp = src.expertUp, .expertDown = src.expertDown,
            .routedOperandLimit = src.routedOperandLimit, .ring = src.ring};
    }

    const void *entry = b.headIsQ6K
        ? reinterpret_cast<const void *>(draftDSparkMegakernel<true>)
        : reinterpret_cast<const void *>(draftDSparkMegakernel<false>);
    auto native = Boundary::prepare(device, entry, kThreads, 0u, workspaceGeneration);
    const std::size_t perReqPartials = std::min(b.partialIds.size(), b.partialValues.size()) / static_cast<std::size_t>(b.requests);
    const unsigned blocks = static_cast<unsigned>(std::min<std::size_t>(native.maximumGrid(), perReqPartials));
    require(blocks > 0u, "insufficient Markov partial buffer for cooperative grid");

    const MegaArgs args{
        .layers = reinterpret_cast<const DeviceMegaLayer *>(b.deviceLayerBank.data()),
        .stages = static_cast<unsigned>(b.stages),
        .blockRows = static_cast<unsigned>(b.blockRows),
        .requests = static_cast<unsigned>(b.requests),
        .proposals = static_cast<unsigned>(b.proposals),
        .contextLimit = b.contextLimit,
        .vocab = b.vocab,
        .noiseToken = b.noiseToken,
        .supportStride = b.supportStride,
        .sinkhornIters = b.sinkhornIters,
        .normEps = b.normEps,
        .hcEps = b.hcEps,
        .routeScale = b.routeScale,
        .attnScale = 1.0f / std::sqrt(static_cast<float>(kHeadDim)),
        .kvFormat = b.kvFormat,
        .rope = b.rope,
        .committedFrontier = b.committedFrontier,
        .anchor = b.anchor,
        .seat = b.seat,
        .servingWindow = b.servingWindow,
        .embeddingSource = b.embeddingSource,
        .embeddingType = b.embeddingType,
        .embeddingRowStride = embStride,
        .hcHeadFn = b.hcHeadFn,
        .hcHeadScale = b.hcHeadScale,
        .hcHeadBase = b.hcHeadBase,
        .outputNorm = b.outputNorm,
        .headQ6 = headQ6,
        .headPlane = b.headPlane,
        .markovW1 = b.markovW1,
        .markovW1Type = b.markovW1Type,
        .markovW1Stride = static_cast<std::size_t>(kMarkovRank) * (b.markovW1Type == TensorType::BF16 ? sizeof(std::uint16_t) : sizeof(float)),
        .markovW2Plane = b.markovW2Plane,
        .confidenceWeight = b.confidenceWeight,
        .confidenceFormat = b.confidenceFormat,
        .positions = b.positions,
        .tokens = b.tokens,
        .embedding = b.embedding,
        .trunk = b.trunk,
        .hcMixOut = b.hcMixOut,
        .hcPost = b.hcPost,
        .hcComb = b.hcComb,
        .normalized = b.normalized,
        .queryRankOut = b.queryRankOut,
        .query = b.query,
        .kv = b.kv,
        .attn = b.attn,
        .outRank = b.outRank,
        .out = b.out,
        .routeIds = b.routeIds,
        .routeWeights = b.routeWeights,
        .routed = b.routed,
        .shared = b.shared,
        .combined = b.combined,
        .sharedGateOut = b.sharedGateOut,
        .sharedUpOut = b.sharedUpOut,
        .headMixOut = b.headMixOut,
        .headRaw = b.headRaw,
        .logits = b.logits,
        .markovW1Out = b.markovW1Out,
        .markovBiasOut = b.markovBiasOut,
        .confInput = b.confInput,
        .confidence = b.confidence,
        .support = b.support,
        .proposal = b.proposal,
        .probability = b.probability,
        .denseCodes = b.denseCodes.data(),
        .denseScales = b.denseScales.data(),
        .hiddenCodes = b.hiddenCodes.data(),
        .hiddenScales = b.hiddenScales.data(),
        .routerLogits = b.routerLogits.data(),
        .expertCounts = b.expertCounts.data(),
        .expertOffsets = b.expertOffsets.data(),
        .origToGrouped = b.origToGrouped.data(),
        .groupedSlots = b.groupedSlots.data(),
        .groupedWeights = b.groupedWeights.data(),
        .swigluCodes = b.swigluCodes.data(),
        .swigluScales = b.swigluScales.data(),
        .downOut = b.downOut.data(),
        .liveTileIds = b.liveTileIds.data(),
        .liveTileExtent = b.liveTileExtent.data(),
        .partialIds = b.partialIds.data(),
        .partialValues = b.partialValues.data(),
        .headActCodes = headActCodes,
        .headActScales = headActScales};

    // Upload immutable layer descriptor table + MegaArgs struct once during cold prepareGraphLaunch (never during capture/replay!).
    const std::size_t layersBytes = ((hostLayers.size() * sizeof(DeviceMegaLayer) + 15u) / 16u) * 16u;
    std::vector<std::byte> hostBank(layersBytes + sizeof(MegaArgs));
    std::memcpy(hostBank.data(), hostLayers.data(), hostLayers.size() * sizeof(DeviceMegaLayer));
    std::memcpy(hostBank.data() + layersBytes, &args, sizeof(MegaArgs));
    const cudaError_t cpErr = cudaMemcpyAsync(b.deviceLayerBank.data(), hostBank.data(),
        hostBank.size(), cudaMemcpyHostToDevice, cudaStream);
    if (cpErr != cudaSuccess)
        throw std::runtime_error(std::string("DeepSeek-V4 DSpark megakernel: device bank upload failed: ") + cudaGetErrorString(cpErr));

    const auto *deviceArgs = reinterpret_cast<const MegaArgs *>(b.deviceLayerBank.data() + layersBytes);
    return CUDADSparkMegakernelProgram(std::make_shared<const Impl>(Impl{deviceArgs, native, blocks}));
}

void CUDADSparkMegakernelProgram::record(void *stream, std::uint64_t workspaceGeneration) const
{
    if (!impl_) throw std::logic_error("DeepSeek-V4 DSpark megakernel requires cold native admission");
    auto *deviceArgs = impl_->deviceArgs;
    void *params[]{&deviceArgs};
    Boundary::launch(impl_->native, params, impl_->blocks, stream, workspaceGeneration);
}

std::uint64_t CUDADSparkMegakernelProgram::captureIdentity() const noexcept
{
    auto h = reinterpret_cast<std::uintptr_t>(impl_->native.function());
    const auto mix = [&](std::uint64_t v) { h = (h ^ v) * 1099511628211ULL; };
    mix(reinterpret_cast<std::uintptr_t>(impl_->deviceArgs));
    mix(impl_->blocks);
    mix(impl_->native.maximumGrid());
    mix(impl_->native.threads());
    mix(impl_->native.generation());
    return h;
}
} // namespace llaminar2::deepseek4::cuda
