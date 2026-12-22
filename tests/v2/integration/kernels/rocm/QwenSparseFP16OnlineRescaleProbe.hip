/**
 * @file QwenSparseFP16OnlineRescaleProbe.hip
 * @brief Test-owned evaluator witness using the production helper and HIP flags.
 *
 * Linked only into the existing ROCm native test/perf executables. The serving
 * core exports no experiment entry and no runtime execution policy is added.
 */
#include "QwenSparseFP16OnlineRescaleProbe.h"
#include "kernels/qwen4exp/QwenSparseAttention.h"
#include "kernels/qwen4exp/QwenSparseGPU.cuh"
#include "kernels/rocm/attention/ROCmQwenSparseOnlineRescale.cuh"
#include <stdexcept>
namespace llaminar2::qwen4exp::online_rescale_trial
{
namespace
{
/**
 * @brief Compare scale programs through one shared compiled arithmetic suffix.
 * @details Adjacent threads own old/new sides of the same immutable record.
 * The old probe duplicated denominator expressions, allowing two equivalent
 * multiplies with two NaN operands to choose different payloads after register
 * operand commutation. One unbranched suffix isolates the scales under test;
 * every side still publishes and compares all original FP32 words strictly.
 */
__global__ void onlineRescaleEvaluatorWitness(const Input *input,Output *output,int count)
{
    const int thread=static_cast<int>(threadIdx.x);
    const int index=thread/2;
    const int side=thread&1;
    if (index>=count) return;
    const auto value=input[index];
    const float next=fmaxf(value.maximum,value.tile_maximum);
    rocm_sparse_detail::SparseHalfOnlineScales scales;
    if (side==1)
        scales=rocm_sparse_detail::sparseHalfOnlineScales(
            value.maximum,value.tile_maximum,value.denominator,next);
    else
        scales={value.denominator == 0.0f ? 0.0f : expf(value.maximum-next),
                expf(value.tile_maximum-next)};

    // Both sides execute these same source operations and compiled operand
    // ordering. No FMA/multiply is removed, duplicated or made noinline.
    const float total=fmaf(value.total,scales.previous,value.weighted*scales.tile);
    const float denominator=fmaf(value.denominator,scales.previous,value.tile_denominator*scales.tile);

    auto& result=output[index];
    // Dynamic indexing into an actual typed array keeps a single store suffix.
    // Adjacent threads own different SideResult objects; no struct-as-float
    // pointer arithmetic, overlapping stores or old/new store branch exists.
    result.sides[side]={scales.previous,scales.tile,total,denominator};
    if (side==0)
    {
        result.next_maximum=next;
        result.zero_exponential=expf(value.zero);
    }
}
}
const void *evaluatorFunction() noexcept
{
    return reinterpret_cast<const void *>(onlineRescaleEvaluatorWitness);
}
void evaluate(const Input *input,Output *output,int count,hipStream_t stream)
{
    if (!stream || stream==hipStreamLegacy || stream==hipStreamPerThread)
        throw std::invalid_argument("Online-rescale witness requires an exact nondefault stream");
    if (!input || !output || count<=0 || count>256)
        throw std::invalid_argument("Online-rescale witness requires1..256 persistent records");
    const auto begin=reinterpret_cast<std::uintptr_t>(input);
    const auto end=reinterpret_cast<std::uintptr_t>(output);
    const auto inputBytes=std::size_t(count)*sizeof(Input),outputBytes=std::size_t(count)*sizeof(Output);
    if (begin%alignof(Input) || end%alignof(Output) ||
        inputBytes>UINTPTR_MAX-begin || outputBytes>UINTPTR_MAX-end ||
        !(begin+inputBytes<=end || end+outputBytes<=begin))
        throw std::invalid_argument("Online-rescale witness has overlapping or invalid record extents");
    onlineRescaleEvaluatorWitness<<<dim3(1),dim3(512),0,stream>>>(input,output,count);
    const auto status=hipGetLastError();
    if (status!=hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}

namespace
{
struct RunningAnchorCase
{
    float running_max;
    float running_denom;
    float tile_max;
    int tile_tokens;
    std::uint8_t mode;
};
struct RunningAnchorResult
{
    std::uint32_t expected_denom_bits;
    std::uint32_t skipped_denom_bits;
    std::uint16_t max_half_weight_bits;
    std::uint8_t decision;
};
__global__ void runningAnchorSkipWitnessKernel(
    const RunningAnchorCase *cases, RunningAnchorResult *results, int count)
{
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= count) return;
    const auto c = cases[idx];
    const auto mode = static_cast<rocm_sparse_detail::RunningAnchorFP16Mode>(c.mode);
    const auto skip = rocm_sparse_detail::classifyRunningAnchorTileSkip(
        c.tile_max, c.running_max, c.running_denom, c.tile_tokens, mode);

    // Evaluate actual GPU compiled expf + FP16 conversion + 6-level sum at running anchor.
    const float w = expf(c.tile_max - c.running_max);
    float packed_in = w;
    if (mode == rocm_sparse_detail::RunningAnchorFP16Mode::GradualClassic2m7)
        packed_in = w * 0.0078125f;
    std::uint16_t hbits = __half_as_ushort(__float2half_rn(packed_in));
    if (mode == rocm_sparse_detail::RunningAnchorFP16Mode::PostRoundFTZ && (hbits & 0x7c00u) == 0u)
        hbits = 0u;

    // 6-level pairwise sum of tile_tokens equal peak exponentials (worst-case upper mass).
    float mass = 0.0f;
    for (int t = 0; t < c.tile_tokens; ++t) mass += w;
    const float full_denom = c.running_denom + mass;
    const float skip_denom = (skip == rocm_sparse_detail::RunningAnchorTileSkip::SkipFull)
        ? c.running_denom : full_denom;

    results[idx] = {
        __float_as_uint(full_denom),
        __float_as_uint(skip_denom),
        hbits,
        static_cast<std::uint8_t>(skip)
    };
}
} // namespace

void runRunningAnchorSkipProbe(
    const void *cases_dev, void *results_dev, int count, hipStream_t stream)
{
    if (!stream || stream == hipStreamLegacy || stream == hipStreamPerThread)
        throw std::invalid_argument("Running-anchor probe requires exact nondefault stream");
    if (!cases_dev || !results_dev || count <= 0 || count > 8192)
        throw std::invalid_argument("Running-anchor probe requires 1..8192 records");
    const unsigned blocks = static_cast<unsigned>((count + 255) / 256);
    runningAnchorSkipWitnessKernel<<<dim3(blocks), dim3(256), 0, stream>>>(
        static_cast<const RunningAnchorCase *>(cases_dev),
        static_cast<RunningAnchorResult *>(results_dev),
        count);
    const auto status = hipGetLastError();
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}

void launchSharedKVFixedFP32Attention(const QwenSparseAttention &p, int group_heads, hipStream_t stream)
{
    if (!stream || stream == hipStreamLegacy || stream == hipStreamPerThread)
        throw std::invalid_argument("Shared-KV FixedFP32 probe requires exact nondefault stream");
    validateQwenSparseAttention(p);
    if (!p.gpu_partials || p.kv.keys.codec != TensorType::FP16 || p.kv.values.codec != TensorType::FP16)
        throw std::invalid_argument("Shared-KV FixedFP32 probe requires native FP16 KV and admitted partials");
    auto dispatch = [&]<int GH>() {
        const int headGroups = (p.query_head_start % GH + p.query_heads + GH - 1) / GH;
        const dim3 grid(p.row_capacity, headGroups, QwenSparsePartitions);
        if (p.kv.key_policy.transformsOnRead())
            rocm_sparse_detail::selectedAttentionPartitionsSharedKV<TensorType::FP16, TensorType::FP16, true, GH><<<grid, 256, 0, stream>>>(p);
        else
            rocm_sparse_detail::selectedAttentionPartitionsSharedKV<TensorType::FP16, TensorType::FP16, false, GH><<<grid, 256, 0, stream>>>(p);
    };
    if (group_heads == 4) dispatch.template operator()<4>();
    else if (group_heads == 6) dispatch.template operator()<6>();
    else if (group_heads == 12) dispatch.template operator()<12>();
    else throw std::invalid_argument("Shared-KV probe requires group_heads in {4, 6, 12}");
    auto status = hipGetLastError();
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
    rocm_sparse_detail::reduceAttentionPartitions<TensorType::FP16><<<dim3(p.row_capacity, p.query_heads), 256, 0, stream>>>(p);
    status = hipGetLastError();
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
}
