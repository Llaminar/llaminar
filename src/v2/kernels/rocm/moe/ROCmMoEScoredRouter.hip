/**
 * @file ROCmMoEScoredRouter.hip
 * @brief Native launches of the DeepSeek-V4 scored router transform and route scale.
 */
#include <hip/hip_runtime.h>
#include <hip/hip_cooperative_groups.h>
#include "ROCmMoEScoredRouter.h"
#include "ROCmNativeRuntimeBankView.h"
#include "kernels/rocm/deepseek4/ROCmDeepSeekV4PostAttentionRouting.cuh"

#include <algorithm>
#include <cstdio>

namespace
{
    namespace abi = llaminar2::rocm::native_runtime_abi;
    using RuntimeView = abi::DeviceMoELayerRuntimeView;
    constexpr int kThreads = 256;
    constexpr int kExperts = static_cast<int>(abi::kDeviceMoEMaxExperts);
    constexpr int kTopK = static_cast<int>(abi::kDeviceMoEMaxTopK);

    /** @brief One CTA per possible row; only live rows are read or written. */
    template <bool Partitioned>
    __global__ __launch_bounds__(kThreads) void rocm_scored_router_logit_transform_kernel(
        float *__restrict__ logits, int rows,
        llaminar2::rocm::moe::ScoredRouterRowSelection selection,
        const std::int32_t *__restrict__ live_rows, llaminar2::DeviceRowPartition partition)
    {
        // Compact owned rows keep local logits, while hash and image routing
        // read the token at the row's original coordinate.
        const int row = static_cast<int>(blockIdx.x);
        int token_row = row;
        if constexpr (Partitioned)
        {
            const auto span = partition.resolve(rows, live_rows);
            if (row >= span.count) return;
            token_row = span.first + row;
        }
        else if (row >= (live_rows ? min(max(*live_rows, 0), rows) : rows)) return;
        __shared__ llaminar2::rocm::moe::ScoredRouterRowScratch<kExperts, kTopK, kThreads> scratch;
        llaminar2::rocm::moe::transformScoredRouterRow(
            logits + static_cast<std::size_t>(row) * selection.experts, token_row, selection, scratch);
    }

    __global__ __launch_bounds__(kThreads) void rocm_scored_route_weights_scale_kernel(
        float *__restrict__ weights, int rows, int top_k, float scale, const std::int32_t *__restrict__ live_rows)
    {
        const int live = live_rows ? min(max(*live_rows, 0), rows) : rows;
        const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (index < live * top_k) weights[index] *= scale;
    }

    __global__ __launch_bounds__(kThreads) void rocm_scored_owned_routes_scale_kernel(
        llaminar2::MoERouterSelectedRoute *__restrict__ selected, int capacity, int top_k, float scale,
        const std::int32_t *__restrict__ live_rows, llaminar2::DeviceRowPartition partition)
    {
        const int count = partition.resolve(capacity, live_rows).count;
        const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (index < count * top_k) selected[index].weight *= scale;
    }

    __global__ __launch_bounds__(kTopK) void rocm_scored_runtime_routes_scale_kernel(
        RuntimeView *__restrict__ runtime, float *legacy_weights, int top_k, float scale)
    {
        const int k = static_cast<int>(threadIdx.x);
        if (k >= top_k) return;
        runtime->topk_weights[k] *= scale;
        if (legacy_weights) legacy_weights[k] *= scale;
    }

    bool exactStream(void *stream)
    {
        return stream && stream != hipStreamLegacy && stream != hipStreamPerThread;
    }

    bool launched(const char *name)
    {
        const auto error = hipGetLastError();
        if (error == hipSuccess) return true;
        std::fprintf(stderr, "[ROCmMoE] %s launch failed: %s\n", name, hipGetErrorString(error));
        return false;
    }

    unsigned slotGrid(int slots) { return static_cast<unsigned>((slots + kThreads - 1) / kThreads); }
}

namespace llaminar2::rocm
{
    MoERouterScoredRouting scoredRouting(const MoERouterScoringPolicy &policy) noexcept
    {
        return {.enabled = !policy.isSoftmax(), .bias = policy.selection_bias, .hash_table = policy.hash_table,
            .hash_vocab = policy.hash_vocab, .token_ids = policy.token_ids, .route_scale = policy.route_scale,
            .image_bias = policy.image_bias, .image_sentinel_base = policy.image_sentinel_base,
            .image_sentinel_count = policy.image_sentinel_count};
    }

    bool transformScoredRouterLogits(float *logits, int rows, int experts, int top_k,
        const MoERouterScoredRouting &scored, const std::int32_t *live_rows,
        const DeviceRowPartition *partition, void *stream)
    {
        if (!exactStream(stream) || !logits || rows <= 0 || experts <= 0 || experts > kExperts || top_k <= 0 ||
            top_k > kTopK || top_k > experts || !scored.enabled || !scored.valid() || (partition && !live_rows))
            return false;
        const moe::ScoredRouterRowSelection selection{experts, top_k, scored.bias, scored.hash_table,
            scored.hash_vocab, scored.token_ids, scored.image_bias, scored.image_sentinel_base,
            scored.image_sentinel_count};
        (void)hipGetLastError();
        const auto native = static_cast<hipStream_t>(stream);
        if (partition)
        {
            const int owned = partition->capacityFor(rows);
            if (owned == 0) return true;
            rocm_scored_router_logit_transform_kernel<true><<<owned, kThreads, 0, native>>>(
                logits, rows, selection, live_rows, *partition);
        }
        else
            rocm_scored_router_logit_transform_kernel<false><<<rows, kThreads, 0, native>>>(
                logits, rows, selection, live_rows, DeviceRowPartition{});
        return launched("scored router transform");
    }

    bool scaleScoredRouteWeights(float *weights, int rows, int top_k, float scale,
        const std::int32_t *live_rows, void *stream)
    {
        if (!exactStream(stream) || !weights || rows <= 0 || top_k <= 0) return false;
        if (scale == 1.0f) return true;
        (void)hipGetLastError();
        rocm_scored_route_weights_scale_kernel<<<slotGrid(rows * top_k), kThreads, 0,
            static_cast<hipStream_t>(stream)>>>(weights, rows, top_k, scale, live_rows);
        return launched("scored route scale");
    }

    bool scaleScoredOwnedRoutes(MoERouterSelectedRoute *selected, int capacity, int top_k, float scale,
        const std::int32_t *live_rows, const DeviceRowPartition &partition, void *stream)
    {
        if (!exactStream(stream) || !selected || !live_rows || capacity <= 0 || top_k <= 0) return false;
        const int owned = partition.capacityFor(capacity);
        if (scale == 1.0f || owned == 0) return true;
        (void)hipGetLastError();
        rocm_scored_owned_routes_scale_kernel<<<slotGrid(owned * top_k), kThreads, 0,
            static_cast<hipStream_t>(stream)>>>(selected, capacity, top_k, scale, live_rows, partition);
        return launched("scored owned route scale");
    }

    bool scaleScoredRuntimeRoutes(DeviceMoELayerRuntime *runtime, float *legacy_weights, int top_k,
        float scale, void *stream)
    {
        if (!exactStream(stream) || !runtime || top_k <= 0 || top_k > kTopK) return false;
        if (scale == 1.0f) return true;
        (void)hipGetLastError();
        rocm_scored_runtime_routes_scale_kernel<<<1, kTopK, 0, static_cast<hipStream_t>(stream)>>>(
            reinterpret_cast<RuntimeView *>(runtime), legacy_weights, top_k, scale);
        return launched("scored runtime route scale");
    }
}
