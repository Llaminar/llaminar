/**
 * @file CUDARetainedGroupedFFNBody.cu.inc
 * @brief CUDA grouped packet math with device-sized grids and no global Gate/Up partials.
 *
 * One CTA owns a complete 32-column packet and all of its serial K partitions.
 * It folds them in place and publishes Q8 directly to the corresponding Down
 * row. The original canonical consumer owns route reduction and any transport.
 */

#if CUDART_VERSION >= 12080
    constexpr int retained_grouped_down_cols = 16;
    constexpr int retained_grouped_down_half_warps = 10;
    constexpr int retained_grouped_down_threads =
        retained_grouped_down_cols * retained_grouped_down_half_warps; // 160 threads (5 warps)
    static_assert(kQFNDecodeGateUpK % retained_grouped_down_cols == 0);

    /**
     * @brief Apply one device-owned live count to both arithmetic phases.
     * @param gate_up Node that publishes Q8 packets.
     * @param down Node that consumes the published packets.
     * @param count Original device plan's live row count.
     * @param capacity Admitted capacity used only to validate the plan.
     * @param packets Complete Gate/Up output packets per compact row.
     */
    __global__ void sizeRetainedQFNGroupedFFN(cudaGraphDeviceNode_t gate_up, cudaGraphDeviceNode_t down,
        const int32_t* count, int32_t capacity, int packets)
    {
        const int live = *count;
        if (live < 0 || live > capacity)
            __trap();
        if (live &&
            (cudaGraphKernelNodeSetGridDim(gate_up, dim3(packets, live)) != cudaSuccess ||
             cudaGraphKernelNodeSetGridDim(down,
                 dim3(kQFNDecodeGateUpK / retained_grouped_down_cols, live)) != cudaSuccess))
            __trap();
        if (cudaGraphKernelNodeSetEnabled(gate_up, live != 0) != cudaSuccess ||
            cudaGraphKernelNodeSetEnabled(down, live != 0) != cudaSuccess)
            __trap();
    }

    /**
     * @brief Publish one serial-order SwiGLU packet using only CTA-local FP32 partials.
     * @tparam Codebook Prepared physical Gate/Up decoder.
     * @tparam Width Exact local FFN width.
     * @param rows Prevalidated compact local work supplied by the device plan.
     */
    template<uint8_t Codebook, int Width>
    __global__ __launch_bounds__(kThreads) void retainedQFNGroupedGateUp(
        const llaminar2::cuda::moe::RetainedGroupedFFNRow* __restrict__ rows)
    {
        constexpr int partitions = llaminar2::CUDAMoEBatchInvariantPolicy::gate_up_k_partitions;
        __shared__ float partials[2 * partitions][32];
        const auto& row = rows[blockIdx.y];
        retainedGateUpPacket<Codebook, Width>(row.weights, blockIdx.x, row.down_codes, row.down_scales,
            row.input_codes, row.input_scales, partials);
    }

    /**
     * @brief Cooperative 16-column x 10-half-warp K-split Down tile matching exact serial order.
     *
     * Launches `2560 / 16 = 160` CTAs per live row (saturating all 82 SMs even at `live == 1`)
     * while evaluating up to 10 K-partitions concurrently via the exact canonical `DecodeK32`
     * (direct routed) / `PartitionPartial` (split-K) decoders and folding in exact ascending
     * `moe_accumulate_rn` order with zero register spills across all 19 codebooks.
     *
     * @tparam Codebook Prepared physical Down decoder.
     * @tparam Width Exact local source width.
     * @tparam Role Original routed or shared Down arithmetic.
     * @param rows Prevalidated compact work after its Q8 packet producer.
     */
    template<uint8_t Codebook, int Width, llaminar2::cuda::moe::RetainedGroupedFFNRole Role>
    __global__ __launch_bounds__(retained_grouped_down_threads, 4) void retainedQFNGroupedDown(
        const llaminar2::cuda::moe::RetainedGroupedFFNRow* __restrict__ rows)
    {
        constexpr int kBlocks = Width / 32;
        constexpr int kPartitions = llaminar2::CUDAMoEBatchInvariantPolicy::down_k_partitions;
        constexpr bool kDirect =
            (Role == llaminar2::cuda::moe::RetainedGroupedFFNRole::Routed) && (kBlocks <= kPartitions);
        constexpr int kBlocksPerPart = kDirect ? 1 : ((kBlocks + kPartitions - 1) / kPartitions);
        constexpr int kActiveParts = kDirect ? kBlocks : ((kBlocks + kBlocksPerPart - 1) / kBlocksPerPart);
        constexpr auto kOrder = kDirect ? NativeMoEDotOrder::DecodeK32 : NativeMoEDotOrder::PartitionPartial;

        const unsigned half_warp = threadIdx.x >> 4; // 0..9
        const unsigned half_lane = threadIdx.x & 15u;
        const auto& row = rows[blockIdx.y];
        const int column = static_cast<int>(blockIdx.x * retained_grouped_down_cols + half_lane);

        __shared__ float part_vals[kActiveParts][retained_grouped_down_cols];
        for (int p = static_cast<int>(half_warp); p < kActiveParts; p += retained_grouped_down_half_warps)
        {
            const int b_start = p * kBlocksPerPart;
            const int b_end = min(kBlocks, b_start + kBlocksPerPart);
            part_vals[p][half_lane] =
                native_quantised_dot_admitted_range<Codebook, kOrder, 0, 1>(
                    row.weights.down, column, row.down_codes, row.down_scales,
                    kQFNDecodeGateUpK, b_start, b_end);
        }
        __syncthreads();

        if (half_warp == 0u)
        {
            float value = 0.0f;
#pragma unroll
            for (int p = 0; p < kActiveParts; ++p)
                value = moe_accumulate_rn(value, part_vals[p][half_lane]);
            if constexpr (!kDirect && kActiveParts < kPartitions)
                value = moe_accumulate_rn(value, 0.0f);
            row.contribution[column] = value;
        }
    }
#endif
