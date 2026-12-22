/**
 * @file ROCmGemvKernel_native_quantised_small_m.hip
 * @brief ROCm NativeQuantised small-M and batched grouped verifier GEMV kernels.
 */
#include "ROCmNativeQuantisedMoEDeviceHelpers.hip.inc"
#include "kernels/rocm/gemm/ROCmQuantisedGemmWorkspaceContract.h"
#include "utils/DebugEnv.h"

LLAMINAR_DEFINE_ROCM_IQ_GRID_INIT(small_m)


/**
 * @brief Publishes one runtime verifier row from ordered split-K partials.
 *
 * Grid Y owns a bounded row worker, not an allocation-capacity row. A counted
 * replay visits only live rows by grid stride. The reducer's register state
 * and ascending-KB addition order do not depend on speculative capacity; this
 * is serial M=1's reduction applied to each row's `[KB][M][N]` partial slice.
 */
template <int TILE_N, int CPT, bool HasWork, bool Fold>
__global__ void gemv_native_quantised_reduce_small_m_kernel_t(
    const float* __restrict__ d_partial_fp32,    // [KB x M x N] partial buffer
    float* __restrict__ d_C_fp32,                // [M x N] output
    int M, int N, int kblocks, llaminar2::DeviceRowRange rows, llaminar2::ProjectionRowWork work,
    llaminar2::rocm::ROCmFP32DestinationFold destination_fold)
{
    const int n_base = blockIdx.x * TILE_N + threadIdx.x * CPT;
    // The count is borrowed once. Physical M remains the split-K plane stride
    // after a large-to-small replay; no inactive partial is read or published.
    auto rowWork=llaminar2::projectionCursorFor<HasWork>(work,rows,int(blockIdx.y),int(gridDim.y),1);
    int row,active_m;
    while(rowWork.next(row,active_m))
    {
        #pragma unroll
        for (int c = 0; c < CPT; ++c)
        {
            const int n = n_base + c;
            if (n >= N)
                continue;

            float sum = 0.0f;
            #pragma unroll 16
            for (int kb = 0; kb < kblocks; ++kb)
            {
                const size_t idx =
                    (static_cast<size_t>(kb) * static_cast<size_t>(M) +
                     static_cast<size_t>(row)) * static_cast<size_t>(N) +
                    static_cast<size_t>(n);
                sum = rocm_native_quantised_accumulate_rn(
                    sum, d_partial_fp32[idx]);
            }
            const auto index = static_cast<size_t>(row) * N + n;
            if constexpr (Fold)
                sum = destination_fold.applyUpdate(sum, d_C_fp32, index, n);
            d_C_fp32[index] = sum;
        }
    }
}

namespace
{
constexpr int kHCDownColumns = 320;
constexpr int kHCDownReduction = 10240;
constexpr int kHCDownPartitions = 16;
constexpr int kHCDownPackedBlocks = kHCDownReduction / 32;
constexpr int kHCDownWindow = kHCDownPackedBlocks / kHCDownPartitions;
constexpr int kHCDownTileRows = 4;
constexpr int kHCDownTileColumns = 32;

/** @brief Existing counted row owner and persistent prepared GEMV storage. */
struct HCDownLongKArgs
{
    const int8_t *activation;
    const uint8_t *payload;
    const uint16_t *weight_scales;
    const float *activation_scales;
    float *partials;
    llaminar2::DeviceRowRange rows;
};

/**
 * @brief Produce the original FP32 K32 × 20 terms for one [partition,row,column] tile.
 *
 * Every lane decodes one physical Q8 block, reuses it across the live row
 * tile and publishes one typed single-scale term per live row. Four lanes
 * fold those terms in increasing original block order. The unchanged public
 * reducer consumes ascending partitions with the existing physical row stride.
 */
template <int TileRows>
__global__ __launch_bounds__(kHCDownTileColumns * kHCDownWindow)
void qfn_hc_down_long_k_contributions(HCDownLongKArgs args)
{
    static_assert(TileRows == 4 || TileRows == 8, "HC-down long-K tile rows must be 4 or 8");
    const int row_base = int(blockIdx.z) * TileRows;
    const int width = min(TileRows, args.rows.activeRows() - row_base);
    if (width <= 0)
        return;

    const int thread = int(threadIdx.x);
    const int local_group = thread / kHCDownTileColumns;
    const int local_col = thread % kHCDownTileColumns;
    const int group = int(blockIdx.y) * kHCDownWindow + local_group;
    const int col = int(blockIdx.x) * kHCDownTileColumns + local_col;
    const int weight_index = group * kHCDownColumns + col;
    const auto *packed = reinterpret_cast<const int4 *>(args.payload + weight_index * 32);
    const int4 lo = packed[0], hi = packed[1];
    const int weight[] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    const float scale = __half2float(__ushort_as_half(args.weight_scales[weight_index]));
    __shared__ float terms[TileRows][kHCDownWindow][kHCDownTileColumns];
#pragma unroll
    for (int row = 0; row < TileRows; ++row)
    {
        if (row >= width)
            break;
        const int input_index = (row_base + row) * kHCDownPackedBlocks + group;
        const auto *input = reinterpret_cast<const int *>(args.activation + input_index * 32);
        int dot = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            dot = llaminar2::rocm_integer_contract::signedDot4(input[i], weight[i], dot);
        terms[row][local_group][local_col] =
            llaminar2::device_native_quantised_contract::singleScaleBlock(
                dot, scale, args.activation_scales[input_index]);
    }
    __syncthreads();

    // Each live scratch word has one writer. Inactive words remain dirty.
    if (local_group < width)
    {
        float sum = 0.0f;
#pragma unroll
        for (int group_offset = 0; group_offset < kHCDownWindow; ++group_offset)
            sum = llaminar2::device_native_quantised_contract::accumulate(
                sum, terms[local_group][group_offset][local_col]);
        const auto plane = int(blockIdx.y) * args.rows.physicalRows() + row_base + local_group;
        args.partials[plane * kHCDownColumns + col] = sum;
    }
}

/** @brief Preserve all serial-rounded terms and publish original SiLU/Q8 planes locally. */
__global__ void groupedHCDownReducePublish(
    const float* partials, float* raw, llaminar2::GPUHCDownOutputView publication)
{
    const int column = int(blockIdx.x) * 64 + int(threadIdx.x);
    const int row = int(blockIdx.y);
    if (row >= publication.rows.activeRows())
        return;
    const int offset = row * kHCDownColumns + column;
    float sum = 0.0f;
#pragma unroll
    for (int partition = 0; partition < kHCDownPartitions; ++partition)
        sum = llaminar2::device_native_quantised_contract::accumulate(
            sum, partials[partition * publication.rows.physicalRows() * kHCDownColumns + offset]);
    raw[offset] = sum;
    llaminar2::hc_down_publication::publish(sum, publication, offset);
}

} // namespace

constexpr int NATIVE_QUANTISED_SMALL_M_GRAPH_SAFE_KB_CAP =
    llaminar2::NativeQuantisedGroupedDecodePolicy::maximum_k_partitions;
constexpr int NATIVE_QUANTISED_VERIFIER_SHORT_ROWS_PER_TILE = 2;
constexpr int NATIVE_QUANTISED_VERIFIER_WIDE_ROWS_PER_TILE = 4;
constexpr int NATIVE_QUANTISED_VERIFIER_OCT_ROWS_PER_TILE = 8;

/**
 * @brief Select the measured verifier-row reuse geometry for a runtime batch.
 *
 * M<=2 retains the two-row specialization, M in [3,4] uses four rows, and M>=5
 * uses eight rows so a depth-7 (M=8) verifier reads every packed weight matrix
 * ONCE from HBM2 instead of twice while keeping exact per-row serial-M1 order.
 *
 * @param m Number of grouped verifier rows in the launch.
 * @return Compile-time kernel geometry selected by the host launch wrapper.
 */
constexpr int native_quantised_verifier_rows_per_tile(int m, int base_waves = 0, int kb = 2)
{
    if (m <= NATIVE_QUANTISED_VERIFIER_SHORT_ROWS_PER_TILE)
        return NATIVE_QUANTISED_VERIFIER_SHORT_ROWS_PER_TILE;
    if (m <= NATIVE_QUANTISED_VERIFIER_WIDE_ROWS_PER_TILE)
        return NATIVE_QUANTISED_VERIFIER_WIDE_ROWS_PER_TILE;
    // Use 8-row tiles whenever the column/K grid already saturates the GPU
    // (>= 8 waves/CU on 60 CUs, e.g. LM_HEAD & PLE_VAL), reading weights ONCE for M<=8!
    if (base_waves >= 480)
        return NATIVE_QUANTISED_VERIFIER_OCT_ROWS_PER_TILE;
    return NATIVE_QUANTISED_VERIFIER_WIDE_ROWS_PER_TILE;
}

/**
 * @brief Resolve the projection owning one captured column tile.
 * @param args Immutable ordered column intervals and borrowed operand planes.
 * @param global_tile Workgroup X coordinate in the concatenated bundle grid.
 * @return Uniform projection index; launch validation guarantees membership.
 */
__device__ __forceinline__ int native_quantised_batched_projection_for_tile(
    const NativeQuantisedSmallMBatchedArgs& args,
    int global_tile)
{
    int proj = 0;
    #pragma unroll
    for (int i = 1; i < NATIVE_QUANTISED_SMALL_M_MAX_BATCH; ++i)
    {
        if (i < args.num_projections && global_tile >= args.grid_offsets[i])
            proj = i;
    }
    return proj;
}


/**
 * @brief One resolved projection, borrowed by every physical decoder arm.
 *
 * Resolve the bundle before switching codebooks so the eight-projection
 * pointer tables need not stay live through each inlined decoder. The partial
 * pointer already names this CTA's physical K plane, never a live-row stride.
 */
struct NativeQuantisedSmallMProjection
{
    unsigned n; ///< Validated positive physical output width.
    unsigned column_base; ///< This lane's nonnegative output column, including tail lanes.
    const uint8_t* payload; ///< Borrowed packed weight blocks.
    ::llaminar2::rocm_native_metadata::MetadataPlanes meta; ///< Block metadata planes and representation.
    const float* bias; ///< Optional output bias.
    float* output; ///< This physical row tile's output.
    float* partial; ///< This CTA's split-K plane, or null for direct output.
};

/** @brief Capture-time publication contract; producers never need both destinations. */
enum class NativeQuantisedVerifierPublication : uint8_t { DirectOutput, OrderedPartial };

/**
 * @brief Resolve one lane's projection before entering a format decoder.
 * @param args Captured bundle inventory; no device allocation is performed.
 * @param projection Bundle index selected uniformly by this workgroup.
 * @param physical_m Physical scratch stride, independent of live rows.
 * @return Borrowed operands with the physical split-K plane already selected.
 */
template <int TILE_N, int CPT, NativeQuantisedVerifierPublication Publication>
__device__ __forceinline__ NativeQuantisedSmallMProjection native_quantised_resolve_small_m_projection(
    const NativeQuantisedSmallMBatchedArgs& args, int projection,
    int physical_m)
{
    const auto n = static_cast<unsigned>(args.N[projection]);
    const auto local_tile = blockIdx.x - static_cast<unsigned>(args.grid_offsets[projection]);
    float* partial = nullptr;
    float* output = nullptr;
    const float* bias = nullptr;
    if constexpr (Publication == NativeQuantisedVerifierPublication::OrderedPartial)
        partial = args.partial[projection] + static_cast<size_t>(blockIdx.y) * physical_m * n;
    else
    {
        output = args.output[projection];
        bias = args.bias[projection];
    }
    return {n, local_tile * TILE_N + threadIdx.x * CPT,
            args.payload[projection],
            ::llaminar2::rocm_native_metadata::planesFromLayout(args.scales[projection], args.mins[projection], args.emins[projection],
                              args.metadata_layout[projection]),
            bias, output, partial};
}

// Shared small-M decode helpers live in ROCmNativeQuantisedDecodeCommon.hip.inc
template <NativeQuantisedFormat FMT>
__device__ __forceinline__ void native_quantised_small_m_accumulate_row(
    float& acc,
    const int8_t* __restrict__ d_A_int8,
    const float* __restrict__ d_scale_A_blockwise,
    const int32_t* __restrict__ d_sum_A_blockwise,
    unsigned row,
    unsigned K,
    unsigned blocks_per_row,
    unsigned b,
    const int32_t* __restrict__ packed_groups,
    const uint8_t* __restrict__ payload,
    const ::llaminar2::rocm_native_metadata::StagedBlockMetadata& words)
{
    const int32_t* a4 = reinterpret_cast<const int32_t*>(
        d_A_int8 + static_cast<size_t>(row) * K + static_cast<size_t>(b) * 32);
    const float scale_ab =
        d_scale_A_blockwise[static_cast<size_t>(row) * blocks_per_row + b];
    int32_t sum_a = 0;
    if constexpr (NATIVE_QUANTISEDTraits<FMT>::is_asymmetric)
    {
        sum_a = d_sum_A_blockwise
            ? d_sum_A_blockwise[static_cast<size_t>(row) * blocks_per_row + b]
            : native_quantised_activation_sum_a<FMT>(a4);
    }
    native_quantised_small_m_accumulate_decoded_block_bits<FMT>(acc, a4, packed_groups, payload,
        words.primary, words.secondary, words.emin, scale_ab, sum_a);
}


/**
 * @brief Decode-equivalent batched small-M GEMV body that shares weight decode across rows.
 *
 * The row-parallel verifier kernel assigns one workgroup row to each verifier
 * row, which preserves the serial decode order but decodes the same packed
 * weight block once per row.  For MTP verifier economics that is the wrong
 * tradeoff on wide projections: dequantization is a material part of the
 * cost, and grouped verifier execution should amortize it across the complete
 * four-row production transaction.
 *
 * This body keeps the same per-row FP32 accumulation order as serial decode:
 * each row sees blocks in increasing `b` order, and split-K partials are
 * reduced by the existing reducer.  The only difference is that each output
 * lane decodes one weight block and then accumulates all verifier rows before
 * moving to the next block.
 */
template <int TILE_N, int CPT, int ROWS_PER_TILE, NativeQuantisedFormat FMT,
          NativeQuantisedVerifierPublication Publication>
__device__ __forceinline__ void gemv_native_quantised_small_m_batched_shared_tile(
    const int8_t* __restrict__ d_A_int8,                // [M x K]
    const float* __restrict__ d_scale_A_blockwise,      // [M x blocks_per_row]
    const int32_t* __restrict__ d_sum_A_blockwise,      // Required [M x blocks_per_row]
    NativeQuantisedSmallMProjection projection,
    unsigned K,
    unsigned partition_blocks,
    unsigned active_m,
    unsigned row_base,
    const float* resolved_bias)
{
    static_assert(CPT == 1 || CPT == 2, "native-quantised small-M supports CPT in {1,2}");
    static_assert(
        ROWS_PER_TILE == NATIVE_QUANTISED_VERIFIER_SHORT_ROWS_PER_TILE ||
            ROWS_PER_TILE == NATIVE_QUANTISED_VERIFIER_WIDE_ROWS_PER_TILE ||
            ROWS_PER_TILE == NATIVE_QUANTISED_VERIFIER_OCT_ROWS_PER_TILE,
        "native-quantised verifier row tile must be one of the measured geometries");
    static_assert(NATIVE_QUANTISEDGroupedMoESupported<FMT>::value,
                  "small-M native-quantised requires a supported native-quantised format");

    const unsigned N = projection.n;
    const unsigned n_base = projection.column_base;
    const unsigned kb = blockIdx.y;
    // Public launch validation admits only positive N/K and partition widths.
    // Preserve that contract through inlining so address products do not keep
    // unnecessary signed high halves live in the scalar register file.
    __builtin_assume(N > 0);
    __builtin_assume(K > 0);
    __builtin_assume(partition_blocks > 0);
    // Fused callers publish activation sums with the shared quantized input.
    // The public boundary rejects a missing plane; no decoder may reconstruct
    // another sum authority inside its row loop.
    __builtin_assume(d_sum_A_blockwise != nullptr);
    const unsigned blocks_per_row = K / 32;
    const unsigned b_per = partition_blocks;
    const unsigned b_start = kb * b_per;
    const unsigned b_end = min(b_start + b_per, blocks_per_row);

    const uint8_t* payload_base = projection.payload;
    const auto meta = projection.meta;
    float* out_base = projection.output;
    float* partial_base = projection.partial;

    float acc[ROWS_PER_TILE][CPT];
    #pragma unroll
    for (int tile_row = 0; tile_row < ROWS_PER_TILE; ++tile_row)
    {
        #pragma unroll
        for (int c = 0; c < CPT; ++c)
            acc[tile_row][c] = 0.0f;
    }

    #pragma unroll
    for (int c = 0; c < CPT; ++c)
    {
        // Tail lanes borrow the final valid column for read-only arithmetic.
        // Mask only publication below: keeping an EXEC mask through the whole
        // row/decoder loop extends scalar lifetimes and causes register spills.
        // Valid columns retain their exact addresses and operation order.
        const unsigned n = min(n_base + c, N - 1);
        for (unsigned b = b_start; b < b_end; ++b)
        {
            int32_t packed_groups[8];
            const auto address = ::llaminar2::rocm_native_metadata::blockAddress(meta, b, n, N);
            const uint8_t* payload = payload_base + address.linear * NATIVE_QUANTISEDTraits<FMT>::payload_bytes;
            moe_decode_native_quantised_groups<FMT>(payload, packed_groups);
            // One metadata fetch per weight block, shared by every verifier row.
            const auto words = native_quantised_block_words<FMT>(meta, address);

            #pragma unroll
            for (int tile_row = 0; tile_row < ROWS_PER_TILE; ++tile_row)
            {
                const unsigned row = row_base + tile_row;
                if (row >= active_m)
                    continue;
                native_quantised_small_m_accumulate_row<FMT>(
                    acc[tile_row][c], d_A_int8, d_scale_A_blockwise, d_sum_A_blockwise,
                    row, K, blocks_per_row, b, packed_groups, payload, words);
            }
        }
    }

    #pragma unroll
    for (int c = 0; c < CPT; ++c)
    {
        const unsigned n = n_base + c;
        if (n >= N)
            continue;

        #pragma unroll
        for (int tile_row = 0; tile_row < ROWS_PER_TILE; ++tile_row)
        {
            const unsigned row = row_base + tile_row;
            if (row >= active_m)
                continue;
            const size_t out_idx =
                static_cast<size_t>(row) * static_cast<size_t>(N) + static_cast<size_t>(n);
            if constexpr (Publication == NativeQuantisedVerifierPublication::DirectOutput)
            {
                out_base[out_idx] = acc[tile_row][c] + resolved_bias[c];
            }
            else
            {
                partial_base[out_idx] = acc[tile_row][c];
            }
        }
    }
}

/**
 * @brief Visit live row tiles with a bounded grid and unchanged tile arithmetic.
 *
 * Column/split-K workers already expose parallelism for wide projections.
 * Grid stride admits additional tiles only when the device count includes
 * them, avoiding thousands of workgroups whose sole job would be to exit.
 * Each tile resets its fixed register accumulator and publishes to the same
 * physical scratch plane as the rectangular launch; no row shares a reduction.
 */
template <int TILE_N, int CPT, int ROWS_PER_TILE, NativeQuantisedFormat FMT,
          NativeQuantisedVerifierPublication Publication>
__device__ __forceinline__ void gemv_native_quantised_small_m_batched_shared_body(
    const int8_t* __restrict__ d_A_int8,
    const float* __restrict__ d_scale_A_blockwise,
    const int32_t* __restrict__ d_sum_A_blockwise,
    NativeQuantisedSmallMProjection projection, unsigned K, unsigned partition_blocks, unsigned active_m,unsigned row_first)
{
    float resolved_bias[CPT] = {};
    if constexpr (Publication == NativeQuantisedVerifierPublication::DirectOutput)
    {
        // Bias is immutable across rows. Materialize each lane's value once,
        // then retire its pointer/presence predicate before decoding weights.
        // Tail lanes read a valid column but never publish their output.
        #pragma unroll
        for (int c = 0; c < CPT; ++c)
            if (projection.bias)
                resolved_bias[c] = projection.bias[min(projection.column_base + c, projection.n - 1)];
    }
    projection.bias = nullptr;
    // A runtime traversal must not speculate extra register-resident row tiles.
    const unsigned row_base = row_first;
    {
        gemv_native_quantised_small_m_batched_shared_tile<TILE_N, CPT, ROWS_PER_TILE, FMT, Publication>(
            d_A_int8, d_scale_A_blockwise, d_sum_A_blockwise,
            projection, K, partition_blocks, active_m, row_base, resolved_bias);
    }
}

template <int TILE_N, int CPT, int ROWS_PER_TILE, NativeQuantisedFormat FMT,
          NativeQuantisedVerifierPublication Publication, bool HasWork = false>
__global__ __launch_bounds__(TILE_N / CPT) void gemv_native_quantised_small_m_batched_shared_kernel_t(
    const int8_t* __restrict__ d_A_int8,                // [M x K]
    const float* __restrict__ d_scale_A_blockwise,      // [M x blocks_per_row]
    const int32_t* __restrict__ d_sum_A_blockwise,      // [M x blocks_per_row], nullable
    NativeQuantisedSmallMBatchedArgs args,
    int K,
    int partition_blocks)
{
    // The row descriptor is also the sole physical scratch-stride authority.
    const int M = args.rows.physicalRows();
    // Resolve admission before format dispatch. The count's pointer/bounds
    // are dead before the decoder's long scalar-register live ranges begin.
    auto rowWork=llaminar2::projectionCursorFor<HasWork>(args.work,args.rows,int(blockIdx.z),int(gridDim.z),ROWS_PER_TILE);
    int row_first,active_m;
    while(rowWork.next(row_first,active_m))
    {
    const int proj = native_quantised_batched_projection_for_tile(args, blockIdx.x);
    const auto projection = native_quantised_resolve_small_m_projection<TILE_N, CPT, Publication>(
        args, proj, M);
    gemv_native_quantised_small_m_batched_shared_body<TILE_N, CPT, ROWS_PER_TILE, FMT, Publication>(
        d_A_int8, d_scale_A_blockwise, d_sum_A_blockwise, projection, K, partition_blocks, active_m,row_first);
    } // Only authored request tiles enter format dispatch.
}

template <int TILE_N, int CPT, int ROWS_PER_TILE, NativeQuantisedVerifierPublication Publication, bool HasWork = false>
__global__ __launch_bounds__(TILE_N / CPT) void gemv_native_quantised_small_m_batched_shared_mixed_kernel_t(
    const int8_t* __restrict__ d_A_int8,                // [M x K]
    const float* __restrict__ d_scale_A_blockwise,      // [M x blocks_per_row]
    const int32_t* __restrict__ d_sum_A_blockwise,      // [M x blocks_per_row], nullable
    NativeQuantisedSmallMBatchedArgs args,
    int K,
    int partition_blocks)
{
    // The row descriptor is also the sole physical scratch-stride authority.
    const int M = args.rows.physicalRows();
    // Resolve admission before format dispatch. The count's pointer/bounds
    // are dead before the decoder's long scalar-register live ranges begin.
    auto rowWork=llaminar2::projectionCursorFor<HasWork>(args.work,args.rows,int(blockIdx.z),int(gridDim.z),ROWS_PER_TILE);
    int row_first,active_m;
    while(rowWork.next(row_first,active_m))
    {
    const int proj = native_quantised_batched_projection_for_tile(args, blockIdx.x);
    const auto projection = native_quantised_resolve_small_m_projection<TILE_N, CPT, Publication>(
        args, proj, M);
    const auto codebook = static_cast<NativeQuantisedFormat>(
        __builtin_amdgcn_readfirstlane(static_cast<int>(args.codebook[proj])));
    switch (codebook)
    {
    case NATIVE_QUANTISED_Q4_0:
        gemv_native_quantised_small_m_batched_shared_body<TILE_N, CPT, ROWS_PER_TILE, NATIVE_QUANTISED_Q4_0, Publication>(
            d_A_int8, d_scale_A_blockwise, d_sum_A_blockwise, projection, K, partition_blocks, active_m,row_first);
        break;
    case NATIVE_QUANTISED_IQ4_NL:
        gemv_native_quantised_small_m_batched_shared_body<TILE_N, CPT, ROWS_PER_TILE, NATIVE_QUANTISED_IQ4_NL, Publication>(
            d_A_int8, d_scale_A_blockwise, d_sum_A_blockwise, projection, K, partition_blocks, active_m,row_first);
        break;
    case NATIVE_QUANTISED_IQ4_XS_SOURCE:
        gemv_native_quantised_small_m_batched_shared_body<TILE_N, CPT, ROWS_PER_TILE, NATIVE_QUANTISED_IQ4_XS_SOURCE, Publication>(
            d_A_int8, d_scale_A_blockwise, d_sum_A_blockwise, projection, K, partition_blocks, active_m,row_first);
        break;
    case NATIVE_QUANTISED_MXFP4:
        gemv_native_quantised_small_m_batched_shared_body<TILE_N, CPT, ROWS_PER_TILE, NATIVE_QUANTISED_MXFP4, Publication>(
            d_A_int8, d_scale_A_blockwise, d_sum_A_blockwise, projection, K, partition_blocks, active_m,row_first);
        break;
    case NATIVE_QUANTISED_Q4_1:
        gemv_native_quantised_small_m_batched_shared_body<TILE_N, CPT, ROWS_PER_TILE, NATIVE_QUANTISED_Q4_1, Publication>(
            d_A_int8, d_scale_A_blockwise, d_sum_A_blockwise, projection, K, partition_blocks, active_m,row_first);
        break;
    case NATIVE_QUANTISED_Q5_0:
        gemv_native_quantised_small_m_batched_shared_body<TILE_N, CPT, ROWS_PER_TILE, NATIVE_QUANTISED_Q5_0, Publication>(
            d_A_int8, d_scale_A_blockwise, d_sum_A_blockwise, projection, K, partition_blocks, active_m,row_first);
        break;
    case NATIVE_QUANTISED_Q5_1:
        gemv_native_quantised_small_m_batched_shared_body<TILE_N, CPT, ROWS_PER_TILE, NATIVE_QUANTISED_Q5_1, Publication>(
            d_A_int8, d_scale_A_blockwise, d_sum_A_blockwise, projection, K, partition_blocks, active_m,row_first);
        break;
    case NATIVE_QUANTISED_Q6_K:
        gemv_native_quantised_small_m_batched_shared_body<TILE_N, CPT, ROWS_PER_TILE, NATIVE_QUANTISED_Q6_K, Publication>(
            d_A_int8, d_scale_A_blockwise, d_sum_A_blockwise, projection, K, partition_blocks, active_m,row_first);
        break;
    case NATIVE_QUANTISED_Q3_K:
        gemv_native_quantised_small_m_batched_shared_body<TILE_N, CPT, ROWS_PER_TILE, NATIVE_QUANTISED_Q3_K, Publication>(
            d_A_int8, d_scale_A_blockwise, d_sum_A_blockwise, projection, K, partition_blocks, active_m,row_first);
        break;
    case NATIVE_QUANTISED_Q2_K:
        gemv_native_quantised_small_m_batched_shared_body<TILE_N, CPT, ROWS_PER_TILE, NATIVE_QUANTISED_Q2_K, Publication>(
            d_A_int8, d_scale_A_blockwise, d_sum_A_blockwise, projection, K, partition_blocks, active_m,row_first);
        break;
    case NATIVE_QUANTISED_IQ3_S:
        gemv_native_quantised_small_m_batched_shared_body<TILE_N, CPT, ROWS_PER_TILE, NATIVE_QUANTISED_IQ3_S, Publication>(
            d_A_int8, d_scale_A_blockwise, d_sum_A_blockwise, projection, K, partition_blocks, active_m,row_first);
        break;
    case NATIVE_QUANTISED_IQ3_XXS:
        gemv_native_quantised_small_m_batched_shared_body<TILE_N, CPT, ROWS_PER_TILE, NATIVE_QUANTISED_IQ3_XXS, Publication>(
            d_A_int8, d_scale_A_blockwise, d_sum_A_blockwise, projection, K, partition_blocks, active_m,row_first);
        break;
    case NATIVE_QUANTISED_IQ2_S:
        gemv_native_quantised_small_m_batched_shared_body<TILE_N, CPT, ROWS_PER_TILE, NATIVE_QUANTISED_IQ2_S, Publication>(
            d_A_int8, d_scale_A_blockwise, d_sum_A_blockwise, projection, K, partition_blocks, active_m,row_first);
        break;
    case NATIVE_QUANTISED_IQ2_XS:
        gemv_native_quantised_small_m_batched_shared_body<TILE_N, CPT, ROWS_PER_TILE, NATIVE_QUANTISED_IQ2_XS, Publication>(
            d_A_int8, d_scale_A_blockwise, d_sum_A_blockwise, projection, K, partition_blocks, active_m,row_first);
        break;
    case NATIVE_QUANTISED_IQ2_XXS:
        gemv_native_quantised_small_m_batched_shared_body<TILE_N, CPT, ROWS_PER_TILE, NATIVE_QUANTISED_IQ2_XXS, Publication>(
            d_A_int8, d_scale_A_blockwise, d_sum_A_blockwise, projection, K, partition_blocks, active_m,row_first);
        break;
    case NATIVE_QUANTISED_IQ1_S:
        gemv_native_quantised_small_m_batched_shared_body<TILE_N, CPT, ROWS_PER_TILE, NATIVE_QUANTISED_IQ1_S, Publication>(
            d_A_int8, d_scale_A_blockwise, d_sum_A_blockwise, projection, K, partition_blocks, active_m,row_first);
        break;
    case NATIVE_QUANTISED_IQ1_M:
        gemv_native_quantised_small_m_batched_shared_body<TILE_N, CPT, ROWS_PER_TILE, NATIVE_QUANTISED_IQ1_M, Publication>(
            d_A_int8, d_scale_A_blockwise, d_sum_A_blockwise, projection, K, partition_blocks, active_m,row_first);
        break;
    case NATIVE_QUANTISED_Q8_0:
        gemv_native_quantised_small_m_batched_shared_body<TILE_N, CPT, ROWS_PER_TILE, NATIVE_QUANTISED_Q8_0, Publication>(
            d_A_int8, d_scale_A_blockwise, d_sum_A_blockwise, projection, K, partition_blocks, active_m,row_first);
        break;
    case NATIVE_QUANTISED_Q2_0:
        gemv_native_quantised_small_m_batched_shared_body<TILE_N, CPT, ROWS_PER_TILE, NATIVE_QUANTISED_Q2_0, Publication>(
            d_A_int8, d_scale_A_blockwise, d_sum_A_blockwise, projection, K, partition_blocks, active_m,row_first);
        break;
    default:
        break;
    }
    } // Only authored request tiles enter format dispatch.
}

/**
 * @brief Reduces one runtime row for every projection in a fused batch.
 *
 * `blockIdx.y` owns a row residue class, advancing by gridDim.y only while
 * rows are live. The fixed-width register state and ascending-KB fold preserve
 * serial-M1 arithmetic for every depth without launching idle physical rows.
 */
template <int TILE_N, int CPT, bool HasWork = false>
__global__ void gemv_native_quantised_reduce_small_m_batched_kernel_t(
    NativeQuantisedSmallMBatchedArgs args,
    int kblocks)
{
    // The row descriptor is also the sole physical scratch-stride authority.
    const int M = args.rows.physicalRows();
    const int global_tile = blockIdx.x;
    const int proj = native_quantised_batched_projection_for_tile(args, global_tile);
    const int local_tile = global_tile - args.grid_offsets[proj];
    const int N = args.N[proj];
    const int n_base = local_tile * TILE_N + threadIdx.x * CPT;

    const float* partial_base = args.partial[proj];
    const float* bias_base = args.bias[proj];
    float* out_base = args.output[proj];
    // Physical M remains the scratch stride even when fewer rows are live.
    auto rowWork=llaminar2::projectionCursorFor<HasWork>(args.work,args.rows,int(blockIdx.y),int(gridDim.y),1);
    int row,active_m;
    while(rowWork.next(row,active_m))
    {
        #pragma unroll
        for (int c = 0; c < CPT; ++c)
        {
            const int n = n_base + c;
            if (n >= N)
                continue;

            float sum = 0.0f;
            // Runtime rows must not multiply sixteen simultaneous address
            // live ranges; the ascending serial-M1 fold remains unchanged.
            #pragma unroll 1
            for (int kb = 0; kb < kblocks; ++kb)
            {
                sum += partial_base[(static_cast<size_t>(kb) * static_cast<size_t>(M) +
                                     static_cast<size_t>(row)) * static_cast<size_t>(N) +
                                    static_cast<size_t>(n)];
            }
            out_base[static_cast<size_t>(row) * N + n] =
                sum + (bias_base ? bias_base[n] : 0.0f);
        }
    }
}

/**
 * @brief Runtime-row NativeQuantised verifier GEMV with fixed four-row work tiles.
 *
 * A workgroup decodes each packed weight block once and applies it to at most
 * four verifier rows. Counted captures use bounded Z-grid workers that visit
 * further live tiles by grid stride, rather than scheduling idle capacity.
 * Workers never enlarge the accumulator array or alter an existing row's
 * block order. Split-K uses the fixed physical workspace stride so the reducer
 * can publish partitions in serial-M1 order on every replay.
 */
template <int TILE_N, int CPT, int ROWS_PER_TILE, NativeQuantisedFormat FMT, bool HasWork, bool Fold>
__global__ void gemv_native_quantised_small_m_kernel_t(
    const int8_t*    __restrict__ d_A_int8,       // [M x K] quantized activations
    const uint8_t*   __restrict__ d_payload,      // [blocks_per_row x N x payload_bytes]
    const ::llaminar2::rocm_native_metadata::MetadataPlanes d_meta, // per-block or superblock-coded metadata
    float*           __restrict__ d_C_fp32,       // [M x N] output
    float*           __restrict__ d_partial_fp32, // [KB x M x N] partials
    const float*     __restrict__ d_scale_A_blockwise, // [M x blocks_per_row]
    const int32_t*   __restrict__ d_sum_A_blockwise,   // [M x blocks_per_row], nullable
    int M, int N, int K, int kblocks, llaminar2::DeviceRowRange rows, llaminar2::ProjectionRowWork work,
    llaminar2::rocm::ROCmFP32DestinationFold destination_fold)
{
    static_assert(CPT == 1 || CPT == 2, "native-quantised small-M supports CPT in {1,2}");
    static_assert(
        ROWS_PER_TILE == NATIVE_QUANTISED_VERIFIER_SHORT_ROWS_PER_TILE ||
            ROWS_PER_TILE == NATIVE_QUANTISED_VERIFIER_WIDE_ROWS_PER_TILE ||
            ROWS_PER_TILE == NATIVE_QUANTISED_VERIFIER_OCT_ROWS_PER_TILE,
        "native-quantised verifier row tile must be one of the measured geometries");
    static_assert(NATIVE_QUANTISEDGroupedMoESupported<FMT>::value,
                  "small-M native-quantised requires a supported native-quantised format");

    const int n_base = blockIdx.x * TILE_N + threadIdx.x * CPT;
    const int kb = blockIdx.y;
    // Geometry supplies enough column/K parallelism before admitting extra
    // row workers. The whole CTA borrows one count; padding owns no dot product.
    int active_m;
    std::uint32_t authored_rows=0;
    if constexpr(HasWork)
    {
        // The existing launcher slices the persistent workspace at this exact
        // bound; this is not a semantic M limit. Observe original publications
        // once before decoder lifetimes, then retain only derived row bits.
        static_assert(llaminar2::kDefaultNativeQuantisedVerifierRowCapacity<=32);
        __shared__ std::uint32_t published_rows;
        if(threadIdx.x==0)
        {
            if(M<=0 || M>llaminar2::kDefaultNativeQuantisedVerifierRowCapacity)
                __builtin_trap();
            std::uint32_t mask=0;
            for(int row=0;row<M;++row)
                if(work.rowIsActive(row))mask|=std::uint32_t(1)<<row;
            published_rows=mask;
        }
        // All threads consume the same derived mask before any packed weight,
        // activation or partial access. It is republished on every graph replay.
        __syncthreads();
        authored_rows=__builtin_amdgcn_readfirstlane(published_rows);
        if(!authored_rows)return;
        active_m=M;
    }
    else active_m=rows.activeRows();

    const int blocks_per_row = K / 32;
    const int b_per = (blocks_per_row + kblocks - 1) / kblocks;
    const int b_start = kb * b_per;
    const int b_end = min(b_start + b_per, blocks_per_row);

    for(int row_base=int(blockIdx.z)*ROWS_PER_TILE;row_base<active_m;
        row_base+=int(gridDim.z)*ROWS_PER_TILE)
    {
        if constexpr(HasWork)
            if(!((authored_rows>>row_base)&((std::uint32_t(1)<<ROWS_PER_TILE)-1)))continue;
        float acc[ROWS_PER_TILE][CPT];
#pragma unroll
        for (int tile_row = 0; tile_row < ROWS_PER_TILE; ++tile_row)
        {
#pragma unroll
            for (int c = 0; c < CPT; ++c)
                acc[tile_row][c] = 0.0f;
        }

#pragma unroll
        for (int c = 0; c < CPT; ++c)
        {
            const int n = n_base + c;
            if (n >= N)
                continue;

            for (int b = b_start; b < b_end; ++b)
            {
                int32_t packed_groups[8];
                const auto address = ::llaminar2::rocm_native_metadata::blockAddress(d_meta, static_cast<uint32_t>(b),
                                                          static_cast<uint32_t>(n), static_cast<uint32_t>(N));
                const uint8_t* payload = d_payload + address.linear * NATIVE_QUANTISEDTraits<FMT>::payload_bytes;
                moe_decode_native_quantised_groups<FMT>(payload, packed_groups);
                // One metadata fetch per weight block, shared by every verifier row.
                const auto words = native_quantised_block_words<FMT>(d_meta, address);

#pragma unroll
                for (int tile_row = 0; tile_row < ROWS_PER_TILE; ++tile_row)
                {
                    const int row = row_base + tile_row;
                    if (row >= active_m)
                        continue;
                    if constexpr(HasWork)
                        if(!(authored_rows&(std::uint32_t(1)<<row)))continue;
                    native_quantised_small_m_accumulate_row<FMT>(
                        acc[tile_row][c], d_A_int8, d_scale_A_blockwise, d_sum_A_blockwise, row, K,
                        blocks_per_row, b, packed_groups, payload, words);
                }
            }
        }

#pragma unroll
        for (int c = 0; c < CPT; ++c)
        {
            const int n = n_base + c;
            if (n >= N)
                continue;

#pragma unroll
            for (int tile_row = 0; tile_row < ROWS_PER_TILE; ++tile_row)
            {
                const int row = row_base + tile_row;
                if (row >= active_m)
                    continue;
                if constexpr(HasWork)
                    if(!(authored_rows&(std::uint32_t(1)<<row)))continue;
                const size_t out_idx =
                    static_cast<size_t>(row) * static_cast<size_t>(N) + static_cast<size_t>(n);
                if (kblocks == 1)
                {
                    auto value = acc[tile_row][c];
                    if constexpr (Fold)
                        value = destination_fold.applyUpdate(value, d_C_fp32, out_idx, n);
                    d_C_fp32[out_idx] = value;
                }
                else
                {
                    const size_t partial_idx = (static_cast<size_t>(kb) * static_cast<size_t>(M) +
                                                static_cast<size_t>(row)) *
                                                   static_cast<size_t>(N) +
                                               static_cast<size_t>(n);
                    d_partial_fp32[partial_idx] = acc[tile_row][c];
                }
            }
        }
    }
}

/**
 * @brief Single-launch decode-equivalent body folding serial-M1 K partitions in-kernel.
 *
 * Used when M exceeds the fixed small-M partial-scratch capacity (for example,
 * shifted MTP prefill projections with M=512..2048 or deeper verifier sweeps).
 * Preserves the exact ascending-KB serial-M1 FP32 accumulation order with zero
 * intermediate global partial buffers and a single GPU graph compute node.
 */
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__) && defined(__clang__)
namespace
{
using SmallMSlcRsrc = __amdgpu_buffer_rsrc_t;

__device__ __forceinline__ SmallMSlcRsrc small_m_make_slc_rsrc(const void* ptr) noexcept
{
    const std::uintptr_t u = reinterpret_cast<std::uintptr_t>(ptr);
    const std::uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(u));
    const std::uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(u >> 32u));
    void* const uptr = reinterpret_cast<void*>(static_cast<std::uintptr_t>(lo) | (static_cast<std::uintptr_t>(hi) << 32u));
    return __builtin_amdgcn_make_buffer_rsrc(uptr, 0, 0xFFFFFFFFu, 0x00020000u);
}

__device__ __forceinline__ uint4 small_m_slc_load4(SmallMSlcRsrc rsrc, uint32_t voff, uint32_t soff = 0u) noexcept
{
    using i32x4 = int __attribute__((ext_vector_type(4)));
    const i32x4 v = __builtin_amdgcn_raw_buffer_load_b128(rsrc, static_cast<int>(voff), static_cast<int>(soff), 2);
    return make_uint4(
        static_cast<uint32_t>(v[0]), static_cast<uint32_t>(v[1]),
        static_cast<uint32_t>(v[2]), static_cast<uint32_t>(v[3]));
}

__device__ __forceinline__ uint4 small_m_nt_load4(SmallMSlcRsrc rsrc, uint32_t voff, uint32_t soff = 0u) noexcept
{
    using i32x4 = int __attribute__((ext_vector_type(4)));
    const i32x4 v = __builtin_amdgcn_raw_buffer_load_b128(rsrc, static_cast<int>(voff), static_cast<int>(soff), 3);
    return make_uint4(
        static_cast<uint32_t>(v[0]), static_cast<uint32_t>(v[1]),
        static_cast<uint32_t>(v[2]), static_cast<uint32_t>(v[3]));
}

/** @brief Streaming glc|slc (aux=3) 12B load for 100%-coalesced Q6_K 32x2 payloads (zero over-read). */
__device__ __forceinline__ uint3 small_m_nt_load3(SmallMSlcRsrc rsrc, uint32_t voff, uint32_t soff = 0u) noexcept
{
    using u32x3 = uint32_t __attribute__((ext_vector_type(3)));
    const u32x3 v = __builtin_amdgcn_raw_buffer_load_b96(rsrc, static_cast<int>(voff), static_cast<int>(soff), 3);
    return make_uint3(v[0], v[1], v[2]);
}

__device__ __forceinline__ uint2 small_m_slc_load2(SmallMSlcRsrc rsrc, uint32_t voff, uint32_t soff = 0u) noexcept
{
    using i32x2 = int __attribute__((ext_vector_type(2)));
    const i32x2 v = __builtin_amdgcn_raw_buffer_load_b64(rsrc, static_cast<int>(voff), static_cast<int>(soff), 2);
    return make_uint2(static_cast<uint32_t>(v[0]), static_cast<uint32_t>(v[1]));
}

/** @brief Streaming glc|slc (aux=3) 8B load for 100%-coalesced Q6_K 64x1 payloads. */
__device__ __forceinline__ uint2 small_m_nt_load2(SmallMSlcRsrc rsrc, uint32_t voff, uint32_t soff = 0u) noexcept
{
    using i32x2 = int __attribute__((ext_vector_type(2)));
    const i32x2 v = __builtin_amdgcn_raw_buffer_load_b64(rsrc, static_cast<int>(voff), static_cast<int>(soff), 3);
    return make_uint2(static_cast<uint32_t>(v[0]), static_cast<uint32_t>(v[1]));
}

__device__ __forceinline__ uint16_t small_m_slc_load16(SmallMSlcRsrc rsrc, uint32_t voff, uint32_t soff = 0u) noexcept
{
    return static_cast<uint16_t>(
        __builtin_amdgcn_raw_buffer_load_b16(rsrc, static_cast<int>(voff), static_cast<int>(soff), 2));
}

struct SmallMSmemI8
{
    int4 lo;
    int4 hi;
};

/** @brief Wave-uniform 32B activation load via single `s_load_dwordx8` from a direct pointer (Scalar K-Cache, 0 VMEM). */
__device__ __forceinline__ SmallMSmemI8 small_m_smem_load_a8_ptr(const int8_t* __restrict__ ptr) noexcept
{
    using RawConstI8 = int __attribute__((ext_vector_type(8)));
    const std::uintptr_t u = reinterpret_cast<std::uintptr_t>(ptr);
    const std::uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(u));
    const std::uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(u >> 32u));
    const auto* cptr = reinterpret_cast<const RawConstI8 __attribute__((address_space(4)))*>(
        static_cast<std::uintptr_t>(lo) | (static_cast<std::uintptr_t>(hi) << 32u));
    const RawConstI8 v = *cptr;
    return {make_int4(v[0], v[1], v[2], v[3]), make_int4(v[4], v[5], v[6], v[7])};
}

/** @brief Wave-uniform FP32 activation block scale load via `s_load_dword` from a direct pointer (Scalar K-Cache). */
__device__ __forceinline__ float small_m_smem_load_f32_ptr(const float* __restrict__ ptr) noexcept
{
    const std::uintptr_t u = reinterpret_cast<std::uintptr_t>(ptr);
    const std::uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(u));
    const std::uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(u >> 32u));
    const auto* cptr = reinterpret_cast<const float __attribute__((address_space(4)))*>(
        static_cast<std::uintptr_t>(lo) | (static_cast<std::uintptr_t>(hi) << 32u));
    return *cptr;
}

__device__ __forceinline__ uint32_t small_m_q6_expand_qh(uint32_t packed_fields) noexcept
{
    const uint32_t sep_nib = (packed_fields | (packed_fields << 12)) & 0x000F000Fu;
    const uint32_t sel = (sep_nib * 0x00000041u) & 0x03030303u;
    return __builtin_amdgcn_perm(0u, 0x1000F0E0u, sel);
}
} // namespace
#endif

template <int TILE_N, int ROWS_PER_TILE, NativeQuantisedFormat FMT, bool WithBias, bool Fold>
__device__ __forceinline__ void gemv_native_quantised_small_m_fused_kb_body(
    const int8_t* __restrict__ d_A_int8,
    const float* __restrict__ d_scale_A_blockwise,
    const int32_t* __restrict__ d_sum_A_blockwise,
    NativeQuantisedSmallMProjection projection,
    unsigned K,
    unsigned kblocks,
    unsigned active_m,
    unsigned row_base,
    llaminar2::rocm::ROCmFP32DestinationFold destination_fold)
{
    static_assert(NATIVE_QUANTISEDGroupedMoESupported<FMT>::value,
                  "fused-KB small-M native-quantised requires a supported format");
    const unsigned N = projection.n;
    const unsigned n_base = projection.column_base;
    __builtin_assume(N > 0);
    __builtin_assume(K > 0);
    __builtin_assume(kblocks > 0);
    const unsigned blocks_per_row = K / 32;
    const unsigned b_per = (blocks_per_row + kblocks - 1) / kblocks;

    float resolved_bias = 0.0f;
    if constexpr (WithBias)
    {
        if (projection.bias)
            resolved_bias = projection.bias[min(n_base, N - 1)];
    }

    const unsigned n = min(n_base, N - 1);
    const uint8_t* payload_base = projection.payload;
    const auto meta = projection.meta;

    float total[ROWS_PER_TILE];
    #pragma unroll
    for (int tile_row = 0; tile_row < ROWS_PER_TILE; ++tile_row)
        total[tile_row] = 0.0f;

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__) && defined(__clang__)
    if constexpr (!WithBias && (FMT == NATIVE_QUANTISED_Q8_0 || FMT == NATIVE_QUANTISED_Q6_K))
    {
        constexpr unsigned kPayBytes = (FMT == NATIVE_QUANTISED_Q6_K) ? 24u : 32u;
        const uint64_t total_pay_bytes = static_cast<uint64_t>(blocks_per_row) * static_cast<uint64_t>(N) * kPayBytes;
        if (__builtin_expect(total_pay_bytes < 0x7F000000ull, 1))
        {
            // 1-superblock (8 K-blocks = 2.3 KB LDS!) activation staging + slc-only 2-in-flight Ping-Pong A/B!
            // Keeps MI50 L1D coalesced, bypasses 4 MB L2, and runs identically across M = 2..16!
            __shared__ alignas(16) int4 s_a[ROWS_PER_TILE * 16];
            __shared__ float s_sc[ROWS_PER_TILE * 8];
            const unsigned tid = threadIdx.x;
            const unsigned tile_rows_live = (row_base < active_m)
                ? min(static_cast<unsigned>(ROWS_PER_TILE), active_m - row_base) : 0u;
            const SmallMSlcRsrc r_pay = small_m_make_slc_rsrc(payload_base);
            const SmallMSlcRsrc r_pri = small_m_make_slc_rsrc(meta.primary);
            const auto* sec_base = static_cast<const uint16_t*>(meta.secondary);
            const SmallMSlcRsrc r_sec = (FMT == NATIVE_QUANTISED_Q6_K && sec_base)
                ? small_m_make_slc_rsrc(sec_base) : r_pri;
            const bool is_coded = (FMT == NATIVE_QUANTISED_Q6_K) && meta.coded();
            const uint32_t sb_phase = meta.superblock_phase;
            const uint32_t step_w = static_cast<uint32_t>(N) * kPayBytes;
            const uint32_t step_sc = static_cast<uint32_t>(N) * 2u;
            const uint32_t voff_w = static_cast<uint32_t>(n) * kPayBytes;
            const uint32_t voff_w1 = voff_w + 16u;
            const uint32_t voff_sc = static_cast<uint32_t>(n) * 2u;

            #pragma unroll 1
            for (unsigned kb = 0; kb < kblocks; ++kb)
            {
                const unsigned b_start = kb * b_per;
                const unsigned b_end = min(b_start + b_per, blocks_per_row);
                float part[ROWS_PER_TILE];
                #pragma unroll
                for (int r = 0; r < ROWS_PER_TILE; ++r)
                    part[r] = 0.0f;

                uint32_t sb_cached = 0xFFFFFFFFu;
                uint16_t d_cached = 0u;

                #pragma unroll 1
                for (unsigned cb0 = b_start; cb0 < b_end; cb0 += 8u)
                {
                    const unsigned cb1 = min(cb0 + 8u, b_end);
                    const unsigned cblks = cb1 - cb0;
                    const unsigned vec_cnt = tile_rows_live * (cblks << 1);
                    const unsigned cvecs = cblks << 1;
                    for (unsigned idx = tid; idx < vec_cnt; idx += TILE_N)
                    {
                        const unsigned rr = idx / cvecs;
                        const unsigned vv = idx - rr * cvecs;
                        const size_t src_off = static_cast<size_t>(row_base + rr) * static_cast<size_t>(K) +
                                               static_cast<size_t>(cb0) * 32u + static_cast<size_t>(vv) * 16u;
                        s_a[rr * 16u + vv] = *reinterpret_cast<const int4*>(d_A_int8 + src_off);
                    }
                    const unsigned sc_cnt = tile_rows_live * cblks;
                    for (unsigned idx = tid; idx < sc_cnt; idx += TILE_N)
                    {
                        const unsigned rr = idx / cblks;
                        const unsigned bb = idx - rr * cblks;
                        s_sc[rr * 8u + bb] = d_scale_A_blockwise[
                            static_cast<size_t>(row_base + rr) * static_cast<size_t>(blocks_per_row) + cb0 + bb];
                    }
                    __syncthreads();

                    if constexpr (FMT == NATIVE_QUANTISED_Q6_K)
                    {
                        struct Q6Raw { uint4 ql; uint2 qh; uint16_t pri; uint16_t sec; };
                        auto fetch6 = [&](unsigned b) __attribute__((always_inline)) -> Q6Raw {
                            const uint32_t soff_w = b * step_w;
                            const uint32_t soff_sc = b * step_sc;
                            Q6Raw r;
                            r.ql = small_m_slc_load4(r_pay, voff_w, soff_w);
                            r.qh = small_m_slc_load2(r_pay, voff_w1, soff_w);
                            if (is_coded)
                            {
                                r.sec = small_m_slc_load16(r_pri, voff_sc, soff_sc);
                                const uint32_t sb = (b + sb_phase) >> 3;
                                if (sb != sb_cached)
                                {
                                    sb_cached = sb;
                                    d_cached = small_m_slc_load16(r_sec, voff_sc, sb * step_sc);
                                }
                                r.pri = d_cached;
                            }
                            else
                            {
                                r.pri = small_m_slc_load16(r_pri, voff_sc, soff_sc);
                                r.sec = small_m_slc_load16(r_sec, voff_sc, soff_sc);
                            }
                            return r;
                        };
                        auto consume6 = [&](unsigned lb, const Q6Raw& raw) __attribute__((always_inline)) {
                            int32_t dlo[ROWS_PER_TILE];
                            {
                                const int32_t w0 = static_cast<int32_t>((raw.ql.x & 0x0F0F0F0Fu) | small_m_q6_expand_qh(raw.qh.x & 0xFFu));
                                const int32_t w1 = static_cast<int32_t>((raw.ql.y & 0x0F0F0F0Fu) | small_m_q6_expand_qh((raw.qh.x >> 8) & 0xFFu));
                                const int32_t w2 = static_cast<int32_t>((raw.ql.z & 0x0F0F0F0Fu) | small_m_q6_expand_qh((raw.qh.x >> 16) & 0xFFu));
                                const int32_t w3 = static_cast<int32_t>((raw.ql.w & 0x0F0F0F0Fu) | small_m_q6_expand_qh(raw.qh.x >> 24));
                                #pragma unroll
                                for (int r = 0; r < ROWS_PER_TILE; ++r)
                                {
                                    if (static_cast<unsigned>(r) < tile_rows_live)
                                    {
                                        const int4 a0 = s_a[static_cast<unsigned>(r) * 16u + (lb << 1)];
                                        int32_t dv = ::llaminar2::rocm_integer_contract::signedDot4(a0.x, w0, 0);
                                        dv = ::llaminar2::rocm_integer_contract::signedDot4(a0.y, w1, dv);
                                        dv = ::llaminar2::rocm_integer_contract::signedDot4(a0.z, w2, dv);
                                        dlo[r] = ::llaminar2::rocm_integer_contract::signedDot4(a0.w, w3, dv);
                                    }
                                }
                            }
                            {
                                const int32_t w4 = static_cast<int32_t>(((raw.ql.x >> 4) & 0x0F0F0F0Fu) | small_m_q6_expand_qh(raw.qh.y & 0xFFu));
                                const int32_t w5 = static_cast<int32_t>(((raw.ql.y >> 4) & 0x0F0F0F0Fu) | small_m_q6_expand_qh((raw.qh.y >> 8) & 0xFFu));
                                const int32_t w6 = static_cast<int32_t>(((raw.ql.z >> 4) & 0x0F0F0F0Fu) | small_m_q6_expand_qh((raw.qh.y >> 16) & 0xFFu));
                                const int32_t w7 = static_cast<int32_t>(((raw.ql.w >> 4) & 0x0F0F0F0Fu) | small_m_q6_expand_qh(raw.qh.y >> 24));
                                const auto ws = rocm_native_quantised_load_dual_weight_scales<NATIVE_QUANTISED_Q6_K>(raw.pri, raw.sec);
                                #pragma unroll
                                for (int r = 0; r < ROWS_PER_TILE; ++r)
                                {
                                    if (static_cast<unsigned>(r) < tile_rows_live)
                                    {
                                        const int4 a1 = s_a[static_cast<unsigned>(r) * 16u + (lb << 1) + 1u];
                                        int32_t dhi = ::llaminar2::rocm_integer_contract::signedDot4(a1.x, w4, 0);
                                        dhi = ::llaminar2::rocm_integer_contract::signedDot4(a1.y, w5, dhi);
                                        dhi = ::llaminar2::rocm_integer_contract::signedDot4(a1.z, w6, dhi);
                                        dhi = ::llaminar2::rocm_integer_contract::signedDot4(a1.w, w7, dhi);
                                        part[r] = rocm_native_quantised_commit_dual_scale_block(
                                            part[r], dlo[r], dhi, ws.low, ws.high, s_sc[static_cast<unsigned>(r) * 8u + lb]);
                                    }
                                }
                            }
                        };
                        // 1-in-flight slc-only Q6_K keeps VGPRs low (0B spills) and MI50 L1D <= 12.3 KB at 8 waves/CU!
                        #pragma unroll 1
                        for (unsigned b = cb0; b < cb1; ++b)
                            consume6(b - cb0, fetch6(b));
                    }
                    else
                    {
                        struct Q8Raw { uint4 p0; uint4 p1; uint16_t sc; };
                        auto fetch8 = [&](unsigned b) __attribute__((always_inline)) -> Q8Raw {
                            const uint32_t soff_w = b * step_w;
                            const uint32_t soff_sc = b * step_sc;
                            return {small_m_slc_load4(r_pay, voff_w, soff_w),
                                    small_m_slc_load4(r_pay, voff_w1, soff_w),
                                    small_m_slc_load16(r_pri, voff_sc, soff_sc)};
                        };
                        auto consume8 = [&](unsigned lb, const Q8Raw& raw) __attribute__((always_inline)) {
                            const float ws = rocm_native_quantised_load_single_weight_scale<NATIVE_QUANTISED_Q8_0>(raw.sc, 0);
                            #pragma unroll
                            for (int r = 0; r < ROWS_PER_TILE; ++r)
                            {
                                if (static_cast<unsigned>(r) < tile_rows_live)
                                {
                                    const int4 a0 = s_a[static_cast<unsigned>(r) * 16u + (lb << 1)];
                                    const int4 a1 = s_a[static_cast<unsigned>(r) * 16u + (lb << 1) + 1u];
                                    int32_t d = ::llaminar2::rocm_integer_contract::signedDot4(a0.x, static_cast<int32_t>(raw.p0.x), 0);
                                    d = ::llaminar2::rocm_integer_contract::signedDot4(a0.y, static_cast<int32_t>(raw.p0.y), d);
                                    d = ::llaminar2::rocm_integer_contract::signedDot4(a0.z, static_cast<int32_t>(raw.p0.z), d);
                                    d = ::llaminar2::rocm_integer_contract::signedDot4(a0.w, static_cast<int32_t>(raw.p0.w), d);
                                    d = ::llaminar2::rocm_integer_contract::signedDot4(a1.x, static_cast<int32_t>(raw.p1.x), d);
                                    d = ::llaminar2::rocm_integer_contract::signedDot4(a1.y, static_cast<int32_t>(raw.p1.y), d);
                                    d = ::llaminar2::rocm_integer_contract::signedDot4(a1.z, static_cast<int32_t>(raw.p1.z), d);
                                    d = ::llaminar2::rocm_integer_contract::signedDot4(a1.w, static_cast<int32_t>(raw.p1.w), d);
                                    part[r] = rocm_native_quantised_commit_single_scale_block(
                                        part[r], d, ws, s_sc[static_cast<unsigned>(r) * 8u + lb]);
                                }
                            }
                        };
                        Q8Raw rA = fetch8(cb0);
                        unsigned b = cb0;
                        if (cb0 + 1u < cb1)
                        {
                            Q8Raw rB = fetch8(cb0 + 1u);
                            #pragma unroll 1
                            for (; b + 1u < cb1; b += 2u)
                            {
                                consume8(b - cb0, rA);
                                if (b + 2u < cb1) rA = fetch8(b + 2u);
                                consume8(b + 1u - cb0, rB);
                                if (b + 3u < cb1) rB = fetch8(b + 3u);
                            }
                        }
                        if (b < cb1)
                            consume8(b - cb0, rA);
                    }
                    __syncthreads();
                }

                if (kblocks == 1)
                {
                    #pragma unroll
                    for (int r = 0; r < ROWS_PER_TILE; ++r)
                        total[r] = part[r];
                }
                else
                {
                    #pragma unroll
                    for (int r = 0; r < ROWS_PER_TILE; ++r)
                        total[r] = rocm_native_quantised_accumulate_rn(total[r], part[r]);
                }
            }

            if (n_base < N)
            {
                float* out_base = projection.output;
                #pragma unroll
                for (int r = 0; r < ROWS_PER_TILE; ++r)
                {
                    const unsigned row = row_base + r;
                    if (row >= active_m)
                        continue;
                    const size_t out_idx = static_cast<size_t>(row) * static_cast<size_t>(N) + static_cast<size_t>(n_base);
                    float value = total[r];
                    if constexpr (Fold)
                        value = destination_fold.applyUpdate(value, out_base, out_idx, static_cast<int>(n_base));
                    out_base[out_idx] = value;
                }
            }
            return;
        }
    }
#endif

    #pragma unroll 1
    for (unsigned kb = 0; kb < kblocks; ++kb)
    {
        const unsigned b_start = kb * b_per;
        const unsigned b_end = min(b_start + b_per, blocks_per_row);
        float part[ROWS_PER_TILE];
        #pragma unroll
        for (int tile_row = 0; tile_row < ROWS_PER_TILE; ++tile_row)
            part[tile_row] = 0.0f;

        for (unsigned b = b_start; b < b_end; ++b)
        {
            int32_t packed_groups[8];
            const auto address = ::llaminar2::rocm_native_metadata::blockAddress(meta, b, n, N);
            const uint8_t* payload = payload_base + address.linear * NATIVE_QUANTISEDTraits<FMT>::payload_bytes;
            moe_decode_native_quantised_groups<FMT>(payload, packed_groups);
            const auto words = native_quantised_block_words<FMT>(meta, address);

            #pragma unroll
            for (int tile_row = 0; tile_row < ROWS_PER_TILE; ++tile_row)
            {
                const unsigned row = row_base + tile_row;
                if (row >= active_m)
                    continue;
                native_quantised_small_m_accumulate_row<FMT>(
                    part[tile_row], d_A_int8, d_scale_A_blockwise, d_sum_A_blockwise,
                    row, K, blocks_per_row, b, packed_groups, payload, words);
            }
        }

        if (kblocks == 1)
        {
            #pragma unroll
            for (int tile_row = 0; tile_row < ROWS_PER_TILE; ++tile_row)
                total[tile_row] = part[tile_row];
        }
        else
        {
            #pragma unroll
            for (int tile_row = 0; tile_row < ROWS_PER_TILE; ++tile_row)
                total[tile_row] = rocm_native_quantised_accumulate_rn(total[tile_row], part[tile_row]);
        }
    }

    if (n_base < N)
    {
        float* out_base = projection.output;
        #pragma unroll
        for (int tile_row = 0; tile_row < ROWS_PER_TILE; ++tile_row)
        {
            const unsigned row = row_base + tile_row;
            if (row >= active_m)
                continue;
            const size_t out_idx = static_cast<size_t>(row) * static_cast<size_t>(N) + static_cast<size_t>(n_base);
            float value = total[tile_row];
            if constexpr (WithBias)
                value = value + resolved_bias;
            if constexpr (Fold)
                value = destination_fold.applyUpdate(value, out_base, out_idx, static_cast<int>(n_base));
            out_base[out_idx] = value;
        }
    }
}

template <int TILE_N, int ROWS_PER_TILE, NativeQuantisedFormat FMT, bool HasWork, bool Fold>
__global__ __launch_bounds__(TILE_N) void gemv_native_quantised_small_m_fused_kb_kernel_t(
    const int8_t* __restrict__ d_A_int8,
    const uint8_t* __restrict__ d_payload,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes d_meta,
    float* __restrict__ d_C_fp32,
    const float* __restrict__ d_scale_A_blockwise,
    const int32_t* __restrict__ d_sum_A_blockwise,
    int N, int K, int kblocks,
    llaminar2::DeviceRowRange rows, llaminar2::ProjectionRowWork work,
    llaminar2::rocm::ROCmFP32DestinationFold destination_fold)
{
    auto rowWork = llaminar2::projectionCursorFor<HasWork>(work, rows, int(blockIdx.z), int(gridDim.z), ROWS_PER_TILE);
    int row_first, active_m;
    const NativeQuantisedSmallMProjection projection{
        static_cast<unsigned>(N),
        blockIdx.x * TILE_N + threadIdx.x,
        d_payload,
        d_meta,
        nullptr,
        d_C_fp32,
        nullptr};
    while (rowWork.next(row_first, active_m))
    {
        gemv_native_quantised_small_m_fused_kb_body<TILE_N, ROWS_PER_TILE, FMT, false, Fold>(
            d_A_int8, d_scale_A_blockwise, d_sum_A_blockwise, projection,
            static_cast<unsigned>(K), static_cast<unsigned>(kblocks),
            static_cast<unsigned>(active_m), static_cast<unsigned>(row_first), destination_fold);
    }
}

/**
 * @brief Hardware-SPI single-wave `64x1` coalesced-LDS SMEM-A Q6_K fused-KB kernel (`M = 2..16`).
 *
 * Launches one wave64 (`64` threads) per live 64-column tile (`grid.x = ceil(N / 64)`), letting the
 * hardware SPI saturate all CUs evenly with zero orphan tail-wave cliffs across arbitrary `N`, TP
 * widths, and CU counts. Full tiles issue one 64B-aligned `buffer_load_dwordx4` (`1,024 B`) plus
 * one 64B-aligned `buffer_load_dwordx2` (`512 B`) into a 16B-aligned 1,536 B LDS scratch via
 * `ds_write_b128` + `ds_write_b64` and `3x ds_read_b64` (zero barriers, zero cache-line straddles),
 * paired with a 1 KB `s_qh_lut[256]` and 1-row-ahead software-pipelined `s_load_dwordx8` activation
 * prefetch (`2,560 B` LDS/CTA, `0B` spills/private, `0-ULP` parity with canonical serial M=1).
 */
template <int ROWS_PER_TILE, bool Coded, bool SingleKB, bool HasWork, bool Fold>
__global__ __launch_bounds__(64)
void gemv_native_quantised_small_m_q6k_64x1_fused_kb_kernel_t(
    const int8_t* __restrict__ d_A_int8,
    const uint8_t* __restrict__ d_payload,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes d_meta,
    float* __restrict__ d_C_fp32,
    const float* __restrict__ d_scale_A_blockwise,
    const int32_t* __restrict__ d_sum_A_blockwise,
    int N_in, int K_in, int kblocks_in,
    llaminar2::DeviceRowRange rows, llaminar2::ProjectionRowWork work,
    llaminar2::rocm::ROCmFP32DestinationFold destination_fold)
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__) && defined(__clang__)
    (void)d_sum_A_blockwise;
    const unsigned N = static_cast<unsigned>(N_in);
    const unsigned K = static_cast<unsigned>(K_in);
    const unsigned kblocks = static_cast<unsigned>(kblocks_in);
    const unsigned blocks_per_row = K >> 5;
    const unsigned b_per = (blocks_per_row + kblocks - 1u) / kblocks;

    const unsigned lane = threadIdx.x & 63u;
    const unsigned tile = blockIdx.x;
    const unsigned total_tiles64 = (N + 63u) >> 6;
    if (tile >= total_tiles64)
        return;

    __shared__ __align__(16) uint32_t s_w[384];
    __shared__ uint32_t s_qh_lut[256];
    #pragma unroll
    for (unsigned i = lane; i < 256u; i += 64u)
        s_qh_lut[i] = small_m_q6_expand_qh(i);
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

    const SmallMSlcRsrc r_pay = small_m_make_slc_rsrc(d_payload);
    const SmallMSlcRsrc r_pri = small_m_make_slc_rsrc(d_meta.primary);
    const auto* sec_base = static_cast<const uint16_t*>(d_meta.secondary);
    const SmallMSlcRsrc r_sec = sec_base ? small_m_make_slc_rsrc(sec_base) : r_pri;
    const uint32_t sb_phase = d_meta.superblock_phase;
    const uint32_t step_w = N * 24u;
    const uint32_t step_sc = N * 2u;

    const unsigned col0 = tile << 6;
    const unsigned n_base = col0 + lane;
    const unsigned n = (n_base < N) ? n_base : (N - 1u);
    const bool full = (col0 + 64u <= N);
    const uint32_t c_base = col0 * 24u;
    const uint32_t cv_lo = full ? (c_base + (lane << 4)) : (n * 24u);
    const uint32_t cv_hi = full ? (c_base + 1024u + (lane << 3)) : (n * 24u + 16u);
    const uint32_t voff_sc = n * 2u;

    // Stage `ProjectionRowWork` spans in LDS before entering the K-loop so ZERO cursor
    // SGPRs stay live across decoder lifetimes (eliminates 90+ SGPR spills on HasWork=true).
    __shared__ int s_hw_first[HasWork ? 16 : 1];
    __shared__ int s_hw_end[HasWork ? 16 : 1];
    int hw_span_count = 0;
    if constexpr (HasWork)
    {
        auto rowWork = llaminar2::projectionCursorFor<true>(work, rows, int(blockIdx.z), int(gridDim.z), ROWS_PER_TILE);
        int rf, am;
        while (rowWork.next(rf, am))
        {
            if (hw_span_count >= 16)
                __builtin_trap();
            if (lane == 0u)
            {
                s_hw_first[hw_span_count] = rf;
                s_hw_end[hw_span_count] = am;
            }
            ++hw_span_count;
        }
        if (hw_span_count == 0)
            return;
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    }

    auto legacyWork = llaminar2::projectionCursorFor<false>(work, rows, int(blockIdx.z), int(gridDim.z), ROWS_PER_TILE);
    int hw_span_idx = 0;
    int row_first, active_m_i;
    auto nextSpan = [&]() __attribute__((always_inline)) -> bool {
        if constexpr (HasWork)
        {
            if (hw_span_idx >= hw_span_count)
                return false;
            row_first = __builtin_amdgcn_readfirstlane(s_hw_first[hw_span_idx]);
            active_m_i = __builtin_amdgcn_readfirstlane(s_hw_end[hw_span_idx]);
            ++hw_span_idx;
            return true;
        }
        else
        {
            return legacyWork.next(row_first, active_m_i);
        }
    };

    while (nextSpan())
    {
        const unsigned row_base = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(row_first));
        const unsigned active_m = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(active_m_i));
        const unsigned tile_rows_live = (row_base < active_m)
            ? min(static_cast<unsigned>(ROWS_PER_TILE), active_m - row_base) : 0u;
        if (tile_rows_live == 0u)
            continue;
        const unsigned max_live_offset = tile_rows_live - 1u;
        // Bit r is 1 iff advancing from row r to row r+1 stays within tile_rows_live (1 SGPR total).
        const uint32_t row_step_mask = (1u << max_live_offset) - 1u;
        const size_t base_row_blk = static_cast<size_t>(row_base) * static_cast<size_t>(blocks_per_row);
        const int8_t* const a_tile_base = d_A_int8 + (base_row_blk << 5);
        const float* const as_tile_base = d_scale_A_blockwise + base_row_blk;

        float part[ROWS_PER_TILE];
        float total[SingleKB ? 1 : ROWS_PER_TILE];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_TILE; ++r)
        {
            part[r] = 0.0f;
            if constexpr (!SingleKB)
                total[r] = 0.0f;
        }

        uint32_t pw = 0u;
        uint32_t ps = 0u;
        uint32_t sb_cached = 0xFFFFFFFFu;
        uint16_t d_cached = 0u;
        unsigned in_part = 0u;
        unsigned completed_parts = 0u;

        struct Q6Raw64 { uint4 w0; uint2 w1; uint16_t pri; uint16_t sec; };
        auto fetchW = [&](unsigned b) __attribute__((always_inline)) -> Q6Raw64 {
            Q6Raw64 q;
            q.w0 = small_m_nt_load4(r_pay, cv_lo, pw);
            q.w1 = small_m_nt_load2(r_pay, cv_hi, pw);
            if constexpr (Coded)
            {
                q.sec = small_m_slc_load16(r_pri, voff_sc, ps);
                const uint32_t sb = static_cast<uint32_t>(
                    __builtin_amdgcn_readfirstlane(static_cast<int>((b + sb_phase) >> 3)));
                if (sb != sb_cached)
                {
                    sb_cached = sb;
                    d_cached = small_m_slc_load16(r_sec, voff_sc, sb * step_sc);
                }
                q.pri = d_cached;
            }
            else
            {
                q.pri = small_m_slc_load16(r_pri, voff_sc, ps);
                q.sec = small_m_slc_load16(r_sec, voff_sc, ps);
            }
            pw += step_w;
            ps += step_sc;
            return q;
        };

        auto consumeW = [&](unsigned b, const Q6Raw64& raw) __attribute__((always_inline)) {
            uint32_t ql0, ql1, ql2, ql3, qh0, qh1;
            if (full)
            {
                using RawU32x4 = uint32_t __attribute__((ext_vector_type(4)));
                using RawU32x2 = uint32_t __attribute__((ext_vector_type(2)));
                reinterpret_cast<RawU32x4*>(s_w)[lane] = {raw.w0.x, raw.w0.y, raw.w0.z, raw.w0.w};
                reinterpret_cast<RawU32x2*>(s_w + 256u)[lane] = {raw.w1.x, raw.w1.y};
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                const RawU32x2* rp2 = reinterpret_cast<const RawU32x2*>(s_w) + lane * 3u;
                const RawU32x2 t0 = rp2[0];
                const RawU32x2 t1 = rp2[1];
                const RawU32x2 t2 = rp2[2];
                ql0 = t0[0]; ql1 = t0[1]; ql2 = t1[0]; ql3 = t1[1]; qh0 = t2[0]; qh1 = t2[1];
            }
            else
            {
                ql0 = raw.w0.x; ql1 = raw.w0.y; ql2 = raw.w0.z; ql3 = raw.w0.w;
                qh0 = raw.w1.x; qh1 = raw.w1.y;
            }

            const int32_t w0 = static_cast<int32_t>((ql0 & 0x0F0F0F0Fu) | s_qh_lut[qh0 & 0xFFu]);
            const int32_t w1 = static_cast<int32_t>((ql1 & 0x0F0F0F0Fu) | s_qh_lut[(qh0 >> 8) & 0xFFu]);
            const int32_t w2 = static_cast<int32_t>((ql2 & 0x0F0F0F0Fu) | s_qh_lut[(qh0 >> 16) & 0xFFu]);
            const int32_t w3 = static_cast<int32_t>((ql3 & 0x0F0F0F0Fu) | s_qh_lut[qh0 >> 24]);
            const int32_t w4 = static_cast<int32_t>(((ql0 >> 4) & 0x0F0F0F0Fu) | s_qh_lut[qh1 & 0xFFu]);
            const int32_t w5 = static_cast<int32_t>(((ql1 >> 4) & 0x0F0F0F0Fu) | s_qh_lut[(qh1 >> 8) & 0xFFu]);
            const int32_t w6 = static_cast<int32_t>(((ql2 >> 4) & 0x0F0F0F0Fu) | s_qh_lut[(qh1 >> 16) & 0xFFu]);
            const int32_t w7 = static_cast<int32_t>(((ql3 >> 4) & 0x0F0F0F0Fu) | s_qh_lut[qh1 >> 24]);
            const auto ws = rocm_native_quantised_load_dual_weight_scales<NATIVE_QUANTISED_Q6_K>(raw.pri, raw.sec);

            // 1-row-ahead software-pipelined SMEM-A via direct advancing row pointers: hides row r+1's
            // s_load_dwordx8 latency behind row r's 8x v_dot4 + dual-scale FP32 commit. Opaque `m`
            // keeps LLVM from LICM-hoisting 30 per-row stride SGPRs out of the K-loop (SS=0).
            const int8_t* a_ptr = a_tile_base + (static_cast<size_t>(b) << 5);
            const float* as_ptr = as_tile_base + static_cast<size_t>(b);
            uint32_t m = row_step_mask;
            asm volatile("" : "+s"(m));
            SmallMSmemI8 a_cur = small_m_smem_load_a8_ptr(a_ptr);
            float as_cur = small_m_smem_load_f32_ptr(as_ptr);
            #pragma unroll
            for (int r = 0; r < ROWS_PER_TILE; ++r)
            {
                SmallMSmemI8 a_nxt;
                float as_nxt = 0.0f;
                if (r + 1 < ROWS_PER_TILE)
                {
                    const bool adv = (m & 1u) != 0u;
                    m >>= 1;
                    a_ptr += adv ? K : 0u;
                    as_ptr += adv ? blocks_per_row : 0u;
                    a_nxt = small_m_smem_load_a8_ptr(a_ptr);
                    as_nxt = small_m_smem_load_f32_ptr(as_ptr);
                }

                // Interleave dlo/dhi accumulators to hide 4-cycle Vega20 v_dot4 RAW latency (bit-exact).
                int32_t dlo = ::llaminar2::rocm_integer_contract::signedDot4(a_cur.lo.x, w0, 0);
                int32_t dhi = ::llaminar2::rocm_integer_contract::signedDot4(a_cur.hi.x, w4, 0);
                dlo = ::llaminar2::rocm_integer_contract::signedDot4(a_cur.lo.y, w1, dlo);
                dhi = ::llaminar2::rocm_integer_contract::signedDot4(a_cur.hi.y, w5, dhi);
                dlo = ::llaminar2::rocm_integer_contract::signedDot4(a_cur.lo.z, w2, dlo);
                dhi = ::llaminar2::rocm_integer_contract::signedDot4(a_cur.hi.z, w6, dhi);
                dlo = ::llaminar2::rocm_integer_contract::signedDot4(a_cur.lo.w, w3, dlo);
                dhi = ::llaminar2::rocm_integer_contract::signedDot4(a_cur.hi.w, w7, dhi);
                part[r] = rocm_native_quantised_commit_dual_scale_block(
                    part[r], dlo, dhi, ws.low, ws.high, as_cur);

                asm volatile("" : "+v"(part[r]) :: "memory");
                if (r + 1 < ROWS_PER_TILE)
                {
                    a_cur = a_nxt;
                    as_cur = as_nxt;
                }
            }

            if constexpr (!SingleKB)
            {
                // SingleKB == false is dispatched exclusively for kblocks > 1.
                ++in_part;
                if (in_part == b_per || b + 1u == blocks_per_row)
                {
                    #pragma unroll
                    for (int r = 0; r < ROWS_PER_TILE; ++r)
                    {
                        total[r] = rocm_native_quantised_accumulate_rn(total[r], part[r]);
                        part[r] = 0.0f;
                    }
                    in_part = 0u;
                    ++completed_parts;
                }
            }
        };

        if (blocks_per_row > 0u)
        {
            Q6Raw64 cur = fetchW(0u);
            #pragma unroll 1
            for (unsigned b = 0u; b + 1u < blocks_per_row; ++b)
            {
                const Q6Raw64 nxt = fetchW(b + 1u);
                consumeW(b, cur);
                cur = nxt;
            }
            consumeW(blocks_per_row - 1u, cur);
        }

        if constexpr (!SingleKB)
        {
            if (kblocks > 1u && completed_parts < kblocks)
            {
                #pragma unroll
                for (int r = 0; r < ROWS_PER_TILE; ++r)
                    total[r] = rocm_native_quantised_accumulate_rn(total[r], 0.0f);
            }
        }

        if (n_base < N)
        {
            #pragma unroll
            for (int r = 0; r < ROWS_PER_TILE; ++r)
            {
                if (static_cast<unsigned>(r) >= tile_rows_live)
                    break;
                const unsigned row = row_base + static_cast<unsigned>(r);
                const size_t out_idx = static_cast<size_t>(row) * static_cast<size_t>(N) + static_cast<size_t>(n_base);
                float value;
                if constexpr (SingleKB)
                    value = part[r];
                else
                    value = total[r];
                if constexpr (Fold)
                    value = destination_fold.applyUpdate(value, d_C_fp32, out_idx, static_cast<int>(n_base));
                d_C_fp32[out_idx] = value;
            }
        }
    }
#else
    (void)d_A_int8; (void)d_payload; (void)d_meta; (void)d_C_fp32;
    (void)d_scale_A_blockwise; (void)d_sum_A_blockwise;
    (void)N_in; (void)K_in; (void)kblocks_in; (void)rows; (void)work; (void)destination_fold;
    __builtin_trap();
#endif
}

/**
 * @brief Hardware-SPI single-wave `64x1` coalesced-LDS SMEM-A Q8_0 fused-KB kernel (`M = 2..16`).
 *
 * Launches one wave64 (`64` threads) per live 64-column tile (`grid.x = ceil(N / 64)`), letting the
 * hardware SPI keep all CUs 100% fed with zero tail-wave cliffs and zero SGPR spills across arbitrary
 * `N`, TP widths, and CU counts. Uses two 100%-coalesced `buffer_load_dwordx4` (`2 x 1,024 B`) into
 * a 16B-aligned 2 KB LDS scratch via `2x ds_write_b128` + `2x ds_read_b128` (zero barriers), paired
 * with 2-row SMEM-A Scalar K-Cache windows (`0B` spills/private, `0-ULP` parity with serial M=1).
 */
template <int ROWS_PER_TILE, bool SingleKB, bool HasWork, bool Fold>
__global__ __launch_bounds__(64)
void gemv_native_quantised_small_m_q8_64x1_fused_kb_kernel_t(
    const int8_t* __restrict__ d_A_int8,
    const uint8_t* __restrict__ d_payload,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes d_meta,
    float* __restrict__ d_C_fp32,
    const float* __restrict__ d_scale_A_blockwise,
    const int32_t* __restrict__ d_sum_A_blockwise,
    int N_in, int K_in, int kblocks_in,
    llaminar2::DeviceRowRange rows, llaminar2::ProjectionRowWork work,
    llaminar2::rocm::ROCmFP32DestinationFold destination_fold)
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__) && defined(__clang__)
    (void)d_sum_A_blockwise;
    const unsigned N = static_cast<unsigned>(N_in);
    const unsigned K = static_cast<unsigned>(K_in);
    const unsigned kblocks = static_cast<unsigned>(kblocks_in);
    const unsigned blocks_per_row = K >> 5;
    const unsigned b_per = (blocks_per_row + kblocks - 1u) / kblocks;

    const unsigned lane = threadIdx.x & 63u;
    const unsigned tile = blockIdx.x;
    const unsigned total_tiles64 = (N + 63u) >> 6;
    if (tile >= total_tiles64)
        return;

    const SmallMSlcRsrc r_pay = small_m_make_slc_rsrc(d_payload);
    const SmallMSlcRsrc r_pri = small_m_make_slc_rsrc(d_meta.primary);
    const uint32_t step_w = N * 32u;
    const uint32_t step_sc = N * 2u;

    constexpr bool TotalInLds = (!SingleKB && ROWS_PER_TILE == 16);
    __shared__ __align__(16) uint32_t s_w[512];
    __shared__ float s_total[TotalInLds ? (ROWS_PER_TILE * 64) : 1];

    const unsigned col0 = tile << 6;
    const unsigned n_base = col0 + lane;
    const unsigned n = (n_base < N) ? n_base : (N - 1u);
    const unsigned c_lo = min(col0 + (lane >> 1), N - 1u);
    const unsigned c_hi = min(col0 + 32u + (lane >> 1), N - 1u);
    const uint32_t cv0 = c_lo * 32u + ((lane & 1u) << 4);
    const uint32_t cv1 = c_hi * 32u + ((lane & 1u) << 4);
    const uint32_t voff_sc = n * 2u;

    // Stage `ProjectionRowWork` spans in LDS before entering the K-loop so ZERO cursor
    // SGPRs stay live across decoder lifetimes (eliminates 90+ SGPR spills on HasWork=true).
    __shared__ int s_hw_first[HasWork ? 16 : 1];
    __shared__ int s_hw_end[HasWork ? 16 : 1];
    int hw_span_count = 0;
    if constexpr (HasWork)
    {
        auto rowWork = llaminar2::projectionCursorFor<true>(work, rows, int(blockIdx.z), int(gridDim.z), ROWS_PER_TILE);
        int rf, am;
        while (rowWork.next(rf, am))
        {
            if (hw_span_count >= 16)
                __builtin_trap();
            if (lane == 0u)
            {
                s_hw_first[hw_span_count] = rf;
                s_hw_end[hw_span_count] = am;
            }
            ++hw_span_count;
        }
        if (hw_span_count == 0)
            return;
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    }

    auto legacyWork = llaminar2::projectionCursorFor<false>(work, rows, int(blockIdx.z), int(gridDim.z), ROWS_PER_TILE);
    int hw_span_idx = 0;
    int row_first, active_m_i;
    auto nextSpan = [&]() __attribute__((always_inline)) -> bool {
        if constexpr (HasWork)
        {
            if (hw_span_idx >= hw_span_count)
                return false;
            row_first = __builtin_amdgcn_readfirstlane(s_hw_first[hw_span_idx]);
            active_m_i = __builtin_amdgcn_readfirstlane(s_hw_end[hw_span_idx]);
            ++hw_span_idx;
            return true;
        }
        else
        {
            return legacyWork.next(row_first, active_m_i);
        }
    };

    while (nextSpan())
    {
        const unsigned row_base = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(row_first));
        const unsigned active_m = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(active_m_i));
        const unsigned tile_rows_live = (row_base < active_m)
            ? min(static_cast<unsigned>(ROWS_PER_TILE), active_m - row_base) : 0u;
        if (tile_rows_live == 0u)
            continue;
        const unsigned max_live_offset = tile_rows_live - 1u;
        // Bit r is 1 iff advancing from row r to row r+1 stays within tile_rows_live (1 SGPR total).
        const uint32_t row_step_mask = (1u << max_live_offset) - 1u;
        const size_t base_row_blk = static_cast<size_t>(row_base) * static_cast<size_t>(blocks_per_row);
        const int8_t* const a_tile_base = d_A_int8 + (base_row_blk << 5);
        const float* const as_tile_base = d_scale_A_blockwise + base_row_blk;

        float part[ROWS_PER_TILE];
        float total[(SingleKB || TotalInLds) ? 1 : ROWS_PER_TILE];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_TILE; ++r)
        {
            part[r] = 0.0f;
            if constexpr (TotalInLds)
                s_total[static_cast<unsigned>(r) * 64u + lane] = 0.0f;
            else if constexpr (!SingleKB)
                total[r] = 0.0f;
        }
        unsigned in_part = 0u;
        unsigned completed_parts = 0u;
        uint32_t pw = 0u;
        uint32_t ps = 0u;

        struct Q8Raw64
        {
            uint32_t a0, a1, a2, a3;
            uint32_t b0, b1, b2, b3;
            uint16_t sc;
        };
        auto fetchW = [&]() __attribute__((always_inline)) -> Q8Raw64 {
            const uint4 w0 = small_m_nt_load4(r_pay, cv0, pw);
            const uint4 w1 = small_m_nt_load4(r_pay, cv1, pw);
            const uint16_t sc = small_m_slc_load16(r_pri, voff_sc, ps);
            pw += step_w;
            ps += step_sc;
            return Q8Raw64{w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w, sc};
        };

        auto consumeW = [&](unsigned b, const Q8Raw64& raw) __attribute__((always_inline)) {
            using RawU32x4 = uint32_t __attribute__((ext_vector_type(4)));
            reinterpret_cast<RawU32x4*>(s_w)[lane] = {raw.a0, raw.a1, raw.a2, raw.a3};
            reinterpret_cast<RawU32x4*>(s_w + 256u)[lane] = {raw.b0, raw.b1, raw.b2, raw.b3};
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            const RawU32x4* r4 = reinterpret_cast<const RawU32x4*>(s_w) + (lane << 1);
            const RawU32x4 wl = r4[0];
            const RawU32x4 wh = r4[1];
            const float ws = rocm_native_quantised_load_single_weight_scale<NATIVE_QUANTISED_Q8_0>(raw.sc, 0);
            // Pair two rows per SMEM fetch window via direct advancing row pointers to overlap
            // K-cache latency with v_dot4. Opaque `m` prevents LLVM from LICM-hoisting 30 per-row
            // stride SGPRs out of the K-loop (keeps S<=60, SS=0 across M=2..16).
            static_assert((ROWS_PER_TILE % 2) == 0, "64x1 small-M requires even ROWS_PER_TILE");
            const int8_t* a_ptr = a_tile_base + (static_cast<size_t>(b) << 5);
            const float* as_ptr = as_tile_base + static_cast<size_t>(b);
            uint32_t m = row_step_mask;
            asm volatile("" : "+s"(m));
            #pragma unroll
            for (int r = 0; r < ROWS_PER_TILE; r += 2)
            {
                const SmallMSmemI8 a0 = small_m_smem_load_a8_ptr(a_ptr);
                const float as0 = small_m_smem_load_f32_ptr(as_ptr);
                const bool adv0 = (m & 1u) != 0u;
                m >>= 1;
                a_ptr += adv0 ? K : 0u;
                as_ptr += adv0 ? blocks_per_row : 0u;
                const SmallMSmemI8 a1 = small_m_smem_load_a8_ptr(a_ptr);
                const float as1 = small_m_smem_load_f32_ptr(as_ptr);
                if (r + 2 < ROWS_PER_TILE)
                {
                    const bool adv1 = (m & 1u) != 0u;
                    m >>= 1;
                    a_ptr += adv1 ? K : 0u;
                    as_ptr += adv1 ? blocks_per_row : 0u;
                }

                // Interleave row pair d0/d1 dot4 chains to hide 4-cycle Vega20 v_dot4 RAW latency.
                int32_t d0 = ::llaminar2::rocm_integer_contract::signedDot4(a0.lo.x, static_cast<int32_t>(wl[0]), 0);
                int32_t d1 = ::llaminar2::rocm_integer_contract::signedDot4(a1.lo.x, static_cast<int32_t>(wl[0]), 0);
                d0 = ::llaminar2::rocm_integer_contract::signedDot4(a0.lo.y, static_cast<int32_t>(wl[1]), d0);
                d1 = ::llaminar2::rocm_integer_contract::signedDot4(a1.lo.y, static_cast<int32_t>(wl[1]), d1);
                d0 = ::llaminar2::rocm_integer_contract::signedDot4(a0.lo.z, static_cast<int32_t>(wl[2]), d0);
                d1 = ::llaminar2::rocm_integer_contract::signedDot4(a1.lo.z, static_cast<int32_t>(wl[2]), d1);
                d0 = ::llaminar2::rocm_integer_contract::signedDot4(a0.lo.w, static_cast<int32_t>(wl[3]), d0);
                d1 = ::llaminar2::rocm_integer_contract::signedDot4(a1.lo.w, static_cast<int32_t>(wl[3]), d1);
                d0 = ::llaminar2::rocm_integer_contract::signedDot4(a0.hi.x, static_cast<int32_t>(wh[0]), d0);
                d1 = ::llaminar2::rocm_integer_contract::signedDot4(a1.hi.x, static_cast<int32_t>(wh[0]), d1);
                d0 = ::llaminar2::rocm_integer_contract::signedDot4(a0.hi.y, static_cast<int32_t>(wh[1]), d0);
                d1 = ::llaminar2::rocm_integer_contract::signedDot4(a1.hi.y, static_cast<int32_t>(wh[1]), d1);
                d0 = ::llaminar2::rocm_integer_contract::signedDot4(a0.hi.z, static_cast<int32_t>(wh[2]), d0);
                d1 = ::llaminar2::rocm_integer_contract::signedDot4(a1.hi.z, static_cast<int32_t>(wh[2]), d1);
                d0 = ::llaminar2::rocm_integer_contract::signedDot4(a0.hi.w, static_cast<int32_t>(wh[3]), d0);
                d1 = ::llaminar2::rocm_integer_contract::signedDot4(a1.hi.w, static_cast<int32_t>(wh[3]), d1);
                part[r] = rocm_native_quantised_commit_single_scale_block(part[r], d0, ws, as0);
                part[r + 1] = rocm_native_quantised_commit_single_scale_block(part[r + 1], d1, ws, as1);

                asm volatile("" : "+v"(part[r]), "+v"(part[r + 1]));
            }
            if constexpr (!SingleKB)
            {
                // SingleKB == false is dispatched exclusively for kblocks > 1.
                ++in_part;
                if (in_part == b_per || b + 1u == blocks_per_row)
                {
                    #pragma unroll
                    for (int r = 0; r < ROWS_PER_TILE; ++r)
                    {
                        if constexpr (TotalInLds)
                        {
                            const unsigned idx = static_cast<unsigned>(r) * 64u + lane;
                            s_total[idx] = rocm_native_quantised_accumulate_rn(s_total[idx], part[r]);
                        }
                        else
                        {
                            total[r] = rocm_native_quantised_accumulate_rn(total[r], part[r]);
                        }
                        part[r] = 0.0f;
                    }
                    in_part = 0u;
                    ++completed_parts;
                }
            }
        };

        if (blocks_per_row > 0u)
        {
            Q8Raw64 cur = fetchW();
            #pragma unroll 1
            for (unsigned b = 0u; b + 1u < blocks_per_row; ++b)
            {
                const Q8Raw64 nxt = fetchW();
                consumeW(b, cur);
                cur = nxt;
            }
            consumeW(blocks_per_row - 1u, cur);
        }

        if constexpr (!SingleKB)
        {
            if (kblocks > 1u && completed_parts < kblocks)
            {
                #pragma unroll
                for (int r = 0; r < ROWS_PER_TILE; ++r)
                {
                    if constexpr (TotalInLds)
                    {
                        const unsigned idx = static_cast<unsigned>(r) * 64u + lane;
                        s_total[idx] = rocm_native_quantised_accumulate_rn(s_total[idx], 0.0f);
                    }
                    else
                    {
                        total[r] = rocm_native_quantised_accumulate_rn(total[r], 0.0f);
                    }
                }
            }
        }

        if (n_base < N)
        {
            #pragma unroll
            for (int r = 0; r < ROWS_PER_TILE; ++r)
            {
                if (static_cast<unsigned>(r) >= tile_rows_live)
                    break;
                const unsigned row = row_base + static_cast<unsigned>(r);
                const size_t out_idx = static_cast<size_t>(row) * static_cast<size_t>(N) + static_cast<size_t>(n_base);
                float value;
                if constexpr (SingleKB)
                    value = part[r];
                else if constexpr (TotalInLds)
                    value = s_total[static_cast<unsigned>(r) * 64u + lane];
                else
                    value = total[r];
                if constexpr (Fold)
                    value = destination_fold.applyUpdate(value, d_C_fp32, out_idx, static_cast<int>(n_base));
                d_C_fp32[out_idx] = value;
            }
        }
    }
#else
    (void)d_A_int8; (void)d_payload; (void)d_meta; (void)d_C_fp32;
    (void)d_scale_A_blockwise; (void)d_sum_A_blockwise;
    (void)N_in; (void)K_in; (void)kblocks_in; (void)rows; (void)work; (void)destination_fold;
    __builtin_trap();
#endif
}

/**
 * @brief Persistent CU-grid 16-wave (1 wave per K-partition) GFX906 small-M Q8_0 kernel
 *        (`M = 4..16`, `2 <= kb <= 16`, arbitrary `total_tiles64 >= 32`).
 *
 * Uses a CU-sized persistent tile grid (`min(total_tiles64, compute_units)` CTAs x `1024T`) with
 * coalesced `cv0/cv1` `s_w` staging, 2-row interleaved `v_dot4` + post-issue SMEM prefetch
 * (`accPairFixSM`), and single-pass `Fold16` (`64 KB` 16-slot when `!HasWork`, `61.4 KB` 15-slot
 * self-owned when `HasWork`), keeping `V <= 56, PRIV = 0` (`4 waves/SIMD = 16 waves/CU`) and strict
 * `0-ULP` ascending `p = 0..kb-1` reduction equivalence across `N = 2560`, `10240`, `62080`, `248320`.
 */
template <int ROWS_PER_TILE, bool HasWork, bool Fold>
__global__ __launch_bounds__(1024, 1)
void gemv_native_quantised_small_m_q8_64x16w_kb_kernel_t(
    const int8_t* __restrict__ d_A_int8,
    const uint8_t* __restrict__ d_payload,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes d_meta,
    float* __restrict__ d_C_fp32,
    const float* __restrict__ d_scale_A_blockwise,
    const int32_t* __restrict__ d_sum_A_blockwise,
    int N_in, int K_in, int kblocks_in,
    llaminar2::DeviceRowRange rows, llaminar2::ProjectionRowWork work,
    llaminar2::rocm::ROCmFP32DestinationFold destination_fold)
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__) && defined(__clang__)
    (void)d_sum_A_blockwise;
    static_assert((ROWS_PER_TILE % 2) == 0 && ROWS_PER_TILE <= 16);
    const unsigned N = static_cast<unsigned>(N_in);
    const unsigned K = static_cast<unsigned>(K_in);
    const unsigned kblocks = static_cast<unsigned>(kblocks_in);
    const unsigned blocks_per_row = K >> 5;
    const unsigned b_per = (blocks_per_row + kblocks - 1u) / kblocks;

    const unsigned tid = threadIdx.x;
    const unsigned wave = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(tid >> 6)));
    const unsigned lane = tid & 63u;
    const unsigned total_tiles64 = (N + 63u) >> 6;
    if (blockIdx.x >= total_tiles64)
        return;

    constexpr bool kUse15SlotFold = (ROWS_PER_TILE == 16) && HasWork;
    constexpr int kFoldSlots = kUse15SlotFold ? 15 : 16;
    union alignas(16) SharedBank
    {
        uint32_t s_w[16][512];                        // 32,768 B (2 KB/wave, zero inter-wave barriers in K-loop)
        float s_fold[ROWS_PER_TILE][kFoldSlots][64];  // 65,536 B (16x16 !HasWork) / 61,440 B (16x15 HasWork) / <=32,768 B (M<=8)
    };
    __shared__ SharedBank sh;
    __shared__ int s_hw_first[HasWork ? 16 : 1];
    __shared__ int s_hw_end[HasWork ? 16 : 1];

    const SmallMSlcRsrc r_pay = small_m_make_slc_rsrc(d_payload);
    const SmallMSlcRsrc r_pri = small_m_make_slc_rsrc(d_meta.primary);
    const uint32_t step_w = N * 32u;
    const uint32_t step_sc = N * 2u;

    const unsigned b_start = wave * b_per;
    const unsigned b_end = (wave < kblocks && b_start < blocks_per_row)
        ? min(b_start + b_per, blocks_per_row) : b_start;

    int hw_span_count = 0;
    if constexpr (HasWork)
    {
        if (wave == 0u)
        {
            auto rowWork = llaminar2::projectionCursorFor<true>(work, rows, int(blockIdx.z), int(gridDim.z), ROWS_PER_TILE);
            int rf, am;
            while (rowWork.next(rf, am))
            {
                if (hw_span_count >= 16)
                    __builtin_trap();
                if (lane == 0u)
                {
                    s_hw_first[hw_span_count] = rf;
                    s_hw_end[hw_span_count] = am;
                }
                ++hw_span_count;
            }
        }
        __shared__ int s_hw_cnt;
        if (tid == 0u)
            s_hw_cnt = hw_span_count;
        __syncthreads();
        hw_span_count = __builtin_amdgcn_readfirstlane(s_hw_cnt);
        if (hw_span_count == 0)
            return;
    }

    auto legacyWork = llaminar2::projectionCursorFor<false>(work, rows, int(blockIdx.z), int(gridDim.z), ROWS_PER_TILE);
    int hw_span_idx = 0;
    int row_first, active_m_i;
    auto nextSpan = [&]() __attribute__((always_inline)) -> bool {
        if constexpr (HasWork)
        {
            if (hw_span_idx >= hw_span_count)
                return false;
            row_first = __builtin_amdgcn_readfirstlane(s_hw_first[hw_span_idx]);
            active_m_i = __builtin_amdgcn_readfirstlane(s_hw_end[hw_span_idx]);
            ++hw_span_idx;
            return true;
        }
        else
        {
            return legacyWork.next(row_first, active_m_i);
        }
    };

    using RawU32x4 = uint32_t __attribute__((ext_vector_type(4)));
    uint32_t* const my_sw = sh.s_w[wave];
    const unsigned grid_x = gridDim.x;

    while (nextSpan())
    {
        const unsigned row_base = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(row_first));
        const unsigned active_m = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(active_m_i));
        const unsigned tile_rows_live = (row_base < active_m)
            ? min(static_cast<unsigned>(ROWS_PER_TILE), active_m - row_base) : 0u;
        if (tile_rows_live == 0u)
            continue;
        const unsigned max_live_offset = tile_rows_live - 1u;
        const uint32_t row_step_mask = (1u << max_live_offset) - 1u;
        const size_t base_row_blk = static_cast<size_t>(row_base) * static_cast<size_t>(blocks_per_row);
        const int8_t* const a_tile_base = d_A_int8 + (base_row_blk << 5);
        const float* const as_tile_base = d_scale_A_blockwise + base_row_blk;

        #pragma unroll 1
        for (unsigned tile = blockIdx.x; tile < total_tiles64; tile += grid_x)
        {
            const unsigned col0 = tile << 6;
            const unsigned n_base = col0 + lane;
            const unsigned c_lo = min(col0 + (lane >> 1), N - 1u);
            const unsigned c_hi = min(col0 + 32u + (lane >> 1), N - 1u);
            const uint32_t cv0 = c_lo * 32u + ((lane & 1u) << 4);
            const uint32_t cv1 = c_hi * 32u + ((lane & 1u) << 4);
            const uint32_t voff_sc = ((n_base < N) ? n_base : (N - 1u)) * 2u;

            float part[ROWS_PER_TILE];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_TILE; ++r)
                part[r] = 0.0f;

            if (b_start < b_end)
            {
                uint32_t pw = b_start * step_w;
                uint32_t ps = b_start * step_sc;
                struct Q8Raw { uint32_t a0, a1, a2, a3, b0, b1, b2, b3; uint16_t sc; };
                auto fetchW = [&]() __attribute__((always_inline)) -> Q8Raw {
                    const uint4 w0 = small_m_nt_load4(r_pay, cv0, pw);
                    const uint4 w1 = small_m_nt_load4(r_pay, cv1, pw);
                    const uint16_t sc = small_m_slc_load16(r_pri, voff_sc, ps);
                    pw += step_w;
                    ps += step_sc;
                    return Q8Raw{w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w, sc};
                };
                auto stageAndDot = [&](unsigned b, const Q8Raw& raw, bool has_nxt, Q8Raw& nxt_out) __attribute__((always_inline)) {
                    reinterpret_cast<RawU32x4*>(my_sw)[lane] = {raw.a0, raw.a1, raw.a2, raw.a3};
                    reinterpret_cast<RawU32x4*>(my_sw + 256u)[lane] = {raw.b0, raw.b1, raw.b2, raw.b3};
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    const RawU32x4* r4 = reinterpret_cast<const RawU32x4*>(my_sw) + (lane << 1);
                    const RawU32x4 wl = r4[0];
                    const RawU32x4 wh = r4[1];
                    const float ws = rocm_native_quantised_load_single_weight_scale<NATIVE_QUANTISED_Q8_0>(raw.sc, 0);
                    if (has_nxt)
                        nxt_out = fetchW();

                    const int8_t* a_ptr = a_tile_base + (static_cast<size_t>(b) << 5);
                    const float* as_ptr = as_tile_base + static_cast<size_t>(b);
                    uint32_t m = row_step_mask;
                    asm volatile("" : "+s"(m));
                    SmallMSmemI8 a0 = small_m_smem_load_a8_ptr(a_ptr);
                    float as0 = small_m_smem_load_f32_ptr(as_ptr);
                    {
                        const bool adv0 = (m & 1u) != 0u;
                        m >>= 1;
                        a_ptr += adv0 ? K : 0u;
                        as_ptr += adv0 ? blocks_per_row : 0u;
                    }
                    SmallMSmemI8 a1 = small_m_smem_load_a8_ptr(a_ptr);
                    float as1 = small_m_smem_load_f32_ptr(as_ptr);
                    #pragma unroll
                    for (int r = 0; r < ROWS_PER_TILE; r += 2)
                    {
                        int32_t d0a = ::llaminar2::rocm_integer_contract::signedDot4(a0.lo.x, static_cast<int32_t>(wl[0]), 0);
                        int32_t d0b = ::llaminar2::rocm_integer_contract::signedDot4(a0.hi.x, static_cast<int32_t>(wh[0]), 0);
                        int32_t d1a = ::llaminar2::rocm_integer_contract::signedDot4(a1.lo.x, static_cast<int32_t>(wl[0]), 0);
                        int32_t d1b = ::llaminar2::rocm_integer_contract::signedDot4(a1.hi.x, static_cast<int32_t>(wh[0]), 0);
                        __builtin_amdgcn_sched_barrier(0);
                        SmallMSmemI8 na0{}, na1{};
                        float nas0 = 0.0f, nas1 = 0.0f;
                        if (r + 2 < ROWS_PER_TILE)
                        {
                            const bool adv1 = (m & 1u) != 0u;
                            m >>= 1;
                            a_ptr += adv1 ? K : 0u;
                            as_ptr += adv1 ? blocks_per_row : 0u;
                            na0 = small_m_smem_load_a8_ptr(a_ptr);
                            nas0 = small_m_smem_load_f32_ptr(as_ptr);
                            const bool adv2 = (m & 1u) != 0u;
                            m >>= 1;
                            a_ptr += adv2 ? K : 0u;
                            as_ptr += adv2 ? blocks_per_row : 0u;
                            na1 = small_m_smem_load_a8_ptr(a_ptr);
                            nas1 = small_m_smem_load_f32_ptr(as_ptr);
                        }
                        __builtin_amdgcn_sched_barrier(0);
                        d0a = ::llaminar2::rocm_integer_contract::signedDot4(a0.lo.y, static_cast<int32_t>(wl[1]), d0a);
                        d0b = ::llaminar2::rocm_integer_contract::signedDot4(a0.hi.y, static_cast<int32_t>(wh[1]), d0b);
                        d1a = ::llaminar2::rocm_integer_contract::signedDot4(a1.lo.y, static_cast<int32_t>(wl[1]), d1a);
                        d1b = ::llaminar2::rocm_integer_contract::signedDot4(a1.hi.y, static_cast<int32_t>(wh[1]), d1b);
                        d0a = ::llaminar2::rocm_integer_contract::signedDot4(a0.lo.z, static_cast<int32_t>(wl[2]), d0a);
                        d0b = ::llaminar2::rocm_integer_contract::signedDot4(a0.hi.z, static_cast<int32_t>(wh[2]), d0b);
                        d1a = ::llaminar2::rocm_integer_contract::signedDot4(a1.lo.z, static_cast<int32_t>(wl[2]), d1a);
                        d1b = ::llaminar2::rocm_integer_contract::signedDot4(a1.hi.z, static_cast<int32_t>(wh[2]), d1b);
                        d0a = ::llaminar2::rocm_integer_contract::signedDot4(a0.lo.w, static_cast<int32_t>(wl[3]), d0a);
                        d0b = ::llaminar2::rocm_integer_contract::signedDot4(a0.hi.w, static_cast<int32_t>(wh[3]), d0b);
                        d1a = ::llaminar2::rocm_integer_contract::signedDot4(a1.lo.w, static_cast<int32_t>(wl[3]), d1a);
                        d1b = ::llaminar2::rocm_integer_contract::signedDot4(a1.hi.w, static_cast<int32_t>(wh[3]), d1b);
                        part[r] = rocm_native_quantised_commit_single_scale_block(part[r], d0a + d0b, ws, as0);
                        part[r + 1] = rocm_native_quantised_commit_single_scale_block(part[r + 1], d1a + d1b, ws, as1);
                        asm volatile("" : "+v"(part[r]), "+v"(part[r + 1]));
                        a0 = na0; as0 = nas0; a1 = na1; as1 = nas1;
                    }
                };
                Q8Raw cur = fetchW();
                #pragma unroll 1
                for (unsigned b = b_start; b < b_end; ++b)
                {
                    Q8Raw nxt{};
                    const bool has_nxt = (b + 1u < b_end);
                    stageAndDot(b, cur, has_nxt, nxt);
                    cur = nxt;
                }
            }

            // Single-pass exact ascending p = 0..kblocks-1 fold in unioned LDS (16-slot !HasWork / 15-slot HasWork).
            __syncthreads();
            float self_acc = 0.0f;
            float* const fold_base = &sh.s_fold[0][0][0];
            if (wave < kblocks)
            {
                #pragma unroll
                for (int r = 0; r < ROWS_PER_TILE; ++r)
                {
                    if constexpr (kUse15SlotFold)
                    {
                        if (static_cast<unsigned>(r) == wave)
                            self_acc = part[r];
                        else
                            fold_base[(r * 15 + ((wave < static_cast<unsigned>(r)) ? wave : (wave - 1u))) * 64u + lane] = part[r];
                    }
                    else
                    {
                        sh.s_fold[r][wave][lane] = part[r];
                    }
                }
            }
            __syncthreads();
            if (wave < tile_rows_live && n_base < N)
            {
                float total = 0.0f;
                if constexpr (kUse15SlotFold)
                {
                    const float* const fp = fold_base + wave * (15u * 64u) + lane;
                    #pragma unroll
                    for (unsigned pi = 0u; pi < 16u; pi += 4u)
                    {
                        const unsigned s0 = (pi + 0u < wave) ? (pi + 0u) : ((pi + 0u > wave) ? (pi - 1u) : 0u);
                        const unsigned s1 = (pi + 1u < wave) ? (pi + 1u) : ((pi + 1u > wave) ? (pi + 0u) : 0u);
                        const unsigned s2 = (pi + 2u < wave) ? (pi + 2u) : ((pi + 2u > wave) ? (pi + 1u) : 0u);
                        const unsigned s3 = (pi + 3u < wave) ? (pi + 3u) : ((pi + 3u > wave) ? (pi + 2u) : 0u);
                        float fv0 = fp[s0 * 64u], fv1 = fp[s1 * 64u], fv2 = fp[s2 * 64u], fv3 = fp[s3 * 64u];
                        asm volatile("" : "+v"(fv0), "+v"(fv1), "+v"(fv2), "+v"(fv3));
                        if (pi + 0u == wave) fv0 = self_acc;
                        if (pi + 1u == wave) fv1 = self_acc;
                        if (pi + 2u == wave) fv2 = self_acc;
                        if (pi + 3u == wave) fv3 = self_acc;
                        if (pi + 0u < kblocks) total = rocm_native_quantised_accumulate_rn(total, fv0);
                        if (pi + 1u < kblocks) total = rocm_native_quantised_accumulate_rn(total, fv1);
                        if (pi + 2u < kblocks) total = rocm_native_quantised_accumulate_rn(total, fv2);
                        if (pi + 3u < kblocks) total = rocm_native_quantised_accumulate_rn(total, fv3);
                    }
                }
                else
                {
                    #pragma unroll
                    for (unsigned p = 0u; p < 16u; ++p)
                    {
                        if (p < kblocks)
                            total = rocm_native_quantised_accumulate_rn(total, sh.s_fold[wave][p][lane]);
                    }
                }
                const unsigned row = row_base + wave;
                const size_t out_idx = static_cast<size_t>(row) * static_cast<size_t>(N) + static_cast<size_t>(n_base);
                if constexpr (Fold)
                    total = destination_fold.applyUpdate(total, d_C_fp32, out_idx, static_cast<int>(n_base));
                d_C_fp32[out_idx] = total;
            }
            if (tile + grid_x < total_tiles64)
                __syncthreads();
        }
        if constexpr (HasWork)
            __syncthreads();
    }
#else
    (void)d_A_int8; (void)d_payload; (void)d_meta; (void)d_C_fp32;
    (void)d_scale_A_blockwise; (void)d_sum_A_blockwise;
    (void)N_in; (void)K_in; (void)kblocks_in; (void)rows; (void)work; (void)destination_fold;
    __builtin_trap();
#endif
}

/**
 * @brief Persistent CU-grid 16-wave (1 wave per K-partition) GFX906 small-M Q6_K kernel
 *        (`M = 4..16`, `2 <= kb <= 16`, arbitrary `total_tiles64 >= 32`).
 *
 * Uses a CU-sized persistent tile grid (`min(total_tiles64, compute_units)` CTAs x `1024T`) with
 * `1x` `s_qh_lut[256]` init, coalesced `cv_lo/cv_hi` `s_w` staging, 2-row interleaved `v_dot4` +
 * post-issue SMEM prefetch (`accPairFixSM`), and single-pass 15-slot self-owned `Fold16` (`61.4 KB` +
 * `1 KB` LUT = `62.5 KB <= 64 KB`), keeping `V <= 64, PRIV = 0` and strict `0-ULP` parity.
 */
template <int ROWS_PER_TILE, bool Coded, bool HasWork, bool Fold>
__global__ __launch_bounds__(1024, 1)
void gemv_native_quantised_small_m_q6k_64x16w_kb_kernel_t(
    const int8_t* __restrict__ d_A_int8,
    const uint8_t* __restrict__ d_payload,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes d_meta,
    float* __restrict__ d_C_fp32,
    const float* __restrict__ d_scale_A_blockwise,
    const int32_t* __restrict__ d_sum_A_blockwise,
    int N_in, int K_in, int kblocks_in,
    llaminar2::DeviceRowRange rows, llaminar2::ProjectionRowWork work,
    llaminar2::rocm::ROCmFP32DestinationFold destination_fold)
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__) && defined(__clang__)
    (void)d_sum_A_blockwise;
    static_assert((ROWS_PER_TILE % 2) == 0 && ROWS_PER_TILE <= 16);
    const unsigned N = static_cast<unsigned>(N_in);
    const unsigned K = static_cast<unsigned>(K_in);
    const unsigned kblocks = static_cast<unsigned>(kblocks_in);
    const unsigned blocks_per_row = K >> 5;
    const unsigned b_per = (blocks_per_row + kblocks - 1u) / kblocks;

    const unsigned tid = threadIdx.x;
    const unsigned wave = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(tid >> 6)));
    const unsigned lane = tid & 63u;
    const unsigned total_tiles64 = (N + 63u) >> 6;
    if (blockIdx.x >= total_tiles64)
        return;

    constexpr bool kUse15SlotFold = (ROWS_PER_TILE == 16);
    constexpr int kFoldSlots = kUse15SlotFold ? 15 : 16;
    union alignas(16) SharedBank
    {
        uint32_t s_w[16][384];                        // 24,576 B (1.5 KB/wave)
        float s_fold[ROWS_PER_TILE][kFoldSlots][64];  // 61,440 B (M=16) / <= 32,768 B (M<=8)
    };
    __shared__ SharedBank sh;
    __shared__ uint32_t s_qh_lut[256];
    __shared__ int s_hw_first[HasWork ? 16 : 1];
    __shared__ int s_hw_end[HasWork ? 16 : 1];

    if (tid < 256u)
        s_qh_lut[tid] = small_m_q6_expand_qh(tid);

    const SmallMSlcRsrc r_pay = small_m_make_slc_rsrc(d_payload);
    const SmallMSlcRsrc r_pri = small_m_make_slc_rsrc(d_meta.primary);
    const auto* sec_base = static_cast<const uint16_t*>(d_meta.secondary);
    const SmallMSlcRsrc r_sec = sec_base ? small_m_make_slc_rsrc(sec_base) : r_pri;
    const uint32_t sb_phase = d_meta.superblock_phase;
    const uint32_t step_w = N * 24u;
    const uint32_t step_sc = N * 2u;

    const unsigned b_start = wave * b_per;
    const unsigned b_end = (wave < kblocks && b_start < blocks_per_row)
        ? min(b_start + b_per, blocks_per_row) : b_start;

    int hw_span_count = 0;
    if constexpr (HasWork)
    {
        if (wave == 0u)
        {
            auto rowWork = llaminar2::projectionCursorFor<true>(work, rows, int(blockIdx.z), int(gridDim.z), ROWS_PER_TILE);
            int rf, am;
            while (rowWork.next(rf, am))
            {
                if (hw_span_count >= 16)
                    __builtin_trap();
                if (lane == 0u)
                {
                    s_hw_first[hw_span_count] = rf;
                    s_hw_end[hw_span_count] = am;
                }
                ++hw_span_count;
            }
        }
        __shared__ int s_hw_cnt;
        if (tid == 0u)
            s_hw_cnt = hw_span_count;
        __syncthreads();
        hw_span_count = __builtin_amdgcn_readfirstlane(s_hw_cnt);
        if (hw_span_count == 0)
            return;
    }
    else
    {
        __syncthreads();
    }

    auto legacyWork = llaminar2::projectionCursorFor<false>(work, rows, int(blockIdx.z), int(gridDim.z), ROWS_PER_TILE);
    int hw_span_idx = 0;
    int row_first, active_m_i;
    auto nextSpan = [&]() __attribute__((always_inline)) -> bool {
        if constexpr (HasWork)
        {
            if (hw_span_idx >= hw_span_count)
                return false;
            row_first = __builtin_amdgcn_readfirstlane(s_hw_first[hw_span_idx]);
            active_m_i = __builtin_amdgcn_readfirstlane(s_hw_end[hw_span_idx]);
            ++hw_span_idx;
            return true;
        }
        else
        {
            return legacyWork.next(row_first, active_m_i);
        }
    };

    using RawU32x4 = uint32_t __attribute__((ext_vector_type(4)));
    using RawU32x2 = uint32_t __attribute__((ext_vector_type(2)));
    uint32_t* const my_sw = sh.s_w[wave];
    const unsigned grid_x = gridDim.x;

    while (nextSpan())
    {
        const unsigned row_base = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(row_first));
        const unsigned active_m = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(active_m_i));
        const unsigned tile_rows_live = (row_base < active_m)
            ? min(static_cast<unsigned>(ROWS_PER_TILE), active_m - row_base) : 0u;
        if (tile_rows_live == 0u)
            continue;
        const unsigned max_live_offset = tile_rows_live - 1u;
        const uint32_t row_step_mask = (1u << max_live_offset) - 1u;
        const size_t base_row_blk = static_cast<size_t>(row_base) * static_cast<size_t>(blocks_per_row);
        const int8_t* const a_tile_base = d_A_int8 + (base_row_blk << 5);
        const float* const as_tile_base = d_scale_A_blockwise + base_row_blk;

        #pragma unroll 1
        for (unsigned tile = blockIdx.x; tile < total_tiles64; tile += grid_x)
        {
            const unsigned col0 = tile << 6;
            const unsigned n_base = col0 + lane;
            const unsigned n = (n_base < N) ? n_base : (N - 1u);
            const bool full = (col0 + 64u <= N);
            const uint32_t c_base = col0 * 24u;
            const uint32_t cv_lo = full ? (c_base + (lane << 4)) : (n * 24u);
            const uint32_t cv_hi = full ? (c_base + 1024u + (lane << 3)) : (n * 24u + 16u);
            const uint32_t voff_sc = n * 2u;

            float part[ROWS_PER_TILE];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_TILE; ++r)
                part[r] = 0.0f;

            if (b_start < b_end)
            {
                uint32_t pw = b_start * step_w;
                uint32_t ps = b_start * step_sc;
                uint32_t sb_cached = 0xFFFFFFFFu;
                uint16_t d_cached = 0u;
                struct Q6Raw { uint4 w0; uint2 w1; uint16_t pri; uint16_t sec; };
                auto fetchW = [&](unsigned b) __attribute__((always_inline)) -> Q6Raw {
                    Q6Raw q;
                    q.w0 = small_m_nt_load4(r_pay, cv_lo, pw);
                    q.w1 = small_m_nt_load2(r_pay, cv_hi, pw);
                    if constexpr (Coded)
                    {
                        q.sec = small_m_slc_load16(r_pri, voff_sc, ps);
                        const uint32_t sb = static_cast<uint32_t>(
                            __builtin_amdgcn_readfirstlane(static_cast<int>((b + sb_phase) >> 3)));
                        if (sb != sb_cached)
                        {
                            sb_cached = sb;
                            d_cached = small_m_slc_load16(r_sec, voff_sc, sb * step_sc);
                        }
                        q.pri = d_cached;
                    }
                    else
                    {
                        q.pri = small_m_slc_load16(r_pri, voff_sc, ps);
                        q.sec = small_m_slc_load16(r_sec, voff_sc, ps);
                    }
                    pw += step_w;
                    ps += step_sc;
                    return q;
                };
                auto stageAndDot = [&](unsigned b, const Q6Raw& raw, bool has_nxt, Q6Raw& nxt_out) __attribute__((always_inline)) {
                    uint32_t ql0, ql1, ql2, ql3, qh0, qh1;
                    if (full)
                    {
                        reinterpret_cast<RawU32x4*>(my_sw)[lane] = {raw.w0.x, raw.w0.y, raw.w0.z, raw.w0.w};
                        reinterpret_cast<RawU32x2*>(my_sw + 256u)[lane] = {raw.w1.x, raw.w1.y};
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        const RawU32x2* rp2 = reinterpret_cast<const RawU32x2*>(my_sw) + lane * 3u;
                        const RawU32x2 t0 = rp2[0];
                        const RawU32x2 t1 = rp2[1];
                        const RawU32x2 t2 = rp2[2];
                        ql0 = t0[0]; ql1 = t0[1]; ql2 = t1[0]; ql3 = t1[1]; qh0 = t2[0]; qh1 = t2[1];
                    }
                    else
                    {
                        ql0 = raw.w0.x; ql1 = raw.w0.y; ql2 = raw.w0.z; ql3 = raw.w0.w;
                        qh0 = raw.w1.x; qh1 = raw.w1.y;
                    }
                    const int32_t w0 = static_cast<int32_t>((ql0 & 0x0F0F0F0Fu) | s_qh_lut[qh0 & 0xFFu]);
                    const int32_t w1 = static_cast<int32_t>((ql1 & 0x0F0F0F0Fu) | s_qh_lut[(qh0 >> 8) & 0xFFu]);
                    const int32_t w2 = static_cast<int32_t>((ql2 & 0x0F0F0F0Fu) | s_qh_lut[(qh0 >> 16) & 0xFFu]);
                    const int32_t w3 = static_cast<int32_t>((ql3 & 0x0F0F0F0Fu) | s_qh_lut[qh0 >> 24]);
                    const int32_t w4 = static_cast<int32_t>(((ql0 >> 4) & 0x0F0F0F0Fu) | s_qh_lut[qh1 & 0xFFu]);
                    const int32_t w5 = static_cast<int32_t>(((ql1 >> 4) & 0x0F0F0F0Fu) | s_qh_lut[(qh1 >> 8) & 0xFFu]);
                    const int32_t w6 = static_cast<int32_t>(((ql2 >> 4) & 0x0F0F0F0Fu) | s_qh_lut[(qh1 >> 16) & 0xFFu]);
                    const int32_t w7 = static_cast<int32_t>(((ql3 >> 4) & 0x0F0F0F0Fu) | s_qh_lut[qh1 >> 24]);
                    const auto ws = rocm_native_quantised_load_dual_weight_scales<NATIVE_QUANTISED_Q6_K>(raw.pri, raw.sec);
                    if (has_nxt)
                        nxt_out = fetchW(b + 1u);

                    const int8_t* a_ptr = a_tile_base + (static_cast<size_t>(b) << 5);
                    const float* as_ptr = as_tile_base + static_cast<size_t>(b);
                    uint32_t m = row_step_mask;
                    asm volatile("" : "+s"(m));
                    SmallMSmemI8 a0 = small_m_smem_load_a8_ptr(a_ptr);
                    float as0 = small_m_smem_load_f32_ptr(as_ptr);
                    {
                        const bool adv0 = (m & 1u) != 0u;
                        m >>= 1;
                        a_ptr += adv0 ? K : 0u;
                        as_ptr += adv0 ? blocks_per_row : 0u;
                    }
                    SmallMSmemI8 a1 = small_m_smem_load_a8_ptr(a_ptr);
                    float as1 = small_m_smem_load_f32_ptr(as_ptr);
                    #pragma unroll
                    for (int r = 0; r < ROWS_PER_TILE; r += 2)
                    {
                        int32_t d0a = ::llaminar2::rocm_integer_contract::signedDot4(a0.lo.x, w0, 0);
                        int32_t d0b = ::llaminar2::rocm_integer_contract::signedDot4(a0.hi.x, w4, 0);
                        int32_t d1a = ::llaminar2::rocm_integer_contract::signedDot4(a1.lo.x, w0, 0);
                        int32_t d1b = ::llaminar2::rocm_integer_contract::signedDot4(a1.hi.x, w4, 0);
                        __builtin_amdgcn_sched_barrier(0);
                        SmallMSmemI8 na0{}, na1{};
                        float nas0 = 0.0f, nas1 = 0.0f;
                        if (r + 2 < ROWS_PER_TILE)
                        {
                            const bool adv1 = (m & 1u) != 0u;
                            m >>= 1;
                            a_ptr += adv1 ? K : 0u;
                            as_ptr += adv1 ? blocks_per_row : 0u;
                            na0 = small_m_smem_load_a8_ptr(a_ptr);
                            nas0 = small_m_smem_load_f32_ptr(as_ptr);
                            const bool adv2 = (m & 1u) != 0u;
                            m >>= 1;
                            a_ptr += adv2 ? K : 0u;
                            as_ptr += adv2 ? blocks_per_row : 0u;
                            na1 = small_m_smem_load_a8_ptr(a_ptr);
                            nas1 = small_m_smem_load_f32_ptr(as_ptr);
                        }
                        __builtin_amdgcn_sched_barrier(0);
                        d0a = ::llaminar2::rocm_integer_contract::signedDot4(a0.lo.y, w1, d0a);
                        d0b = ::llaminar2::rocm_integer_contract::signedDot4(a0.hi.y, w5, d0b);
                        d1a = ::llaminar2::rocm_integer_contract::signedDot4(a1.lo.y, w1, d1a);
                        d1b = ::llaminar2::rocm_integer_contract::signedDot4(a1.hi.y, w5, d1b);
                        d0a = ::llaminar2::rocm_integer_contract::signedDot4(a0.lo.z, w2, d0a);
                        d0b = ::llaminar2::rocm_integer_contract::signedDot4(a0.hi.z, w6, d0b);
                        d1a = ::llaminar2::rocm_integer_contract::signedDot4(a1.lo.z, w2, d1a);
                        d1b = ::llaminar2::rocm_integer_contract::signedDot4(a1.hi.z, w6, d1b);
                        d0a = ::llaminar2::rocm_integer_contract::signedDot4(a0.lo.w, w3, d0a);
                        d0b = ::llaminar2::rocm_integer_contract::signedDot4(a0.hi.w, w7, d0b);
                        d1a = ::llaminar2::rocm_integer_contract::signedDot4(a1.lo.w, w3, d1a);
                        d1b = ::llaminar2::rocm_integer_contract::signedDot4(a1.hi.w, w7, d1b);
                        part[r] = rocm_native_quantised_commit_dual_scale_block(part[r], d0a, d0b, ws.low, ws.high, as0);
                        part[r + 1] = rocm_native_quantised_commit_dual_scale_block(part[r + 1], d1a, d1b, ws.low, ws.high, as1);
                        asm volatile("" : "+v"(part[r]), "+v"(part[r + 1]));
                        a0 = na0; as0 = nas0; a1 = na1; as1 = nas1;
                    }
                };
                Q6Raw cur = fetchW(b_start);
                #pragma unroll 1
                for (unsigned b = b_start; b < b_end; ++b)
                {
                    Q6Raw nxt{};
                    const bool has_nxt = (b + 1u < b_end);
                    stageAndDot(b, cur, has_nxt, nxt);
                    cur = nxt;
                }
            }

            // Single-pass exact ascending p = 0..kblocks-1 fold in unioned LDS (15-slot for M=16, 16-slot for M<=8).
            __syncthreads();
            float self_acc = 0.0f;
            float* const fold_base = &sh.s_fold[0][0][0];
            if (wave < kblocks)
            {
                #pragma unroll
                for (int r = 0; r < ROWS_PER_TILE; ++r)
                {
                    if constexpr (kUse15SlotFold)
                    {
                        if (static_cast<unsigned>(r) == wave)
                            self_acc = part[r];
                        else
                            fold_base[(r * 15 + ((wave < static_cast<unsigned>(r)) ? wave : (wave - 1u))) * 64u + lane] = part[r];
                    }
                    else
                    {
                        sh.s_fold[r][wave][lane] = part[r];
                    }
                }
            }
            __syncthreads();
            if (wave < tile_rows_live && n_base < N)
            {
                float total = 0.0f;
                if constexpr (kUse15SlotFold)
                {
                    const float* const fp = fold_base + wave * (15u * 64u) + lane;
                    #pragma unroll
                    for (unsigned pi = 0u; pi < 16u; pi += 4u)
                    {
                        const unsigned s0 = (pi + 0u < wave) ? (pi + 0u) : ((pi + 0u > wave) ? (pi - 1u) : 0u);
                        const unsigned s1 = (pi + 1u < wave) ? (pi + 1u) : ((pi + 1u > wave) ? (pi + 0u) : 0u);
                        const unsigned s2 = (pi + 2u < wave) ? (pi + 2u) : ((pi + 2u > wave) ? (pi + 1u) : 0u);
                        const unsigned s3 = (pi + 3u < wave) ? (pi + 3u) : ((pi + 3u > wave) ? (pi + 2u) : 0u);
                        float fv0 = fp[s0 * 64u], fv1 = fp[s1 * 64u], fv2 = fp[s2 * 64u], fv3 = fp[s3 * 64u];
                        asm volatile("" : "+v"(fv0), "+v"(fv1), "+v"(fv2), "+v"(fv3));
                        if (pi + 0u == wave) fv0 = self_acc;
                        if (pi + 1u == wave) fv1 = self_acc;
                        if (pi + 2u == wave) fv2 = self_acc;
                        if (pi + 3u == wave) fv3 = self_acc;
                        if (pi + 0u < kblocks) total = rocm_native_quantised_accumulate_rn(total, fv0);
                        if (pi + 1u < kblocks) total = rocm_native_quantised_accumulate_rn(total, fv1);
                        if (pi + 2u < kblocks) total = rocm_native_quantised_accumulate_rn(total, fv2);
                        if (pi + 3u < kblocks) total = rocm_native_quantised_accumulate_rn(total, fv3);
                    }
                }
                else
                {
                    #pragma unroll
                    for (unsigned p = 0u; p < 16u; ++p)
                    {
                        if (p < kblocks)
                            total = rocm_native_quantised_accumulate_rn(total, sh.s_fold[wave][p][lane]);
                    }
                }
                const unsigned row = row_base + wave;
                const size_t out_idx = static_cast<size_t>(row) * static_cast<size_t>(N) + static_cast<size_t>(n_base);
                if constexpr (Fold)
                    total = destination_fold.applyUpdate(total, d_C_fp32, out_idx, static_cast<int>(n_base));
                d_C_fp32[out_idx] = total;
            }
            if (tile + grid_x < total_tiles64)
                __syncthreads();
        }
        if constexpr (HasWork)
            __syncthreads();
    }
#else
    (void)d_A_int8; (void)d_payload; (void)d_meta; (void)d_C_fp32;
    (void)d_scale_A_blockwise; (void)d_sum_A_blockwise;
    (void)N_in; (void)K_in; (void)kblocks_in; (void)rows; (void)work; (void)destination_fold;
    __builtin_trap();
#endif
}

template <int TILE_N, int ROWS_PER_TILE, NativeQuantisedFormat FMT, bool HasWork>
__global__ __launch_bounds__(TILE_N) void gemv_native_quantised_small_m_batched_fused_kb_kernel_t(
    const int8_t* __restrict__ d_A_int8,
    const float* __restrict__ d_scale_A_blockwise,
    const int32_t* __restrict__ d_sum_A_blockwise,
    NativeQuantisedSmallMBatchedArgs args,
    int K,
    int kblocks)
{
    auto rowWork = llaminar2::projectionCursorFor<HasWork>(args.work, args.rows, int(blockIdx.z), int(gridDim.z), ROWS_PER_TILE);
    int row_first, active_m;
    const int proj = native_quantised_batched_projection_for_tile(args, blockIdx.x);
    const auto projection = native_quantised_resolve_small_m_projection<TILE_N, 1, NativeQuantisedVerifierPublication::DirectOutput>(
        args, proj, args.rows.physicalRows());
    while (rowWork.next(row_first, active_m))
    {
        gemv_native_quantised_small_m_fused_kb_body<TILE_N, ROWS_PER_TILE, FMT, true, false>(
            d_A_int8, d_scale_A_blockwise, d_sum_A_blockwise, projection,
            static_cast<unsigned>(K), static_cast<unsigned>(kblocks),
            static_cast<unsigned>(active_m), static_cast<unsigned>(row_first), {});
    }
}

template <int TILE_N, int ROWS_PER_TILE, bool HasWork>
__global__ __launch_bounds__(TILE_N) void gemv_native_quantised_small_m_batched_mixed_fused_kb_kernel_t(
    const int8_t* __restrict__ d_A_int8,
    const float* __restrict__ d_scale_A_blockwise,
    const int32_t* __restrict__ d_sum_A_blockwise,
    NativeQuantisedSmallMBatchedArgs args,
    int K,
    int kblocks)
{
    auto rowWork = llaminar2::projectionCursorFor<HasWork>(args.work, args.rows, int(blockIdx.z), int(gridDim.z), ROWS_PER_TILE);
    int row_first, active_m;
    const int proj = native_quantised_batched_projection_for_tile(args, blockIdx.x);
    const auto projection = native_quantised_resolve_small_m_projection<TILE_N, 1, NativeQuantisedVerifierPublication::DirectOutput>(
        args, proj, args.rows.physicalRows());
    const auto codebook = static_cast<NativeQuantisedFormat>(
        __builtin_amdgcn_readfirstlane(static_cast<int>(args.codebook[proj])));
    while (rowWork.next(row_first, active_m))
    {
        switch (codebook)
        {
#define LLAMINAR_FUSED_KB_MIXED_CASE(ID) \
        case ID: \
            gemv_native_quantised_small_m_fused_kb_body<TILE_N, ROWS_PER_TILE, ID, true, false>( \
                d_A_int8, d_scale_A_blockwise, d_sum_A_blockwise, projection, \
                static_cast<unsigned>(K), static_cast<unsigned>(kblocks), \
                static_cast<unsigned>(active_m), static_cast<unsigned>(row_first), {}); \
            break
        LLAMINAR_FUSED_KB_MIXED_CASE(NATIVE_QUANTISED_Q4_0);
        LLAMINAR_FUSED_KB_MIXED_CASE(NATIVE_QUANTISED_IQ4_NL);
        LLAMINAR_FUSED_KB_MIXED_CASE(NATIVE_QUANTISED_IQ4_XS_SOURCE);
        LLAMINAR_FUSED_KB_MIXED_CASE(NATIVE_QUANTISED_MXFP4);
        LLAMINAR_FUSED_KB_MIXED_CASE(NATIVE_QUANTISED_Q4_1);
        LLAMINAR_FUSED_KB_MIXED_CASE(NATIVE_QUANTISED_Q5_0);
        LLAMINAR_FUSED_KB_MIXED_CASE(NATIVE_QUANTISED_Q5_1);
        LLAMINAR_FUSED_KB_MIXED_CASE(NATIVE_QUANTISED_Q6_K);
        LLAMINAR_FUSED_KB_MIXED_CASE(NATIVE_QUANTISED_Q3_K);
        LLAMINAR_FUSED_KB_MIXED_CASE(NATIVE_QUANTISED_Q2_K);
        LLAMINAR_FUSED_KB_MIXED_CASE(NATIVE_QUANTISED_IQ3_S);
        LLAMINAR_FUSED_KB_MIXED_CASE(NATIVE_QUANTISED_IQ3_XXS);
        LLAMINAR_FUSED_KB_MIXED_CASE(NATIVE_QUANTISED_IQ2_S);
        LLAMINAR_FUSED_KB_MIXED_CASE(NATIVE_QUANTISED_IQ2_XS);
        LLAMINAR_FUSED_KB_MIXED_CASE(NATIVE_QUANTISED_IQ2_XXS);
        LLAMINAR_FUSED_KB_MIXED_CASE(NATIVE_QUANTISED_IQ1_S);
        LLAMINAR_FUSED_KB_MIXED_CASE(NATIVE_QUANTISED_IQ1_M);
        LLAMINAR_FUSED_KB_MIXED_CASE(NATIVE_QUANTISED_Q8_0);
        LLAMINAR_FUSED_KB_MIXED_CASE(NATIVE_QUANTISED_Q2_0);
#undef LLAMINAR_FUSED_KB_MIXED_CASE
        default:
            break;
        }
    }
}

// ============================================================================
// C API: Launch wrappers
// ============================================================================

// ============================================================================
// IQ LDS kernel: LDS-cached grid lookups for IQ grid formats
//
// Uses 256-thread workgroups (4 wavefronts) with cooperative LDS preload of
// the grid lookup table.  Eliminates constant cache thrashing from divergent
// per-thread grid accesses — the dominant bottleneck for IQ formats.
//
// Microbenchmark results (decode-only, 7B FFN_Up shape):
//   IQ1_S/M: +190% decode speedup  (16KB grid → 4 WGs/CU, 16 waves)
//   IQ3_S:   +115% decode speedup  (2KB grid  → 10 WGs/CU, 40 waves)
//   IQ2_S:   +82%  decode speedup  (8KB grid  → 8 WGs/CU, 32 waves)


// ============================================================================
// NativeQuantised GEMV dispatch: lossless decode with FP16 per-block scales
//
// 2-tier dispatch (matching INT8 scatter pattern):
//   KB=1  → Direct:         single kernel writes final output, no partials
//   KB>1  → Scatter+Reduce: scatter writes partials, reduce sums to output
//
// Eliminates atomicAdd and output memset from the old implementation.
// ============================================================================
/**
 * @brief Record physical grouped tiles with device-owned arithmetic admission.
 *
 * The published count never changes the generated serial-M1 K partitions,
 * scratch size, or captured grid. Each fixed scratch tile receives a slice of
 * the same count owner; its producer and reducer agree on both logical row
 * admission and the unchanged physical partial-buffer stride.
 */
template <NativeQuantisedFormat FMT>
bool rocmLaunch_native_quantised_small_m_fp32(
    const int8_t* d_A_int8,
    const uint8_t* d_payload,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes d_meta,
    float* d_C_fp32,
    const float* d_scale_A_blockwise,
    const int32_t* d_sum_A_blockwise,
    float* d_partial_fp32,
    int M, int N, int K,
    int device_id, void* stream,
    uint8_t arithmetic_policy_codebook_id,
    const llaminar2::DeviceRowRange *row_range,
    const llaminar2::GPUHCDownOutputView* publication = nullptr,
    llaminar2::rocm::ROCmFP32DestinationFold destination_fold = {})
{
    const auto rows = row_range
        ? *row_range : llaminar2::DeviceRowRange::fullyActive(M);
    if (!stream || rows.physicalRows() != M)
        return false;

    constexpr int NUM_CUS = 60;
    constexpr int MIN_BLOCKS_PER_WAVE = 1;
    const int KB_CAP = std::min(
        NATIVE_QUANTISED_SMALL_M_GRAPH_SAFE_KB_CAP,
        llaminar2::rocm::quantized_gemm_workspace::scatterKBlockCapacityFor(N, K));
    constexpr int TN = 64;
    constexpr int CPT = 1;
    constexpr int THREADS = TN / CPT;

    const int blocks_per_row = K / 32;
    const int grid_n = (N + TN - 1) / TN;
    const auto& rocm_env = llaminar2::debugEnv().rocm;
    const int api_kb_override = llaminar2::rocm::native_quantised_internal::kbOverride();
    const int api_waves_override = llaminar2::rocm::native_quantised_internal::targetWavesOverride();
    const int explicit_kb_override = (api_kb_override > 0) ? api_kb_override : rocm_env.native_quantised_gemv_kb;
    const int explicit_waves_override = (api_waves_override > 0) ? api_waves_override : rocm_env.native_quantised_gemv_target_waves;
    const bool decode_equivalent = llaminar2::rocm::native_quantised_internal::decodeEquivalentSmallMMode();
    if (!llaminar2::rocm::native_quantised_internal::validateDecodeEquivalentKBOverride(
            "rocmGemv_native_quantised_small_m_fp32",
            explicit_kb_override,
            M,
            N,
            K,
            1))
    {
        return false;
    }
    const auto generated_cfg =
        decode_equivalent
            ? llaminar2::rocm::native_quantised_internal::resolveSerialM1RuntimeConfigForPolicy(
                  arithmetic_policy_codebook_id, N, K)
            : llaminar2::rocm::native_quantised_internal::resolveDecodeGeneratedRuntimeConfigForPolicy(
                  arithmetic_policy_codebook_id, M, N, K);
    if (decode_equivalent &&
        explicit_kb_override <= 0 &&
        !generated_cfg.has_generated)
    {
        fprintf(stderr,
                "[rocmGemv_native_quantised_small_m_fp32] no serial M=1 split-K policy for decode-equivalent verifier launch (M=%d N=%d K=%d codebook=%u)\n",
                M, N, K, static_cast<unsigned>(FMT));
        return false;
    }
    const int kb_override =
        (explicit_kb_override > 0)
            ? explicit_kb_override
            : (generated_cfg.has_generated ? generated_cfg.kb : -1);
    const int waves_override =
        (explicit_waves_override > 0)
            ? explicit_waves_override
            : (generated_cfg.has_generated ? generated_cfg.target_waves_per_cu : -1);
    if (kb_override > KB_CAP)
    {
        fprintf(stderr,
                "[rocmGemv_native_quantised_small_m_fp32] requested kb=%d exceeds graph-safe small-M cap=%d (M=%d N=%d K=%d)\n",
                kb_override, KB_CAP, M, N, K);
        return false;
    }

    constexpr int DEFAULT_TARGET_WAVES_PER_CU = 12;
    const int target_waves_per_cu = (waves_override > 0) ? waves_override : DEFAULT_TARGET_WAVES_PER_CU;
    const int target_total_waves = target_waves_per_cu * NUM_CUS;
    const int verifier_rows_per_tile = native_quantised_verifier_rows_per_tile(M, grid_n * 4);
    const int logical_row_tiles =
        (M + verifier_rows_per_tile - 1) / verifier_rows_per_tile;
    const int resident_tiles = max(1, grid_n * logical_row_tiles);
    int kb_raw = max(1, (target_total_waves + resident_tiles - 1) / resident_tiles);
    int kb_max = max(1, blocks_per_row / MIN_BLOCKS_PER_WAVE);
    kb_max = min(kb_max, KB_CAP);
    kb_raw = min(kb_raw, kb_max);

    int kb = kb_raw;
    if (blocks_per_row % kb_raw != 0)
    {
        for (int d = 1; d < kb_raw; ++d)
        {
            if (kb_raw - d >= 1 && blocks_per_row % (kb_raw - d) == 0) { kb = kb_raw - d; break; }
            if (kb_raw + d <= kb_max && blocks_per_row % (kb_raw + d) == 0) { kb = kb_raw + d; break; }
        }
    }
    if (kb_override > 0)
    {
        kb = min(kb_override, KB_CAP);
        if (kb > blocks_per_row) kb = blocks_per_row;
    }
    if (kb < 1) kb = 1;

    // A standalone Z or materialized head still belongs to its original stage
    // operation. Preserve the actual output, source and Q8 publication before
    // tiling so a scalar optimization retains the same full operand matching.
    NativeQuantisedSmallMBatchedArgs original_packet{.rows=rows,
        .work=llaminar2::projectionWorkForLaunch(M,row_range)};
    original_packet.num_projections=1; original_packet.total_grid_n=grid_n;
    original_packet.N[0]=N; original_packet.grid_offsets[1]=grid_n;
    original_packet.payload[0]=d_payload; original_packet.scales[0]=d_meta.primary;
    original_packet.mins[0]=static_cast<const uint16_t*>(d_meta.secondary); original_packet.emins[0]=d_meta.emins;
    original_packet.metadata_layout[0]=::llaminar2::rocm_native_metadata::packedLayout(d_meta);
    original_packet.output[0]=d_C_fp32; original_packet.partial[0]=d_partial_fp32;
    original_packet.codebook[0]=static_cast<uint8_t>(FMT);
    // Only the complete materialized head may authorize a new singleton call;
    // existing QKV/GU subgroups retain their separately qualified topology.
    const auto verifier_candidate = llaminar2::rocm::nativeQuantisedVerifierProducer(
        device_id, decode_equivalent, {rows, d_payload, N, K, 1, static_cast<uint8_t>(FMT),
        generated_cfg.has_generated && explicit_kb_override <= 0 && explicit_waves_override <= 0 &&
        kb == generated_cfg.kb && target_waves_per_cu == generated_cfg.target_waves_per_cu &&
        (llaminar2::rocm::native_quantised_internal::serialPartitionN() <= 0 || llaminar2::rocm::native_quantised_internal::serialPartitionN() == N)
            ? llaminar2::rocm::NativeQuantisedVerifierPolicyMatch::CanonicalSerial
            : llaminar2::rocm::NativeQuantisedVerifierPolicyMatch::Unmeasured,
        (llaminar2::rocm::hasNativeQuantisedGDNVerifier() ||
            llaminar2::rocm::hasNativeQuantisedMaterializedHead())?&original_packet:nullptr,
        d_A_int8,d_scale_A_blockwise,d_sum_A_blockwise});
    const bool wmma = verifier_candidate != llaminar2::rocm::NativeQuantisedVerifierCandidate::Dot4;

    if (kb > 1 && !d_partial_fp32)
    {
        fprintf(stderr, "[rocmGemv_native_quantised_small_m_fp32] kb=%d>1 but no small-M partial buffer (M=%d N=%d K=%d)\n",
                kb, M, N, K);
        return false;
    }

    bool hc_down_long_k = false;
    if constexpr (FMT == NATIVE_QUANTISED_Q8_0)
    {
        if (kb == kHCDownPartitions &&
            (!decode_equivalent || (generated_cfg.has_generated && generated_cfg.kb == kHCDownPartitions)) &&
            arithmetic_policy_codebook_id == static_cast<uint8_t>(NATIVE_QUANTISED_Q8_0) &&
            N == kHCDownColumns && K == kHCDownReduction && M >= 2 && M <= 8 &&
            !d_meta.secondary && !d_meta.emins &&
            !llaminar2::currentProjectionRowWork(M))
        {
            const auto &hardware = llaminar2::rocmHardwareMetadata().at(device_id);
            hc_down_long_k = (hardware.isa_target == "gfx906" || hardware.isa_target.starts_with("gfx906:")) &&
                hardware.compute_units == 60 && hardware.native_wave_width == 64 &&
                hardware.maximum_threads_per_block >= kHCDownTileColumns * kHCDownWindow;
            if (hc_down_long_k &&
                (reinterpret_cast<std::uintptr_t>(stream) <= 2 ||
                 (reinterpret_cast<std::uintptr_t>(d_payload) & 15u) ||
                 (reinterpret_cast<std::uintptr_t>(d_A_int8) & 3u)))
            {
                fprintf(stderr, "[rocmGemv_native_quantised_small_m_fp32] invalid exact HC-down alignment or stream\n");
                return false;
            }
        }
    }

    if (publication && (!hc_down_long_k || M < 2 || M > 8 ||
        publication->columns != kHCDownColumns ||
        publication->rows.captureIdentity() != rows.captureIdentity() ||
        !publication->activated || !publication->primary || !publication->residual ||
        !publication->primaryScales || !publication->residualScales))
        return false;

    llaminar2::rocm::native_quantised_internal::recordSmallMLaunch(
        M,
        N,
        K,
        static_cast<unsigned>(FMT),
        hc_down_long_k ? N / kHCDownTileColumns : grid_n,
        kb,
        target_waves_per_cu,
        false,
        1,
        static_cast<int>(arithmetic_policy_codebook_id));

    /*
     * Fold all serial-M1 K partitions in-kernel in a single zero-partial launch
     * both when M exceeds the fixed small-M partial-scratch capacity AND when
     * grid_n >= 180 already saturates all 60 CUs (e.g. LMHead grid_n=970 with
     * kb==1, PLE_key grid_n=200), using up to 8-row weight reuse across M=2..16!
     */
    if ((M > llaminar2::kDefaultNativeQuantisedVerifierRowCapacity ||
         (grid_n >= 160 && (kb > 1 || (M <= 16 && (FMT == NATIVE_QUANTISED_Q8_0 || FMT == NATIVE_QUANTISED_Q6_K)))) ||
         (grid_n >= 32 && kb >= 2 && kb <= 16 && M >= 4 && M <= 16 &&
          (FMT == NATIVE_QUANTISED_Q8_0 || FMT == NATIVE_QUANTISED_Q6_K))) &&
        !wmma && !publication && !hc_down_long_k)
    {
        const auto &hardware = llaminar2::rocmHardwareMetadata().at(device_id);
        const bool is_gfx906 =
            (hardware.isa_target == "gfx906" || hardware.isa_target.starts_with("gfx906:")) &&
            hardware.native_wave_width == 64;
        const auto launch_fused = [&]<int FusedRows>() {
            const auto row_work = llaminar2::projectionWorkForLaunch(M, row_range);
            if constexpr (FMT == NATIVE_QUANTISED_Q8_0)
            {
                const uint64_t total_pay_bytes =
                    static_cast<uint64_t>(blocks_per_row) * static_cast<uint64_t>(N) * 32ull;
                if (is_gfx906 && M <= 16 && total_pay_bytes < 0x7F000000ull && N >= 128 &&
                    ((reinterpret_cast<std::uintptr_t>(d_A_int8) & 3u) == 0u) &&
                    ((reinterpret_cast<std::uintptr_t>(d_payload) & 3u) == 0u) &&
                    hardware.compute_units > 0)
                {
                    const int total_tiles64 = (N + 63) / 64;
                    const auto launch_q8_64x1 = [&]<int Q8Rows>() {
                        const int fused_row_groups = llaminar2::deviceRowWorkerGroups(
                            rows, Q8Rows, total_tiles64, target_total_waves);
                        const bool use_16w_kb =
                            ((total_tiles64 <= 256 || Q8Rows > 8) &&
                             kb >= 2 && kb <= 16 && blocks_per_row >= kb && Q8Rows >= 4);
                        llaminar2::dispatchProjectionWorkMode(M, [&]<bool HasWork>() {
                            if (use_16w_kb)
                            {
                                const int persistent_grid_x = min(total_tiles64, hardware.compute_units);
                                const auto submit16w = [&]<bool Fold>() {
                                    hipLaunchKernelGGL(
                                        HIP_KERNEL_NAME(gemv_native_quantised_small_m_q8_64x16w_kb_kernel_t<
                                            Q8Rows, HasWork, Fold>),
                                        dim3(persistent_grid_x, 1, fused_row_groups),
                                        dim3(1024, 1, 1), 0,
                                        static_cast<hipStream_t>(stream),
                                        d_A_int8, d_payload, d_meta, d_C_fp32,
                                        d_scale_A_blockwise, d_sum_A_blockwise,
                                        N, K, kb, rows, row_work, destination_fold);
                                };
                                if (destination_fold.isIdentity())
                                    submit16w.template operator()<false>();
                                else
                                    submit16w.template operator()<true>();
                                return;
                            }
                            const auto submit = [&]<bool SingleKB, bool Fold>() {
                                hipLaunchKernelGGL(
                                    HIP_KERNEL_NAME(gemv_native_quantised_small_m_q8_64x1_fused_kb_kernel_t<
                                        Q8Rows, SingleKB, HasWork, Fold>),
                                    dim3(total_tiles64, 1, fused_row_groups),
                                    dim3(64, 1, 1), 0,
                                    static_cast<hipStream_t>(stream),
                                    d_A_int8, d_payload, d_meta, d_C_fp32,
                                    d_scale_A_blockwise, d_sum_A_blockwise,
                                    N, K, kb, rows, row_work, destination_fold);
                            };
                            const auto dispatch_fold = [&]<bool SingleKB>() {
                                if (destination_fold.isIdentity())
                                    submit.template operator()<SingleKB, false>();
                                else
                                    submit.template operator()<SingleKB, true>();
                            };
                            if (kb == 1)
                                dispatch_fold.template operator()<true>();
                            else
                                dispatch_fold.template operator()<false>();
                        });
                    };
                    if constexpr (FusedRows == NATIVE_QUANTISED_VERIFIER_OCT_ROWS_PER_TILE)
                    {
                        // Single-pass 16-row weight reuse eliminates the second full HBM sweep for M=9..16!
                        if (M > NATIVE_QUANTISED_VERIFIER_OCT_ROWS_PER_TILE)
                            launch_q8_64x1.template operator()<16>();
                        else
                            launch_q8_64x1.template operator()<NATIVE_QUANTISED_VERIFIER_OCT_ROWS_PER_TILE>();
                    }
                    else
                    {
                        launch_q8_64x1.template operator()<FusedRows>();
                    }
                    return;
                }
            }
            if constexpr (FMT == NATIVE_QUANTISED_Q6_K)
            {
                const uint64_t total_pay_bytes =
                    static_cast<uint64_t>(blocks_per_row) * static_cast<uint64_t>(N) * 24ull;
                if (is_gfx906 && M <= 16 && total_pay_bytes < 0x7F000000ull && N >= 128 &&
                    ((reinterpret_cast<std::uintptr_t>(d_A_int8) & 3u) == 0u) &&
                    ((reinterpret_cast<std::uintptr_t>(d_payload) & 3u) == 0u) &&
                    d_meta.primary && d_meta.secondary && hardware.compute_units > 0)
                {
                    const int total_tiles64 = (N + 63) / 64;
                    const auto launch_q6k_64x1 = [&]<int Q6Rows>() {
                        const int fused_row_groups = llaminar2::deviceRowWorkerGroups(
                            rows, Q6Rows, total_tiles64, target_total_waves);
                        const bool use_16w_kb =
                            ((total_tiles64 <= 256 || Q6Rows > 8) &&
                             kb >= 2 && kb <= 16 && blocks_per_row >= kb && Q6Rows >= 4);
                        llaminar2::dispatchProjectionWorkMode(M, [&]<bool HasWork>() {
                            if (use_16w_kb)
                            {
                                const int persistent_grid_x = min(total_tiles64, hardware.compute_units);
                                const auto submit16w = [&]<bool Coded, bool Fold>() {
                                    hipLaunchKernelGGL(
                                        HIP_KERNEL_NAME(gemv_native_quantised_small_m_q6k_64x16w_kb_kernel_t<
                                            Q6Rows, Coded, HasWork, Fold>),
                                        dim3(persistent_grid_x, 1, fused_row_groups),
                                        dim3(1024, 1, 1), 0,
                                        static_cast<hipStream_t>(stream),
                                        d_A_int8, d_payload, d_meta, d_C_fp32,
                                        d_scale_A_blockwise, d_sum_A_blockwise,
                                        N, K, kb, rows, row_work, destination_fold);
                                };
                                const auto dispatch16w = [&]<bool Coded>() {
                                    if (destination_fold.isIdentity())
                                        submit16w.template operator()<Coded, false>();
                                    else
                                        submit16w.template operator()<Coded, true>();
                                };
                                if (d_meta.coded())
                                    dispatch16w.template operator()<true>();
                                else
                                    dispatch16w.template operator()<false>();
                                return;
                            }
                            const auto submit = [&]<bool Coded, bool SingleKB, bool Fold>() {
                                hipLaunchKernelGGL(
                                    HIP_KERNEL_NAME(gemv_native_quantised_small_m_q6k_64x1_fused_kb_kernel_t<
                                        Q6Rows, Coded, SingleKB, HasWork, Fold>),
                                    dim3(total_tiles64, 1, fused_row_groups),
                                    dim3(64, 1, 1), 0,
                                    static_cast<hipStream_t>(stream),
                                    d_A_int8, d_payload, d_meta, d_C_fp32,
                                    d_scale_A_blockwise, d_sum_A_blockwise,
                                    N, K, kb, rows, row_work, destination_fold);
                            };
                            const auto dispatch_fold = [&]<bool Coded, bool SingleKB>() {
                                if (destination_fold.isIdentity())
                                    submit.template operator()<Coded, SingleKB, false>();
                                else
                                    submit.template operator()<Coded, SingleKB, true>();
                            };
                            const auto dispatch_kb = [&]<bool Coded>() {
                                if (kb == 1)
                                    dispatch_fold.template operator()<Coded, true>();
                                else
                                    dispatch_fold.template operator()<Coded, false>();
                            };
                            if (d_meta.coded())
                                dispatch_kb.template operator()<true>();
                            else
                                dispatch_kb.template operator()<false>();
                        });
                    };
                    if constexpr (FusedRows == NATIVE_QUANTISED_VERIFIER_OCT_ROWS_PER_TILE)
                    {
                        // Single-pass 16-row weight reuse eliminates the second full HBM sweep for M=9..16!
                        if (M > NATIVE_QUANTISED_VERIFIER_OCT_ROWS_PER_TILE)
                            launch_q6k_64x1.template operator()<16>();
                        else
                            launch_q6k_64x1.template operator()<NATIVE_QUANTISED_VERIFIER_OCT_ROWS_PER_TILE>();
                    }
                    else
                    {
                        launch_q6k_64x1.template operator()<FusedRows>();
                    }
                    return;
                }
            }
            const int fused_row_groups = llaminar2::deviceRowWorkerGroups(
                rows, FusedRows, grid_n, target_total_waves);
            llaminar2::dispatchProjectionWorkMode(M, [&]<bool HasWork>() {
                const auto submit = [&]<bool Fold>() {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(gemv_native_quantised_small_m_fused_kb_kernel_t<
                            TN, FusedRows, FMT, HasWork, Fold>),
                        dim3(grid_n, 1, fused_row_groups), dim3(THREADS, 1, 1), 0,
                        static_cast<hipStream_t>(stream),
                        d_A_int8, d_payload, d_meta, d_C_fp32,
                        d_scale_A_blockwise, d_sum_A_blockwise,
                        N, K, kb, rows, row_work, destination_fold);
                };
                if (destination_fold.isIdentity())
                    submit.template operator()<false>();
                else
                    submit.template operator()<true>();
            });
        };
        if (M <= NATIVE_QUANTISED_VERIFIER_SHORT_ROWS_PER_TILE)
            launch_fused.template operator()<NATIVE_QUANTISED_VERIFIER_SHORT_ROWS_PER_TILE>();
        else if (M <= NATIVE_QUANTISED_VERIFIER_WIDE_ROWS_PER_TILE)
            launch_fused.template operator()<NATIVE_QUANTISED_VERIFIER_WIDE_ROWS_PER_TILE>();
        else
            launch_fused.template operator()<NATIVE_QUANTISED_VERIFIER_OCT_ROWS_PER_TILE>();
        hipError_t err = hipGetLastError();
        if (err != hipSuccess)
        {
            fprintf(stderr,
                    "[rocmGemv_native_quantised_small_m_fp32] fused-KB launch failed: %s (M=%d N=%d K=%d kb=%d codebook=%u)\n",
                    hipGetErrorString(err), M, N, K, kb, static_cast<unsigned>(FMT));
            return false;
        }
        return true;
    }

    /*
     * Partials are a reusable fixed-row tile, not a semantic M limit. Wider
     * verifier graphs record multiple grouped kernel/reducer pairs while each
     * pair retains weight reuse and scalar M=1's ordered split-K reduction.
     */
    const int workspace_tile_rows = min(
        M,
        llaminar2::kDefaultNativeQuantisedVerifierRowCapacity);
    for (int row_base = 0; row_base < M; row_base += workspace_tile_rows)
    {
        const int tile_m = min(workspace_tile_rows, M - row_base);
        const auto tile_rows = rows.slice(row_base, tile_m);
        const int tile_rows_per_group = wmma ? 16 : native_quantised_verifier_rows_per_tile(tile_m, grid_n * kb, kb);
        const int tile_row_groups = llaminar2::deviceRowWorkerGroups(
            tile_rows, tile_rows_per_group,
            static_cast<int64_t>(grid_n) * kb, target_total_waves);
        const int reducer_row_groups = llaminar2::deviceRowWorkerGroups(
            tile_rows, 1, grid_n, target_total_waves);
        const int8_t* tile_a =
            d_A_int8 + static_cast<size_t>(row_base) * K;
        const float* tile_scales =
            d_scale_A_blockwise +
            static_cast<size_t>(row_base) * blocks_per_row;
        const int32_t* tile_sums =
            d_sum_A_blockwise
                ? d_sum_A_blockwise +
                      static_cast<size_t>(row_base) * blocks_per_row
                : nullptr;
        float* tile_c =
            d_C_fp32 + static_cast<size_t>(row_base) * N;

        if (hc_down_long_k)
        {
            static_assert(llaminar2::kDefaultNativeQuantisedVerifierRowCapacity >= 8);
            constexpr int threads = kHCDownTileColumns * kHCDownWindow;
            const HCDownLongKArgs hc_args{tile_a, d_payload, d_meta.primary, tile_scales, d_partial_fp32, tile_rows};
            if (tile_m > kHCDownTileRows)
            {
                const dim3 grid(N / kHCDownTileColumns, kb, (tile_m + 7) / 8);
                hipLaunchKernelGGL(HIP_KERNEL_NAME(qfn_hc_down_long_k_contributions<8>), grid, dim3(threads), 0,
                    static_cast<hipStream_t>(stream), hc_args);
            }
            else
            {
                const dim3 grid(N / kHCDownTileColumns, kb, (tile_m + kHCDownTileRows - 1) / kHCDownTileRows);
                hipLaunchKernelGGL(HIP_KERNEL_NAME(qfn_hc_down_long_k_contributions<4>), grid, dim3(threads), 0,
                    static_cast<hipStream_t>(stream), hc_args);
            }
            llaminar2::PerfStatsCollector::addCounter("gemm", "qfn_grouped_hc_down_long_k_nodes", 1.0,
                "gemm", "rocm:" + std::to_string(device_id));
        }
        else if (wmma)
        {
            NativeQuantisedSmallMBatchedArgs bundle{.rows=tile_rows,
                .work=llaminar2::projectionWorkForLaunch(M,row_range).slice(row_base,tile_m)};
            bundle.num_projections=1; bundle.total_grid_n=grid_n;
            bundle.N[0]=N; bundle.grid_offsets[1]=grid_n;
            bundle.payload[0]=d_payload; bundle.scales[0]=d_meta.primary;
            bundle.mins[0]=static_cast<const uint16_t*>(d_meta.secondary); bundle.emins[0]=d_meta.emins;
            bundle.metadata_layout[0]=::llaminar2::rocm_native_metadata::packedLayout(d_meta);
            bundle.output[0]=tile_c; bundle.partial[0]=d_partial_fp32;
            bundle.codebook[0]=static_cast<uint8_t>(FMT);
            llaminar2::rocm::submitNativeQuantisedVerifierWmma({
                .activations=tile_a,.activation_scales=tile_scales,.activation_sums=tile_sums,.projections=bundle,
                .device=device_id,.k=K,.partitions=kb,.row_workers=tile_row_groups,
                .has_request_work=llaminar2::currentProjectionRowWork(M)!=nullptr,
                .publication=kb>1 ? llaminar2::rocm::VerifierWmmaPublication::OrderedPartial :
                    (destination_fold.isIdentity() ? llaminar2::rocm::VerifierWmmaPublication::Standalone :
                        llaminar2::rocm::VerifierWmmaPublication::StandaloneFold),
                .destination_fold=destination_fold},stream);
        }
        else
        {
            const auto row_work = llaminar2::projectionWorkForLaunch(M, row_range).slice(row_base, tile_m);
            const auto launch_tile = [&]<int RowTile>() {
                llaminar2::dispatchProjectionWorkMode(M, [&]<bool HasWork>() {
                    const auto submit = [&]<bool Fold>() {
                        hipLaunchKernelGGL(
                            HIP_KERNEL_NAME(gemv_native_quantised_small_m_kernel_t<TN, CPT, RowTile, FMT, HasWork, Fold>),
                            dim3(grid_n, kb, tile_row_groups), dim3(THREADS, 1, 1), 0,
                            static_cast<hipStream_t>(stream),
                            tile_a, d_payload, d_meta,
                            tile_c, d_partial_fp32, tile_scales, tile_sums,
                            tile_m, N, K, kb, tile_rows, row_work, destination_fold);
                    };
                    if (kb == 1 && !destination_fold.isIdentity())
                        submit.template operator()<true>();
                    else
                        submit.template operator()<false>();
                });
            };
            if (tile_rows_per_group == NATIVE_QUANTISED_VERIFIER_SHORT_ROWS_PER_TILE)
                launch_tile.template operator()<NATIVE_QUANTISED_VERIFIER_SHORT_ROWS_PER_TILE>();
            else if (tile_rows_per_group == NATIVE_QUANTISED_VERIFIER_WIDE_ROWS_PER_TILE)
                launch_tile.template operator()<NATIVE_QUANTISED_VERIFIER_WIDE_ROWS_PER_TILE>();
            else
                launch_tile.template operator()<NATIVE_QUANTISED_VERIFIER_OCT_ROWS_PER_TILE>();
        }

        hipError_t err = hipGetLastError();
        if (err != hipSuccess)
        {
            fprintf(stderr, "[rocmGemv_native_quantised_small_m_fp32] kernel launch failed: %s (M=%d tile_base=%d tile_m=%d N=%d K=%d codebook=%u)\n",
                    hipGetErrorString(err), M, row_base, tile_m, N, K,
                    static_cast<unsigned>(FMT));
            return false;
        }

        if (publication)
        {
            hipLaunchKernelGGL(groupedHCDownReducePublish, dim3(grid_n, tile_m), dim3(THREADS), 0,
                static_cast<hipStream_t>(stream), d_partial_fp32, tile_c, *publication);
        }
        else if (kb > 1)
        {
            const auto row_work = llaminar2::projectionWorkForLaunch(M, row_range).slice(row_base, tile_m);
            llaminar2::dispatchProjectionWorkMode(M, [&]<bool HasWork>() {
                const auto submit = [&]<bool Fold>() {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(gemv_native_quantised_reduce_small_m_kernel_t<TN, CPT, HasWork, Fold>),
                        dim3(grid_n, reducer_row_groups), dim3(THREADS, 1, 1), 0,
                        static_cast<hipStream_t>(stream),
                        d_partial_fp32, tile_c, tile_m, N, kb, tile_rows, row_work, destination_fold);
                };
                if (destination_fold.isIdentity())
                    submit.template operator()<false>();
                else
                    submit.template operator()<true>();
            });
        }

        err = hipGetLastError();
        if (err != hipSuccess)
        {
            fprintf(stderr, "[rocmGemv_native_quantised_small_m_fp32] reduce launch failed: %s (M=%d tile_base=%d tile_m=%d N=%d K=%d codebook=%u)\n",
                    hipGetErrorString(err), M, row_base, tile_m, N, K,
                    static_cast<unsigned>(FMT));
            return false;
        }
    }

    return true;
}

template <NativeQuantisedFormat FMT>
bool rocmLaunch_native_quantised_small_m_batched_fp32(
    const int8_t* d_A_int8,
    const uint8_t* const* d_payloads,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes* d_metas,
    const float* const* d_biases,
    float* const* d_outputs,
    const float* d_scale_A_blockwise,
    const int32_t* d_sum_A_blockwise,
    float* const* d_partials,
    const int* Ns,
    int num_projections,
    int M, int K,
    int device_id,
    void* stream,
    int call_kb_override = -1,
    int call_waves_override = -1,
    const llaminar2::DeviceRowRange *row_range = nullptr)
{
    constexpr int NUM_CUS = 60;
    constexpr int MIN_BLOCKS_PER_WAVE = 1;
    constexpr int KB_CAP = NATIVE_QUANTISED_SMALL_M_GRAPH_SAFE_KB_CAP;
    constexpr int TN = 64;
    constexpr int CPT = 1;
    constexpr int THREADS = TN / CPT;

    (void)device_id;

    const int blocks_per_row = K / 32;
    const auto rows = row_range ? *row_range :
        llaminar2::DeviceRowRange::fullyActive(M);
    if (!stream || rows.physicalRows() != M)
        return false;
    NativeQuantisedSmallMBatchedArgs args{.rows = rows,.work=llaminar2::projectionWorkForLaunch(M,row_range)};
    args.num_projections = num_projections;
    for (int p = 0; p < num_projections; ++p)
    {
        const int grid_n = (Ns[p] + TN - 1) / TN;
        args.N[p] = Ns[p];
        args.grid_offsets[p] = args.total_grid_n;
        args.total_grid_n += grid_n;
        args.payload[p] = d_payloads[p];
        args.scales[p] = d_metas[p].primary;
        args.mins[p] = static_cast<const uint16_t*>(d_metas[p].secondary);
        args.emins[p] = d_metas[p].emins;
        args.metadata_layout[p] = ::llaminar2::rocm_native_metadata::packedLayout(d_metas[p]);
        args.bias[p] = d_biases ? d_biases[p] : nullptr;
        args.output[p] = d_outputs[p];
        args.partial[p] = d_partials ? d_partials[p] : nullptr;
        args.codebook[p] = static_cast<uint8_t>(FMT);
    }
    args.grid_offsets[num_projections] = args.total_grid_n;

    const auto& rocm_env = llaminar2::debugEnv().rocm;
    const int api_kb_override = llaminar2::rocm::native_quantised_internal::kbOverride();
    const int api_waves_override = llaminar2::rocm::native_quantised_internal::targetWavesOverride();
    const int explicit_kb_override =
        (call_kb_override > 0)
            ? call_kb_override
            : ((api_kb_override > 0) ? api_kb_override : rocm_env.native_quantised_gemv_kb);
    const int explicit_waves_override =
        (call_waves_override > 0)
            ? call_waves_override
            : ((api_waves_override > 0) ? api_waves_override : rocm_env.native_quantised_gemv_target_waves);
    const bool decode_equivalent = llaminar2::rocm::native_quantised_internal::decodeEquivalentSmallMMode();
    if (!llaminar2::rocm::native_quantised_internal::validateDecodeEquivalentKBOverride(
            "rocmGemv_native_quantised_small_m_batched_fp32",
            explicit_kb_override,
            M,
            0,
            K,
            num_projections))
    {
        return false;
    }
    const auto generated_cfg =
        decode_equivalent
            ? llaminar2::rocm::native_quantised_internal::resolveCommonSerialM1RuntimeConfig(
                  static_cast<uint8_t>(FMT), Ns, num_projections, K)
            : (num_projections == 1
                   ? llaminar2::rocm::native_quantised_internal::resolveDecodeGeneratedRuntimeConfig(
                         static_cast<uint8_t>(FMT), M, Ns[0], K)
                   : NativeQuantisedDecodeGeneratedRuntimeConfig{});
    if (decode_equivalent &&
        explicit_kb_override <= 0 &&
        !generated_cfg.has_generated)
    {
        fprintf(stderr,
                "[rocmGemv_native_quantised_small_m_batched_fp32] fused verifier group has no common serial M=1 split-K policy (M=%d K=%d projections=%d codebook=%u)\n",
                M, K, num_projections, static_cast<unsigned>(FMT));
        return false;
    }
    const int kb_override =
        (explicit_kb_override > 0)
            ? explicit_kb_override
            : (generated_cfg.has_generated ? generated_cfg.kb : -1);
    const int waves_override =
        (explicit_waves_override > 0)
            ? explicit_waves_override
            : (generated_cfg.has_generated ? generated_cfg.target_waves_per_cu : -1);
    if (kb_override > KB_CAP)
    {
        fprintf(stderr,
                "[rocmGemv_native_quantised_small_m_batched_fp32] requested kb=%d exceeds graph-safe small-M cap=%d (M=%d K=%d projections=%d)\n",
                kb_override, KB_CAP, M, K, num_projections);
        return false;
    }

    constexpr int DEFAULT_TARGET_WAVES_PER_CU = 12;
    const int target_waves_per_cu = (waves_override > 0) ? waves_override : DEFAULT_TARGET_WAVES_PER_CU;
    const int target_total_waves = target_waves_per_cu * NUM_CUS;
    const int verifier_rows_per_tile = native_quantised_verifier_rows_per_tile(M, args.total_grid_n * 4);
    const int logical_row_tiles =
        (M + verifier_rows_per_tile - 1) / verifier_rows_per_tile;
    const int resident_tiles =
        max(1, args.total_grid_n * logical_row_tiles);
    int kb_raw = max(1, (target_total_waves + resident_tiles - 1) / resident_tiles);
    int kb_max = max(1, blocks_per_row / MIN_BLOCKS_PER_WAVE);
    kb_max = min(kb_max, KB_CAP);
    kb_raw = min(kb_raw, kb_max);

    int kb = kb_raw;
    if (blocks_per_row % kb_raw != 0)
    {
        for (int d = 1; d < kb_raw; ++d)
        {
            if (kb_raw - d >= 1 && blocks_per_row % (kb_raw - d) == 0) { kb = kb_raw - d; break; }
            if (kb_raw + d <= kb_max && blocks_per_row % (kb_raw + d) == 0) { kb = kb_raw + d; break; }
        }
    }
    if (kb_override > 0)
    {
        kb = min(kb_override, KB_CAP);
        if (kb > blocks_per_row) kb = blocks_per_row;
    }
    if (kb < 1) kb = 1;

    bool canonical_members = generated_cfg.has_generated && api_kb_override <= 0 && api_waves_override <= 0 &&
        rocm_env.native_quantised_gemv_kb <= 0 && rocm_env.native_quantised_gemv_target_waves <= 0;
    canonical_members = canonical_members && llaminar2::rocm::matchesNativeQuantisedVerifierSerialPolicies(
        num_projections, {kb,target_waves_per_cu}, [&](int member)
            -> std::optional<llaminar2::rocm::NativeQuantisedVerifierSerialPolicy> {
            const auto policy = llaminar2::rocm::native_quantised_internal::resolveSerialM1RuntimeConfig(static_cast<uint8_t>(FMT), Ns[member], K);
            if(!policy.has_generated || (llaminar2::rocm::native_quantised_internal::serialPartitionN() > 0 &&
                llaminar2::rocm::native_quantised_internal::serialPartitionN() != Ns[member]))return std::nullopt;
            return llaminar2::rocm::NativeQuantisedVerifierSerialPolicy{policy.kb,policy.target_waves_per_cu};
        });
    const auto verifier_candidate = llaminar2::rocm::nativeQuantisedVerifierProducer(
        device_id, decode_equivalent, {rows, args.payload[0], Ns[0], K, num_projections, static_cast<uint8_t>(FMT),
        canonical_members ? llaminar2::rocm::NativeQuantisedVerifierPolicyMatch::CanonicalSerial
            : llaminar2::rocm::NativeQuantisedVerifierPolicyMatch::Unmeasured,
        &args, d_A_int8, d_scale_A_blockwise, d_sum_A_blockwise});
    const bool wmma = verifier_candidate != llaminar2::rocm::NativeQuantisedVerifierCandidate::Dot4;

    if (kb > 1)
    {
        for (int p = 0; p < num_projections; ++p)
        {
            if (!args.partial[p])
            {
                fprintf(stderr,
                        "[rocmGemv_native_quantised_small_m_batched_fp32] kb=%d>1 but projection %d has no partial buffer (M=%d N=%d K=%d)\n",
                        kb, p, M, args.N[p], K);
                return false;
            }
        }
    }

    llaminar2::rocm::native_quantised_internal::recordSmallMLaunch(
        M,
        0,
        K,
        static_cast<unsigned>(FMT),
        args.total_grid_n,
        kb,
        target_waves_per_cu,
        true,
        num_projections);

    if ((M > llaminar2::kDefaultNativeQuantisedVerifierRowCapacity || (kb > 1 && args.total_grid_n >= 180)) && !wmma)
    {
        const auto launch_fused = [&]<int FusedRows>() {
            const int fused_row_groups = llaminar2::deviceRowWorkerGroups(
                args.rows, FusedRows, args.total_grid_n, target_total_waves);
            llaminar2::dispatchProjectionWorkMode(M, [&]<bool HasWork>() {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(gemv_native_quantised_small_m_batched_fused_kb_kernel_t<
                        TN, FusedRows, FMT, HasWork>),
                    dim3(args.total_grid_n, 1, fused_row_groups),
                    dim3(THREADS, 1, 1), 0,
                    static_cast<hipStream_t>(stream),
                    d_A_int8, d_scale_A_blockwise, d_sum_A_blockwise, args, K, kb);
            });
        };
        if (M <= NATIVE_QUANTISED_VERIFIER_SHORT_ROWS_PER_TILE)
            launch_fused.template operator()<NATIVE_QUANTISED_VERIFIER_SHORT_ROWS_PER_TILE>();
        else if (M <= NATIVE_QUANTISED_VERIFIER_WIDE_ROWS_PER_TILE)
            launch_fused.template operator()<NATIVE_QUANTISED_VERIFIER_WIDE_ROWS_PER_TILE>();
        else
            launch_fused.template operator()<NATIVE_QUANTISED_VERIFIER_OCT_ROWS_PER_TILE>();
        hipError_t err = hipGetLastError();
        if (err != hipSuccess)
        {
            fprintf(stderr,
                    "[rocmGemv_native_quantised_small_m_batched_fp32] fused-KB launch failed: %s (M=%d K=%d kb=%d projections=%d codebook=%u)\n",
                    hipGetErrorString(err), M, K, kb, num_projections, static_cast<unsigned>(FMT));
            return false;
        }
        return true;
    }

    const int workspace_tile_rows = min(
        M,
        llaminar2::kDefaultNativeQuantisedVerifierRowCapacity);
    for (int row_base = 0; row_base < M; row_base += workspace_tile_rows)
    {
        const int tile_m = min(workspace_tile_rows, M - row_base);
        const int tile_rows_per_group = wmma ? 16 : native_quantised_verifier_rows_per_tile(tile_m, args.total_grid_n * kb, kb);
        NativeQuantisedSmallMBatchedArgs tile_args = args;
        tile_args.rows = rows.slice(row_base, tile_m);
        tile_args.work = args.work.slice(row_base,tile_m);
        const int tile_row_groups = llaminar2::deviceRowWorkerGroups(
            tile_args.rows, tile_rows_per_group,
            static_cast<int64_t>(args.total_grid_n) * kb, target_total_waves);
        const int reducer_row_groups = llaminar2::deviceRowWorkerGroups(
            tile_args.rows, 1, args.total_grid_n, target_total_waves);
        for (int p = 0; p < num_projections; ++p)
        {
            tile_args.output[p] +=
                static_cast<size_t>(row_base) * tile_args.N[p];
        }

        const int8_t* tile_a =
            d_A_int8 + static_cast<size_t>(row_base) * K;
        const float* tile_scales =
            d_scale_A_blockwise +
            static_cast<size_t>(row_base) * blocks_per_row;
        const int32_t* tile_sums =
            d_sum_A_blockwise
                ? d_sum_A_blockwise +
                      static_cast<size_t>(row_base) * blocks_per_row
                : nullptr;

        // Publication is fixed by the serial-M1 K-partition policy. Compile
        // only its live destination/epilogue into this captured producer.
        const auto launch = [&]<NativeQuantisedVerifierPublication Publication>()
        {
            if (wmma)
            {
                llaminar2::rocm::submitNativeQuantisedVerifierWmma({
                    .activations=tile_a,.activation_scales=tile_scales,.activation_sums=tile_sums,.projections=tile_args,
                    .device=device_id,.k=K,.partitions=kb,.row_workers=tile_row_groups,
                    .has_request_work=llaminar2::currentProjectionRowWork(M)!=nullptr,
                    .publication=Publication==NativeQuantisedVerifierPublication::DirectOutput
                        ? llaminar2::rocm::VerifierWmmaPublication::Batched
                        : llaminar2::rocm::VerifierWmmaPublication::OrderedPartial},stream);
            }
            else if (tile_rows_per_group == NATIVE_QUANTISED_VERIFIER_SHORT_ROWS_PER_TILE)
            {
                llaminar2::dispatchProjectionWorkMode(M,[&]<bool HasWork>() {
        hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(gemv_native_quantised_small_m_batched_shared_kernel_t<
                        TN, CPT, NATIVE_QUANTISED_VERIFIER_SHORT_ROWS_PER_TILE, FMT, Publication, HasWork>),
                    dim3(tile_args.total_grid_n, kb, tile_row_groups),
                    dim3(THREADS, 1, 1), 0,
                    static_cast<hipStream_t>(stream),
                    tile_a, tile_scales, tile_sums, tile_args, K,
                    (blocks_per_row + kb - 1) / kb);
        });
            }
            else if (tile_rows_per_group == NATIVE_QUANTISED_VERIFIER_WIDE_ROWS_PER_TILE)
            {
                llaminar2::dispatchProjectionWorkMode(M,[&]<bool HasWork>() {
        hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(gemv_native_quantised_small_m_batched_shared_kernel_t<
                        TN, CPT, NATIVE_QUANTISED_VERIFIER_WIDE_ROWS_PER_TILE, FMT, Publication, HasWork>),
                    dim3(tile_args.total_grid_n, kb, tile_row_groups),
                    dim3(THREADS, 1, 1), 0,
                    static_cast<hipStream_t>(stream),
                    tile_a, tile_scales, tile_sums, tile_args, K,
                    (blocks_per_row + kb - 1) / kb);
        });
            }
            else
            {
                llaminar2::dispatchProjectionWorkMode(M,[&]<bool HasWork>() {
        hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(gemv_native_quantised_small_m_batched_shared_kernel_t<
                        TN, CPT, NATIVE_QUANTISED_VERIFIER_OCT_ROWS_PER_TILE, FMT, Publication, HasWork>),
                    dim3(tile_args.total_grid_n, kb, tile_row_groups),
                    dim3(THREADS, 1, 1), 0,
                    static_cast<hipStream_t>(stream),
                    tile_a, tile_scales, tile_sums, tile_args, K,
                    (blocks_per_row + kb - 1) / kb);
        });
            }
        };
        if (kb == 1)
            launch.template operator()<NativeQuantisedVerifierPublication::DirectOutput>();
        else
            launch.template operator()<NativeQuantisedVerifierPublication::OrderedPartial>();

        hipError_t err = hipGetLastError();
        if (err != hipSuccess)
        {
            fprintf(stderr,
                    "[rocmGemv_native_quantised_small_m_batched_fp32] kernel launch failed: %s (M=%d tile_base=%d tile_m=%d K=%d projections=%d codebook=%u)\n",
                    hipGetErrorString(err), M, row_base, tile_m, K,
                    num_projections, static_cast<unsigned>(FMT));
            return false;
        }

        if (kb > 1)
        {
            llaminar2::dispatchProjectionWorkMode(M,[&]<bool HasWork>() {
        hipLaunchKernelGGL(
                HIP_KERNEL_NAME(gemv_native_quantised_reduce_small_m_batched_kernel_t<TN, CPT, HasWork>),
                dim3(tile_args.total_grid_n, reducer_row_groups),
                dim3(THREADS, 1, 1), 0,
                static_cast<hipStream_t>(stream), tile_args, kb);
        });
        }

        err = hipGetLastError();
        if (err != hipSuccess)
        {
            fprintf(stderr,
                    "[rocmGemv_native_quantised_small_m_batched_fp32] reduce launch failed: %s (M=%d tile_base=%d tile_m=%d K=%d projections=%d codebook=%u)\n",
                    hipGetErrorString(err), M, row_base, tile_m, K,
                    num_projections, static_cast<unsigned>(FMT));
            return false;
        }
    }

    return true;
}

static bool nativeQuantisedCodebookRequiresAux(uint8_t codebook_id)
{
    switch (static_cast<NativeQuantisedFormat>(codebook_id))
    {
    case NATIVE_QUANTISED_IQ3_S:
    case NATIVE_QUANTISED_IQ4_XS_SOURCE:
    case NATIVE_QUANTISED_Q4_1:
    case NATIVE_QUANTISED_Q5_1:
    case NATIVE_QUANTISED_Q6_K:
    case NATIVE_QUANTISED_Q3_K:
    case NATIVE_QUANTISED_Q2_K:
    case NATIVE_QUANTISED_IQ2_S:
    case NATIVE_QUANTISED_IQ2_XS:
    case NATIVE_QUANTISED_IQ1_S:
    case NATIVE_QUANTISED_IQ1_M:
        return true;
    default:
        return false;
    }
}

static bool nativeQuantisedCodebookRequiresEmins(uint8_t codebook_id)
{
    return static_cast<NativeQuantisedFormat>(codebook_id) == NATIVE_QUANTISED_Q2_K;
}

static bool nativeQuantisedCodebookSupported(uint8_t codebook_id)
{
    switch (static_cast<NativeQuantisedFormat>(codebook_id))
    {
    case NATIVE_QUANTISED_Q4_0:
    case NATIVE_QUANTISED_IQ4_NL:
    case NATIVE_QUANTISED_IQ4_XS_SOURCE:
    case NATIVE_QUANTISED_MXFP4:
    case NATIVE_QUANTISED_Q4_1:
    case NATIVE_QUANTISED_Q5_0:
    case NATIVE_QUANTISED_Q5_1:
    case NATIVE_QUANTISED_Q6_K:
    case NATIVE_QUANTISED_Q3_K:
    case NATIVE_QUANTISED_Q2_K:
    case NATIVE_QUANTISED_IQ3_S:
    case NATIVE_QUANTISED_IQ3_XXS:
    case NATIVE_QUANTISED_IQ2_S:
    case NATIVE_QUANTISED_IQ2_XS:
    case NATIVE_QUANTISED_IQ2_XXS:
    case NATIVE_QUANTISED_IQ1_S:
    case NATIVE_QUANTISED_IQ1_M:
    case NATIVE_QUANTISED_Q8_0:
    case NATIVE_QUANTISED_Q2_0:
        return true;
    default:
        return false;
    }
}

bool rocmLaunch_native_quantised_small_m_batched_mixed_fp32(
    const int8_t* d_A_int8,
    const uint8_t* const* d_payloads,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes* d_metas,
    const float* const* d_biases,
    float* const* d_outputs,
    const float* d_scale_A_blockwise,
    const int32_t* d_sum_A_blockwise,
    float* const* d_partials,
    const int* Ns,
    const uint8_t* codebook_ids,
    int num_projections,
    int M, int K,
    int device_id,
    void* stream,
    int call_kb_override = -1,
    int call_waves_override = -1,
    const llaminar2::DeviceRowRange *row_range = nullptr)
{
    constexpr int NUM_CUS = 60;
    constexpr int MIN_BLOCKS_PER_WAVE = 1;
    constexpr int KB_CAP = NATIVE_QUANTISED_SMALL_M_GRAPH_SAFE_KB_CAP;
    constexpr int TN = 64;
    constexpr int CPT = 1;
    constexpr int THREADS = TN / CPT;

    (void)device_id;

    const int blocks_per_row = K / 32;
    const auto rows = row_range ? *row_range :
        llaminar2::DeviceRowRange::fullyActive(M);
    if (!stream || rows.physicalRows() != M)
        return false;
    NativeQuantisedSmallMBatchedArgs args{.rows = rows,.work=llaminar2::projectionWorkForLaunch(M,row_range)};
    args.num_projections = num_projections;
    for (int p = 0; p < num_projections; ++p)
    {
        const int grid_n = (Ns[p] + TN - 1) / TN;
        args.N[p] = Ns[p];
        args.grid_offsets[p] = args.total_grid_n;
        args.total_grid_n += grid_n;
        args.payload[p] = d_payloads[p];
        args.scales[p] = d_metas[p].primary;
        args.mins[p] = static_cast<const uint16_t*>(d_metas[p].secondary);
        args.emins[p] = d_metas[p].emins;
        args.metadata_layout[p] = ::llaminar2::rocm_native_metadata::packedLayout(d_metas[p]);
        args.bias[p] = d_biases ? d_biases[p] : nullptr;
        args.output[p] = d_outputs[p];
        args.partial[p] = d_partials ? d_partials[p] : nullptr;
        args.codebook[p] = codebook_ids[p];
    }
    args.grid_offsets[num_projections] = args.total_grid_n;

    const auto& rocm_env = llaminar2::debugEnv().rocm;
    const int api_kb_override = llaminar2::rocm::native_quantised_internal::kbOverride();
    const int api_waves_override = llaminar2::rocm::native_quantised_internal::targetWavesOverride();
    const int explicit_kb_override =
        (call_kb_override > 0)
            ? call_kb_override
            : ((api_kb_override > 0) ? api_kb_override : rocm_env.native_quantised_gemv_kb);
    const int explicit_waves_override =
        (call_waves_override > 0)
            ? call_waves_override
            : ((api_waves_override > 0) ? api_waves_override : rocm_env.native_quantised_gemv_target_waves);
    const bool decode_equivalent = llaminar2::rocm::native_quantised_internal::decodeEquivalentSmallMMode();
    if (!llaminar2::rocm::native_quantised_internal::validateDecodeEquivalentKBOverride(
            "rocmGemv_native_quantised_small_m_batched_mixed_fp32",
            explicit_kb_override,
            M,
            0,
            K,
            num_projections))
    {
        return false;
    }
    const auto generated_cfg =
        decode_equivalent
            ? llaminar2::rocm::native_quantised_internal::resolveCommonSerialM1RuntimeConfig(
                  codebook_ids, Ns, num_projections, K)
            : (num_projections == 1
                   ? llaminar2::rocm::native_quantised_internal::resolveDecodeGeneratedRuntimeConfig(
                         codebook_ids[0], M, Ns[0], K)
                   : NativeQuantisedDecodeGeneratedRuntimeConfig{});
    if (decode_equivalent &&
        explicit_kb_override <= 0 &&
        !generated_cfg.has_generated)
    {
        fprintf(stderr,
                "[rocmGemv_native_quantised_small_m_batched_mixed_fp32] fused verifier group has no common serial M=1 split-K policy (M=%d K=%d projections=%d)\n",
                M, K, num_projections);
        return false;
    }
    const int kb_override =
        (explicit_kb_override > 0)
            ? explicit_kb_override
            : (generated_cfg.has_generated ? generated_cfg.kb : -1);
    const int waves_override =
        (explicit_waves_override > 0)
            ? explicit_waves_override
            : (generated_cfg.has_generated ? generated_cfg.target_waves_per_cu : -1);
    if (kb_override > KB_CAP)
    {
        fprintf(stderr,
                "[rocmGemv_native_quantised_small_m_batched_mixed_fp32] requested kb=%d exceeds graph-safe small-M cap=%d (M=%d K=%d projections=%d)\n",
                kb_override, KB_CAP, M, K, num_projections);
        return false;
    }

    constexpr int DEFAULT_TARGET_WAVES_PER_CU = 12;
    const int target_waves_per_cu = (waves_override > 0) ? waves_override : DEFAULT_TARGET_WAVES_PER_CU;
    const int target_total_waves = target_waves_per_cu * NUM_CUS;
    const int verifier_rows_per_tile = native_quantised_verifier_rows_per_tile(M, args.total_grid_n * 4);
    const int logical_row_tiles =
        (M + verifier_rows_per_tile - 1) / verifier_rows_per_tile;
    const int resident_tiles =
        max(1, args.total_grid_n * logical_row_tiles);
    int kb_raw = max(1, (target_total_waves + resident_tiles - 1) / resident_tiles);
    int kb_max = max(1, blocks_per_row / MIN_BLOCKS_PER_WAVE);
    kb_max = min(kb_max, KB_CAP);
    kb_raw = min(kb_raw, kb_max);

    int kb = kb_raw;
    if (blocks_per_row % kb_raw != 0)
    {
        for (int d = 1; d < kb_raw; ++d)
        {
            if (kb_raw - d >= 1 && blocks_per_row % (kb_raw - d) == 0) { kb = kb_raw - d; break; }
            if (kb_raw + d <= kb_max && blocks_per_row % (kb_raw + d) == 0) { kb = kb_raw + d; break; }
        }
    }
    if (kb_override > 0)
    {
        kb = min(kb_override, KB_CAP);
        if (kb > blocks_per_row) kb = blocks_per_row;
    }
    if (kb < 1) kb = 1;

    // Equal K partitions alone do not authenticate a complete subgroup's
    // performance policy: every member must also own the actual wave target.
    bool canonical_members = (llaminar2::rocm::ScopedNativeQuantisedVerifierBundle::current() ||
        llaminar2::rocm::hasNativeQuantisedGDNVerifier()) &&
        generated_cfg.has_generated && api_kb_override <= 0 && api_waves_override <= 0 &&
        rocm_env.native_quantised_gemv_kb <= 0 && rocm_env.native_quantised_gemv_target_waves <= 0;
    canonical_members = canonical_members && llaminar2::rocm::matchesNativeQuantisedVerifierSerialPolicies(
        num_projections, {kb,target_waves_per_cu}, [&](int member)
            -> std::optional<llaminar2::rocm::NativeQuantisedVerifierSerialPolicy> {
            const auto policy = llaminar2::rocm::native_quantised_internal::resolveSerialM1RuntimeConfig(codebook_ids[member], Ns[member], K);
            if(!policy.has_generated || (llaminar2::rocm::native_quantised_internal::serialPartitionN() > 0 &&
                llaminar2::rocm::native_quantised_internal::serialPartitionN() != Ns[member]))return std::nullopt;
            return llaminar2::rocm::NativeQuantisedVerifierSerialPolicy{policy.kb,policy.target_waves_per_cu};
        });
    const auto verifier_candidate = llaminar2::rocm::nativeQuantisedVerifierProducer(
        device_id, decode_equivalent, {rows, args.payload[0], Ns[0], K, num_projections, args.codebook[0],
        canonical_members ? llaminar2::rocm::NativeQuantisedVerifierPolicyMatch::CanonicalSerial
            : llaminar2::rocm::NativeQuantisedVerifierPolicyMatch::Unmeasured,
        &args, d_A_int8, d_scale_A_blockwise, d_sum_A_blockwise});
    const bool wmma = verifier_candidate != llaminar2::rocm::NativeQuantisedVerifierCandidate::Dot4;

    if (kb > 1)
    {
        for (int p = 0; p < num_projections; ++p)
        {
            if (!args.partial[p])
            {
                fprintf(stderr,
                        "[rocmGemv_native_quantised_small_m_batched_mixed_fp32] kb=%d>1 but projection %d has no partial buffer (M=%d N=%d K=%d codebook=%u)\n",
                        kb, p, M, args.N[p], K, static_cast<unsigned>(args.codebook[p]));
                return false;
            }
        }
    }

    llaminar2::rocm::native_quantised_internal::recordSmallMLaunch(
        M,
        0,
        K,
        255,
        args.total_grid_n,
        kb,
        target_waves_per_cu,
        true,
        num_projections);

    if (M > llaminar2::kDefaultNativeQuantisedVerifierRowCapacity && !wmma)
    {
        constexpr int FUSED_ROWS = NATIVE_QUANTISED_VERIFIER_WIDE_ROWS_PER_TILE;
        const int fused_row_groups = llaminar2::deviceRowWorkerGroups(
            args.rows, FUSED_ROWS, args.total_grid_n, target_total_waves);
        llaminar2::dispatchProjectionWorkMode(M, [&]<bool HasWork>() {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(gemv_native_quantised_small_m_batched_mixed_fused_kb_kernel_t<
                    TN, FUSED_ROWS, HasWork>),
                dim3(args.total_grid_n, 1, fused_row_groups),
                dim3(THREADS, 1, 1), 0,
                static_cast<hipStream_t>(stream),
                d_A_int8, d_scale_A_blockwise, d_sum_A_blockwise, args, K, kb);
        });
        hipError_t err = hipGetLastError();
        if (err != hipSuccess)
        {
            fprintf(stderr,
                    "[rocmGemv_native_quantised_small_m_batched_mixed_fp32] fused-KB launch failed: %s (M=%d K=%d kb=%d projections=%d)\n",
                    hipGetErrorString(err), M, K, kb, num_projections);
            return false;
        }
        return true;
    }

    const int workspace_tile_rows = min(
        M,
        llaminar2::kDefaultNativeQuantisedVerifierRowCapacity);
    for (int row_base = 0; row_base < M; row_base += workspace_tile_rows)
    {
        const int tile_m = min(workspace_tile_rows, M - row_base);
        const int tile_rows_per_group = wmma ? 16 : native_quantised_verifier_rows_per_tile(tile_m, args.total_grid_n * kb, kb);
        NativeQuantisedSmallMBatchedArgs tile_args = args;
        tile_args.rows = rows.slice(row_base, tile_m);
        tile_args.work = args.work.slice(row_base,tile_m);
        const int tile_row_groups = llaminar2::deviceRowWorkerGroups(
            tile_args.rows, tile_rows_per_group,
            static_cast<int64_t>(args.total_grid_n) * kb, target_total_waves);
        const int reducer_row_groups = llaminar2::deviceRowWorkerGroups(
            tile_args.rows, 1, args.total_grid_n, target_total_waves);
        for (int p = 0; p < num_projections; ++p)
        {
            tile_args.output[p] +=
                static_cast<size_t>(row_base) * tile_args.N[p];
        }

        const int8_t* tile_a =
            d_A_int8 + static_cast<size_t>(row_base) * K;
        const float* tile_scales =
            d_scale_A_blockwise +
            static_cast<size_t>(row_base) * blocks_per_row;
        const int32_t* tile_sums =
            d_sum_A_blockwise
                ? d_sum_A_blockwise +
                      static_cast<size_t>(row_base) * blocks_per_row
                : nullptr;

        // Publication is fixed by the serial-M1 K-partition policy. Compile
        // only its live destination/epilogue into this captured producer.
        const auto launch = [&]<NativeQuantisedVerifierPublication Publication>()
        {
            if (wmma)
            {
                llaminar2::rocm::submitNativeQuantisedVerifierWmma({
                    .activations=tile_a,.activation_scales=tile_scales,.activation_sums=tile_sums,.projections=tile_args,
                    .device=device_id,.k=K,.partitions=kb,.row_workers=tile_row_groups,
                    .has_request_work=llaminar2::currentProjectionRowWork(M)!=nullptr,
                    .publication=Publication==NativeQuantisedVerifierPublication::DirectOutput
                        ? llaminar2::rocm::VerifierWmmaPublication::Batched
                        : llaminar2::rocm::VerifierWmmaPublication::OrderedPartial},stream);
            }
            else if (tile_rows_per_group == NATIVE_QUANTISED_VERIFIER_SHORT_ROWS_PER_TILE)
            {
                llaminar2::dispatchProjectionWorkMode(M,[&]<bool HasWork>() {
        hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(gemv_native_quantised_small_m_batched_shared_mixed_kernel_t<
                        TN, CPT, NATIVE_QUANTISED_VERIFIER_SHORT_ROWS_PER_TILE, Publication, HasWork>),
                    dim3(tile_args.total_grid_n, kb, tile_row_groups),
                    dim3(THREADS, 1, 1), 0,
                    static_cast<hipStream_t>(stream),
                    tile_a, tile_scales, tile_sums, tile_args, K,
                    (blocks_per_row + kb - 1) / kb);
        });
            }
            else if (tile_rows_per_group == NATIVE_QUANTISED_VERIFIER_WIDE_ROWS_PER_TILE)
            {
                llaminar2::dispatchProjectionWorkMode(M,[&]<bool HasWork>() {
        hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(gemv_native_quantised_small_m_batched_shared_mixed_kernel_t<
                        TN, CPT, NATIVE_QUANTISED_VERIFIER_WIDE_ROWS_PER_TILE, Publication, HasWork>),
                    dim3(tile_args.total_grid_n, kb, tile_row_groups),
                    dim3(THREADS, 1, 1), 0,
                    static_cast<hipStream_t>(stream),
                    tile_a, tile_scales, tile_sums, tile_args, K,
                    (blocks_per_row + kb - 1) / kb);
        });
            }
            else
            {
                llaminar2::dispatchProjectionWorkMode(M,[&]<bool HasWork>() {
        hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(gemv_native_quantised_small_m_batched_shared_mixed_kernel_t<
                        TN, CPT, NATIVE_QUANTISED_VERIFIER_OCT_ROWS_PER_TILE, Publication, HasWork>),
                    dim3(tile_args.total_grid_n, kb, tile_row_groups),
                    dim3(THREADS, 1, 1), 0,
                    static_cast<hipStream_t>(stream),
                    tile_a, tile_scales, tile_sums, tile_args, K,
                    (blocks_per_row + kb - 1) / kb);
        });
            }
        };
        if (kb == 1)
            launch.template operator()<NativeQuantisedVerifierPublication::DirectOutput>();
        else
            launch.template operator()<NativeQuantisedVerifierPublication::OrderedPartial>();

        hipError_t err = hipGetLastError();
        if (err != hipSuccess)
        {
            fprintf(stderr,
                    "[rocmGemv_native_quantised_small_m_batched_mixed_fp32] kernel launch failed: %s (M=%d tile_base=%d tile_m=%d K=%d projections=%d)\n",
                    hipGetErrorString(err), M, row_base, tile_m, K,
                    num_projections);
            return false;
        }

        if (kb > 1)
        {
            llaminar2::dispatchProjectionWorkMode(M,[&]<bool HasWork>() {
        hipLaunchKernelGGL(
                HIP_KERNEL_NAME(gemv_native_quantised_reduce_small_m_batched_kernel_t<TN, CPT, HasWork>),
                dim3(tile_args.total_grid_n, reducer_row_groups),
                dim3(THREADS, 1, 1), 0,
                static_cast<hipStream_t>(stream), tile_args, kb);
        });
        }

        err = hipGetLastError();
        if (err != hipSuccess)
        {
            fprintf(stderr,
                    "[rocmGemv_native_quantised_small_m_batched_mixed_fp32] reduce launch failed: %s (M=%d tile_base=%d tile_m=%d K=%d projections=%d)\n",
                    hipGetErrorString(err), M, row_base, tile_m, K,
                    num_projections);
            return false;
        }
    }

    return true;
}

namespace llaminar2::rocm {
bool enqueueGroupedHCDownReducePublish(
    const int8_t* activation, const uint8_t* weights, const uint16_t* weight_scales,
    float* raw, const float* activation_scales, const int32_t* activation_sums,
    float* partials, int device, void* stream, const GPUHCDownOutputView& publication)
{
    if (reinterpret_cast<std::uintptr_t>(stream) <= 2 || !activation || !weights ||
        !weight_scales || !raw || !activation_scales || !activation_sums || !partials)
        return false;
    HipDeviceGuard::setDevice(device);
    return rocmLaunch_native_quantised_small_m_fp32<NATIVE_QUANTISED_Q8_0>(
        // Native Q8 has no superblock-coded representation: layout zero.
        activation, weights, ::llaminar2::rocm_native_metadata::perBlockMetadataPlanes(weight_scales, nullptr, nullptr), raw,
        activation_scales, activation_sums,
        partials, publication.rows.physicalRows(), kHCDownColumns, kHCDownReduction, device, stream,
        static_cast<uint8_t>(NATIVE_QUANTISED_Q8_0), &publication.rows, &publication);
}
} // namespace llaminar2::rocm


extern "C" {

/**
 * @brief Execute verifier-depth GEMV with distinct decoder and math policy.
 *
 * `codebook_id` selects the physical weight decoder. The arithmetic policy ID
 * selects the generated split-K geometry whose ordered reduction every row
 * must reproduce. Expert promotion may change only the former.
 */
bool rocmGemv_native_quantised_small_m_fp32_with_sums_policy(
    const int8_t* d_A_int8,
    const uint8_t* d_payload,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes d_meta,
    float* d_C_fp32,
    const float* d_scale_A_blockwise,
    const int32_t* d_sum_A_blockwise,
    float* d_partial_fp32,
    int M, int N, int K,
    uint8_t codebook_id,
    uint8_t arithmetic_policy_codebook_id,
    int device_id, void* stream,
    const llaminar2::DeviceRowRange *row_range,
    llaminar2::rocm::ROCmFP32DestinationFold destination_fold)
{
    if (!stream || N <= 0 || K <= 0 ||
        (row_range && row_range->physicalRows() != M))
    {
        fprintf(stderr, "[rocmGemv_native_quantised_small_m_fp32] invalid stream or physical row geometry (M=%d N=%d K=%d)\n", M, N, K);
        return false;
    }
    llaminar2::HipDeviceGuard::setDevice(device_id);

    if (M <= 0 || (M == 1 && (!row_range || !row_range->countOwner())) ||
        (row_range && row_range->physicalRows() != M))
    {
        fprintf(stderr, "[rocmGemv_native_quantised_small_m_fp32] M requires positive rows and an explicit count owner at M1 (M=%d N=%d K=%d)\n", M, N, K);
        return false;
    }
    if ((K % 32) != 0)
    {
        fprintf(stderr, "[rocmGemv_native_quantised_small_m_fp32] K must be multiple of 32 (M=%d N=%d K=%d)\n", M, N, K);
        return false;
    }
    if (!d_A_int8 || !d_payload || !d_meta.primary || !d_C_fp32 || !d_scale_A_blockwise)
    {
        fprintf(stderr, "[rocmGemv_native_quantised_small_m_fp32] missing required pointer (M=%d N=%d K=%d)\n", M, N, K);
        return false;
    }

    #define LAUNCH_SMALL_M(FMT_TAG)                                                              \
        do {                                                                                      \
            using Traits = NATIVE_QUANTISEDTraits<FMT_TAG>;                                                  \
            if (!::llaminar2::rocm_native_metadata::metadataPlanesComplete(codebook_id, d_meta,              \
                    Traits::requires_secondary_metadata, Traits::needs_emin_array))              \
            {                                                                                     \
                fprintf(stderr, "[rocmGemv_native_quantised_small_m_fp32] codebook_id=%u requires complete admitted metadata planes (M=%d N=%d K=%d)\n", \
                        static_cast<unsigned>(codebook_id), M, N, K);                             \
                return false;                                                                     \
            }                                                                                     \
            return rocmLaunch_native_quantised_small_m_fp32<FMT_TAG>(                                 \
                d_A_int8, d_payload, d_meta, d_C_fp32,                                            \
                d_scale_A_blockwise, d_sum_A_blockwise, d_partial_fp32,                           \
                M, N, K, device_id, stream, arithmetic_policy_codebook_id, row_range, nullptr, destination_fold);                       \
        } while (0)

    switch (static_cast<NativeQuantisedFormat>(codebook_id))
    {
    case NATIVE_QUANTISED_Q4_0:     LAUNCH_SMALL_M(NATIVE_QUANTISED_Q4_0);
    case NATIVE_QUANTISED_IQ4_NL:   LAUNCH_SMALL_M(NATIVE_QUANTISED_IQ4_NL);
    case NATIVE_QUANTISED_IQ4_XS_SOURCE:   LAUNCH_SMALL_M(NATIVE_QUANTISED_IQ4_XS_SOURCE);
    case NATIVE_QUANTISED_MXFP4:    LAUNCH_SMALL_M(NATIVE_QUANTISED_MXFP4);
    case NATIVE_QUANTISED_Q4_1:     LAUNCH_SMALL_M(NATIVE_QUANTISED_Q4_1);
    case NATIVE_QUANTISED_Q5_0:     LAUNCH_SMALL_M(NATIVE_QUANTISED_Q5_0);
    case NATIVE_QUANTISED_Q5_1:     LAUNCH_SMALL_M(NATIVE_QUANTISED_Q5_1);
    case NATIVE_QUANTISED_Q6_K:     LAUNCH_SMALL_M(NATIVE_QUANTISED_Q6_K);
    case NATIVE_QUANTISED_Q3_K:     LAUNCH_SMALL_M(NATIVE_QUANTISED_Q3_K);
    case NATIVE_QUANTISED_Q2_K:     LAUNCH_SMALL_M(NATIVE_QUANTISED_Q2_K);
    case NATIVE_QUANTISED_IQ3_S:    LAUNCH_SMALL_M(NATIVE_QUANTISED_IQ3_S);
    case NATIVE_QUANTISED_IQ3_XXS:  LAUNCH_SMALL_M(NATIVE_QUANTISED_IQ3_XXS);
    case NATIVE_QUANTISED_IQ2_S:    LAUNCH_SMALL_M(NATIVE_QUANTISED_IQ2_S);
    case NATIVE_QUANTISED_IQ2_XS:   LAUNCH_SMALL_M(NATIVE_QUANTISED_IQ2_XS);
    case NATIVE_QUANTISED_IQ2_XXS:  LAUNCH_SMALL_M(NATIVE_QUANTISED_IQ2_XXS);
    case NATIVE_QUANTISED_IQ1_S:    LAUNCH_SMALL_M(NATIVE_QUANTISED_IQ1_S);
    case NATIVE_QUANTISED_IQ1_M:    LAUNCH_SMALL_M(NATIVE_QUANTISED_IQ1_M);
    case NATIVE_QUANTISED_Q8_0:     LAUNCH_SMALL_M(NATIVE_QUANTISED_Q8_0);
    case NATIVE_QUANTISED_Q2_0:
        LAUNCH_SMALL_M(NATIVE_QUANTISED_Q2_0);
    default:
        fprintf(stderr, "[rocmGemv_native_quantised_small_m_fp32] unsupported codebook_id=%u (M=%d N=%d K=%d)\n",
                static_cast<unsigned>(codebook_id), M, N, K);
        return false;
    }

    #undef LAUNCH_SMALL_M
    return false;
}

/** @brief Execute verifier-depth GEMV for self-describing weight bytes. */
bool rocmGemv_native_quantised_small_m_fp32_with_sums(
    const int8_t* d_A_int8,
    const uint8_t* d_payload,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes d_meta,
    float* d_C_fp32,
    const float* d_scale_A_blockwise,
    const int32_t* d_sum_A_blockwise,
    float* d_partial_fp32,
    int M, int N, int K,
    uint8_t codebook_id,
    int device_id, void* stream)
{
    return rocmGemv_native_quantised_small_m_fp32_with_sums_policy(
        d_A_int8,
        d_payload,
        d_meta,
        d_C_fp32,
        d_scale_A_blockwise,
        d_sum_A_blockwise,
        d_partial_fp32,
        M,
        N,
        K,
        codebook_id,
        defaultNativeQuantisedArithmeticPolicyCodebook(codebook_id),
        device_id,
        stream);
}

/** @brief Execute verifier-depth GEMV with explicit source math policy. */
bool rocmGemv_native_quantised_small_m_fp32_with_policy(
    const int8_t* d_A_int8,
    const uint8_t* d_payload,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes d_meta,
    float* d_C_fp32,
    const float* d_scale_A_blockwise,
    float* d_partial_fp32,
    int M, int N, int K,
    uint8_t codebook_id,
    uint8_t arithmetic_policy_codebook_id,
    int device_id, void* stream)
{
    return rocmGemv_native_quantised_small_m_fp32_with_sums_policy(
        d_A_int8,
        d_payload,
        d_meta,
        d_C_fp32,
        d_scale_A_blockwise,
        nullptr,
        d_partial_fp32,
        M,
        N,
        K,
        codebook_id,
        arithmetic_policy_codebook_id,
        device_id,
        stream);
}

bool rocmGemv_native_quantised_small_m_fp32(
    const int8_t* d_A_int8,
    const uint8_t* d_payload,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes d_meta,
    float* d_C_fp32,
    const float* d_scale_A_blockwise,
    float* d_partial_fp32,
    int M, int N, int K,
    uint8_t codebook_id,
    int device_id, void* stream)
{
    return rocmGemv_native_quantised_small_m_fp32_with_sums(
        d_A_int8, d_payload, d_meta,
        d_C_fp32, d_scale_A_blockwise, nullptr, d_partial_fp32,
        M, N, K, codebook_id, device_id, stream);
}

static bool rocmGemv_native_quantised_small_m_batched_fp32_with_sums_policy_impl(
    const int8_t* d_A_int8,
    const uint8_t* const* d_payloads,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes* d_metas,
    const float* const* d_biases,
    float* const* d_outputs,
    const float* d_scale_A_blockwise,
    const int32_t* d_sum_A_blockwise,
    float* const* d_partials,
    const int* Ns,
    int num_projections,
    int M, int K,
    uint8_t codebook_id,
    int device_id,
    void* stream,
    int policy_kb,
    int policy_target_waves,
    const llaminar2::DeviceRowRange *row_range = nullptr)
{
    hipError_t device_err = static_cast<hipError_t>(llaminar2::HipDeviceGuard::setDevice(device_id));
    if (device_err != hipSuccess)
    {
        fprintf(stderr,
                "[rocmGemv_native_quantised_small_m_batched_fp32] hipSetDevice(%d) failed: %s\n",
                device_id, hipGetErrorString(device_err));
        return false;
    }

    if (M <= 0 || (M == 1 && (!row_range || !row_range->countOwner())) ||
        (row_range && row_range->physicalRows() != M))
    {
        fprintf(stderr, "[rocmGemv_native_quantised_small_m_batched_fp32] M requires positive rows and an explicit count owner at M1 (M=%d K=%d projections=%d)\n",
                M, K, num_projections);
        return false;
    }
    if (K <= 0 || (K % 32) != 0)
    {
        fprintf(stderr, "[rocmGemv_native_quantised_small_m_batched_fp32] K must be positive and multiple of 32 (M=%d K=%d projections=%d)\n",
                M, K, num_projections);
        return false;
    }
    if (num_projections <= 0 || num_projections > NATIVE_QUANTISED_SMALL_M_MAX_BATCH)
    {
        fprintf(stderr, "[rocmGemv_native_quantised_small_m_batched_fp32] invalid projection count=%d (max=%d)\n",
                num_projections, NATIVE_QUANTISED_SMALL_M_MAX_BATCH);
        return false;
    }
    if (!d_A_int8 || !d_payloads || !d_metas || !d_outputs ||
        !d_scale_A_blockwise || !d_sum_A_blockwise || !d_partials || !Ns)
    {
        fprintf(stderr, "[rocmGemv_native_quantised_small_m_batched_fp32] missing required pointer (M=%d K=%d projections=%d)\n",
                M, K, num_projections);
        return false;
    }
    for (int p = 0; p < num_projections; ++p)
    {
        if (Ns[p] <= 0 || !d_payloads[p] || !d_metas[p].primary || !d_outputs[p] || !d_partials[p])
        {
            fprintf(stderr, "[rocmGemv_native_quantised_small_m_batched_fp32] invalid projection %d (N=%d payload=%p scales=%p output=%p partial=%p)\n",
                    p, Ns[p], static_cast<const void*>(d_payloads[p]),
                    static_cast<const void*>(d_metas[p].primary),
                    static_cast<const void*>(d_outputs[p]),
                    static_cast<const void*>(d_partials[p]));
            return false;
        }
    }

#define DISPATCH_BATCHED_FMT(FMT_TAG)                                                                   \
    do {                                                                                                \
        using Traits = NATIVE_QUANTISEDTraits<FMT_TAG>;                                                            \
        for (int p = 0; p < num_projections; ++p) {                                                     \
            if (!::llaminar2::rocm_native_metadata::metadataPlanesComplete(codebook_id, d_metas[p],                    \
                    Traits::requires_secondary_metadata, Traits::needs_emin_array)) {                  \
                fprintf(stderr, "[rocmGemv_native_quantised_small_m_batched_fp32] projection %d codebook_id=%u requires complete admitted metadata planes (M=%d N=%d K=%d)\n", \
                        p, codebook_id, M, Ns[p], K);                                                  \
                return false;                                                                          \
            }                                                                                          \
        }                                                                                              \
        return rocmLaunch_native_quantised_small_m_batched_fp32<FMT_TAG>(                                  \
            d_A_int8, d_payloads, d_metas, d_biases, d_outputs,                                         \
            d_scale_A_blockwise, d_sum_A_blockwise, d_partials, Ns, num_projections, M, K,             \
            device_id, stream, policy_kb, policy_target_waves, row_range);                                        \
    } while (0)

    switch (codebook_id)
    {
    case NATIVE_QUANTISED_Q4_0:     DISPATCH_BATCHED_FMT(NATIVE_QUANTISED_Q4_0);
    case NATIVE_QUANTISED_IQ4_NL:   DISPATCH_BATCHED_FMT(NATIVE_QUANTISED_IQ4_NL);
    case NATIVE_QUANTISED_IQ4_XS_SOURCE:   DISPATCH_BATCHED_FMT(NATIVE_QUANTISED_IQ4_XS_SOURCE);
    case NATIVE_QUANTISED_MXFP4:    DISPATCH_BATCHED_FMT(NATIVE_QUANTISED_MXFP4);
    case NATIVE_QUANTISED_Q4_1:     DISPATCH_BATCHED_FMT(NATIVE_QUANTISED_Q4_1);
    case NATIVE_QUANTISED_Q5_0:     DISPATCH_BATCHED_FMT(NATIVE_QUANTISED_Q5_0);
    case NATIVE_QUANTISED_Q5_1:     DISPATCH_BATCHED_FMT(NATIVE_QUANTISED_Q5_1);
    case NATIVE_QUANTISED_Q6_K:     DISPATCH_BATCHED_FMT(NATIVE_QUANTISED_Q6_K);
    case NATIVE_QUANTISED_Q3_K:     DISPATCH_BATCHED_FMT(NATIVE_QUANTISED_Q3_K);
    case NATIVE_QUANTISED_Q2_K:     DISPATCH_BATCHED_FMT(NATIVE_QUANTISED_Q2_K);
    case NATIVE_QUANTISED_IQ3_S:    DISPATCH_BATCHED_FMT(NATIVE_QUANTISED_IQ3_S);
    case NATIVE_QUANTISED_IQ3_XXS:  DISPATCH_BATCHED_FMT(NATIVE_QUANTISED_IQ3_XXS);
    case NATIVE_QUANTISED_IQ2_S:    DISPATCH_BATCHED_FMT(NATIVE_QUANTISED_IQ2_S);
    case NATIVE_QUANTISED_IQ2_XS:   DISPATCH_BATCHED_FMT(NATIVE_QUANTISED_IQ2_XS);
    case NATIVE_QUANTISED_IQ2_XXS:  DISPATCH_BATCHED_FMT(NATIVE_QUANTISED_IQ2_XXS);
    case NATIVE_QUANTISED_IQ1_S:    DISPATCH_BATCHED_FMT(NATIVE_QUANTISED_IQ1_S);
    case NATIVE_QUANTISED_IQ1_M:    DISPATCH_BATCHED_FMT(NATIVE_QUANTISED_IQ1_M);
    case NATIVE_QUANTISED_Q8_0:     DISPATCH_BATCHED_FMT(NATIVE_QUANTISED_Q8_0);
    case NATIVE_QUANTISED_Q2_0:
        DISPATCH_BATCHED_FMT(NATIVE_QUANTISED_Q2_0);
    default:
        fprintf(stderr, "[rocmGemv_native_quantised_small_m_batched_fp32] unsupported codebook_id=%u (M=%d K=%d projections=%d)\n",
                codebook_id, M, K, num_projections);
        return false;
    }

#undef DISPATCH_BATCHED_FMT
}

bool rocmGemv_native_quantised_small_m_batched_fp32_with_sums_policy(
    const int8_t* d_A_int8,
    const uint8_t* const* d_payloads,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes* d_metas,
    const float* const* d_biases,
    float* const* d_outputs,
    const float* d_scale_A_blockwise,
    const int32_t* d_sum_A_blockwise,
    float* const* d_partials,
    const int* Ns,
    int num_projections,
    int M, int K,
    uint8_t codebook_id,
    int device_id,
    void* stream,
    int policy_kb,
    int policy_target_waves,
    const llaminar2::DeviceRowRange *row_range)
{
    return rocmGemv_native_quantised_small_m_batched_fp32_with_sums_policy_impl(
        d_A_int8, d_payloads, d_metas,
        d_biases, d_outputs, d_scale_A_blockwise, d_sum_A_blockwise,
        d_partials, Ns, num_projections, M, K, codebook_id, device_id,
        stream, policy_kb, policy_target_waves, row_range);
}

bool rocmGemv_native_quantised_small_m_batched_fp32_with_sums(
    const int8_t* d_A_int8,
    const uint8_t* const* d_payloads,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes* d_metas,
    const float* const* d_biases,
    float* const* d_outputs,
    const float* d_scale_A_blockwise,
    const int32_t* d_sum_A_blockwise,
    float* const* d_partials,
    const int* Ns,
    int num_projections,
    int M, int K,
    uint8_t codebook_id,
    int device_id,
    void* stream)
{
    return rocmGemv_native_quantised_small_m_batched_fp32_with_sums_policy_impl(
        d_A_int8, d_payloads, d_metas,
        d_biases, d_outputs, d_scale_A_blockwise, d_sum_A_blockwise,
        d_partials, Ns, num_projections, M, K, codebook_id, device_id,
        stream, -1, -1);
}


static bool rocmGemv_native_quantised_small_m_batched_mixed_fp32_with_sums_policy_impl(
    const int8_t* d_A_int8,
    const uint8_t* const* d_payloads,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes* d_metas,
    const float* const* d_biases,
    float* const* d_outputs,
    const float* d_scale_A_blockwise,
    const int32_t* d_sum_A_blockwise,
    float* const* d_partials,
    const int* Ns,
    const uint8_t* codebook_ids,
    int num_projections,
    int M, int K,
    int device_id,
    void* stream,
    int policy_kb,
    int policy_target_waves,
    const llaminar2::DeviceRowRange *row_range = nullptr)
{
    hipError_t device_err = static_cast<hipError_t>(llaminar2::HipDeviceGuard::setDevice(device_id));
    if (device_err != hipSuccess)
    {
        fprintf(stderr,
                "[rocmGemv_native_quantised_small_m_batched_mixed_fp32] hipSetDevice(%d) failed: %s\n",
                device_id, hipGetErrorString(device_err));
        return false;
    }

    if (M <= 0 || (M == 1 && (!row_range || !row_range->countOwner())) ||
        (row_range && row_range->physicalRows() != M))
    {
        fprintf(stderr, "[rocmGemv_native_quantised_small_m_batched_mixed_fp32] M requires positive rows and an explicit count owner at M1 (M=%d K=%d projections=%d)\n",
                M, K, num_projections);
        return false;
    }
    if (K <= 0 || (K % 32) != 0)
    {
        fprintf(stderr, "[rocmGemv_native_quantised_small_m_batched_mixed_fp32] K must be positive and multiple of 32 (M=%d K=%d projections=%d)\n",
                M, K, num_projections);
        return false;
    }
    if (num_projections <= 0 || num_projections > NATIVE_QUANTISED_SMALL_M_MAX_BATCH)
    {
        fprintf(stderr, "[rocmGemv_native_quantised_small_m_batched_mixed_fp32] invalid projection count=%d (max=%d)\n",
                num_projections, NATIVE_QUANTISED_SMALL_M_MAX_BATCH);
        return false;
    }
    if (!d_A_int8 || !d_payloads || !d_metas || !d_outputs ||
        !d_scale_A_blockwise || !d_sum_A_blockwise || !d_partials || !Ns || !codebook_ids)
    {
        fprintf(stderr, "[rocmGemv_native_quantised_small_m_batched_mixed_fp32] missing required pointer (M=%d K=%d projections=%d)\n",
                M, K, num_projections);
        return false;
    }
    for (int p = 0; p < num_projections; ++p)
    {
        const uint8_t codebook = codebook_ids[p];
        if (!nativeQuantisedCodebookSupported(codebook))
        {
            fprintf(stderr, "[rocmGemv_native_quantised_small_m_batched_mixed_fp32] unsupported projection %d codebook_id=%u (M=%d K=%d projections=%d)\n",
                    p, static_cast<unsigned>(codebook), M, K, num_projections);
            return false;
        }
        if (Ns[p] <= 0 || !d_payloads[p] || !d_metas[p].primary || !d_outputs[p] || !d_partials[p])
        {
            fprintf(stderr, "[rocmGemv_native_quantised_small_m_batched_mixed_fp32] invalid projection %d (N=%d payload=%p scales=%p output=%p partial=%p codebook=%u)\n",
                    p, Ns[p], static_cast<const void*>(d_payloads[p]),
                    static_cast<const void*>(d_metas[p].primary),
                    static_cast<const void*>(d_outputs[p]),
                    static_cast<const void*>(d_partials[p]),
                    static_cast<unsigned>(codebook));
            return false;
        }
        if (!::llaminar2::rocm_native_metadata::metadataPlanesComplete(codebook, d_metas[p],
                nativeQuantisedCodebookRequiresAux(codebook), nativeQuantisedCodebookRequiresEmins(codebook)))
        {
            fprintf(stderr, "[rocmGemv_native_quantised_small_m_batched_mixed_fp32] projection %d codebook_id=%u requires complete admitted metadata planes (M=%d N=%d K=%d)\n",
                    p, static_cast<unsigned>(codebook), M, Ns[p], K);
            return false;
        }
    }

    return rocmLaunch_native_quantised_small_m_batched_mixed_fp32(
        d_A_int8, d_payloads, d_metas,
        d_biases, d_outputs, d_scale_A_blockwise, d_sum_A_blockwise,
        d_partials, Ns, codebook_ids, num_projections, M, K, device_id,
        stream, policy_kb, policy_target_waves, row_range);
}

bool rocmGemv_native_quantised_small_m_batched_mixed_fp32_with_sums_policy(
    const int8_t* d_A_int8,
    const uint8_t* const* d_payloads,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes* d_metas,
    const float* const* d_biases,
    float* const* d_outputs,
    const float* d_scale_A_blockwise,
    const int32_t* d_sum_A_blockwise,
    float* const* d_partials,
    const int* Ns,
    const uint8_t* codebook_ids,
    int num_projections,
    int M, int K,
    int device_id,
    void* stream,
    int policy_kb,
    int policy_target_waves,
    const llaminar2::DeviceRowRange *row_range)
{
    return rocmGemv_native_quantised_small_m_batched_mixed_fp32_with_sums_policy_impl(
        d_A_int8, d_payloads, d_metas,
        d_biases, d_outputs, d_scale_A_blockwise, d_sum_A_blockwise,
        d_partials, Ns, codebook_ids, num_projections, M, K, device_id,
        stream, policy_kb, policy_target_waves, row_range);
}

bool rocmGemv_native_quantised_small_m_batched_mixed_fp32_with_sums(
    const int8_t* d_A_int8,
    const uint8_t* const* d_payloads,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes* d_metas,
    const float* const* d_biases,
    float* const* d_outputs,
    const float* d_scale_A_blockwise,
    const int32_t* d_sum_A_blockwise,
    float* const* d_partials,
    const int* Ns,
    const uint8_t* codebook_ids,
    int num_projections,
    int M, int K,
    int device_id,
    void* stream)
{
    return rocmGemv_native_quantised_small_m_batched_mixed_fp32_with_sums_policy_impl(
        d_A_int8, d_payloads, d_metas,
        d_biases, d_outputs, d_scale_A_blockwise, d_sum_A_blockwise,
        d_partials, Ns, codebook_ids, num_projections, M, K, device_id,
        stream, -1, -1);
}

} // extern "C"
