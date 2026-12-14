// Included inside the CUDA or HIP device namespace.
inline constexpr int kProjectionRowTile = 16;        ///< Token rows sharing one weight read.
inline constexpr int kProjectionOutputsPerWarp = 4;  ///< Outputs one warp accumulates.
inline constexpr int kProjectionColumns = 256;       ///< Input columns staged per pass (multiple of 32).
inline constexpr int kProjectionOutputsPerCTA = kWarps * kProjectionOutputsPerWarp;

/**
 * @brief Execute an original grouped low-rank (output, row) tile without deriving ownership from the grid.
 * @param a Original native weight density and row-major input/output operands.
 * @param outputTile One live output tile across the disjoint output groups.
 * @param r0 First live row of this tile.
 * @tparam RowTile Rows sharing the same weight tile. One-row retained decode
 *         does not allocate or carry a 16-row accumulator bank.
 * @param rows Exact count of live rows in this tile, in [1, RowTile].
 * @param x CTA-owned input tile scratch; the caller must join any previous users.
 * @details Each weight element is read once per kProjectionRowTile rows
 * instead of once per row; the group's input rows are staged in shared memory
 * kProjectionColumns at a time. Every (row, output) keeps the single-row
 * arithmetic exactly: lane l accumulates columns l, l + 32, ... in ascending
 * order with the same multiply and fused multiply-add per element (Q8_0:
 * fmaf(d, float(q) * x, acc); BF16/FP32: fmaf(w, x, acc)), then warpSum folds
 * the 32 lane partials with the same XOR tree. Outputs are therefore
 * bit-identical for any row tiling, and decode (one live row) reads each
 * weight once as before.
 */
template <int RowTile>
__device__ __forceinline__ void executeGroupedProjectionTile(const GroupedProjectionArgs &a, int outputTile,
    int r0, int rows, float (&x)[RowTile][kProjectionColumns])
{
    const int tiles = (a.rank + kProjectionOutputsPerCTA - 1) / kProjectionOutputsPerCTA;
    const int g = outputTile / tiles;
    const int firstOutput = (outputTile % tiles) * kProjectionOutputsPerCTA;
    const int warp = static_cast<int>(threadIdx.x) / 32;
    const int lane = static_cast<int>(threadIdx.x) % 32;
    const int outputs = a.groups * a.rank;
    float acc[kProjectionOutputsPerWarp][RowTile];
#pragma unroll
    for (int j = 0; j < kProjectionOutputsPerWarp; ++j)
#pragma unroll
        for (int t = 0; t < RowTile; ++t) acc[j][t] = 0.0f;
    for (int k0 = 0; k0 < a.groupWidth; k0 += kProjectionColumns)
    {
        const int width = min(kProjectionColumns, a.groupWidth - k0);
        __syncthreads();
        for (int i = static_cast<int>(threadIdx.x); i < RowTile * kProjectionColumns;
             i += static_cast<int>(kThreads))
        {
            const int t = i / kProjectionColumns, c = i % kProjectionColumns;
            x[t][c] = t < rows && c < width
                          ? a.input[(static_cast<std::size_t>(r0 + t) * a.groups + g) * a.groupWidth + k0 + c]
                          : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < kProjectionOutputsPerWarp; ++j)
        {
            const int o = firstOutput + warp * kProjectionOutputsPerWarp + j;
            if (o >= a.rank) break;
            const std::size_t out = static_cast<std::size_t>(g) * a.rank + o;
            for (int c0 = 0; c0 < width; c0 += 32)
            {
                const int c = k0 + c0 + lane;
                if (a.format == WeightFormat::Q8_0)
                {
                    const std::uint8_t *b = static_cast<const std::uint8_t *>(a.weight) +
                                            (out * (a.groupWidth / 32) + (k0 + c0) / 32) * math::kQ8BlockBytes;
                    const float d = math::halfToFloat(static_cast<std::uint16_t>(b[0] | (b[1] << 8)));
                    const float q = static_cast<float>(static_cast<std::int8_t>(b[2 + lane]));
#pragma unroll
                    for (int t = 0; t < RowTile; ++t)
                        if (t < rows) acc[j][t] = fmaf(d, q * x[t][c0 + lane], acc[j][t]);
                }
                else if (c < a.groupWidth)
                {
                    const float w = a.format == WeightFormat::BF16
                        ? math::bf16ToFloat(static_cast<const std::uint16_t *>(a.weight)[out * a.groupWidth + c])
                        : static_cast<const float *>(a.weight)[out * a.groupWidth + c];
#pragma unroll
                    for (int t = 0; t < RowTile; ++t)
                        if (t < rows) acc[j][t] = fmaf(w, x[t][c0 + lane], acc[j][t]);
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < kProjectionOutputsPerWarp; ++j)
    {
        const int o = firstOutput + warp * kProjectionOutputsPerWarp + j;
#pragma unroll
        for (int t = 0; t < RowTile; ++t)
        {
            const float sum = warpSum(acc[j][t]);
            if (lane == 0 && o < a.rank && t < rows)
                a.output[static_cast<std::size_t>(r0 + t) * outputs + static_cast<std::size_t>(g) * a.rank + o] = sum;
        }
    }
}
