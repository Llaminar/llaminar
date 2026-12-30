/**
 * @file CUDADeepSeekV4PrefillDecodedKVCopies.inc
 * @brief Participant-local cooperative writer and tile copies for the exact decoded operand image.
 * Included in cuda_detail after the original sparse operand encoder.
 */

/** @brief Native argument type for the resident counted-TP prefill program only. */
struct CountedPredecodedSparseArgs : SparseAttentionArgs
{
    std::uint16_t *decoded;
    PrefillDecodedKVLayout layout;
    unsigned residentGrid;
};
static_assert(std::is_trivially_copyable_v<CountedPredecodedSparseArgs>);

/** @brief One warp is the sole writer for each live record; every published word is an original operand. */
__device__ __forceinline__ void decodeSparseOperands(const CountedPredecodedSparseArgs &a, int start,
    PrefillDecodedKVWork work)
{
    const unsigned rank = blockIdx.x * kWarps + threadIdx.x / 32u;
    const unsigned lane = threadIdx.x % 32u;
    const unsigned stride = a.layout.rowWords();
    const int dim = a.format.headDim, nope = a.format.nopeDim();
    const std::size_t entryBytes = a.format.entryBytes();
    const auto firstRaw = start - static_cast<int>(work.carry);
    for (unsigned record = rank; record < work.total(); record += gridDim.x * kWarps)
    {
        std::uint16_t *const dst = a.decoded + std::size_t(record) * stride;
        if (record >= work.rawBase() + work.carry)
        {
            const auto *const source = a.chunkKV + std::size_t(record - work.rawBase() - work.carry) * dim;
            for (unsigned d = 2u * lane; d < stride; d += 64u)
            {
                std::uint32_t pair = 0;
                if (d < static_cast<unsigned>(dim))
                    pair = std::uint32_t(exactKeyBF16(source[d], true)) |
                        (std::uint32_t(exactKeyBF16(source[d + 1], true)) << 16);
                reinterpret_cast<std::uint32_t *>(dst)[d / 2] = pair;
            }
        }
        else
        {
            const auto *const source = record < work.compressed ? a.paged.entry(a.pool, record, entryBytes) :
                a.rawRing + (a.paged.skip(a.window) + std::size_t((firstRaw + static_cast<int>(record - work.rawBase())) % a.window)) * entryBytes;
            for (unsigned d = 2u * lane; d < stride; d += 64u)
            {
                std::uint32_t pair = 0;
                if (d < static_cast<unsigned>(nope))
                {
                    const float scale = qat::exp2i(static_cast<int>(source[a.format.scaleOffset() + d / kFP8BlockSize]) - 127);
                    // Preserve the literal non-FTZ multiply and high word,
                    // including test images outside the producer's scale domain.
                    pair = std::uint32_t(prefillDecodedKVE4M3Operand(source[d], scale)) |
                        (std::uint32_t(prefillDecodedKVE4M3Operand(source[d + 1], scale)) << 16);
                }
                else if (d < static_cast<unsigned>(dim))
                {
                    const unsigned offset = nope + 2u * (d - nope);
                    // RoPE is already BF16; copy both halves literally rather than converting.
                    pair = std::uint32_t(source[offset]) | (std::uint32_t(source[offset + 1]) << 8) |
                        (std::uint32_t(source[offset + 2]) << 16) | (std::uint32_t(source[offset + 3]) << 24);
                }
                reinterpret_cast<std::uint32_t *>(dst)[d / 2] = pair;
            }
        }
    }
}

/// Two in-flight copies plus the tile retained across QK, softmax, and PV.
inline constexpr unsigned kDecodedSparseTileBanks = 3;

/** @brief Round only the CTA operand width to a full warp-owned slice. */
__host__ __device__ constexpr unsigned decodedSparseTileOperandBytes(unsigned dim)
{
    return ((dim + kAttentionSliceDims - 1u) / kAttentionSliceDims) * kAttentionSliceDims * 2u;
}

/** @brief A 16-byte row skew rotates eight consecutive ldmatrix rows over all bank groups. */
__host__ __device__ constexpr unsigned decodedSparseTileStrideBytes(unsigned dim)
{
    return decodedSparseTileOperandBytes(dim) + 16u;
}

/** @brief Cold launch quote for CTA tiles only; the physical operand image is unchanged. */
constexpr unsigned decodedSparseTilesSharedBytes(unsigned dim)
{
    return kDecodedSparseTileBanks * kAttentionKeyTile * decodedSparseTileStrideBytes(dim);
}

/** @brief Gather one K16 tile in original raw/selected order, zero-filling inactive operands.
 *
 * QK and PV both consume this tile. The padding within the final active warp
 * slice and masked key rows must be positive BF16 zero even on dirty reuse.
 * Skip completely absent tiles, keeping only the empty group for wait-group
 * ordering. The stride skew itself is unreachable by either consumer.
 */
__device__ __forceinline__ void stageDecodedSparseTile(const std::uint8_t *compressed, const std::uint8_t *raw,
    const std::int32_t *selected, std::uint8_t *bank, unsigned sourceBytes, unsigned operandBytes,
    unsigned tileStride, int tile, int rawCount, int total, int visible)
{
    constexpr int kRecordLanes = kThreads / kAttentionKeyTile;
    if (tile < total)
    {
        const int key = static_cast<int>(threadIdx.x) / kRecordLanes;
        const std::uint8_t *source = nullptr;
        if (key < total - tile)
        {
            const int index = tile + key;
            if (index < rawCount) source = raw + std::size_t(index) * sourceBytes;
            else
            {
                const int position = index - rawCount;
                const int id = selected ? selected[position] : position;
                if (id >= visible) invalidDeviceState();
                if (id >= 0) source = compressed + std::size_t(id) * sourceBytes;
            }
        }
        const auto dst = static_cast<unsigned>(__cvta_generic_to_shared(bank + key * tileStride));
        if (sourceBytes == 1024u && operandBytes == 1024u && source)
        {
            // Valid decoded K512: every operand byte has a source. The 16 B
            // bank skew is outside the payload and neither path writes it.
            const unsigned laneOffset = 16u * (threadIdx.x % kRecordLanes);
#pragma unroll
            for (unsigned step = 0; step < 4; ++step)
            {
                const unsigned offset = laneOffset + 256u * step;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;"
                    :: "r"(dst + offset), "l"(source + offset) : "memory");
            }
        }
        else
        {
            for (unsigned offset = 16u * (threadIdx.x % kRecordLanes); offset < operandBytes; offset += 16u * kRecordLanes)
            {
                const bool copy = source && offset < sourceBytes;
                const auto *const from = copy ? source + offset : compressed;
                const unsigned bytes = copy ? 16u : 0u;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                    :: "r"(dst + offset), "l"(from), "r"(bytes) : "memory");
            }
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
