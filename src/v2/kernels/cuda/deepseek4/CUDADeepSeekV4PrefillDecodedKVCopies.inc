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
            const auto *const source = record < work.compressed ? a.pool + std::size_t(record) * entryBytes :
                a.rawRing + std::size_t((firstRaw + static_cast<int>(record - work.rawBase())) % a.window) * entryBytes;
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

/** @brief D3's two async banks with exact operand rows; masked slots issue no copy. */
__device__ __forceinline__ void stageDecodedSparseRecords(const std::uint8_t *compressed, const std::uint8_t *raw,
    const std::int32_t *selected, std::uint8_t *bank, unsigned rowBytes, int tile, int rawCount, int total, int visible)
{
    constexpr int kRecordLanes = kThreads / kAttentionKeyTile;
    const int key = static_cast<int>(threadIdx.x) / kRecordLanes;
    if (key < total - tile)
    {
        const int index = tile + key;
        const std::uint8_t *source;
        if (index < rawCount) source = raw + std::size_t(index) * rowBytes;
        else
        {
            const int position = index - rawCount;
            const int id = selected ? selected[position] : position;
            if (id >= visible) invalidDeviceState();
            source = id >= 0 ? compressed + std::size_t(id) * rowBytes : nullptr;
        }
        if (source)
        {
            const auto dst = static_cast<unsigned>(__cvta_generic_to_shared(bank + key * rowBytes));
            for (unsigned offset = 16u * (threadIdx.x % kRecordLanes); offset < rowBytes; offset += 16u * kRecordLanes)
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(dst + offset), "l"(source + offset) : "memory");
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
