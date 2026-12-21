/** @file DeepSeekV4IndexerIMMADevice.inc
 * @brief Shared signed K32 primitives for decode and both counted score owners.
 * Included inside the backend device namespace; no launch or storage ownership.
 */
inline constexpr int kIndexerQueryPad = 16; ///< Bytes past headDim per staged query head.

/**
 * @brief Tensor-core D += A * B for one m16n8k32 signed int8 tile with int32 accumulation.
 * @details CUDA-only (sm_80+) PTX. Fragment ownership (g = lane / 4,
 * t = lane % 4): A rows g and g + 8, bytes 4t..4t + 3 (+ 16); B column g,
 * rows 4t..4t + 3 (+ 16); C rows g and g + 8, columns 2t and 2t + 1.
 */
__device__ inline void mmaS8(int (&c)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1)
{
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

/**
 * @brief Four packed E2M1 nibbles (element j in bits 4j..4j + 3) as int8 qat::e2m1Twice values.
 * @details A byte permutation looks up the magnitudes {0, 1, 2, 3, 4, 6, 8, 12};
 * a second one spreads the sign bits into byte masks and (m ^ s) - s negates.
 */
__device__ inline std::uint32_t e2m1TwiceX4(std::uint32_t nibbles)
{
    const std::uint32_t magnitude = __byte_perm(0x03020100u, 0x0C080604u, nibbles & 0x7777u);
    const std::uint32_t sign = __byte_perm(0x0000FF00u, 0u, (nibbles >> 3) & 0x1111u);
    return __vsub4(magnitude ^ sign, sign);
}
