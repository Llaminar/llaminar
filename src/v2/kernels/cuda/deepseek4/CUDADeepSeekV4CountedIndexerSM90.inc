/** @file CUDADeepSeekV4CountedIndexerSM90.inc
 * @brief Fixed shared layout for the admitted Hopper 64-head, 128-dimension scorer.
 * Included only by the counted scorer. Its row/key ownership and FP32 publication
 * are unchanged; fixed pitches retain the independent K32 fragment schedule.
 */
namespace sm90_fixed
{
inline constexpr unsigned kThreads = kMaxThreads;
inline constexpr unsigned kWarps = kThreads / 32u;
inline constexpr unsigned kKeysPerTile = kWarps * kKeysPerWarp;

inline constexpr unsigned kQueryRowWords = (64 * (128 + 16) + 16) / 4;    // 2,308
inline constexpr unsigned kQueryBankBytes = kRows * kQueryRowWords * 4;   // 147,712
inline constexpr unsigned kBasisRowWords = 64 * 4 + 4;                    // 260
inline constexpr unsigned kBasisBankBytes = kRows * kBasisRowWords * 4;   // 16,640
inline constexpr unsigned kKeyWords = (128 + 16) / 4;                     // 36
inline constexpr unsigned kKeyBankBytes = kKeysPerTile * kKeyWords * 4;   // 18,432
inline constexpr unsigned kKeyScaleBytes = kKeysPerTile * 4 * 4;          // 2,048
inline constexpr unsigned kWeightRowWords = 64 + 1;                       // 65
inline constexpr unsigned kWeightBytes = kRows * kWeightRowWords * 4;     // 4,160
inline constexpr unsigned kDynamicBytes = kQueryBankBytes + kBasisBankBytes +
    kKeyBankBytes + kKeyScaleBytes + kWeightBytes;                        // 188,992

static_assert(kDynamicBytes == kReleaseTile.sharedBytes(64, PackedIndexerKeyFormat{128}));
static_assert(kQueryRowWords == kReleaseTile.queryRowWords);

/** @brief Stage query rows as exact int8 values plus Binary32 block scales.
 * Layout: row r at qInt + r*2,308 words; head h at h*(128+16) bytes within the
 * row; block blk at blk*32 bytes; value at lane. Basis words at
 * (r*260 + h)*4 + blk. */
__device__ __forceinline__ void stageRows(const IndexerTopKArgs &a, unsigned firstRow, unsigned count,
    std::uint8_t *queryBank)
{
    const unsigned heads = a.heads, dim = a.format.headDim, blocks = a.format.scaleCount();
    const unsigned qStride = dim + original::kIndexerQueryPad;
    const unsigned warp = threadIdx.x / 32u, lane = threadIdx.x % 32u;
    auto *qInt = queryBank;
    auto *qBasis = reinterpret_cast<unsigned *>(queryBank + kQueryBankBytes);
    for (unsigned r = 0; r < count; ++r)
    {
        const auto *query = a.query + std::size_t(firstRow + r) * heads * dim;
        auto *rowBytes = qInt + std::size_t(r) * kQueryRowWords * 4;
        auto *rowBasis = qBasis + std::size_t(r) * kBasisRowWords;
        for (unsigned hb = warp; hb < heads * blocks; hb += kWarps)
        {
            const unsigned h = hb / blocks, blk = hb % blocks;
            const float v = h < heads ? query[std::size_t(h) * dim + blk * 32u + lane] : 0.0f;
            const int maxClass = static_cast<int>(__reduce_max_sync(0xffffffffu,
                static_cast<unsigned>(qat::indexerExponentClass(v))));
            const int b = qat::indexerQueryBasis(maxClass);
            int integer = 0;
            if (!qat::indexerQueryInteger(v, b, integer)) original::invalidDeviceState();
            rowBytes[std::size_t(h) * qStride + blk * 32u + lane] = static_cast<std::int8_t>(integer);
            if (lane == 0)
            {
                const int exponent = b - 151;
                rowBasis[h * blocks + blk] = exponent >= -126
                    ? static_cast<unsigned>((exponent + 127) << 23) : 1u << (exponent + 149);
            }
        }
    }
}

/** @brief Decode one key-tile of 128 keys into padded 36-word rows + per-block scales. */
__device__ __forceinline__ void stageKeyTile(const IndexerTopKArgs &a, int first, int live,
    std::uint32_t *codes, float *scales)
{
    const unsigned words = a.format.headDim / sizeof(std::uint32_t);
    const unsigned blocks = a.format.scaleCount();
    const unsigned entryBytes = a.format.entryBytes();
    for (unsigned i = threadIdx.x; i < unsigned(live) * words; i += kThreads)
    {
        const auto *packed = a.pool + std::size_t(first + i / words) * entryBytes;
        codes[(i / words) * kKeyWords + (i % words)] =
            original::e2m1TwiceX4(*reinterpret_cast<const std::uint16_t *>(packed + 2u * (i % words)));
    }
    for (unsigned i = threadIdx.x; i < unsigned(live) * blocks; i += kThreads)
    {
        const auto *packed = a.pool + std::size_t(first + i / blocks) * entryBytes;
        scales[(i / blocks) * blocks + (i % blocks)] = qat::exp2i(static_cast<int>(packed[a.format.scaleOffset() + i % blocks]) - 127);
    }
}

/** @brief A disjoint interval of the original 16-row × 128-key tiles. */
__device__ __forceinline__ void scoreRows(const IndexerTopKArgs &a, unsigned chunkStart, ScoreRows owners, unsigned scorePitch,
    unsigned keyTileBegin, unsigned keyTileEnd, std::uint8_t *shared)
{
    const unsigned heads = a.heads, blocks = a.format.scaleCount();
    const unsigned qStride = a.format.headDim + original::kIndexerQueryPad;
    const unsigned warp = threadIdx.x / 32u, lane = threadIdx.x % 32u;
    const unsigned g = lane / 4u, t = lane % 4u;
    const unsigned firstRow = owners.queryBase, passRow = owners.scoreBase, count = owners.count;

    auto *queryBank = shared;
    auto *basis = reinterpret_cast<unsigned *>(queryBank + kQueryBankBytes);
    auto *keys = reinterpret_cast<std::uint32_t *>(basis + kBasisBankBytes / 4);
    auto *keyScales = reinterpret_cast<float *>(keys + kKeyBankBytes / 4);
    auto *weights = reinterpret_cast<float *>(keyScales + kKeyScaleBytes / 4);

    stageRows(a, firstRow, count, queryBank);
    {
        // Pre-scale head weights exactly as indexerAccumulate does (mulRn(w, ws)) once.
        const float ws = a.weightScale;
        for (unsigned i = threadIdx.x; i < count * 64u; i += kThreads)
            weights[(i / 64u) * kWeightRowWords + (i % 64u)] =
                qat::mulRn(a.weights[std::size_t(firstRow + i / 64u) * heads + i % 64u], ws);
    }
    // The full tile's MMA reads both row halves without input predicates.
    // Initialize only inactive scratch rows; they never publish score words.
    if (count < kRows)
    {
        auto *queryWords = reinterpret_cast<std::uint32_t *>(queryBank);
        for (unsigned i = count * kQueryRowWords + threadIdx.x; i < kRows * kQueryRowWords; i += kThreads)
            queryWords[i] = 0u;
        for (unsigned i = count * kBasisRowWords + threadIdx.x; i < kRows * kBasisRowWords; i += kThreads)
            basis[i] = 0u;
        for (unsigned i = count * kWeightRowWords + threadIdx.x; i < kRows * kWeightRowWords; i += kThreads)
            weights[i] = 0.f;
    }
    __syncthreads();

    const int lastVisible = min(visibleKeys(a, chunkStart + firstRow + count - 1u),
        static_cast<int>(keyTileEnd * kKeysPerTile));
    const unsigned warpFirst = warp * kKeysPerWarp;
    // Preserve the original tile composition, including the final key mask.
    for (int first = static_cast<int>(keyTileBegin * kKeysPerTile); first < lastVisible;)
    {
        const int live = min(int(kKeysPerTile), lastVisible - first);
        stageKeyTile(a, first, live, keys, keyScales);
        __syncthreads();

        // Hoist B fragments (4 blocks x 2 u32) and key scales (4 x 2 f32):
        // both are independent of the head, so the head loop reloads nothing.
        std::uint32_t b[4][2];
        float ks[4][2];
        const unsigned c0 = warpFirst + g;
        for (unsigned blk = 0; blk < 4u; ++blk)
        {
            b[blk][0] = c0 < unsigned(live) ? keys[c0 * kKeyWords + blk * 8u + t] : 0u;
            b[blk][1] = c0 < unsigned(live) ? keys[c0 * kKeyWords + blk * 8u + t + 4u] : 0u;
            ks[blk][0] = warpFirst + 2u * t < unsigned(live) ? keyScales[(warpFirst + 2u * t) * 4u + blk] : 0.0f;
            ks[blk][1] = warpFirst + 2u * t + 1u < unsigned(live) ? keyScales[(warpFirst + 2u * t + 1u) * 4u + blk] : 0.0f;
        }

        const int absoluteFirst = first + static_cast<int>(warpFirst);
        const int key2t = absoluteFirst + static_cast<int>(2u * t);
        const int key2t1 = key2t + 1;
        const int rowA = static_cast<int>(passRow) + static_cast<int>(g);
        // Pair publish masks: key < visible(absolute row position); g/g+8 are
        // rows within this tile (0..15), so the row-exists test is vs `count`
        // (the tile only, not the pass).
        bool pub[4];
        pub[0] = g < count && key2t < visibleKeys(a, chunkStart + firstRow + g);
        pub[1] = g < count && key2t1 < visibleKeys(a, chunkStart + firstRow + g);
        pub[2] = g + 8u < count && key2t < visibleKeys(a, chunkStart + firstRow + g + 8u);
        pub[3] = g + 8u < count && key2t1 < visibleKeys(a, chunkStart + firstRow + g + 8u);
        float score[4]{};
        const std::size_t rowOffG = std::size_t(g) * kQueryRowWords * 4;
        const std::size_t rowOffG8 = std::size_t(g + 8u) * kQueryRowWords * 4;

        for (unsigned h = 0; h < heads; ++h)
        {
            // A fragment: M rows g and g+8 of the query-row tile at head h;
            // the two K-halves are +16 bytes, i.e. word offsets off/off + 4.
            float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
            const auto *qLo = reinterpret_cast<const std::uint32_t *>(
                queryBank + rowOffG + std::size_t(h) * qStride);
            const auto *qHi = reinterpret_cast<const std::uint32_t *>(
                queryBank + rowOffG8 + std::size_t(h) * qStride);
            for (unsigned blk = 0; blk < 4u; ++blk)
            {
                const unsigned off = blk * 8u + t;
                const std::uint32_t af[4]{qLo[off], qHi[off], qLo[off + 4u], qHi[off + 4u]};
                int c[4]{};
                original::mmaS8(c, af, b[blk][0], b[blk][1]);
                const float lo = __int_as_float(basis[g * kBasisRowWords + h * blocks + blk]);
                const float hi = __int_as_float(basis[(g + 8u) * kBasisRowWords + h * blocks + blk]);
                dot0 = qat::fmaRn(qat::mulRn(static_cast<float>(c[0]), lo), ks[blk][0], dot0);
                dot1 = qat::fmaRn(qat::mulRn(static_cast<float>(c[1]), lo), ks[blk][1], dot1);
                dot2 = qat::fmaRn(qat::mulRn(static_cast<float>(c[2]), hi), ks[blk][0], dot2);
                dot3 = qat::fmaRn(qat::mulRn(static_cast<float>(c[3]), hi), ks[blk][1], dot3);
            }
            // Ordered head fold, ascending h (same indexerAccumulate order).
            const float wg = weights[g * kWeightRowWords + h];
            const float wh = weights[(g + 8u) * kWeightRowWords + h];
            if (pub[0]) score[0] = qat::indexerAccumulate(score[0], dot0, wg, 1.0f);
            if (pub[1]) score[1] = qat::indexerAccumulate(score[1], dot1, wg, 1.0f);
            if (pub[2]) score[2] = qat::indexerAccumulate(score[2], dot2, wh, 1.0f);
            if (pub[3]) score[3] = qat::indexerAccumulate(score[3], dot3, wh, 1.0f);
        }
        // Publish four per-lane pairs; no cross-lane transpose was required.
        if (pub[0]) a.scores[std::size_t(rowA) * scorePitch + key2t] = score[0];
        if (pub[1]) a.scores[std::size_t(rowA) * scorePitch + key2t1] = score[1];
        if (pub[2]) a.scores[std::size_t(rowA + 8) * scorePitch + key2t] = score[2];
        if (pub[3]) a.scores[std::size_t(rowA + 8) * scorePitch + key2t1] = score[3];
        __syncthreads(); // All readers done before the key tile is recycled.
        first += kKeysPerTile;
    }
}
} // namespace sm90_fixed
