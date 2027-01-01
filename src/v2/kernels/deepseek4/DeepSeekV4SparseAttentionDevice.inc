/** @file DeepSeekV4SparseAttentionDevice.inc
 * Device-only implementation, included inside the backend primitive namespace.
 * Launch wrappers stay in their original CUDA/HIP owners.
 */
// --------------------------------------------------------------------------- sparse attention
inline constexpr int kAttentionHeadTile = kDeepSeekV4SparseAttentionHeadTile;    ///< Query heads per CTA (MMA M).
inline constexpr int kAttentionKeyTile = 16;                                    ///< Keys per online-softmax step.
inline constexpr int kAttentionSliceDims = kMaxHeadDim / static_cast<int>(kWarps); ///< Head dims owned by one warp.
inline constexpr int kAttentionKeyStride = kAttentionSliceDims + 8;             ///< BF16 row stride (conflict-free B loads).
inline constexpr int kAttentionScoreStride = kAttentionKeyTile + 8;             ///< FP32 row stride of the score tiles.
inline constexpr int kAttentionSplitTerms = 3;                                  ///< BF16 terms of an exact FP32 split.
inline constexpr int kHopperCountedSparseMinBlocksPerSM = 2;                    ///< Host-visible quote of the real sm_90 counted image.
static_assert(kAttentionHeadTile * kAttentionKeyTile == static_cast<int>(kThreads),
              "the softmax step assigns one (head, key) score to every thread");
static_assert(kAttentionSliceDims % 16 == 0, "a warp slice is whole m16n8k16 reduction steps");
static_assert(kAttentionKeyStride * sizeof(std::uint16_t) % 16 == 0, "each shared V row starts at an ldmatrix boundary");

// Hopper's measured two-CTA quote keeps three K16 steps of the low Q term
// in shared storage. Forcing that register cap on sm80/86/89 spills; other
// images use the same arithmetic with compiler-managed Q registers.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
inline constexpr int kCountedSparseMinBlocksPerSM = kHopperCountedSparseMinBlocksPerSM;
#else
inline constexpr int kCountedSparseMinBlocksPerSM = 1;
#endif

/**
 * @brief Tensor-core D += A * B for one m16n8k16 BF16 tile with FP32 accumulation.
 * @details CUDA-only (sm_80+) PTX; a HIP port needs the MFMA equivalent.
 * Fragment ownership (g = lane / 4, t = lane % 4): A rows g and g + 8,
 * columns 2t, 2t + 1 (+ 8); B column g, rows 2t, 2t + 1 (+ 8); C rows g and
 * g + 8, columns 2t and 2t + 1.
 */
__device__ inline void mmaBF16(float (&c)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1)
{
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

/**
 * @brief Split an FP32 pair into kAttentionSplitTerms packed BF16 pairs whose sum is exact.
 * @details hi = RN_bf16(x) and x - hi is exact (Sterbenz); a binary32
 * significand has 24 bits and each round-to-nearest BF16 term absorbs at
 * least 8 of them, so three terms reproduce x exactly (barring underflow of
 * the last term). Products of a term with an exactly representable BF16
 * operand are exact in the tensor core, so a three-term product keeps FP32
 * accuracy. The integer encoder and explicit .rn subtraction keep the split
 * independent of the TU's FTZ policy. Element 0 occupies the low half.
 */
__device__ inline void splitBF16(float x0, float x1, std::uint32_t (&terms)[kAttentionSplitTerms])
{
#pragma unroll
    for (int k = 0; k < kAttentionSplitTerms; ++k)
    {
        const std::uint16_t h0 = qat::encodeBF16(x0), h1 = qat::encodeBF16(x1);
        terms[k] = static_cast<std::uint32_t>(h0) | (static_cast<std::uint32_t>(h1) << 16);
        x0 = qat::subRn(x0, qat::decodeBF16(h0));
        x1 = qat::subRn(x1, qat::decodeBF16(h1));
    }
}

/**
 * @brief Exact BF16 payload of one QAT kv channel.
 * @details Packed records decode exactly into BF16: FP8 E4M3 times a normal
 * power-of-two scale has at most 4 significant bits and BF16 rope channels
 * are stored as such. Chunk kv is the same QAT value in FP32 (headNormRope
 * FP8NopeBF16Rope), so its low 16 bits are zero; any other value violates
 * the SparseAttentionArgs::chunkKV contract and traps rather than being
 * silently rounded.
 */
__device__ inline std::uint16_t exactKeyBF16(float value, bool chunk)
{
    const std::uint32_t bits = __float_as_uint(value);
    if (chunk && (bits & 0xFFFFu) != 0u) invalidDeviceState();
    return static_cast<std::uint16_t>(bits >> 16);
}

/** @brief Exact compact image of two 16-key tiles; only packed keys use the async banks. */
__host__ __device__ constexpr unsigned countedSparsePackedBytes(PackedKVEntryFormat format)
{
    return 2u * kAttentionKeyTile * static_cast<unsigned>(format.entryBytes());
}

/** @brief Issue only this tile's live packed records into its original key slots.
 * @details Each 16-lane cohort owns one record, with word-aligned copies so that
 * INT32 arena views at odd word offsets need no stricter admission rule. The
 * original FP32 chunk values do not enter this bank. Even an empty group is
 * committed, keeping the copy-to-consumer distance identical for all threads.
 */
__device__ __forceinline__ void stageCountedSparseRecords(const SparseAttentionArgs &a, std::uint8_t *bank,
    int r, int tile, int rawFirst, int rawCount, int start, int total, int entryBytes)
{
    constexpr int kRecordLanes = kThreads / kAttentionKeyTile;
    const int key = static_cast<int>(threadIdx.x) / kRecordLanes;
    if (key < total - tile)
    {
        const int index = tile + key;
        const std::uint8_t *source = nullptr;
        if (index < rawCount)
        {
            const int pos = rawFirst + index;
            if (pos < start) source = a.rawRing + (a.paged.skip(a.window) + static_cast<std::size_t>(pos % a.window)) * entryBytes;
        }
        else
        {
            int record = index - rawCount;
            if (a.access == CompressedAccess::Selected) record = a.selected[static_cast<std::size_t>(r) * a.topK + record];
            if (record >= 0) source = a.paged.entryValidated(a.pool, static_cast<std::uint32_t>(record), entryBytes);
        }
        if (source)
        {
            const auto dst = static_cast<unsigned>(__cvta_generic_to_shared(bank + key * entryBytes));
            for (int offset = 4 * (threadIdx.x % kRecordLanes); offset < entryBytes; offset += 4 * kRecordLanes)
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst + offset), "l"(source + offset) : "memory");
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillDecodedKVCopies.inc"

#if defined(LLAMINAR_CUDA_DSV4_DECODED_SPARSE_RN_BF16)
inline constexpr auto kCompiledDecodedSparseQP = DecodedSparseQP::RoundedBF16;
#else
inline constexpr auto kCompiledDecodedSparseQP = DecodedSparseQP::ThreeTerm;
#endif

/** @brief Pack just the RN first term of each Q element, with the original BF16 encoder. */
__device__ inline std::uint32_t roundedSparsePair(float lo, float hi)
{
    return std::uint32_t(qat::encodeBF16(lo)) | (std::uint32_t(qat::encodeBF16(hi)) << 16);
}

/**
 * @brief Compressed sparse MQA on tensor cores: one CTA per logical (row, 16-head group).
 * @details All heads of a row share one MQA key set, so each key record is
 * decoded once per CTA into shared memory (exact BF16) and reused by 16 heads
 * through m16n8k16 BF16 MMAs. Warp w owns head dims
 * [64w, 64w + 64): it computes partial QK^T scores over its slice and later
 * accumulates P V for the same slice (K = V in MLA), so every warp only
 * decodes its own slice of each key.
 *
 * Per 16-key tile: (1) each warp decodes its slice; (2) partial scores
 * S_w = Q_slice K_slice^T with Q held as three exact BF16 terms; (3) every
 * thread owns one (head, key) score, sums the warp partials in ascending warp
 * order, and the 16 threads of a head update its online softmax (fixed XOR
 * trees); (4) each warp rescales its output accumulators and adds P V with P
 * as three exact BF16 terms. The softmax is seeded with the sink (m = sink,
 * l = 1), exactly as the CPU bundle.
 *
 * Numerical contract: the CPU tolerance of the previous per-head kernel
 * (products are exact, sums are FP32 tensor-core accumulations). The
 * arithmetic of a (row, head) depends only on its query, key order and key
 * values, never on the chunk's row count or which bank holds a key, so
 * chunked and whole prefills are bit-identical.
 *
 * Launch geometry: rows x ceil(heads / 16) CTAs. NativeLive requires the
 * already-updated native extent exactly; only the standalone adapter accepts
 * an externally padded grid. Each row consumes only its visible key span.
 * Counted prefill publishes P once as three exact BF16 planes and loads V
 * pairs with a warp matrix transpose. The predecoded member retains one
 * skewed CTA tile through both QK and PV while the two upcoming slots fill.
 * These storage choices do not change MMA order, visibility or the online recurrence.
 */
struct SparseFP32Publication
{
    template<class AttentionArgs>
    __device__ __forceinline__ float *head(const AttentionArgs &a, int row, int h, int dim) const
    { return a.output + (static_cast<std::size_t>(row) * a.heads + h) * dim; }
    __device__ __forceinline__ void pair(float *head_output, int d, float2 y) const
    { *reinterpret_cast<float2 *>(head_output + d) = y; }
};

/** @brief Device-linked projections retain arbitrary admitted head and rotary widths. */
enum class JoinedHeadLayout { Fixed512Rotary64, Original };

/** @brief Participant-local sparse recurrence with a typed epilogue owner.
 * CTA-owned async work is retired before return. A caller that reuses the
 * operand bank across CTAs still owns the extra grid rendezvous. */
template<bool NativeLive, class AttentionArgs, class Publication, bool ResidentWindow = false, bool Joined = false,
    bool JoinedPacked = false, bool StagePackedQuery = false,
    JoinedHeadLayout Layout = JoinedHeadLayout::Fixed512Rotary64>
__device__ __forceinline__ void sparseAttentionBody(const AttentionArgs &a, Publication publish)
{
    constexpr bool draftBlock = std::is_same_v<AttentionArgs, DSparkBlockAttentionArgs>;
    constexpr bool predecoded = std::is_same_v<AttentionArgs, CountedPredecodedSparseArgs>;
    constexpr bool JoinedWindow = Joined && ResidentWindow;
    constexpr bool fixedHead = Joined && Layout == JoinedHeadLayout::Fixed512Rotary64;
    static_assert(!JoinedWindow || fixedHead); // The fixed record slab is not a variable-width key bank.
    static_assert(!Joined || ResidentWindow || predecoded);
    static_assert(!predecoded || NativeLive);
    static_assert(!ResidentWindow || (NativeLive && std::is_same_v<AttentionArgs, SparseAttentionArgs>));
    static_assert(!JoinedPacked || (ResidentWindow && !Joined));
    static_assert(!StagePackedQuery || JoinedPacked);
    constexpr bool strided = predecoded || ResidentWindow;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ != 900
    if constexpr (predecoded) { invalidDeviceState(); return; }
#endif
    constexpr bool roundedQP = predecoded && kCompiledDecodedSparseQP == DecodedSparseQP::RoundedBF16;
    constexpr int kAttentionSplitTerms = roundedQP ? 1 : DSV4_BACKEND_NAMESPACE::kAttentionSplitTerms;
    // The decoded single-term operand fits in registers at the unchanged
    // two-CTA quote. Packed prefill/draft keep their original low-term bank.
    constexpr bool countedQTail = NativeLive && kCountedSparseMinBlocksPerSM == 2 && !roundedQP;
    constexpr bool sharedQTail = draftBlock || countedQTail || StagePackedQuery;
    // Avoid keeping launch coordinates live across the ingress and sparse phases.
    const auto launchBlock = [] {
        if constexpr (Joined) return Publication::block();
        else return blockIdx.x;
    };
    const auto launchThread = [] {
        if constexpr (Joined) return Publication::thread();
        else return threadIdx.x;
    };
    const auto launchStride = [] {
        if constexpr (Joined) return Publication::stride();
        else return gridDim.x;
    };
    const int groups = (a.heads + kAttentionHeadTile - 1) / kAttentionHeadTile;
    const int gridRow = static_cast<int>(launchBlock()) / groups;
    const int gridHead = (static_cast<int>(launchBlock()) % groups) * kAttentionHeadTile;
    int live;
    if constexpr (draftBlock)
        live = a.blockRows * (a.requests > 0 ? a.requests : 1);
    else
    {
        live = liveRows(a.extent);
        if constexpr (ResidentWindow)
        {
            if (live <= 0) invalidDeviceState();
            if constexpr (JoinedWindow)
            {
                // The HC plane has work on every resident block. Sparse-only producers
                // beyond the final row return to the caller's cooperative join.
                if (a.access != CompressedAccess::None || a.ratio || a.format.headDim != 512 ||
                    a.format.ropeDim != 64 || a.rope.ropeDim != 64) invalidDeviceState();
                if (launchBlock() >= static_cast<unsigned>(live) * groups) return;
            }
            else if constexpr (JoinedPacked)
            {
                // The portable projection wave can be wider than the sparse
                // wave. Its extra producers rejoin before raw retirement.
                if (launchBlock() >= static_cast<unsigned>(live) * groups) return;
            }
            else if (launchStride() > static_cast<unsigned>(live) * groups) invalidDeviceState();
        }
        else if constexpr (NativeLive && !predecoded)
        {
            if (launchStride() != static_cast<unsigned>(live) * groups || gridRow >= live) invalidDeviceState();
        }
        else if constexpr (!NativeLive)
            if (gridRow >= live) return;
    }
    int publishedRawFirst = 0;
    const std::uint8_t *publishedRaw = nullptr;
    unsigned owner = launchBlock();
    if constexpr (predecoded)
    {
        if (live <= 0 || static_cast<unsigned>(live) > a.layout.chunkCapacity()) invalidDeviceState();
        const int first = contiguousStart(a.positions, live - 1);
        const auto work = prefillDecodedKVWork(first, live, a.ratio, a.window);
        if (work.compressed > a.layout.poolRows() || work.total() > a.layout.totalRows() ||
            launchStride() != (Joined ? a.residentGrid : prefillDecodedKVGrid(work, groups, kWarps, a.residentGrid)))
            invalidDeviceState();
        if constexpr (Joined)
            if ((fixedHead && (a.format.headDim != 512 || a.format.ropeDim != 64 || a.rope.ropeDim != 64)) || !roundedQP ||
                (a.access != CompressedAccess::All && (a.access != CompressedAccess::Selected || (fixedHead && a.topK != 512))) ||
                a.stripeDegree) invalidDeviceState();
        decodeSparseOperands(a, first, work);
        // Every live record has a unique writer, and consumers may read
        // any earlier compressed ID. All resident CTAs publish before gather.
        cooperative_groups::this_grid().sync();
        if (owner >= static_cast<unsigned>(live) * groups) return; // Producer-only CTA.
        publishedRawFirst = first - static_cast<int>(work.carry);
        publishedRaw = reinterpret_cast<const std::uint8_t *>(a.decoded) + std::size_t(work.rawBase()) * a.layout.rowBytes();
    }
    if constexpr (Joined)
        if (a.tailTile)
        {
            owner += prefillTailFirst(static_cast<unsigned>(live), a.tailTile) * static_cast<unsigned>(groups);
            if (owner >= static_cast<unsigned>(live) * groups) return;
        }
    do
    {
    const int r = strided ? static_cast<int>(owner) / groups : gridRow;
    const int h0 = strided ? (static_cast<int>(owner) % groups) * kAttentionHeadTile : gridHead;
    const int dim = fixedHead ? 512 : a.format.headDim;
    const int nope = fixedHead ? 448 : dim - a.rope.ropeDim;
    const int warp = static_cast<int>(launchThread()) / 32;
    const int lane = static_cast<int>(launchThread()) % 32;
    const int g = lane / 4, t = lane % 4;
    int start, localR = r, draftReq = 0;
    if constexpr (draftBlock)
    {
        draftReq = r / a.blockRows;
        localR = r % a.blockRows;
        start = a.positions[draftReq * a.blockRows];
        if (start < 0 || start > INT_MAX - (a.blockRows - 1) || a.positions[r] != start + localR) invalidDeviceState();
    }
    else start = contiguousStart(a.positions, r);
    const int pos = start + localR;
    if constexpr (!draftBlock && !predecoded)
    {
        if (a.access != CompressedAccess::None && a.paged.seat)
        {
            const std::uint32_t compEntries = static_cast<std::uint32_t>((pos + 1) / a.ratio);
            if (compEntries)
            {
                const std::uint32_t lastPage = (compEntries - 1u) >> a.paged.entries.shift;
                const std::uint32_t seatId = *a.paged.seat;
                for (std::uint32_t p = launchThread(); p <= lastPage; p += kThreads)
                    if (p >= a.paged.entries.pages_per_request ||
                        !a.paged.entries.table[std::size_t(seatId) * a.paged.entries.pages_per_request + p].readable())
                        invalidDeviceState();
                __syncthreads();
            }
        }
    }
    const std::size_t entryBytes = static_cast<std::size_t>(a.format.entryBytes());
    const int slice0 = warp * kAttentionSliceDims;
    const bool sliceActive = slice0 < dim; // warp-uniform
    const int activeWarps = (dim + kAttentionSliceDims - 1) / kAttentionSliceDims;

    // Decoded QK and PV read the same gathered record; only packed members
    // need the additional warp-local matrix that decode materializes.
    using KeyRows = std::uint16_t[predecoded ? 1 : kAttentionKeyTile][predecoded ? 1 : kAttentionKeyStride];
    __shared__ __align__(16) KeyRows staticKeys[predecoded || ResidentWindow ? 1 : kWarps];
    auto *keys = staticKeys;
    if constexpr (ResidentWindow)
    {
        // Packed async records and decoded warp rows coexist during sparse.
        // Both retire before the later Wo stage reuses dynamic shared storage.
        extern __shared__ __align__(16) std::uint8_t sparsePackedRecords[];
        const auto keyOffset = (countedSparsePackedBytes(a.format) + 15u) & ~15u;
        keys = reinterpret_cast<KeyRows *>(sparsePackedRecords + keyOffset);
    }
    using Scores = float[kWarps][kAttentionHeadTile][kAttentionScoreStride];
    struct SplitProbabilityTile { std::uint16_t term[kAttentionSplitTerms][kAttentionHeadTile][kAttentionScoreStride]; };
    struct FloatProbabilityTile { float value[kAttentionHeadTile][kAttentionScoreStride]; };
    using Probabilities = std::conditional_t<NativeLive, SplitProbabilityTile, FloatProbabilityTile>;
    struct alignas(16) Softmax
    {
        Scores partial;
        Probabilities probs;
        float rowScale[kAttentionHeadTile];
    };
    // All three split terms are reused across every window key tile. The
    // joined launch borrows the retired ingress slab instead of reserving
    // a persistent static allocation across the projection and HC phases.
    constexpr int steps = kAttentionSliceDims / 16;
    struct alignas(16) WindowBank
    {
        alignas(16) std::uint8_t records[countedSparsePackedBytes(PackedKVEntryFormat{512,64})];
        alignas(16) KeyRows keys[kWarps];
        Softmax softmax;
        std::uint32_t query[steps * kAttentionSplitTerms * 4 * kThreads];
    };
    // The terminal K16 reader keeps the original gather order and FP32
    // recurrence. All three live tile banks, the directory and softmax
    // retire at the grid join before Wo reuses the same shared slab.
    struct alignas(16) DecodedBank
    {
        std::uint8_t records[decodedSparseTilesSharedBytes(512)];
        std::int32_t directory[512];
        Softmax softmax;
    };
    Softmax *state;
    if constexpr (JoinedWindow)
    {
        static_assert(sizeof(WindowBank) <= 110u * 1024u);
        extern __shared__ __align__(16) std::uint8_t sparsePackedRecords[];
        auto *bank = reinterpret_cast<WindowBank *>(sparsePackedRecords);
        keys = bank->keys;
        state = &bank->softmax;
    }
    else if constexpr (Joined && predecoded)
    {
        static_assert(sizeof(DecodedBank) <= 110u * 1024u);
        extern __shared__ __align__(16) std::uint8_t sparsePackedRecords[];
        state = &reinterpret_cast<DecodedBank *>(sparsePackedRecords)->softmax;
    }
    else
    {
        __shared__ Softmax sharedState;
        state = &sharedState;
    }
    auto &[partial, probs, rowScale] = *state;

    // Query A fragments of this warp's slice, split once into exact BF16 terms.
    constexpr int kSteps = kAttentionSliceDims / 16;
    std::uint32_t qf[kSteps][kAttentionSplitTerms][4];
    // The original draft tail and the measured Hopper prefill tail are
    // bank-striped by lane. Each thread reads only what it stored, at its
    // original K-step/term position, so moving Q needs no additional join.
    constexpr int firstTailStep = StagePackedQuery ? 0 : countedQTail ? 1 : kSteps / 2;
    constexpr int firstTailTerm = StagePackedQuery ? 0 : kAttentionSplitTerms - 1;
    const auto tailBase = [](int ks, int k) {
        return (ks - firstTailStep + kSteps * (kAttentionSplitTerms - 1 - k)) * 4;
    };
    std::uint32_t *tail = nullptr;
    if constexpr (JoinedWindow)
    {
        extern __shared__ __align__(16) std::uint8_t sparsePackedRecords[];
        tail = reinterpret_cast<WindowBank *>(sparsePackedRecords)->query;
    }
    else if constexpr (StagePackedQuery)
    {
        // The large shared-memory member keeps all three Q terms directly
        // after the warp key rows. The CTA retires the slab before Wo-A.
        tail = reinterpret_cast<std::uint32_t *>(keys + kWarps);
    }
    else if constexpr (sharedQTail)
    {
        __shared__ std::uint32_t tailFragments[(kSteps - firstTailStep) * 4 * kThreads];
        tail = tailFragments;
    }
#pragma unroll
    for (int ks = 0; ks < kSteps; ++ks)
#pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const int h = h0 + g + 8 * (i & 1);
            const int d = slice0 + ks * 16 + 2 * t + 8 * (i >> 1);
            float x0 = 0.0f, x1 = 0.0f;
            if (h < a.heads && d < dim) // dim is even, so d + 1 < dim as well
            {
                const float *q = a.query + (static_cast<std::size_t>(r) * a.heads + h) * dim + d;
                x0 = q[0];
                x1 = q[1];
            }
            std::uint32_t terms[kAttentionSplitTerms];
            if constexpr (roundedQP) terms[0] = roundedSparsePair(x0, x1);
            else splitBF16(x0, x1, terms);
#pragma unroll
            for (int k = 0; k < kAttentionSplitTerms; ++k)
            {
                if constexpr (JoinedWindow)
                {
                    tail[((ks * kAttentionSplitTerms + k) * 4 + i) * kThreads + launchThread()] = terms[k];
                    continue;
                }
                else if constexpr (sharedQTail)
                    if (k >= firstTailTerm && ks >= firstTailStep)
                    {
                        tail[(tailBase(ks, k) + i) * kThreads + launchThread()] = terms[k];
                        continue;
                    }
                qf[ks][k][i] = terms[k];
            }
        }

    int rawFirst = 0, rawCount, total;
    if constexpr (draftBlock)
    {
        // Every query sees the same physical context followed by all block
        // rows of its request; the query's absolute position only affects RoPE.
        rawCount = min(start, a.window);
        total = rawCount + a.blockRows;
    }
    else
    {
        // Image spans widen the target raw window to the whole span.
        const auto span = imageSpanExtent(a.tokens, live, r, a.imageIds);
        rawFirst = max(0, pos - max(a.window - 1, span.left));
        rawCount = pos + span.right - rawFirst + 1;
        int compCount = 0;
        if (a.access == CompressedAccess::All) compCount = (pos + 1) / a.ratio;
        else if (a.access == CompressedAccess::Selected) compCount = NativeLive ? min(a.topK, (pos + 1) / a.ratio) : a.topK;
        total = rawCount + compCount;
    }

    // Softmax ownership: thread (head i, key j) of the 16 x 16 score tile.
    const int si = static_cast<int>(launchThread()) / kAttentionKeyTile;
    const int sj = static_cast<int>(launchThread()) % kAttentionKeyTile;
    float m = h0 + si < a.heads ? a.sinks[h0 + si] : 0.0f;
    float l = 1.0f;
    float o[kAttentionSliceDims / 8][4];
#pragma unroll
    for (int nt = 0; nt < kAttentionSliceDims / 8; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) o[nt][i] = 0.0f;

    std::uint8_t *packed = nullptr;
    const int stagedRowBytes = predecoded ? static_cast<int>(decodedSparseTileStrideBytes(dim)) : static_cast<int>(entryBytes);
    const auto operandBytes = predecoded ? decodedSparseTileOperandBytes(dim) : 0u;
    const int bankBytes = kAttentionKeyTile * stagedRowBytes;
    unsigned slot = 0u; // Decoded only: tile t reads t mod 3 through the last PV reader.
    const std::uint8_t *rowRaw = nullptr;
    const std::int32_t *rowSelected = nullptr;
    int visibleCompressed = 0;
    if constexpr (predecoded)
    {
        if (rawFirst < publishedRawFirst || rawCount <= 0 || rawFirst + rawCount - 1 >= start + live) invalidDeviceState();
        rowRaw = publishedRaw + std::size_t(rawFirst - publishedRawFirst) * a.layout.rowBytes();
        if (a.access == CompressedAccess::Selected) rowSelected = a.selected + std::size_t(r) * a.topK;
        visibleCompressed = (pos + 1) / a.ratio;
        // Both score validity and the t+2 gather consume the same selected
        // IDs. Stage only live entries of a short list once per query CTA.
        // Larger lists keep the same exact, directly addressed representation.
        if (rowSelected && a.topK <= 512)
        {
            std::int32_t *directory;
            if constexpr (Joined)
            {
                extern __shared__ __align__(16) std::uint8_t sparsePackedRecords[];
                directory = reinterpret_cast<DecodedBank *>(sparsePackedRecords)->directory;
            }
            else
            {
                __shared__ std::int32_t localDirectory[512];
                directory = localDirectory;
            }
            for (int j = launchThread(); j < total - rawCount; j += kThreads)
                directory[j] = rowSelected[j];
            __syncthreads();
            rowSelected = directory;
        }
    }
    if constexpr (NativeLive)
    {
        extern __shared__ __align__(16) std::uint8_t sparsePackedRecords[];
        packed = sparsePackedRecords;
        if constexpr (predecoded)
        {
            const auto *const image = reinterpret_cast<const std::uint8_t *>(a.decoded);
            stageDecodedSparseTile(image, rowRaw, rowSelected, packed, a.layout.rowBytes(), operandBytes,
                stagedRowBytes, 0, rawCount, total, visibleCompressed);
            stageDecodedSparseTile(image, rowRaw, rowSelected, packed + bankBytes, a.layout.rowBytes(), operandBytes,
                stagedRowBytes, kAttentionKeyTile, rawCount, total, visibleCompressed);
        }
        else
        {
            stageCountedSparseRecords(a, packed, r, 0, rawFirst, rawCount, start, total, entryBytes);
            stageCountedSparseRecords(a, packed + bankBytes, r, kAttentionKeyTile, rawFirst, rawCount, start, total, entryBytes);
        }
    }
    for (int k0 = 0; k0 < total; k0 += kAttentionKeyTile)
    {
        auto *current = packed;
        if constexpr (NativeLive)
        {
            // Every copy owner waits for the older of two groups before the
            // CTA publishes the complete tile to its eight slice readers.
            if constexpr (predecoded) current += slot * bankBytes;
            else if (k0 & kAttentionKeyTile) current += bankBytes;
            // In the three-bank ring the previous probability join already
            // published this tile, except at the initial pipeline fill.
            if (!predecoded || k0 == 0)
            {
                asm volatile("cp.async.wait_group 1;" ::: "memory");
                __syncthreads();
            }
        }
        // Key source of tile key (lane % 16): 0 none, 1 chunk FP32, 2 packed record.
        int kind = 0;
        const void *source = nullptr;
        const int kt = k0 + (lane & (kAttentionKeyTile - 1));
        if constexpr (draftBlock)
            kind = kt < total ? 1 : 0; // softmax validity; key addresses are warp-uniform
        else if (kt < rawCount)
        {
            const int p = rawFirst + kt;
            kind = p >= start ? 1 : 2;
            if constexpr (NativeLive)
            {
                if constexpr (!predecoded)
                    if (kind == 1) source = a.chunkKV + static_cast<std::size_t>(p - start) * dim;
            }
            else source = p >= start ? static_cast<const void *>(a.chunkKV + static_cast<std::size_t>(p - start) * dim)
                                     : static_cast<const void *>(a.rawRing + static_cast<std::size_t>(p % a.window) * entryBytes);
        }
        else if (kt < total)
        {
            int block = kt - rawCount;
            if (a.access == CompressedAccess::Selected)
            {
                if constexpr (predecoded) block = rowSelected[block];
                else block = a.selected[static_cast<std::size_t>(r) * a.topK + block];
            }
            if (block >= 0)
            {
                kind = 2;
                if constexpr (!NativeLive) source = a.pool + static_cast<std::size_t>(block) * entryBytes;
            }
        }
        // (1) Decode this warp's slice of the 16 keys; absent keys are zero so
        // P V never multiplies a stale value by a zero probability.
        if constexpr (!predecoded && !NativeLive) __syncwarp();
        if constexpr (!predecoded) if (sliceActive)
        {
            for (int jj = 0; jj < kAttentionKeyTile; ++jj)
            {
                const int d = slice0 + 2 * lane;
                std::uint32_t pair = 0u;
                if constexpr (draftBlock)
                {
                    // A fixed physical-order draft tile has no gather map. Each
                    // warp can address the same key directly, avoiding target's
                    // per-lane source pointers and their shuffle/live ranges.
                    const int index = k0 + jj;
                    if (index < total && d < dim)
                    {
                        const bool pending = index >= rawCount;
                        float x, y;
                        if (pending)
                        {
                            const auto *v = a.blockKV + static_cast<std::size_t>(draftReq * a.blockRows + (index - rawCount)) * dim + d;
                            x = v[0];
                            y = v[1];
                        }
                        else
                        {
                            const auto *entry = a.ring + (static_cast<std::size_t>(a.seat ? a.seat[draftReq] : 0u) * a.window + index) * entryBytes;
                            x = qat::decodeKVChannel(a.format, entry, d);
                            y = qat::decodeKVChannel(a.format, entry, d + 1);
                        }
                        pair = static_cast<std::uint32_t>(exactKeyBF16(x, pending)) |
                               (static_cast<std::uint32_t>(exactKeyBF16(y, pending)) << 16);
                    }
                }
                else
                {
                    const int keyKind = __shfl_sync(0xffffffffu, kind, jj);
                    const auto keySource = reinterpret_cast<const void *>(static_cast<std::uintptr_t>(
                        __shfl_sync(0xffffffffu, static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(source)), jj)));
                    if (keyKind != 0 && d < dim)
                    {
                        if constexpr (NativeLive)
                        {
                            if (keyKind == 2)
                            {
                                const auto *entry = current + jj * entryBytes;
                                // Packed staging preserves the stride and each
                                // byte verbatim, including reserved FP8 codes.
                                // Each FP8 pair shares a single 64-D scale.
                                if (d >= nope)
                                {
                                    // RoPE is already the original BF16 pair.
                                    const int offset = nope + 2 * (d - nope);
                                    pair = *reinterpret_cast<const std::uint32_t *>(entry + offset);
                                }
                                else
                                {
                                    const auto codes = *reinterpret_cast<const std::uint16_t *>(entry + d);
                                    const auto scale = qat::exp2i(static_cast<int>(
                                        entry[a.format.scaleOffset() + d / kFP8BlockSize]) - 127);
                                    const auto x = qat::mulRn(qat::decodeE4M3(static_cast<std::uint8_t>(codes)), scale);
                                    const auto y = qat::mulRn(qat::decodeE4M3(static_cast<std::uint8_t>(codes >> 8)), scale);
                                    pair = static_cast<std::uint32_t>(exactKeyBF16(x, false)) |
                                           (static_cast<std::uint32_t>(exactKeyBF16(y, false)) << 16);
                                }
                                reinterpret_cast<std::uint32_t *>(keys[warp][jj])[lane] = pair;
                                continue;
                            }
                        }
                        float v0, v1;
                        if (keyKind == 1)
                        {
                            const float *chunkKey = static_cast<const float *>(keySource);
                            v0 = chunkKey[d];
                            v1 = chunkKey[d + 1];
                        }
                        else
                        {
                            const auto *entry = static_cast<const std::uint8_t *>(keySource);
                            v0 = qat::decodeKVChannel(a.format, entry, d);
                            v1 = qat::decodeKVChannel(a.format, entry, d + 1);
                        }
                        pair = static_cast<std::uint32_t>(exactKeyBF16(v0, keyKind == 1)) |
                               (static_cast<std::uint32_t>(exactKeyBF16(v1, keyKind == 1)) << 16);
                    }
                }
                reinterpret_cast<std::uint32_t *>(keys[warp][jj])[lane] = pair;
            }
        }
        if constexpr (!predecoded) __syncwarp();
        // (2) Partial scores of this warp's slice: S_w[16 heads][16 keys].
        float s[kAttentionKeyTile / 8][4] = {};
        if constexpr (JoinedWindow)
        {
            // Read the same A fragment once for both independent N8 score
            // accumulators. Each retains the original K16 then term order.
#pragma unroll
            for (int ks = 0; ks < kSteps; ++ks)
#pragma unroll
                for (int k = 0; k < kAttentionSplitTerms; ++k)
                {
                    std::uint32_t fragment[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        fragment[i] = tail[((ks * kAttentionSplitTerms + k) * 4 + i) * kThreads + launchThread()];
#pragma unroll
                    for (int nt = 0; nt < kAttentionKeyTile / 8; ++nt)
                    {
                        const auto *row = reinterpret_cast<const std::uint32_t *>(keys[warp][nt * 8 + g]);
                        mmaBF16(s[nt], fragment, row[ks * 8 + t], row[ks * 8 + 4 + t]);
                    }
                }
        }
#pragma unroll
        for (int nt = 0; nt < kAttentionKeyTile / 8; ++nt)
        {
            if constexpr (!JoinedWindow) if (sliceActive)
            {
                const auto *row = [&] {
                    if constexpr (predecoded)
                        return reinterpret_cast<const std::uint32_t *>(current + (nt * 8 + g) * stagedRowBytes + 2 * slice0);
                    else return reinterpret_cast<const std::uint32_t *>(keys[warp][nt * 8 + g]);
                }();
#pragma unroll
                for (int ks = 0; ks < kSteps; ++ks)
                {
                    const std::uint32_t b0 = row[ks * 8 + t], b1 = row[ks * 8 + 4 + t];
#pragma unroll
                    for (int k = 0; k < kAttentionSplitTerms; ++k)
                    {
                        if constexpr (sharedQTail)
                            if (k >= firstTailTerm && ks >= firstTailStep)
                            {
                                std::uint32_t fragment[4];
#pragma unroll
                                for (int i = 0; i < 4; ++i)
                                    fragment[i] = tail[(tailBase(ks, k) + i) * kThreads + launchThread()];
                                mmaBF16(s[nt], fragment, b0, b1);
                                continue;
                            }
                        mmaBF16(s[nt], qf[ks][k], b0, b1);
                    }
                }
            }
            *reinterpret_cast<float2 *>(&partial[warp][g][nt * 8 + 2 * t]) = make_float2(s[nt][0], s[nt][1]);
            *reinterpret_cast<float2 *>(&partial[warp][g + 8][nt * 8 + 2 * t]) = make_float2(s[nt][2], s[nt][3]);
        }
        __syncthreads();
        // (3) Online softmax: one (head, key) score per thread; the 16 threads
        // of a head are one half-warp, so XOR trees over 8, 4, 2, 1 stay inside it.
        {
            float sum = 0.0f;
            if constexpr (predecoded)
            {
                if (activeWarps == 8)
                {
                    // Expose independent shared loads while retaining ascending FP32 adds.
#pragma unroll
                    for (int w = 0; w < 8; ++w) sum += partial[w][si][sj];
                }
                else
                {
                    for (int w = 0; w < activeWarps; ++w) sum += partial[w][si][sj];
                }
            }
            else
            {
                for (int w = 0; w < activeWarps; ++w) sum += partial[w][si][sj];
            }
            const float logit = sum * a.scale;
            const bool valid = kind != 0; // this lane's (lane % 16) is sj
            float tileMax = valid ? logit : -FLT_MAX;
#pragma unroll
            for (int stride = kAttentionKeyTile / 2; stride > 0; stride /= 2)
                tileMax = fmaxf(tileMax, DSV4_SHFL_XOR(tileMax, stride));
            const float mNew = fmaxf(m, tileMax);
            const float p = valid ? expf(logit - mNew) : 0.0f;
            float rowSum = p;
#pragma unroll
            for (int stride = kAttentionKeyTile / 2; stride > 0; stride /= 2) rowSum += DSV4_SHFL_XOR(rowSum, stride);
            const float correction = expf(m - mNew);
            l = l * correction + rowSum;
            m = mNew;
            if constexpr (NativeLive)
            {
                const int ahead = total - k0 > 2 * kAttentionKeyTile ? k0 + 2 * kAttentionKeyTile : total;
                if constexpr (predecoded)
                {
                    // The score join above retired the previous PV tile.
                    // t+2 consumes that free slot, never the active QK/PV tile.
                    const unsigned freeSlot = slot == 0u ? kDecodedSparseTileBanks - 1u : slot - 1u;
                    stageDecodedSparseTile(reinterpret_cast<const std::uint8_t *>(a.decoded), rowRaw, rowSelected,
                        packed + freeSlot * bankBytes, a.layout.rowBytes(), operandBytes, stagedRowBytes,
                        ahead, rawCount, total, visibleCompressed);
                }
                else
                    // The score join retired the compact bank; PV uses keys.
                    stageCountedSparseRecords(a, current, r, ahead, rawFirst, rawCount, start, total, entryBytes);
                // The scalar half of the same Q encoder. Only the P operand
                // seen by PV is rounded; rowSum keeps the original FP32 p.
                float residual = p;
#pragma unroll
                for (int term = 0; term < kAttentionSplitTerms; ++term)
                {
                    const auto h = qat::encodeBF16(residual);
                    probs.term[term][si][sj] = h;
                    residual = qat::subRn(residual, qat::decodeBF16(h));
                }
            }
            else probs.value[si][sj] = p;
            if (sj == 0) rowScale[si] = correction;
        }
        // Publish t+1 together with P. Only t+2 can remain in flight;
        // t stays readable through PV and until the next score join.
        if constexpr (predecoded) asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        // (4) O = O * correction + P V over this warp's slice.
        if (sliceActive)
        {
            const float c0 = rowScale[g], c1 = rowScale[g + 8];
#pragma unroll
            for (int nt = 0; nt < kAttentionSliceDims / 8; ++nt)
            {
                o[nt][0] *= c0;
                o[nt][1] *= c0;
                o[nt][2] *= c1;
                o[nt][3] *= c1;
            }
            std::uint32_t pf[kAttentionSplitTerms][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const int h = g + 8 * (i & 1), key = 2 * t + 8 * (i >> 1);
                if constexpr (NativeLive)
                {
#pragma unroll
                    for (int term = 0; term < kAttentionSplitTerms; ++term)
                        pf[term][i] = *reinterpret_cast<const std::uint32_t *>(&probs.term[term][h][key]);
                }
                else
                {
                    const float2 pv = *reinterpret_cast<const float2 *>(&probs.value[h][key]);
                    std::uint32_t terms[kAttentionSplitTerms];
                    splitBF16(pv.x, pv.y, terms);
#pragma unroll
                    for (int term = 0; term < kAttentionSplitTerms; ++term) pf[term][i] = terms[term];
                }
            }
#pragma unroll
            for (int nt = 0; nt < kAttentionSliceDims / 8; ++nt)
            {
                std::uint32_t b0, b1;
                if constexpr (NativeLive)
                {
                    // Two adjacent 8-key matrices supply V's low/high K8.
                    // The transpose gives column g and adjacent keys 2t and
                    // 2t+1 in precisely the original packed B registers.
                    const auto address = [&] {
                        if constexpr (predecoded)
                            return static_cast<std::uint32_t>(__cvta_generic_to_shared(
                                current + (lane & 15) * stagedRowBytes + 2 * (slice0 + nt * 8)));
                        else return static_cast<std::uint32_t>(__cvta_generic_to_shared(&keys[warp][lane & 15][nt * 8]));
                    }();
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1},[%2];"
                        : "=r"(b0), "=r"(b1) : "r"(address));
                }
                else
                {
                    const int c = nt * 8 + g;
                    b0 = static_cast<std::uint32_t>(keys[warp][2 * t][c]) |
                         (static_cast<std::uint32_t>(keys[warp][2 * t + 1][c]) << 16);
                    b1 = static_cast<std::uint32_t>(keys[warp][2 * t + 8][c]) |
                         (static_cast<std::uint32_t>(keys[warp][2 * t + 9][c]) << 16);
                }
#pragma unroll
                for (int k = 0; k < kAttentionSplitTerms; ++k) mmaBF16(o[nt], pf[k], b0, b1);
            }
        }
        if constexpr (predecoded) slot = slot + 1u == kDecodedSparseTileBanks ? 0u : slot + 1u;
    }
    __syncthreads();
    if (sj == 0) rowScale[si] = l;
    __syncthreads();
    if constexpr (!strided) { if (!sliceActive) return; }
    // Normalize, de-rotate the rope pairs (each thread holds both channels of
    // a pair: columns 2t and 2t + 1 of a fragment) and store.
    if (!strided || sliceActive)
#pragma unroll
    for (int half = 0; half < 2; ++half)
    {
        const int h = h0 + g + 8 * half;
        if (h >= a.heads) continue;
        const float denom = rowScale[g + 8 * half];
        auto *const out = publish.head(a, r, h, dim);
#pragma unroll
        for (int nt = 0; nt < kAttentionSliceDims / 8; ++nt)
        {
            const int d = slice0 + nt * 8 + 2 * t;
            if (d >= dim) continue;
            const float x0 = o[nt][2 * half] / denom, x1 = o[nt][2 * half + 1] / denom;
            float2 y = make_float2(x0, x1);
            if (d >= nope)
            {
                const float angle = static_cast<float>(pos) * math::ropeFrequency(a.rope, (d - nope) / 2);
                const float c = cosf(angle), s = -sinf(angle);
                y = make_float2(x0 * c - x1 * s, x0 * s + x1 * c);
            }
            publish.pair(out, d, y);
        }
    }
    if constexpr (predecoded)
    {
        // Quiesce all async slots and every denominator reader before the
        // next logical owner reuses the CTA's shared operand image.
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        owner += launchStride();
    }
    if constexpr (ResidentWindow)
    {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        owner += launchStride();
    }
    } while (strided && owner < static_cast<unsigned>(live) * groups);
}
