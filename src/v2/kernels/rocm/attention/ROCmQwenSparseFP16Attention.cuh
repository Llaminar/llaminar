/**
 * @file ROCmQwenSparseFP16Attention.cuh
 * @brief Native FP16 sparse attention with fixed phase-specific shared KV tiles.
 *
 * The 8-part program shares each KV tile across four fixed heads; phase33 uses six. One wave owns a
 * head and one lane owns a complete QK score, using ordered packed-half dots
 * with FP32 accumulation. The 8-part program retains eight immutable interleaved tile
 * streams; the explicit phase33 program assigns one 64-token tile per part.
 * Each program has fixed arithmetic for every admitted M and compact TP shard. Tile-local half
 * PV chains widen into FP32 online totals, so long contexts cannot overflow a
 * persistent half accumulator. All storage is caller-owned or static LDS.
 *
 * The tile organization follows the MIT-licensed llama.cpp/Castagna tile
 * design (ggml-cuda/fattn-tile.cuh, Castagna revision3483d462). Native selected
 * addressing, pre-RoPE reads, fixed partitions and owned-head publication are
 * Llaminar contracts; no dense gather or host-owned execution state is added.
 */
#pragma once
#include "ROCmQwenSparseOnlineRescale.cuh"

namespace llaminar2::qwen4exp::rocm_sparse_detail
{
/** @brief Four naturally aligned packed-half pairs for one vector tile transfer. */
struct alignas(16) SparseHalfVector
{
    half2 pairs[4];
};
static_assert(sizeof(SparseHalfVector) == 16);

/**
 * @brief Thread-private raw KV panel reused across the QK and PV overlap windows.
 * @details G6 uses 384 cooperative threads for 1024 vectors. The first 256
 * threads own three vectors and the remaining 128 own two. Unused slots are
 * initialized but never published. K1, V0 and V1 each die at their LDS
 * publication before the same bank is reused by the next panel. This is intended to scalarize into registers;
 * compiler spill/resource and ISA gates must prove that physical realization.
 * It adds no workspace, allocation or native memory transfer.
 */
struct SparseHalfPanelPrefetch
{
    SparseHalfVector first, second, third;
};
static_assert(sizeof(SparseHalfPanelPrefetch) == 48);

/** @brief Two packed-half pairs; both split-half inputs use exact8-byte transfers. */
struct alignas(8) SparseHalfDuo
{
    half2 pairs[2];
};
static_assert(sizeof(SparseHalfDuo) == 8);

/**
 * @brief Rotate both outputs of one native FP16 split-half pair with shared factors.
 * @param kv Admitted pre-RoPE FP16 key policy with exactly64 rotary coordinates.
 * @param r Original replay owning the absolute position origin.
 * @param logical Selected logical token; caller has validated its causal extent.
 * @param coordinate Original first-half coordinate in0..31, shared by both outputs.
 * @param low Exact decoded native first-half value.
 * @param high Exact decoded native partner32 coordinates later.
 * @return The two separately half-rounded outputs, widened without loss to FP32.
 * @details This is the literal readKey rounding formula for both coordinates:
 * round coefficients, separately round each product, then round each sum. No
 * half FMA replaces those boundaries. Factors are evaluated once perpair using
 * the same canonical source and absolute position; no head or row batching
 * changes the arithmetic. The caller owns publication of both results to LDS.
 */
__device__ __forceinline__ float2 rotateSparseHalfSplitPair(
    const QwenSparseKV& kv, const QwenSparseReplay& r,
    int logical, int coordinate, float low, float high)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
    float cosine, sine;
    detail::rotaryFactors(kv.key_rotary_source, kv.key_cosine, kv.key_sine,
        r.position_origin + logical, coordinate, 64, kv.key_policy.rope_theta,
        cosine, sine, nullptr, kv.key_negative_log_theta);
    const auto representation = QwenSparseScalar::FP16;
    const float c = detail::roundRepresentation(cosine, representation);
    const float s = detail::roundRepresentation(sine, representation);
    const float first = detail::roundRepresentation(
        detail::roundRepresentation(low * c, representation) +
        detail::roundRepresentation((-high) * s, representation), representation);
    const float second = detail::roundRepresentation(
        detail::roundRepresentation(high * c, representation) +
        detail::roundRepresentation(low * s, representation), representation);
    return make_float2(first, second);
}

/**
 * @brief One guarded native KV-vector source, prepared before the value is loaded.
 * @details An inactive source owns no native read. Only the key/value preparation helpers
 * create live sources, after the original count, selected-ID and ring logic.
 * This thread-private descriptor is neither model state nor workspace.
 */
struct SparseHalfVectorSource
{
    const SparseHalfVector* data = nullptr;
    bool live = false;
};

/**
 * @brief Read one prepared native vector or construct the original neutral bits.
 * @param source Thread-private source from the original count/address proof.
 * @return The exact raw16-byte value or four original positive-zero half pairs.
 * @details This shared K1/V payload-load authority serves their ordinary copies and
 * fixed prefetch field. It adds no arithmetic, conversion or padded native read.
 */
__device__ __forceinline__ SparseHalfVector readSparseHalfVector(
    const SparseHalfVectorSource& source)
{
    SparseHalfVector value;
#pragma unroll
    for (auto& pairValue : value.pairs) pairValue = __float2half2_rn(0.0f);
    if (source.live) value = *source.data;
    return value;
}

/**
 * @brief Original selected logical ID and its derived physical key row.
 * @details Inactive records have no selected/native read. Logical IDs retain
 * the original pre-RoPE position while K0 runs; only physical rows are consumed
 * by K1 after K0 publication, so logical values have no later live consumer.
 */
struct SparseHalfKeyRow
{
    int logical = -1;
    int physical = -1;
};

/** @brief Typed direct row source for the unchanged interleaved8 schedule. */
struct SparseHalfDirectKeyRows
{
    static constexpr bool retainsRows = false;
};

/**
 * @brief Three thread-owned derived key rows for one immutable33 logical tile.
 * @details This is ephemeral register state for a single invocation, not a
 * request/model authority or workspace. The third row is inactive for the last
 * 128 G6 threads. K1 consumes only physical fields before its payloads are born.
 */
struct SparseHalfRetainedKeyRows
{
    static constexpr bool retainsRows = true;
    SparseHalfKeyRow first, second, third;
};

/**
 * @brief Resolve the original selected ID and ring row once for a key token.
 * @tparam FullPanel Original full64 permission.
 * @tparam IdentityAddressing Original validated identity membership.
 * @param selected Original selected list at this logical tile's first token.
 * @param count Original live key count.
 * @param logicalBegin Original selected ordinal at this tile's first token.
 * @param origin Original ring origin.
 * @param capacity Original ring capacity, or zero for contiguous keys.
 * @param token Original key token in [0,64).
 * @return Original logical/physical pair, or an inactive record with no read.
 * @details This is the single key selected/ring authority for both direct and
 * retained-row copies. No inverse-ring reconstruction or ordinal substitution
 * is used for sparse lists or pre-RoPE positions.
 */
template<bool FullPanel, bool IdentityAddressing>
__device__ __forceinline__ SparseHalfKeyRow prepareSparseHalfKeyRow(
    const std::int32_t* selected, int count, int logicalBegin,
    int origin, int capacity, int token)
{
    SparseHalfKeyRow row{};
    if (FullPanel || token < count)
    {
        row.logical = IdentityAddressing ? logicalBegin + token : selected[token];
        row.physical = detail::physicalRow(row.logical, origin, capacity);
    }
    return row;
}

/**
 * @brief Evaluate the original direct key-row lookup at the original vector.
 * @tparam FullPanel Original full64 permission.
 * @tparam IdentityAddressing Original membership permission.
 * @param rows Empty typed source; it retains no invocation values.
 * @param selected Original selected list.
 * @param count Original live key count.
 * @param logicalBegin Original selected ordinal at the tile start.
 * @param origin Original ring origin.
 * @param capacity Original ring capacity or zero.
 * @param vector Original admitted64-by16 key vector.
 * @param slot Unused for direct lookup; optimized away with the empty source.
 * @return Original logical/physical row for this vector's token.
 */
template<bool FullPanel, bool IdentityAddressing>
__device__ __forceinline__ SparseHalfKeyRow sparseHalfKeyRowForVector(
    [[maybe_unused]] const SparseHalfDirectKeyRows& rows, const std::int32_t* selected,
    int count, int logicalBegin, int origin, int capacity, int vector, [[maybe_unused]] int slot)
{
    return prepareSparseHalfKeyRow<FullPanel, IdentityAddressing>(
        selected,count,logicalBegin,origin,capacity,vector / 16);
}

/**
 * @brief Borrow an already resolved thread-owned row without a selected read.
 * @tparam FullPanel Original permission, already honored during preparation.
 * @tparam IdentityAddressing Original permission, already honored during preparation.
 * @param rows Original three row records prepared before K0.
 * @param selected Unused original selected binding; no native/selected read occurs.
 * @param count Original count, already guarded by the caller and preparation.
 * @param logicalBegin Original ordinal, already included in the retained records.
 * @param origin Original ring origin, already resolved by the same authority.
 * @param capacity Original ring capacity, already resolved by the same authority.
 * @param vector Original cooperative vector; its slot has unchanged ownership.
 * @param slot Compile-unrolled original vector ordinal0,1,2 within this thread.
 * @return The original retained logical/physical row for that slot.
 */
template<bool FullPanel, bool IdentityAddressing>
__device__ __forceinline__ SparseHalfKeyRow sparseHalfKeyRowForVector(
    const SparseHalfRetainedKeyRows& rows, [[maybe_unused]] const std::int32_t* selected,
    [[maybe_unused]] int count, [[maybe_unused]] int logicalBegin, [[maybe_unused]] int origin,
    [[maybe_unused]] int capacity, [[maybe_unused]] int vector, int slot)
{
    if (slot == 0) return rows.first;
    if (slot == 1) return rows.second;
    return rows.third;
}

/**
 * @brief Resolve the three original G6 row slots before any K0 payload read.
 * @tparam FullPanel Original full64 permission.
 * @tparam IdentityAddressing Original membership permission.
 * @tparam Threads Exact384-thread G6 ownership.
 * @param selected Original selected list at this tile's first token.
 * @param count Original live count.
 * @param logicalBegin Original tile start ordinal.
 * @param origin Original ring origin.
 * @param capacity Original ring capacity or zero.
 * @return Three named rows, with an inactive unused third field where required.
 */
template<bool FullPanel, bool IdentityAddressing, int Threads>
__device__ __forceinline__ SparseHalfRetainedKeyRows prepareSparseHalfKeyRowsBody(
    const std::int32_t* selected, int count, int logicalBegin, int origin, int capacity)
{
    static_assert(Threads==384,"Retained key rows require G6 ownership");
    const int vector = int(threadIdx.x);
    SparseHalfRetainedKeyRows rows{};
    rows.first = prepareSparseHalfKeyRow<FullPanel, IdentityAddressing>(
        selected,count,logicalBegin,origin,capacity,vector / 16);
    rows.second = prepareSparseHalfKeyRow<FullPanel, IdentityAddressing>(
        selected,count,logicalBegin,origin,capacity,(vector + Threads) / 16);
    if (vector + 2 * Threads < 64 * 16)
        rows.third = prepareSparseHalfKeyRow<FullPanel, IdentityAddressing>(
            selected,count,logicalBegin,origin,capacity,(vector + 2 * Threads) / 16);
    return rows;
}

/**
 * @brief Seal original identity/full permissions for the retained key rows.
 * @tparam Threads Exact G6 cooperative size.
 * @param selected Original selected list at this logical tile.
 * @param count Original live key count.
 * @param logicalBegin Original selected start ordinal.
 * @param allVisible Original validated identity proof.
 * @param origin Original ring origin.
 * @param capacity Original ring capacity or zero.
 * @return Register candidates for the original physical rows and K0 positions.
 */
template<int Threads>
__device__ __forceinline__ SparseHalfRetainedKeyRows prepareSparseHalfKeyRows(
    const std::int32_t* selected, int count, int logicalBegin, bool allVisible,
    int origin, int capacity)
{
    if (allVisible)
    {
        if (count == 64)
            return prepareSparseHalfKeyRowsBody<true,true,Threads>(selected,count,logicalBegin,origin,capacity);
        return prepareSparseHalfKeyRowsBody<false,true,Threads>(selected,count,logicalBegin,origin,capacity);
    }
    if (count == 64)
        return prepareSparseHalfKeyRowsBody<true,false,Threads>(selected,count,logicalBegin,origin,capacity);
    return prepareSparseHalfKeyRowsBody<false,false,Threads>(selected,count,logicalBegin,origin,capacity);
}

/**
 * @brief Resolve one raw second-key-panel vector without reading its payload.
 * @tparam FullPanel True only when all64 selected key tokens are live.
 * @tparam IdentityAddressing Use the original validated identity membership.
 * @tparam KeyRows Typed direct or original retained key-row source.
 * @param p Original immutable native FP16 key bank.
 * @param selected Sorted selected IDs at this logical tile's first token.
 * @param count Original live key tokens, from one through64.
 * @param logicalBegin Original selected ordinal at the tile's first token.
 * @param kvHead Original local KV owner.
 * @param origin Original physical ring origin.
 * @param capacity Original ring capacity, or zero for contiguous keys.
 * @param vector Admitted vector in [0,1024), mapped as64 tokens by16 vectors.
 * @param rows Typed direct source or original thread-owned rows; no host mirror.
 * @param slot Original unrolled vector ordinal within this thread.
 * @return A guarded native source for coordinates128..255, with no payload read.
 * @details This is the single raw K1 address authority for both copy schedules.
 * The existing transform applies only to Coordinate0; Coordinate128 remains
 * raw in both admitted key encodings. No value-bank binding is substituted.
 */
template<bool FullPanel, bool IdentityAddressing, typename KeyRows=SparseHalfDirectKeyRows>
__device__ __forceinline__ SparseHalfVectorSource prepareSparseHalfKeySecondPanelVector(
    const QwenSparseAttention& p, const std::int32_t* selected, int count,
    int logicalBegin, int kvHead, int origin, int capacity, int vector, int slot, const KeyRows& rows = {})
{
    const int token = vector / 16, pair = (vector % 16) * 4;
    SparseHalfVectorSource source{};
    if (FullPanel || token < count)
    {
        const auto row = sparseHalfKeyRowForVector<FullPanel, IdentityAddressing>(
            rows,selected,count,logicalBegin,origin,capacity,vector,slot);
        const int physical = row.physical;
        const auto* bytes = static_cast<const unsigned char*>(p.kv.keys.data) +
            std::size_t(physical) * p.kv.keys.token_stride_bytes +
            std::size_t(kvHead) * p.kv.keys.head_stride_bytes +
            std::size_t(128 + pair * 2) * sizeof(half);
        source.data = reinterpret_cast<const SparseHalfVector*>(bytes);
        source.live = true;
    }
    return source;
}

/**
 * @brief Load one selected 64-token, 128-coordinate key panel into padded LDS.
 * @tparam Transform Whether the admitted native key bank is stored before RoPE.
 * @tparam Coordinate First coordinate of this immutable 128-coordinate panel.
 * @tparam LoadUnroll Vector-transfer scheduling factor: original1 or phase33 factor4.
 * @tparam FullPanel True only when the wrapper proves all64 key tokens live.
 * @tparam Threads Immutable cooperative copy stride: 256 for G4 or 384 for G6.
 * @tparam IdentityAddressing Use validated original ordinals instead of selected IDs.
 * @tparam KeyRows Typed direct or original retained key-row source.
 * @param p Original immutable attention bindings and native cache policy.
 * @param r Authenticated original replay, including absolute position origin.
 * @param selected Sorted selected indices at this tile's first logical token.
 * @param count Live tile tokens, from one through64; padding is never read.
 * @param logicalBegin Original selected ordinal of this panel's first token.
 * @param kvHead Owned local native KV head shared by this CTA's query heads.
 * @param origin Canonical physical ring origin for the current query row.
 * @param capacity Canonical physical ring capacity, or zero for contiguous KV.
 * @param tile Exclusive panel storage with68 packed pairs per token.
 * @param rows Typed direct source or original thread-owned rows; no host mirror.
 * @details Each selected native element is read once per group. The original
 * readKeyAs rounding boundaries are retained before FP16 tile publication.
 * The caller publishes the entire panel with a CTA barrier before consuming it.
 * All-visible addressing uses the independently validated original ordinal.
 * Sparse lists retain selected-ID loads; physical ring mapping and absolute
 * RoPE positions are unchanged. Production8 always passes constant false.
 */
template<bool Transform, int Coordinate, int LoadUnroll, bool FullPanel, int Threads, bool IdentityAddressing=false, typename KeyRows=SparseHalfDirectKeyRows>
__device__ __forceinline__ void copySparseHalfKeysPanel(
    const QwenSparseAttention& p, const QwenSparseReplay& r,
    const std::int32_t* selected, int count, int logicalBegin,
    int kvHead, int origin, int capacity, half2* tile, const KeyRows& rows = {})
{
    static_assert(LoadUnroll==1 || LoadUnroll==4,"Closed native tile-load schedule");
    static_assert(Threads==256 || Threads==384,"Closed cooperative tile-copy geometry");
    static_assert(!KeyRows::retainsRows || Threads==384,"Retained key rows require G6 ownership");
#pragma unroll(LoadUnroll)
    for (int vector = int(threadIdx.x), slot = 0; vector < 64 * 16; vector += Threads, ++slot)
    {
        const int token = vector / 16, columnVector = vector % 16;
        if constexpr (Transform && Coordinate == 0)
        {
            if (columnVector < 8)
            {
                // Eight owners cover32 split-half pairs: each reads four low
                // and four high values once, evaluates four factors, and owns
                // both destinations. No reader can observe an overwritten raw
                // partner, and no extra CTA barrier or raw LDS bank is needed.
                const int coordinate = columnVector * 4;
                SparseHalfDuo low, high;
#pragma unroll
                for (int item = 0; item < 2; ++item)
                {
                    low.pairs[item] = __float2half2_rn(0.0f);
                    high.pairs[item] = __float2half2_rn(0.0f);
                }
                if (FullPanel || token < count)
                {
                    const auto row = sparseHalfKeyRowForVector<FullPanel, IdentityAddressing>(
                        rows,selected,count,logicalBegin,origin,capacity,vector,slot);
                    const int logical = row.logical;
                    const int physical = row.physical;
                    const auto* bytes = static_cast<const unsigned char*>(p.kv.keys.data) +
                        std::size_t(physical) * p.kv.keys.token_stride_bytes +
                        std::size_t(kvHead) * p.kv.keys.head_stride_bytes;
                    const auto rawLow = *reinterpret_cast<const SparseHalfDuo*>(bytes + coordinate * sizeof(half));
                    const auto rawHigh = *reinterpret_cast<const SparseHalfDuo*>(bytes + (coordinate + 32) * sizeof(half));
#pragma unroll
                    for (int item = 0; item < 2; ++item)
                    {
                        const auto x = __half22float2(rawLow.pairs[item]);
                        const auto y = __half22float2(rawHigh.pairs[item]);
                        const auto first = rotateSparseHalfSplitPair(p.kv, r, logical, coordinate + item * 2, x.x, y.x);
                        const auto second = rotateSparseHalfSplitPair(p.kv, r, logical, coordinate + item * 2 + 1, x.y, y.y);
                        low.pairs[item] = __floats2half2_rn(first.x, second.x);
                        high.pairs[item] = __floats2half2_rn(first.y, second.y);
                    }
                }
                *reinterpret_cast<SparseHalfDuo*>(tile + token * 68 + coordinate / 2) = low;
                *reinterpret_cast<SparseHalfDuo*>(tile + token * 68 + coordinate / 2 + 16) = high;
                continue;
            }
        }
        const int pair = columnVector * 4;
        SparseHalfVector value;
        if constexpr (Coordinate == 128)
        {
            const auto source = prepareSparseHalfKeySecondPanelVector<FullPanel, IdentityAddressing>(
                p,selected,count,logicalBegin,kvHead,origin,capacity,vector,slot,rows);
            value = readSparseHalfVector(source);
        }
        else
        {
#pragma unroll
            for (auto& pairValue : value.pairs) pairValue = __float2half2_rn(0.0f);
            if (FullPanel || token < count)
            {
                const auto row = sparseHalfKeyRowForVector<FullPanel, IdentityAddressing>(
                    rows,selected,count,logicalBegin,origin,capacity,vector,slot);
                const int physical = row.physical;
                const auto* bytes = static_cast<const unsigned char*>(p.kv.keys.data) +
                    std::size_t(physical) * p.kv.keys.token_stride_bytes +
                    std::size_t(kvHead) * p.kv.keys.head_stride_bytes +
                    std::size_t(Coordinate + pair * 2) * sizeof(half);
                value = *reinterpret_cast<const SparseHalfVector*>(bytes);
            }
        }
        *reinterpret_cast<SparseHalfVector*>(tile + token * 68 + pair) = value;
    }
}

/**
 * @brief Dispatch one shared key-copy body with explicit full-panel permission.
 * @tparam Transform Whether the admitted native key bank is stored before RoPE.
 * @tparam Coordinate First coordinate of this immutable 128-coordinate panel.
 * @tparam LoadUnroll Existing vector scheduling factor, independent of permission.
 * @tparam AllowFullPanel True only for the explicit Parts33 producer.
 * @tparam Threads Exact CTA size shared by copy wrappers and their panel body.
 * @tparam KeyRows Typed direct or original retained key-row source.
 * @param p Original immutable attention bindings and native cache policy.
 * @param r Authenticated original replay, including absolute position origin.
 * @param selected Sorted selected indices at this tile's first logical token.
 * @param count Live tile tokens, from one through64; padding is never read.
 * @param logicalBegin Original selected ordinal of this panel's first token.
 * @param allVisible Row-uniform identity proof, enabled only for the explicit phase33 program.
 * @param kvHead Owned local native KV head shared by this CTA's query heads.
 * @param origin Canonical physical ring origin for the current query row.
 * @param capacity Canonical physical ring capacity, or zero for contiguous KV.
 * @param tile Exclusive panel storage with68 packed pairs per token.
 * @param rows Typed direct source or original thread-owned rows; no host mirror.
 * @details Each selected native element is read once per group. The original
 * readKeyAs rounding boundaries are retained before FP16 tile publication.
 * The caller publishes the entire panel with a CTA barrier before consuming it.
 * Full64 panels specialize the body only with explicit permission; otherwise
 * every original count guard remains. Dispatch adds no synchronization.
 * All-visible addressing uses the independently validated original ordinal.
 * Sparse lists retain selected-ID loads; physical ring mapping and absolute
 * RoPE positions are unchanged. Production8 always passes constant false.
 */
template<bool Transform, int Coordinate, int LoadUnroll=1, bool AllowFullPanel=false, int Threads=256, typename KeyRows=SparseHalfDirectKeyRows>
__device__ __forceinline__ void loadSparseHalfKeys(
    const QwenSparseAttention& p, const QwenSparseReplay& r,
    const std::int32_t* selected, int count, int logicalBegin, bool allVisible,
    int kvHead, int origin, int capacity, half2* tile, const KeyRows& rows = {})
{
    if constexpr (AllowFullPanel)
    {
        // Resolve the row-uniform address proof once per panel, outside every
        // unrolled vector transfer. Both routes retain the same copy body.
        if (allVisible)
        {
            if (count == 64)
                copySparseHalfKeysPanel<Transform, Coordinate, LoadUnroll, true, Threads, true>(p,r,selected,count,logicalBegin,kvHead,origin,capacity,tile,rows);
            else
                copySparseHalfKeysPanel<Transform, Coordinate, LoadUnroll, false, Threads, true>(p,r,selected,count,logicalBegin,kvHead,origin,capacity,tile,rows);
            return;
        }
        if (count == 64)
        {
            copySparseHalfKeysPanel<Transform, Coordinate, LoadUnroll, true, Threads>(p,r,selected,count,logicalBegin,kvHead,origin,capacity,tile,rows);
            return;
        }
    }
    copySparseHalfKeysPanel<Transform, Coordinate, LoadUnroll, false, Threads>(p,r,selected,count,logicalBegin,kvHead,origin,capacity,tile,rows);
}

/**
 * @brief Prepare all guarded K1 addresses, then read three fixed register fields.
 * @tparam FullPanel Original full64 permission; partial tiles retain every guard.
 * @tparam IdentityAddressing Original row-uniform identity membership proof.
 * @tparam Threads Exact384-thread G6 cooperative ownership.
 * @tparam KeyRows Typed direct or original retained key-row source.
 * @param p Original immutable attention bindings.
 * @param selected Original sorted IDs at the logical tile's first token.
 * @param count Original live tile count.
 * @param logicalBegin Original selected ordinal at the tile's first token.
 * @param kvHead Original native key head.
 * @param origin Original ring origin.
 * @param capacity Original ring capacity, or zero for contiguous keys.
 * @param rows Typed direct source or original thread-owned rows; no host mirror.
 * @return One48-byte bank; last128 threads have a neutral unused third field.
 * @details No LDS is written. The caller keeps both original publication and
 * retirement barriers; actual ISA must prove native loads overlap QK0.
 */
template<bool FullPanel, bool IdentityAddressing, int Threads, typename KeyRows=SparseHalfDirectKeyRows>
__device__ __forceinline__ SparseHalfPanelPrefetch prefetchSparseHalfKeySecondPanelBody(
    const QwenSparseAttention& p, const std::int32_t* selected, int count,
    int logicalBegin, int kvHead, int origin, int capacity, const KeyRows& rows = {})
{
    static_assert(Threads==384,"K1 prefetch requires G6 ownership");
    const int vector = int(threadIdx.x);
    const auto first = prepareSparseHalfKeySecondPanelVector<FullPanel, IdentityAddressing>(
        p,selected,count,logicalBegin,kvHead,origin,capacity,vector,0,rows);
    const auto second = prepareSparseHalfKeySecondPanelVector<FullPanel, IdentityAddressing>(
        p,selected,count,logicalBegin,kvHead,origin,capacity,vector + Threads,1,rows);
    SparseHalfVectorSource third{};
    if (vector + 2 * Threads < 64 * 16)
        third = prepareSparseHalfKeySecondPanelVector<FullPanel, IdentityAddressing>(
            p,selected,count,logicalBegin,kvHead,origin,capacity,vector + 2 * Threads,2,rows);
    return SparseHalfPanelPrefetch{
        readSparseHalfVector(first), readSparseHalfVector(second), readSparseHalfVector(third)};
}

/**
 * @brief Select original full/partial and identity/sparse K1 copy permissions.
 * @tparam Threads Exact G6 cooperative copy size.
 * @tparam KeyRows Typed direct or original retained key-row source.
 * @param p Original immutable attention bindings.
 * @param selected Original sorted IDs at the logical tile's first token.
 * @param count Original live tile count, from one through64.
 * @param logicalBegin Original selected ordinal at the tile's first token.
 * @param allVisible Original validated row-uniform identity proof.
 * @param kvHead Original native key head.
 * @param origin Original ring origin.
 * @param capacity Original ring capacity, or zero for contiguous keys.
 * @param rows Typed direct source or original thread-owned rows; no host mirror.
 * @return One typed K1 bank, without publishing or changing membership.
 */
template<int Threads, typename KeyRows=SparseHalfDirectKeyRows>
__device__ __forceinline__ SparseHalfPanelPrefetch prefetchSparseHalfKeySecondPanel(
    const QwenSparseAttention& p, const std::int32_t* selected, int count,
    int logicalBegin, bool allVisible, int kvHead, int origin, int capacity, const KeyRows& rows = {})
{
    if (allVisible)
    {
        if (count == 64)
            return prefetchSparseHalfKeySecondPanelBody<true, true, Threads>(p,selected,count,logicalBegin,kvHead,origin,capacity,rows);
        return prefetchSparseHalfKeySecondPanelBody<false, true, Threads>(p,selected,count,logicalBegin,kvHead,origin,capacity,rows);
    }
    if (count == 64)
        return prefetchSparseHalfKeySecondPanelBody<true, false, Threads>(p,selected,count,logicalBegin,kvHead,origin,capacity,rows);
    return prefetchSparseHalfKeySecondPanelBody<false, false, Threads>(p,selected,count,logicalBegin,kvHead,origin,capacity,rows);
}

/**
 * @brief Publish one admitted K1 vector using its original stride68 LDS layout.
 * @param value Exact raw16-byte register field for coordinates128..255.
 * @param vector Original admitted cooperative vector in [0,1024).
 * @param tile Original key panel after every K0 reader has retired.
 */
__device__ __forceinline__ void publishSparseHalfKeySecondPanelVector(
    const SparseHalfVector& value, int vector, half2* tile)
{
    const int token = vector / 16, pair = (vector % 16) * 4;
    *reinterpret_cast<SparseHalfVector*>(tile + token * 68 + pair) = value;
}

/**
 * @brief Publish the fixed K1 fields after the original K0 retirement barrier.
 * @param prefetched One typed raw panel, reused later for V0 and V1.
 * @param tile Original stride68 key LDS; no V-panel mapping is substituted.
 * @details Every useful/padded vector retains its original owner. The caller
 * retains the original K1 publication barrier before any second-QK reader.
 */
__device__ __forceinline__ void publishSparseHalfKeySecondPanel(
    const SparseHalfPanelPrefetch& prefetched, half2* tile)
{
    const int vector = int(threadIdx.x);
    publishSparseHalfKeySecondPanelVector(prefetched.first, vector, tile);
    publishSparseHalfKeySecondPanelVector(prefetched.second, vector + 384, tile);
    if (vector + 2 * 384 < 64 * 16)
        publishSparseHalfKeySecondPanelVector(prefetched.third, vector + 2 * 384, tile);
}

/**
 * @brief Resolve the original native V-vector address without reading its payload.
 * @tparam FullPanel True only after proving all 32 value tokens live.
 * @tparam IdentityAddressing Use the original validated identity membership.
 * @param p Original immutable native FP16 value binding.
 * @param selected Sorted selected indices at this value panel's first token.
 * @param count Live panel tokens; zero admits no native address or selected read.
 * @param logicalBegin Original selected ordinal of the panel's first token.
 * @param kvHead Original owned native KV head.
 * @param origin Original physical ring origin.
 * @param capacity Original ring capacity, or zero for contiguous KV.
 * @param vector Admitted panel vector in [0,1024); callers own that bound.
 * @return Live native source or a neutral inactive source, with no payload read.
 * @details This is the single selected/ring/stride authority shared by direct
 * copies and prefetch. Preparing all three prefetch sources first gives the
 * compiler a chance to finish selected-ID waits before issuing native loads.
 */
template<bool FullPanel, bool IdentityAddressing>
__device__ __forceinline__ SparseHalfVectorSource prepareSparseHalfValueVector(
    const QwenSparseAttention& p, const std::int32_t* selected, int count,
    int logicalBegin, int kvHead, int origin, int capacity, int vector)
{
    const int token = vector / 32, pair = (vector % 32) * 4;
    SparseHalfVectorSource source{};
    if (FullPanel || token < count)
    {
        const int logical = IdentityAddressing ? logicalBegin + token : selected[token];
        const int physical = detail::physicalRow(logical, origin, capacity);
        const auto* bytes = static_cast<const unsigned char*>(p.kv.values.data) +
            std::size_t(physical) * p.kv.values.token_stride_bytes +
            std::size_t(kvHead) * p.kv.values.head_stride_bytes + std::size_t(pair) * sizeof(half2);
        source.data = reinterpret_cast<const SparseHalfVector*>(bytes);
        source.live = true;
    }
    return source;
}

/**
 * @brief Load32 selected value rows into the shared key/value panel.
 * @tparam LoadUnroll Vector-transfer scheduling factor: original1 or phase33 factor4.
 * @tparam FullPanel True only when the wrapper proves all32 value tokens live.
 * @tparam Threads Immutable cooperative copy stride: 256 for G4 or 384 for G6.
 * @tparam IdentityAddressing Use validated original ordinals instead of selected IDs.
 * @tparam Prefetch Return typed V-panel register vectors instead of publishing LDS.
 * @param p Original immutable native FP16 value binding.
 * @param selected Sorted selected indices at this value panel's first token.
 * @param count Live tokens in the panel; zero produces only neutral LDS values.
 * @param logicalBegin Original selected ordinal of this panel's first token.
 * @param kvHead Owned native KV head shared by all CTA consumers.
 * @param origin Canonical physical ring origin.
 * @param capacity Canonical physical ring capacity, or zero for contiguous KV.
 * @param tile Exclusive32-by128 packed-half panel, reused after key retirement.
 * @return A thread-private register bank for Prefetch, otherwise void.
 * @details Vector loads read only live selected values. The caller owns the
 * publication and retirement barriers, so this helper never synchronizes.
 * Identity rows use validated original ordinals; sparse rows read selected IDs.
 * Count-zero panels read neither route. Both preserve the original ring map.
 */
template<int LoadUnroll, bool FullPanel, int Threads, bool IdentityAddressing=false, bool Prefetch=false>
__device__ __forceinline__ auto copySparseHalfValuesPanel(
    const QwenSparseAttention& p, const std::int32_t* selected, int count,
    int logicalBegin, int kvHead, int origin, int capacity, half2* tile)
{
    static_assert(LoadUnroll==1 || LoadUnroll==4,"Closed native tile-load schedule");
    static_assert(Threads==256 || Threads==384,"Closed cooperative tile-copy geometry");
    static_assert(!Prefetch || Threads==384,"Value register prefetch requires G6 ownership");
    if constexpr (Prefetch)
    {
        const int vector = int(threadIdx.x);
        const auto first = prepareSparseHalfValueVector<FullPanel, IdentityAddressing>(
            p,selected,count,logicalBegin,kvHead,origin,capacity,vector);
        const auto second = prepareSparseHalfValueVector<FullPanel, IdentityAddressing>(
            p,selected,count,logicalBegin,kvHead,origin,capacity,vector + Threads);
        SparseHalfVectorSource third{};
        if (vector + 2 * Threads < 32 * 32)
            third = prepareSparseHalfValueVector<FullPanel, IdentityAddressing>(
                p,selected,count,logicalBegin,kvHead,origin,capacity,vector + 2 * Threads);
        // Distinct aggregate fields expose independent SSA results, without a
        // dynamic slot or reused payload temporary. Actual ISA must prove
        // that the compiler keeps their native loads outstanding across QK.
        return SparseHalfPanelPrefetch{
            readSparseHalfVector(first),
            readSparseHalfVector(second),
            readSparseHalfVector(third)};
    }
    else
    {
#pragma unroll(LoadUnroll)
        for (int vector = int(threadIdx.x); vector < 32 * 32; vector += Threads)
        {
            const int token = vector / 32, pair = (vector % 32) * 4;
            const auto source = prepareSparseHalfValueVector<FullPanel, IdentityAddressing>(
                p,selected,count,logicalBegin,kvHead,origin,capacity,vector);
            const auto value = readSparseHalfVector(source);
            *reinterpret_cast<SparseHalfVector*>(tile + token * 128 + pair) = value;
        }
    }
}

/**
 * @brief Dispatch one shared value-copy body with explicit full-panel permission.
 * @tparam LoadUnroll Existing vector scheduling factor, independent of permission.
 * @tparam AllowFullPanel True only for the explicit Parts33 producer.
 * @tparam Threads Exact CTA size shared by copy wrappers and their panel body.
 * @tparam Prefetch Return G6 V-panel register vectors without writing LDS.
 * @param p Original immutable native FP16 value binding.
 * @param selected Sorted selected indices at this value panel's first token.
 * @param count Live tokens in the panel; zero produces only neutral LDS values.
 * @param logicalBegin Original selected ordinal of this panel's first token.
 * @param allVisible Row-uniform identity proof, enabled only for the explicit phase33 program.
 * @param kvHead Owned native KV head shared by all CTA consumers.
 * @param origin Canonical physical ring origin.
 * @param capacity Canonical physical ring capacity, or zero for contiguous KV.
 * @param tile Exclusive32-by128 packed-half panel, reused after key retirement.
 * @return A thread-private register bank for Prefetch, otherwise void.
 * @details Vector loads read only live selected values. The caller owns the
 * publication and retirement barriers, so this helper never synchronizes.
 * Identity rows use validated original ordinals; sparse rows read selected IDs.
 * Count-zero panels read neither route. Both preserve the original ring map.
 * Only permitted full32 panels specialize the shared body. Zero and partial
 * counts always retain the original guard and perform no padded native read.
 */
template<int LoadUnroll=1, bool AllowFullPanel=false, int Threads=256, bool Prefetch=false>
__device__ __forceinline__ auto loadSparseHalfValues(
    const QwenSparseAttention& p, const std::int32_t* selected, int count,
    int logicalBegin, bool allVisible, int kvHead, int origin, int capacity, half2* tile)
{
    static_assert(!Prefetch || (AllowFullPanel && Threads==384),
                  "Only the admitted33 G6 value panel may prefetch");
    if constexpr (AllowFullPanel)
    {
        // Identity and sparse addressing specialize the shared body only after
        // the caller's original membership validation has completed.
        if (allVisible)
        {
            if (count == 32)
                return copySparseHalfValuesPanel<LoadUnroll, true, Threads, true, Prefetch>(p,selected,count,logicalBegin,kvHead,origin,capacity,tile);
            else
                return copySparseHalfValuesPanel<LoadUnroll, false, Threads, true, Prefetch>(p,selected,count,logicalBegin,kvHead,origin,capacity,tile);
        }
        if (count == 32)
        {
            return copySparseHalfValuesPanel<LoadUnroll, true, Threads, false, Prefetch>(p,selected,count,logicalBegin,kvHead,origin,capacity,tile);
        }
    }
    return copySparseHalfValuesPanel<LoadUnroll, false, Threads, false, Prefetch>(p,selected,count,logicalBegin,kvHead,origin,capacity,tile);
}

/**
 * @brief Publish one admitted cooperative value vector into its original LDS slot.
 * @param value Exact raw value retained in a fixed register-bank field.
 * @param vector Original cooperative vector index, proven in [0,1024).
 * @param tile The original shared V panel, after all K readers have retired.
 * @details Publication owns no barrier; the caller retains the original edge.
 */
__device__ __forceinline__ void publishSparseHalfValueVector(
    const SparseHalfVector& value, int vector, half2* tile)
{
    const int token = vector / 32, pair = (vector % 32) * 4;
    *reinterpret_cast<SparseHalfVector*>(tile + token * 128 + pair) = value;
}

/**
 * @brief Publish fixed G6 value fields after prior LDS readers retire.
 * @param prefetched Typed thread-private raw values retained by the corresponding prefetch.
 * @param tile The original shared panel after its prior readers have retired.
 * @details First and second fields cover every thread. Only the first256
 * threads own the third field; the others never load or publish that slot.
 * The original publication barrier remains the consumer edge before PV.
 */
__device__ __forceinline__ void publishSparseHalfValuePrefetch(
    const SparseHalfPanelPrefetch& prefetched, half2* tile)
{
    const int vector = int(threadIdx.x);
    publishSparseHalfValueVector(prefetched.first, vector, tile);
    publishSparseHalfValueVector(prefetched.second, vector + 384, tile);
    if (vector + 2 * 384 < 32 * 32)
        publishSparseHalfValueVector(prefetched.third, vector + 2 * 384, tile);
}

/**
 * @brief Accumulate one parity owner's value panel without changing half-FMA order.
 * @tparam FullTile True only after proving the original selected tile has 64 tokens.
 * @tparam TokenUnroll Physical PV scheduling width: original4 or phase33 width2.
 * @param probabilities Published 64-token probability row of this original head.
 * @param tile Published 32-token native FP16 value panel shared by this CTA.
 * @param chunk Original value-panel ordinal, zero or one within the 64-token tile.
 * @param lane Original 64-lane wave lane; its half-wave parity owns even or odd tokens.
 * @param count Original selected tile count in [0,64]; no padded token is read.
 * @param weighted Original four lane-private packed-half accumulators, borrowed.
 * @details Both instantiations share the same ascending token/coordinate body.
 * The full specialization omits only the impossible token-tail condition;
 * the partial specialization preserves every guard and signed-zero boundary.
 * The caller owns all LDS publication/retirement and this helper never fences.
 */
template<bool FullTile, int TokenUnroll=4>
__device__ __forceinline__ void accumulateSparseHalfValuePanel(
    const half* probabilities,const half2* tile,int chunk,int lane,int count,
    half2 (&weighted)[4])
{
    static_assert(TokenUnroll==2 || TokenUnroll==4,"Closed PV token scheduling width");
#pragma unroll(TokenUnroll)
    for (int token = 0; token < 16; ++token)
    {
        const int selected = 2 * token + lane / 32;
        // Partial tiles retain exactly the original real-token guard. Padded
        // +0 updates would change underflowed negative-zero half accumulators.
        if constexpr (!FullTile)
            if (chunk * 32 + selected >= count) continue;
        const half2 probability = __half2half2(probabilities[chunk * 32 + selected]);
#pragma unroll
        for (int coordinate = 0; coordinate < 4; ++coordinate)
            weighted[coordinate] = __hfma2(probability,
                tile[selected * 128 + (lane % 32) * 4 + coordinate], weighted[coordinate]);
    }
}

/**
 * @brief Admit the guard-free PV body only for an explicitly permitted full tile.
 * @tparam AllowFullTile True only for the explicit Parts33 producer.
 * @param probabilities Original head's published probability row.
 * @param tile Original published native value panel.
 * @param chunk Original panel ordinal, zero or one.
 * @param lane Original 64-lane wave lane and parity owner.
 * @param count Original tile count; only exactly 64 selects the full body.
 * @param weighted Borrowed original four packed-half accumulators.
 * @details This dispatch changes neither accumulator ownership nor operation
 * order. Production 8 always instantiates the guarded body. Partial/zero tiles
 * never enter the full body, and no host state or synchronization is consulted.
 */
template<bool AllowFullTile>
__device__ __forceinline__ void accumulateSparseHalfValues(
    const half* probabilities,const half2* tile,int chunk,int lane,int count,
    half2 (&weighted)[4])
{
    // This permission is true only for Parts33. Scheduling changes the load
    // window, never the ascending token/coordinate half-FMA dependencies.
    constexpr int TokenUnroll = AllowFullTile ? 2 : 4;
    if constexpr (AllowFullTile)
        if (count == 64)
        {
            accumulateSparseHalfValuePanel<true, TokenUnroll>(probabilities,tile,chunk,lane,count,weighted);
            return;
        }
    accumulateSparseHalfValuePanel<false, TokenUnroll>(probabilities,tile,chunk,lane,count,weighted);
}

/**
 * @brief Produce fixed batch-invariant FP16 tile streams over native sparse KV.
 * @tparam Transform Whether selected keys require the declared pre-RoPE transform.
 * @tparam Parts Fixed arithmetic streams: the 8-part or explicit phase33 program.
 * @details The phase33 program uses one 64-token virtual tile per nonempty part;
 * its original first recurrence, parity and publication are not simplified.
 * Its admitted selected extent fits 33 tiles, so each nonempty part executes
 * exactly once. The explicit trip count exposes that invariant to the compiler
 * without changing the literal recurrence or the production 8 stream traversal.
 * @param p Persistent original row, head, cache, selection and partial bindings.
 * @details The grid uses rows, intersected canonical head groups and Parts
 * streams. Groups own four heads for production 8 and six for the explicit phase33 program.
 * A64-token tile belongs to (tile_index moduloParts), independent of row capacity,
 * live M, head-shard width or scheduling. The two half-waves accumulate even
 * and odd PV tokens separately, then merge their FP32 totals in that fixed
 * order. Probability scaling by exactly1/128 bounds every32-term half chain
 * even for maximum finite FP16 values; numerator and denominator share this
 * scale. Inactive rows and unowned heads never publish storage. Empty streams
 * publish only zero-denominator metadata, leaving their payload unauthored.
 */
/**
 * @brief Shared post-rotary virtual-33 body parameterized by head-group width (6 or 12).
 * @tparam GroupHeads Canonical heads sharing one 64-token KV tile per CTA (6 or 12).
 * @details Preserves 100% bit-exact fdot2/shfl_xor/hfma2/online-rescale AND canonical G6
 * `firstConsumer` read-owner counters so `gpu_partials`, `observations`, and `output` are
 * byte-identical across G6 and G12 schedules as well as serial M=1 replay.
 */
template<int GroupHeads>
__device__ __forceinline__ void selectedAttentionFP16Tiles33PostRotaryBody(const QwenSparseAttention& p)
{
    static_assert(GroupHeads == 6 || GroupHeads == 12, "Virtual-33 post-rotary supports G6 or G12");
    constexpr int Parts = 33;
    // 1024-thread (16-wave, full 4 waves/SIMD on GFX9) 3-barrier 32 KB staged
    // schedule for post-rotary virtual-33 attention:
    // - Keeps all 16 waves/CU (2x HBM2 MSHRs, only 2 uint4 loads/thread for K and V)
    // - Stages ALL 32 KB of K (K0+K1) and ALL 32 KB of V (V0+V1) in tile4[2048],
    //   cutting barriers from 7 -> 3 on allVisible (8 -> 4 on sparse !allVisible)
    // - Issues V0+V1 immediately after Barrier #1 so 100% of V HBM2 latency hides
    //   behind BOTH QK0 AND QK1 AND Softmax (2x longer overlap window)
    // - GroupHeads=12 activates 12 of the 16 resident waves (40,704 B LDS <= 64 KiB),
    //   halving CTA count and HBM2 KV traffic on TP1/TP2 with 0 differing output bits.
    const auto r = replay(p.replay, p.row_capacity, p.token_capacity);
    const int row = int(blockIdx.x);
    if (row >= r.live_rows) return;
    const unsigned tid = threadIdx.x;
    const unsigned wave = tid >> 6;
    const unsigned lane = tid & 63u;
    const int gqa = p.gqa_group_size;
    const int sub = (gqa + GroupHeads - 1) / GroupHeads;
    const int firstSlot = (p.query_head_start / gqa) * sub + (p.query_head_start % gqa) / GroupHeads;
    const int slot = firstSlot + int(blockIdx.y);
    const int kvGroup = slot / sub;
    const int subIdx = slot % sub;
    const int group = kvGroup * gqa + subIdx * GroupHeads;
    const int groupEnd = min(group + GroupHeads, (kvGroup + 1) * gqa);
    const int globalHead = group + int(wave);
    const int head = globalHead - p.query_head_start;
    const bool owned = (wave < static_cast<unsigned>(GroupHeads)) && (globalHead < groupEnd) && (head >= 0) && (head < p.query_heads);
    const int kvHead = kvGroup - p.kv_head_start;
    const int total = p.selected_count[row];
    require(total > 0 && total <= QwenSparseSelected);
    const int visible = r.prefix_tokens + row + 1;
    const bool allVisible = (total == visible);
    const int first = int(blockIdx.z) * 64;
    if (first >= total)
    {
        if (owned && lane == 0u)
        {
            auto& partial = p.gpu_partials[(std::size_t(row) * p.query_heads + head) * Parts + blockIdx.z];
            partial.maximum = -INFINITY;
            partial.denominator = 0.0f;
            partial.key_elements = partial.value_elements = 0;
        }
        return;
    }
    int origin = 0, capacity = 0;
    require(detail::resolveMapping(p.kv, r, row, p.token_capacity, origin, capacity));
    const int count = min(64, total - first);
    const auto* indices = p.selected + std::size_t(row) * QwenSparseSelected;

    using NativePair = _Float16 __attribute__((ext_vector_type(2)));
    auto ldsJoin = [] __device__ () __attribute__((always_inline)) {
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
        __syncthreads();
#endif
    };
    auto zeroVec = [] __device__ () __attribute__((always_inline)) -> SparseHalfVector {
        SparseHalfVector v;
        const half2 z = __float2half2_rn(0.0f);
        v.pairs[0] = z; v.pairs[1] = z; v.pairs[2] = z; v.pairs[3] = z;
        return v;
    };
    auto readG4 = [] __device__ (const void* ptr) __attribute__((always_inline)) -> SparseHalfVector {
#if defined(__HIP_DEVICE_COMPILE__)
        using RawG4 = unsigned int __attribute__((ext_vector_type(4)));
        const auto* src = reinterpret_cast<const RawG4 __attribute__((address_space(1)))*>(
            reinterpret_cast<std::uintptr_t>(ptr));
        return __builtin_bit_cast(SparseHalfVector, *src);
#else
        return *reinterpret_cast<const SparseHalfVector*>(ptr);
#endif
    };
    auto writeF2 = [] __device__ (float* ptr, float x, float y) __attribute__((always_inline)) {
#if defined(__HIP_DEVICE_COMPILE__)
        using RawF2 = float __attribute__((ext_vector_type(2)));
        auto* dst = reinterpret_cast<RawF2 __attribute__((address_space(1)))*>(
            reinterpret_cast<std::uintptr_t>(ptr));
        *dst = RawF2{x, y};
#else
        ptr[0] = x;
        ptr[1] = y;
#endif
    };

    // 36,864 B (G6) or 40,704 B (G12) total LDS (both fit in 64 KiB CU LDS at 1 CTA/CU).
    __shared__ __align__(16) half2 queries[GroupHeads][128];
    __shared__ __align__(16) SparseHalfVector tile4[2048];
    __shared__ __align__(16) half probabilities[GroupHeads][64];
    __shared__ __align__(16) int phys_rows[64];

    // Start L2-hot query loads FIRST on active head waves so K0/K1 overlap Q conversion.
    float q0x = 0.0f, q0y = 0.0f, q1x = 0.0f, q1y = 0.0f;
    if (owned)
    {
#if defined(__HIP_DEVICE_COMPILE__)
        const auto* q_head = reinterpret_cast<const float __attribute__((address_space(1)))*>(
            reinterpret_cast<std::uintptr_t>(
                p.query + (std::size_t(row) * p.query_heads + head) * 256u));
#else
        const float* q_head = p.query + (std::size_t(row) * p.query_heads + head) * 256u;
#endif
        q0x = q_head[lane * 2u + 0u];
        q0y = q_head[lane * 2u + 1u];
        q1x = q_head[(lane + 64u) * 2u + 0u];
        q1y = q_head[(lane + 64u) * 2u + 1u];
    }

    if (tid < static_cast<unsigned>(count))
    {
        if (allVisible)
        {
            if (blockIdx.y == 0u)
                require(indices[first + int(tid)] == first + int(tid));
        }
        else
        {
            const int logical = indices[first + int(tid)];
            require(logical >= 0 && logical < visible &&
                (first + int(tid) == 0 || logical > indices[first + int(tid) - 1]));
            phys_rows[tid] = detail::physicalRow(logical, origin, capacity);
        }
    }

    const unsigned k_tok = tid >> 4;
    const unsigned k_cv = tid & 15u;
    const unsigned k_lds_idx = (k_tok << 4) | (k_cv ^ (k_tok & 7u));
    const unsigned char* k_base = static_cast<const unsigned char*>(p.kv.keys.data) +
        std::size_t(kvHead) * p.kv.keys.head_stride_bytes + std::size_t(k_cv) * 16u;
    const std::size_t k_stride = p.kv.keys.token_stride_bytes;
    SparseHalfVector k0_raw = zeroVec(), k1_raw = zeroVec();

    if (allVisible)
    {
        if (count == 64 || int(k_tok) < count)
        {
            const int phys = detail::physicalRow(first + int(k_tok), origin, capacity);
            const unsigned char* ptr = k_base + std::size_t(phys) * k_stride;
            k0_raw = readG4(ptr);
            k1_raw = readG4(ptr + 256u);
        }
    }
    else
    {
        ldsJoin();
        if (count == 64 || int(k_tok) < count)
        {
            const int phys = phys_rows[k_tok];
            const unsigned char* ptr = k_base + std::size_t(phys) * k_stride;
            k0_raw = readG4(ptr);
            k1_raw = readG4(ptr + 256u);
        }
    }

    if (wave < static_cast<unsigned>(GroupHeads))
    {
        const half2 q0 = owned ? __floats2half2_rn(q0x * 0.0625f, q0y * 0.0625f) : __float2half2_rn(0.0f);
        const half2 q1 = owned ? __floats2half2_rn(q1x * 0.0625f, q1y * 0.0625f) : __float2half2_rn(0.0f);
        queries[wave][lane] = q0;
        queries[wave][lane + 64u] = q1;
    }
    tile4[k_lds_idx] = k0_raw;
    tile4[1024u + k_lds_idx] = k1_raw;
    ldsJoin();

    const unsigned v_tok = tid >> 5;
    const unsigned v_cv = tid & 31u;
    const unsigned char* v_base = static_cast<const unsigned char*>(p.kv.values.data) +
        std::size_t(kvHead) * p.kv.values.head_stride_bytes + std::size_t(v_cv) * 16u;
    const std::size_t v_stride = p.kv.values.token_stride_bytes;
    SparseHalfVector v0_raw = zeroVec(), v1_raw = zeroVec();
    if (count == 64)
    {
        const int p0 = allVisible ? detail::physicalRow(first + int(v_tok), origin, capacity) : phys_rows[v_tok];
        const int p1 = allVisible ? detail::physicalRow(first + 32 + int(v_tok), origin, capacity) : phys_rows[32u + v_tok];
        v0_raw = readG4(v_base + std::size_t(p0) * v_stride);
        v1_raw = readG4(v_base + std::size_t(p1) * v_stride);
    }
    else
    {
        if (int(v_tok) < count)
        {
            const int p0 = allVisible ? detail::physicalRow(first + int(v_tok), origin, capacity) : phys_rows[v_tok];
            v0_raw = readG4(v_base + std::size_t(p0) * v_stride);
        }
        if (32 + int(v_tok) < count)
        {
            const int p1 = allVisible ? detail::physicalRow(first + 32 + int(v_tok), origin, capacity) : phys_rows[32u + v_tok];
            v1_raw = readG4(v_base + std::size_t(p1) * v_stride);
        }
    }

    float tileMaximum = 0.0f, tileDenominator = 0.0f;
    if (owned)
    {
        float score = 0.0f;
        const unsigned k_xor = lane & 7u;
        const unsigned k_row_base = lane << 4;
        const half2* q_row = queries[wave];
#pragma unroll
        for (unsigned cv = 0u; cv < 16u; ++cv)
        {
            const SparseHalfVector kv = tile4[k_row_base | (cv ^ k_xor)];
            score = __builtin_amdgcn_fdot2(__builtin_bit_cast(NativePair, q_row[cv * 4u + 0u]),
                __builtin_bit_cast(NativePair, kv.pairs[0]), score, false);
            score = __builtin_amdgcn_fdot2(__builtin_bit_cast(NativePair, q_row[cv * 4u + 1u]),
                __builtin_bit_cast(NativePair, kv.pairs[1]), score, false);
            score = __builtin_amdgcn_fdot2(__builtin_bit_cast(NativePair, q_row[cv * 4u + 2u]),
                __builtin_bit_cast(NativePair, kv.pairs[2]), score, false);
            score = __builtin_amdgcn_fdot2(__builtin_bit_cast(NativePair, q_row[cv * 4u + 3u]),
                __builtin_bit_cast(NativePair, kv.pairs[3]), score, false);
        }
        const half2* q_row1 = q_row + 64u;
#pragma unroll
        for (unsigned cv = 0u; cv < 16u; ++cv)
        {
            const SparseHalfVector kv = tile4[1024u + (k_row_base | (cv ^ k_xor))];
            score = __builtin_amdgcn_fdot2(__builtin_bit_cast(NativePair, q_row1[cv * 4u + 0u]),
                __builtin_bit_cast(NativePair, kv.pairs[0]), score, false);
            score = __builtin_amdgcn_fdot2(__builtin_bit_cast(NativePair, q_row1[cv * 4u + 1u]),
                __builtin_bit_cast(NativePair, kv.pairs[1]), score, false);
            score = __builtin_amdgcn_fdot2(__builtin_bit_cast(NativePair, q_row1[cv * 4u + 2u]),
                __builtin_bit_cast(NativePair, kv.pairs[2]), score, false);
            score = __builtin_amdgcn_fdot2(__builtin_bit_cast(NativePair, q_row1[cv * 4u + 3u]),
                __builtin_bit_cast(NativePair, kv.pairs[3]), score, false);
        }
        if (int(lane) >= count) score = -INFINITY;
        tileMaximum = score;
#pragma unroll
        for (int distance = 32; distance; distance /= 2)
            tileMaximum = fmaxf(tileMaximum, __shfl_xor(tileMaximum, distance, 64));
        const float exponential = int(lane) < count ? expf(score - tileMaximum) : 0.0f;
        probabilities[wave][lane] = __float2half_rn(exponential * 0x1p-7f);
        tileDenominator = exponential;
#pragma unroll
        for (int distance = 32; distance; distance /= 2)
            tileDenominator += __shfl_xor(tileDenominator, distance, 64);
        tileDenominator *= 0x1p-7f;
    }
    ldsJoin();

    tile4[tid] = v0_raw;
    tile4[1024u + tid] = v1_raw;
    ldsJoin();

    if (owned)
    {
        half2 weighted[4];
#pragma unroll
        for (auto& value : weighted) value = __float2half2_rn(0.0f);
        const unsigned lane32 = lane & 31u;
        const unsigned parity = lane >> 5;
        if (count == 64)
        {
#pragma unroll 4
            for (unsigned t = 0u; t < 32u; ++t)
            {
                const unsigned sel = (t << 1) | parity;
                const half2 prob = __half2half2(probabilities[wave][sel]);
                const SparseHalfVector vv = tile4[(sel << 5) | lane32];
                weighted[0] = __hfma2(prob, vv.pairs[0], weighted[0]);
                weighted[1] = __hfma2(prob, vv.pairs[1], weighted[1]);
                weighted[2] = __hfma2(prob, vv.pairs[2], weighted[2]);
                weighted[3] = __hfma2(prob, vv.pairs[3], weighted[3]);
            }
        }
        else
        {
#pragma unroll 2
            for (unsigned t = 0u; t < 32u; ++t)
            {
                const unsigned sel = (t << 1) | parity;
                if (int(sel) >= count) continue;
                const half2 prob = __half2half2(probabilities[wave][sel]);
                const SparseHalfVector vv = tile4[(sel << 5) | lane32];
                weighted[0] = __hfma2(prob, vv.pairs[0], weighted[0]);
                weighted[1] = __hfma2(prob, vv.pairs[1], weighted[1]);
                weighted[2] = __hfma2(prob, vv.pairs[2], weighted[2]);
                weighted[3] = __hfma2(prob, vv.pairs[3], weighted[3]);
            }
        }

        float maximum = -INFINITY, denominator = 0.0f;
        float2 totals[4]{};
        const float nextMaximum = fmaxf(maximum, tileMaximum);
        const auto scales = sparseHalfOnlineScales(maximum, tileMaximum, denominator, nextMaximum);
        const float previousScale = scales.previous;
        const float tileScale = scales.tile;
#pragma unroll
        for (int coordinate = 0; coordinate < 4; ++coordinate)
        {
            const float2 value = __half22float2(weighted[coordinate]);
            totals[coordinate].x = fmaf(totals[coordinate].x, previousScale, value.x * tileScale);
            totals[coordinate].y = fmaf(totals[coordinate].y, previousScale, value.y * tileScale);
        }
        denominator = fmaf(denominator, previousScale, tileDenominator * tileScale);
        maximum = nextMaximum;

        static_assert(offsetof(QwenSparseAttentionPartial, weighted) % 8u == 0u &&
                      sizeof(QwenSparseAttentionPartial) % 8u == 0u,
                      "QwenSparseAttentionPartial::weighted must be 8-byte aligned");
        auto& partial = p.gpu_partials[(std::size_t(row) * p.query_heads + head) * Parts + blockIdx.z];
#pragma unroll
        for (int coordinate = 0; coordinate < 4; ++coordinate)
        {
            const float otherX = __shfl_xor(totals[coordinate].x, 32, 64);
            const float otherY = __shfl_xor(totals[coordinate].y, 32, 64);
            if (lane < 32u)
            {
                writeF2(&partial.weighted[(lane * 4u + static_cast<unsigned>(coordinate)) * 2u],
                        totals[coordinate].x + otherX,
                        totals[coordinate].y + otherY);
            }
        }
        if (lane == 0u)
        {
            writeF2(&partial.maximum, maximum, denominator);
            const int globalHead = group + int(wave);
            const int g6Start = (globalHead / 6) * 6;
            const bool firstConsumer = (globalHead == max(g6Start, p.query_head_start));
            partial.key_elements = firstConsumer ? count * 256 : 0;
            partial.value_elements = firstConsumer ? count * 256 : 0;
        }
    }
}

/** @brief Full 12-head shared-KV virtual-33 producer for TP1/TP2 grouped verification. */
__global__ __launch_bounds__(1024, 1)
void selectedAttentionFP16Tiles33G12(QwenSparseAttention p)
{
    selectedAttentionFP16Tiles33PostRotaryBody<12>(p);
}

/**
 * @brief 512-thread (`8`-wave), 3-CTA/CU (`V <= 40`, `19,712 B` LDS) post-rotary FP16
 *        virtual-33 producer for grouped (`M >= 2`) decode/verify.
 *
 * Uses 8 waves/CTA (6 active query-head waves + 2 cooperative loader waves -> balanced 2 waves/SIMD),
 * 19,712 B LDS (`3 * 19,712 = 59,136 B <= 65,536 B`), and `<= 40` VGPRs with 0 B spills on both
 * `gfx906` and `gfx1100` so 3 CTAs reside concurrently per CU (`180` concurrent CTAs and `24` waves/CU
 * on MI50 — `+50%` latency hiding over the 2-CTA/CU schedule on sparse 64K KV gathers). Eliminates
 * Barrier #1 (`8 -> 7` barriers) by resolving `K0` physical rows directly from `indices` in parallel
 * with `phys_rows[64]` population & validation, keeps `K1`/`V0`/`V1` prefetched behind `QK0`/`QK1`/`PV0`,
 * uses `#pragma unroll 2` to cap peak VGPR live ranges at `<= 40`, and writes `partial.weighted` via
 * alignment-safe `alignas(8)` 16-byte stores.
 *
 * Preserves 100% bit-exact (`memcmp == 0`) `gpu_partials`, `observations`, and `output` against
 * serial `M=1` `selectedAttentionFP16Tiles<false, 33>` and `selectedAttentionFP16Tiles33G12` across
 * both dense causal (`allVisible`) and ranked sparse (`> 2048`) contexts, arbitrary head slices,
 * ring wrap, and shrinking/empty replays.
 */
__global__ __launch_bounds__(512, 3)
void selectedAttentionFP16Tiles33_512T(QwenSparseAttention p)
{
    constexpr int Parts = 33;
    constexpr int GroupHeads = 6;
    using NativePair = _Float16 __attribute__((ext_vector_type(2)));

    const auto r = replay(p.replay, p.row_capacity, p.token_capacity);
#if defined(__HIP_DEVICE_COMPILE__)
    const int row = __builtin_amdgcn_readfirstlane(int(blockIdx.x));
    const int live_rows = __builtin_amdgcn_readfirstlane(r.live_rows);
#else
    const int row = int(blockIdx.x);
    const int live_rows = r.live_rows;
#endif
    if (row >= live_rows) return;
    const unsigned tid = threadIdx.x;
    const unsigned wave = tid >> 6;
    const unsigned lane = tid & 63u;
#if defined(__HIP_DEVICE_COMPILE__)
    const int gqa = __builtin_amdgcn_readfirstlane(p.gqa_group_size);
    const int sub = __builtin_amdgcn_readfirstlane((gqa + GroupHeads - 1) / GroupHeads);
    const int firstSlot = __builtin_amdgcn_readfirstlane((p.query_head_start / gqa) * sub + (p.query_head_start % gqa) / GroupHeads);
    const int slot = __builtin_amdgcn_readfirstlane(firstSlot + int(blockIdx.y));
    const int kvGroup = __builtin_amdgcn_readfirstlane(slot / sub);
    const int subIdx = __builtin_amdgcn_readfirstlane(slot % sub);
    const int group = __builtin_amdgcn_readfirstlane(kvGroup * gqa + subIdx * GroupHeads);
    const int groupEnd = __builtin_amdgcn_readfirstlane(min(group + GroupHeads, (kvGroup + 1) * gqa));
    const int kvHead = __builtin_amdgcn_readfirstlane(kvGroup - p.kv_head_start);
    const int total = __builtin_amdgcn_readfirstlane(p.selected_count[row]);
    const int visible = __builtin_amdgcn_readfirstlane(r.prefix_tokens + row + 1);
    const int first = __builtin_amdgcn_readfirstlane(int(blockIdx.z) * 64);
#else
    const int gqa = p.gqa_group_size;
    const int sub = (gqa + GroupHeads - 1) / GroupHeads;
    const int firstSlot = (p.query_head_start / gqa) * sub + (p.query_head_start % gqa) / GroupHeads;
    const int slot = firstSlot + int(blockIdx.y);
    const int kvGroup = slot / sub;
    const int subIdx = slot % sub;
    const int group = kvGroup * gqa + subIdx * GroupHeads;
    const int groupEnd = min(group + GroupHeads, (kvGroup + 1) * gqa);
    const int kvHead = kvGroup - p.kv_head_start;
    const int total = p.selected_count[row];
    const int visible = r.prefix_tokens + row + 1;
    const int first = int(blockIdx.z) * 64;
#endif
    const int globalHead = group + int(wave);
    const int head = globalHead - p.query_head_start;
    const bool owned = (wave < static_cast<unsigned>(GroupHeads)) && (globalHead < groupEnd) && (head >= 0) && (head < p.query_heads);
    require(total > 0 && total <= QwenSparseSelected);
    const bool allVisible = (total == visible);
    if (first >= total)
    {
        if (owned && lane == 0u)
        {
            auto& partial = p.gpu_partials[(std::size_t(row) * p.query_heads + head) * Parts + blockIdx.z];
            partial.maximum = -INFINITY;
            partial.denominator = 0.0f;
            partial.key_elements = partial.value_elements = 0;
        }
        return;
    }
    int origin = 0, capacity = 0;
    require(detail::resolveMapping(p.kv, r, row, p.token_capacity, origin, capacity));
#if defined(__HIP_DEVICE_COMPILE__)
    origin = __builtin_amdgcn_readfirstlane(origin);
    capacity = __builtin_amdgcn_readfirstlane(capacity);
    const int count = __builtin_amdgcn_readfirstlane(min(64, total - first));
#else
    const int count = min(64, total - first);
#endif
    const auto* indices = p.selected + std::size_t(row) * QwenSparseSelected;

    auto ldsJoin = [] __device__ () __attribute__((always_inline)) {
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
        __syncthreads();
#endif
    };
    auto zeroVec = [] __device__ () __attribute__((always_inline)) -> SparseHalfVector {
        SparseHalfVector v;
        const half2 z = __float2half2_rn(0.0f);
        v.pairs[0] = z; v.pairs[1] = z; v.pairs[2] = z; v.pairs[3] = z;
        return v;
    };
    auto readG4 = [] __device__ (const void* ptr) __attribute__((always_inline)) -> SparseHalfVector {
#if defined(__HIP_DEVICE_COMPILE__)
        using RawG4 = unsigned int __attribute__((ext_vector_type(4)));
        const auto* src = reinterpret_cast<const RawG4 __attribute__((address_space(1)))*>(
            reinterpret_cast<std::uintptr_t>(ptr));
        return __builtin_bit_cast(SparseHalfVector, *src);
#else
        return *reinterpret_cast<const SparseHalfVector*>(ptr);
#endif
    };
    auto readF2 = [] __device__ (const float* ptr) __attribute__((always_inline)) -> float2 {
#if defined(__HIP_DEVICE_COMPILE__)
        using RawF2 = float __attribute__((ext_vector_type(2)));
        const auto* src = reinterpret_cast<const RawF2 __attribute__((address_space(1)))*>(
            reinterpret_cast<std::uintptr_t>(ptr));
        const RawF2 v = *src;
        return make_float2(v[0], v[1]);
#else
        return make_float2(ptr[0], ptr[1]);
#endif
    };
    auto writeF2 = [] __device__ (float* ptr, float x, float y) __attribute__((always_inline)) {
#if defined(__HIP_DEVICE_COMPILE__)
        using RawF2 = float __attribute__((ext_vector_type(2)));
        auto* dst = reinterpret_cast<RawF2 __attribute__((address_space(1)))*>(
            reinterpret_cast<std::uintptr_t>(ptr));
        *dst = RawF2{x, y};
#else
        ptr[0] = x;
        ptr[1] = y;
#endif
    };

    // 19,712 B total LDS (`3 * 19,712 = 59,136 B <= 65,536 B` -> 3 CTAs/CU on gfx906 when V <= 40).
    // Queries die after QK1; pre-splatted half2 probabilities reuse the same union bank for PV.
    __shared__ __align__(16) SparseHalfVector tile[1024];
    __shared__ __align__(16) union
    {
        half2 queries[GroupHeads][128];
        half2 probabilities[GroupHeads][64];
    } qp;
    __shared__ __align__(16) int phys_rows[64];

    float2 q0 = make_float2(0.0f, 0.0f), q1 = make_float2(0.0f, 0.0f);
    if (owned)
    {
        const float* q_head = p.query + (std::size_t(row) * p.query_heads + head) * 256u;
        q0 = readF2(q_head + lane * 2u);
        q1 = readF2(q_head + (lane + 64u) * 2u);
    }

    if (tid < static_cast<unsigned>(count))
    {
        if (allVisible)
        {
            if (blockIdx.y == 0u)
                require(indices[first + int(tid)] == first + int(tid));
        }
        else
        {
            const int logical = indices[first + int(tid)];
            require(logical >= 0 && logical < visible &&
                (first + int(tid) == 0 || logical > indices[first + int(tid) - 1]));
            phys_rows[tid] = detail::physicalRow(logical, origin, capacity);
        }
    }

    const unsigned char* kBase = static_cast<const unsigned char*>(p.kv.keys.data) +
        std::size_t(kvHead) * p.kv.keys.head_stride_bytes;
    const unsigned char* vBase = static_cast<const unsigned char*>(p.kv.values.data) +
        std::size_t(kvHead) * p.kv.values.head_stride_bytes;
    const std::size_t kStride = p.kv.keys.token_stride_bytes;
    const std::size_t vStride = p.kv.values.token_stride_bytes;

    // 7-bar schedule: resolve K0/K1 physical rows directly from L1D-cached `indices` in parallel with
    // `phys_rows[64]` population & validation (eliminates Barrier #1 before K0; `phys_rows` is synced
    // by the existing K0->QK0 barrier well before V0 consumes it).
    const unsigned k_tok = tid >> 4;
    const unsigned k_cv = tid & 15u;
    const bool validA = (count == 64 || int(k_tok) < count);
    const bool validB = (count == 64 || int(k_tok + 32u) < count);
    int physA = 0, physB = 0;
    if (validA)
    {
        const int logicalA = allVisible ? (first + int(k_tok)) : indices[first + int(k_tok)];
        require(logicalA >= 0 && logicalA < visible);
        physA = detail::physicalRow(logicalA, origin, capacity);
    }
    if (validB)
    {
        const int logicalB = allVisible ? (first + int(k_tok + 32u)) : indices[first + int(k_tok + 32u)];
        require(logicalB >= 0 && logicalB < visible);
        physB = detail::physicalRow(logicalB, origin, capacity);
    }
    SparseHalfVector ka = validA ? readG4(kBase + std::size_t(physA) * kStride + std::size_t(k_cv) * 16u) : zeroVec();
    SparseHalfVector kb = validB ? readG4(kBase + std::size_t(physB) * kStride + std::size_t(k_cv) * 16u) : zeroVec();
    if (owned)
    {
        qp.queries[wave][lane] = __floats2half2_rn(q0.x * 0.0625f, q0.y * 0.0625f);
        qp.queries[wave][lane + 64u] = __floats2half2_rn(q1.x * 0.0625f, q1.y * 0.0625f);
    }
    tile[(k_tok << 4) | (k_cv ^ (k_tok & 7u))] = ka;
    tile[((k_tok + 32u) << 4) | (k_cv ^ ((k_tok + 32u) & 7u))] = kb;
    ldsJoin();

    // Prefetch K1 while QK0 consumes K0 from LDS.
    ka = validA ? readG4(kBase + std::size_t(physA) * kStride + std::size_t(k_cv) * 16u + 256u) : zeroVec();
    kb = validB ? readG4(kBase + std::size_t(physB) * kStride + std::size_t(k_cv) * 16u + 256u) : zeroVec();

    float score = 0.0f;
    const unsigned k_xor = lane & 7u;
    const unsigned k_row_base = lane << 4;
    if (owned)
    {
#pragma unroll 2
        for (unsigned cv = 0u; cv < 16u; ++cv)
        {
            const SparseHalfVector kv = tile[k_row_base | (cv ^ k_xor)];
            const SparseHalfVector qv = *reinterpret_cast<const SparseHalfVector*>(&qp.queries[wave][cv * 4u]);
            score = __builtin_amdgcn_fdot2(__builtin_bit_cast(NativePair, qv.pairs[0]), __builtin_bit_cast(NativePair, kv.pairs[0]), score, false);
            score = __builtin_amdgcn_fdot2(__builtin_bit_cast(NativePair, qv.pairs[1]), __builtin_bit_cast(NativePair, kv.pairs[1]), score, false);
            score = __builtin_amdgcn_fdot2(__builtin_bit_cast(NativePair, qv.pairs[2]), __builtin_bit_cast(NativePair, kv.pairs[2]), score, false);
            score = __builtin_amdgcn_fdot2(__builtin_bit_cast(NativePair, qv.pairs[3]), __builtin_bit_cast(NativePair, kv.pairs[3]), score, false);
        }
    }
    ldsJoin();

    tile[(k_tok << 4) | (k_cv ^ (k_tok & 7u))] = ka;
    tile[((k_tok + 32u) << 4) | (k_cv ^ ((k_tok + 32u) & 7u))] = kb;
    ldsJoin();

    // Prefetch V0 (tokens 0..31) while QK1 + Softmax execute.
    const unsigned v_tok = tid >> 5;
    const unsigned v_cv = tid & 31u;
    const unsigned char* vColBase = vBase + std::size_t(v_cv) * 16u;
    ka = (count == 64 || int(v_tok) < count)
        ? readG4(vColBase + std::size_t(allVisible ? detail::physicalRow(first + int(v_tok), origin, capacity) : phys_rows[v_tok]) * vStride)
        : zeroVec();
    kb = (count == 64 || int(v_tok + 16u) < count)
        ? readG4(vColBase + std::size_t(allVisible ? detail::physicalRow(first + int(v_tok + 16u), origin, capacity) : phys_rows[v_tok + 16u]) * vStride)
        : zeroVec();

    float tileMaximum = 0.0f, tileDenominator = 0.0f;
    half2 myProb = __float2half2_rn(0.0f);
    if (owned)
    {
#pragma unroll 2
        for (unsigned cv = 0u; cv < 16u; ++cv)
        {
            const SparseHalfVector kv = tile[k_row_base | (cv ^ k_xor)];
            const SparseHalfVector qv = *reinterpret_cast<const SparseHalfVector*>(&qp.queries[wave][64u + cv * 4u]);
            score = __builtin_amdgcn_fdot2(__builtin_bit_cast(NativePair, qv.pairs[0]), __builtin_bit_cast(NativePair, kv.pairs[0]), score, false);
            score = __builtin_amdgcn_fdot2(__builtin_bit_cast(NativePair, qv.pairs[1]), __builtin_bit_cast(NativePair, kv.pairs[1]), score, false);
            score = __builtin_amdgcn_fdot2(__builtin_bit_cast(NativePair, qv.pairs[2]), __builtin_bit_cast(NativePair, kv.pairs[2]), score, false);
            score = __builtin_amdgcn_fdot2(__builtin_bit_cast(NativePair, qv.pairs[3]), __builtin_bit_cast(NativePair, kv.pairs[3]), score, false);
        }
        if (int(lane) >= count) score = -INFINITY;
        tileMaximum = score;
#pragma unroll
        for (int distance = 32; distance; distance /= 2)
            tileMaximum = fmaxf(tileMaximum, __shfl_xor(tileMaximum, distance, 64));
        const float exponential = int(lane) < count ? expf(score - tileMaximum) : 0.0f;
        myProb = __half2half2(__float2half_rn(exponential * 0x1p-7f));
        tileDenominator = exponential;
#pragma unroll
        for (int distance = 32; distance; distance /= 2)
            tileDenominator += __shfl_xor(tileDenominator, distance, 64);
        tileDenominator *= 0x1p-7f;
    }
    ldsJoin(); // Retire K1 and queries readers before reusing both banks for V0 and probabilities.

    tile[tid] = ka;
    tile[512u + tid] = kb;
    if (owned) qp.probabilities[wave][lane] = myProb;
    ldsJoin();

    // Prefetch V1 (tokens 32..63) while PV0 consumes V0.
    ka = zeroVec();
    kb = zeroVec();
    if (count > 32)
    {
        if (count == 64 || int(32u + v_tok) < count)
            ka = readG4(vColBase + std::size_t(allVisible ? detail::physicalRow(first + int(32u + v_tok), origin, capacity) : phys_rows[32u + v_tok]) * vStride);
        if (count == 64 || int(48u + v_tok) < count)
            kb = readG4(vColBase + std::size_t(allVisible ? detail::physicalRow(first + int(48u + v_tok), origin, capacity) : phys_rows[48u + v_tok]) * vStride);
    }

    half2 weighted[4];
#pragma unroll
    for (auto& value : weighted) value = __float2half2_rn(0.0f);
    const unsigned lane32 = lane & 31u;
    const unsigned parity = lane >> 5;
    if (owned)
    {
        if (count >= 32)
        {
#pragma unroll 2
            for (unsigned t = 0u; t < 16u; ++t)
            {
                const unsigned sel = (t << 1) | parity;
                const half2 prob = qp.probabilities[wave][sel];
                const SparseHalfVector vv = tile[(sel << 5) | lane32];
                weighted[0] = __hfma2(prob, vv.pairs[0], weighted[0]);
                weighted[1] = __hfma2(prob, vv.pairs[1], weighted[1]);
                weighted[2] = __hfma2(prob, vv.pairs[2], weighted[2]);
                weighted[3] = __hfma2(prob, vv.pairs[3], weighted[3]);
            }
        }
        else
        {
            for (unsigned t = 0u; t < 16u; ++t)
            {
                const unsigned sel = (t << 1) | parity;
                if (int(sel) >= count) continue;
                const half2 prob = qp.probabilities[wave][sel];
                const SparseHalfVector vv = tile[(sel << 5) | lane32];
                weighted[0] = __hfma2(prob, vv.pairs[0], weighted[0]);
                weighted[1] = __hfma2(prob, vv.pairs[1], weighted[1]);
                weighted[2] = __hfma2(prob, vv.pairs[2], weighted[2]);
                weighted[3] = __hfma2(prob, vv.pairs[3], weighted[3]);
            }
        }
    }
    if (count > 32)
    {
        ldsJoin();
        tile[tid] = ka;
        tile[512u + tid] = kb;
        ldsJoin();
        if (owned)
        {
            if (count == 64)
            {
#pragma unroll 2
                for (unsigned t = 0u; t < 16u; ++t)
                {
                    const unsigned sel = (t << 1) | parity;
                    const half2 prob = qp.probabilities[wave][32u + sel];
                    const SparseHalfVector vv = tile[(sel << 5) | lane32];
                    weighted[0] = __hfma2(prob, vv.pairs[0], weighted[0]);
                    weighted[1] = __hfma2(prob, vv.pairs[1], weighted[1]);
                    weighted[2] = __hfma2(prob, vv.pairs[2], weighted[2]);
                    weighted[3] = __hfma2(prob, vv.pairs[3], weighted[3]);
                }
            }
            else
            {
                for (unsigned t = 0u; t < 16u; ++t)
                {
                    const unsigned sel = (t << 1) | parity;
                    if (int(32u + sel) >= count) continue;
                    const half2 prob = qp.probabilities[wave][32u + sel];
                    const SparseHalfVector vv = tile[(sel << 5) | lane32];
                    weighted[0] = __hfma2(prob, vv.pairs[0], weighted[0]);
                    weighted[1] = __hfma2(prob, vv.pairs[1], weighted[1]);
                    weighted[2] = __hfma2(prob, vv.pairs[2], weighted[2]);
                    weighted[3] = __hfma2(prob, vv.pairs[3], weighted[3]);
                }
            }
        }
    }

    if (owned)
    {
        float maximum = -INFINITY, denominator = 0.0f;
        float2 totals[4]{};
        const float nextMaximum = fmaxf(maximum, tileMaximum);
        const auto scales = sparseHalfOnlineScales(maximum, tileMaximum, denominator, nextMaximum);
        const float previousScale = scales.previous;
        const float tileScale = scales.tile;
#pragma unroll
        for (int coordinate = 0; coordinate < 4; ++coordinate)
        {
            const float2 value = __half22float2(weighted[coordinate]);
            totals[coordinate].x = fmaf(totals[coordinate].x, previousScale, value.x * tileScale);
            totals[coordinate].y = fmaf(totals[coordinate].y, previousScale, value.y * tileScale);
        }
        denominator = fmaf(denominator, previousScale, tileDenominator * tileScale);
        maximum = nextMaximum;

        static_assert(offsetof(QwenSparseAttentionPartial, weighted) % 8u == 0u &&
                      sizeof(QwenSparseAttentionPartial) % 8u == 0u,
                      "QwenSparseAttentionPartial::weighted must be 8-byte aligned");
        auto& partial = p.gpu_partials[(std::size_t(row) * p.query_heads + head) * Parts + blockIdx.z];
        struct alignas(8) PartialF4 { float x, y, z, w; };
        const float o0x = totals[0].x + __shfl_xor(totals[0].x, 32, 64);
        const float o0y = totals[0].y + __shfl_xor(totals[0].y, 32, 64);
        const float o1x = totals[1].x + __shfl_xor(totals[1].x, 32, 64);
        const float o1y = totals[1].y + __shfl_xor(totals[1].y, 32, 64);
        const float o2x = totals[2].x + __shfl_xor(totals[2].x, 32, 64);
        const float o2y = totals[2].y + __shfl_xor(totals[2].y, 32, 64);
        const float o3x = totals[3].x + __shfl_xor(totals[3].x, 32, 64);
        const float o3y = totals[3].y + __shfl_xor(totals[3].y, 32, 64);
        if (lane < 32u)
        {
            auto* dst = reinterpret_cast<PartialF4*>(&partial.weighted[lane * 8u]);
            dst[0] = PartialF4{o0x, o0y, o1x, o1y};
            dst[1] = PartialF4{o2x, o2y, o3x, o3y};
        }
        if (lane == 0u)
        {
            writeF2(&partial.maximum, maximum, denominator);
            const int globalHead = group + int(wave);
            const int g6Start = (globalHead / 6) * 6;
            const bool firstConsumer = (globalHead == max(g6Start, p.query_head_start));
            partial.key_elements = firstConsumer ? count * 256 : 0;
            partial.value_elements = firstConsumer ? count * 256 : 0;
        }
    }
}

template<bool Transform,int Parts=QwenSparsePartitions>
__global__ __launch_bounds__((Parts == 33 && !Transform) ? 1024 : (64 * (Parts == 33 ? 6 : 4)), (Parts == 33 && !Transform) ? 1 : 2)
void selectedAttentionFP16Tiles(QwenSparseAttention p)
{
    static_assert(Parts==8 || Parts==33,"Closed FP16 partition program");
    if constexpr (Parts == 33 && !Transform)
    {
        selectedAttentionFP16Tiles33PostRotaryBody<6>(p);
    }
    else
    {
    // Each wave retains one original head's arithmetic. Canonical six-head
    // groups divide each 12-head KV interval, so the phase33 program shares
    // each native panel across six head slots without crossing a KV owner.
    // Production 8 retains four-head groups and the original unroll1 copy hint.
    constexpr int GroupHeads = Parts == 33 ? 6 : 4;
    constexpr int Threads = 64 * GroupHeads;
    static_assert(12 % GroupHeads == 0, "Attention groups must not cross a KV head");
    constexpr int LoadUnroll=Parts==33?4:1;
    constexpr int QKFirstUnroll = Parts == 33 ? 64 : 16;
    constexpr int QKSecondUnroll = Parts == 33 ? 32 : 16;
    static_assert(Parts != 33 || QwenSparseSelected <= Parts * 64,
                  "The single-pass 33 schedule requires at most 33 selected tiles");
    const auto r = replay(p.replay, p.row_capacity, p.token_capacity);
    const int row = int(blockIdx.x), lane = int(threadIdx.x) % 64;
    const int wave = int(threadIdx.x) / 64;
    if (row >= r.live_rows) return;
    const int gqa = p.gqa_group_size;
    const int sub = (gqa + GroupHeads - 1) / GroupHeads;
    const int firstSlot = (p.query_head_start / gqa) * sub + (p.query_head_start % gqa) / GroupHeads;
    const int slot = firstSlot + int(blockIdx.y);
    const int kvGroup = slot / sub;
    const int subIdx = slot % sub;
    const int group = kvGroup * gqa + subIdx * GroupHeads;
    const int groupEnd = min(group + GroupHeads, (kvGroup + 1) * gqa);
    const int globalHead = group + wave;
    const int head = globalHead - p.query_head_start;
    const bool owned = (globalHead < groupEnd) && (head >= 0) && (head < p.query_heads);
    // A whole wave owns one global head. Arithmetic can skip unowned waves,
    // but all CTA threads retain cooperative KV transfers and CTA barriers.
    // Query and probability rows are wave-private, so no live head consumes
    // an unowned wave's unauthored arithmetic or probability storage.
    const int kvHead = kvGroup - p.kv_head_start;
    const int total = p.selected_count[row];
    require(total > 0 && total <= QwenSparseSelected);
    // Valid sorted unique membership covering every visible token is identity.
    // Every live ordinal is checked before the original key-publication barrier.
    // Production8 folds this proof mode false and retains original sparse reads.
    const int visible = r.prefix_tokens + row + 1;
    const bool allVisible = Parts == 33 && total == visible;
    const int first = int(blockIdx.z) * 64;
    if (first >= total)
    {
        if (owned && lane == 0)
        {
            auto& partial = p.gpu_partials[(std::size_t(row) * p.query_heads + head) * Parts + blockIdx.z];
            partial.maximum = -INFINITY;
            partial.denominator = 0.0f;
            partial.key_elements = partial.value_elements = 0;
        }
        return;
    }
    int origin = 0, capacity = 0;
    require(detail::resolveMapping(p.kv, r, row, p.token_capacity, origin, capacity));
    if constexpr (Transform)
        if (p.kv.key_rotary_source == QwenSparseRotarySource::TablePlanes)
            require(static_cast<long long>(r.position_origin) + r.prefix_tokens + row < p.kv.key_position_capacity);

    __shared__ __align__(16) half2 queries[GroupHeads][128];
    __shared__ __align__(16) half2 tile[64 * 68];
    __shared__ half probabilities[GroupHeads][64];
#pragma unroll
    for (int part = 0; part < 2; ++part)
    {
        const int pair = lane + part * 64;
        half2 q = __float2half2_rn(0.0f);
        if (owned)
        {
            const auto* source = p.query + (std::size_t(row) * p.query_heads + head) * 256 + pair * 2;
            q = __floats2half2_rn(source[0] * 0.0625f, source[1] * 0.0625f);
        }
        queries[wave][pair] = q;
    }
    // Query storage is disjoint from the key panel. The first key-publication
    // barrier below also publishes every query pair before any QK reader runs.

    float maximum = -INFINITY, denominator = 0.0f;
    float2 totals[4]{};
    int consumed = 0;
    const auto* indices = p.selected + std::size_t(row) * QwenSparseSelected;
    for (int begin = first, iteration = 0; Parts == 33 ? iteration == 0 : begin < total;
         begin += Parts * 64, ++iteration)
    {
        const int count = min(64, total - begin);
        if (lane < count)
        {
            if (allVisible)
            {
                if (blockIdx.y == 0u && wave == 0)
                    require(indices[begin + lane] == begin + lane);
            }
            else
            {
                const int logical = indices[begin + lane];
                require(logical >= 0 && logical < r.prefix_tokens + row + 1 &&
                    (begin + lane == 0 || logical > indices[begin + lane - 1]));
            }
        }
        float score = 0.0f;
        SparseHalfRetainedKeyRows retainedKeyRows;
        if constexpr (Parts == 33)
        {
            // Derive rows only after original membership validation. Logical
            // positions serve K0 RoPE; only physical rows survive its publication.
            retainedKeyRows = prepareSparseHalfKeyRows<Threads>(
                indices + begin,count,begin,allVisible,origin,capacity);
            loadSparseHalfKeys<Transform, 0, LoadUnroll, true, Threads>(
                p,r,indices + begin,count,begin,allVisible,kvHead,origin,capacity,tile,retainedKeyRows);
        }
        else
            loadSparseHalfKeys<Transform, 0, LoadUnroll, (Parts == 33), Threads>(p, r, indices + begin, count, begin, allVisible, kvHead, origin, capacity, tile);
        __syncthreads();
        SparseHalfPanelPrefetch prefetchedPanel;
        if constexpr (Parts == 33)
            // K0 and query publication also completes the original validation.
            // Retain raw K1 in registers while QK0 reads only the live LDS panel.
            prefetchedPanel = prefetchSparseHalfKeySecondPanel<Threads>(
                p, indices + begin, count, begin, allVisible, kvHead, origin, capacity, retainedKeyRows);
        using NativePair = _Float16 __attribute__((ext_vector_type(2)));
        if (owned)
        {
            // A wider scheduling window exposes the next aligned LDS reads
            // before the dependent dot chain completes. Dot coordinates and
            // their FP32 accumulation order remain unchanged. The scheduling
            // width is sealed by Parts; production8 retains its original16.
#pragma unroll(QKFirstUnroll)
            for (int pair = 0; pair < 64; ++pair)
                score = __builtin_amdgcn_fdot2(__builtin_bit_cast(NativePair, queries[wave][pair]),
                    __builtin_bit_cast(NativePair, tile[lane * 68 + pair]), score, false);
        }
        __syncthreads(); // Every QK reader retires before the second panel replaces K.
        if constexpr (Parts == 33)
            publishSparseHalfKeySecondPanel(prefetchedPanel, tile);
        else
            loadSparseHalfKeys<Transform, 128, LoadUnroll, (Parts == 33), Threads>(p, r, indices + begin, count, begin, allVisible, kvHead, origin, capacity, tile);
        __syncthreads();
        if constexpr (Parts == 33)
            // All original membership/ring validation and both K publications
            // have completed. Read V0 now without touching the live K LDS bank;
            // its registers span the unchanged second QK/softmax arithmetic.
            prefetchedPanel = loadSparseHalfValues<LoadUnroll, true, Threads, true>(
                p, indices + begin, min(32, count), begin,
                allVisible, kvHead, origin, capacity, tile);
        float tileMaximum = 0.0f, tileDenominator = 0.0f;
        if (owned)
        {
#pragma unroll(QKSecondUnroll)
            for (int pair = 0; pair < 64; ++pair)
                score = __builtin_amdgcn_fdot2(__builtin_bit_cast(NativePair, queries[wave][pair + 64]),
                    __builtin_bit_cast(NativePair, tile[lane * 68 + pair]), score, false);

            if (lane >= count) score = -INFINITY;
            tileMaximum = score;
#pragma unroll
            for (int distance = 32; distance; distance /= 2)
                tileMaximum = fmaxf(tileMaximum, __shfl_xor(tileMaximum, distance, 64));
            const float exponential = lane < count ? expf(score - tileMaximum) : 0.0f;
            probabilities[wave][lane] = __float2half_rn(exponential * 0x1p-7f);
            tileDenominator = exponential;
#pragma unroll
            for (int distance = 32; distance; distance /= 2)
                tileDenominator += __shfl_xor(tileDenominator, distance, 64);
            tileDenominator *= 0x1p-7f;
        }
        __syncthreads(); // Retire K readers and publish every owned probability row.

        half2 weighted[4];
        if (owned)
        {
#pragma unroll
            for (auto& value : weighted) value = __float2half2_rn(0.0f);
        }
#pragma unroll
        for (int chunk = 0; chunk < 2; ++chunk)
        {
            if constexpr (Parts == 33)
                publishSparseHalfValuePrefetch(prefetchedPanel, tile);
            if constexpr (Parts != 33)
                loadSparseHalfValues<LoadUnroll, (Parts == 33), Threads>(p, indices + begin + min(chunk * 32, count),
                max(0, min(32, count - chunk * 32)), begin + min(chunk * 32, count),
                allVisible, kvHead, origin, capacity, tile);
            __syncthreads();
            if constexpr (Parts == 33)
                if (chunk == 0)
                    // V0 fields died at publication above. Reuse that bank for
                    // V1 while unchanged PV0 consumes only the published LDS.
                    // V1 reaches LDS only after the original V0 retirement edge.
                    prefetchedPanel = loadSparseHalfValues<LoadUnroll, true, Threads, true>(
                        p, indices + begin + min(32, count), max(0, min(32, count - 32)),
                        begin + min(32, count), allVisible, kvHead, origin, capacity, tile);
            if (owned)
            {
                accumulateSparseHalfValues<(Parts == 33)>(
                    probabilities[wave],tile,chunk,lane,count,weighted);
            }
            // Retire V readers only when a later writer reuses this panel.
            // This predicate is CTA-uniform and independent of owned heads; the
            // terminal tile's final panel has no later LDS reader or writer.
            if (chunk == 0 || begin + Parts * 64 < total) __syncthreads();
        }
        if (owned)
        {
            const float nextMaximum = fmaxf(maximum, tileMaximum);
            const auto scales = sparseHalfOnlineScales(maximum, tileMaximum, denominator, nextMaximum);
            const float previousScale = scales.previous;
            const float tileScale = scales.tile;
#pragma unroll
            for (int coordinate = 0; coordinate < 4; ++coordinate)
            {
                const float2 value = __half22float2(weighted[coordinate]);
                totals[coordinate].x = fmaf(totals[coordinate].x, previousScale, value.x * tileScale);
                totals[coordinate].y = fmaf(totals[coordinate].y, previousScale, value.y * tileScale);
            }
            denominator = fmaf(denominator, previousScale, tileDenominator * tileScale);
            maximum = nextMaximum;
            consumed += count;
        }
    }
    // Ownership is uniform over all 64 lanes: both parity halves of every
    // owned wave execute the unchanged shuffle tree. Unowned waves have no
    // consumer or partial destination and need no final arithmetic.
    if (owned)
    {
#pragma unroll
        for (int coordinate = 0; coordinate < 4; ++coordinate)
        {
            const float otherX = __shfl_xor(totals[coordinate].x, 32, 64);
            const float otherY = __shfl_xor(totals[coordinate].y, 32, 64);
            if (lane < 32)
            {
                auto& partial = p.gpu_partials[(std::size_t(row) * p.query_heads + head) * Parts + blockIdx.z];
                partial.weighted[(lane * 4 + coordinate) * 2] = totals[coordinate].x + otherX;
                partial.weighted[(lane * 4 + coordinate) * 2 + 1] = totals[coordinate].y + otherY;
            }
        }
    }
    if (owned && lane == 0)
    {
        auto& partial = p.gpu_partials[(std::size_t(row) * p.query_heads + head) * Parts + blockIdx.z];
        partial.maximum = maximum;
        partial.denominator = denominator;
        // Shared native reads belong to the first actual consumer, once. These
        // are source-level decoded coordinates, not a physical HBM measurement.
        const bool firstConsumer = group + wave == max(group, p.query_head_start);
        // Paired owners load each raw key coordinate once, including both
        // rotary halves. The old scalar reader loaded64 partner coordinates again.
        partial.key_elements = firstConsumer ? consumed * 256 : 0;
        partial.value_elements = firstConsumer ? consumed * 256 : 0;
    }
    }
}

/**
 * @brief Multi-query (BQ=4) vectorized FP16 prefill attention for the 8-part program.
 *
 * Amortizes each 64-token FP16 K/V LDS tile load across up to 4 consecutive
 * query rows and 4 heads (16 query vectors per KV load) using 128-bit `uint4`
 * LDS/HBM reads while preserving exact 0-ULP arithmetic equivalence with
 * `selectedAttentionFP16Tiles<false, 8>` (identical fdot2 order, softmax
 * scaling, online rescale `fmaf` order, and terminal `xor 32` parity merge).
 * When all live rows in the 4-row tile have full causal visibility (`total ==
 * prefix + row + 1` with shared KV ring mapping), executes the 4-row shared-KV
 * fast path; otherwise processes each live row in the tile with full sparse
 * selected-index loading so arbitrary sparse contexts (`> 2048` tokens) remain
 * exact without fallbacks.
 */
template<int BQ = 4, int GroupHeads = 4, bool DirectOutput = false>
__global__ __launch_bounds__(64 * GroupHeads, 2) void selectedAttentionFP16PrefillMQ4Tiles(QwenSparseAttention p)
{
    constexpr int Parts = DirectOutput ? 1 : 8;
    constexpr int Threads = 64 * GroupHeads;
    constexpr int K_STRIDE = 68; // 16-byte aligned (68 * 4B = 272B) -> zero misaligned uint4 LDS bank conflicts!
    constexpr bool kRegTileStats = (GroupHeads == 6); // keeps 4x6 LDS at exactly 32,768B (2 CTAs/CU, 0B spills)
    const auto r = replay(p.replay, p.row_capacity, p.token_capacity);
    const int qBlk = int(gridDim.x) - 1 - int(blockIdx.x);
    const int r0 = qBlk * BQ;
    if (r0 >= r.live_rows) return;

    const int lane = int(threadIdx.x) & 63;
    const int wave = int(threadIdx.x) >> 6;
    const int gqa = p.gqa_group_size;
    const int sub = (gqa + GroupHeads - 1) / GroupHeads;
    const int firstSlot = (p.query_head_start / gqa) * sub + (p.query_head_start % gqa) / GroupHeads;
    const int slot = firstSlot + int(blockIdx.y);
    const int kvGroup = slot / sub;
    const int subIdx = slot % sub;
    const int group = kvGroup * gqa + subIdx * GroupHeads;
    const int groupEnd = min(group + GroupHeads, (kvGroup + 1) * gqa);
    const int globalHead = group + wave;
    const int head = globalHead - p.query_head_start;
    const bool owned = (globalHead < groupEnd) && (head >= 0) && (head < p.query_heads);
    const int kvHead = kvGroup - p.kv_head_start;
    const int first = DirectOutput ? 0 : (int(blockIdx.z) * 64);

    int totals_cnt[BQ];
    int origin0 = 0, capacity0 = 0;
    bool allVisibleAll = true;
    int maxTotal = 0;
#pragma unroll
    for (int ri = 0; ri < BQ; ++ri)
    {
        const int row = r0 + ri;
        if (row < r.live_rows)
        {
            const int tot = p.selected_count[row];
            require(tot > 0 && tot <= QwenSparseSelected);
            totals_cnt[ri] = tot;
            if (tot > maxTotal) maxTotal = tot;
            int org = 0, cap = 0;
            require(detail::resolveMapping(p.kv, r, row, p.token_capacity, org, cap));
            if (ri == 0) { origin0 = org; capacity0 = cap; }
            else if (org != origin0 || cap != capacity0) allVisibleAll = false;
            if (tot != r.prefix_tokens + row + 1) allVisibleAll = false;
        }
        else
        {
            totals_cnt[ri] = 0;
        }
    }

    if (!DirectOutput && first >= maxTotal)
    {
        if (owned && lane == 0)
        {
#pragma unroll
            for (int ri = 0; ri < BQ; ++ri)
            {
                const int row = r0 + ri;
                if (row < r.live_rows)
                {
                    auto& partial = p.gpu_partials[(std::size_t(row) * p.query_heads + head) * Parts + blockIdx.z];
                    partial.maximum = -INFINITY;
                    partial.denominator = 0.0f;
                    partial.key_elements = partial.value_elements = 0;
                }
            }
        }
        return;
    }

    __shared__ __align__(16) half2 queries[BQ][GroupHeads][128];
    __shared__ __align__(16) half2 tile[64 * K_STRIDE];
    __shared__ half probabilities[BQ][GroupHeads][64];
    __shared__ float tileMax[kRegTileStats ? 1 : BQ][kRegTileStats ? 1 : GroupHeads];
    __shared__ float tileDen[kRegTileStats ? 1 : BQ][kRegTileStats ? 1 : GroupHeads];
    using NativePair = _Float16 __attribute__((ext_vector_type(2)));
    const bool firstConsumer = group + wave == max(group, p.query_head_start);

    if (allVisibleAll)
    {
        const int liveCount = min(BQ, r.live_rows - r0);
        const int baseTotal = r.prefix_tokens + r0 + 1;
#pragma unroll
        for (int ri = 0; ri < BQ; ++ri)
        {
            const int row = r0 + ri;
            if (ri < liveCount)
            {
#pragma unroll
                for (int part = 0; part < 2; ++part)
                {
                    const int pair = lane + part * 64;
                    half2 q = __float2half2_rn(0.0f);
                    if (owned)
                    {
                        const auto* source = p.query + (std::size_t(row) * p.query_heads + head) * 256 + pair * 2;
                        q = __floats2half2_rn(source[0] * 0.0625f, source[1] * 0.0625f);
                    }
                    queries[ri][wave][pair] = q;
                }
            }
        }

        float maximum[BQ], denominator[BQ];
        float2 totals[BQ][4];
#pragma unroll
        for (int ri = 0; ri < BQ; ++ri)
        {
            maximum[ri] = -INFINITY;
            denominator[ri] = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) totals[ri][c] = make_float2(0.0f, 0.0f);
        }

        const auto* keyHeadBase = static_cast<const std::byte*>(p.kv.keys.data) +
                                  std::size_t(kvHead) * p.kv.keys.head_stride_bytes;
        const auto* valHeadBase = static_cast<const std::byte*>(p.kv.values.data) +
                                  std::size_t(kvHead) * p.kv.values.head_stride_bytes;
        const std::size_t keyTokStride = p.kv.keys.token_stride_bytes;
        const std::size_t valTokStride = p.kv.values.token_stride_bytes;

        for (int begin = first; begin < maxTotal; begin += Parts * 64)
        {
            const int maxCount = min(64, maxTotal - begin);
#pragma unroll
            for (int ri = 0; ri < BQ; ++ri)
            {
                const int tot = (ri < liveCount) ? (baseTotal + ri) : 0;
                if (begin < tot)
                {
                    const int count = min(64, tot - begin);
                    if (lane < count)
                    {
                        const auto* indices = p.selected + std::size_t(r0 + ri) * QwenSparseSelected;
                        require(indices[begin + lane] == begin + lane);
                    }
                }
            }

            // Cooperative 128-bit load of K[0..127] for up to 64 tokens.
            for (int idx = int(threadIdx.x); idx < maxCount * 16; idx += Threads)
            {
                const int tok = idx >> 4;
                const int vec = idx & 15;
                const int phys = detail::physicalRow(begin + tok, origin0, capacity0);
                *reinterpret_cast<uint4*>(&tile[tok * K_STRIDE + vec * 4]) =
                    *reinterpret_cast<const uint4*>(keyHeadBase + std::size_t(phys) * keyTokStride + vec * 16);
            }
            __syncthreads();

            float score[BQ]{};
            if (owned)
            {
#pragma unroll 8
                for (int g = 0; g < 16; ++g)
                {
                    const uint4 kv = *reinterpret_cast<const uint4*>(&tile[lane * K_STRIDE + g * 4]);
                    const NativePair k0 = __builtin_bit_cast(NativePair, kv.x);
                    const NativePair k1 = __builtin_bit_cast(NativePair, kv.y);
                    const NativePair k2 = __builtin_bit_cast(NativePair, kv.z);
                    const NativePair k3 = __builtin_bit_cast(NativePair, kv.w);
#pragma unroll
                    for (int ri = 0; ri < BQ; ++ri)
                    {
                        const uint4 qv = *reinterpret_cast<const uint4*>(&queries[ri][wave][g * 4]);
                        score[ri] = __builtin_amdgcn_fdot2(__builtin_bit_cast(NativePair, qv.x), k0, score[ri], false);
                        score[ri] = __builtin_amdgcn_fdot2(__builtin_bit_cast(NativePair, qv.y), k1, score[ri], false);
                        score[ri] = __builtin_amdgcn_fdot2(__builtin_bit_cast(NativePair, qv.z), k2, score[ri], false);
                        score[ri] = __builtin_amdgcn_fdot2(__builtin_bit_cast(NativePair, qv.w), k3, score[ri], false);
                    }
                }
            }
            __syncthreads();

            // Cooperative 128-bit load of K[128..255] for up to 64 tokens.
            for (int idx = int(threadIdx.x); idx < maxCount * 16; idx += Threads)
            {
                const int tok = idx >> 4;
                const int vec = idx & 15;
                const int phys = detail::physicalRow(begin + tok, origin0, capacity0);
                *reinterpret_cast<uint4*>(&tile[tok * K_STRIDE + vec * 4]) =
                    *reinterpret_cast<const uint4*>(keyHeadBase + std::size_t(phys) * keyTokStride + 256 + vec * 16);
            }
            __syncthreads();

            float r_tileMax[kRegTileStats ? BQ : 1], r_tileDen[kRegTileStats ? BQ : 1];
            if (owned)
            {
#pragma unroll 8
                for (int g = 0; g < 16; ++g)
                {
                    const uint4 kv = *reinterpret_cast<const uint4*>(&tile[lane * K_STRIDE + g * 4]);
                    const NativePair k0 = __builtin_bit_cast(NativePair, kv.x);
                    const NativePair k1 = __builtin_bit_cast(NativePair, kv.y);
                    const NativePair k2 = __builtin_bit_cast(NativePair, kv.z);
                    const NativePair k3 = __builtin_bit_cast(NativePair, kv.w);
#pragma unroll
                    for (int ri = 0; ri < BQ; ++ri)
                    {
                        const uint4 qv = *reinterpret_cast<const uint4*>(&queries[ri][wave][64 + g * 4]);
                        score[ri] = __builtin_amdgcn_fdot2(__builtin_bit_cast(NativePair, qv.x), k0, score[ri], false);
                        score[ri] = __builtin_amdgcn_fdot2(__builtin_bit_cast(NativePair, qv.y), k1, score[ri], false);
                        score[ri] = __builtin_amdgcn_fdot2(__builtin_bit_cast(NativePair, qv.z), k2, score[ri], false);
                        score[ri] = __builtin_amdgcn_fdot2(__builtin_bit_cast(NativePair, qv.w), k3, score[ri], false);
                    }
                }
#pragma unroll
                for (int ri = 0; ri < BQ; ++ri)
                {
                    const int tot = (ri < liveCount) ? (baseTotal + ri) : 0;
                    const int count = (begin < tot) ? min(64, tot - begin) : 0;
                    if (count > 0)
                    {
                        float sc = (lane < count) ? score[ri] : -INFINITY;
                        float tm = sc;
#pragma unroll
                        for (int distance = 32; distance; distance /= 2)
                            tm = fmaxf(tm, __shfl_xor(tm, distance, 64));
                        const float exponential = (lane < count) ? expf(sc - tm) : 0.0f;
                        probabilities[ri][wave][lane] = __float2half_rn(exponential * 0x1p-7f);
                        float td = exponential;
#pragma unroll
                        for (int distance = 32; distance; distance /= 2)
                            td += __shfl_xor(td, distance, 64);
                        if constexpr (kRegTileStats)
                        {
                            r_tileMax[ri] = tm;
                            r_tileDen[ri] = td * 0x1p-7f;
                        }
                        else if (lane == 0)
                        {
                            tileMax[ri][wave] = tm;
                            tileDen[ri][wave] = td * 0x1p-7f;
                        }
                    }
                    else
                    {
                        probabilities[ri][wave][lane] = __float2half_rn(0.0f);
                        if constexpr (kRegTileStats)
                        {
                            r_tileMax[ri] = -INFINITY;
                            r_tileDen[ri] = 0.0f;
                        }
                        else if (lane == 0)
                        {
                            tileMax[ri][wave] = -INFINITY;
                            tileDen[ri][wave] = 0.0f;
                        }
                    }
                }
            }
            __syncthreads();

            half2 weighted[BQ][4];
            if (owned)
            {
#pragma unroll
                for (int ri = 0; ri < BQ; ++ri)
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                        weighted[ri][c] = __float2half2_rn(0.0f);
            }

            const int col4 = (lane & 31) * 4;
            const int par = lane >> 5;
#pragma unroll
            for (int chunk = 0; chunk < 2; ++chunk)
            {
                const int ccnt = max(0, min(32, maxCount - chunk * 32));
                for (int idx = int(threadIdx.x); idx < ccnt * 32; idx += Threads)
                {
                    const int tok = idx >> 5;
                    const int vec = idx & 31;
                    const int phys = detail::physicalRow(begin + chunk * 32 + tok, origin0, capacity0);
                    *reinterpret_cast<uint4*>(&tile[tok * 128 + vec * 4]) =
                        *reinterpret_cast<const uint4*>(valHeadBase + std::size_t(phys) * valTokStride + vec * 16);
                }
                __syncthreads();

                if (owned)
                {
                    const bool fullRows = (liveCount == BQ) && (begin + chunk * 32 + 32 <= baseTotal);
                    if (fullRows)
                    {
#pragma unroll 4
                        for (int t = 0; t < 16; ++t)
                        {
                            const int sel = 2 * t + par;
                            const uint4 vv = *reinterpret_cast<const uint4*>(&tile[sel * 128 + col4]);
                            const half2 v0 = __builtin_bit_cast(half2, vv.x);
                            const half2 v1 = __builtin_bit_cast(half2, vv.y);
                            const half2 v2 = __builtin_bit_cast(half2, vv.z);
                            const half2 v3 = __builtin_bit_cast(half2, vv.w);
#pragma unroll
                            for (int ri = 0; ri < BQ; ++ri)
                            {
                                const half2 pr = __half2half2(probabilities[ri][wave][chunk * 32 + sel]);
                                weighted[ri][0] = __hfma2(pr, v0, weighted[ri][0]);
                                weighted[ri][1] = __hfma2(pr, v1, weighted[ri][1]);
                                weighted[ri][2] = __hfma2(pr, v2, weighted[ri][2]);
                                weighted[ri][3] = __hfma2(pr, v3, weighted[ri][3]);
                            }
                        }
                    }
                    else
                    {
#pragma unroll 4
                        for (int t = 0; t < 16; ++t)
                        {
                            const int sel = 2 * t + par;
                            if (chunk * 32 + sel >= maxCount) continue;
                            const uint4 vv = *reinterpret_cast<const uint4*>(&tile[sel * 128 + col4]);
                            const half2 v0 = __builtin_bit_cast(half2, vv.x);
                            const half2 v1 = __builtin_bit_cast(half2, vv.y);
                            const half2 v2 = __builtin_bit_cast(half2, vv.z);
                            const half2 v3 = __builtin_bit_cast(half2, vv.w);
#pragma unroll
                            for (int ri = 0; ri < BQ; ++ri)
                            {
                                const int tot = (ri < liveCount) ? (baseTotal + ri) : 0;
                                const int count = (begin < tot) ? min(64, tot - begin) : 0;
                                if (chunk * 32 + sel < count)
                                {
                                    const half2 pr = __half2half2(probabilities[ri][wave][chunk * 32 + sel]);
                                    weighted[ri][0] = __hfma2(pr, v0, weighted[ri][0]);
                                    weighted[ri][1] = __hfma2(pr, v1, weighted[ri][1]);
                                    weighted[ri][2] = __hfma2(pr, v2, weighted[ri][2]);
                                    weighted[ri][3] = __hfma2(pr, v3, weighted[ri][3]);
                                }
                            }
                        }
                    }
                }
                if (chunk == 0 || begin + Parts * 64 < maxTotal) __syncthreads();
            }

            if (owned)
            {
#pragma unroll
                for (int ri = 0; ri < BQ; ++ri)
                {
                    const int tot = (ri < liveCount) ? (baseTotal + ri) : 0;
                    if (begin < tot)
                    {
                        float tm, td;
                        if constexpr (kRegTileStats) { tm = r_tileMax[ri]; td = r_tileDen[ri]; }
                        else { tm = tileMax[ri][wave]; td = tileDen[ri][wave]; }
                        const float nextMaximum = fmaxf(maximum[ri], tm);
                        const auto scales = sparseHalfOnlineScales(maximum[ri], tm, denominator[ri], nextMaximum);
                        const float previousScale = scales.previous;
                        const float tileScale = scales.tile;
#pragma unroll
                        for (int coordinate = 0; coordinate < 4; ++coordinate)
                        {
                            const float2 value = __half22float2(weighted[ri][coordinate]);
                            totals[ri][coordinate].x = fmaf(totals[ri][coordinate].x, previousScale, value.x * tileScale);
                            totals[ri][coordinate].y = fmaf(totals[ri][coordinate].y, previousScale, value.y * tileScale);
                        }
                        denominator[ri] = fmaf(denominator[ri], previousScale, td * tileScale);
                        maximum[ri] = nextMaximum;
                    }
                }
            }
        }

        if (owned)
        {
#pragma unroll
            for (int ri = 0; ri < BQ; ++ri)
            {
                if (ri < liveCount)
                {
                    const int row = r0 + ri;
                    const int tot = baseTotal + ri;
                    if constexpr (DirectOutput)
                    {
                        require(isfinite(denominator[ri]) && denominator[ri] > 0.0f);
                        const std::size_t rowHeadOff = (std::size_t(row) * p.query_heads + head) * 256;
                        float *outRow = p.output + rowHeadOff;
                        const float *gateRow = p.gate ? (p.gate + rowHeadOff) : nullptr;
#pragma unroll
                        for (int coordinate = 0; coordinate < 4; ++coordinate)
                        {
                            const float otherX = __shfl_xor(totals[ri][coordinate].x, 32, 64);
                            const float otherY = __shfl_xor(totals[ri][coordinate].y, 32, 64);
                            if (lane < 32)
                            {
                                const int d0 = (lane * 4 + coordinate) * 2;
                                float v0 = (totals[ri][coordinate].x + otherX) / denominator[ri];
                                float v1 = (totals[ri][coordinate].y + otherY) / denominator[ri];
                                if (gateRow)
                                {
                                    v0 *= 1.0f / (1.0f + expf(-gateRow[d0]));
                                    v1 *= 1.0f / (1.0f + expf(-gateRow[d0 + 1]));
                                }
                                outRow[d0] = v0;
                                outRow[d0 + 1] = v1;
                            }
                        }
                    }
                    else
                    {
                        auto& partial = p.gpu_partials[(std::size_t(row) * p.query_heads + head) * Parts + blockIdx.z];
                        if (first < tot)
                        {
#pragma unroll
                            for (int coordinate = 0; coordinate < 4; ++coordinate)
                            {
                                const float otherX = __shfl_xor(totals[ri][coordinate].x, 32, 64);
                                const float otherY = __shfl_xor(totals[ri][coordinate].y, 32, 64);
                                if (lane < 32)
                                {
                                    partial.weighted[(lane * 4 + coordinate) * 2] = totals[ri][coordinate].x + otherX;
                                    partial.weighted[(lane * 4 + coordinate) * 2 + 1] = totals[ri][coordinate].y + otherY;
                                }
                            }
                        }
                        if (lane == 0)
                        {
                            const int fullStrides = tot / (Parts * 64);
                            const int rem = tot - fullStrides * (Parts * 64);
                            const int consumedTokens = fullStrides * 64 + max(0, min(64, rem - first));
                            partial.maximum = maximum[ri];
                            partial.denominator = denominator[ri];
                            partial.key_elements = firstConsumer ? consumedTokens * 256 : 0;
                            partial.value_elements = firstConsumer ? consumedTokens * 256 : 0;
                        }
                    }
                }
            }
        }
        return;
    }

    // General sparse path (e.g. contexts > 2048 where selected lists diverge across rows):
    // process each live row sequentially within the CTA with exact sparse addressing.
    for (int ri = 0; ri < BQ; ++ri)
    {
        const int row = r0 + ri;
        if (row >= r.live_rows) break;
        const int total = totals_cnt[ri];
        if (first >= total)
        {
            if (owned && lane == 0)
            {
                auto& partial = p.gpu_partials[(std::size_t(row) * p.query_heads + head) * Parts + blockIdx.z];
                partial.maximum = -INFINITY;
                partial.denominator = 0.0f;
                partial.key_elements = partial.value_elements = 0;
            }
            continue;
        }
        int origin = 0, capacity = 0;
        require(detail::resolveMapping(p.kv, r, row, p.token_capacity, origin, capacity));
#pragma unroll
        for (int part = 0; part < 2; ++part)
        {
            const int pair = lane + part * 64;
            half2 q = __float2half2_rn(0.0f);
            if (owned)
            {
                const auto* source = p.query + (std::size_t(row) * p.query_heads + head) * 256 + pair * 2;
                q = __floats2half2_rn(source[0] * 0.0625f, source[1] * 0.0625f);
            }
            queries[0][wave][pair] = q;
        }
        float maximum = -INFINITY, denominator = 0.0f;
        float2 totals[4]{};
        int consumed = 0;
        const auto* keyHeadBaseS = static_cast<const std::byte*>(p.kv.keys.data) +
                                   std::size_t(kvHead) * p.kv.keys.head_stride_bytes;
        const std::size_t keyTokStrideS = p.kv.keys.token_stride_bytes;
        const auto* indices = p.selected + std::size_t(row) * QwenSparseSelected;
        for (int begin = first; begin < total; begin += Parts * 64)
        {
            const int count = min(64, total - begin);
            if (lane < count)
            {
                const int logical = indices[begin + lane];
                require(logical >= 0 && logical < r.prefix_tokens + row + 1 &&
                    (begin + lane == 0 || logical > indices[begin + lane - 1]));
            }
            for (int idx = int(threadIdx.x); idx < count * 16; idx += Threads)
            {
                const int tok = idx >> 4;
                const int vec = idx & 15;
                const int phys = detail::physicalRow(indices[begin + tok], origin, capacity);
                *reinterpret_cast<uint4*>(&tile[tok * K_STRIDE + vec * 4]) =
                    *reinterpret_cast<const uint4*>(keyHeadBaseS + std::size_t(phys) * keyTokStrideS + vec * 16);
            }
            __syncthreads();
            float score = 0.0f;
            if (owned)
            {
#pragma unroll 16
                for (int pair = 0; pair < 64; ++pair)
                    score = __builtin_amdgcn_fdot2(__builtin_bit_cast(NativePair, queries[0][wave][pair]),
                        __builtin_bit_cast(NativePair, tile[lane * K_STRIDE + pair]), score, false);
            }
            __syncthreads();
            for (int idx = int(threadIdx.x); idx < count * 16; idx += Threads)
            {
                const int tok = idx >> 4;
                const int vec = idx & 15;
                const int phys = detail::physicalRow(indices[begin + tok], origin, capacity);
                *reinterpret_cast<uint4*>(&tile[tok * K_STRIDE + vec * 4]) =
                    *reinterpret_cast<const uint4*>(keyHeadBaseS + std::size_t(phys) * keyTokStrideS + 256 + vec * 16);
            }
            __syncthreads();
            float tileMaximum = 0.0f, tileDenominator = 0.0f;
            if (owned)
            {
#pragma unroll 16
                for (int pair = 0; pair < 64; ++pair)
                    score = __builtin_amdgcn_fdot2(__builtin_bit_cast(NativePair, queries[0][wave][pair + 64]),
                        __builtin_bit_cast(NativePair, tile[lane * K_STRIDE + pair]), score, false);
                if (lane >= count) score = -INFINITY;
                tileMaximum = score;
#pragma unroll
                for (int distance = 32; distance; distance /= 2)
                    tileMaximum = fmaxf(tileMaximum, __shfl_xor(tileMaximum, distance, 64));
                const float exponential = lane < count ? expf(score - tileMaximum) : 0.0f;
                probabilities[0][wave][lane] = __float2half_rn(exponential * 0x1p-7f);
                tileDenominator = exponential;
#pragma unroll
                for (int distance = 32; distance; distance /= 2)
                    tileDenominator += __shfl_xor(tileDenominator, distance, 64);
                tileDenominator *= 0x1p-7f;
            }
            __syncthreads();
            half2 weighted[4];
            if (owned)
            {
#pragma unroll
                for (auto& value : weighted) value = __float2half2_rn(0.0f);
            }
#pragma unroll
            for (int chunk = 0; chunk < 2; ++chunk)
            {
                loadSparseHalfValues<1, false, Threads>(p, indices + begin + min(chunk * 32, count),
                    max(0, min(32, count - chunk * 32)), begin + min(chunk * 32, count),
                    false, kvHead, origin, capacity, tile);
                __syncthreads();
                if (owned)
                    accumulateSparseHalfValues<false>(probabilities[0][wave], tile, chunk, lane, count, weighted);
                __syncthreads();
            }
            if (owned)
            {
                const float nextMaximum = fmaxf(maximum, tileMaximum);
                const auto scales = sparseHalfOnlineScales(maximum, tileMaximum, denominator, nextMaximum);
#pragma unroll
                for (int coordinate = 0; coordinate < 4; ++coordinate)
                {
                    const float2 value = __half22float2(weighted[coordinate]);
                    totals[coordinate].x = fmaf(totals[coordinate].x, scales.previous, value.x * scales.tile);
                    totals[coordinate].y = fmaf(totals[coordinate].y, scales.previous, value.y * scales.tile);
                }
                denominator = fmaf(denominator, scales.previous, tileDenominator * scales.tile);
                maximum = nextMaximum;
                consumed += count;
            }
        }
        if (owned)
        {
            if constexpr (DirectOutput)
            {
                require(isfinite(denominator) && denominator > 0.0f);
                const std::size_t rowHeadOff = (std::size_t(row) * p.query_heads + head) * 256;
                float *outRow = p.output + rowHeadOff;
                const float *gateRow = p.gate ? (p.gate + rowHeadOff) : nullptr;
#pragma unroll
                for (int coordinate = 0; coordinate < 4; ++coordinate)
                {
                    const float otherX = __shfl_xor(totals[coordinate].x, 32, 64);
                    const float otherY = __shfl_xor(totals[coordinate].y, 32, 64);
                    if (lane < 32)
                    {
                        const int d0 = (lane * 4 + coordinate) * 2;
                        float v0 = (totals[coordinate].x + otherX) / denominator;
                        float v1 = (totals[coordinate].y + otherY) / denominator;
                        if (gateRow)
                        {
                            v0 *= 1.0f / (1.0f + expf(-gateRow[d0]));
                            v1 *= 1.0f / (1.0f + expf(-gateRow[d0 + 1]));
                        }
                        outRow[d0] = v0;
                        outRow[d0 + 1] = v1;
                    }
                }
            }
            else
            {
#pragma unroll
                for (int coordinate = 0; coordinate < 4; ++coordinate)
                {
                    const float otherX = __shfl_xor(totals[coordinate].x, 32, 64);
                    const float otherY = __shfl_xor(totals[coordinate].y, 32, 64);
                    if (lane < 32)
                    {
                        auto& partial = p.gpu_partials[(std::size_t(row) * p.query_heads + head) * Parts + blockIdx.z];
                        partial.weighted[(lane * 4 + coordinate) * 2] = totals[coordinate].x + otherX;
                        partial.weighted[(lane * 4 + coordinate) * 2 + 1] = totals[coordinate].y + otherY;
                    }
                }
                if (lane == 0)
                {
                    auto& partial = p.gpu_partials[(std::size_t(row) * p.query_heads + head) * Parts + blockIdx.z];
                    partial.maximum = maximum;
                    partial.denominator = denominator;
                    partial.key_elements = firstConsumer ? consumed * 256 : 0;
                    partial.value_elements = firstConsumer ? consumed * 256 : 0;
                }
            }
        }
        __syncthreads();
    }
}

/** @brief Prevent compiler CSE of cheap threadIdx.x bit-extractions across barriers in FA2. */
__device__ __forceinline__ int fa2FreshTid()
{
    int t = static_cast<int>(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
    __asm__("" : "+v"(t));
#endif
    return t;
}

/**
 * @brief Zero-spill FP16 FlashAttention-2 prefill kernel using 4x4 outer-product v_dot2_f32_f16.
 *
 * Processes 16 query rows per head per CTA across 256 threads (4 waves, <=74 VGPRs, 20,864 B LDS
 * = 3 CTAs/CU on gfx906, 0B spills on gfx906 & gfx1100) with heavy-first causal tile ordering,
 * overlapped global K/V register prefetch, 4-way D-split 4x4 fdot2 QK^T, fused softmax + packed
 * half2 probability publication, and direct FP32-accumulated 4x4 fdot2 PV (zero half-precision
 * overflow or 0x1p-7f rescaling). Supports arbitrary positive query_heads (100% topology-flexible),
 * both contiguous causal prefixes (`allVisibleAll`) and general sparse index lists (`>2048` ctx),
 * optional sigmoid output gate, ring-buffer KV mapping, traffic observations, and both direct
 * single-pass output (`Parts == 1`, C1) and Split-KV partial publication (`Parts > 1`, C2).
 */
template<int Parts, int InnerUnroll>
__global__ __launch_bounds__(256, 3)
void selectedAttentionFP16PrefillFA2(QwenSparseAttention p)
{
    static_assert(Parts == 1 || Parts == 4, "Closed FA2 prefill partition count");
    static_assert(InnerUnroll == 2 || InnerUnroll == 4, "Closed FA2 inner unroll factor");
    constexpr int BM = 16;
    constexpr int BN = 64;
    using NativePair = _Float16 __attribute__((ext_vector_type(2)));

    const auto r = replay(p.replay, p.row_capacity, p.token_capacity);
    if constexpr (Parts == 1)
    {
        // When proven sparse (`prefix_tokens >= 2051`) with admitted token_capacity > 2051,
        // the dedicated 1-row/CTA `selectedAttentionFP16PrefillFA2Sparse1Row` owns every
        // row and observation (eliminating wave-tail quantization and increasing CU occupancy).
        if (!p.terminal_row_only &&
            p.token_capacity > QwenSparseSelected &&
            r.prefix_tokens >= QwenSparseSelected)
            return;
    }
    const int head = __builtin_amdgcn_readfirstlane(int(blockIdx.x));
    const int qBlk = __builtin_amdgcn_readfirstlane(int(gridDim.y) - 1 - int(blockIdx.y));
    const int r0 = __builtin_amdgcn_readfirstlane(
        p.terminal_row_only ? (r.live_rows - 1) : (qBlk * BM));
    const int part = (Parts == 1) ? 0 : __builtin_amdgcn_readfirstlane(int(blockIdx.z));
    if (head >= p.query_heads) return;

    const int gqa = p.gqa_group_size;
    const int globalHead = p.query_head_start + head;
    const int kvGroup = globalHead / gqa;
    const int kvHead = kvGroup - p.kv_head_start;
    const bool firstConsumer = (globalHead == max(kvGroup * gqa, p.query_head_start));

    if (r0 < 0 || r0 >= r.live_rows)
    {
        if constexpr (Parts == 1)
        {
            if (!p.terminal_row_only)
            {
                const int t = fa2FreshTid();
                if (p.observations && t < BM)
                {
                    const int row = r0 + t;
                    if (row < p.row_capacity)
                        p.observations[row * p.query_heads + head] = {};
                }
            }
        }
        return;
    }

    const int liveR = __builtin_amdgcn_readfirstlane(
        p.terminal_row_only ? 1 : min(BM, r.live_rows - r0));
    // Whenever prefix_tokens >= QwenSparseSelected (2051), every live row has
    // visible = prefix_tokens + row + 1 >= 2052 > selected_count[row], so every
    // live qBlk is provably sparse (`allVisibleAll == false`) and can safely
    // flatten row scheduling across all live qBlks of each KV group!
    const bool flatSparse = __builtin_amdgcn_readfirstlane(
        !p.terminal_row_only && (r.prefix_tokens >= QwenSparseSelected));
    const int firstTok = __builtin_amdgcn_readfirstlane(part * BN);
    int origin0 = 0, capacity0 = 0;
    bool allVisibleAll = !flatSparse;
    int maxTotal = 0;
    if (!flatSparse)
    {
#pragma unroll 1
        for (int ri = 0; ri < liveR; ++ri)
        {
            const int row = r0 + ri;
            const int tot = p.selected_count[row];
            require(tot > 0 && tot <= QwenSparseSelected);
            if (tot > maxTotal) maxTotal = tot;
            int org = 0, cap = 0;
            require(detail::resolveMapping(p.kv, r, row, p.token_capacity, org, cap));
            if (ri == 0) { origin0 = org; capacity0 = cap; }
            else if (org != origin0 || cap != capacity0) allVisibleAll = false;
            if (tot != r.prefix_tokens + row + 1) allVisibleAll = false;
        }

        if (firstTok >= maxTotal)
        {
            if constexpr (Parts > 1)
            {
                const int t = fa2FreshTid();
                if (t < liveR)
                {
                    auto &partial = p.gpu_partials[(std::size_t(r0 + t) * p.query_heads + head) * Parts + part];
                    partial.maximum = -INFINITY;
                    partial.denominator = 0.0f;
                    partial.key_elements = 0u;
                    partial.value_elements = 0u;
                }
            }
            return;
        }
    }

    // 8,192 + 64 + 256 + 256 + 12,480 = 21,248 B <= 21,504 B (exact 3 CTAs/CU on gfx906!)
    // sML[ri][0]=eff_tm, [1]=td, [2]=prev_sc or dn_sc (computed ONCE per row), [3]=up_sc.
    __shared__ __align__(16) half2 sQ[128][BM];
    __shared__ float sM_old[BM];
    __shared__ float sML[BM][4];
    __shared__ int sPhys[BN];
    __shared__ __align__(16) union
    {
        struct { alignas(16) half2 sK[32][68]; } qk;       // 8,704 B: 16B-aligned row stride (272 B = 16*17, 0 bank conflicts!)
        struct { alignas(16) float sRed[3][BM][65]; } red; // [0]: 0..4160, [1]: 4160..8320, [2]: 8320..12480
        struct
        {
            alignas(16) half2 sV[8][260];                  // 0..8320 (disjoint from sP!)
            alignas(16) half2 sP[32][BM];                  // 8320..10368 (overlays dead sRed[2] during softmax!)
        } pv;
    } u;

    const auto *keyHeadBase = static_cast<const std::byte *>(p.kv.keys.data) +
                              std::size_t(kvHead) * p.kv.keys.head_stride_bytes;
    const auto *valHeadBase = static_cast<const std::byte *>(p.kv.values.data) +
                              std::size_t(kvHead) * p.kv.values.head_stride_bytes;
    const std::size_t keyTokStride = p.kv.keys.token_stride_bytes;
    const std::size_t valTokStride = p.kv.values.token_stride_bytes;

    if (allVisibleAll)
    {
        const int baseTotal = __builtin_amdgcn_readfirstlane(r.prefix_tokens + r0 + 1);
        {
            const int t = fa2FreshTid();
            if (t < BM) sM_old[t] = -INFINITY;
            for (int idx = t; idx < BM * 64; idx += 256)
            {
                const int ri = idx >> 6, d4 = idx & 63;
                half2 h0v = __float2half2_rn(0.0f), h1v = __float2half2_rn(0.0f);
                if (ri < liveR)
                {
                    const float4 qv = *reinterpret_cast<const float4 *>(
                        p.query + (std::size_t(r0 + ri) * p.query_heads + head) * 256 + d4 * 4);
                    h0v = __floats2half2_rn(qv.x * 0.0625f, qv.y * 0.0625f);
                    h1v = __floats2half2_rn(qv.z * 0.0625f, qv.w * 0.0625f);
                }
                sQ[d4 * 2 + 0][ri] = h0v;
                sQ[d4 * 2 + 1][ri] = h1v;
            }
        }
        __syncthreads();

        float O[4][4]{};
        float rowM[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        float rowL[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll 1
        for (int begin = firstTok; begin < maxTotal; begin += Parts * BN)
        {
            const int maxCount = __builtin_amdgcn_readfirstlane(min(BN, maxTotal - begin));
            // Parallel identity-selection proof hoisted to local head 0 (all heads share one immutable list).
            if (head == 0)
            {
                const int t = fa2FreshTid();
                const int wave = t >> 6, lane = t & 63;
#pragma unroll
                for (int ri = wave; ri < BM; ri += 4)
                {
                    if (ri < liveR)
                    {
                        const int tot = baseTotal + ri;
                        if (begin < tot)
                        {
                            const int cnt = min(BN, tot - begin);
                            if (lane < cnt)
                            {
                                const auto *indices = p.selected + std::size_t(r0 + ri) * QwenSparseSelected;
                                require(indices[begin + lane] == begin + lane);
                            }
                        }
                    }
                }
            }

            // --- QK^T: 4 passes of 32 half2s with global K register prefetch ---
            float sc[4][4]{};
            uint4 kv_p0{}, kv_p1{};
            auto issueK = [&](int dp_blk) __attribute__((always_inline)) {
                const int t = fa2FreshTid();
                const int tok0 = t >> 3, qtr0 = (t >> 1) & 3, half40 = t & 1;
                const int idx1 = t + 256;
                const int tok1 = idx1 >> 3, qtr1 = (idx1 >> 1) & 3, half41 = idx1 & 1;
                if (tok0 < maxCount)
                {
                    const int phys0 = detail::physicalRow(begin + tok0, origin0, capacity0);
                    const std::size_t off0 = std::size_t((qtr0 * 32 + dp_blk + half40 * 4) * 2) * sizeof(half);
                    kv_p0 = *reinterpret_cast<const uint4 *>(keyHeadBase + std::size_t(phys0) * keyTokStride + off0);
                }
                else
                {
                    kv_p0 = make_uint4(0u, 0u, 0u, 0u);
                }
                if (tok1 < maxCount)
                {
                    const int phys1 = detail::physicalRow(begin + tok1, origin0, capacity0);
                    const std::size_t off1 = std::size_t((qtr1 * 32 + dp_blk + half41 * 4) * 2) * sizeof(half);
                    kv_p1 = *reinterpret_cast<const uint4 *>(keyHeadBase + std::size_t(phys1) * keyTokStride + off1);
                }
                else
                {
                    kv_p1 = make_uint4(0u, 0u, 0u, 0u);
                }
            };
            auto stageK = [&]() __attribute__((always_inline)) {
                const int t = fa2FreshTid();
                const int tok0 = t >> 3, bp0 = ((t >> 1) & 3) * 8 + (t & 1) * 4;
                u.qk.sK[bp0 + 0][tok0] = __builtin_bit_cast(half2, kv_p0.x);
                u.qk.sK[bp0 + 1][tok0] = __builtin_bit_cast(half2, kv_p0.y);
                u.qk.sK[bp0 + 2][tok0] = __builtin_bit_cast(half2, kv_p0.z);
                u.qk.sK[bp0 + 3][tok0] = __builtin_bit_cast(half2, kv_p0.w);
                const int idx1 = t + 256;
                const int tok1 = idx1 >> 3, bp1 = ((idx1 >> 1) & 3) * 8 + (idx1 & 1) * 4;
                u.qk.sK[bp1 + 0][tok1] = __builtin_bit_cast(half2, kv_p1.x);
                u.qk.sK[bp1 + 1][tok1] = __builtin_bit_cast(half2, kv_p1.y);
                u.qk.sK[bp1 + 2][tok1] = __builtin_bit_cast(half2, kv_p1.z);
                u.qk.sK[bp1 + 3][tok1] = __builtin_bit_cast(half2, kv_p1.w);
            };

            issueK(0);
            stageK();
            __syncthreads();
#pragma unroll 1
            for (int dp_blk = 0; dp_blk < 32; dp_blk += 8)
            {
                if (dp_blk + 8 < 32) issueK(dp_blk + 8);
                {
                    const int t = fa2FreshTid();
                    const int wave = t >> 6, lane = t & 63;
                    const int qk_mr4 = lane & 3, qk_nc4 = lane >> 2;
                    const int qb = wave * 32 + dp_blk, kb = wave * 8;
#pragma unroll InnerUnroll
                    for (int dp = 0; dp < 8; ++dp)
                    {
                        const uint4 qv = reinterpret_cast<const uint4 *>(sQ[qb + dp])[qk_mr4];
                        const uint4 kv = *reinterpret_cast<const uint4 *>(&u.qk.sK[kb + dp][qk_nc4 * 4]);
                        const NativePair q4[4] = {
                            __builtin_bit_cast(NativePair, qv.x), __builtin_bit_cast(NativePair, qv.y),
                            __builtin_bit_cast(NativePair, qv.z), __builtin_bit_cast(NativePair, qv.w)};
                        const NativePair k4[4] = {
                            __builtin_bit_cast(NativePair, kv.x), __builtin_bit_cast(NativePair, kv.y),
                            __builtin_bit_cast(NativePair, kv.z), __builtin_bit_cast(NativePair, kv.w)};
#pragma unroll
                        for (int i = 0; i < 4; ++i)
#pragma unroll
                            for (int j = 0; j < 4; ++j)
                                sc[i][j] = __builtin_amdgcn_fdot2(q4[i], k4[j], sc[i][j], false);
                    }
                }
                __syncthreads();
                if (dp_blk + 8 < 32) { stageK(); __syncthreads(); }
            }

            // Reduce 4 D-quarters in fixed deterministic order (sc0 + r1) + (r2 + r3) -> sRed[0]
            // (Aligned scalar float accesses preserve 0-bank-conflict stride 65 without unaligned float4 UB.)
            {
                const int t = fa2FreshTid();
                const int wave = t >> 6, lane = t & 63;
                const int qk_mr4 = lane & 3, qk_nc4 = lane >> 2;
                if (wave > 0)
                {
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                    {
                        float *dst = &u.red.sRed[wave - 1][qk_mr4 * 4 + i][qk_nc4 * 4];
                        dst[0] = sc[i][0]; dst[1] = sc[i][1]; dst[2] = sc[i][2]; dst[3] = sc[i][3];
                    }
                }
                __syncthreads();
                if (wave == 0)
                {
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                    {
                        const int m = qk_mr4 * 4 + i, n = qk_nc4 * 4;
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                        {
                            const float r1 = u.red.sRed[0][m][n + j];
                            const float r2 = u.red.sRed[1][m][n + j];
                            const float r3 = u.red.sRed[2][m][n + j];
                            u.red.sRed[0][m][n + j] = (sc[i][j] + r1) + (r2 + r3);
                        }
                    }
                }
            }
            __syncthreads();

            // Fused local-max Softmax + sML[0..3] update + packed half2 u.pv.sP publication.
            // Exact no-cutoff native FA2 (repairs disproved -40.0f whole-tile cutoff):
            // subtracting local `tm` keeps every tile's peak probability at 1.0f (full 10-bit
            // FP16 mantissa, exact normal outputs such as the -41 witness `0x1ee6a405`).
            // For ultra-cold tiles with `m_old - tm > 64.0f`, clamping the lift anchor to
            // `m_old - 64.0f` prevents `expf(m_old - eff_tm)` from overflowing FP32 `FLT_MAX`
            // (since max |O| * expf(64) < 8.4e35 < 3.4e38) while preserving exact FP16 weights
            // down to `m_old - tm ~ 81.3f` and skipping lift/restore only when every packed
            // FP16 weight is identically 0x0000. All rescale exponentials are evaluated ONCE
            // at lane 0 and cached in `sML[ri][2..3]` (deduplicating pre/post-PV `expf`).
            {
                const int t = fa2FreshTid();
                const int wave = t >> 6, lane = t & 63;
#pragma unroll 1
                for (int i = 0; i < 4; ++i)
                {
                    const int ri = wave * 4 + i;
                    const int tot = (ri < liveR) ? (baseTotal + ri) : 0;
                    const int cnt = (begin < tot) ? min(BN, tot - begin) : 0;
                    std::uint16_t lo = 0u;
                    if (cnt > 0)
                    {
                        const float v = (lane < cnt) ? u.red.sRed[0][ri][lane] : -INFINITY;
                        float tm = v;
#pragma unroll
                        for (int d = 32; d; d >>= 1) tm = fmaxf(tm, __shfl_xor(tm, d, 64));
                        const float m_old = sM_old[ri];
                        if (__builtin_isfinite(m_old) && tm < m_old)
                        {
                            const float eff_tm = fmaxf(tm, m_old - 64.0f);
                            const float ex = (lane < cnt) ? expf(v - eff_tm) : 0.0f;
                            lo = __half_as_ushort(__float2half_rn(ex));
                            const std::uint64_t any_nz = __ballot(lo != 0u);
                            float td = ex;
#pragma unroll
                            for (int d = 32; d; d >>= 1) td += __shfl_xor(td, d, 64);
                            if (lane == 0)
                            {
                                if (any_nz != 0ull)
                                {
                                    sML[ri][0] = eff_tm;
                                    sML[ri][1] = td;
                                    sML[ri][2] = expf(eff_tm - m_old);
                                    sML[ri][3] = expf(m_old - eff_tm);
                                }
                                else
                                {
                                    sML[ri][0] = m_old;
                                    sML[ri][1] = 0.0f;
                                    sML[ri][2] = 1.0f;
                                    sML[ri][3] = 1.0f;
                                }
                            }
                        }
                        else
                        {
                            const float ex = (lane < cnt) ? expf(v - tm) : 0.0f;
                            lo = __half_as_ushort(__float2half_rn(ex));
                            float td = ex;
#pragma unroll
                            for (int d = 32; d; d >>= 1) td += __shfl_xor(td, d, 64);
                            if (lane == 0)
                            {
                                sML[ri][0] = tm;
                                sML[ri][1] = td;
                                sML[ri][2] = (__builtin_isfinite(m_old) && tm > m_old) ? expf(m_old - tm) : 1.0f;
                                sML[ri][3] = 1.0f;
                                sM_old[ri] = fmaxf(m_old, tm);
                            }
                        }
                    }
                    else
                    {
                        if (lane == 0) { sML[ri][0] = sM_old[ri]; sML[ri][1] = 0.0f; sML[ri][2] = 1.0f; sML[ri][3] = 1.0f; }
                    }
                    const std::uint16_t hi = static_cast<std::uint16_t>(__shfl_xor(int(lo), 1, 64));
                    if ((lane & 1) == 0)
                        u.pv.sP[lane >> 1][ri] = __builtin_bit_cast(half2, std::uint32_t(lo) | (std::uint32_t(hi) << 16));
                }
            }
            __syncthreads();

            // Rescale O[4][4] in place while prefetching the first 16-token V tile!
            uint4 ve_p{}, vo_p{};
            auto issueV = [&](int tc) __attribute__((always_inline)) {
                const int t = fa2FreshTid(), tp = t >> 5, d8 = t & 31;
                const int tlim = min(16, maxCount - tc);
                const std::size_t colOff = std::size_t(d8) * 16u;
                if (tp * 2 < tlim)
                {
                    const int physE = detail::physicalRow(begin + tc + tp * 2, origin0, capacity0);
                    ve_p = *reinterpret_cast<const uint4 *>(valHeadBase + std::size_t(physE) * valTokStride + colOff);
                }
                else
                {
                    ve_p = make_uint4(0u, 0u, 0u, 0u);
                }
                if (tp * 2 + 1 < tlim)
                {
                    const int physO = detail::physicalRow(begin + tc + tp * 2 + 1, origin0, capacity0);
                    vo_p = *reinterpret_cast<const uint4 *>(valHeadBase + std::size_t(physO) * valTokStride + colOff);
                }
                else
                {
                    vo_p = make_uint4(0u, 0u, 0u, 0u);
                }
            };
            auto stageV = [&]() __attribute__((always_inline)) {
                const int t = fa2FreshTid(), tp = t >> 5, d8 = t & 31;
                auto packPair = [&](std::uint32_t a, std::uint32_t b, int db) __attribute__((always_inline)) {
                    u.pv.sV[tp][db + 0] = __builtin_bit_cast(half2, (a & 0xFFFFu) | ((b & 0xFFFFu) << 16));
                    u.pv.sV[tp][db + 1] = __builtin_bit_cast(half2, (a >> 16) | (b & 0xFFFF0000u));
                };
                packPair(ve_p.x, vo_p.x, d8 * 8 + 0);
                packPair(ve_p.y, vo_p.y, d8 * 8 + 2);
                packPair(ve_p.z, vo_p.z, d8 * 8 + 4);
                packPair(ve_p.w, vo_p.w, d8 * 8 + 6);
            };
            issueV(0);
            {
                const int mr4_pv = fa2FreshTid() & 3;
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    const int ri = mr4_pv * 4 + i;
                    const float tm = sML[ri][0];
                    const float td = sML[ri][1];
                    if (td > 0.0f)
                    {
                        if (rowL[i] <= 0.0f)
                        {
                            rowM[i] = tm;
                            rowL[i] = td;
                        }
                        else if (tm == rowM[i])
                        {
                            // Exact tie: rescale factor is 1.0f; elide 256 multiplies and 1 expf (0 diff bits).
                            rowL[i] += td;
                        }
                        else if (tm > rowM[i])
                        {
                            const float prev_sc = sML[ri][2];
#pragma unroll
                            for (int j = 0; j < 4; ++j) O[i][j] *= prev_sc;
                            rowL[i] = fmaf(rowL[i], prev_sc, td);
                            rowM[i] = tm;
                        }
                        else
                        {
                            // Sink tile (tm < rowM[i]): lift O with overflow-safe cached up_sc and update rowL with cached dn_sc.
                            const float up_sc = sML[ri][3];
                            const float dn_sc = sML[ri][2];
#pragma unroll
                            for (int j = 0; j < 4; ++j) O[i][j] *= up_sc;
                            rowL[i] = fmaf(td, dn_sc, rowL[i]);
                        }
                    }
                }
            }
            stageV();
            __syncthreads();

            // --- PV: 4 chunks of 16 tokens -> 4x4 fdot2 directly into FP32 O[4][4] ---
#pragma unroll 1
            for (int tc = 0; tc < maxCount; tc += 16)
            {
                if (tc + 16 < maxCount) issueV(tc + 16);
                {
                    const int t = fa2FreshTid();
                    const int mr4_pv = t & 3, dc4_pv = t >> 2;
                    const int p_base = tc >> 1;
#pragma unroll InnerUnroll
                    for (int k = 0; k < 8; ++k)
                    {
                        const uint4 pv = reinterpret_cast<const uint4 *>(u.pv.sP[p_base + k])[mr4_pv];
                        const uint4 vv = *reinterpret_cast<const uint4 *>(&u.pv.sV[k][dc4_pv * 4]);
                        const NativePair p4[4] = {
                            __builtin_bit_cast(NativePair, pv.x), __builtin_bit_cast(NativePair, pv.y),
                            __builtin_bit_cast(NativePair, pv.z), __builtin_bit_cast(NativePair, pv.w)};
                        const NativePair v4[4] = {
                            __builtin_bit_cast(NativePair, vv.x), __builtin_bit_cast(NativePair, vv.y),
                            __builtin_bit_cast(NativePair, vv.z), __builtin_bit_cast(NativePair, vv.w)};
#pragma unroll
                        for (int i = 0; i < 4; ++i)
#pragma unroll
                            for (int j = 0; j < 4; ++j)
                                O[i][j] = __builtin_amdgcn_fdot2(p4[i], v4[j], O[i][j], false);
                    }
                }
                if (tc + 16 < maxCount) { __syncthreads(); stageV(); __syncthreads(); }
            }
            // Restore O back from local `tm` scale to `rowM[i]` scale using cached `dn_sc` (0 extra expf/VGPRs!)
            {
                const int mr4_pv = fa2FreshTid() & 3;
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    const int ri = mr4_pv * 4 + i;
                    const float tm = sML[ri][0];
                    if (sML[ri][1] > 0.0f && tm < rowM[i])
                    {
                        const float dn_sc = sML[ri][2];
#pragma unroll
                        for (int j = 0; j < 4; ++j) O[i][j] *= dn_sc;
                    }
                }
            }
            if (begin + Parts * BN < maxTotal) __syncthreads();
        }

        // Epilogue
        {
            const int t = fa2FreshTid();
            const int mr4_pv = t & 3, dc4_pv = t >> 2;
#pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const int ri = mr4_pv * 4 + i;
                const int row = r0 + ri;
                if (ri < liveR)
                {
                    const int tot = baseTotal + ri;
                    if constexpr (Parts == 1)
                    {
                        require(isfinite(rowL[i]) && rowL[i] > 0.0f);
                        const float inv_l = 1.0f / rowL[i];
                        const std::size_t rowHeadOff = (std::size_t(row) * p.query_heads + head) * 256 + dc4_pv * 4;
                        float v0 = O[i][0] * inv_l, v1 = O[i][1] * inv_l, v2 = O[i][2] * inv_l, v3 = O[i][3] * inv_l;
                        if (p.gate)
                        {
                            const float4 g = *reinterpret_cast<const float4 *>(p.gate + rowHeadOff);
                            v0 *= 1.0f / (1.0f + expf(-g.x));
                            v1 *= 1.0f / (1.0f + expf(-g.y));
                            v2 *= 1.0f / (1.0f + expf(-g.z));
                            v3 *= 1.0f / (1.0f + expf(-g.w));
                        }
                        *reinterpret_cast<float4 *>(p.output + rowHeadOff) = make_float4(v0, v1, v2, v3);
                        if (dc4_pv == 0 && p.observations)
                        {
                            QwenSparseAttentionObservation obs{};
                            obs.selected_tokens = static_cast<std::uint32_t>(tot);
                            obs.key_elements = firstConsumer ? static_cast<std::uint64_t>(tot) * 256u : 0u;
                            obs.value_elements = firstConsumer ? static_cast<std::uint64_t>(tot) * 256u : 0u;
                            p.observations[row * p.query_heads + head] = obs;
                        }
                    }
                    else
                    {
                        auto &partial = p.gpu_partials[(std::size_t(row) * p.query_heads + head) * Parts + part];
                        if (firstTok < tot)
                        {
                            *reinterpret_cast<float4 *>(partial.weighted + dc4_pv * 4) =
                                make_float4(O[i][0], O[i][1], O[i][2], O[i][3]);
                        }
                        if (dc4_pv == 0)
                        {
                            const int fullStrides = tot / (Parts * BN);
                            const int rem = tot - fullStrides * (Parts * BN);
                            const int consumedTokens = fullStrides * BN + max(0, min(BN, rem - firstTok));
                            partial.maximum = rowM[i];
                            partial.denominator = rowL[i];
                            partial.key_elements = firstConsumer ? static_cast<std::uint32_t>(consumedTokens * 256) : 0u;
                            partial.value_elements = firstConsumer ? static_cast<std::uint32_t>(consumedTokens * 256) : 0u;
                        }
                    }
                }
                else if constexpr (Parts == 1)
                {
                    if (dc4_pv == 0 && p.observations && row < p.row_capacity)
                        p.observations[row * p.query_heads + head] = {};
                }
            }
        }
        return;
    }

    // General sparse path (>2048 contexts up to 64K+/262K where selected lists diverge across rows):
    // Shares EVERY KV load across the full KV owner's query-head group (up to G=12 at TP1/TP2,
    // 1x KV reads instead of 2x!) using vectorized 3x4 (gSize > 6) and 3x2 (gSize <= 6) outer-product
    // v_dot2_f32_f16 tiles with 100% active lanes and zero register spills on gfx906 & gfx1100.
    // Preserves the exact 4-quarter D reduction order, exact local-max no-cutoff softmax, and exact
    // ascending PV fdot2 accumulation order -> strictly 0 differing output bits vs prior G=6 scalar path.
    // When `flatSparse` is true (`prefix_tokens >= QwenSparseSelected`), flattens row assignment across
    // all live qBlks of each KV group in heavy-first hardware dispatch order (`hwBlk = liveQBlks - 1 - qBlk`)
    // to eliminate qBlk-boundary stragglers and wave-tail imbalance.
    {
        const int grpLo = __builtin_amdgcn_readfirstlane(max(0, kvGroup * gqa - p.query_head_start));
        const int grpHi = __builtin_amdgcn_readfirstlane(min(p.query_heads, (kvGroup + 1) * gqa - p.query_head_start));
        const int gSize = __builtin_amdgcn_readfirstlane(grpHi - grpLo);
        const int localH = __builtin_amdgcn_readfirstlane(head - grpLo);
        const int liveQBlks = __builtin_amdgcn_readfirstlane((r.live_rows + BM - 1) / BM);
        const int hwBlk = __builtin_amdgcn_readfirstlane(liveQBlks - 1 - qBlk);
        const int rowStart = flatSparse
            ? __builtin_amdgcn_readfirstlane(hwBlk * gSize + localH)
            : __builtin_amdgcn_readfirstlane(r0 + localH);
        const int rowEnd = flatSparse ? r.live_rows : __builtin_amdgcn_readfirstlane(r0 + liveR);
        const int rowStep = flatSparse ? __builtin_amdgcn_readfirstlane(liveQBlks * gSize) : gSize;

        auto runSparseGroup = [&]<bool Wide12>() __attribute__((always_inline)) {
            constexpr int NC = Wide12 ? 4 : 2;
            constexpr int QSlots = Wide12 ? 12 : 6;

#pragma unroll 1
            for (int row = rowStart; row < rowEnd; row += rowStep)
            {
                const int total = __builtin_amdgcn_readfirstlane(p.selected_count[row]);
                require(total > 0 && total <= QwenSparseSelected);
                if (firstTok >= total)
                {
                    if constexpr (Parts > 1)
                    {
                        const int t = fa2FreshTid();
                        if (t < gSize)
                        {
                            auto &partial = p.gpu_partials[(std::size_t(row) * p.query_heads + (grpLo + t)) * Parts + part];
                            partial.maximum = -INFINITY;
                            partial.denominator = 0.0f;
                            partial.key_elements = 0u;
                            partial.value_elements = 0u;
                        }
                    }
                    continue;
                }
                int origin = 0, capacity = 0;
                require(detail::resolveMapping(p.kv, r, row, p.token_capacity, origin, capacity));
                {
                    const int t = fa2FreshTid();
                    if (t < BM) sM_old[t] = -INFINITY;
                    for (int idx = t; idx < QSlots * 64; idx += 256)
                    {
                        const int hi = idx >> 6, d4 = idx & 63;
                        half2 h0v = __float2half2_rn(0.0f), h1v = __float2half2_rn(0.0f);
                        if (hi < gSize)
                        {
                            const float4 qv = *reinterpret_cast<const float4 *>(
                                p.query + (std::size_t(row) * p.query_heads + (grpLo + hi)) * 256 + d4 * 4);
                            h0v = __floats2half2_rn(qv.x * 0.0625f, qv.y * 0.0625f);
                            h1v = __floats2half2_rn(qv.z * 0.0625f, qv.w * 0.0625f);
                        }
                        sQ[d4 * 2 + 0][hi] = h0v;
                        sQ[d4 * 2 + 1][hi] = h1v;
                    }
                }
                __syncthreads();

                float O[3][NC]{};
                float rowM[3] = {-INFINITY, -INFINITY, -INFINITY};
                float rowL[3] = {0.0f, 0.0f, 0.0f};
                int consumed = 0;
                const auto *indices = p.selected + std::size_t(row) * QwenSparseSelected;

#pragma unroll 1
                for (int begin = firstTok; begin < total; begin += Parts * BN)
                {
                    const int count = __builtin_amdgcn_readfirstlane(min(BN, total - begin));
                    // Validate sparse sorted selection & retain physical rows ONCE for all K and V panels.
                    {
                        const int t = fa2FreshTid();
                        if (t < BN)
                        {
                            if (t < count)
                            {
                                const int logical = indices[begin + t];
                                require(logical >= 0 && logical < r.prefix_tokens + row + 1 &&
                                    (begin + t == 0 || logical > indices[begin + t - 1]));
                                sPhys[t] = detail::physicalRow(logical, origin, capacity);
                            }
                            else
                            {
                                sPhys[t] = 0;
                            }
                        }
                    }
                    __syncthreads();

                    // QK^T: 4 passes of 32 half2s with overlapped global K register prefetch & 3xNC fdot2.
                    float sc[3][NC]{};
                    uint4 kv_p0{}, kv_p1{};
                    auto issueKS = [&](int dp_blk) __attribute__((always_inline)) {
                        const int t = fa2FreshTid();
                        const int tok0 = t >> 3, qtr0 = (t >> 1) & 3, half40 = t & 1;
                        const int idx1 = t + 256;
                        const int tok1 = idx1 >> 3, qtr1 = (idx1 >> 1) & 3, half41 = idx1 & 1;
                        if (tok0 < count)
                        {
                            const std::size_t off0 = std::size_t((qtr0 * 32 + dp_blk + half40 * 4) * 2) * sizeof(half);
                            kv_p0 = *reinterpret_cast<const uint4 *>(keyHeadBase + std::size_t(sPhys[tok0]) * keyTokStride + off0);
                        }
                        else kv_p0 = make_uint4(0u, 0u, 0u, 0u);
                        if (tok1 < count)
                        {
                            const std::size_t off1 = std::size_t((qtr1 * 32 + dp_blk + half41 * 4) * 2) * sizeof(half);
                            kv_p1 = *reinterpret_cast<const uint4 *>(keyHeadBase + std::size_t(sPhys[tok1]) * keyTokStride + off1);
                        }
                        else kv_p1 = make_uint4(0u, 0u, 0u, 0u);
                    };
                    auto stageKS = [&]() __attribute__((always_inline)) {
                        const int t = fa2FreshTid();
                        const int tok0 = t >> 3, bp0 = ((t >> 1) & 3) * 8 + (t & 1) * 4;
                        u.qk.sK[bp0 + 0][tok0] = __builtin_bit_cast(half2, kv_p0.x);
                        u.qk.sK[bp0 + 1][tok0] = __builtin_bit_cast(half2, kv_p0.y);
                        u.qk.sK[bp0 + 2][tok0] = __builtin_bit_cast(half2, kv_p0.z);
                        u.qk.sK[bp0 + 3][tok0] = __builtin_bit_cast(half2, kv_p0.w);
                        const int idx1 = t + 256;
                        const int tok1 = idx1 >> 3, bp1 = ((idx1 >> 1) & 3) * 8 + (idx1 & 1) * 4;
                        u.qk.sK[bp1 + 0][tok1] = __builtin_bit_cast(half2, kv_p1.x);
                        u.qk.sK[bp1 + 1][tok1] = __builtin_bit_cast(half2, kv_p1.y);
                        u.qk.sK[bp1 + 2][tok1] = __builtin_bit_cast(half2, kv_p1.z);
                        u.qk.sK[bp1 + 3][tok1] = __builtin_bit_cast(half2, kv_p1.w);
                    };

                    issueKS(0);
                    stageKS();
                    __syncthreads();
#pragma unroll 1
                    for (int dp_blk = 0; dp_blk < 32; dp_blk += 8)
                    {
                        if (dp_blk + 8 < 32) issueKS(dp_blk + 8);
                        {
                            const int t = fa2FreshTid(), wave = t >> 6, lane = t & 63;
                            const int mr = Wide12 ? (lane & 3) : (lane & 1);
                            const int nc = Wide12 ? (lane >> 2) : (lane >> 1);
                            const int qb = wave * 32 + dp_blk, kb = wave * 8, hBase = mr * 3;
#pragma unroll InnerUnroll
                            for (int dp = 0; dp < 8; ++dp)
                            {
                                const NativePair q0 = __builtin_bit_cast(NativePair, sQ[qb + dp][hBase + 0]);
                                const NativePair q1 = __builtin_bit_cast(NativePair, sQ[qb + dp][hBase + 1]);
                                const NativePair q2 = __builtin_bit_cast(NativePair, sQ[qb + dp][hBase + 2]);
                                if constexpr (Wide12)
                                {
                                    const uint4 kv = *reinterpret_cast<const uint4 *>(&u.qk.sK[kb + dp][nc * 4]);
                                    const NativePair k4[4] = {
                                        __builtin_bit_cast(NativePair, kv.x), __builtin_bit_cast(NativePair, kv.y),
                                        __builtin_bit_cast(NativePair, kv.z), __builtin_bit_cast(NativePair, kv.w)};
#pragma unroll
                                    for (int j = 0; j < 4; ++j)
                                    {
                                        sc[0][j] = __builtin_amdgcn_fdot2(q0, k4[j], sc[0][j], false);
                                        sc[1][j] = __builtin_amdgcn_fdot2(q1, k4[j], sc[1][j], false);
                                        sc[2][j] = __builtin_amdgcn_fdot2(q2, k4[j], sc[2][j], false);
                                    }
                                }
                                else
                                {
                                    const uint2 kv = *reinterpret_cast<const uint2 *>(&u.qk.sK[kb + dp][nc * 2]);
                                    const NativePair k0 = __builtin_bit_cast(NativePair, kv.x);
                                    const NativePair k1 = __builtin_bit_cast(NativePair, kv.y);
                                    sc[0][0] = __builtin_amdgcn_fdot2(q0, k0, sc[0][0], false);
                                    sc[0][1] = __builtin_amdgcn_fdot2(q0, k1, sc[0][1], false);
                                    sc[1][0] = __builtin_amdgcn_fdot2(q1, k0, sc[1][0], false);
                                    sc[1][1] = __builtin_amdgcn_fdot2(q1, k1, sc[1][1], false);
                                    sc[2][0] = __builtin_amdgcn_fdot2(q2, k0, sc[2][0], false);
                                    sc[2][1] = __builtin_amdgcn_fdot2(q2, k1, sc[2][1], false);
                                }
                            }
                        }
                        __syncthreads();
                        if (dp_blk + 8 < 32) { stageKS(); __syncthreads(); }
                    }

                    // Fixed-order 4-quarter D reduction: (sc0 + r1) + (r2 + r3) -> u.red.sRed[0]
                    {
                        const int t = fa2FreshTid(), wave = t >> 6, lane = t & 63;
                        const int mr = Wide12 ? (lane & 3) : (lane & 1);
                        const int nc = Wide12 ? (lane >> 2) : (lane >> 1);
                        if (wave > 0)
                        {
#pragma unroll
                            for (int i = 0; i < 3; ++i)
                            {
                                float *dst = &u.red.sRed[wave - 1][mr * 3 + i][nc * NC];
#pragma unroll
                                for (int j = 0; j < NC; ++j) dst[j] = sc[i][j];
                            }
                        }
                        __syncthreads();
                        if (wave == 0)
                        {
#pragma unroll
                            for (int i = 0; i < 3; ++i)
                            {
                                const int m = mr * 3 + i, n = nc * NC;
#pragma unroll
                                for (int j = 0; j < NC; ++j)
                                {
                                    u.red.sRed[0][m][n + j] = (sc[i][j] + u.red.sRed[0][m][n + j]) +
                                                              (u.red.sRed[1][m][n + j] + u.red.sRed[2][m][n + j]);
                                }
                            }
                        }
                    }
                    __syncthreads();

                    // Parallel 4-wave local-max softmax + sML[0..3] + packed half2 u.pv.sP publication.
                    {
                        const int t = fa2FreshTid(), wave = t >> 6, lane = t & 63;
                        auto doSoftmaxHead = [&](int hi) __attribute__((always_inline)) {
                            std::uint16_t lo = 0u;
                            if (hi < gSize)
                            {
                                const float v = (lane < count) ? u.red.sRed[0][hi][lane] : -INFINITY;
                                float tm = v;
#pragma unroll
                                for (int d = 32; d; d >>= 1) tm = fmaxf(tm, __shfl_xor(tm, d, 64));
                                const float m_old = sM_old[hi];
                                if (__builtin_isfinite(m_old) && tm < m_old)
                                {
                                    const float eff_tm = fmaxf(tm, m_old - 64.0f);
                                    const float ex = (lane < count) ? expf(v - eff_tm) : 0.0f;
                                    lo = __half_as_ushort(__float2half_rn(ex));
                                    const std::uint64_t any_nz = __ballot(lo != 0u);
                                    float td = ex;
#pragma unroll
                                    for (int d = 32; d; d >>= 1) td += __shfl_xor(td, d, 64);
                                    if (lane == 0)
                                    {
                                        if (any_nz != 0ull)
                                        {
                                            sML[hi][0] = eff_tm;
                                            sML[hi][1] = td;
                                            sML[hi][2] = expf(eff_tm - m_old);
                                            sML[hi][3] = expf(m_old - eff_tm);
                                        }
                                        else
                                        {
                                            sML[hi][0] = m_old;
                                            sML[hi][1] = 0.0f;
                                            sML[hi][2] = 1.0f;
                                            sML[hi][3] = 1.0f;
                                        }
                                    }
                                }
                                else
                                {
                                    const float ex = (lane < count) ? expf(v - tm) : 0.0f;
                                    lo = __half_as_ushort(__float2half_rn(ex));
                                    float td = ex;
#pragma unroll
                                    for (int d = 32; d; d >>= 1) td += __shfl_xor(td, d, 64);
                                    if (lane == 0)
                                    {
                                        sML[hi][0] = tm;
                                        sML[hi][1] = td;
                                        sML[hi][2] = (__builtin_isfinite(m_old) && tm > m_old) ? expf(m_old - tm) : 1.0f;
                                        sML[hi][3] = 1.0f;
                                        sM_old[hi] = fmaxf(m_old, tm);
                                    }
                                }
                            }
                            else if (lane == 0)
                            {
                                sML[hi][0] = -INFINITY;
                                sML[hi][1] = 0.0f;
                                sML[hi][2] = 1.0f;
                                sML[hi][3] = 1.0f;
                            }
                            const std::uint16_t hi_b = static_cast<std::uint16_t>(__shfl_xor(int(lo), 1, 64));
                            if ((lane & 1) == 0)
                                u.pv.sP[lane >> 1][hi] = __builtin_bit_cast(half2, std::uint32_t(lo) | (std::uint32_t(hi_b) << 16));
                        };
                        if constexpr (Wide12)
                        {
#pragma unroll 1
                            for (int i = 0; i < 3; ++i) doSoftmaxHead(wave * 3 + i);
                        }
                        else
                        {
                            for (int hi = wave; hi < QSlots; hi += 4) doSoftmaxHead(hi);
                        }
                    }
                    __syncthreads();

                    // Rescale O[3][NC] while prefetching V(0) using retained sPhys!
                    uint4 ve_p{}, vo_p{};
                    auto issueVS = [&](int tc) __attribute__((always_inline)) {
                        const int t = fa2FreshTid(), tp = t >> 5, d8 = t & 31;
                        const int tlim = min(16, count - tc);
                        const std::size_t colOff = std::size_t(d8) * 16u;
                        ve_p = (tp * 2 < tlim)
                            ? *reinterpret_cast<const uint4 *>(valHeadBase + std::size_t(sPhys[tc + tp * 2]) * valTokStride + colOff)
                            : make_uint4(0u, 0u, 0u, 0u);
                        vo_p = (tp * 2 + 1 < tlim)
                            ? *reinterpret_cast<const uint4 *>(valHeadBase + std::size_t(sPhys[tc + tp * 2 + 1]) * valTokStride + colOff)
                            : make_uint4(0u, 0u, 0u, 0u);
                    };
                    auto stageVS = [&]() __attribute__((always_inline)) {
                        const int t = fa2FreshTid(), tp = t >> 5, d8 = t & 31;
                        auto packPair = [&](std::uint32_t a, std::uint32_t b, int db) __attribute__((always_inline)) {
                            u.pv.sV[tp][db + 0] = __builtin_bit_cast(half2, (a & 0xFFFFu) | ((b & 0xFFFFu) << 16));
                            u.pv.sV[tp][db + 1] = __builtin_bit_cast(half2, (a >> 16) | (b & 0xFFFF0000u));
                        };
                        packPair(ve_p.x, vo_p.x, d8 * 8 + 0); packPair(ve_p.y, vo_p.y, d8 * 8 + 2);
                        packPair(ve_p.z, vo_p.z, d8 * 8 + 4); packPair(ve_p.w, vo_p.w, d8 * 8 + 6);
                    };
                    issueVS(0);
                    {
                        const int mr = Wide12 ? (fa2FreshTid() & 3) : (fa2FreshTid() & 1);
#pragma unroll
                        for (int i = 0; i < 3; ++i)
                        {
                            const int hi = mr * 3 + i;
                            const float tm = sML[hi][0], td = sML[hi][1];
                            if (td > 0.0f)
                            {
                                if (rowL[i] <= 0.0f)
                                {
                                    rowM[i] = tm;
                                    rowL[i] = td;
                                }
                                else if (tm == rowM[i])
                                {
                                    rowL[i] += td;
                                }
                                else if (tm > rowM[i])
                                {
                                    const float prev_sc = sML[hi][2];
#pragma unroll
                                    for (int j = 0; j < NC; ++j) O[i][j] *= prev_sc;
                                    rowL[i] = fmaf(rowL[i], prev_sc, td);
                                    rowM[i] = tm;
                                }
                                else
                                {
                                    const float up_sc = sML[hi][3];
                                    const float dn_sc = sML[hi][2];
#pragma unroll
                                    for (int j = 0; j < NC; ++j) O[i][j] *= up_sc;
                                    rowL[i] = fmaf(td, dn_sc, rowL[i]);
                                }
                            }
                        }
                    }
                    stageVS();
                    __syncthreads();

#pragma unroll 1
                    for (int tc = 0; tc < count; tc += 16)
                    {
                        if (tc + 16 < count) issueVS(tc + 16);
                        {
                            const int t = fa2FreshTid();
                            const int mr = Wide12 ? (t & 3) : (t & 1);
                            const int dc = Wide12 ? (t >> 2) : (t >> 1);
                            const int p_base = tc >> 1, hBase = mr * 3;
#pragma unroll InnerUnroll
                            for (int k = 0; k < 8; ++k)
                            {
                                const NativePair p0 = __builtin_bit_cast(NativePair, u.pv.sP[p_base + k][hBase + 0]);
                                const NativePair p1 = __builtin_bit_cast(NativePair, u.pv.sP[p_base + k][hBase + 1]);
                                const NativePair p2 = __builtin_bit_cast(NativePair, u.pv.sP[p_base + k][hBase + 2]);
                                if constexpr (Wide12)
                                {
                                    const uint4 vv = *reinterpret_cast<const uint4 *>(&u.pv.sV[k][dc * 4]);
                                    const NativePair v4[4] = {
                                        __builtin_bit_cast(NativePair, vv.x), __builtin_bit_cast(NativePair, vv.y),
                                        __builtin_bit_cast(NativePair, vv.z), __builtin_bit_cast(NativePair, vv.w)};
#pragma unroll
                                    for (int j = 0; j < 4; ++j)
                                    {
                                        O[0][j] = __builtin_amdgcn_fdot2(p0, v4[j], O[0][j], false);
                                        O[1][j] = __builtin_amdgcn_fdot2(p1, v4[j], O[1][j], false);
                                        O[2][j] = __builtin_amdgcn_fdot2(p2, v4[j], O[2][j], false);
                                    }
                                }
                                else
                                {
                                    const uint2 vv = *reinterpret_cast<const uint2 *>(&u.pv.sV[k][dc * 2]);
                                    const NativePair v0 = __builtin_bit_cast(NativePair, vv.x);
                                    const NativePair v1 = __builtin_bit_cast(NativePair, vv.y);
                                    O[0][0] = __builtin_amdgcn_fdot2(p0, v0, O[0][0], false);
                                    O[0][1] = __builtin_amdgcn_fdot2(p0, v1, O[0][1], false);
                                    O[1][0] = __builtin_amdgcn_fdot2(p1, v0, O[1][0], false);
                                    O[1][1] = __builtin_amdgcn_fdot2(p1, v1, O[1][1], false);
                                    O[2][0] = __builtin_amdgcn_fdot2(p2, v0, O[2][0], false);
                                    O[2][1] = __builtin_amdgcn_fdot2(p2, v1, O[2][1], false);
                                }
                            }
                        }
                        if (tc + 16 < count) { __syncthreads(); stageVS(); __syncthreads(); }
                    }
                    {
                        const int mr = Wide12 ? (fa2FreshTid() & 3) : (fa2FreshTid() & 1);
#pragma unroll
                        for (int i = 0; i < 3; ++i)
                        {
                            const int hi = mr * 3 + i;
                            if (sML[hi][1] > 0.0f && sML[hi][0] < rowM[i])
                            {
                                const float dn_sc = sML[hi][2];
#pragma unroll
                                for (int j = 0; j < NC; ++j) O[i][j] *= dn_sc;
                            }
                        }
                    }
                    if (begin + Parts * BN < total) __syncthreads();
                    consumed += count;
                }

                {
                    const int t = fa2FreshTid();
                    const int mr = Wide12 ? (t & 3) : (t & 1);
                    const int dc = Wide12 ? (t >> 2) : (t >> 1);
#pragma unroll
                    for (int i = 0; i < 3; ++i)
                    {
                        const int hi = mr * 3 + i;
                        if (hi < gSize)
                        {
                            const int dstHead = grpLo + hi;
                            const bool isFirstHi = (hi == 0);
                            if constexpr (Parts == 1)
                            {
                                require(isfinite(rowL[i]) && rowL[i] > 0.0f);
                                const std::size_t rowHeadOff = (std::size_t(row) * p.query_heads + dstHead) * 256 + dc * NC;
                                if constexpr (Wide12)
                                {
                                    float v0 = O[i][0] / rowL[i], v1 = O[i][1] / rowL[i], v2 = O[i][2] / rowL[i], v3 = O[i][3] / rowL[i];
                                    if (p.gate)
                                    {
                                        const float4 g = *reinterpret_cast<const float4 *>(p.gate + rowHeadOff);
                                        v0 *= 1.0f / (1.0f + expf(-g.x));
                                        v1 *= 1.0f / (1.0f + expf(-g.y));
                                        v2 *= 1.0f / (1.0f + expf(-g.z));
                                        v3 *= 1.0f / (1.0f + expf(-g.w));
                                    }
                                    *reinterpret_cast<float4 *>(p.output + rowHeadOff) = make_float4(v0, v1, v2, v3);
                                }
                                else
                                {
                                    float v0 = O[i][0] / rowL[i], v1 = O[i][1] / rowL[i];
                                    if (p.gate)
                                    {
                                        const float2 g = *reinterpret_cast<const float2 *>(p.gate + rowHeadOff);
                                        v0 *= 1.0f / (1.0f + expf(-g.x));
                                        v1 *= 1.0f / (1.0f + expf(-g.y));
                                    }
                                    *reinterpret_cast<float2 *>(p.output + rowHeadOff) = make_float2(v0, v1);
                                }
                                if (dc == 0 && p.observations)
                                {
                                    QwenSparseAttentionObservation obs{};
                                    obs.selected_tokens = static_cast<std::uint32_t>(total);
                                    obs.key_elements = isFirstHi ? static_cast<std::uint64_t>(total) * 256u : 0u;
                                    obs.value_elements = isFirstHi ? static_cast<std::uint64_t>(total) * 256u : 0u;
                                    p.observations[row * p.query_heads + dstHead] = obs;
                                }
                            }
                            else
                            {
                                auto &partial = p.gpu_partials[(std::size_t(row) * p.query_heads + dstHead) * Parts + part];
                                if constexpr (Wide12)
                                {
                                    *reinterpret_cast<float4 *>(partial.weighted + dc * 4) =
                                        make_float4(O[i][0], O[i][1], O[i][2], O[i][3]);
                                }
                                else
                                {
                                    *reinterpret_cast<float2 *>(partial.weighted + dc * 2) =
                                        make_float2(O[i][0], O[i][1]);
                                }
                                if (dc == 0)
                                {
                                    partial.maximum = rowM[i];
                                    partial.denominator = rowL[i];
                                    partial.key_elements = isFirstHi ? static_cast<std::uint32_t>(consumed * 256) : 0u;
                                    partial.value_elements = isFirstHi ? static_cast<std::uint32_t>(consumed * 256) : 0u;
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            }
        };

        if (gSize > 6) runSparseGroup.template operator()<true>();
        else runSparseGroup.template operator()<false>();
    }
    if constexpr (Parts == 1)
    {
        const int t = fa2FreshTid();
        if (p.observations && t >= liveR && t < BM)
        {
            const int row = r0 + t;
            if (row < p.row_capacity)
                p.observations[row * p.query_heads + head] = {};
        }
    }
}

/** @brief Maximum single-head KV byte extent admitted to 32-bit unsigned-positive `saddr+vaddr` global loads (bit 31 guaranteed 0). */
inline constexpr std::uint64_t kFA2SparseMaxOff32Bytes = 0x7F000000ull;

/** @brief Pack the low IEEE-754 binary16 lanes of `a` (even token) and `b` (odd token) via single-cycle `v_perm_b32`. */
__device__ __forceinline__ std::uint32_t fa2SparsePermLo(std::uint32_t a, std::uint32_t b) noexcept
{
    return __builtin_amdgcn_perm(b, a, 0x05040100u);
}

/** @brief Pack the high IEEE-754 binary16 lanes of `a` (even token) and `b` (odd token) via single-cycle `v_perm_b32`. */
__device__ __forceinline__ std::uint32_t fa2SparsePermHi(std::uint32_t a, std::uint32_t b) noexcept
{
    return __builtin_amdgcn_perm(b, a, 0x07060302u);
}

/** @brief Hoist a wave-uniform FP32 scalar into an SGPR via `v_readfirstlane_b32`. */
__device__ __forceinline__ float fa2SparseReadFirstLaneF32(float x) noexcept
{
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, x)));
#else
    return x;
#endif
}

/** @brief Wave64 XOR lane swap using GFX9 `ds_swizzle` (`0x401f`=16, `0x201f`=8, `0x101f`=4) or `__shfl_xor`. */
template<int Pat>
__device__ __forceinline__ float fa2SparseSwizzleF32(float x) noexcept
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    return __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, x), Pat));
#else
    constexpr int d = (Pat == 0x401f) ? 16 : ((Pat == 0x201f) ? 8 : 4);
    return __shfl_xor(x, d, 64);
#endif
}

/** @brief Wave64 intra-quad XOR addition using GFX9 DPP (`0x4E`=XOR 2, `0xB1`=XOR 1) or `__shfl_xor`. */
template<int Pat>
__device__ __forceinline__ float fa2SparseDppAddF32(float x) noexcept
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    return x + __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(x), Pat, 0xf, 0xf, true));
#else
    constexpr int d = (Pat == 0x4E) ? 2 : 1;
    return x + __shfl_xor(x, d, 64);
#endif
}

/** @brief Swap adjacent even/odd lanes' FP16 bits (`XOR 1`) for packing `half2` probability pairs in `vP`. */
__device__ __forceinline__ std::uint16_t fa2SparseSwapOddEvenU16(std::uint16_t lo) noexcept
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    return static_cast<std::uint16_t>(__builtin_amdgcn_mov_dpp(int(lo), 0xB1, 0xf, 0xf, true));
#else
    return static_cast<std::uint16_t>(__shfl_xor(int(lo), 1, 64));
#endif
}

/**
 * @brief Zero-LDS 3-head interleaved wave64 maximum reduction into wave-uniform SGPRs.
 * @details On GFX9 (`gfx906`), interleaves all three heads across the 6-step DPP butterfly
 *          (`quad_perm:[1,0,3,2]` -> `quad_perm:[2,3,0,1]` -> `row_shr:4` -> `row_shr:8` ->
 *          `row_bcast:15` -> `row_bcast:31`) so every same-register DPP is separated by 2 VALU
 *          instructions (zero inner `s_nop`s). The leading `s_nop 1` strictly satisfies the
 *          2-cycle `VALU -> DPP` RAW hazard when LLVM schedules `v_cndmask`/`v_mov` immediately
 *          prior, and `s_nop 0` guards the trailing `v_readlane_b32(..., 63)`. Exact IEEE `fmaxf`
 *          associativity/commutativity guarantees bit-identical maxima vs `__shfl_xor(32..1)`.
 */
__device__ __forceinline__ void fa2SparseDppMax64_3H(
    float x0, float x1, float x2, float &m0, float &m1, float &m2) noexcept
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    std::uint32_t s0, s1, s2;
    asm volatile(
        "s_nop 1\n\t"
        "v_max_f32_dpp %3, %3, %3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
        "v_max_f32_dpp %4, %4, %4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
        "v_max_f32_dpp %5, %5, %5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
        "v_max_f32_dpp %3, %3, %3 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
        "v_max_f32_dpp %4, %4, %4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
        "v_max_f32_dpp %5, %5, %5 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
        "v_max_f32_dpp %3, %3, %3 row_shr:4 row_mask:0xf bank_mask:0xf\n\t"
        "v_max_f32_dpp %4, %4, %4 row_shr:4 row_mask:0xf bank_mask:0xf\n\t"
        "v_max_f32_dpp %5, %5, %5 row_shr:4 row_mask:0xf bank_mask:0xf\n\t"
        "v_max_f32_dpp %3, %3, %3 row_shr:8 row_mask:0xf bank_mask:0xf\n\t"
        "v_max_f32_dpp %4, %4, %4 row_shr:8 row_mask:0xf bank_mask:0xf\n\t"
        "v_max_f32_dpp %5, %5, %5 row_shr:8 row_mask:0xf bank_mask:0xf\n\t"
        "v_max_f32_dpp %3, %3, %3 row_bcast:15 row_mask:0xa bank_mask:0xf\n\t"
        "v_max_f32_dpp %4, %4, %4 row_bcast:15 row_mask:0xa bank_mask:0xf\n\t"
        "v_max_f32_dpp %5, %5, %5 row_bcast:15 row_mask:0xa bank_mask:0xf\n\t"
        "v_max_f32_dpp %3, %3, %3 row_bcast:31 row_mask:0xc bank_mask:0xf\n\t"
        "v_max_f32_dpp %4, %4, %4 row_bcast:31 row_mask:0xc bank_mask:0xf\n\t"
        "v_max_f32_dpp %5, %5, %5 row_bcast:31 row_mask:0xc bank_mask:0xf\n\t"
        "s_nop 0\n\t"
        "v_readlane_b32 %0, %3, 63\n\t"
        "v_readlane_b32 %1, %4, 63\n\t"
        "v_readlane_b32 %2, %5, 63"
        : "=&s"(s0), "=&s"(s1), "=&s"(s2), "+v"(x0), "+v"(x1), "+v"(x2));
    m0 = __builtin_bit_cast(float, s0);
    m1 = __builtin_bit_cast(float, s1);
    m2 = __builtin_bit_cast(float, s2);
#else
    auto reduceMax = [](float x) noexcept -> float {
        x = fmaxf(x, __shfl_xor(x, 32, 64));
        x = fmaxf(x, __shfl_xor(x, 16, 64));
        x = fmaxf(x, __shfl_xor(x, 8, 64));
        x = fmaxf(x, __shfl_xor(x, 4, 64));
        x = fmaxf(x, __shfl_xor(x, 2, 64));
        x = fmaxf(x, __shfl_xor(x, 1, 64));
        return fa2SparseReadFirstLaneF32(x);
    };
    m0 = reduceMax(x0);
    m1 = reduceMax(x1);
    m2 = reduceMax(x2);
#endif
}

/**
 * @brief 3-head interleaved exact wave64 XOR-butterfly sum matching `for (d = 32; d; d >>= 1)` bit-for-bit.
 * @details Issuing all three heads' `ds_bpermute` / `ds_swizzle` before their floating-point adds hides
 *          LDS shuffle latency while preserving the exact fixed binary-tree reduction order per head.
 */
__device__ __forceinline__ void fa2SparseExactXorSum64_3H(
    float x0, float x1, float x2, float &r0, float &r1, float &r2) noexcept
{
    const float p0a = __shfl_xor(x0, 32, 64), p1a = __shfl_xor(x1, 32, 64), p2a = __shfl_xor(x2, 32, 64);
    x0 += p0a; x1 += p1a; x2 += p2a;
    const float p0b = fa2SparseSwizzleF32<0x401f>(x0), p1b = fa2SparseSwizzleF32<0x401f>(x1), p2b = fa2SparseSwizzleF32<0x401f>(x2);
    x0 += p0b; x1 += p1b; x2 += p2b;
    const float p0c = fa2SparseSwizzleF32<0x201f>(x0), p1c = fa2SparseSwizzleF32<0x201f>(x1), p2c = fa2SparseSwizzleF32<0x201f>(x2);
    x0 += p0c; x1 += p1c; x2 += p2c;
    const float p0d = fa2SparseSwizzleF32<0x101f>(x0), p1d = fa2SparseSwizzleF32<0x101f>(x1), p2d = fa2SparseSwizzleF32<0x101f>(x2);
    x0 += p0d; x1 += p1d; x2 += p2d;
    x0 = fa2SparseDppAddF32<0x4E>(x0); x1 = fa2SparseDppAddF32<0x4E>(x1); x2 = fa2SparseDppAddF32<0x4E>(x2);
    x0 = fa2SparseDppAddF32<0xB1>(x0); x1 = fa2SparseDppAddF32<0xB1>(x1); x2 = fa2SparseDppAddF32<0xB1>(x2);
    r0 = fa2SparseReadFirstLaneF32(x0);
    r1 = fa2SparseReadFirstLaneF32(x1);
    r2 = fa2SparseReadFirstLaneF32(x2);
}

/**
 * @brief Broadcast 4 consecutive `half2` query pairs from wave-resident `vQ[0..2]` via immediate
 *        `v_readlane_b32` and accumulate 3 heads' `v_dot2_f32_f16` against 1 `uint4` K block.
 * @details Immediate lane selectors (`"n"`) eliminate runtime SGPR lane-index stalls on gfx906 and
 *          keep SGPR/VGPR pressure strictly spill-free (`PRIV=0, VS=0, SS=0`) on both gfx906 and gfx1100.
 */
template<int BaseLane>
__device__ __forceinline__ void fa2SparseDotU4vQ3H(
    std::uint32_t vq0, std::uint32_t vq1, std::uint32_t vq2,
    uint4 k, float &a0, float &a1, float &a2) noexcept
{
    const std::uint32_t ka[4] = {k.x, k.y, k.z, k.w};
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX9__) || defined(__GFX11__))
#pragma unroll
    for (int dd = 0; dd < 4; ++dd)
    {
        std::uint32_t s0, s1, s2;
        asm volatile(
            "v_readlane_b32 %0, %6, %9\n\t"
            "v_readlane_b32 %1, %7, %9\n\t"
            "v_readlane_b32 %2, %8, %9\n\t"
            "v_dot2_f32_f16 %3, %0, %10, %3\n\t"
            "v_dot2_f32_f16 %4, %1, %10, %4\n\t"
            "v_dot2_f32_f16 %5, %2, %10, %5"
            : "=&s"(s0), "=&s"(s1), "=&s"(s2), "+v"(a0), "+v"(a1), "+v"(a2)
            : "v"(vq0), "v"(vq1), "v"(vq2), "n"(BaseLane + dd), "v"(ka[dd]));
    }
#else
    using NativePair = _Float16 __attribute__((ext_vector_type(2)));
#pragma unroll
    for (int dd = 0; dd < 4; ++dd)
    {
        const NativePair pk = __builtin_bit_cast(NativePair, ka[dd]);
        const NativePair pq0 = __builtin_bit_cast(NativePair, __shfl(int(vq0), BaseLane + dd, 64));
        const NativePair pq1 = __builtin_bit_cast(NativePair, __shfl(int(vq1), BaseLane + dd, 64));
        const NativePair pq2 = __builtin_bit_cast(NativePair, __shfl(int(vq2), BaseLane + dd, 64));
        a0 = __builtin_amdgcn_fdot2(pq0, pk, a0, false);
        a1 = __builtin_amdgcn_fdot2(pq1, pk, a1, false);
        a2 = __builtin_amdgcn_fdot2(pq2, pk, a2, false);
    }
#endif
}

/**
 * @brief Broadcast 3 heads' packed `half2` softmax weights from wave-resident `vP[0..2]` at compile-time
 *        even `Lane` (`0, 2, ..., 14`) and accumulate 12 `v_dot2_f32_f16` (1:4 `readlane:fdot2` ratio).
 */
template<int Lane>
__device__ __forceinline__ void fa2SparseDotP3vPImm4(
    std::uint32_t vp0, std::uint32_t vp1, std::uint32_t vp2,
    uint4 vv, float (&O)[3][4]) noexcept
{
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX9__) || defined(__GFX11__))
    std::uint32_t s0, s1, s2;
    asm volatile(
        "v_readlane_b32 %0, %15, %18\n\t"
        "v_readlane_b32 %1, %16, %18\n\t"
        "v_readlane_b32 %2, %17, %18\n\t"
        "v_dot2_f32_f16 %3,  %0, %19, %3\n\t"
        "v_dot2_f32_f16 %4,  %0, %20, %4\n\t"
        "v_dot2_f32_f16 %5,  %0, %21, %5\n\t"
        "v_dot2_f32_f16 %6,  %0, %22, %6\n\t"
        "v_dot2_f32_f16 %7,  %1, %19, %7\n\t"
        "v_dot2_f32_f16 %8,  %1, %20, %8\n\t"
        "v_dot2_f32_f16 %9,  %1, %21, %9\n\t"
        "v_dot2_f32_f16 %10, %1, %22, %10\n\t"
        "v_dot2_f32_f16 %11, %2, %19, %11\n\t"
        "v_dot2_f32_f16 %12, %2, %20, %12\n\t"
        "v_dot2_f32_f16 %13, %2, %21, %13\n\t"
        "v_dot2_f32_f16 %14, %2, %22, %14"
        : "=&s"(s0), "=&s"(s1), "=&s"(s2),
          "+v"(O[0][0]), "+v"(O[0][1]), "+v"(O[0][2]), "+v"(O[0][3]),
          "+v"(O[1][0]), "+v"(O[1][1]), "+v"(O[1][2]), "+v"(O[1][3]),
          "+v"(O[2][0]), "+v"(O[2][1]), "+v"(O[2][2]), "+v"(O[2][3])
        : "v"(vp0), "v"(vp1), "v"(vp2), "n"(Lane), "v"(vv.x), "v"(vv.y), "v"(vv.z), "v"(vv.w));
#else
    using NativePair = _Float16 __attribute__((ext_vector_type(2)));
    const NativePair p0 = __builtin_bit_cast(NativePair, __shfl(int(vp0), Lane, 64));
    const NativePair p1 = __builtin_bit_cast(NativePair, __shfl(int(vp1), Lane, 64));
    const NativePair p2 = __builtin_bit_cast(NativePair, __shfl(int(vp2), Lane, 64));
    const NativePair vx = __builtin_bit_cast(NativePair, vv.x), vy = __builtin_bit_cast(NativePair, vv.y);
    const NativePair vz = __builtin_bit_cast(NativePair, vv.z), vw = __builtin_bit_cast(NativePair, vv.w);
    O[0][0] = __builtin_amdgcn_fdot2(p0, vx, O[0][0], false);
    O[0][1] = __builtin_amdgcn_fdot2(p0, vy, O[0][1], false);
    O[0][2] = __builtin_amdgcn_fdot2(p0, vz, O[0][2], false);
    O[0][3] = __builtin_amdgcn_fdot2(p0, vw, O[0][3], false);
    O[1][0] = __builtin_amdgcn_fdot2(p1, vx, O[1][0], false);
    O[1][1] = __builtin_amdgcn_fdot2(p1, vy, O[1][1], false);
    O[1][2] = __builtin_amdgcn_fdot2(p1, vz, O[1][2], false);
    O[1][3] = __builtin_amdgcn_fdot2(p1, vw, O[1][3], false);
    O[2][0] = __builtin_amdgcn_fdot2(p2, vx, O[2][0], false);
    O[2][1] = __builtin_amdgcn_fdot2(p2, vy, O[2][1], false);
    O[2][2] = __builtin_amdgcn_fdot2(p2, vz, O[2][2], false);
    O[2][3] = __builtin_amdgcn_fdot2(p2, vw, O[2][3], false);
#endif
}

using FA2SparseU32x4 = std::uint32_t __attribute__((ext_vector_type(4)));

/** @brief Hoist a wave-uniform 64-bit pointer into an SGPR pair for `global_load_{dwordx4,b128}` `saddr`. */
__device__ __forceinline__ std::uint64_t fa2SparseUniformBase(const void *base) noexcept
{
    const std::uint64_t addr = reinterpret_cast<std::uint64_t>(base);
    const std::uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(addr & 0xffffffffull));
    const std::uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(addr >> 32));
    return std::uint64_t(lo) | (std::uint64_t(hi) << 32);
}

/**
 * @brief Issue a 128-bit global load using a 64-bit SGPR base, 32-bit VGPR byte offset (`< 0x7F000000`), and literal offset.
 * @details Avoids quarter-rate `v_mad_u64_u32` address arithmetic on gfx906/gfx1100. Callers MUST pair every
 *          outstanding load pair with `fa2SparseWaitVmcnt0(a, b)` before consuming the loaded VGPRs, because
 *          LLVM's `SIInsertWaitcnts` does not automatically track opaque inline-asm global loads across CFG paths.
 */
template<int ImmOff = 0>
__device__ __forceinline__ uint4 fa2SparseGldU4Off32(std::uint64_t sbase, std::uint32_t voff) noexcept
{
    static_assert(ImmOff >= 0 && ImmOff <= 4080 && (ImmOff % 16) == 0,
                  "AMDGPU global 128-bit load immediate offset must be 16B-aligned in [0, 4080]");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    FA2SparseU32x4 v;
    if constexpr (ImmOff == 0)
        asm volatile("global_load_b128 %0, %1, %2" : "=v"(v) : "v"(voff), "s"(sbase));
    else
        asm volatile("global_load_b128 %0, %1, %2 offset:%3" : "=v"(v) : "v"(voff), "s"(sbase), "i"(ImmOff));
    return make_uint4(v[0], v[1], v[2], v[3]);
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    FA2SparseU32x4 v;
    if constexpr (ImmOff == 0)
        asm volatile("global_load_dwordx4 %0, %1, %2" : "=v"(v) : "v"(voff), "s"(sbase));
    else
        asm volatile("global_load_dwordx4 %0, %1, %2 offset:%3" : "=v"(v) : "v"(voff), "s"(sbase), "i"(ImmOff));
    return make_uint4(v[0], v[1], v[2], v[3]);
#else
    return *reinterpret_cast<const uint4 *>(
        reinterpret_cast<const std::byte *>(static_cast<std::uintptr_t>(sbase)) +
        static_cast<std::size_t>(voff) + static_cast<std::size_t>(ImmOff));
#endif
}

/**
 * @brief Data-dependency-bound `s_waitcnt vmcnt(0)` barrier for a pair of `fa2SparseGldU4Off32` results.
 * @details Binding `a` and `b` as `"+v"` prevents MachineScheduler from hoisting any downstream `ds_write`
 *          or `v_perm_b32` above the wait while allowing independent `dotK`/`dotV` work to overlap the loads
 *          without a `"memory"` clobber that would serialize `sPhys` LDS reads.
 */
__device__ __forceinline__ void fa2SparseWaitVmcnt0(uint4 &a, uint4 &b) noexcept
{
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX9__) || defined(__GFX11__))
    FA2SparseU32x4 va = {a.x, a.y, a.z, a.w};
    FA2SparseU32x4 vb = {b.x, b.y, b.z, b.w};
    asm volatile("s_waitcnt vmcnt(0)" : "+v"(va), "+v"(vb));
    a = make_uint4(va[0], va[1], va[2], va[3]);
    b = make_uint4(vb[0], vb[1], vb[2], vb[3]);
#else
    (void)a;
    (void)b;
#endif
}

/**
 * @brief Unified proven-sparse (`prefix_tokens >= 2051`) FP16 FA2 prefill kernel (wave-resident `vQ`/`vP`).
 *
 * Keeps all query halves (`vQ[6]` across the 64 wave lanes), all 4 K-quarter partial sums, all online
 * softmax statistics (`rM[3]`, `rL[3]` in SGPRs), and all packed probability pairs (`vP[3]`) completely
 * inside registers—eliminating `sQ`, `sRed`, `sP`, `sML`, `sM_old`, and cross-wave QK/softmax barriers:
 * - **Minimal zero-bank-conflict LDS (`8,448 B` for BOTH `Wide12=true` and `Wide12=false`)**:
 *   - `sPhys[64]` (`256 B`): physical row offsets for the active 64-token micro-tile.
 *   - `u.qk.sK[64][8]` (`8,192 B`): full 128 B contiguous K-quarter stripes with 3-bit XOR bank bijection
 *     `sw = (u4 ^ (tok & 7))` giving `0.00%` `LDSBankConflict` on both `stageK` writes and wait-free
 *     `kA/kB` ping-pong `dotQtr` reads (`s_waitcnt lgkmcnt(1)`).
 *   - `u.pv.sV[8][64]` (`8,192 B`, overlaid with `sK`): 16-token `v_perm_b32` transposed V chunks with
 *     second-half XOR-4 bank swizzle (`32 + (d8 ^ 4)`), consumed via wait-free `vA/vB` ping-pong and
 *     immediate-lane `fa2SparseDotP3vPImm4` (`1:4` `v_readlane:v_dot2`) + `__shfl_down(vP, 16, 64)`.
 * - **Balanced occupancy & `0B` spills on `gfx906` and `gfx1100`**:
 *   - `Wide12=true` (`7..12` heads/KV-group, TP1/TP2): `256` threads (`4` waves × `3` heads), `64` VGPRs
 *     (`4 CTAs/CU` on gfx906, `82.1%` VALU busy).
 *   - `Wide12=false` (`1..6` heads/KV-group, TP4): `128` threads (`2` waves × `3` heads), `73` VGPRs
 *     (`6 CTAs/CU = 12 waves/CU` balanced on gfx906).
 *   - Using `minBlocksPerMultiprocessor = 3` lets LLVM pipeline LDS/VALU without register-pressure
 *     throttling while keeping `PRIV=0 B`, `VS=0`, `SS=0`, and `0` `flat_load` on both `gfx906` and `gfx1100`.
 * - **Bit-identical (`0-ULP`, `memcmp == 0`) vs `selectedAttentionFP16PrefillFA2`**:
 *   exact ascending `fdot2` QK^T within each 64-dim quarter, exact `(q0 + q1) + (q2 + q3)` reduction,
 *   exact 3-head interleaved DPP max + exact XOR-butterfly `32..1` sum, exact no-cutoff `mo - 64.0f`
 *   cold-tile rescaling, exact ascending 16-token PV accumulation, and exact `v *= 1.0f / (1.0f + expf(-g))`.
 * - @tparam Wide12   `true` for GQA group size `7..12` (`256` threads), `false` for `1..6` (`128` threads).
 * - @tparam UseOff32 `true` when K/V token strides match, are `>= 512 B`, and `token_capacity * stride < 0x7F000000`.
 */
template<bool Wide12, bool UseOff32 = false>
__global__ __launch_bounds__(Wide12 ? 256 : 128, 3)
void selectedAttentionFP16PrefillFA2Sparse1Row(QwenSparseAttention p)
{
    constexpr int BN = 64;

    const auto r = replay(p.replay, p.row_capacity, p.token_capacity);
    if (p.terminal_row_only || p.token_capacity <= QwenSparseSelected || r.prefix_tokens < QwenSparseSelected)
        return;
    if constexpr (UseOff32)
    {
        require(p.kv.keys.token_stride_bytes == p.kv.values.token_stride_bytes &&
                p.kv.keys.token_stride_bytes >= 512u &&
                p.kv.keys.token_stride_bytes < kFA2SparseMaxOff32Bytes &&
                static_cast<std::uint64_t>(p.token_capacity) *
                    static_cast<std::uint64_t>(p.kv.keys.token_stride_bytes) < kFA2SparseMaxOff32Bytes);
    }

    const int gqa = __builtin_amdgcn_readfirstlane(p.gqa_group_size);
    const int firstKvGroup = p.query_head_start / gqa;
    const int kvGroup = __builtin_amdgcn_readfirstlane(firstKvGroup + int(blockIdx.x));
    const int kvHead = __builtin_amdgcn_readfirstlane(kvGroup - p.kv_head_start);
    const int grpLo = __builtin_amdgcn_readfirstlane(max(0, kvGroup * gqa - p.query_head_start));
    const int grpHi = __builtin_amdgcn_readfirstlane(min(p.query_heads, (kvGroup + 1) * gqa - p.query_head_start));
    const int gSize = __builtin_amdgcn_readfirstlane(grpHi - grpLo);
    if (gSize <= 0)
        return;

    const int rawRow = __builtin_amdgcn_readfirstlane(int(blockIdx.y));
    if (rawRow >= p.row_capacity)
        return;
    if (rawRow >= r.live_rows)
    {
        if (p.observations)
        {
            const int t = fa2FreshTid();
            if (t < gSize)
                p.observations[rawRow * p.query_heads + (grpLo + t)] = {};
        }
        return;
    }

    // 8,448 B total LDS for both Wide12=true (4 CTAs/CU @ 64v) and Wide12=false (6 CTAs/CU @ 73v).
    __shared__ __align__(16) std::uint32_t sPhys[BN];
    __shared__ __align__(16) union
    {
        struct { alignas(16) uint4 sK[BN][8]; } qk;
        struct { alignas(16) uint4 sV[8][64]; } pv;
    } u;

    const int total = __builtin_amdgcn_readfirstlane(p.selected_count[rawRow]);
    require(total > 0 && total <= QwenSparseSelected);
    int origin = 0, capacity = 0;
    require(detail::resolveMapping(p.kv, r, rawRow, p.token_capacity, origin, capacity));
    origin = __builtin_amdgcn_readfirstlane(origin);
    capacity = __builtin_amdgcn_readfirstlane(capacity);

    const auto *keyHeadBase = static_cast<const std::byte *>(p.kv.keys.data) +
                              std::size_t(kvHead) * p.kv.keys.head_stride_bytes;
    const auto *valHeadBase = static_cast<const std::byte *>(p.kv.values.data) +
                              std::size_t(kvHead) * p.kv.values.head_stride_bytes;
    const std::uint64_t kSbase = UseOff32 ? fa2SparseUniformBase(keyHeadBase) : 0ull;
    const std::uint64_t vSbase = UseOff32 ? fa2SparseUniformBase(valHeadBase) : 0ull;
    const std::uint32_t stride32 =
        __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(p.kv.keys.token_stride_bytes));

    const int tid = fa2FreshTid();
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int hBase = __builtin_amdgcn_readfirstlane(wave * 3);

    // Load scaled FP16 query pairs permanently into 6 wave-resident VGPRs (zero sQ LDS).
    std::uint32_t vQ[6] = {0u, 0u, 0u, 0u, 0u, 0u};
#pragma unroll
    for (int i = 0; i < 3; ++i)
    {
        if (hBase + i < gSize)
        {
            const float *qp = p.query + (std::size_t(rawRow) * p.query_heads + (grpLo + hBase + i)) * 256;
            const float2 lo = *reinterpret_cast<const float2 *>(qp + lane * 2);
            const float2 hi = *reinterpret_cast<const float2 *>(qp + 128 + lane * 2);
            vQ[i]     = __builtin_bit_cast(std::uint32_t, __floats2half2_rn(lo.x * 0.0625f, lo.y * 0.0625f));
            vQ[3 + i] = __builtin_bit_cast(std::uint32_t, __floats2half2_rn(hi.x * 0.0625f, hi.y * 0.0625f));
        }
    }

    float O[3][4]{};
    float rM[3] = {
        fa2SparseReadFirstLaneF32(-INFINITY),
        fa2SparseReadFirstLaneF32(-INFINITY),
        fa2SparseReadFirstLaneF32(-INFINITY)};
    float rL[3] = {
        fa2SparseReadFirstLaneF32(0.0f),
        fa2SparseReadFirstLaneF32(0.0f),
        fa2SparseReadFirstLaneF32(0.0f)};
    const auto *indices = p.selected + std::size_t(rawRow) * QwenSparseSelected;

#pragma unroll 1
    for (int begin = 0; begin < total; begin += BN)
    {
        const int count = __builtin_amdgcn_readfirstlane(min(BN, total - begin));
        const bool fullTile = (count == BN);
        {
            const int t = fa2FreshTid();
            if (t < BN)
            {
                if (fullTile || t < count)
                {
                    const int logical = indices[begin + t];
                    require(logical >= 0 && logical < r.prefix_tokens + rawRow + 1 &&
                            (begin + t == 0 || logical > indices[begin + t - 1]));
                    const std::uint32_t pr =
                        static_cast<std::uint32_t>(detail::physicalRow(logical, origin, capacity));
                    sPhys[t] = UseOff32 ? (pr * stride32) : pr;
                }
                else
                {
                    sPhys[t] = 0u;
                }
            }
        }
        __syncthreads();

        // Stream 1 full 128B K quarter x 64 tokens per step (zero cache-line overfetch).
        uint4 kp0{}, kp1{}, kp2{}, kp3{};
        auto issueK = [&](int qIdx) __attribute__((always_inline)) {
            const int t = fa2FreshTid(), tok0 = t >> 3, u4 = t & 7;
            if constexpr (UseOff32)
            {
                const std::uint32_t colOff = static_cast<std::uint32_t>(qIdx * 128 + u4 * 16);
                if constexpr (Wide12)
                {
                    if (fullTile)
                    {
                        kp0 = fa2SparseGldU4Off32<0>(kSbase, sPhys[tok0 +  0] + colOff);
                        kp1 = fa2SparseGldU4Off32<0>(kSbase, sPhys[tok0 + 32] + colOff);
                    }
                    else
                    {
                        kp0 = (tok0 +  0 < count) ? fa2SparseGldU4Off32<0>(kSbase, sPhys[tok0 +  0] + colOff) : make_uint4(0u, 0u, 0u, 0u);
                        kp1 = (tok0 + 32 < count) ? fa2SparseGldU4Off32<0>(kSbase, sPhys[tok0 + 32] + colOff) : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                else
                {
                    if (fullTile)
                    {
                        kp0 = fa2SparseGldU4Off32<0>(kSbase, sPhys[tok0 +  0] + colOff);
                        kp1 = fa2SparseGldU4Off32<0>(kSbase, sPhys[tok0 + 16] + colOff);
                        kp2 = fa2SparseGldU4Off32<0>(kSbase, sPhys[tok0 + 32] + colOff);
                        kp3 = fa2SparseGldU4Off32<0>(kSbase, sPhys[tok0 + 48] + colOff);
                    }
                    else
                    {
                        kp0 = (tok0 +  0 < count) ? fa2SparseGldU4Off32<0>(kSbase, sPhys[tok0 +  0] + colOff) : make_uint4(0u, 0u, 0u, 0u);
                        kp1 = (tok0 + 16 < count) ? fa2SparseGldU4Off32<0>(kSbase, sPhys[tok0 + 16] + colOff) : make_uint4(0u, 0u, 0u, 0u);
                        kp2 = (tok0 + 32 < count) ? fa2SparseGldU4Off32<0>(kSbase, sPhys[tok0 + 32] + colOff) : make_uint4(0u, 0u, 0u, 0u);
                        kp3 = (tok0 + 48 < count) ? fa2SparseGldU4Off32<0>(kSbase, sPhys[tok0 + 48] + colOff) : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
            else
            {
                const std::size_t kStride = p.kv.keys.token_stride_bytes;
                const std::size_t colOff = std::size_t(qIdx * 128 + u4 * 16);
                if constexpr (Wide12)
                {
                    kp0 = (fullTile || tok0 +  0 < count)
                        ? *reinterpret_cast<const uint4 *>(keyHeadBase + std::size_t(sPhys[tok0 +  0]) * kStride + colOff)
                        : make_uint4(0u, 0u, 0u, 0u);
                    kp1 = (fullTile || tok0 + 32 < count)
                        ? *reinterpret_cast<const uint4 *>(keyHeadBase + std::size_t(sPhys[tok0 + 32]) * kStride + colOff)
                        : make_uint4(0u, 0u, 0u, 0u);
                }
                else
                {
                    kp0 = (fullTile || tok0 +  0 < count)
                        ? *reinterpret_cast<const uint4 *>(keyHeadBase + std::size_t(sPhys[tok0 +  0]) * kStride + colOff)
                        : make_uint4(0u, 0u, 0u, 0u);
                    kp1 = (fullTile || tok0 + 16 < count)
                        ? *reinterpret_cast<const uint4 *>(keyHeadBase + std::size_t(sPhys[tok0 + 16]) * kStride + colOff)
                        : make_uint4(0u, 0u, 0u, 0u);
                    kp2 = (fullTile || tok0 + 32 < count)
                        ? *reinterpret_cast<const uint4 *>(keyHeadBase + std::size_t(sPhys[tok0 + 32]) * kStride + colOff)
                        : make_uint4(0u, 0u, 0u, 0u);
                    kp3 = (fullTile || tok0 + 48 < count)
                        ? *reinterpret_cast<const uint4 *>(keyHeadBase + std::size_t(sPhys[tok0 + 48]) * kStride + colOff)
                        : make_uint4(0u, 0u, 0u, 0u);
                }
            }
        };
        auto stageK = [&]() __attribute__((always_inline)) {
            if constexpr (UseOff32)
            {
                fa2SparseWaitVmcnt0(kp0, kp1);
                if constexpr (!Wide12)
                    fa2SparseWaitVmcnt0(kp2, kp3);
            }
            const int t = fa2FreshTid(), tok0 = t >> 3, sw = (t & 7) ^ (tok0 & 7);
            if constexpr (Wide12)
            {
                u.qk.sK[tok0 +  0][sw] = kp0;
                u.qk.sK[tok0 + 32][sw] = kp1;
            }
            else
            {
                u.qk.sK[tok0 +  0][sw] = kp0;
                u.qk.sK[tok0 + 16][sw] = kp1;
                u.qk.sK[tok0 + 32][sw] = kp2;
                u.qk.sK[tok0 + 48][sw] = kp3;
            }
        };
        auto dotQtr = [&](auto baseTag, std::uint32_t q0, std::uint32_t q1, std::uint32_t q2,
                          float &a0, float &a1, float &a2) __attribute__((always_inline)) {
            constexpr int BL = decltype(baseTag)::value;
            const int sw0 = lane & 7;
            const uint4 *kp = &u.qk.sK[lane][0];
            uint4 kA = kp[0 ^ sw0], kB = kp[1 ^ sw0];
            fa2SparseDotU4vQ3H<BL +  0>(q0, q1, q2, kA, a0, a1, a2); kA = kp[2 ^ sw0];
            fa2SparseDotU4vQ3H<BL +  4>(q0, q1, q2, kB, a0, a1, a2); kB = kp[3 ^ sw0];
            fa2SparseDotU4vQ3H<BL +  8>(q0, q1, q2, kA, a0, a1, a2); kA = kp[4 ^ sw0];
            fa2SparseDotU4vQ3H<BL + 12>(q0, q1, q2, kB, a0, a1, a2); kB = kp[5 ^ sw0];
            fa2SparseDotU4vQ3H<BL + 16>(q0, q1, q2, kA, a0, a1, a2); kA = kp[6 ^ sw0];
            fa2SparseDotU4vQ3H<BL + 20>(q0, q1, q2, kB, a0, a1, a2); kB = kp[7 ^ sw0];
            fa2SparseDotU4vQ3H<BL + 24>(q0, q1, q2, kA, a0, a1, a2);
            fa2SparseDotU4vQ3H<BL + 28>(q0, q1, q2, kB, a0, a1, a2);
        };

        issueK(0); stageK(); __syncthreads();
        float s0[3]{};
        issueK(1); dotQtr(std::integral_constant<int,  0>{}, vQ[0], vQ[1], vQ[2], s0[0], s0[1], s0[2]);
        __syncthreads(); stageK(); __syncthreads();
        {
            float s1[3]{};
            issueK(2); dotQtr(std::integral_constant<int, 32>{}, vQ[0], vQ[1], vQ[2], s1[0], s1[1], s1[2]);
            __syncthreads(); stageK(); __syncthreads();
#pragma unroll
            for (int i = 0; i < 3; ++i)
                s0[i] += s1[i];
        }
        float s2[3]{};
        issueK(3); dotQtr(std::integral_constant<int,  0>{}, vQ[3], vQ[4], vQ[5], s2[0], s2[1], s2[2]);
        __syncthreads(); stageK(); __syncthreads();
        float s3[3]{};
                   dotQtr(std::integral_constant<int, 32>{}, vQ[3], vQ[4], vQ[5], s3[0], s3[1], s3[2]);
        // Exact fixed-order 4-quarter reduction: (q0 + q1) + (q2 + q3).
        float sc[3];
#pragma unroll
        for (int i = 0; i < 3; ++i)
            sc[i] = s0[i] + (s2[i] + s3[i]);
        __syncthreads();

        // Overlap first 16-token V prefetch with wave-local 3-head interleaved softmax & O rescale.
        uint4 ve0{}, vo0{}, ve1{}, vo1{};
        auto issueVS = [&](int tc) __attribute__((always_inline)) {
            const int t = fa2FreshTid(), tp = t >> 5, d8 = t & 31;
            if constexpr (UseOff32)
            {
                const std::uint32_t colOff = static_cast<std::uint32_t>(d8) * 16u;
                if constexpr (Wide12)
                {
                    if (fullTile)
                    {
                        const uint2 pp = *reinterpret_cast<const uint2 *>(&sPhys[tc + tp * 2]);
                        ve0 = fa2SparseGldU4Off32<0>(vSbase, pp.x + colOff);
                        vo0 = fa2SparseGldU4Off32<0>(vSbase, pp.y + colOff);
                    }
                    else
                    {
                        const int tlim = min(16, count - tc);
                        ve0 = (tp * 2     < tlim) ? fa2SparseGldU4Off32<0>(vSbase, sPhys[tc + tp * 2    ] + colOff) : make_uint4(0u, 0u, 0u, 0u);
                        vo0 = (tp * 2 + 1 < tlim) ? fa2SparseGldU4Off32<0>(vSbase, sPhys[tc + tp * 2 + 1] + colOff) : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                else
                {
                    if (fullTile)
                    {
                        const uint2 pp0 = *reinterpret_cast<const uint2 *>(&sPhys[tc + tp * 2]);
                        const uint2 pp1 = *reinterpret_cast<const uint2 *>(&sPhys[tc + (tp + 4) * 2]);
                        ve0 = fa2SparseGldU4Off32<0>(vSbase, pp0.x + colOff);
                        vo0 = fa2SparseGldU4Off32<0>(vSbase, pp0.y + colOff);
                        ve1 = fa2SparseGldU4Off32<0>(vSbase, pp1.x + colOff);
                        vo1 = fa2SparseGldU4Off32<0>(vSbase, pp1.y + colOff);
                    }
                    else
                    {
                        const int tlim = min(16, count - tc);
                        ve0 = (tp * 2          < tlim) ? fa2SparseGldU4Off32<0>(vSbase, sPhys[tc + tp * 2         ] + colOff) : make_uint4(0u, 0u, 0u, 0u);
                        vo0 = (tp * 2 + 1      < tlim) ? fa2SparseGldU4Off32<0>(vSbase, sPhys[tc + tp * 2 + 1     ] + colOff) : make_uint4(0u, 0u, 0u, 0u);
                        ve1 = ((tp + 4) * 2    < tlim) ? fa2SparseGldU4Off32<0>(vSbase, sPhys[tc + (tp + 4) * 2   ] + colOff) : make_uint4(0u, 0u, 0u, 0u);
                        vo1 = ((tp + 4) * 2 + 1 < tlim) ? fa2SparseGldU4Off32<0>(vSbase, sPhys[tc + (tp + 4) * 2 + 1] + colOff) : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
            else
            {
                const int tlim = min(16, count - tc);
                const std::size_t vStride = p.kv.values.token_stride_bytes;
                const std::size_t colOff = std::size_t(d8) * 16u;
                if constexpr (Wide12)
                {
                    ve0 = (fullTile || tp * 2 < tlim)
                        ? *reinterpret_cast<const uint4 *>(valHeadBase + std::size_t(sPhys[tc + tp * 2    ]) * vStride + colOff)
                        : make_uint4(0u, 0u, 0u, 0u);
                    vo0 = (fullTile || tp * 2 + 1 < tlim)
                        ? *reinterpret_cast<const uint4 *>(valHeadBase + std::size_t(sPhys[tc + tp * 2 + 1]) * vStride + colOff)
                        : make_uint4(0u, 0u, 0u, 0u);
                }
                else
                {
                    ve0 = (fullTile || tp * 2 < tlim)
                        ? *reinterpret_cast<const uint4 *>(valHeadBase + std::size_t(sPhys[tc + tp * 2         ]) * vStride + colOff)
                        : make_uint4(0u, 0u, 0u, 0u);
                    vo0 = (fullTile || tp * 2 + 1 < tlim)
                        ? *reinterpret_cast<const uint4 *>(valHeadBase + std::size_t(sPhys[tc + tp * 2 + 1     ]) * vStride + colOff)
                        : make_uint4(0u, 0u, 0u, 0u);
                    ve1 = (fullTile || (tp + 4) * 2 < tlim)
                        ? *reinterpret_cast<const uint4 *>(valHeadBase + std::size_t(sPhys[tc + (tp + 4) * 2   ]) * vStride + colOff)
                        : make_uint4(0u, 0u, 0u, 0u);
                    vo1 = (fullTile || (tp + 4) * 2 + 1 < tlim)
                        ? *reinterpret_cast<const uint4 *>(valHeadBase + std::size_t(sPhys[tc + (tp + 4) * 2 + 1]) * vStride + colOff)
                        : make_uint4(0u, 0u, 0u, 0u);
                }
            }
        };
        auto stageVS = [&]() __attribute__((always_inline)) {
            if constexpr (UseOff32)
            {
                fa2SparseWaitVmcnt0(ve0, vo0);
                if constexpr (!Wide12)
                    fa2SparseWaitVmcnt0(ve1, vo1);
            }
            const int t = fa2FreshTid(), tp = t >> 5, d8 = t & 31;
            u.pv.sV[tp][d8] = make_uint4(
                fa2SparsePermLo(ve0.x, vo0.x), fa2SparsePermHi(ve0.x, vo0.x),
                fa2SparsePermLo(ve0.y, vo0.y), fa2SparsePermHi(ve0.y, vo0.y));
            u.pv.sV[tp][32 + (d8 ^ 4)] = make_uint4(
                fa2SparsePermLo(ve0.z, vo0.z), fa2SparsePermHi(ve0.z, vo0.z),
                fa2SparsePermLo(ve0.w, vo0.w), fa2SparsePermHi(ve0.w, vo0.w));
            if constexpr (!Wide12)
            {
                u.pv.sV[tp + 4][d8] = make_uint4(
                    fa2SparsePermLo(ve1.x, vo1.x), fa2SparsePermHi(ve1.x, vo1.x),
                    fa2SparsePermLo(ve1.y, vo1.y), fa2SparsePermHi(ve1.y, vo1.y));
                u.pv.sV[tp + 4][32 + (d8 ^ 4)] = make_uint4(
                    fa2SparsePermLo(ve1.z, vo1.z), fa2SparsePermHi(ve1.z, vo1.z),
                    fa2SparsePermLo(ve1.w, vo1.w), fa2SparsePermHi(ve1.w, vo1.w));
            }
        };

        issueVS(0);

        const bool validL = fullTile || (lane < count);
        const float v0 = (hBase + 0 < gSize && validL) ? sc[0] : -INFINITY;
        const float v1 = (hBase + 1 < gSize && validL) ? sc[1] : -INFINITY;
        const float v2 = (hBase + 2 < gSize && validL) ? sc[2] : -INFINITY;
        float tm[3];
        fa2SparseDppMax64_3H(v0, v1, v2, tm[0], tm[1], tm[2]);

        float bm[3], ex[3];
        bool isB[3];
        std::uint64_t nz[3];
        std::uint32_t vP[3] = {0u, 0u, 0u};
        const float vArr[3] = {v0, v1, v2};
#pragma unroll
        for (int i = 0; i < 3; ++i)
        {
            const float mo = fa2SparseReadFirstLaneF32(rM[i]);
            isB[i] = __builtin_isfinite(mo) && (tm[i] < mo);
            bm[i] = isB[i] ? fmaxf(tm[i], mo - 64.0f) : tm[i];
            ex[i] = (hBase + i < gSize && validL) ? expf(vArr[i] - bm[i]) : 0.0f;
            const std::uint16_t lo = (hBase + i < gSize) ? __half_as_ushort(__float2half_rn(ex[i])) : 0u;
            nz[i] = __ballot(lo != 0u);
            const std::uint16_t hi_b = fa2SparseSwapOddEvenU16(lo);
            vP[i] = std::uint32_t(lo) | (std::uint32_t(hi_b) << 16);
        }

        float td[3];
        fa2SparseExactXorSum64_3H(ex[0], ex[1], ex[2], td[0], td[1], td[2]);

        float dnSc[3] = {
            fa2SparseReadFirstLaneF32(1.0f),
            fa2SparseReadFirstLaneF32(1.0f),
            fa2SparseReadFirstLaneF32(1.0f)};
        std::uint32_t dnMask = 0u;
#pragma unroll
        for (int i = 0; i < 3; ++i)
        {
            if (hBase + i < gSize)
            {
                const float mo = fa2SparseReadFirstLaneF32(rM[i]);
                const float lo_old = fa2SparseReadFirstLaneF32(rL[i]);
                if (isB[i])
                {
                    if (nz[i] != 0ull)
                    {
                        const float ds = fa2SparseReadFirstLaneF32(expf(bm[i] - mo));
                        const float us = fa2SparseReadFirstLaneF32(expf(mo - bm[i]));
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            O[i][j] *= us;
                        rL[i] = fa2SparseReadFirstLaneF32(fmaf(td[i], ds, lo_old));
                        dnSc[i] = ds;
                        dnMask |= (1u << i);
                    }
                }
                else if (td[i] > 0.0f)
                {
                    if (lo_old <= 0.0f)
                    {
                        rM[i] = fa2SparseReadFirstLaneF32(tm[i]);
                        rL[i] = fa2SparseReadFirstLaneF32(td[i]);
                    }
                    else if (tm[i] == mo)
                    {
                        rL[i] = fa2SparseReadFirstLaneF32(lo_old + td[i]);
                    }
                    else
                    {
                        const float ps = fa2SparseReadFirstLaneF32(expf(mo - tm[i]));
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            O[i][j] *= ps;
                        rM[i] = fa2SparseReadFirstLaneF32(tm[i]);
                        rL[i] = fa2SparseReadFirstLaneF32(fmaf(lo_old, ps, td[i]));
                    }
                }
            }
        }
        stageVS();
        __syncthreads();

        const int mCol4 = ((lane & 1) << 5) | ((lane >> 1) ^ ((lane & 1) << 2));
#pragma unroll 1
        for (int tc = 0; tc < count; tc += 16)
        {
            if (tc + 16 < count)
                issueVS(tc + 16);
            uint4 vA = u.pv.sV[0][mCol4], vB = u.pv.sV[1][mCol4];
            fa2SparseDotP3vPImm4< 0>(vP[0], vP[1], vP[2], vA, O); vA = u.pv.sV[2][mCol4];
            fa2SparseDotP3vPImm4< 2>(vP[0], vP[1], vP[2], vB, O); vB = u.pv.sV[3][mCol4];
            fa2SparseDotP3vPImm4< 4>(vP[0], vP[1], vP[2], vA, O); vA = u.pv.sV[4][mCol4];
            fa2SparseDotP3vPImm4< 6>(vP[0], vP[1], vP[2], vB, O); vB = u.pv.sV[5][mCol4];
            fa2SparseDotP3vPImm4< 8>(vP[0], vP[1], vP[2], vA, O); vA = u.pv.sV[6][mCol4];
            fa2SparseDotP3vPImm4<10>(vP[0], vP[1], vP[2], vB, O); vB = u.pv.sV[7][mCol4];
            fa2SparseDotP3vPImm4<12>(vP[0], vP[1], vP[2], vA, O);
            fa2SparseDotP3vPImm4<14>(vP[0], vP[1], vP[2], vB, O);
            if (tc + 16 < count)
            {
                vP[0] = __shfl_down(vP[0], 16, 64);
                vP[1] = __shfl_down(vP[1], 16, 64);
                vP[2] = __shfl_down(vP[2], 16, 64);
                __syncthreads();
                stageVS();
                __syncthreads();
            }
        }
        if (dnMask != 0u)
        {
#pragma unroll
            for (int i = 0; i < 3; ++i)
            {
                if (dnMask & (1u << i))
                {
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        O[i][j] *= dnSc[i];
                }
            }
        }
        if (begin + BN < total)
            __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 3; ++i)
    {
        const int hi = hBase + i;
        if (hi < gSize)
        {
            const int dstHead = grpLo + hi;
            const float rLv = fa2SparseReadFirstLaneF32(rL[i]);
            require(isfinite(rLv) && rLv > 0.0f);
            const std::size_t rowHeadOff = (std::size_t(rawRow) * p.query_heads + dstHead) * 256 + lane * 4;
            float v0 = O[i][0] / rLv, v1 = O[i][1] / rLv;
            float v2 = O[i][2] / rLv, v3 = O[i][3] / rLv;
            if (p.gate)
            {
                const float4 g = *reinterpret_cast<const float4 *>(p.gate + rowHeadOff);
                v0 *= 1.0f / (1.0f + expf(-g.x));
                v1 *= 1.0f / (1.0f + expf(-g.y));
                v2 *= 1.0f / (1.0f + expf(-g.z));
                v3 *= 1.0f / (1.0f + expf(-g.w));
            }
            *reinterpret_cast<float4 *>(p.output + rowHeadOff) = make_float4(v0, v1, v2, v3);
            if (lane == 0 && p.observations)
            {
                QwenSparseAttentionObservation obs{};
                obs.selected_tokens = static_cast<std::uint32_t>(total);
                obs.key_elements = (hi == 0) ? static_cast<std::uint64_t>(total) * 256u : 0u;
                obs.value_elements = (hi == 0) ? static_cast<std::uint64_t>(total) * 256u : 0u;
                p.observations[rawRow * p.query_heads + dstHead] = obs;
            }
        }
    }
}

/**
 * @brief Lightweight fixed-order Split-KV partition reducer for selectedAttentionFP16PrefillFA2.
 *
 * Reduces `Parts` (4) partitions per live `(row, head)` in deterministic ascending partition order,
 * applies optional sigmoid gating, and publishes exact per-row/head observation totals.
 */
template<int Parts>
__global__ __launch_bounds__(256, 4)
void reduceAttentionPartitionsFA2(QwenSparseAttention p)
{
    static_assert(Parts == 4, "Closed FA2 reducer partition count");
    const auto r = replay(p.replay, p.row_capacity, p.token_capacity);
    const int row = p.terminal_row_only ? (r.live_rows - 1) : int(blockIdx.x);
    const int head = int(blockIdx.y), d = int(threadIdx.x);
    if (row < 0 || row >= r.live_rows)
    {
        if (d == 0 && p.observations && !p.terminal_row_only) p.observations[row * p.query_heads + head] = {};
        return;
    }
    const auto *parts = p.gpu_partials + (std::size_t(row) * p.query_heads + head) * Parts;
    float m = -INFINITY, l = 0.0f, o = 0.0f;
    std::uint64_t key_elems = 0u, val_elems = 0u;
#pragma unroll
    for (int part = 0; part < Parts; ++part)
    {
        const float pm = parts[part].maximum;
        const float pl = parts[part].denominator;
        if (pl > 0.0f)
        {
            const float mn = fmaxf(m, pm);
            const float a = (l > 0.0f) ? expf(m - mn) : 0.0f;
            const float b = expf(pm - mn);
            o = fmaf(o, a, parts[part].weighted[d] * b);
            l = fmaf(l, a, pl * b);
            m = mn;
            key_elems += parts[part].key_elements;
            val_elems += parts[part].value_elements;
        }
    }
    require(isfinite(l) && l > 0.0f);
    const std::size_t rowHeadOff = (std::size_t(row) * p.query_heads + head) * 256 + d;
    float res = o / l;
    if (p.gate) res *= 1.0f / (1.0f + expf(-p.gate[rowHeadOff]));
    p.output[rowHeadOff] = res;
    if (d == 0 && p.observations)
    {
        QwenSparseAttentionObservation obs{};
        obs.selected_tokens = static_cast<std::uint32_t>(p.selected_count[row]);
        obs.key_elements = key_elems;
        obs.value_elements = val_elems;
        p.observations[row * p.query_heads + head] = obs;
    }
}
/**
 * @brief Low-VGPR pipelined fixed-order ROCm virtual-33 FP16 partition reducer.
 *
 * Replaces the 120-VGPR 5-branch generic `reduceAttentionPartitions<FP16, 33>` template on ROCm
 * with a single 24-VGPR (gfx906) / 30-VGPR (gfx1100), 0 B spill, 4-CTA/CU kernel. Uses a wave64
 * `shfl_xor` maximum reduction across only the `activeParts = (selected + 63) >> 6` live partitions,
 * a 4-deep software-pipelined branch-free ascending FMA chain over those active partitions, and the
 * exact 0/1/2 trailing neutral `fmaf(0.0f, 0.0f, res)` signed-zero tail matching
 * `foldAttentionPrefix<8/12/16/32/33, 33>` bit-for-bit (`memcmp == 0`).
 */
__global__ __launch_bounds__(256, 4)
void reduceAttentionPartitionsFP16_33(QwenSparseAttention p)
{
    const auto r = replay(p.replay, p.row_capacity, p.token_capacity);
    const int row = p.terminal_row_only ? (r.live_rows - 1) : int(blockIdx.x);
    const int head = int(blockIdx.y);
    const unsigned tid = threadIdx.x;
    if (row < 0 || row >= r.live_rows)
    {
        if (tid == 0u && p.observations && !p.terminal_row_only)
            p.observations[row * p.query_heads + head] = {};
        return;
    }

    auto readF2 = [] __device__ (const float* ptr) __attribute__((always_inline)) -> float2 {
#if defined(__HIP_DEVICE_COMPILE__)
        using RawF2 = float __attribute__((ext_vector_type(2)));
        const auto* src = reinterpret_cast<const RawF2 __attribute__((address_space(1)))*>(
            reinterpret_cast<std::uintptr_t>(ptr));
        const RawF2 v = *src;
        return make_float2(v[0], v[1]);
#else
        return make_float2(ptr[0], ptr[1]);
#endif
    };
    auto readF1 = [] __device__ (const float* ptr) __attribute__((always_inline)) -> float {
#if defined(__HIP_DEVICE_COMPILE__)
        return *reinterpret_cast<const float __attribute__((address_space(1)))*>(
            reinterpret_cast<std::uintptr_t>(ptr));
#else
        return *ptr;
#endif
    };
    auto ldsJoin = [] __device__ () __attribute__((always_inline)) {
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
        __syncthreads();
#endif
    };

    const auto* parts = p.gpu_partials + (std::size_t(row) * p.query_heads + head) * 33u;
    float* output = p.output + (std::size_t(row) * p.query_heads + head) * 256u;
#if defined(__HIP_DEVICE_COMPILE__)
    const int selected = __builtin_amdgcn_readfirstlane(p.selected_count[row]);
#else
    const int selected = p.selected_count[row];
#endif
    require(selected > 0 && selected <= QwenSparseSelected);
    const int activeParts = (selected + 63) >> 6;

    __shared__ float s_den[33];
    __shared__ float s_scale[33];
    __shared__ std::uint32_t s_keys[33];
    __shared__ std::uint32_t s_vals[33];

    if (tid < 64u)
    {
        float my_max = -INFINITY;
        float my_den = 0.0f;
        if (int(tid) < activeParts)
        {
            const float2 md = readF2(&parts[tid].maximum);
            my_max = md.x;
            my_den = md.y;
            s_den[tid] = my_den;
            if (p.observations)
            {
                s_keys[tid] = parts[tid].key_elements;
                s_vals[tid] = parts[tid].value_elements;
            }
        }
        float maximum = my_max;
#pragma unroll
        for (int distance = 32; distance; distance >>= 1)
            maximum = fmaxf(maximum, __shfl_xor(maximum, distance, 64));
        if (int(tid) < activeParts)
            s_scale[tid] = (my_den == 0.0f) ? 0.0f : expf(my_max - maximum);
    }
    ldsJoin();

    float res = 0.0f;
    float localDen = 0.0f;
    int part = 0;
    for (; part + 3 < activeParts; part += 4)
    {
        const float w0 = readF1(&parts[part + 0].weighted[tid]);
        const float w1 = readF1(&parts[part + 1].weighted[tid]);
        const float w2 = readF1(&parts[part + 2].weighted[tid]);
        const float w3 = readF1(&parts[part + 3].weighted[tid]);
        const float s0 = s_scale[part + 0], d0 = s_den[part + 0];
        const float s1 = s_scale[part + 1], d1 = s_den[part + 1];
        const float s2 = s_scale[part + 2], d2 = s_den[part + 2];
        const float s3 = s_scale[part + 3], d3 = s_den[part + 3];
        res = fmaf(w0, s0, res); localDen = fmaf(d0, s0, localDen);
        res = fmaf(w1, s1, res); localDen = fmaf(d1, s1, localDen);
        res = fmaf(w2, s2, res); localDen = fmaf(d2, s2, localDen);
        res = fmaf(w3, s3, res); localDen = fmaf(d3, s3, localDen);
    }
    for (; part < activeParts; ++part)
    {
        const float w = readF1(&parts[part].weighted[tid]);
        const float sc = s_scale[part];
        res = fmaf(w, sc, res);
        localDen = fmaf(s_den[part], sc, localDen);
    }
    // Retain the exact finite RN fixed point (signed-zero flush) of omitted empty virtual tiles.
    const int emptyTail = 33 - activeParts;
    if (emptyTail >= 1) res = fmaf(0.0f, 0.0f, res);
    if (emptyTail >= 2) res = fmaf(0.0f, 0.0f, res);
    require(isfinite(localDen) && localDen > 0.0f);
    if (tid == 0u && p.observations)
    {
        QwenSparseAttentionObservation obs{};
        obs.selected_tokens = static_cast<std::uint32_t>(selected);
        for (int i = 0; i < activeParts; ++i)
        {
            obs.key_elements += s_keys[i];
            obs.value_elements += s_vals[i];
        }
        p.observations[row * p.query_heads + head] = obs;
    }
    res /= localDen;
    if (p.gate)
        res *= 1.0f / (1.0f + expf(-p.gate[(std::size_t(row) * p.query_heads + head) * 256u + tid]));
    output[tid] = res;
}

/**
 * @brief Wave-resident `vQ[6]` 3-head/wave post-rotary FP16 virtual-33 grouped producer.
 *
 * Eliminates `sQ` LDS storage (`9,984 B` for `Wide12=false` / `11,520 B` for `Wide12=true` ->
 * `5..6 CTAs/CU` on MI50) by keeping all 3 owned heads' query pairs in wave-resident VGPRs (`vQ[6]`)
 * broadcast via `fa2SparseDotU4vQ3H` (`v_readlane_b32` + `v_dot2_f32_f16`), sharing one K+V gather
 * across 12 heads (`Wide12=true`, 256T) or 6 heads (`Wide12=false`, 128T) with `UseOff32` `saddr+vaddr`
 * global loads. Preserves strict `0-ULP` (`memcmp == 0`) `gpu_partials`, canonical G6 `firstConsumer`
 * observation counters, ring wrap, `allVisible`, arbitrary head slices, and inactive/empty neutrality.
 */
template<bool Wide12, bool UseOff32 = false>
__global__ __launch_bounds__(Wide12 ? 256 : 128, Wide12 ? 4 : 3)
void selectedAttentionFP16Tiles33_vQ3H(QwenSparseAttention p)
{
    constexpr int Parts = 33;
    constexpr int GroupHeads = Wide12 ? 12 : 6;
    const auto r = replay(p.replay, p.row_capacity, p.token_capacity);
    if constexpr (UseOff32)
    {
        require(p.kv.keys.token_stride_bytes == p.kv.values.token_stride_bytes &&
                p.kv.keys.token_stride_bytes >= 512u &&
                p.kv.keys.token_stride_bytes < kFA2SparseMaxOff32Bytes &&
                static_cast<std::uint64_t>(p.token_capacity) *
                    static_cast<std::uint64_t>(p.kv.keys.token_stride_bytes) < kFA2SparseMaxOff32Bytes);
    }
    const int row = __builtin_amdgcn_readfirstlane(int(blockIdx.x));
    const int live_rows = __builtin_amdgcn_readfirstlane(r.live_rows);
    if (row < 0 || row >= live_rows)
        return;

    const int tid = fa2FreshTid();
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int gqa = __builtin_amdgcn_readfirstlane(p.gqa_group_size);
    const int sub = __builtin_amdgcn_readfirstlane((gqa + GroupHeads - 1) / GroupHeads);
    const int firstSlot = __builtin_amdgcn_readfirstlane((p.query_head_start / gqa) * sub + (p.query_head_start % gqa) / GroupHeads);
    const int slot = __builtin_amdgcn_readfirstlane(firstSlot + int(blockIdx.y));
    const int kvGroup = __builtin_amdgcn_readfirstlane(slot / sub);
    const int subIdx = __builtin_amdgcn_readfirstlane(slot % sub);
    const int group = __builtin_amdgcn_readfirstlane(kvGroup * gqa + subIdx * GroupHeads);
    const int groupEnd = __builtin_amdgcn_readfirstlane(min(group + GroupHeads, (kvGroup + 1) * gqa));
    const int kvHead = __builtin_amdgcn_readfirstlane(kvGroup - p.kv_head_start);
    const int total = __builtin_amdgcn_readfirstlane(p.selected_count[row]);
    const int visible = __builtin_amdgcn_readfirstlane(r.prefix_tokens + row + 1);
    const int first = __builtin_amdgcn_readfirstlane(int(blockIdx.z) * 64);
    const int hBase = __builtin_amdgcn_readfirstlane(wave * 3);
    require(total > 0 && total <= QwenSparseSelected);
    const bool allVisible = (total == visible);

    if (first >= total)
    {
        if (lane == 0)
        {
#pragma unroll
            for (int i = 0; i < 3; ++i)
            {
                const int globalHead = group + hBase + i;
                const int head = globalHead - p.query_head_start;
                if (globalHead < groupEnd && head >= 0 && head < p.query_heads)
                {
                    auto &partial = p.gpu_partials[(std::size_t(row) * p.query_heads + head) * Parts + blockIdx.z];
                    partial.maximum = -INFINITY;
                    partial.denominator = 0.0f;
                    partial.key_elements = partial.value_elements = 0;
                }
            }
        }
        return;
    }

    int origin = 0, capacity = 0;
    require(detail::resolveMapping(p.kv, r, row, p.token_capacity, origin, capacity));
    origin = __builtin_amdgcn_readfirstlane(origin);
    capacity = __builtin_amdgcn_readfirstlane(capacity);
    const int count = __builtin_amdgcn_readfirstlane(min(64, total - first));
    const bool fullTile = (count == 64);
    const auto *indices = p.selected + std::size_t(row) * QwenSparseSelected;

    auto ldsJoin = [] __device__ () __attribute__((always_inline)) {
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
        __syncthreads();
#endif
    };

    __shared__ __align__(16) std::uint32_t sPhys[64];
    __shared__ __align__(16) half2 sProb[GroupHeads][64];
    __shared__ __align__(16) union
    {
        struct { alignas(16) uint4 sK[64][8]; } qk;
        struct { alignas(16) uint4 sV[16][32]; } pv;
    } u;

    const auto *keyHeadBase = static_cast<const std::byte *>(p.kv.keys.data) +
        std::size_t(kvHead) * p.kv.keys.head_stride_bytes;
    const auto *valHeadBase = static_cast<const std::byte *>(p.kv.values.data) +
        std::size_t(kvHead) * p.kv.values.head_stride_bytes;
    const std::uint64_t kSbase = fa2SparseUniformBase(keyHeadBase);
    const std::uint64_t vSbase = fa2SparseUniformBase(valHeadBase);
    const std::uint32_t stride32 = __builtin_amdgcn_readfirstlane(
        static_cast<std::uint32_t>(p.kv.keys.token_stride_bytes));

    if (tid < 64)
    {
        if (fullTile || tid < count)
        {
            int logical = first + tid;
            if (allVisible)
            {
                if (blockIdx.y == 0u)
                    require(indices[first + tid] == logical);
            }
            else
            {
                logical = indices[first + tid];
                require(logical >= 0 && logical < visible &&
                        (first + tid == 0 || logical > indices[first + tid - 1]));
            }
            const std::uint32_t phys = static_cast<std::uint32_t>(detail::physicalRow(logical, origin, capacity));
            if constexpr (UseOff32)
                sPhys[tid] = phys * stride32;
            else
                sPhys[tid] = phys;
        }
        else
        {
            sPhys[tid] = 0u;
        }
    }

    std::uint32_t vQ[6] = {0u, 0u, 0u, 0u, 0u, 0u};
#pragma unroll
    for (int i = 0; i < 3; ++i)
    {
        const int globalHead = group + hBase + i;
        const int head = globalHead - p.query_head_start;
        if (globalHead < groupEnd && head >= 0 && head < p.query_heads)
        {
            const float *qptr = p.query + (std::size_t(row) * p.query_heads + head) * 256u;
            const float2 lo = *reinterpret_cast<const float2 *>(qptr + lane * 2);
            const float2 hi = *reinterpret_cast<const float2 *>(qptr + 128 + lane * 2);
            vQ[i]     = __builtin_bit_cast(std::uint32_t, __floats2half2_rn(lo.x * 0.0625f, lo.y * 0.0625f));
            vQ[3 + i] = __builtin_bit_cast(std::uint32_t, __floats2half2_rn(hi.x * 0.0625f, hi.y * 0.0625f));
        }
    }
    ldsJoin();

    uint4 kp0{}, kp1{}, kp2{}, kp3{};
    auto issueK = [&](int qIdx) __attribute__((always_inline)) {
        const int t = fa2FreshTid(), tok0 = t >> 3, u4 = t & 7;
        if constexpr (UseOff32)
        {
            const std::uint32_t colOff = static_cast<std::uint32_t>(qIdx * 128 + u4 * 16);
            if constexpr (Wide12)
            {
                if (fullTile)
                {
                    kp0 = fa2SparseGldU4Off32<0>(kSbase, sPhys[tok0 +  0] + colOff);
                    kp1 = fa2SparseGldU4Off32<0>(kSbase, sPhys[tok0 + 32] + colOff);
                }
                else
                {
                    kp0 = (tok0 +  0 < count) ? fa2SparseGldU4Off32<0>(kSbase, sPhys[tok0 +  0] + colOff) : make_uint4(0u, 0u, 0u, 0u);
                    kp1 = (tok0 + 32 < count) ? fa2SparseGldU4Off32<0>(kSbase, sPhys[tok0 + 32] + colOff) : make_uint4(0u, 0u, 0u, 0u);
                }
            }
            else
            {
                if (fullTile)
                {
                    kp0 = fa2SparseGldU4Off32<0>(kSbase, sPhys[tok0 +  0] + colOff);
                    kp1 = fa2SparseGldU4Off32<0>(kSbase, sPhys[tok0 + 16] + colOff);
                    kp2 = fa2SparseGldU4Off32<0>(kSbase, sPhys[tok0 + 32] + colOff);
                    kp3 = fa2SparseGldU4Off32<0>(kSbase, sPhys[tok0 + 48] + colOff);
                }
                else
                {
                    kp0 = (tok0 +  0 < count) ? fa2SparseGldU4Off32<0>(kSbase, sPhys[tok0 +  0] + colOff) : make_uint4(0u, 0u, 0u, 0u);
                    kp1 = (tok0 + 16 < count) ? fa2SparseGldU4Off32<0>(kSbase, sPhys[tok0 + 16] + colOff) : make_uint4(0u, 0u, 0u, 0u);
                    kp2 = (tok0 + 32 < count) ? fa2SparseGldU4Off32<0>(kSbase, sPhys[tok0 + 32] + colOff) : make_uint4(0u, 0u, 0u, 0u);
                    kp3 = (tok0 + 48 < count) ? fa2SparseGldU4Off32<0>(kSbase, sPhys[tok0 + 48] + colOff) : make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        else
        {
            const std::size_t kStride = p.kv.keys.token_stride_bytes;
            const std::size_t colOff = std::size_t(qIdx * 128 + u4 * 16);
            if constexpr (Wide12)
            {
                kp0 = (fullTile || tok0 +  0 < count) ? *reinterpret_cast<const uint4 *>(keyHeadBase + std::size_t(sPhys[tok0 +  0]) * kStride + colOff) : make_uint4(0u, 0u, 0u, 0u);
                kp1 = (fullTile || tok0 + 32 < count) ? *reinterpret_cast<const uint4 *>(keyHeadBase + std::size_t(sPhys[tok0 + 32]) * kStride + colOff) : make_uint4(0u, 0u, 0u, 0u);
            }
            else
            {
                kp0 = (fullTile || tok0 +  0 < count) ? *reinterpret_cast<const uint4 *>(keyHeadBase + std::size_t(sPhys[tok0 +  0]) * kStride + colOff) : make_uint4(0u, 0u, 0u, 0u);
                kp1 = (fullTile || tok0 + 16 < count) ? *reinterpret_cast<const uint4 *>(keyHeadBase + std::size_t(sPhys[tok0 + 16]) * kStride + colOff) : make_uint4(0u, 0u, 0u, 0u);
                kp2 = (fullTile || tok0 + 32 < count) ? *reinterpret_cast<const uint4 *>(keyHeadBase + std::size_t(sPhys[tok0 + 32]) * kStride + colOff) : make_uint4(0u, 0u, 0u, 0u);
                kp3 = (fullTile || tok0 + 48 < count) ? *reinterpret_cast<const uint4 *>(keyHeadBase + std::size_t(sPhys[tok0 + 48]) * kStride + colOff) : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto stageK = [&]() __attribute__((always_inline)) {
        if constexpr (UseOff32)
        {
            fa2SparseWaitVmcnt0(kp0, kp1);
            if constexpr (!Wide12)
                fa2SparseWaitVmcnt0(kp2, kp3);
        }
        const int t = fa2FreshTid(), tok0 = t >> 3, sw = (t & 7) ^ (tok0 & 7);
        if constexpr (Wide12)
        {
            u.qk.sK[tok0 +  0][sw] = kp0;
            u.qk.sK[tok0 + 32][sw] = kp1;
        }
        else
        {
            u.qk.sK[tok0 +  0][sw] = kp0;
            u.qk.sK[tok0 + 16][sw] = kp1;
            u.qk.sK[tok0 + 32][sw] = kp2;
            u.qk.sK[tok0 + 48][sw] = kp3;
        }
    };
    float sc[3]{};
    auto dotQtr = [&](auto baseTag, std::uint32_t q0, std::uint32_t q1, std::uint32_t q2) __attribute__((always_inline)) {
        constexpr int BL = decltype(baseTag)::value;
        const int sw0 = lane & 7;
        const uint4 *kp = &u.qk.sK[lane][0];
        uint4 kA = kp[0 ^ sw0], kB = kp[1 ^ sw0];
        fa2SparseDotU4vQ3H<BL +  0>(q0, q1, q2, kA, sc[0], sc[1], sc[2]); kA = kp[2 ^ sw0];
        fa2SparseDotU4vQ3H<BL +  4>(q0, q1, q2, kB, sc[0], sc[1], sc[2]); kB = kp[3 ^ sw0];
        fa2SparseDotU4vQ3H<BL +  8>(q0, q1, q2, kA, sc[0], sc[1], sc[2]); kA = kp[4 ^ sw0];
        fa2SparseDotU4vQ3H<BL + 12>(q0, q1, q2, kB, sc[0], sc[1], sc[2]); kB = kp[5 ^ sw0];
        fa2SparseDotU4vQ3H<BL + 16>(q0, q1, q2, kA, sc[0], sc[1], sc[2]); kA = kp[6 ^ sw0];
        fa2SparseDotU4vQ3H<BL + 20>(q0, q1, q2, kB, sc[0], sc[1], sc[2]); kB = kp[7 ^ sw0];
        fa2SparseDotU4vQ3H<BL + 24>(q0, q1, q2, kA, sc[0], sc[1], sc[2]);
        fa2SparseDotU4vQ3H<BL + 28>(q0, q1, q2, kB, sc[0], sc[1], sc[2]);
    };

    issueK(0); stageK(); ldsJoin();
    issueK(1); dotQtr(std::integral_constant<int,  0>{}, vQ[0], vQ[1], vQ[2]); ldsJoin(); stageK(); ldsJoin();
    issueK(2); dotQtr(std::integral_constant<int, 32>{}, vQ[0], vQ[1], vQ[2]); ldsJoin(); stageK(); ldsJoin();
    issueK(3); dotQtr(std::integral_constant<int,  0>{}, vQ[3], vQ[4], vQ[5]); ldsJoin(); stageK(); ldsJoin();
               dotQtr(std::integral_constant<int, 32>{}, vQ[3], vQ[4], vQ[5]);
    ldsJoin();

    auto issueV16 = [&](int tc) __attribute__((always_inline)) {
        const int t = fa2FreshTid(), tok = t >> 5, cv = t & 31;
        if constexpr (UseOff32)
        {
            const std::uint32_t colOff = static_cast<std::uint32_t>(cv) * 16u;
            if constexpr (Wide12)
            {
                if (fullTile)
                {
                    kp0 = fa2SparseGldU4Off32<0>(vSbase, sPhys[tc + tok + 0] + colOff);
                    kp1 = fa2SparseGldU4Off32<0>(vSbase, sPhys[tc + tok + 8] + colOff);
                }
                else
                {
                    kp0 = (tc + tok + 0 < count) ? fa2SparseGldU4Off32<0>(vSbase, sPhys[tc + tok + 0] + colOff) : make_uint4(0u, 0u, 0u, 0u);
                    kp1 = (tc + tok + 8 < count) ? fa2SparseGldU4Off32<0>(vSbase, sPhys[tc + tok + 8] + colOff) : make_uint4(0u, 0u, 0u, 0u);
                }
            }
            else
            {
                if (fullTile)
                {
                    kp0 = fa2SparseGldU4Off32<0>(vSbase, sPhys[tc + tok +  0] + colOff);
                    kp1 = fa2SparseGldU4Off32<0>(vSbase, sPhys[tc + tok +  4] + colOff);
                    kp2 = fa2SparseGldU4Off32<0>(vSbase, sPhys[tc + tok +  8] + colOff);
                    kp3 = fa2SparseGldU4Off32<0>(vSbase, sPhys[tc + tok + 12] + colOff);
                }
                else
                {
                    kp0 = (tc + tok +  0 < count) ? fa2SparseGldU4Off32<0>(vSbase, sPhys[tc + tok +  0] + colOff) : make_uint4(0u, 0u, 0u, 0u);
                    kp1 = (tc + tok +  4 < count) ? fa2SparseGldU4Off32<0>(vSbase, sPhys[tc + tok +  4] + colOff) : make_uint4(0u, 0u, 0u, 0u);
                    kp2 = (tc + tok +  8 < count) ? fa2SparseGldU4Off32<0>(vSbase, sPhys[tc + tok +  8] + colOff) : make_uint4(0u, 0u, 0u, 0u);
                    kp3 = (tc + tok + 12 < count) ? fa2SparseGldU4Off32<0>(vSbase, sPhys[tc + tok + 12] + colOff) : make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        else
        {
            const std::size_t vStride = p.kv.values.token_stride_bytes;
            const std::size_t colOff = std::size_t(cv) * 16u;
            if constexpr (Wide12)
            {
                kp0 = (fullTile || tc + tok + 0 < count) ? *reinterpret_cast<const uint4 *>(valHeadBase + std::size_t(sPhys[tc + tok + 0]) * vStride + colOff) : make_uint4(0u, 0u, 0u, 0u);
                kp1 = (fullTile || tc + tok + 8 < count) ? *reinterpret_cast<const uint4 *>(valHeadBase + std::size_t(sPhys[tc + tok + 8]) * vStride + colOff) : make_uint4(0u, 0u, 0u, 0u);
            }
            else
            {
                kp0 = (fullTile || tc + tok +  0 < count) ? *reinterpret_cast<const uint4 *>(valHeadBase + std::size_t(sPhys[tc + tok +  0]) * vStride + colOff) : make_uint4(0u, 0u, 0u, 0u);
                kp1 = (fullTile || tc + tok +  4 < count) ? *reinterpret_cast<const uint4 *>(valHeadBase + std::size_t(sPhys[tc + tok +  4]) * vStride + colOff) : make_uint4(0u, 0u, 0u, 0u);
                kp2 = (fullTile || tc + tok +  8 < count) ? *reinterpret_cast<const uint4 *>(valHeadBase + std::size_t(sPhys[tc + tok +  8]) * vStride + colOff) : make_uint4(0u, 0u, 0u, 0u);
                kp3 = (fullTile || tc + tok + 12 < count) ? *reinterpret_cast<const uint4 *>(valHeadBase + std::size_t(sPhys[tc + tok + 12]) * vStride + colOff) : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto stageV16 = [&]() __attribute__((always_inline)) {
        if constexpr (UseOff32)
        {
            fa2SparseWaitVmcnt0(kp0, kp1);
            if constexpr (!Wide12)
                fa2SparseWaitVmcnt0(kp2, kp3);
        }
        const int t = fa2FreshTid(), tok = t >> 5, cv = t & 31;
        if constexpr (Wide12)
        {
            u.pv.sV[tok + 0][cv] = kp0;
            u.pv.sV[tok + 8][cv] = kp1;
        }
        else
        {
            u.pv.sV[tok +  0][cv] = kp0;
            u.pv.sV[tok +  4][cv] = kp1;
            u.pv.sV[tok +  8][cv] = kp2;
            u.pv.sV[tok + 12][cv] = kp3;
        }
    };
    issueV16(0);

    float tileMax[3], tileDen[3];
    const bool validL = fullTile || (lane < count);
    fa2SparseDppMax64_3H(validL ? sc[0] : -INFINITY, validL ? sc[1] : -INFINITY, validL ? sc[2] : -INFINITY,
                         tileMax[0], tileMax[1], tileMax[2]);
    float ex[3];
#pragma unroll
    for (int i = 0; i < 3; ++i)
    {
        ex[i] = validL ? expf(sc[i] - tileMax[i]) : 0.0f;
        sProb[hBase + i][lane] = __half2half2(__float2half_rn(ex[i] * 0x1p-7f));
    }
    fa2SparseExactXorSum64_3H(ex[0], ex[1], ex[2], tileDen[0], tileDen[1], tileDen[2]);
#pragma unroll
    for (int i = 0; i < 3; ++i)
        tileDen[i] *= 0x1p-7f;

    stageV16();
    ldsJoin();

    half2 weighted[3][4];
#pragma unroll
    for (int i = 0; i < 3; ++i)
#pragma unroll
        for (int c = 0; c < 4; ++c)
            weighted[i][c] = __float2half2_rn(0.0f);

    const unsigned lane32 = static_cast<unsigned>(lane & 31);
    const unsigned parity = static_cast<unsigned>(lane >> 5);
#pragma unroll 1
    for (int tc = 0; tc < count; tc += 16)
    {
        if (tc + 16 < count)
            issueV16(tc + 16);
        const int tlim = min(16, count - tc);
#pragma unroll 2
        for (int t = 0; t < 8; ++t)
        {
            const int sel = (t << 1) | int(parity);
            if (!fullTile && sel >= tlim)
                continue;
            const uint4 vv = u.pv.sV[sel][lane32];
            const half2 v0 = __builtin_bit_cast(half2, vv.x), v1 = __builtin_bit_cast(half2, vv.y);
            const half2 v2 = __builtin_bit_cast(half2, vv.z), v3 = __builtin_bit_cast(half2, vv.w);
#pragma unroll
            for (int i = 0; i < 3; ++i)
            {
                const half2 pr = sProb[hBase + i][tc + sel];
                weighted[i][0] = __hfma2(pr, v0, weighted[i][0]);
                weighted[i][1] = __hfma2(pr, v1, weighted[i][1]);
                weighted[i][2] = __hfma2(pr, v2, weighted[i][2]);
                weighted[i][3] = __hfma2(pr, v3, weighted[i][3]);
            }
        }
        if (tc + 16 < count)
        {
            ldsJoin();
            stageV16();
            ldsJoin();
        }
    }

    struct alignas(8) PartialF4 { float x, y, z, w; };
#pragma unroll
    for (int i = 0; i < 3; ++i)
    {
        const int globalHead = group + hBase + i;
        const int head = globalHead - p.query_head_start;
        if (globalHead < groupEnd && head >= 0 && head < p.query_heads)
        {
            float maximum = -INFINITY, denominator = 0.0f;
            const float nextMax = fmaxf(maximum, tileMax[i]);
            const auto scales = sparseHalfOnlineScales(maximum, tileMax[i], denominator, nextMax);
            float2 totals[4];
#pragma unroll
            for (int c = 0; c < 4; ++c)
            {
                const float2 val = __half22float2(weighted[i][c]);
                totals[c].x = fmaf(0.0f, scales.previous, val.x * scales.tile);
                totals[c].y = fmaf(0.0f, scales.previous, val.y * scales.tile);
            }
            denominator = fmaf(0.0f, scales.previous, tileDen[i] * scales.tile);
            maximum = nextMax;
            auto &partial = p.gpu_partials[(std::size_t(row) * p.query_heads + head) * Parts + blockIdx.z];
            const float o0x = totals[0].x + __shfl_xor(totals[0].x, 32, 64);
            const float o0y = totals[0].y + __shfl_xor(totals[0].y, 32, 64);
            const float o1x = totals[1].x + __shfl_xor(totals[1].x, 32, 64);
            const float o1y = totals[1].y + __shfl_xor(totals[1].y, 32, 64);
            const float o2x = totals[2].x + __shfl_xor(totals[2].x, 32, 64);
            const float o2y = totals[2].y + __shfl_xor(totals[2].y, 32, 64);
            const float o3x = totals[3].x + __shfl_xor(totals[3].x, 32, 64);
            const float o3y = totals[3].y + __shfl_xor(totals[3].y, 32, 64);
            if (lane < 32)
            {
                auto *dst = reinterpret_cast<PartialF4 *>(&partial.weighted[lane * 8]);
                dst[0] = PartialF4{o0x, o0y, o1x, o1y};
                dst[1] = PartialF4{o2x, o2y, o3x, o3y};
            }
            if (lane == 0)
            {
                partial.maximum = maximum;
                partial.denominator = denominator;
                const bool firstConsumer = (globalHead == max(group, p.query_head_start));
                partial.key_elements = firstConsumer ? count * 256 : 0;
                partial.value_elements = firstConsumer ? count * 256 : 0;
            }
        }
    }
}

/**
 * @brief Single-wave (`64`-thread) `float4`-vectorized virtual-33 FP16 partition reducer.
 *
 * Uses 1 wave64 per `(row, head)` with `global_load_dwordx4` (`4x` fewer global loads and zero
 * cross-wave barrier stalls vs the 256-thread reducer), preserving exact `0-ULP` (`memcmp == 0`)
 * ascending FMA order, signed-zero empty-tail flush, optional sigmoid gate, and wide `uint64_t`
 * observation counter summation.
 */
__global__ __launch_bounds__(64, 4)
void reduceAttentionPartitionsFP16_33_64T(QwenSparseAttention p)
{
    const auto r = replay(p.replay, p.row_capacity, p.token_capacity);
    const int row = p.terminal_row_only ? (r.live_rows - 1) : int(blockIdx.x);
    const int head = int(blockIdx.y);
    const int lane = fa2FreshTid();
    if (row < 0 || row >= r.live_rows)
    {
        if (lane == 0 && p.observations && !p.terminal_row_only)
            p.observations[row * p.query_heads + head] = {};
        return;
    }

    const auto *parts = p.gpu_partials + (std::size_t(row) * p.query_heads + head) * 33u;
    float *output = p.output + (std::size_t(row) * p.query_heads + head) * 256u;
    const int selected = __builtin_amdgcn_readfirstlane(p.selected_count[row]);
    require(selected > 0 && selected <= QwenSparseSelected);
    const int activeParts = (selected + 63) >> 6;

    __shared__ float s_den[33];
    __shared__ float s_scale[33];
    __shared__ std::uint32_t s_keys[33];
    __shared__ std::uint32_t s_vals[33];

    float my_max = -INFINITY, my_den = 0.0f;
    if (lane < activeParts)
    {
        my_max = parts[lane].maximum;
        my_den = parts[lane].denominator;
        s_den[lane] = my_den;
        if (p.observations)
        {
            s_keys[lane] = parts[lane].key_elements;
            s_vals[lane] = parts[lane].value_elements;
        }
    }
    float maximum = my_max;
#pragma unroll
    for (int d = 32; d; d >>= 1)
        maximum = fmaxf(maximum, __shfl_xor(maximum, d, 64));
    if (lane < activeParts)
        s_scale[lane] = (my_den == 0.0f) ? 0.0f : expf(my_max - maximum);
    __syncthreads();

    struct alignas(8) PartialF4 { float x, y, z, w; };
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    float localDen = 0.0f;
    int part = 0;
    for (; part + 3 < activeParts; part += 4)
    {
        const PartialF4 w0 = *reinterpret_cast<const PartialF4 *>(&parts[part + 0].weighted[lane * 4]);
        const PartialF4 w1 = *reinterpret_cast<const PartialF4 *>(&parts[part + 1].weighted[lane * 4]);
        const PartialF4 w2 = *reinterpret_cast<const PartialF4 *>(&parts[part + 2].weighted[lane * 4]);
        const PartialF4 w3 = *reinterpret_cast<const PartialF4 *>(&parts[part + 3].weighted[lane * 4]);
        const float s0 = s_scale[part + 0], d0 = s_den[part + 0];
        const float s1 = s_scale[part + 1], d1 = s_den[part + 1];
        const float s2 = s_scale[part + 2], d2 = s_den[part + 2];
        const float s3 = s_scale[part + 3], d3 = s_den[part + 3];
        r0 = fmaf(w0.x, s0, r0); r1 = fmaf(w0.y, s0, r1); r2 = fmaf(w0.z, s0, r2); r3 = fmaf(w0.w, s0, r3); localDen = fmaf(d0, s0, localDen);
        r0 = fmaf(w1.x, s1, r0); r1 = fmaf(w1.y, s1, r1); r2 = fmaf(w1.z, s1, r2); r3 = fmaf(w1.w, s1, r3); localDen = fmaf(d1, s1, localDen);
        r0 = fmaf(w2.x, s2, r0); r1 = fmaf(w2.y, s2, r1); r2 = fmaf(w2.z, s2, r2); r3 = fmaf(w2.w, s2, r3); localDen = fmaf(d2, s2, localDen);
        r0 = fmaf(w3.x, s3, r0); r1 = fmaf(w3.y, s3, r1); r2 = fmaf(w3.z, s3, r2); r3 = fmaf(w3.w, s3, r3); localDen = fmaf(d3, s3, localDen);
    }
    for (; part < activeParts; ++part)
    {
        const PartialF4 w = *reinterpret_cast<const PartialF4 *>(&parts[part].weighted[lane * 4]);
        const float sc = s_scale[part];
        r0 = fmaf(w.x, sc, r0); r1 = fmaf(w.y, sc, r1); r2 = fmaf(w.z, sc, r2); r3 = fmaf(w.w, sc, r3);
        localDen = fmaf(s_den[part], sc, localDen);
    }
    const int emptyTail = 33 - activeParts;
    if (emptyTail >= 1)
    {
        r0 = fmaf(0.0f, 0.0f, r0); r1 = fmaf(0.0f, 0.0f, r1);
        r2 = fmaf(0.0f, 0.0f, r2); r3 = fmaf(0.0f, 0.0f, r3);
    }
    if (emptyTail >= 2)
    {
        r0 = fmaf(0.0f, 0.0f, r0); r1 = fmaf(0.0f, 0.0f, r1);
        r2 = fmaf(0.0f, 0.0f, r2); r3 = fmaf(0.0f, 0.0f, r3);
    }
    require(isfinite(localDen) && localDen > 0.0f);
    if (lane == 0 && p.observations)
    {
        QwenSparseAttentionObservation obs{};
        obs.selected_tokens = static_cast<std::uint32_t>(selected);
        for (int i = 0; i < activeParts; ++i)
        {
            obs.key_elements += s_keys[i];
            obs.value_elements += s_vals[i];
        }
        p.observations[row * p.query_heads + head] = obs;
    }
    r0 /= localDen; r1 /= localDen; r2 /= localDen; r3 /= localDen;
    if (p.gate)
    {
        const float4 g = *reinterpret_cast<const float4 *>(
            p.gate + (std::size_t(row) * p.query_heads + head) * 256u + lane * 4u);
        r0 *= 1.0f / (1.0f + expf(-g.x));
        r1 *= 1.0f / (1.0f + expf(-g.y));
        r2 *= 1.0f / (1.0f + expf(-g.z));
        r3 *= 1.0f / (1.0f + expf(-g.w));
    }
    *reinterpret_cast<float4 *>(output + lane * 4u) = make_float4(r0, r1, r2, r3);
}
} // namespace llaminar2::qwen4exp::rocm_sparse_detail
