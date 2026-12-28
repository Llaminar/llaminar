/**
 * @file CPUQwenSparseExecution.h
 * @brief Checked CPU QSA invocation with native original-storage score/value execution.
 *
 * Admission seals CPU-owned replay, original pointer roots, complete read/write
 * exclusions and every consumed selected-ring address before worksharing. Each
 * row/head then streams original codec fragments through the declared eight- or
 * sixteen-chain score program. The rotated-value path retains only eight weighted
 * coordinates at a time and applies the original ordered transpose-FMA program;
 * no decoded cache head or full weighted-value mirror exists. Produced query
 * rotation and softmax logits are distinct algorithm operands, not cache shadows.
 * PhysicalMemoryAuthority/cache owners retain capacity and leases; these checked
 * synchronous descriptors neither allocate nor establish independent accounting.
 */
#pragma once
#include "CPUQwenSparseNativeCodec.h"
#include "../CPURetainedTeamBarrier.h"
#include "kernels/cpu/rotation/ActivationRotation.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>
#include <type_traits>
namespace llaminar2::qwen4exp::cpu_sparse
{
namespace native=::llaminar2::cpu::qsa_native;
/** @brief Authenticate the original replay interval before any caller loads or forms member addresses.
 * @param replay Original untrusted CPU replay root, with owner-retained storage/lease.
 * @throws std::invalid_argument For null, wrapping or misaligned original bytes.
 * @details This is an address-domain proof, not an allocation/capacity claim.
 */
inline void validateReplayRoot(const QwenSparseReplay*replay)
{(void)native_bank::Range::bind(replay,sizeof(QwenSparseReplay),alignof(QwenSparseReplay));}
/** @brief Validate the original CPU-owned causal replay before any publication.
 * @param replay Original transaction state; @param rows Admitted candidate rows.
 * @param tokens Original physical/logical token limit.
 * @throws std::invalid_argument For noncausal, overflowing or unrepresentable state.
 */
inline void validateReplay(const QwenSparseReplay&replay,int rows,int tokens)
{
    if(replay.prefix_tokens<0||replay.live_rows<0||replay.live_rows>rows||
        std::int64_t(replay.prefix_tokens)+replay.live_rows>tokens||replay.position_origin<0||
        std::int64_t(replay.position_origin)+replay.prefix_tokens+replay.live_rows>std::numeric_limits<int>::max())
        throw std::invalid_argument("CPU Qwen sparse replay: invalid causal prefix or live row count");
}
/** @brief Select one original native decoder outside its coordinate/selected-row loops.
 * @tparam Function Original operation accepting a stable decoder.
 * @param binding Complete original bank; @param head Original local KV head.
 * @param function Synchronous native consumer; @return Original consumer result.
 */
template<class Function>decltype(auto) withDecoder(const native_bank::Binding&binding,int head,Function&&function)noexcept
{
#define QSA_CODEC_CASE(codec) case TensorType::codec:{const auto decoder=native::Decoder<TensorType::codec>::bind(binding,head);return function(decoder);}
    switch(binding.original().codec)
    {
    QSA_CODEC_CASE(FP32);QSA_CODEC_CASE(FP16);QSA_CODEC_CASE(BF16);QSA_CODEC_CASE(Q8_1);
    QSA_CODEC_CASE(Q16_1);QSA_CODEC_CASE(AQ8);QSA_CODEC_CASE(TQ4);QSA_CODEC_CASE(TQ8);
    default:native::rejectCodec();
    }
#undef QSA_CODEC_CASE
}
#if defined(__AVX512F__)
/** @brief Join adjacent original register fragments into the declared sixteen-lane program.
 * @param low Original coordinates0..7; @param high Original coordinates8..15.
 * @return Sixteen original coordinates, without FP32 staging storage.
 */
[[gnu::always_inline]] inline __m512 join16(native::Fragment8 low,native::Fragment8 high)noexcept
{return _mm512_insertf32x8(_mm512_castps256_ps512(low),high,1);}
#endif
/** @brief Score an original selected row with the exact declared native chain tree.
 * @tparam Row Stable original physical-head borrow; @param row Original codec row.
 * @param query Original/produced query basis; @param isa Cold-admitted execution ISA.
 * @return Original finite dot, with no decoded head or whole-operation scalar replay.
 */
template<class Row>[[gnu::always_inline]] inline float score(const Row&row,const float*query,ISALevel isa)noexcept
{
#if defined(__AVX512F__)
    if(isa==ISALevel::AVX512)
    {
        auto total=_mm512_setzero_ps();
        for(int c=0;c<256;c+=16)total=_mm512_fmadd_ps(_mm512_loadu_ps(query+c),join16(row.read(c),row.read(c+8)),total);
        return native::fold16(total);
    }
#else
    (void)isa;
#endif
    auto total=native::zero8();
    for(int c=0;c<256;c+=8)total=native::fma8(total,native::load8(query+c),row.read(c));
    return native::fold8(total);
}
/** @brief Extract one already-computed weighted coordinate without a FP32 lane array.
 * @tparam Lane Original coordinate within a native eight-coordinate fragment.
 * @param values Original computed lanes; @return The exact original FP32 word.
 */
template<unsigned Lane>[[gnu::always_inline]] inline float lane(native::Fragment8 values)noexcept
{
    static_assert(Lane<8);
#if LLAMINAR_COMPILED_WITH_NEON
    if constexpr(Lane<4)return vgetq_lane_f32(values.low,Lane);
    else return vgetq_lane_f32(values.high,Lane-4);
#else
    const auto part=Lane<4?_mm256_castps256_ps128(values):_mm256_extractf128_ps(values,1);
    return _mm_cvtss_f32(_mm_shuffle_ps(part,part,_MM_SHUFFLE(Lane%4,Lane%4,Lane%4,Lane%4)));
#endif
}
/** @brief Apply one original transpose coordinate in the fixed increasing-coordinate FMA order.
 * @tparam Lane Original lane0..7; @param weighted Completed eight weighted coordinates.
 * @param matrix Original admitted row-major rotation; @param base Original coordinate base.
 * @param output Exclusive spatial-basis result; @param isa Admitted native program.
 */
template<unsigned Lane>[[gnu::always_inline]] inline void transposeCoordinate(native::Fragment8 weighted,const float*matrix,int base,float*output,ISALevel isa)noexcept
{
    const auto value=lane<Lane>(weighted);const auto*coefficients=matrix+std::size_t(base+Lane)*256;
#if defined(__AVX512F__)
    if(isa==ISALevel::AVX512)
    {
        const auto scale=_mm512_set1_ps(value);
        for(int c=0;c<256;c+=16)
        {
            const auto lo=native::load8(coefficients+c),hi=native::load8(coefficients+c+8);
            if(!native::finite8(lo)||!native::finite8(hi))native::rejectCodec();
            const auto result=_mm512_fmadd_ps(join16(lo,hi),scale,_mm512_loadu_ps(output+c));
            _mm512_storeu_ps(output+c,result);
        }
        return;
    }
#else
    (void)isa;
#endif
    const auto scale=native::broadcast8(value);
    for(int c=0;c<256;c+=8)
    {
        const auto coefficients8=native::load8(coefficients+c);if(!native::finite8(coefficients8))native::rejectCodec();
        native::store8(output+c,native::fma8(native::load8(output+c),coefficients8,scale));
    }
}
/** @brief Sequence the exact original eight adjacent transpose coordinates, not an arithmetic reduction.
 * @tparam Lanes Increasing compile-time coordinate indices; @param weighted Original weighted fragment.
 * @param matrix Original rotation; @param base Original coordinate base.
 * @param output Exclusive result; @param isa Admitted native program; @param indices Ordered index token.
 */
template<unsigned...Lanes>[[gnu::always_inline]] inline void transposeFragment(native::Fragment8 weighted,const float*matrix,int base,float*output,ISALevel isa,std::integer_sequence<unsigned,Lanes...>indices)noexcept
{
    (void)indices;(transposeCoordinate<Lanes>(weighted,matrix,base,output,isa),...);
}

/** @brief One complete checked CPU invocation; only this class authors row/head publications. */
class Invocation final
{
public:
    /** @brief Seal original replay, addresses, exclusions and native program before collective execution.
     * @param p Existing arena/cache-owned public kernel bindings.
     * @return Synchronous invocation descriptor, never a capacity/lease or host device-state shadow.
     * @throws std::invalid_argument Before stores for unsupported policy/ISA, malformed
     * replay/ring/selected indices, wrapping metadata or conflicting publications.
     */
    [[nodiscard]] static Invocation bind(const QwenSparseAttention&p)
    {
        validateQwenSparseAttentionArithmetic(p.arithmetic,DeviceType::CPU);validateQwenSparseAttention(p);
        const auto isa=activeISALevel();native::requireNativeProgram(isa);
        // Replay is an original untrusted root: its interval must be admitted
        // before even the first CPU-owned word is copied or interpreted.
        validateReplayRoot(p.replay);
        const auto replay=*p.replay;validateReplay(replay,p.row_capacity,p.token_capacity);
        if(p.kv.key_policy.encoding!=attention::AttentionKeyCacheEncoding::PostRotary)
            throw std::invalid_argument("CPU Qwen sparse attention requires canonical post-RoPE cache publication");
        if(p.kv_rotation)
        {
            if(p.kv.keys.codec!=TensorType::Q16_1||p.kv.values.codec!=TensorType::Q16_1||
               p.kv_rotation->total_dim()!=QwenSparseHeadDim||p.kv_rotation->block_dim()!=QwenSparseHeadDim)
                throw std::invalid_argument("CPU Qwen sparse attention: kv_rotation requires Q16_1 K/V with exact 256-dim rotation");
        }
        const auto keys=native_bank::Binding::bind(p.kv.keys,detail::BankRole::Key,p.kv_heads,p.token_capacity);
        const auto values=native_bank::Binding::bind(p.kv.values,detail::BankRole::Value,p.kv_heads,p.token_capacity);
        const auto rowHeads=std::size_t(p.row_capacity)*p.query_heads;
        const auto output=range(p.output,rowHeads*256);exclude(p,keys,values,output,true);
        if(p.observations)
        {
            const auto observations=range(p.observations,rowHeads);exclude(p,keys,values,observations,false);
            if(observations.overlaps(output))throw std::invalid_argument("CPU QSA output and observations overlap");
        }
        for(int row=0;row<replay.live_rows;++row)
        {
            int origin=0,capacity=0;
            if(!detail::resolveMapping(p.kv,replay,row,p.token_capacity,origin,capacity))
                throw std::invalid_argument("CPU Qwen sparse attention: stale or invalid canonical ring mapping");
            const auto count=p.selected_count[row];if(count<=0||count>QwenSparseSelected)
                throw std::invalid_argument("CPU Qwen sparse attention: invalid selected live count");
            int previous=-1;for(int i=0;i<count;++i)
            {
                const auto token=p.selected[std::size_t(row)*QwenSparseSelected+i];
                if(token<=previous||token>=replay.prefix_tokens+row+1)
                    throw std::invalid_argument("CPU Qwen sparse attention: noncausal, repeated, or unsorted selected index");
                previous=token;
            }
        }
        return Invocation(p,replay,isa,keys,values);
    }
    /** @return Exact original live row/head work, including the zero-work collective case. */
    [[nodiscard]] int rowHeads()const noexcept{return replay_.live_rows*p_.query_heads;}
    /** @return Exact admitted live row count. */
    [[nodiscard]] int liveRows()const noexcept{return replay_.live_rows;}
    /** @return Exact admitted local query-head count. */
    [[nodiscard]] int queryHeads()const noexcept{return p_.query_heads;}
    /** @return Global starting query-head ordinal for GQA KV-group mapping. */
    [[nodiscard]] int queryHeadStart()const noexcept{return p_.query_head_start;}
    /** @return Global query heads per KV head (12 for QFN, 8 for Qwen4-35B-A3B). */
    [[nodiscard]] int gqaGroupSize()const noexcept{return p_.gqa_group_size;}
    /** @return Cold-admitted execution ISA for register-group sizing. */
    [[nodiscard]] ISALevel isa()const noexcept{return isa_;}
    /** @return Whether either key or value bank uses a rotated basis (TQ4/TQ8, Q8_1 Hadamard, or Q16_1 kv_rotation). */
    [[nodiscard]] bool isRotated()const noexcept
    {
        return detail::isRotated(p_.kv.keys)||detail::isRotated(p_.kv.values)||p_.kv_rotation!=nullptr||
               p_.kv.keys.q81_hadamard_basis!=kv_hadamard::KVHadamardBasis::None||
               p_.kv.values.q81_hadamard_basis!=kv_hadamard::KVHadamardBasis::None;
    }
    /** @return Selected token count for admitted live row @p row. */
    [[nodiscard]] int selectedCount(int row)const noexcept{return p_.selected_count[row];}
    /**
     * @brief Execute up to 4 single-row GQA KV groups together in ONE 3-barrier cooperative pass.
     *
     * Fuses K-scoring across `group_count * count`, softmax+transpose across all `total_heads`
     * (e.g. 24 on 2xCPU TP2, 48 on 1xCPU), and V-accumulation across `group_count * 16` AVX-512
     * strips (`32` on 2xCPU TP2 -> all 28 cores busy; `64` on 1xCPU) while preserving exact
     * increasing-token order. Bitwise identical to @ref executeHeadGroup.
     */
    struct CooperativeGroupSpan { int begin; int count; };

    void executeSingleRowGroupsCooperativeInTeam(
        int row,
        const CooperativeGroupSpan *groups,
        int groupCount,
        float *shared_logits) const noexcept
    {
        if (row < 0 || row >= replay_.live_rows || !groups || groupCount <= 0 || groupCount > 4 || !shared_logits)
            native::rejectCodec();
        if (groupCount == 1)
        {
            executeSingleRowGroupCooperativeInTeam(row, groups[0].begin, groups[0].count, shared_logits);
            return;
        }
        bool all_twelve = true;
        bool all_eight = true;
        for (int g = 0; g < groupCount; ++g)
        {
            if (groups[g].count != 12)
                all_twelve = false;
            if (groups[g].count != 8)
                all_eight = false;
        }
        if (all_twelve)
        {
            executeSingleRowMultiGroupCooperativeInTeam<12>(row, groups, groupCount, shared_logits);
            return;
        }
        if (all_eight)
        {
            executeSingleRowMultiGroupCooperativeInTeam<8>(row, groups, groupCount, shared_logits);
            return;
        }
        for (int g = 0; g < groupCount; ++g)
            executeSingleRowGroupCooperativeInTeam(row, groups[g].begin, groups[g].count, shared_logits);
    }

    /**
     * @brief Execute one single-row GQA head group cooperatively across the entire active OpenMP team.
     *
     * Must be called identically by every thread of an active team (no internal fork).
     * Parallelizes K-scoring across `0..count` (decoding each K row ONCE for all `headCount` heads),
     * softmax across heads, and V-accumulation across independent 16-float (AVX-512) or 8-float (AVX2)
     * coordinate strips while walking `i = 0..count-1` in exact original order. Bitwise identical to
     * @ref executeHeadGroup.
     */
    void executeSingleRowGroupCooperativeInTeam(int row,int headBegin,int headCount,float*shared_logits)const noexcept
    {
        if(row<0||row>=replay_.live_rows||headBegin<0||headCount<=0||headCount>12||
           headBegin+headCount>p_.query_heads||!shared_logits)native::rejectCodec();
        switch(headCount)
        {
        case 1: return executeSingleRowGroupCooperativeFixed<1>(row,headBegin,shared_logits);
        case 2: return executeSingleRowGroupCooperativeFixed<2>(row,headBegin,shared_logits);
        case 3: return executeSingleRowGroupCooperativeFixed<3>(row,headBegin,shared_logits);
        case 4: return executeSingleRowGroupCooperativeFixed<4>(row,headBegin,shared_logits);
        case 6: return executeSingleRowGroupCooperativeFixed<6>(row,headBegin,shared_logits);
        case 8: return executeSingleRowGroupCooperativeFixed<8>(row,headBegin,shared_logits);
        case 12: return executeSingleRowGroupCooperativeFixed<12>(row,headBegin,shared_logits);
        default:
            for(int h=0;h<headCount;++h)executeSingleRowGroupCooperativeFixed<1>(row,headBegin+h,shared_logits);
            return;
        }
    }
    /** @brief Execute one admitted contiguous GQA head group sharing a single KV head.
     * @param row Original invocation-local live row index.
     * @param headBegin Starting local query-head index within this row.
     * @param headCount Number of contiguous query heads (1..12) sharing one KV head.
     * @details Dispatches compile-time head-group sizes (1, 2, 3, 4, 6, 12) so every
     * score and value accumulator stays in hardware vector registers with zero stack
     * spills, streaming each native codec fragment once across all heads in the group.
     */
    void executeHeadGroup(int row,int headBegin,int headCount)const noexcept
    {
        if(row<0||row>=replay_.live_rows||headBegin<0||headCount<=0||headCount>12||headBegin+headCount>p_.query_heads)native::rejectCodec();
        switch(headCount)
        {
        case 1: return executeHeadGroupFixed<1>(row,headBegin);
        case 2: return executeHeadGroupFixed<2>(row,headBegin);
        case 3: return executeHeadGroupFixed<3>(row,headBegin);
        case 4: return executeHeadGroupFixed<4>(row,headBegin);
        case 6: return executeHeadGroupFixed<6>(row,headBegin);
        case 8: return executeHeadGroupFixed<8>(row,headBegin);
        case 12: return executeHeadGroupFixed<12>(row,headBegin);
        default:
            for(int h=0;h<headCount;++h)executeHeadGroupFixed<1>(row,headBegin+h);
            return;
        }
    }
    /** @brief Execute 1..4 consecutive live rows sharing a GQA head group with shared KV decoding.
     * @param rowBegin First invocation-local live row index.
     * @param rowCount Number of consecutive live rows (1..4).
     * @param headBegin Starting local query-head index within each row.
     * @param headCount Number of contiguous query heads (1..12) sharing one KV head.
     * @details When AVX-512 is active on an unrotated KV cache and the consecutive rows share
     * a common selected-token prefix of >=16 entries (100% of causal prefill <=2048 and shared
     * sparse prefixes up to 64K+), each shared K row is decoded once into L1d and each 16-token
     * V tile is decoded once into L1d and consumed in exact ascending token order across all rows
     * and heads — 0-ULP bitwise identical to independent single-row execution.
     */
    void executeHeadGroupMultiRow(int rowBegin,int rowCount,int headBegin,int headCount)const noexcept
    {
        if(rowBegin<0||rowCount<=0||rowCount>4||rowBegin+rowCount>replay_.live_rows||
           headBegin<0||headCount<=0||headCount>12||headBegin+headCount>p_.query_heads)native::rejectCodec();
#if defined(__AVX512F__)
        if(rowCount>=2 && isa_==ISALevel::AVX512 &&
           !detail::isRotated(p_.kv.keys) && !detail::isRotated(p_.kv.values) &&
           !p_.kv_rotation &&
           p_.kv.keys.q81_hadamard_basis==kv_hadamard::KVHadamardBasis::None &&
           p_.kv.values.q81_hadamard_basis==kv_hadamard::KVHadamardBasis::None)
        {
            if(rowCount==4)
            {
                switch(headCount)
                {
                case 12: return executeHeadGroupMultiRowAVX512<12,4>(rowBegin,headBegin);
                case 8: return executeHeadGroupMultiRowAVX512<8,4>(rowBegin,headBegin);
                case 6: return executeHeadGroupMultiRowAVX512<6,4>(rowBegin,headBegin);
                case 4: return executeHeadGroupMultiRowAVX512<4,4>(rowBegin,headBegin);
                case 3: return executeHeadGroupMultiRowAVX512<3,4>(rowBegin,headBegin);
                case 2: return executeHeadGroupMultiRowAVX512<2,4>(rowBegin,headBegin);
                case 1: return executeHeadGroupMultiRowAVX512<1,4>(rowBegin,headBegin);
                default: break;
                }
            }
            else if(rowCount==2)
            {
                switch(headCount)
                {
                case 12: return executeHeadGroupMultiRowAVX512<12,2>(rowBegin,headBegin);
                case 8: return executeHeadGroupMultiRowAVX512<8,2>(rowBegin,headBegin);
                case 6: return executeHeadGroupMultiRowAVX512<6,2>(rowBegin,headBegin);
                case 4: return executeHeadGroupMultiRowAVX512<4,2>(rowBegin,headBegin);
                case 3: return executeHeadGroupMultiRowAVX512<3,2>(rowBegin,headBegin);
                case 2: return executeHeadGroupMultiRowAVX512<2,2>(rowBegin,headBegin);
                case 1: return executeHeadGroupMultiRowAVX512<1,2>(rowBegin,headBegin);
                default: break;
                }
            }
            else if(rowCount==3)
            {
                switch(headCount)
                {
                case 12: return executeHeadGroupMultiRowAVX512<12,3>(rowBegin,headBegin);
                case 8: return executeHeadGroupMultiRowAVX512<8,3>(rowBegin,headBegin);
                case 6: return executeHeadGroupMultiRowAVX512<6,3>(rowBegin,headBegin);
                case 4: return executeHeadGroupMultiRowAVX512<4,3>(rowBegin,headBegin);
                case 3: return executeHeadGroupMultiRowAVX512<3,3>(rowBegin,headBegin);
                case 2: return executeHeadGroupMultiRowAVX512<2,3>(rowBegin,headBegin);
                case 1: return executeHeadGroupMultiRowAVX512<1,3>(rowBegin,headBegin);
                default: break;
                }
            }
        }
#endif
#if defined(__AVX2__)
        if(rowCount>=2 && isa_==ISALevel::AVX2 &&
           !detail::isRotated(p_.kv.keys) && !detail::isRotated(p_.kv.values) &&
           !p_.kv_rotation &&
           p_.kv.keys.q81_hadamard_basis==kv_hadamard::KVHadamardBasis::None &&
           p_.kv.values.q81_hadamard_basis==kv_hadamard::KVHadamardBasis::None)
        {
            if(rowCount==4)
            {
                switch(headCount)
                {
                case 12: return executeHeadGroupMultiRowAVX2<12,4>(rowBegin,headBegin);
                case 8: return executeHeadGroupMultiRowAVX2<8,4>(rowBegin,headBegin);
                case 6: return executeHeadGroupMultiRowAVX2<6,4>(rowBegin,headBegin);
                case 4: return executeHeadGroupMultiRowAVX2<4,4>(rowBegin,headBegin);
                case 3: return executeHeadGroupMultiRowAVX2<3,4>(rowBegin,headBegin);
                case 2: return executeHeadGroupMultiRowAVX2<2,4>(rowBegin,headBegin);
                case 1: return executeHeadGroupMultiRowAVX2<1,4>(rowBegin,headBegin);
                default: break;
                }
            }
            else if(rowCount==3)
            {
                switch(headCount)
                {
                case 12: return executeHeadGroupMultiRowAVX2<12,3>(rowBegin,headBegin);
                case 8: return executeHeadGroupMultiRowAVX2<8,3>(rowBegin,headBegin);
                case 6: return executeHeadGroupMultiRowAVX2<6,3>(rowBegin,headBegin);
                case 4: return executeHeadGroupMultiRowAVX2<4,3>(rowBegin,headBegin);
                case 3: return executeHeadGroupMultiRowAVX2<3,3>(rowBegin,headBegin);
                case 2: return executeHeadGroupMultiRowAVX2<2,3>(rowBegin,headBegin);
                case 1: return executeHeadGroupMultiRowAVX2<1,3>(rowBegin,headBegin);
                default: break;
                }
            }
            else if(rowCount==2)
            {
                switch(headCount)
                {
                case 12: return executeHeadGroupMultiRowAVX2<12,2>(rowBegin,headBegin);
                case 8: return executeHeadGroupMultiRowAVX2<8,2>(rowBegin,headBegin);
                case 6: return executeHeadGroupMultiRowAVX2<6,2>(rowBegin,headBegin);
                case 4: return executeHeadGroupMultiRowAVX2<4,2>(rowBegin,headBegin);
                case 3: return executeHeadGroupMultiRowAVX2<3,2>(rowBegin,headBegin);
                case 2: return executeHeadGroupMultiRowAVX2<2,2>(rowBegin,headBegin);
                case 1: return executeHeadGroupMultiRowAVX2<1,2>(rowBegin,headBegin);
                default: break;
                }
            }
        }
#endif
        for(int r=0;r<rowCount;++r)executeHeadGroup(rowBegin+r,headBegin,headCount);
    }
    /** @brief Execute one admitted independent row/head through the native original-storage program.
     * @param rowHead Original invocation-local row/head index, never an inactive capacity row.
     * @details The caller gives each index one worksharing owner and completes
     * its retained team before returning. Numeric corruption remains fatal;
     * earlier retired rows are not rolled back or repaired to a second mode.
     */
    void execute(int rowHead)const noexcept
    {
        if(rowHead<0||rowHead>=rowHeads())native::rejectCodec();
        executeHeadGroupFixed<1>(rowHead/p_.query_heads,rowHead%p_.query_heads);
    }
private:
    /** @brief Compile-time fixed-group native execution keeping all accumulators in vector registers. */
    template<int HeadCount>
    void executeHeadGroupFixed(int row,int headBegin)const noexcept
    {
        static_assert(HeadCount>=1&&HeadCount<=12);
        const int kvHead=(p_.query_head_start+headBegin)/p_.gqa_group_size-p_.kv_head_start;
        if((p_.query_head_start+headBegin+HeadCount-1)/p_.gqa_group_size-p_.kv_head_start!=kvHead)native::rejectCodec();
        const auto count=p_.selected_count[row];if(count<=0||count>QwenSparseSelected)native::rejectCodec();
        const auto*selected=p_.selected+std::size_t(row)*QwenSparseSelected;
        int origin=0,capacity=0;if(!detail::resolveMapping(p_.kv,replay_,row,p_.token_capacity,origin,capacity))native::rejectCodec();

        const float*queries[HeadCount];
        float*outputs[HeadCount];
        float rotatedQueries[HeadCount][256];
        const bool keyRotated=detail::isRotated(p_.kv.keys);
        for(int h=0;h<HeadCount;++h)
        {
            const int rowHead=row*p_.query_heads+headBegin+h;
            const float*q=p_.query+std::size_t(rowHead)*256;
            if(keyRotated)
            {
                for(int c=0;c<256;++c)
                {
                    rotatedQueries[h][c]=native::dot<256>(p_.kv.keys.rotations[kvHead]+c*256,q,isa_);
                    if(!std::isfinite(rotatedQueries[h][c]))native::rejectCodec();
                }
                queries[h]=rotatedQueries[h];
            }
            else if(p_.kv_rotation)
            {
                std::copy_n(q,256,rotatedQueries[h]);
                p_.kv_rotation->rotate_inplace(rotatedQueries[h],256);
                for(int c=0;c<256;++c)
                    if(!std::isfinite(rotatedQueries[h][c]))native::rejectCodec();
                queries[h]=rotatedQueries[h];
            }
            else if(p_.kv.keys.codec==TensorType::Q8_1 && p_.kv.keys.q81_hadamard_basis!=kv_hadamard::KVHadamardBasis::None)
            {
                kv_hadamard::applyForwardHadamardHost(q,rotatedQueries[h],256,p_.kv.keys.q81_hadamard_basis,p_.kv.keys.q81_hadamard_rotary_dim);
                for(int c=0;c<256;++c)
                    if(!std::isfinite(rotatedQueries[h][c]))native::rejectCodec();
                queries[h]=rotatedQueries[h];
            }
            else queries[h]=q;
            outputs[h]=p_.output+std::size_t(rowHead)*256;
        }

        float logits[HeadCount][QwenSparseSelected];
        float maximum[HeadCount];
        for(int h=0;h<HeadCount;++h)maximum[h]=-std::numeric_limits<float>::infinity();

        withDecoder(keys_,kvHead,[&](const auto&decoder)
        {
            for(int i=0;i<count;++i)
            {
#if defined(__AVX512F__) || defined(__AVX2__)
                if(i+2<count)
                {
                    const auto*pb=decoder.row(detail::physicalRow(selected[i+2],origin,capacity)).rawBytes();
                    _mm_prefetch(reinterpret_cast<const char*>(pb),_MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(pb+128),_MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(pb+256),_MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(pb+384),_MM_HINT_T0);
                }
#endif
                const auto nativeRow=decoder.row(detail::physicalRow(selected[i],origin,capacity));
#if defined(__AVX512F__)
                if(isa_==ISALevel::AVX512)
                {
                    __m512 totals[HeadCount];
                    for(int h=0;h<HeadCount;++h)totals[h]=_mm512_setzero_ps();
                    for(int c=0;c<256;c+=16)
                    {
                        const __m512 k=nativeRow.read16AVX512(c);
                        for(int h=0;h<HeadCount;++h)
                            totals[h]=_mm512_fmadd_ps(_mm512_loadu_ps(queries[h]+c),k,totals[h]);
                    }
                    for(int h=0;h<HeadCount;++h)
                    {
                        const float s=native::fold16(totals[h])*0.0625f;
                        if(!std::isfinite(s))native::rejectCodec();
                        logits[h][i]=s;maximum[h]=std::max(maximum[h],s);
                    }
                    continue;
                }
#endif
                if constexpr(HeadCount<=6)
                {
                    native::Fragment8 totals[HeadCount];
                    for(int h=0;h<HeadCount;++h)totals[h]=native::zero8();
                    for(int c=0;c<256;c+=8)
                    {
                        const auto k=nativeRow.read(c);
                        for(int h=0;h<HeadCount;++h)
                            totals[h]=native::fma8(totals[h],native::load8(queries[h]+c),k);
                    }
                    for(int h=0;h<HeadCount;++h)
                    {
                        const float s=native::fold8(totals[h])*0.0625f;
                        if(!std::isfinite(s))native::rejectCodec();
                        logits[h][i]=s;maximum[h]=std::max(maximum[h],s);
                    }
                }
                else
                {
                    // Split into <=6-head register halves on AVX2/NEON to stay spill-free.
                    for(int half=0;half<HeadCount;half+=6)
                    {
                        const int chunk=std::min(6,HeadCount-half);
                        native::Fragment8 totals[6];
                        for(int h=0;h<chunk;++h)totals[h]=native::zero8();
                        for(int c=0;c<256;c+=8)
                        {
                            const auto k=nativeRow.read(c);
                            for(int h=0;h<chunk;++h)
                                totals[h]=native::fma8(totals[h],native::load8(queries[half+h]+c),k);
                        }
                        for(int h=0;h<chunk;++h)
                        {
                            const float s=native::fold8(totals[h])*0.0625f;
                            if(!std::isfinite(s))native::rejectCodec();
                            logits[half+h][i]=s;maximum[half+h]=std::max(maximum[half+h],s);
                        }
                    }
                }
            }
        });

        for(int h=0;h<HeadCount;++h)
        {
            float denominator=0.0f;
            const float m=maximum[h];
            for(int i=0;i<count;++i){logits[h][i]=std::exp(logits[h][i]-m);denominator+=logits[h][i];}
            if(!std::isfinite(denominator)||denominator<=0.0f)native::rejectCodec();
            for(int i=0;i<count;++i)logits[h][i]/=denominator;
        }

        withDecoder(values_,kvHead,[&](const auto&decoder)
        {
            if constexpr(std::remove_cvref_t<decltype(decoder)>::rotatedBasis)
            {
                for(int h=0;h<HeadCount;++h)std::fill_n(outputs[h],256,0.0f);
                for(int base=0;base<256;base+=8)
                {
                    native::Fragment8 weighted[HeadCount];
                    for(int h=0;h<HeadCount;++h)weighted[h]=native::zero8();
                    for(int i=0;i<count;++i)
                    {
                        const auto frag=decoder.row(detail::physicalRow(selected[i],origin,capacity)).read(base);
                        for(int h=0;h<HeadCount;++h)
                            weighted[h]=native::fma8(weighted[h],frag,native::broadcast8(logits[h][i]));
                    }
                    for(int h=0;h<HeadCount;++h)
                    {
                        if(!native::finite8(weighted[h]))native::rejectCodec();
                        transposeFragment(weighted[h],p_.kv.values.rotations[kvHead],base,outputs[h],isa_,std::make_integer_sequence<unsigned,8>{});
                    }
                }
            }
            else
            {
#if defined(__AVX512F__)
                if(isa_==ISALevel::AVX512)
                {
                    if constexpr(HeadCount==1)
                    {
                        __m512 acc[16];
                        for(int t=0;t<16;++t)acc[t]=_mm512_setzero_ps();
                        for(int i=0;i<count;++i)
                        {
                            if(i+2<count)
                            {
                                const auto*pb=decoder.row(detail::physicalRow(selected[i+2],origin,capacity)).rawBytes();
                                _mm_prefetch(reinterpret_cast<const char*>(pb),_MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(pb+128),_MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(pb+256),_MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(pb+384),_MM_HINT_T0);
                            }
                            const auto source=decoder.row(detail::physicalRow(selected[i],origin,capacity));
                            const __m512 prob=_mm512_set1_ps(logits[0][i]);
                            for(int t=0;t<16;++t)
                                acc[t]=_mm512_fmadd_ps(prob,source.read16AVX512(t*16),acc[t]);
                        }
                        for(int t=0;t<16;++t)_mm512_storeu_ps(outputs[0]+t*16,acc[t]);
                    }
                    else
                    {
                        // Decode each 16-token V tile ONCE into L1d (16 KiB) via read16AVX512,
                        // eliminating 8x redundant KV-cache decoding and memory traffic while
                        // preserving exact ascending i = 0..count-1 FMA accumulation order.
                        constexpr int kVTile=16;
                        alignas(64) float v_tile[kVTile][256];
                        for(int i0=0;i0<count;i0+=kVTile)
                        {
                            const int tile_len=std::min(kVTile,count-i0);
                            for(int ti=0;ti<tile_len;++ti)
                            {
                                if(i0+ti+2<count)
                                {
                                    const auto*pb=decoder.row(detail::physicalRow(selected[i0+ti+2],origin,capacity)).rawBytes();
                                    _mm_prefetch(reinterpret_cast<const char*>(pb),_MM_HINT_T0);
                                    _mm_prefetch(reinterpret_cast<const char*>(pb+128),_MM_HINT_T0);
                                    _mm_prefetch(reinterpret_cast<const char*>(pb+256),_MM_HINT_T0);
                                    _mm_prefetch(reinterpret_cast<const char*>(pb+384),_MM_HINT_T0);
                                }
                                const auto source=decoder.row(detail::physicalRow(selected[i0+ti],origin,capacity));
                                for(int c=0;c<256;c+=16)
                                    _mm512_store_ps(&v_tile[ti][c],source.read16AVX512(c));
                            }
                            for(int c=0;c<256;c+=32)
                            {
                                __m512 acc0[HeadCount],acc1[HeadCount];
                                if(i0==0)
                                {
                                    for(int h=0;h<HeadCount;++h){acc0[h]=_mm512_setzero_ps();acc1[h]=_mm512_setzero_ps();}
                                }
                                else
                                {
                                    for(int h=0;h<HeadCount;++h){acc0[h]=_mm512_loadu_ps(outputs[h]+c);acc1[h]=_mm512_loadu_ps(outputs[h]+c+16);}
                                }
                                for(int ti=0;ti<tile_len;++ti)
                                {
                                    const __m512 v0=_mm512_load_ps(&v_tile[ti][c]);
                                    const __m512 v1=_mm512_load_ps(&v_tile[ti][c+16]);
                                    for(int h=0;h<HeadCount;++h)
                                    {
                                        const __m512 prob=_mm512_set1_ps(logits[h][i0+ti]);
                                        acc0[h]=_mm512_fmadd_ps(prob,v0,acc0[h]);
                                        acc1[h]=_mm512_fmadd_ps(prob,v1,acc1[h]);
                                    }
                                }
                                for(int h=0;h<HeadCount;++h)
                                {
                                    _mm512_storeu_ps(outputs[h]+c,acc0[h]);
                                    _mm512_storeu_ps(outputs[h]+c+16,acc1[h]);
                                }
                            }
                        }
                    }
                    return;
                }
#endif
                if constexpr(HeadCount<=6)
                {
                    for(int c=0;c<256;c+=16)
                    {
                        native::Fragment8 acc0[HeadCount],acc1[HeadCount];
                        for(int h=0;h<HeadCount;++h){acc0[h]=native::zero8();acc1[h]=native::zero8();}
                        for(int i=0;i<count;++i)
                        {
                            const auto source=decoder.row(detail::physicalRow(selected[i],origin,capacity));
                            const auto v0=source.read(c);
                            const auto v1=source.read(c+8);
                            for(int h=0;h<HeadCount;++h)
                            {
                                const auto prob=native::broadcast8(logits[h][i]);
                                acc0[h]=native::fma8(acc0[h],prob,v0);
                                acc1[h]=native::fma8(acc1[h],prob,v1);
                            }
                        }
                        for(int h=0;h<HeadCount;++h)
                        {
                            native::store8(outputs[h]+c,acc0[h]);
                            native::store8(outputs[h]+c+8,acc1[h]);
                        }
                    }
                }
                else
                {
                    for(int half=0;half<HeadCount;half+=6)
                    {
                        const int chunk=std::min(6,HeadCount-half);
                        for(int c=0;c<256;c+=16)
                        {
                            native::Fragment8 acc0[6],acc1[6];
                            for(int h=0;h<chunk;++h){acc0[h]=native::zero8();acc1[h]=native::zero8();}
                            for(int i=0;i<count;++i)
                            {
                                const auto source=decoder.row(detail::physicalRow(selected[i],origin,capacity));
                                const auto v0=source.read(c);
                                const auto v1=source.read(c+8);
                                for(int h=0;h<chunk;++h)
                                {
                                    const auto prob=native::broadcast8(logits[half+h][i]);
                                    acc0[h]=native::fma8(acc0[h],prob,v0);
                                    acc1[h]=native::fma8(acc1[h],prob,v1);
                                }
                            }
                            for(int h=0;h<chunk;++h)
                            {
                                native::store8(outputs[half+h]+c,acc0[h]);
                                native::store8(outputs[half+h]+c+8,acc1[h]);
                            }
                        }
                    }
                }
            }
        });

        for(int h=0;h<HeadCount;++h)
        {
            const int rowHead=row*p_.query_heads+headBegin+h;
            float*output=outputs[h];
            if(p_.kv_rotation)
                p_.kv_rotation->inverse_rotate_inplace(output,256);
            else if(p_.kv.values.codec==TensorType::Q8_1 && p_.kv.values.q81_hadamard_basis!=kv_hadamard::KVHadamardBasis::None)
                kv_hadamard::applyInverseHadamardHost(output,output,256,p_.kv.values.q81_hadamard_basis,0);
            for(int c=0;c<256;++c)
            {
                if(p_.gate)
                {const auto gate=p_.gate[std::size_t(rowHead)*256+c];if(!std::isfinite(gate))native::rejectCodec();output[c]*=1.0f/(1.0f+std::exp(-gate));}
                if(!std::isfinite(output[c]))native::rejectCodec();
            }
            if(p_.observations)p_.observations[rowHead]={std::uint64_t(count)*256,std::uint64_t(count)*256,std::uint32_t(count)};
        }
    }

#if defined(__AVX512F__)
    /** @brief AVX-512 shared-prefix multi-row QSA executor (2..4 consecutive rows sharing 1 KV head).
     *
     * Decodes each shared-prefix K row ONCE into L1d (`k_dec[256]`) and scores all `R` rows
     * (paired 2 rows at a time for `HeadCount <= 8`), and decodes each 16-token V tile ONCE into
     * L1d (`v_tile[16][256]`) and accumulates all `R` rows in exact ascending token order.
     * Remaining non-shared tail tokens `common..count[r]-1` execute per row in exact ascending
     * order. Bitwise 0-ULP identical to `R` independent calls to @ref executeHeadGroupFixed.
     */
    template<int HeadCount, int R>
    void executeHeadGroupMultiRowAVX512(int rowBegin,int headBegin)const noexcept
    {
        static_assert(HeadCount>=1&&HeadCount<=12&&R>=2&&R<=4);
        const int kvHead=(p_.query_head_start+headBegin)/p_.gqa_group_size-p_.kv_head_start;
        if((p_.query_head_start+headBegin+HeadCount-1)/p_.gqa_group_size-p_.kv_head_start!=kvHead)native::rejectCodec();

        int counts[R];
        const std::int32_t*selected[R];
        int origin0=0,capacity0=0;
        bool same_mapping=true;
        int min_count=QwenSparseSelected;
        int max_count=0;
        for(int r=0;r<R;++r)
        {
            const int row=rowBegin+r;
            counts[r]=p_.selected_count[row];
            if(counts[r]<=0||counts[r]>QwenSparseSelected)native::rejectCodec();
            selected[r]=p_.selected+std::size_t(row)*QwenSparseSelected;
            int org=0,cap=0;
            if(!detail::resolveMapping(p_.kv,replay_,row,p_.token_capacity,org,cap))native::rejectCodec();
            if(r==0){origin0=org;capacity0=cap;}
            else if(org!=origin0||cap!=capacity0)same_mapping=false;
            min_count=std::min(min_count,counts[r]);
            max_count=std::max(max_count,counts[r]);
        }
        if(!same_mapping||min_count<16)
        {
            for(int r=0;r<R;++r)executeHeadGroupFixed<HeadCount>(rowBegin+r,headBegin);
            return;
        }

        // Measure exact shared prefix `selected[0][0..common) == selected[r][0..common)`.
        int common=0;
        {
            const int vec_end=min_count&~15;
            for(;common<vec_end;common+=16)
            {
                const __m512i v0=_mm512_loadu_si512(selected[0]+common);
                __mmask16 all_eq=0xffffu;
                for(int r=1;r<R;++r)
                    all_eq&=_mm512_cmpeq_epi32_mask(v0,_mm512_loadu_si512(selected[r]+common));
                if(all_eq!=0xffffu)
                {
                    common+=std::countr_zero(static_cast<unsigned>(~all_eq)&0xffffu);
                    goto prefix_done;
                }
            }
            for(;common<min_count;++common)
            {
                const std::int32_t tok=selected[0][common];
                bool ok=true;
                for(int r=1;r<R;++r)if(selected[r][common]!=tok){ok=false;break;}
                if(!ok)break;
            }
        }
    prefix_done:
        if(common<16)
        {
            for(int r=0;r<R;++r)executeHeadGroupFixed<HeadCount>(rowBegin+r,headBegin);
            return;
        }

        const float*queries[R][HeadCount];
        float*outputs[R][HeadCount];
        for(int r=0;r<R;++r)
        {
            const int row=rowBegin+r;
            for(int h=0;h<HeadCount;++h)
            {
                const int rowHead=row*p_.query_heads+headBegin+h;
                queries[r][h]=p_.query+std::size_t(rowHead)*256;
                outputs[r][h]=p_.output+std::size_t(rowHead)*256;
            }
        }

        // Compact per-head stride keeps the touched logits footprint tiny in L2
        // (e.g. 57 KiB at M=437 vs 256 KiB at M=2048). Size the backing buffer to
        // `kMaxHeadStride` (16-aligned >= QwenSparseSelected=2051 -> 2064) so
        // `max_count` in 2049..2051 never overflows `logits_buf`!
        constexpr std::size_t kMaxHeadStride=(static_cast<std::size_t>(QwenSparseSelected)+15u)&~std::size_t{15u};
        const std::size_t stride=(static_cast<std::size_t>(max_count)+15u)&~std::size_t{15u};
        alignas(64) float logits_buf[R*HeadCount*kMaxHeadStride];
        auto logitsRow=[&](int r,int h)noexcept -> float*
        {
            return logits_buf+static_cast<std::size_t>(r*HeadCount+h)*stride;
        };
        float maximum[R][HeadCount];
        for(int r=0;r<R;++r)
            for(int h=0;h<HeadCount;++h)maximum[r][h]=-std::numeric_limits<float>::infinity();

        // Phase 1: K-scoring — decode each shared K row ONCE into L1d (1 KiB) for all R rows.
        withDecoder(keys_,kvHead,[&](const auto&decoder)
        {
            alignas(64) float k_dec[256];
            for(int i=0;i<common;++i)
            {
                if(i+2<common)
                {
                    const auto*pb=decoder.row(detail::physicalRow(selected[0][i+2],origin0,capacity0)).rawBytes();
                    _mm_prefetch(reinterpret_cast<const char*>(pb),_MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(pb+128),_MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(pb+256),_MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(pb+384),_MM_HINT_T0);
                }
                const auto nativeRow=decoder.row(detail::physicalRow(selected[0][i],origin0,capacity0));
                if constexpr(HeadCount<=8)
                {
                    // Decode K once while simultaneously scoring rows 0 & 1 (<=16 ZMMs),
                    // then reuse L1d k_dec for remaining rows 2..R-1!
                    __m512 t0[HeadCount],t1[HeadCount];
                    for(int h=0;h<HeadCount;++h){t0[h]=_mm512_setzero_ps();t1[h]=_mm512_setzero_ps();}
                    for(int c=0;c<256;c+=16)
                    {
                        const __m512 k=nativeRow.read16AVX512(c);
                        if constexpr(R>2)_mm512_store_ps(&k_dec[c],k);
                        for(int h=0;h<HeadCount;++h)
                        {
                            t0[h]=_mm512_fmadd_ps(_mm512_loadu_ps(queries[0][h]+c),k,t0[h]);
                            t1[h]=_mm512_fmadd_ps(_mm512_loadu_ps(queries[1][h]+c),k,t1[h]);
                        }
                    }
                    for(int h=0;h<HeadCount;++h)
                    {
                        const float s0=native::fold16(t0[h])*0.0625f;
                        const float s1=native::fold16(t1[h])*0.0625f;
                        if(!std::isfinite(s0)||!std::isfinite(s1))native::rejectCodec();
                        logitsRow(0,h)[i]=s0;maximum[0][h]=std::max(maximum[0][h],s0);
                        logitsRow(1,h)[i]=s1;maximum[1][h]=std::max(maximum[1][h],s1);
                    }
                    if constexpr(R==4)
                    {
                        __m512 t2[HeadCount],t3[HeadCount];
                        for(int h=0;h<HeadCount;++h){t2[h]=_mm512_setzero_ps();t3[h]=_mm512_setzero_ps();}
                        for(int c=0;c<256;c+=16)
                        {
                            const __m512 k=_mm512_load_ps(&k_dec[c]);
                            for(int h=0;h<HeadCount;++h)
                            {
                                t2[h]=_mm512_fmadd_ps(_mm512_loadu_ps(queries[2][h]+c),k,t2[h]);
                                t3[h]=_mm512_fmadd_ps(_mm512_loadu_ps(queries[3][h]+c),k,t3[h]);
                            }
                        }
                        for(int h=0;h<HeadCount;++h)
                        {
                            const float s2=native::fold16(t2[h])*0.0625f;
                            const float s3=native::fold16(t3[h])*0.0625f;
                            if(!std::isfinite(s2)||!std::isfinite(s3))native::rejectCodec();
                            logitsRow(2,h)[i]=s2;maximum[2][h]=std::max(maximum[2][h],s2);
                            logitsRow(3,h)[i]=s3;maximum[3][h]=std::max(maximum[3][h],s3);
                        }
                    }
                    else if constexpr(R==3)
                    {
                        __m512 t2[HeadCount];
                        for(int h=0;h<HeadCount;++h)t2[h]=_mm512_setzero_ps();
                        for(int c=0;c<256;c+=16)
                        {
                            const __m512 k=_mm512_load_ps(&k_dec[c]);
                            for(int h=0;h<HeadCount;++h)
                                t2[h]=_mm512_fmadd_ps(_mm512_loadu_ps(queries[2][h]+c),k,t2[h]);
                        }
                        for(int h=0;h<HeadCount;++h)
                        {
                            const float s2=native::fold16(t2[h])*0.0625f;
                            if(!std::isfinite(s2))native::rejectCodec();
                            logitsRow(2,h)[i]=s2;maximum[2][h]=std::max(maximum[2][h],s2);
                        }
                    }
                }
                else
                {
                    // HeadCount == 12, R == 2: decode once while scoring row 0, reuse k_dec for row 1.
                    __m512 t0[HeadCount];
                    for(int h=0;h<HeadCount;++h)t0[h]=_mm512_setzero_ps();
                    for(int c=0;c<256;c+=16)
                    {
                        const __m512 k=nativeRow.read16AVX512(c);
                        _mm512_store_ps(&k_dec[c],k);
                        for(int h=0;h<HeadCount;++h)
                            t0[h]=_mm512_fmadd_ps(_mm512_loadu_ps(queries[0][h]+c),k,t0[h]);
                    }
                    for(int h=0;h<HeadCount;++h)
                    {
                        const float s0=native::fold16(t0[h])*0.0625f;
                        if(!std::isfinite(s0))native::rejectCodec();
                        logitsRow(0,h)[i]=s0;maximum[0][h]=std::max(maximum[0][h],s0);
                    }
                    for(int r=1;r<R;++r)
                    {
                        __m512 tr[HeadCount];
                        for(int h=0;h<HeadCount;++h)tr[h]=_mm512_setzero_ps();
                        for(int c=0;c<256;c+=16)
                        {
                            const __m512 k=_mm512_load_ps(&k_dec[c]);
                            for(int h=0;h<HeadCount;++h)
                                tr[h]=_mm512_fmadd_ps(_mm512_loadu_ps(queries[r][h]+c),k,tr[h]);
                        }
                        for(int h=0;h<HeadCount;++h)
                        {
                            const float sr=native::fold16(tr[h])*0.0625f;
                            if(!std::isfinite(sr))native::rejectCodec();
                            logitsRow(r,h)[i]=sr;maximum[r][h]=std::max(maximum[r][h],sr);
                        }
                    }
                }
            }
            // Tail tokens beyond shared prefix (0..3 tokens per row in causal prefill).
            for(int r=0;r<R;++r)
            {
                for(int i=common;i<counts[r];++i)
                {
                    const auto nativeRow=decoder.row(detail::physicalRow(selected[r][i],origin0,capacity0));
                    __m512 totals[HeadCount];
                    for(int h=0;h<HeadCount;++h)totals[h]=_mm512_setzero_ps();
                    for(int c=0;c<256;c+=16)
                    {
                        const __m512 k=nativeRow.read16AVX512(c);
                        for(int h=0;h<HeadCount;++h)
                            totals[h]=_mm512_fmadd_ps(_mm512_loadu_ps(queries[r][h]+c),k,totals[h]);
                    }
                    for(int h=0;h<HeadCount;++h)
                    {
                        const float s=native::fold16(totals[h])*0.0625f;
                        if(!std::isfinite(s))native::rejectCodec();
                        logitsRow(r,h)[i]=s;maximum[r][h]=std::max(maximum[r][h],s);
                    }
                }
            }
        });

        // Phase 2: Exact per-(row, head) softmax.
        for(int r=0;r<R;++r)
        {
            const int cnt=counts[r];
            for(int h=0;h<HeadCount;++h)
            {
                float*lr=logitsRow(r,h);
                float denominator=0.0f;
                const float m=maximum[r][h];
                for(int i=0;i<cnt;++i){lr[i]=std::exp(lr[i]-m);denominator+=lr[i];}
                if(!std::isfinite(denominator)||denominator<=0.0f)native::rejectCodec();
                for(int i=0;i<cnt;++i)lr[i]/=denominator;
            }
        }

        // Phase 3: Shared-prefix L1d-adaptive V-tile accumulation + per-row tail in exact ascending i order.
        const int v_tile_rows = []() noexcept -> int {
            const auto &obs = cpu_cache_observation();
            const std::size_t l1 = obs.private_l1d_bytes ? static_cast<std::size_t>(obs.private_l1d_bytes)
                                                         : static_cast<std::size_t>(cpu_l1_cache_size());
            const std::size_t l1_eff = l1 > 0 ? l1 : std::size_t{32u * 1024u};
            return std::clamp(static_cast<int>((l1_eff / 3u) / (256u * sizeof(float))), 8, 16);
        }();
        withDecoder(values_,kvHead,[&](const auto&decoder)
        {
            if constexpr(!std::remove_cvref_t<decltype(decoder)>::rotatedBasis)
            {
                constexpr int kMaxVTile=16;
                alignas(64) float v_tile[kMaxVTile][256];
                for(int i0=0;i0<common;i0+=v_tile_rows)
                {
                    const int tile_len=std::min(v_tile_rows,common-i0);
                    for(int ti=0;ti<tile_len;++ti)
                    {
                        if(i0+ti+2<common)
                        {
                            const auto*pb=decoder.row(detail::physicalRow(selected[0][i0+ti+2],origin0,capacity0)).rawBytes();
                            _mm_prefetch(reinterpret_cast<const char*>(pb),_MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(pb+128),_MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(pb+256),_MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(pb+384),_MM_HINT_T0);
                        }
                        const auto source=decoder.row(detail::physicalRow(selected[0][i0+ti],origin0,capacity0));
                        for(int c=0;c<256;c+=16)
                            _mm512_store_ps(&v_tile[ti][c],source.read16AVX512(c));
                    }
                    for(int r=0;r<R;++r)
                    {
                        for(int c=0;c<256;c+=32)
                        {
                            __m512 acc0[HeadCount],acc1[HeadCount];
                            if(i0==0)
                            {
                                for(int h=0;h<HeadCount;++h){acc0[h]=_mm512_setzero_ps();acc1[h]=_mm512_setzero_ps();}
                            }
                            else
                            {
                                for(int h=0;h<HeadCount;++h)
                                {
                                    acc0[h]=_mm512_loadu_ps(outputs[r][h]+c);
                                    acc1[h]=_mm512_loadu_ps(outputs[r][h]+c+16);
                                }
                            }
                            for(int ti=0;ti<tile_len;++ti)
                            {
                                const __m512 v0=_mm512_load_ps(&v_tile[ti][c]);
                                const __m512 v1=_mm512_load_ps(&v_tile[ti][c+16]);
                                for(int h=0;h<HeadCount;++h)
                                {
                                    const __m512 prob=_mm512_set1_ps(logitsRow(r,h)[i0+ti]);
                                    acc0[h]=_mm512_fmadd_ps(prob,v0,acc0[h]);
                                    acc1[h]=_mm512_fmadd_ps(prob,v1,acc1[h]);
                                }
                            }
                            for(int h=0;h<HeadCount;++h)
                            {
                                _mm512_storeu_ps(outputs[r][h]+c,acc0[h]);
                                _mm512_storeu_ps(outputs[r][h]+c+16,acc1[h]);
                            }
                        }
                    }
                }
                // Per-row tail V accumulation for tokens [common..counts[r]).
                for(int r=0;r<R;++r)
                {
                    for(int i0=common;i0<counts[r];i0+=v_tile_rows)
                    {
                        const int tile_len=std::min(v_tile_rows,counts[r]-i0);
                        for(int ti=0;ti<tile_len;++ti)
                        {
                            const auto source=decoder.row(detail::physicalRow(selected[r][i0+ti],origin0,capacity0));
                            for(int c=0;c<256;c+=16)
                                _mm512_store_ps(&v_tile[ti][c],source.read16AVX512(c));
                        }
                        for(int c=0;c<256;c+=32)
                        {
                            __m512 acc0[HeadCount],acc1[HeadCount];
                            for(int h=0;h<HeadCount;++h)
                            {
                                acc0[h]=_mm512_loadu_ps(outputs[r][h]+c);
                                acc1[h]=_mm512_loadu_ps(outputs[r][h]+c+16);
                            }
                            for(int ti=0;ti<tile_len;++ti)
                            {
                                const __m512 v0=_mm512_load_ps(&v_tile[ti][c]);
                                const __m512 v1=_mm512_load_ps(&v_tile[ti][c+16]);
                                for(int h=0;h<HeadCount;++h)
                                {
                                    const __m512 prob=_mm512_set1_ps(logitsRow(r,h)[i0+ti]);
                                    acc0[h]=_mm512_fmadd_ps(prob,v0,acc0[h]);
                                    acc1[h]=_mm512_fmadd_ps(prob,v1,acc1[h]);
                                }
                            }
                            for(int h=0;h<HeadCount;++h)
                            {
                                _mm512_storeu_ps(outputs[r][h]+c,acc0[h]);
                                _mm512_storeu_ps(outputs[r][h]+c+16,acc1[h]);
                            }
                        }
                    }
                }
            }
        });

        // Phase 4: Optional output gate, finiteness validation, and traffic observations.
        for(int r=0;r<R;++r)
        {
            const int row=rowBegin+r;
            const int cnt=counts[r];
            for(int h=0;h<HeadCount;++h)
            {
                const int rowHead=row*p_.query_heads+headBegin+h;
                float*output=outputs[r][h];
                for(int c=0;c<256;++c)
                {
                    if(p_.gate)
                    {const auto gate=p_.gate[std::size_t(rowHead)*256+c];if(!std::isfinite(gate))native::rejectCodec();output[c]*=1.0f/(1.0f+std::exp(-gate));}
                    if(!std::isfinite(output[c]))native::rejectCodec();
                }
                if(p_.observations)p_.observations[rowHead]={std::uint64_t(cnt)*256,std::uint64_t(cnt)*256,std::uint32_t(cnt)};
            }
        }
    }
#endif

#if defined(__AVX2__)
    /** @brief AVX2 shared-prefix multi-row QSA executor (2..4 consecutive rows sharing 1 KV head).
     *
     * Decodes each shared-prefix K row ONCE into L1d (`k_dec[256]`) and scores all `R` rows
     * in <=6-head register blocks, then decodes each runtime L1d-bounded V tile ONCE into L1d
     * (`v_tile[v_tile_rows][256]`) and accumulates all `R` rows in exact ascending token order
     * with <=15 live YMM registers (zero spills). 0-ULP bitwise identical to `R` independent
     * calls to @ref executeHeadGroupFixed on AVX2.
     */
    template<int HeadCount, int R>
    void executeHeadGroupMultiRowAVX2(int rowBegin,int headBegin)const noexcept
    {
        static_assert(HeadCount>=1&&HeadCount<=12&&R>=2&&R<=4);
        const int kvHead=(p_.query_head_start+headBegin)/p_.gqa_group_size-p_.kv_head_start;
        if((p_.query_head_start+headBegin+HeadCount-1)/p_.gqa_group_size-p_.kv_head_start!=kvHead)native::rejectCodec();

        int counts[R];
        const std::int32_t*selected[R];
        int origin0=0,capacity0=0;
        bool same_mapping=true;
        int min_count=QwenSparseSelected;
        int max_count=0;
        for(int r=0;r<R;++r)
        {
            const int row=rowBegin+r;
            counts[r]=p_.selected_count[row];
            if(counts[r]<=0||counts[r]>QwenSparseSelected)native::rejectCodec();
            selected[r]=p_.selected+std::size_t(row)*QwenSparseSelected;
            int org=0,cap=0;
            if(!detail::resolveMapping(p_.kv,replay_,row,p_.token_capacity,org,cap))native::rejectCodec();
            if(r==0){origin0=org;capacity0=cap;}
            else if(org!=origin0||cap!=capacity0)same_mapping=false;
            min_count=std::min(min_count,counts[r]);
            max_count=std::max(max_count,counts[r]);
        }
        if(!same_mapping||min_count<16)
        {
            for(int r=0;r<R;++r)executeHeadGroupFixed<HeadCount>(rowBegin+r,headBegin);
            return;
        }

        int common=0;
        {
            const int vec_end=min_count&~7;
            for(;common<vec_end;common+=8)
            {
                const __m256i v0=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(selected[0]+common));
                __m256i all_eq=_mm256_set1_epi32(-1);
                for(int r=1;r<R;++r)
                    all_eq=_mm256_and_si256(all_eq,_mm256_cmpeq_epi32(v0,_mm256_loadu_si256(reinterpret_cast<const __m256i*>(selected[r]+common))));
                const unsigned mask=static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(all_eq)));
                if(mask!=0xffu)
                {
                    common+=std::countr_zero((~mask)&0xffu);
                    goto prefix_done_avx2;
                }
            }
            for(;common<min_count;++common)
            {
                const std::int32_t tok=selected[0][common];
                bool ok=true;
                for(int r=1;r<R;++r)if(selected[r][common]!=tok){ok=false;break;}
                if(!ok)break;
            }
        }
    prefix_done_avx2:
        if(common<16)
        {
            for(int r=0;r<R;++r)executeHeadGroupFixed<HeadCount>(rowBegin+r,headBegin);
            return;
        }

        const float*queries[R][HeadCount];
        float*outputs[R][HeadCount];
        for(int r=0;r<R;++r)
        {
            const int row=rowBegin+r;
            for(int h=0;h<HeadCount;++h)
            {
                const int rowHead=row*p_.query_heads+headBegin+h;
                queries[r][h]=p_.query+std::size_t(rowHead)*256;
                outputs[r][h]=p_.output+std::size_t(rowHead)*256;
            }
        }

        constexpr std::size_t kMaxHeadStride=(static_cast<std::size_t>(QwenSparseSelected)+15u)&~std::size_t{15u};
        const std::size_t stride=(static_cast<std::size_t>(max_count)+15u)&~std::size_t{15u};
        alignas(32) float logits_buf[R*HeadCount*kMaxHeadStride];
        auto logitsRow=[&](int r,int h)noexcept -> float*
        {
            return logits_buf+static_cast<std::size_t>(r*HeadCount+h)*stride;
        };
        float maximum[R][HeadCount];
        for(int r=0;r<R;++r)
            for(int h=0;h<HeadCount;++h)maximum[r][h]=-std::numeric_limits<float>::infinity();

        // Phase 1: Shared-prefix K-scoring — decode each K row ONCE into L1d (1 KiB).
        withDecoder(keys_,kvHead,[&](const auto&decoder)
        {
            alignas(32) float k_dec[256];
            for(int i=0;i<common;++i)
            {
                if(i+2<common)
                {
                    const auto*pb=decoder.row(detail::physicalRow(selected[0][i+2],origin0,capacity0)).rawBytes();
                    _mm_prefetch(reinterpret_cast<const char*>(pb),_MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(pb+128),_MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(pb+256),_MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(pb+384),_MM_HINT_T0);
                }
                const auto nativeRow=decoder.row(detail::physicalRow(selected[0][i],origin0,capacity0));
                for(int c=0;c<256;c+=8)
                    native::store8(&k_dec[c],nativeRow.read(c));
                for(int r=0;r<R;++r)
                {
                    for(int half=0;half<HeadCount;half+=6)
                    {
                        const int chunk=std::min(6,HeadCount-half);
                        native::Fragment8 totals[6];
                        for(int h=0;h<chunk;++h)totals[h]=native::zero8();
                        for(int c=0;c<256;c+=8)
                        {
                            const auto k=native::load8(&k_dec[c]);
                            for(int h=0;h<chunk;++h)
                                totals[h]=native::fma8(totals[h],native::load8(queries[r][half+h]+c),k);
                        }
                        for(int h=0;h<chunk;++h)
                        {
                            const float s=native::fold8(totals[h])*0.0625f;
                            if(!std::isfinite(s))native::rejectCodec();
                            logitsRow(r,half+h)[i]=s;
                            maximum[r][half+h]=std::max(maximum[r][half+h],s);
                        }
                    }
                }
            }
            for(int r=0;r<R;++r)
            {
                for(int i=common;i<counts[r];++i)
                {
                    const auto nativeRow=decoder.row(detail::physicalRow(selected[r][i],origin0,capacity0));
                    for(int c=0;c<256;c+=8)
                        native::store8(&k_dec[c],nativeRow.read(c));
                    for(int half=0;half<HeadCount;half+=6)
                    {
                        const int chunk=std::min(6,HeadCount-half);
                        native::Fragment8 totals[6];
                        for(int h=0;h<chunk;++h)totals[h]=native::zero8();
                        for(int c=0;c<256;c+=8)
                        {
                            const auto k=native::load8(&k_dec[c]);
                            for(int h=0;h<chunk;++h)
                                totals[h]=native::fma8(totals[h],native::load8(queries[r][half+h]+c),k);
                        }
                        for(int h=0;h<chunk;++h)
                        {
                            const float s=native::fold8(totals[h])*0.0625f;
                            if(!std::isfinite(s))native::rejectCodec();
                            logitsRow(r,half+h)[i]=s;
                            maximum[r][half+h]=std::max(maximum[r][half+h],s);
                        }
                    }
                }
            }
        });

        // Phase 2: Exact per-(row, head) softmax.
        for(int r=0;r<R;++r)
        {
            const int cnt=counts[r];
            for(int h=0;h<HeadCount;++h)
            {
                float*lr=logitsRow(r,h);
                float denominator=0.0f;
                const float m=maximum[r][h];
                for(int i=0;i<cnt;++i){lr[i]=std::exp(lr[i]-m);denominator+=lr[i];}
                if(!std::isfinite(denominator)||denominator<=0.0f)native::rejectCodec();
                for(int i=0;i<cnt;++i)lr[i]/=denominator;
            }
        }

        // Phase 3: Runtime L1d-bounded shared V-tile accumulation + per-row tail in exact ascending i order.
        const int v_tile_rows = []() noexcept -> int {
            const auto &obs = cpu_cache_observation();
            const std::size_t l1 = obs.private_l1d_bytes ? static_cast<std::size_t>(obs.private_l1d_bytes)
                                                         : static_cast<std::size_t>(cpu_l1_cache_size());
            const std::size_t l1_eff = l1 > 0 ? l1 : std::size_t{32u * 1024u};
            return std::clamp(static_cast<int>((l1_eff / 3u) / (256u * sizeof(float))), 8, 16);
        }();
        withDecoder(values_,kvHead,[&](const auto&decoder)
        {
            if constexpr(!std::remove_cvref_t<decltype(decoder)>::rotatedBasis)
            {
                constexpr int kMaxVTile=16;
                alignas(32) float v_tile[kMaxVTile][256];
                for(int i0=0;i0<common;i0+=v_tile_rows)
                {
                    const int tile_len=std::min(v_tile_rows,common-i0);
                    for(int ti=0;ti<tile_len;++ti)
                    {
                        if(i0+ti+2<common)
                        {
                            const auto*pb=decoder.row(detail::physicalRow(selected[0][i0+ti+2],origin0,capacity0)).rawBytes();
                            _mm_prefetch(reinterpret_cast<const char*>(pb),_MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(pb+128),_MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(pb+256),_MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(pb+384),_MM_HINT_T0);
                        }
                        const auto source=decoder.row(detail::physicalRow(selected[0][i0+ti],origin0,capacity0));
                        for(int c=0;c<256;c+=8)
                            native::store8(&v_tile[ti][c],source.read(c));
                    }
                    for(int r=0;r<R;++r)
                    {
                        for(int half=0;half<HeadCount;half+=6)
                        {
                            const int chunk=std::min(6,HeadCount-half);
                            for(int c=0;c<256;c+=16)
                            {
                                native::Fragment8 acc0[6],acc1[6];
                                if(i0==0)
                                {
                                    for(int h=0;h<chunk;++h){acc0[h]=native::zero8();acc1[h]=native::zero8();}
                                }
                                else
                                {
                                    for(int h=0;h<chunk;++h)
                                    {
                                        acc0[h]=native::load8(outputs[r][half+h]+c);
                                        acc1[h]=native::load8(outputs[r][half+h]+c+8);
                                    }
                                }
                                for(int ti=0;ti<tile_len;++ti)
                                {
                                    const auto v0=native::load8(&v_tile[ti][c]);
                                    const auto v1=native::load8(&v_tile[ti][c+8]);
                                    for(int h=0;h<chunk;++h)
                                    {
                                        const auto prob=native::broadcast8(logitsRow(r,half+h)[i0+ti]);
                                        acc0[h]=native::fma8(acc0[h],prob,v0);
                                        acc1[h]=native::fma8(acc1[h],prob,v1);
                                    }
                                }
                                for(int h=0;h<chunk;++h)
                                {
                                    native::store8(outputs[r][half+h]+c,acc0[h]);
                                    native::store8(outputs[r][half+h]+c+8,acc1[h]);
                                }
                            }
                        }
                    }
                }
                for(int r=0;r<R;++r)
                {
                    for(int i0=common;i0<counts[r];i0+=v_tile_rows)
                    {
                        const int tile_len=std::min(v_tile_rows,counts[r]-i0);
                        for(int ti=0;ti<tile_len;++ti)
                        {
                            const auto source=decoder.row(detail::physicalRow(selected[r][i0+ti],origin0,capacity0));
                            for(int c=0;c<256;c+=8)
                                native::store8(&v_tile[ti][c],source.read(c));
                        }
                        for(int half=0;half<HeadCount;half+=6)
                        {
                            const int chunk=std::min(6,HeadCount-half);
                            for(int c=0;c<256;c+=16)
                            {
                                native::Fragment8 acc0[6],acc1[6];
                                for(int h=0;h<chunk;++h)
                                {
                                    acc0[h]=native::load8(outputs[r][half+h]+c);
                                    acc1[h]=native::load8(outputs[r][half+h]+c+8);
                                }
                                for(int ti=0;ti<tile_len;++ti)
                                {
                                    const auto v0=native::load8(&v_tile[ti][c]);
                                    const auto v1=native::load8(&v_tile[ti][c+8]);
                                    for(int h=0;h<chunk;++h)
                                    {
                                        const auto prob=native::broadcast8(logitsRow(r,half+h)[i0+ti]);
                                        acc0[h]=native::fma8(acc0[h],prob,v0);
                                        acc1[h]=native::fma8(acc1[h],prob,v1);
                                    }
                                }
                                for(int h=0;h<chunk;++h)
                                {
                                    native::store8(outputs[r][half+h]+c,acc0[h]);
                                    native::store8(outputs[r][half+h]+c+8,acc1[h]);
                                }
                            }
                        }
                    }
                }
            }
        });

        // Phase 4: Optional output gate, finiteness validation, and traffic observations.
        for(int r=0;r<R;++r)
        {
            const int row=rowBegin+r;
            const int cnt=counts[r];
            for(int h=0;h<HeadCount;++h)
            {
                const int rowHead=row*p_.query_heads+headBegin+h;
                float*output=outputs[r][h];
                for(int c=0;c<256;++c)
                {
                    if(p_.gate)
                    {const auto gate=p_.gate[std::size_t(rowHead)*256+c];if(!std::isfinite(gate))native::rejectCodec();output[c]*=1.0f/(1.0f+std::exp(-gate));}
                    if(!std::isfinite(output[c]))native::rejectCodec();
                }
                if(p_.observations)p_.observations[rowHead]={std::uint64_t(cnt)*256,std::uint64_t(cnt)*256,std::uint32_t(cnt)};
            }
        }
    }
#endif

    /**
     * @brief Fused 3-barrier cooperative decode across `groupCount` (2..4) uniform GQA KV groups
     *        (`HeadCount == 12` for QFN or `HeadCount == 8` for Qwen4-35B-A3B).
     *
     * Uses 64-byte-padded per-head contiguous logits/probs inside `shared_logits` (capacity >=
     * `4 * 12 * 2064` floats) so Phase 2 normalizes in-place with ZERO false sharing across heads.
     */
    template <int HeadCount>
    void executeSingleRowMultiGroupCooperativeInTeam(
        int row,
        const CooperativeGroupSpan *groups,
        int groupCount,
        float *shared_logits) const noexcept
    {
        static_assert(HeadCount == 8 || HeadCount == 12);
        constexpr std::size_t kMaxHeadStride = (static_cast<std::size_t>(QwenSparseSelected) + 15u) & ~std::size_t{15u};
        constexpr std::size_t kGroupStride = static_cast<std::size_t>(HeadCount) * kMaxHeadStride;
        const auto count = p_.selected_count[row];
        if (count <= 0 || count > QwenSparseSelected)
            native::rejectCodec();
        const std::size_t head_stride = (static_cast<std::size_t>(count) + 15u) & ~std::size_t{15u};
        const auto *selected = p_.selected + std::size_t(row) * QwenSparseSelected;
        int origin = 0, capacity = 0;
        if (!detail::resolveMapping(p_.kv, replay_, row, p_.token_capacity, origin, capacity))
            native::rejectCodec();

        int kvHeads[4] = {};
        for (int g = 0; g < groupCount; ++g)
        {
            const int headBegin = groups[g].begin;
            if (headBegin < 0 || headBegin + HeadCount > p_.query_heads)
                native::rejectCodec();
            kvHeads[g] = (p_.query_head_start + headBegin) / p_.gqa_group_size - p_.kv_head_start;
            if ((p_.query_head_start + headBegin + HeadCount - 1) / p_.gqa_group_size - p_.kv_head_start != kvHeads[g])
                native::rejectCodec();
        }

        // Phase 1: Parallel K-scoring in 16-token blocks (zero boundary false sharing) with
        // codec dispatch hoisted outside the workshare and real L1 prefetch on selected[i+2].
        const int blocks16 = (count + 15) / 16;
        const int total_k_blocks = groupCount * blocks16;
        withDecoder(keys_, kvHeads[0], [&](const auto &proto_decoder) {
            using DecoderT = std::remove_cvref_t<decltype(proto_decoder)>;
#pragma omp for schedule(static) nowait
            for (int task = 0; task < total_k_blocks; ++task)
            {
                const int g = task / blocks16;
                const int bi = (task % blocks16) * 16;
                const int bend = std::min(bi + 16, count);
                const int headBegin = groups[g].begin;
                const auto decoder = DecoderT::bind(keys_, kvHeads[g]);
                float *g_logits = shared_logits + static_cast<std::size_t>(g) * kGroupStride;
                const float *queries[HeadCount];
                for (int h = 0; h < HeadCount; ++h)
                    queries[h] = p_.query + std::size_t(row * p_.query_heads + headBegin + h) * 256;

                for (int i = bi; i < bend; ++i)
                {
#if defined(__AVX512F__) || defined(__AVX2__)
                    if (i + 2 < bend)
                    {
                        const auto *pb = decoder.row(detail::physicalRow(selected[i + 2], origin, capacity)).rawBytes();
                        _mm_prefetch(reinterpret_cast<const char *>(pb), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char *>(pb + 128), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char *>(pb + 256), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char *>(pb + 384), _MM_HINT_T0);
                        if constexpr (DecoderT::isQ16_1)
                            _mm_prefetch(reinterpret_cast<const char *>(pb + 512), _MM_HINT_T0);
                    }
#endif
                    const auto nativeRow = decoder.row(detail::physicalRow(selected[i], origin, capacity));
#if defined(__AVX512F__)
                    if (isa_ == ISALevel::AVX512)
                    {
                        __m512 totals[HeadCount];
                        for (int h = 0; h < HeadCount; ++h) totals[h] = _mm512_setzero_ps();
                        for (int c = 0; c < 256; c += 16)
                        {
                            const __m512 k = nativeRow.read16AVX512(c);
                            for (int h = 0; h < HeadCount; ++h)
                                totals[h] = _mm512_fmadd_ps(_mm512_loadu_ps(queries[h] + c), k, totals[h]);
                        }
                        for (int h = 0; h < HeadCount; ++h)
                        {
                            const float s = native::fold16(totals[h]) * 0.0625f;
                            if (!std::isfinite(s)) native::rejectCodec();
                            g_logits[static_cast<std::size_t>(h) * head_stride + i] = s;
                        }
                        continue;
                    }
#endif
                    for (int half = 0; half < HeadCount; half += 6)
                    {
                        const int chunk = std::min(6, HeadCount - half);
                        native::Fragment8 totals[6];
                        for (int h = 0; h < chunk; ++h) totals[h] = native::zero8();
                        for (int c = 0; c < 256; c += 8)
                        {
                            const auto k = nativeRow.read(c);
                            for (int h = 0; h < chunk; ++h)
                                totals[h] = native::fma8(totals[h], native::load8(queries[half + h] + c), k);
                        }
                        for (int h = 0; h < chunk; ++h)
                        {
                            const float s = native::fold8(totals[h]) * 0.0625f;
                            if (!std::isfinite(s)) native::rejectCodec();
                            g_logits[static_cast<std::size_t>(half + h) * head_stride + i] = s;
                        }
                    }
                }
            }
        });
        ::llaminar2::cpu::retainedTeamBarrier();

        // Phase 2: In-place exact softmax across ALL groupCount * HeadCount heads (64B-disjoint rows, ZERO false sharing).
        const int total_heads = groupCount * HeadCount;
#pragma omp for schedule(static) nowait
        for (int gh = 0; gh < total_heads; ++gh)
        {
            const int g = gh / HeadCount;
            const int h = gh % HeadCount;
            float *g_logits = shared_logits + static_cast<std::size_t>(g) * kGroupStride;
            float *row_logits = g_logits + static_cast<std::size_t>(h) * head_stride;
            float m = -std::numeric_limits<float>::infinity();
            int i = 0;
#if defined(__AVX512F__)
            if (isa_ == ISALevel::AVX512 && count >= 16)
            {
                __m512 vm = _mm512_set1_ps(m);
                for (; i + 16 <= count; i += 16)
                    vm = _mm512_max_ps(vm, _mm512_loadu_ps(row_logits + i));
                m = _mm512_reduce_max_ps(vm);
            }
#endif
            for (; i < count; ++i) m = std::max(m, row_logits[i]);
            float denominator = 0.0f;
            for (i = 0; i < count; ++i) { row_logits[i] = std::exp(row_logits[i] - m); denominator += row_logits[i]; }
            if (!std::isfinite(denominator) || denominator <= 0.0f) native::rejectCodec();
            i = 0;
#if defined(__AVX512F__)
            if (isa_ == ISALevel::AVX512 && count >= 16)
            {
                // IEEE-754 exact vector division (0-ULP identical to scalar row_logits[i] / denominator).
                const __m512 vden = _mm512_set1_ps(denominator);
                for (; i + 16 <= count; i += 16)
                    _mm512_storeu_ps(row_logits + i, _mm512_div_ps(_mm512_loadu_ps(row_logits + i), vden));
            }
#endif
            for (; i < count; ++i) row_logits[i] = row_logits[i] / denominator;
        }
        ::llaminar2::cpu::retainedTeamBarrier();

        // Phase 3: Parallel V-accumulation across ALL groupCount * 16 strips * kHeadSlices slices.
        // For HeadCount == 8 (Qwen4-35B GQA=8), keep all 8 head accumulators live in ZMMs
        // (9 ZMMs total, 0 spills), halving V-cache DRAM loads & Q16_1 decodes vs 4-head splits!
#if defined(__AVX512F__)
        if (isa_ == ISALevel::AVX512)
        {
            constexpr int kSliceHeads = (HeadCount == 8) ? 8 : 4;
            constexpr int kHeadSlices = HeadCount / kSliceHeads; // 3 for 12-head QFN, 1 for 8-head Qwen4-35B
            const int total_tasks = groupCount * 16 * kHeadSlices;
            withDecoder(values_, kvHeads[0], [&](const auto &proto_decoder) {
                using DecoderT = std::remove_cvref_t<decltype(proto_decoder)>;
                if constexpr (!DecoderT::rotatedBasis)
                {
#pragma omp for schedule(static) nowait
                    for (int task = 0; task < total_tasks; ++task)
                    {
                        const int g = task / (16 * kHeadSlices);
                        const int rem = task % (16 * kHeadSlices);
                        const int c = (rem / kHeadSlices) * 16;
                        const int h0 = (rem % kHeadSlices) * kSliceHeads;
                        const int headBegin = groups[g].begin;
                        const auto decoder = DecoderT::bind(values_, kvHeads[g]);
                        const float *g_logits = shared_logits + static_cast<std::size_t>(g) * kGroupStride;
                        const float *p_rows[kSliceHeads];
                        float *outputs[kSliceHeads];
                        for (int h = 0; h < kSliceHeads; ++h)
                        {
                            p_rows[h] = g_logits + static_cast<std::size_t>(h0 + h) * head_stride;
                            outputs[h] = p_.output + std::size_t(row * p_.query_heads + headBegin + h0 + h) * 256;
                        }
                        __m512 acc[kSliceHeads];
                        for (int h = 0; h < kSliceHeads; ++h) acc[h] = _mm512_setzero_ps();
                        for (int i = 0; i < count; ++i)
                        {
                            if (i + 4 < count)
                                decoder.row(detail::physicalRow(selected[i + 4], origin, capacity)).prefetchSlice16(c);
                            const auto source = decoder.row(detail::physicalRow(selected[i], origin, capacity));
                            const __m512 v = source.read16AVX512(c);
#pragma GCC unroll 8
                            for (int h = 0; h < kSliceHeads; ++h)
                                acc[h] = _mm512_fmadd_ps(_mm512_set1_ps(p_rows[h][i]), v, acc[h]);
                        }
                        const __m512i abs_mask = _mm512_set1_epi32(0x7fffffff);
                        const __m512 flt_max = _mm512_set1_ps(std::numeric_limits<float>::max());
                        for (int h = 0; h < kSliceHeads; ++h)
                        {
                            float *out = outputs[h] + c;
                            _mm512_storeu_ps(out, acc[h]);
                            if (__builtin_expect(p_.gate != nullptr, 0))
                            {
                                const int rowHead = row * p_.query_heads + headBegin + h0 + h;
                                for (int lane_i = 0; lane_i < 16; ++lane_i)
                                {
                                    const auto gv = p_.gate[std::size_t(rowHead) * 256 + c + lane_i];
                                    if (!std::isfinite(gv)) native::rejectCodec();
                                    out[lane_i] *= 1.0f / (1.0f + std::exp(-gv));
                                    if (!std::isfinite(out[lane_i])) native::rejectCodec();
                                }
                            }
                            else
                            {
                                const __m512 mag = _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(acc[h]), abs_mask));
                                if (__builtin_expect(_mm512_cmp_ps_mask(mag, flt_max, _CMP_LE_OQ) != 0xffffu, 0))
                                    native::rejectCodec();
                            }
                        }
                    }
                }
            });
            ::llaminar2::cpu::retainedTeamBarrier();
        }
        else
#endif
        {
            // AVX2/NEON: transpose into probs_t for <=6-head L1d locality.
            const int total_t_blocks = groupCount * blocks16;
#pragma omp for schedule(static)
            for (int task = 0; task < total_t_blocks; ++task)
            {
                const int g = task / blocks16;
                const int bi = (task % blocks16) * 16;
                const int bend = std::min(bi + 16, count);
                const float *g_logits = shared_logits + static_cast<std::size_t>(g) * kGroupStride;
                float *g_probs_t = shared_logits + static_cast<std::size_t>(4 + g) * kGroupStride;
                for (int i = bi; i < bend; ++i)
                {
                    float *dst = g_probs_t + static_cast<std::size_t>(i) * static_cast<std::size_t>(HeadCount);
                    for (int h = 0; h < HeadCount; ++h)
                        dst[h] = g_logits[static_cast<std::size_t>(h) * head_stride + i];
                }
            }
            const int total_strips = groupCount * 32;
            withDecoder(values_, kvHeads[0], [&](const auto &proto_decoder) {
                using DecoderT = std::remove_cvref_t<decltype(proto_decoder)>;
                if constexpr (!DecoderT::rotatedBasis)
                {
#pragma omp for schedule(static)
                    for (int task = 0; task < total_strips; ++task)
                    {
                        const int g = task / 32;
                        const int c = (task % 32) * 8;
                        const int headBegin = groups[g].begin;
                        const auto decoder = DecoderT::bind(values_, kvHeads[g]);
                        const float *g_probs_t = shared_logits + static_cast<std::size_t>(4 + g) * kGroupStride;
                        float *outputs[HeadCount];
                        for (int h = 0; h < HeadCount; ++h)
                            outputs[h] = p_.output + std::size_t(row * p_.query_heads + headBegin + h) * 256;

                        for (int half = 0; half < HeadCount; half += 6)
                        {
                            const int chunk = std::min(6, HeadCount - half);
                            native::Fragment8 acc[6];
                            for (int h = 0; h < chunk; ++h) acc[h] = native::zero8();
                            for (int i = 0; i < count; ++i)
                            {
                                const auto source = decoder.row(detail::physicalRow(selected[i], origin, capacity));
                                const auto v = source.read(c);
                                const float *pi = g_probs_t + static_cast<std::size_t>(i) * static_cast<std::size_t>(HeadCount) + half;
                                for (int h = 0; h < chunk; ++h)
                                    acc[h] = native::fma8(acc[h], native::broadcast8(pi[h]), v);
                            }
                            for (int h = 0; h < chunk; ++h)
                            {
                                const int rowHead = row * p_.query_heads + headBegin + half + h;
                                float *out = outputs[half + h] + c;
                                native::store8(out, acc[h]);
                                for (int lane_i = 0; lane_i < 8; ++lane_i)
                                {
                                    if (p_.gate)
                                    {
                                        const auto gv = p_.gate[std::size_t(rowHead) * 256 + c + lane_i];
                                        if (!std::isfinite(gv)) native::rejectCodec();
                                        out[lane_i] *= 1.0f / (1.0f + std::exp(-gv));
                                    }
                                    if (!std::isfinite(out[lane_i])) native::rejectCodec();
                                }
                            }
                        }
                    }
                }
            });
        }

        if (p_.observations)
        {
#pragma omp single
            {
                for (int g = 0; g < groupCount; ++g)
                {
                    for (int h = 0; h < HeadCount; ++h)
                    {
                        const int rowHead = row * p_.query_heads + groups[g].begin + h;
                        p_.observations[rowHead] = {std::uint64_t(count) * 256, std::uint64_t(count) * 256, std::uint32_t(count)};
                    }
                }
            }
        }
    }

    template<int HeadCount>
    void executeSingleRowGroupCooperativeFixed(int row,int headBegin,float*shared_logits)const noexcept
    {
        static_assert(HeadCount>=1&&HeadCount<=12);
        const int kvHead=(p_.query_head_start+headBegin)/p_.gqa_group_size-p_.kv_head_start;
        if((p_.query_head_start+headBegin+HeadCount-1)/p_.gqa_group_size-p_.kv_head_start!=kvHead)native::rejectCodec();
        const auto count=p_.selected_count[row];if(count<=0||count>QwenSparseSelected)native::rejectCodec();
        const std::size_t head_stride=(static_cast<std::size_t>(count)+15u)&~std::size_t{15u};
        const auto*selected=p_.selected+std::size_t(row)*QwenSparseSelected;
        int origin=0,capacity=0;if(!detail::resolveMapping(p_.kv,replay_,row,p_.token_capacity,origin,capacity))native::rejectCodec();

        const float*queries[HeadCount];
        float*outputs[HeadCount];
        for(int h=0;h<HeadCount;++h)
        {
            const int rowHead=row*p_.query_heads+headBegin+h;
            queries[h]=p_.query+std::size_t(rowHead)*256;
            outputs[h]=p_.output+std::size_t(rowHead)*256;
        }

        // Phase 1: Parallel K-scoring in 16-token blocks (zero boundary false sharing on shared_logits!)
        // with real L1 prefetch on selected[i+2]; each KV row is decoded ONCE for all HeadCount heads.
        const int blocks16 = (count + 15) / 16;
        withDecoder(keys_,kvHead,[&](const auto&decoder)
        {
#pragma omp for schedule(static) nowait
            for(int blk=0;blk<blocks16;++blk)
            {
                const int bi=blk*16;
                const int bend=std::min(bi+16,count);
                for(int i=bi;i<bend;++i)
                {
#if defined(__AVX512F__) || defined(__AVX2__)
                    if(i+2<bend)
                    {
                        const auto*pb=decoder.row(detail::physicalRow(selected[i+2],origin,capacity)).rawBytes();
                        _mm_prefetch(reinterpret_cast<const char*>(pb),_MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(pb+128),_MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(pb+256),_MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(pb+384),_MM_HINT_T0);
                        if constexpr(std::remove_cvref_t<decltype(decoder)>::isQ16_1)
                            _mm_prefetch(reinterpret_cast<const char*>(pb+512),_MM_HINT_T0);
                    }
#endif
                    const auto nativeRow=decoder.row(detail::physicalRow(selected[i],origin,capacity));
#if defined(__AVX512F__)
                    if(isa_==ISALevel::AVX512)
                    {
                        __m512 totals[HeadCount];
                        for(int h=0;h<HeadCount;++h)totals[h]=_mm512_setzero_ps();
                        for(int c=0;c<256;c+=16)
                        {
                            const __m512 k=nativeRow.read16AVX512(c);
                            for(int h=0;h<HeadCount;++h)
                                totals[h]=_mm512_fmadd_ps(_mm512_loadu_ps(queries[h]+c),k,totals[h]);
                        }
                        for(int h=0;h<HeadCount;++h)
                        {
                            const float s=native::fold16(totals[h])*0.0625f;
                            if(!std::isfinite(s))native::rejectCodec();
                            shared_logits[static_cast<std::size_t>(h)*head_stride+i]=s;
                        }
                        continue;
                    }
#endif
                    if constexpr(HeadCount<=6)
                    {
                        native::Fragment8 totals[HeadCount];
                        for(int h=0;h<HeadCount;++h)totals[h]=native::zero8();
                        for(int c=0;c<256;c+=8)
                        {
                            const auto k=nativeRow.read(c);
                            for(int h=0;h<HeadCount;++h)
                                totals[h]=native::fma8(totals[h],native::load8(queries[h]+c),k);
                        }
                        for(int h=0;h<HeadCount;++h)
                        {
                            const float s=native::fold8(totals[h])*0.0625f;
                            if(!std::isfinite(s))native::rejectCodec();
                            shared_logits[static_cast<std::size_t>(h)*head_stride+i]=s;
                        }
                    }
                    else
                    {
                        for(int half=0;half<HeadCount;half+=6)
                        {
                            const int chunk=std::min(6,HeadCount-half);
                            native::Fragment8 totals[6];
                            for(int h=0;h<chunk;++h)totals[h]=native::zero8();
                            for(int c=0;c<256;c+=8)
                            {
                                const auto k=nativeRow.read(c);
                                for(int h=0;h<chunk;++h)
                                    totals[h]=native::fma8(totals[h],native::load8(queries[half+h]+c),k);
                            }
                            for(int h=0;h<chunk;++h)
                            {
                                const float s=native::fold8(totals[h])*0.0625f;
                                if(!std::isfinite(s))native::rejectCodec();
                                shared_logits[static_cast<std::size_t>(half+h)*head_stride+i]=s;
                            }
                        }
                    }
                }
            }
        });
        ::llaminar2::cpu::retainedTeamBarrier();

        // Phase 2: Exact softmax across heads on 64-byte-padded rows (ZERO cross-head false sharing).
        // When HeadCount==8 and count>=192 on >=16 threads, parallelize scalar std::exp across 24
        // slices (8 heads x 3 slices) writing into disjoint probs_t (ZERO data race vs read-only
        // row_logits!), then accumulate denominator in exact i=0..count-1 order into row_logits.
        constexpr std::size_t kMaxPaddedSelected=(static_cast<std::size_t>(QwenSparseSelected)+15u)&~std::size_t{15u};
        float*probs_t=shared_logits+12u*kMaxPaddedSelected;
        const int nt_p2 = std::max(1, omp_get_num_threads());
        if constexpr (HeadCount == 8)
        {
            if (count >= 192 && nt_p2 >= 16)
            {
                constexpr int kExpSlices = 3;
                constexpr int kTotalExpTasks = HeadCount * kExpSlices; // 24
                const int tid_p2 = omp_get_thread_num();
                if (tid_p2 < kTotalExpTasks)
                {
                    const int h = tid_p2 / kExpSlices;
                    const int s = tid_p2 % kExpSlices;
                    const float *row_logits = shared_logits + static_cast<std::size_t>(h) * head_stride;
                    float m = -std::numeric_limits<float>::infinity();
                    int mi = 0;
#if defined(__AVX512F__)
                    if (isa_ == ISALevel::AVX512 && count >= 16)
                    {
                        __m512 vm = _mm512_set1_ps(m);
                        for (; mi + 16 <= count; mi += 16)
                            vm = _mm512_max_ps(vm, _mm512_loadu_ps(row_logits + mi));
                        m = _mm512_reduce_max_ps(vm);
                    }
#endif
                    for (; mi < count; ++mi)
                        m = std::max(m, row_logits[mi]);
                    const int i_begin = (s * count) / kExpSlices;
                    const int i_end = ((s + 1) * count) / kExpSlices;
                    float *exp_dst = probs_t + static_cast<std::size_t>(h) * head_stride;
                    for (int i = i_begin; i < i_end; ++i)
                        exp_dst[i] = std::exp(row_logits[i] - m);
                }
                ::llaminar2::cpu::retainedTeamBarrier();
                if (tid_p2 < HeadCount)
                {
                    const int h = tid_p2;
                    const float *exp_src = probs_t + static_cast<std::size_t>(h) * head_stride;
                    float *row_logits = shared_logits + static_cast<std::size_t>(h) * head_stride;
                    float denominator = 0.0f;
                    for (int i = 0; i < count; ++i)
                        denominator += exp_src[i];
                    if (!std::isfinite(denominator) || denominator <= 0.0f)
                        native::rejectCodec();
                    int di = 0;
#if defined(__AVX512F__)
                    if (isa_ == ISALevel::AVX512 && count >= 16)
                    {
                        const __m512 vden = _mm512_set1_ps(denominator);
                        for (; di + 16 <= count; di += 16)
                            _mm512_storeu_ps(row_logits + di, _mm512_div_ps(_mm512_loadu_ps(exp_src + di), vden));
                    }
#endif
                    for (; di < count; ++di)
                        row_logits[di] = exp_src[di] / denominator;
                }
                ::llaminar2::cpu::retainedTeamBarrier();
            }
            else
            {
#pragma omp for schedule(static) nowait
                for(int h=0;h<HeadCount;++h)
                {
                    float*row_logits=shared_logits+static_cast<std::size_t>(h)*head_stride;
                    float m=-std::numeric_limits<float>::infinity();
                    int mi=0;
#if defined(__AVX512F__)
                    if(isa_==ISALevel::AVX512 && count>=16)
                    {
                        __m512 vm=_mm512_set1_ps(m);
                        for(;mi+16<=count;mi+=16)vm=_mm512_max_ps(vm,_mm512_loadu_ps(row_logits+mi));
                        m=_mm512_reduce_max_ps(vm);
                    }
#endif
                    for(;mi<count;++mi)m=std::max(m,row_logits[mi]);
                    float denominator=0.0f;
                    for(int i=0;i<count;++i){row_logits[i]=std::exp(row_logits[i]-m);denominator+=row_logits[i];}
                    if(!std::isfinite(denominator)||denominator<=0.0f)native::rejectCodec();
                    int di=0;
#if defined(__AVX512F__)
                    if(isa_==ISALevel::AVX512 && count>=16)
                    {
                        const __m512 vden=_mm512_set1_ps(denominator);
                        for(;di+16<=count;di+=16)_mm512_storeu_ps(row_logits+di,_mm512_div_ps(_mm512_loadu_ps(row_logits+di),vden));
                    }
#endif
                    for(;di<count;++di)row_logits[di]=row_logits[di]/denominator;
                }
                ::llaminar2::cpu::retainedTeamBarrier();
            }
        }
        else
        {
#pragma omp for schedule(static) nowait
            for(int h=0;h<HeadCount;++h)
            {
                float*row_logits=shared_logits+static_cast<std::size_t>(h)*head_stride;
                float m=-std::numeric_limits<float>::infinity();
                for(int i=0;i<count;++i)m=std::max(m,row_logits[i]);
                float denominator=0.0f;
                for(int i=0;i<count;++i){row_logits[i]=std::exp(row_logits[i]-m);denominator+=row_logits[i];}
                if(!std::isfinite(denominator)||denominator<=0.0f)native::rejectCodec();
                for(int i=0;i<count;++i)row_logits[i]=row_logits[i]/denominator;
            }
            ::llaminar2::cpu::retainedTeamBarrier();
        }

        // Phase 3 (AVX-512 HeadCount==12 and HeadCount==8 direct fast paths): read directly
        // from shared_logits, skipping Phase 2b transpose & eliminating 1 full barrier per layer!
        // For HeadCount==8 (Qwen4-35B TP=2, 16 strips x 8 heads = 128 head-strips), partition the
        // 128 head-strips contiguously across all threads (4-5 head-strips/core vs 8 before = 1.6x
        // lower critical path) and coalesce same-strip heads so each V-vector is decoded ONCE per strip!
#if defined(__AVX512F__)
        if constexpr(HeadCount==12 || HeadCount==8)
        {
            if(isa_==ISALevel::AVX512)
            {
                withDecoder(values_,kvHead,[&](const auto&decoder)
                {
                    if constexpr(!std::remove_cvref_t<decltype(decoder)>::rotatedBasis)
                    {
                        if constexpr(HeadCount==8)
                        {
                            // Zero-strip-crossing compile-time H=4 / H=8 V-accumulation:
                            // For 16 < nt < 32 (e.g. nt = 28), split `n_split = nt - 16` (12) strips
                            // into two H=4 tasks (24 tasks) and keep `16 - n_split` (4) strips as
                            // H=8 tasks -> EXACTLY `nt` tasks so EVERY core runs ONE single count-token
                            // pass (halving V-cache decodes/DRAM loads vs strip-straddling!) with
                            // compile-time register-resident accumulators (zero spills) and exact
                            // codec-aware i+4 prefetch!
                            const int nt = std::max(1, omp_get_num_threads());
                            const int tid = omp_get_thread_num();
                            const __m512i abs_mask = _mm512_set1_epi32(0x7fffffff);
                            const __m512 flt_max = _mm512_set1_ps(std::numeric_limits<float>::max());
                            auto run_v_fixed = [&]<int H>(int strip, int h0) noexcept {
                                const int c = strip * 16;
                                const float *p_rows[H];
                                __m512 acc[H];
#pragma GCC unroll 8
                                for (int h = 0; h < H; ++h)
                                {
                                    p_rows[h] = shared_logits + static_cast<std::size_t>(h0 + h) * head_stride;
                                    acc[h] = _mm512_setzero_ps();
                                }
                                for (int i = 0; i < count; ++i)
                                {
                                    if (i + 4 < count)
                                        decoder.row(detail::physicalRow(selected[i + 4], origin, capacity)).prefetchSlice16(c);
                                    const auto source = decoder.row(detail::physicalRow(selected[i], origin, capacity));
                                    const __m512 v = source.read16AVX512(c);
#pragma GCC unroll 8
                                    for (int h = 0; h < H; ++h)
                                        acc[h] = _mm512_fmadd_ps(_mm512_set1_ps(p_rows[h][i]), v, acc[h]);
                                }
                                for (int h = 0; h < H; ++h)
                                {
                                    float *out = outputs[h0 + h] + c;
                                    _mm512_storeu_ps(out, acc[h]);
                                    if (__builtin_expect(p_.gate != nullptr, 0))
                                    {
                                        const int rowHead = row * p_.query_heads + headBegin + h0 + h;
                                        for (int lane_i = 0; lane_i < 16; ++lane_i)
                                        {
                                            const auto g = p_.gate[std::size_t(rowHead) * 256 + c + lane_i];
                                            if (!std::isfinite(g)) native::rejectCodec();
                                            out[lane_i] *= 1.0f / (1.0f + std::exp(-g));
                                            if (!std::isfinite(out[lane_i])) native::rejectCodec();
                                        }
                                    }
                                    else
                                    {
                                        const __m512 mag = _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(acc[h]), abs_mask));
                                        if (__builtin_expect(_mm512_cmp_ps_mask(mag, flt_max, _CMP_LE_OQ) != 0xffffu, 0))
                                            native::rejectCodec();
                                    }
                                }
                            };
                            if (nt > 16 && nt < 32)
                            {
                                const int n_split = nt - 16;
                                const int split_tasks = n_split * 2;
                                if (tid < split_tasks)
                                    run_v_fixed.template operator()<4>(tid >> 1, (tid & 1) * 4);
                                else if (tid < nt)
                                    run_v_fixed.template operator()<8>(n_split + (tid - split_tasks), 0);
                            }
                            else if (nt >= 32)
                            {
#pragma omp for schedule(static) nowait
                                for (int task = 0; task < 32; ++task)
                                    run_v_fixed.template operator()<4>(task >> 1, (task & 1) * 4);
                            }
                            else
                            {
#pragma omp for schedule(static) nowait
                                for (int strip = 0; strip < 16; ++strip)
                                    run_v_fixed.template operator()<8>(strip, 0);
                            }
                            ::llaminar2::cpu::retainedTeamBarrier();
                        }
                        else
                        {
                        constexpr int kHeadSlices=3;
                        constexpr int kSliceHeads=4;
#pragma omp for schedule(static)
                        for(int task=0;task<16*kHeadSlices;++task)
                        {
                            const int c=(task/kHeadSlices)*16;
                            const int h0=(task%kHeadSlices)*kSliceHeads;
                            const float*p_rows[kSliceHeads];
                            for(int h=0;h<kSliceHeads;++h)
                                p_rows[h]=shared_logits+static_cast<std::size_t>(h0+h)*head_stride;
                            __m512 acc[kSliceHeads];
                            for(int h=0;h<kSliceHeads;++h)acc[h]=_mm512_setzero_ps();
                            for(int i=0;i<count;++i)
                            {
                                if(i+2<count)
                                {
                                    const auto*pb=decoder.row(detail::physicalRow(selected[i+2],origin,capacity)).rawBytes();
                                    _mm_prefetch(reinterpret_cast<const char*>(pb+(c*2)),_MM_HINT_T0);
                                }
                                const auto source=decoder.row(detail::physicalRow(selected[i],origin,capacity));
                                const __m512 v=source.read16AVX512(c);
#pragma GCC unroll 4
                                for(int h=0;h<kSliceHeads;++h)
                                    acc[h]=_mm512_fmadd_ps(_mm512_set1_ps(p_rows[h][i]),v,acc[h]);
                            }
                            const __m512i abs_mask=_mm512_set1_epi32(0x7fffffff);
                            const __m512 flt_max=_mm512_set1_ps(std::numeric_limits<float>::max());
                            for(int h=0;h<kSliceHeads;++h)
                            {
                                float*out=outputs[h0+h]+c;
                                _mm512_storeu_ps(out,acc[h]);
                                if(__builtin_expect(p_.gate!=nullptr,0))
                                {
                                    const int rowHead=row*p_.query_heads+headBegin+h0+h;
                                    for(int lane_i=0;lane_i<16;++lane_i)
                                    {
                                        const auto g=p_.gate[std::size_t(rowHead)*256+c+lane_i];
                                        if(!std::isfinite(g))native::rejectCodec();
                                        out[lane_i]*=1.0f/(1.0f+std::exp(-g));
                                        if(!std::isfinite(out[lane_i]))native::rejectCodec();
                                    }
                                }
                                else
                                {
                                    const __m512 mag=_mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(acc[h]),abs_mask));
                                    if(__builtin_expect(_mm512_cmp_ps_mask(mag,flt_max,_CMP_LE_OQ)!=0xffffu,0))
                                        native::rejectCodec();
                                }
                            }
                        }
                        }
                    }
                });
                if(p_.observations)
                {
#pragma omp single
                    {
                        for(int h=0;h<HeadCount;++h)
                        {
                            const int rowHead=row*p_.query_heads+headBegin+h;
                            p_.observations[rowHead]={std::uint64_t(count)*256,std::uint64_t(count)*256,std::uint32_t(count)};
                        }
                    }
                }
                return;
            }
        }
#endif

        // Phase 2b (AVX2 / non-12/8-head): Disjoint 16-token parallel transpose into contiguous probs_t[i * HeadCount + h].
#pragma omp for schedule(static)
        for(int blk=0;blk<blocks16;++blk)
        {
            const int bi=blk*16;
            const int bend=std::min(bi+16,count);
            for(int i=bi;i<bend;++i)
            {
                float*dst=probs_t+static_cast<std::size_t>(i)*static_cast<std::size_t>(HeadCount);
                for(int h=0;h<HeadCount;++h)
                    dst[h]=shared_logits[static_cast<std::size_t>(h)*head_stride+i];
            }
        }

        // Phase 3: Parallel V-accumulation across independent coordinate strips, walking i=0..count-1
        // in exact original order so outputs are 100% bitwise identical to executeHeadGroupFixed.
        withDecoder(values_,kvHead,[&](const auto&decoder)
        {
            if constexpr(!std::remove_cvref_t<decltype(decoder)>::rotatedBasis)
            {
#if defined(__AVX512F__)
                if(isa_==ISALevel::AVX512)
                {
#pragma omp for schedule(static)
                    for(int strip=0;strip<16;++strip)
                    {
                        const int c=strip*16;
                        __m512 acc[HeadCount];
                        for(int h=0;h<HeadCount;++h)acc[h]=_mm512_setzero_ps();
                        for(int i=0;i<count;++i)
                        {
                            const auto source=decoder.row(detail::physicalRow(selected[i],origin,capacity));
                            const __m512 v=source.read16AVX512(c);
                            const float*pi=probs_t+static_cast<std::size_t>(i)*static_cast<std::size_t>(HeadCount);
#pragma GCC unroll 12
                            for(int h=0;h<HeadCount;++h)
                                acc[h]=_mm512_fmadd_ps(_mm512_set1_ps(pi[h]),v,acc[h]);
                        }
                        for(int h=0;h<HeadCount;++h)
                        {
                            const int rowHead=row*p_.query_heads+headBegin+h;
                            float*out=outputs[h]+c;
                            _mm512_storeu_ps(out,acc[h]);
                            for(int lane_i=0;lane_i<16;++lane_i)
                            {
                                if(p_.gate)
                                {
                                    const auto g=p_.gate[std::size_t(rowHead)*256+c+lane_i];
                                    if(!std::isfinite(g))native::rejectCodec();
                                    out[lane_i]*=1.0f/(1.0f+std::exp(-g));
                                }
                                if(!std::isfinite(out[lane_i]))native::rejectCodec();
                            }
                        }
                    }
                    return;
                }
#endif
#pragma omp for schedule(static)
                for(int strip=0;strip<32;++strip)
                {
                    const int c=strip*8;
                    if constexpr(HeadCount<=6)
                    {
                        native::Fragment8 acc[HeadCount];
                        for(int h=0;h<HeadCount;++h)acc[h]=native::zero8();
                        for(int i=0;i<count;++i)
                        {
                            const auto source=decoder.row(detail::physicalRow(selected[i],origin,capacity));
                            const auto v=source.read(c);
                            const float*pi=probs_t+static_cast<std::size_t>(i)*static_cast<std::size_t>(HeadCount);
                            for(int h=0;h<HeadCount;++h)
                                acc[h]=native::fma8(acc[h],native::broadcast8(pi[h]),v);
                        }
                        for(int h=0;h<HeadCount;++h)
                        {
                            const int rowHead=row*p_.query_heads+headBegin+h;
                            float*out=outputs[h]+c;
                            native::store8(out,acc[h]);
                            for(int lane_i=0;lane_i<8;++lane_i)
                            {
                                if(p_.gate)
                                {
                                    const auto g=p_.gate[std::size_t(rowHead)*256+c+lane_i];
                                    if(!std::isfinite(g))native::rejectCodec();
                                    out[lane_i]*=1.0f/(1.0f+std::exp(-g));
                                }
                                if(!std::isfinite(out[lane_i]))native::rejectCodec();
                            }
                        }
                    }
                    else
                    {
                        for(int half=0;half<HeadCount;half+=6)
                        {
                            const int chunk=std::min(6,HeadCount-half);
                            native::Fragment8 acc[6];
                            for(int h=0;h<chunk;++h)acc[h]=native::zero8();
                            for(int i=0;i<count;++i)
                            {
                                const auto source=decoder.row(detail::physicalRow(selected[i],origin,capacity));
                                const auto v=source.read(c);
                                const float*pi=probs_t+static_cast<std::size_t>(i)*static_cast<std::size_t>(HeadCount)+half;
                                for(int h=0;h<chunk;++h)
                                    acc[h]=native::fma8(acc[h],native::broadcast8(pi[h]),v);
                            }
                            for(int h=0;h<chunk;++h)
                            {
                                const int rowHead=row*p_.query_heads+headBegin+half+h;
                                float*out=outputs[half+h]+c;
                                native::store8(out,acc[h]);
                                for(int lane_i=0;lane_i<8;++lane_i)
                                {
                                    if(p_.gate)
                                    {
                                        const auto g=p_.gate[std::size_t(rowHead)*256+c+lane_i];
                                        if(!std::isfinite(g))native::rejectCodec();
                                        out[lane_i]*=1.0f/(1.0f+std::exp(-g));
                                    }
                                    if(!std::isfinite(out[lane_i]))native::rejectCodec();
                                }
                            }
                        }
                    }
                }
            }
        });

        if(p_.observations)
        {
#pragma omp single
            {
                for(int h=0;h<HeadCount;++h)
                {
                    const int rowHead=row*p_.query_heads+headBegin+h;
                    p_.observations[rowHead]={std::uint64_t(count)*256,std::uint64_t(count)*256,std::uint32_t(count)};
                }
            }
        }
    }
private:
    /** @brief Retain sealed original roots/replay only, with no new allocation/lease authority.
     * @param p Original metadata; @param replay CPU-owned immutable transaction snapshot.
     * @param isa Selected native program; @param keys Original key binding; @param values Original value binding.
     */
    Invocation(const QwenSparseAttention&p,QwenSparseReplay replay,ISALevel isa,native_bank::Binding keys,native_bank::Binding values)noexcept:
        p_(p),replay_(replay),isa_(isa),keys_(keys),values_(values){}
    /** @brief Form a checked complete original element interval, without claiming capacity.
     * @tparam T Original element type; @param pointer Original root; @param count Declared original elements.
     * @return Checked byte interval; @throws std::invalid_argument For element-byte overflow/wrapping/alignment.
     */
    template<class T>static native_bank::Range range(const T*pointer,std::size_t count)
    {
        if(count>std::numeric_limits<std::size_t>::max()/sizeof(T))throw std::invalid_argument("CPU QSA original element extent overflow");
        return native_bank::Range::bind(pointer,count*sizeof(T),alignof(T));
    }
    /** @brief Exclude each publication from all consumed original read-only banks and metadata.
     * @param p Original caller roots; @param keys Original key authority; @param values Original value authority.
     * @param write Complete proposed publication; @param exactQueryAlias Whether full same-head query reuse is admitted.
     * @throws std::invalid_argument Before any publication for conflicting roots.
     */
    static void exclude(const QwenSparseAttention&p,const native_bank::Binding&keys,const native_bank::Binding&values,native_bank::Range write,bool exactQueryAlias)
    {
        keys.exclude(write);values.exclude(write);const auto rows=std::size_t(p.row_capacity);
        if(write.overlaps(range(p.query,rows*p.query_heads*256))&&(!exactQueryAlias||p.output!=p.query))
            throw std::invalid_argument("CPU QSA publication overlaps another original query interval");
        if(write.overlaps(range(p.replay,1))||write.overlaps(range(&p,1))||write.overlaps(range(p.selected,rows*QwenSparseSelected))||
            write.overlaps(range(p.selected_count,rows))||(p.gate&&write.overlaps(range(p.gate,rows*p.query_heads*256)))||
            (p.kv.addressing==QwenSparseKVAddressing::RowParameters&&write.overlaps(range(p.kv.row_parameters,rows))))
            throw std::invalid_argument("CPU QSA publication overlaps original immutable operands or metadata");
    }
    QwenSparseAttention p_;QwenSparseReplay replay_;ISALevel isa_;native_bank::Binding keys_,values_;
};
} // namespace llaminar2::qwen4exp::cpu_sparse
