/**
 * @file ROCmMappedGroupedVerifierHCFFNBody.hip.inc
 * @brief Device implementation of the 256-thread persistent cooperative ROCm mapped-overlay
 *        Grouped Verifier (M=1..16) HC + Router + TopK + Inline Ticket + FFN megakernel.
 *
 * Uses `grouped_verifier::executeVerifierHCPrefix<-1, -1, true>` (exact 0-ULP multi-row HC
 * prefix across all 19 codebooks in 3 barriers), 1-CTA-per-row parallel exact TopK + runtime
 * route publication, inline zero-node early CPU dispatch ticket publication, and 4-wave exact
 * `fastPartition`/`fastDownRow` FFN evaluation. At `__launch_bounds__(256, 1)`, both `gfx906`
 * and `gfx1100` provide 256 VGPRs/wave for guaranteed 0B spills across all 5 codebook shards.
 */
#pragma once

#include "ROCmFastFullNativeHCFFNBody.hip.inc"
#include "ROCmMappedGroupedVerifierHCFFN.h"
#include "kernels/common/MoEOverlayActivationPacketDevice.inl"

namespace llaminar2::rocm::fast_full_hc_ffn
{
    inline constexpr unsigned kMgvMaxTasks = 256u; // M <= 16, top_k <= 16 => M * top_k <= 256
    inline constexpr unsigned kMgvMaxGroupRows = 4u;
    inline constexpr unsigned kMgvUpStageFloats = kMgvMaxGroupRows * 128u; // 512 floats = 2,048 B

    /** @brief Phase-exclusive static LDS for 256-thread mapped grouped verifier megakernel. */
    struct alignas(16) FastMappedGroupedVerifierShared
    {
        FastValidatedRuntimeBank bank;
        FastIQTablesLds iq_tables;
        unsigned local_count;
        unsigned remote_count;
        unsigned group_count;
        union
        {
            router_native::RouterSelectionShared selection;
            struct
            {
                llaminar2::moe_activation_packet_device::Q8DispatchWireScratch q8_scratch;
                std::uint32_t flag;
                std::int32_t src_row;
                std::uint32_t use_q8;
            } dispatch;
            struct
            {
                std::uint16_t local_row_slot[kMgvMaxTasks];
                int local_expert[kMgvMaxTasks];
                float local_weight[kMgvMaxTasks];
                std::uint16_t remote_row_slot[kMgvMaxTasks];
                std::uint8_t group_task[kMgvMaxTasks];
                std::uint8_t group_start[kMgvMaxTasks];
                std::uint8_t group_len[kMgvMaxTasks];
            } tasks;
        } phase;
    };
    static_assert(sizeof(FastMappedGroupedVerifierShared) <= 4096u);

    /** @brief Inline copy of one hidden row FP32 -> mapped FP32 or ExactQ8 wire (0-ULP to ROCmMappedOverlayDispatchPackBatch). */
    __device__ __forceinline__ void mgvCopyDispatchHiddenRow(
        const float *__restrict__ src_row,
        float *__restrict__ dst_row,
        std::size_t width,
        bool use_q8_wire,
        llaminar2::moe_activation_packet_device::Q8DispatchWireScratch &q8_scratch,
        std::size_t *out_wire_bytes) noexcept
    {
        namespace pkt = llaminar2::moe_activation_packet_device;
        std::size_t wire_bytes = width * sizeof(float);
        if (use_q8_wire && (width & 31u) == 0u && blockDim.x >= 96u &&
            (((reinterpret_cast<std::uintptr_t>(src_row) |
               reinterpret_cast<std::uintptr_t>(dst_row)) & 15u) == 0u))
        {
            pkt::packRowFP32ToExactQ8Wire(src_row, dst_row, width, q8_scratch);
            wire_bytes = pkt::prefillQ8DispatchWireBytes(width);
        }
        else if ((width & 3u) == 0u &&
                 (((reinterpret_cast<std::uintptr_t>(src_row) |
                    reinterpret_cast<std::uintptr_t>(dst_row)) & (sizeof(float4) - 1u)) == 0u))
        {
            const std::size_t vecs = width >> 2u;
            const auto *__restrict__ src4 = reinterpret_cast<const float4 *>(src_row);
            auto *__restrict__ dst4 = reinterpret_cast<float4 *>(dst_row);
            const std::size_t stride = blockDim.x;
            for (std::size_t v0 = threadIdx.x; v0 < vecs; v0 += 2u * stride)
            {
                const std::size_t v1 = v0 + stride;
                const float4 r0 = src4[v0];
                float4 r1{};
                if (v1 < vecs)
                    r1 = src4[v1];
                dst4[v0] = r0;
                if (v1 < vecs)
                    dst4[v1] = r1;
            }
        }
        else
        {
            for (std::size_t c = threadIdx.x; c < width; c += blockDim.x)
                dst_row[c] = src_row[c];
        }
        if (out_wire_bytes)
            *out_wire_bytes = wire_bytes;
    }

    /**
     * @brief Exact 0-ULP coalesced 64-col/wave multi-row (1..4 rows) NativeQuantised projection.
     *
     * Loads each weight block ONCE across 64 consecutive columns per wave (100% coalesced HBM2/L2)
     * and consumes it against up to 4 active rows' Q8 blocks resident in AS3 LDS, folding K-partitions
     * in exact ascending order (`p = 0..parts-1`) bit-identical to `fastFoldFourColumns` / `fastDownRow`.
     * Uses 4 explicit scalar accumulators (zero local arrays -> guaranteed PRIV=0, vspill=0).
     */
    template<std::uint8_t CB, bool MultiplyOne>
    __device__ __forceinline__ void mgvCoalescedMultiRow(
        rocm_q8_residual::NativeDecoder &decoder,
        const FastPhaseProjection &rec,
        unsigned col,
        unsigned N,
        unsigned blocks,
        unsigned cnt,
        LdsPtr<const FastQ8Block48> q8_base,
        unsigned q8_stride_blocks,
        float &out0,
        float &out1,
        float &out2,
        float &out3)
    {
        const unsigned u_blocks = waveUniform(blocks);
        const unsigned u_parts = waveUniform(rec.parts);
        const unsigned u_width = waveUniform(rec.partition_blocks);
        const unsigned u_cnt = waveUniform(cnt);
        const unsigned u_stride = waveUniform(q8_stride_blocks);
        const std::uint8_t *pay = waveUniform(rec.payload);
        const std::uint16_t *sc = waveUniform(rec.scales);
        const std::uint16_t *mn = waveUniform(rec.mins);
        const std::uint32_t *em = waveUniform(rec.emins);
        const std::uint8_t lay = waveUniform(rec.metadata_layout);

        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        unsigned in_part = 0u;
        unsigned done_parts = 0u;
#pragma unroll 1
        for (unsigned b = 0u; b < u_blocks; ++b)
        {
            const auto cur = fastPreloadBlockPtr<CB, false>(
                pay, sc, mn, em, lay, b, col, N, 0u);
            auto q8_ptr = q8_base + b;
            fastConsumeBlock<CB>(decoder, cur, q8_ptr, p0);
            if (u_cnt > 1u) { q8_ptr += u_stride; fastConsumeBlock<CB>(decoder, cur, q8_ptr, p1); }
            if (u_cnt > 2u) { q8_ptr += u_stride; fastConsumeBlock<CB>(decoder, cur, q8_ptr, p2); }
            if (u_cnt > 3u) { q8_ptr += u_stride; fastConsumeBlock<CB>(decoder, cur, q8_ptr, p3); }
            ++in_part;
            if (__builtin_expect(in_part == u_width || b + 1u == u_blocks, 1))
            {
                if constexpr (MultiplyOne)
                {
                    const float v0 = device_fp32_contract::multiply(p0, 1.0f);
                    r0 = (u_parts == 1u) ? v0 : rocm_native_quantised_accumulate_rn(r0, v0);
                    if (u_cnt > 1u) { const float v1 = device_fp32_contract::multiply(p1, 1.0f); r1 = (u_parts == 1u) ? v1 : rocm_native_quantised_accumulate_rn(r1, v1); }
                    if (u_cnt > 2u) { const float v2 = device_fp32_contract::multiply(p2, 1.0f); r2 = (u_parts == 1u) ? v2 : rocm_native_quantised_accumulate_rn(r2, v2); }
                    if (u_cnt > 3u) { const float v3 = device_fp32_contract::multiply(p3, 1.0f); r3 = (u_parts == 1u) ? v3 : rocm_native_quantised_accumulate_rn(r3, v3); }
                }
                else
                {
                    r0 = (u_parts == 1u) ? p0 : rocm_native_quantised_accumulate_rn(r0, p0);
                    if (u_cnt > 1u) r1 = (u_parts == 1u) ? p1 : rocm_native_quantised_accumulate_rn(r1, p1);
                    if (u_cnt > 2u) r2 = (u_parts == 1u) ? p2 : rocm_native_quantised_accumulate_rn(r2, p2);
                    if (u_cnt > 3u) r3 = (u_parts == 1u) ? p3 : rocm_native_quantised_accumulate_rn(r3, p3);
                }
                p0 = 0.0f; p1 = 0.0f; p2 = 0.0f; p3 = 0.0f;
                in_part = 0u;
                ++done_parts;
            }
        }
        if (__builtin_expect(done_parts < u_parts, 0))
        {
#pragma unroll 1
            while (done_parts < u_parts)
            {
                const float z = MultiplyOne ? device_fp32_contract::multiply(0.0f, 1.0f) : 0.0f;
                r0 = (u_parts == 1u) ? z : rocm_native_quantised_accumulate_rn(r0, z);
                if (u_cnt > 1u) r1 = (u_parts == 1u) ? z : rocm_native_quantised_accumulate_rn(r1, z);
                if (u_cnt > 2u) r2 = (u_parts == 1u) ? z : rocm_native_quantised_accumulate_rn(r2, z);
                if (u_cnt > 3u) r3 = (u_parts == 1u) ? z : rocm_native_quantised_accumulate_rn(r3, z);
                ++done_parts;
            }
        }
        out0 = r0; out1 = r1; out2 = r2; out3 = r3;
    }

    /**
     * @brief Exact 0-ULP 16-col/CTA (512B-coalesced/sub-warp) double-buffered SLC Q8_0 Gate+Up+SwiGLU.
     *
     * Maps 4 waves (256 threads) as 8 sub-warps of 32 lanes (`sw = wave*2 + (lane>>5)`), each owning
     * 16 contiguous output columns (`c16 = (lane>>1)&15`) x 2 16B halves (`hp = lane&1`) = 512 contiguous
     * bytes per K-block via SLC raw buffer loads with double-buffered prefetch and 1-cycle GFX906 DPP
     * xor-1 reduction. Stores per-partition partials in `part_lds[cnt * 16 * 16]` and folds ascending
     * `p = 0..parts-1` for 0-ULP bit-identity with `fastPartition<19>` + `fastFoldFourColumns`.
     */
    __device__ __forceinline__ void mgvQ8GateUpTile16(
        const FastPhaseProjection &g_rec,
        const FastPhaseProjection &u_rec,
        unsigned col_tile,
        unsigned N,
        unsigned blocks_h,
        unsigned cnt,
        LdsPtr<const FastQ8Block48> q8_lds,
        LdsPtr<float> part_lds,
        float *__restrict__ out_base,
        unsigned t0,
        unsigned t1,
        unsigned t2,
        unsigned t3,
        unsigned tid,
        unsigned wave,
        unsigned lane)
    {
        const unsigned sw = (wave << 1) | (lane >> 5);
        const unsigned c16 = (lane >> 1) & 15u;
        const unsigned hp = lane & 1u;
        const unsigned col = col_tile + c16;
        const unsigned u_cnt = waveUniform(cnt);
        const unsigned u_blocks = waveUniform(blocks_h);
        const unsigned u_N = waveUniform(N);
        const unsigned out_r = tid >> 4;
        const unsigned out_c = tid & 15u;
        float g_folded = 0.0f;

#pragma unroll 1
        for (unsigned role = 0u; role < 2u; ++role)
        {
            const FastPhaseProjection &rec = (role == 0u) ? g_rec : u_rec;
            const bool rdy = waveUniform(rec.ready);
            const unsigned u_parts = waveUniform(rec.parts);
            const unsigned u_width = waveUniform(rec.partition_blocks);
            const std::uint8_t *pay = waveUniform(rec.payload);
            const std::uint16_t *sc = waveUniform(rec.scales);
            const auto pay_view = full_hc_native::makeSlcBufferView(pay);

#pragma unroll 1
            for (unsigned p = sw; p < u_parts; p += 8u)
            {
                const unsigned bf = p * u_width;
                const unsigned bl = (bf < u_blocks) ? min(u_blocks, bf + u_width) : bf;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                if (rdy && col < u_N && bf < bl)
                {
                    std::uint32_t elem = bf * u_N + col;
                    int4 w_cur = full_hc_native::slcBufLoadInt4(pay_view, elem * 32u + hp * 16u);
                    std::uint16_t s_cur = (hp == 0u) ? globalWeight<std::uint16_t>(sc + elem) : 0u;
#pragma unroll 1
                    for (unsigned b = bf; b < bl; ++b)
                    {
                        int4 w_nxt{};
                        std::uint16_t s_nxt = 0u;
                        if (b + 1u < bl)
                        {
                            const std::uint32_t next_elem = elem + u_N;
                            w_nxt = full_hc_native::slcBufLoadInt4(pay_view, next_elem * 32u + hp * 16u);
                            if (hp == 0u)
                                s_nxt = globalWeight<std::uint16_t>(sc + next_elem);
                            elem = next_elem;
                        }
                        const float ws = (hp == 0u) ? __half2float(__ushort_as_half(s_cur)) : 0.0f;
                        auto consumeRow = [&](unsigned r_idx, float &acc_r) {
                            const auto *qb = q8_lds + r_idx * u_blocks + b;
                            const int4 aq = ldsLoadInt4(reinterpret_cast<LdsPtr<const RawInt4>>(qb->codes), hp);
                            int d = 0;
                            d = rocm_integer_contract::signedDot4(aq.x, w_cur.x, d);
                            d = rocm_integer_contract::signedDot4(aq.y, w_cur.y, d);
                            d = rocm_integer_contract::signedDot4(aq.z, w_cur.z, d);
                            d = rocm_integer_contract::signedDot4(aq.w, w_cur.w, d);
                            const int full = full_hc_native::prefixPairSumXor1(d);
                            if (hp == 0u)
                            {
                                const float contrib = device_native_quantised_contract::singleScaleBlock(full, ws, qb->scale);
                                acc_r = rocm_native_quantised_accumulate_rn(acc_r, contrib);
                            }
                        };
                        consumeRow(0u, a0);
                        if (u_cnt > 1u) consumeRow(1u, a1);
                        if (u_cnt > 2u) consumeRow(2u, a2);
                        if (u_cnt > 3u) consumeRow(3u, a3);
                        w_cur = w_nxt;
                        s_cur = s_nxt;
                    }
                }
                if (hp == 0u)
                {
                    part_lds[(0u * 16u + p) * 16u + c16] = a0;
                    if (u_cnt > 1u) part_lds[(1u * 16u + p) * 16u + c16] = a1;
                    if (u_cnt > 2u) part_lds[(2u * 16u + p) * 16u + c16] = a2;
                    if (u_cnt > 3u) part_lds[(3u * 16u + p) * 16u + c16] = a3;
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (out_r < u_cnt && (col_tile + out_c) < u_N)
            {
                float folded = (u_parts == 1u) ? part_lds[(out_r * 16u) * 16u + out_c] : 0.0f;
                if (u_parts > 1u)
                {
#pragma unroll 1
                    for (unsigned p = 0u; p < u_parts; ++p)
                        folded = rocm_native_quantised_accumulate_rn(folded, part_lds[(out_r * 16u + p) * 16u + out_c]);
                }
                if (role == 0u)
                {
                    g_folded = folded;
                }
                else
                {
                    const unsigned task_id = (out_r == 0u) ? t0 : ((out_r == 1u) ? t1 : ((out_r == 2u) ? t2 : t3));
                    asGlobal(out_base)[std::size_t(task_id) * u_N + col_tile + out_c] =
                        decode_equivalent::swigluValue(g_folded, folded);
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }
    }

    /**
     * @brief Exact 0-ULP 128-col/CTA (1024B-coalesced/wave) double-buffered SLC Q8_0 multi-row Down.
     *
     * Each wave64 owns 32 contiguous output columns (`lane >> 1`) x 2 16B halves (`lane & 1`) = 1,024
     * contiguous bytes per K-block via SLC raw buffer loads with double-buffered prefetch and 1-cycle
     * DPP xor-1 combine. Bitwise identical to `mgvCoalescedMultiRow<19, true>`.
     */
    __device__ __forceinline__ void mgvQ8DownMultiRow128(
        const FastPhaseProjection &rec,
        unsigned col,
        unsigned hp,
        unsigned N,
        unsigned blocks,
        unsigned cnt,
        LdsPtr<const FastQ8Block48> q8_base,
        unsigned q8_stride_blocks,
        float &out0,
        float &out1,
        float &out2,
        float &out3)
    {
        const unsigned u_blocks = waveUniform(blocks);
        const unsigned u_parts = waveUniform(rec.parts);
        const unsigned u_width = waveUniform(rec.partition_blocks);
        const unsigned u_cnt = waveUniform(cnt);
        const unsigned u_stride = waveUniform(q8_stride_blocks);
        const unsigned u_N = waveUniform(N);
        const std::uint8_t *pay = waveUniform(rec.payload);
        const std::uint16_t *sc = waveUniform(rec.scales);
        const auto pay_view = full_hc_native::makeSlcBufferView(pay);

        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        unsigned in_part = 0u;
        unsigned done_parts = 0u;
        if (u_blocks > 0u)
        {
            std::uint32_t elem = col;
            int4 w_cur = full_hc_native::slcBufLoadInt4(pay_view, elem * 32u + hp * 16u);
            std::uint16_t s_cur = (hp == 0u) ? globalWeight<std::uint16_t>(sc + elem) : 0u;
#pragma unroll 1
            for (unsigned b = 0u; b < u_blocks; ++b)
            {
                int4 w_nxt{};
                std::uint16_t s_nxt = 0u;
                if (b + 1u < u_blocks)
                {
                    const std::uint32_t next_elem = elem + u_N;
                    w_nxt = full_hc_native::slcBufLoadInt4(pay_view, next_elem * 32u + hp * 16u);
                    if (hp == 0u)
                        s_nxt = globalWeight<std::uint16_t>(sc + next_elem);
                    elem = next_elem;
                }
                const float ws = (hp == 0u) ? __half2float(__ushort_as_half(s_cur)) : 0.0f;
                auto consumeRow = [&](unsigned r_idx, float &acc_r) {
                    const auto *qb = q8_base + r_idx * u_stride + b;
                    const int4 aq = ldsLoadInt4(reinterpret_cast<LdsPtr<const RawInt4>>(qb->codes), hp);
                    int d = 0;
                    d = rocm_integer_contract::signedDot4(aq.x, w_cur.x, d);
                    d = rocm_integer_contract::signedDot4(aq.y, w_cur.y, d);
                    d = rocm_integer_contract::signedDot4(aq.z, w_cur.z, d);
                    d = rocm_integer_contract::signedDot4(aq.w, w_cur.w, d);
                    const int full = full_hc_native::prefixPairSumXor1(d);
                    if (hp == 0u)
                    {
                        const float contrib = device_native_quantised_contract::singleScaleBlock(full, ws, qb->scale);
                        acc_r = rocm_native_quantised_accumulate_rn(acc_r, contrib);
                    }
                };
                consumeRow(0u, p0);
                if (u_cnt > 1u) consumeRow(1u, p1);
                if (u_cnt > 2u) consumeRow(2u, p2);
                if (u_cnt > 3u) consumeRow(3u, p3);
                w_cur = w_nxt;
                s_cur = s_nxt;
                ++in_part;
                if (__builtin_expect(in_part == u_width || b + 1u == u_blocks, 1))
                {
                    if (hp == 0u)
                    {
                        const float v0 = device_fp32_contract::multiply(p0, 1.0f);
                        r0 = (u_parts == 1u) ? v0 : rocm_native_quantised_accumulate_rn(r0, v0);
                        if (u_cnt > 1u) { const float v1 = device_fp32_contract::multiply(p1, 1.0f); r1 = (u_parts == 1u) ? v1 : rocm_native_quantised_accumulate_rn(r1, v1); }
                        if (u_cnt > 2u) { const float v2 = device_fp32_contract::multiply(p2, 1.0f); r2 = (u_parts == 1u) ? v2 : rocm_native_quantised_accumulate_rn(r2, v2); }
                        if (u_cnt > 3u) { const float v3 = device_fp32_contract::multiply(p3, 1.0f); r3 = (u_parts == 1u) ? v3 : rocm_native_quantised_accumulate_rn(r3, v3); }
                    }
                    p0 = 0.0f; p1 = 0.0f; p2 = 0.0f; p3 = 0.0f;
                    in_part = 0u;
                    ++done_parts;
                }
            }
        }
        if (__builtin_expect(hp == 0u && done_parts < u_parts, 0))
        {
#pragma unroll 1
            while (done_parts < u_parts)
            {
                const float z = device_fp32_contract::multiply(0.0f, 1.0f);
                r0 = (u_parts == 1u) ? z : rocm_native_quantised_accumulate_rn(r0, z);
                if (u_cnt > 1u) r1 = (u_parts == 1u) ? z : rocm_native_quantised_accumulate_rn(r1, z);
                if (u_cnt > 2u) r2 = (u_parts == 1u) ? z : rocm_native_quantised_accumulate_rn(r2, z);
                if (u_cnt > 3u) r3 = (u_parts == 1u) ? z : rocm_native_quantised_accumulate_rn(r3, z);
                ++done_parts;
            }
        }
        out0 = r0; out1 = r1; out2 = r2; out3 = r3;
    }

    /** @brief Exact 8-partition FP32 router dot matching canonical K_PART=8 reduction order. */
    __device__ __forceinline__ float mgvRouterFP32_128(
        const float *hidden_row,
        const float *weight_row,
        unsigned hidden,
        unsigned lane)
    {
        const unsigned u_h = waveUniform(hidden);
        const unsigned part_cols = (u_h + 7u) >> 3u;
        float acc = 0.0f;
        if (lane < 8u)
        {
            const unsigned k0 = lane * part_cols;
            const unsigned k1 = min(k0 + part_cols, u_h);
            for (unsigned i = k0; i < k1; ++i)
                acc = fmaf(globalWeight<float>(hidden_row + i), globalWeight<float>(weight_row + i), acc);
        }
        return router_native::router_fp16_reduce_kparts8(acc);
    }

    /** @brief Exact 8-partition BF16 router dot matching canonical K_PART=8 reduction order. */
    __device__ __forceinline__ float mgvRouterBF16_128(
        const float *hidden_row,
        const std::uint16_t *weight_row,
        unsigned hidden,
        unsigned lane)
    {
        const unsigned u_h = waveUniform(hidden);
        const unsigned part_cols = (u_h + 7u) >> 3u;
        float acc = 0.0f;
        if (lane < 8u)
        {
            const unsigned k0 = lane * part_cols;
            const unsigned k1 = min(k0 + part_cols, u_h);
            for (unsigned i = k0; i < k1; ++i)
            {
                const std::uint32_t bits = static_cast<std::uint32_t>(globalWeight<std::uint16_t>(weight_row + i)) << 16u;
                const float w = __builtin_bit_cast(float, bits);
                acc = fmaf(globalWeight<float>(hidden_row + i), w, acc);
            }
        }
        return router_native::router_fp16_reduce_kparts8(acc);
    }

    /** @brief Load one row's pre-quantized Q8 blocks (`mixed_q8` + `mixed_meta`) into 48B bank-free AS3 LDS. */
    __device__ __forceinline__ void mgvLoadMixedQ8RowToLds(
        const std::int8_t *mixed_q8,
        const float2 *mixed_meta,
        unsigned row,
        unsigned H,
        unsigned tid,
        LdsPtr<FastQ8Block48> q8_lds)
    {
        const unsigned blocks = H >> 5;
        const std::size_t q8_base = std::size_t(row) * H;
        const std::size_t meta_base = std::size_t(row) * blocks;
        const auto *src4 = reinterpret_cast<const int4 *>(mixed_q8 + q8_base);
#pragma unroll 1
        for (unsigned b = tid; b < blocks; b += 256u)
        {
            const int4 lo = globalWeight<int4>(src4 + b * 2u);
            const int4 hi = globalWeight<int4>(src4 + b * 2u + 1u);
            const float2 meta = globalWeight<float2>(mixed_meta + meta_base + b);
            auto dst_i4 = reinterpret_cast<LdsPtr<RawInt4>>(&q8_lds[b].codes[0]);
            ldsStoreInt4(dst_i4, 0u, lo);
            ldsStoreInt4(dst_i4, 1u, hi);
            q8_lds[b].scale = meta.x;
            q8_lds[b].sum = static_cast<std::int32_t>(meta.y);
        }
    }

    /** @brief Publish one grouped verifier route slot (row r, slot s) to runtime & public tensors. */
    __device__ __forceinline__ void mgvPublishGroupedRouteSlot(
        LdsPtr<const FastValidatedRuntimeBank> bank,
        unsigned row,
        unsigned row_capacity,
        int slot,
        unsigned routes,
        LdsPtr<const int> selected_ids,
        LdsPtr<const float> selected_weights,
        unsigned num_experts,
        float *legacy_indices,
        float *legacy_weights,
        bool observe_histogram,
        bool intermediate_shard_runtime)
    {
        auto *runtime = asGlobal(bank->runtime);
        const int expert_id = selected_ids[slot];
        const float weight = selected_weights[slot];
        bool local_compute = false;
        int participant = -1;
        if (expert_id != -1)
        {
            if (__builtin_expect(expert_id < 0 || static_cast<unsigned>(expert_id) >= num_experts, 0))
                __builtin_trap();
            if (intermediate_shard_runtime)
            {
                if (globalWeight<std::uint8_t>(bank->local_compute_mask + expert_id) != 0u)
                {
                    local_compute = true;
                    participant = bank->participant_id;
                }
            }
            else
            {
                participant = asGlobal(bank->experts)[expert_id].owner_participant;
                local_compute =
                    (participant == bank->participant_id) &&
                    (globalWeight<std::uint8_t>(bank->local_compute_mask + expert_id) != 0u);
            }
        }
        const std::size_t linear = std::size_t(row) * routes + static_cast<std::size_t>(slot);
        if (runtime->route_expert_ids)
            asGlobal(runtime->route_expert_ids)[linear] = local_compute ? expert_id : -1;
        if (runtime->route_weights)
            asGlobal(runtime->route_weights)[linear] = local_compute ? weight : 0.0f;
        if (runtime->route_participant_ids)
            asGlobal(runtime->route_participant_ids)[linear] = participant;
        if (linear < static_cast<std::size_t>(runtime->deferred_verifier_route_capacity))
        {
            if (runtime->deferred_verifier_route_expert_ids)
                asGlobal(runtime->deferred_verifier_route_expert_ids)[linear] = expert_id;
            if (runtime->deferred_verifier_route_participant_ids)
                asGlobal(runtime->deferred_verifier_route_participant_ids)[linear] = participant;
        }
        if (row == 0u && row_capacity == 1u)
        {
            asGlobal(runtime->topk_expert_ids)[slot] = local_compute ? expert_id : -1;
            asGlobal(runtime->topk_weights)[slot] = local_compute ? weight : 0.0f;
        }
        if (legacy_indices && legacy_weights)
        {
            asGlobal(legacy_indices)[linear] = static_cast<float>(expert_id);
            asGlobal(legacy_weights)[linear] = weight;
        }
        if (observe_histogram && expert_id >= 0)
        {
            std::uint64_t *hist_sel = bank->hist_selected;
            if (hist_sel)
            {
                __hip_atomic_fetch_add(
                    asGlobal(reinterpret_cast<unsigned long long *>(hist_sel + expert_id)),
                    1ULL, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
            if (local_compute)
            {
                std::uint64_t *hist_loc = bank->hist_local;
                if (hist_loc)
                {
                    __hip_atomic_fetch_add(
                        asGlobal(reinterpret_cast<unsigned long long *>(hist_loc + expert_id)),
                        1ULL, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
        }
    }

    /** @brief Acquire and validate execution bank for either IntermediateShard or CompleteExpert runtime. */
    __device__ __forceinline__ void mgvAcquireRuntimeBank(
        LdsPtr<FastValidatedRuntimeBank> dst,
        DeviceMoELayerRuntimeView *rt,
        unsigned experts,
        unsigned routes,
        bool observe,
        bool intermediate_shard_runtime,
        const DeviceMoEIntermediateShardBinding &original,
        unsigned lane)
    {
        if (intermediate_shard_runtime)
        {
            fastAcquireValidatedBank(dst, rt, experts, routes, observe, original, lane);
            return;
        }
        auto *u_rt = waveUniform(rt);
        if (!u_rt) __builtin_trap();
        const std::uint32_t bank_idx = waveUniform(router_native::runtime_require_decode_execution_bank(
            reinterpret_cast<const DeviceMoELayerRuntimeView *>(u_rt)));
        const DeviceMoEPlacementBankView *banks = waveUniform(router_native::runtime_placement_banks(
            reinterpret_cast<const DeviceMoELayerRuntimeView *>(u_rt)));
        if (!banks) __builtin_trap();
        const auto *bank_g = asGlobal(banks + bank_idx);
        const std::uint32_t bank_experts = waveUniform(bank_g->expert_count);
        if (bank_experts != experts) __builtin_trap();

        std::uint64_t *h_sel = nullptr;
        std::uint64_t *h_loc = nullptr;
        if (observe)
        {
            h_sel = u_rt->decode_histogram;
            h_loc = u_rt->decode_local_histogram;
            auto *hist_banks = waveUniform(asGlobal(u_rt)->runtime_histogram_banks);
            const std::uint32_t *hist_active = waveUniform(asGlobal(u_rt)->runtime_histogram_active_bank);
            if (hist_banks || hist_active)
            {
                if (__builtin_expect(!hist_banks || !hist_active, 0)) __builtin_trap();
                const std::uint32_t state = waveUniform(*asGlobal(hist_active));
                if (!llaminar2::moe_runtime_abi::validHistogramWriterState(state)) __builtin_trap();
                if ((state & llaminar2::moe_runtime_abi::kHistogramWriterQuarantineBit) != 0u)
                {
                    h_sel = nullptr;
                    h_loc = nullptr;
                }
                else
                {
                    auto &writer = asGlobal(hist_banks)[state & llaminar2::moe_runtime_abi::kHistogramWriterBankMask];
                    h_sel = waveUniform(writer.selected[0]);
                    h_loc = waveUniform(writer.local[0]);
                }
            }
        }
        const std::uint32_t participant_id = waveUniform(asGlobal(u_rt)->participant_id);
        if (lane == 0u)
        {
            dst->runtime = u_rt;
            dst->experts = banks[bank_idx].experts;
            dst->local_compute_mask = banks[bank_idx].local_compute_mask;
            dst->hist_selected = h_sel;
            dst->hist_local = h_loc;
            dst->expert_count = bank_experts;
            dst->participant_id = static_cast<int>(participant_id);
        }
    }

    /** @brief Load Gate+Up descriptors validating IntermediateShard OR CompleteExpert projection set. */
    template <std::uint8_t GateCB, bool AllowExpanded, std::uint8_t UpCB = GateCB>
    __device__ __forceinline__ FastGateUpDescPair mgvMakeGateUpDescPair(
        const DeviceMoEExpertDescriptorView *experts_table,
        const std::uint8_t *local_mask,
        unsigned expert,
        unsigned policy_parts,
        std::uint32_t execution_mask,
        unsigned reduction,
        bool intermediate_shard_runtime)
    {
        if (waveUniform(intermediate_shard_runtime))
        {
            return makeFastGateUpDescPair<GateCB, AllowExpanded, UpCB>(
                experts_table, local_mask, expert, policy_parts, execution_mask, reduction);
        }
        FastGateUpDescPair out{};
        out.gate.parts = 1u;
        out.gate.partition_blocks = reduction >> 5;
        out.up.parts = 1u;
        out.up.partition_blocks = reduction >> 5;
        const unsigned u_exp = waveUniform(expert);
        const auto *row = waveUniform(experts_table) + u_exp;
        const std::uint8_t is_local = waveUniform(globalWeight<std::uint8_t>(waveUniform(local_mask) + u_exp));
        if (is_local == 0u) return out;
        const unsigned proj_set = waveUniform(static_cast<unsigned>(asGlobal(row)->projection_set));
        if (__builtin_expect(proj_set != static_cast<unsigned>(DeviceMoEProjectionSet::CompleteExpert), 0))
            __builtin_trap();
        const unsigned wt_fmt = waveUniform(static_cast<unsigned>(asGlobal(row)->weight_format));
        if (__builtin_expect(wt_fmt != static_cast<unsigned>(DeviceMoEWeightFormat::NativeQuantised), 0))
            return out;
        out.local_native = true;
        out.gate = makeFastProjectionDesc(&row->gate, policy_parts, execution_mask, reduction);
        out.up = makeFastProjectionDesc(&row->up, policy_parts, execution_mask, reduction);
        return out;
    }

    /**
     * @brief Single-kernel 256-thread persistent cooperative ROCm mapped Grouped Verifier (M=1..16) HC+FFN megakernel.
     */
    template <std::uint8_t GateCB, std::uint8_t DownCB, std::uint8_t SharedCB, bool AllowExpanded = false,
              std::uint8_t SharedDownCB = SharedCB, std::uint8_t UpCB = GateCB>
#if defined(__gfx906__)
    __global__ __launch_bounds__(256,
        ((GateCB == 19u || GateCB == 5u || GateCB == 7u || GateCB == 8u) &&
         (DownCB == 19u || DownCB == 5u || DownCB == 7u || DownCB == 8u) &&
         (SharedCB == 19u) && !AllowExpanded) ? 2 : 1)
    void fastMappedGroupedVerifierHCFFNKernel(
#else
    __global__ __launch_bounds__(256, 1) void fastMappedGroupedVerifierHCFFNKernel(
#endif
        MappedGroupedVerifierHCFFNArgs inv)
    {
        __shared__ FastMappedGroupedVerifierShared shared;
        extern __shared__ __align__(16) unsigned char dynamic_storage[];

        const unsigned tid = threadIdx.x;
        const unsigned bid = blockIdx.x;
        const unsigned gdim = gridDim.x;
        const unsigned wave = waveUniform(tid >> 6);
        const unsigned lane = lane64();

        const unsigned cap = waveUniform(static_cast<unsigned>(inv.row_capacity));
        const unsigned H = waveUniform(static_cast<unsigned>(inv.hc.hidden));
        const unsigned R = waveUniform(static_cast<unsigned>(inv.hc.low_rank));
        const unsigned E = waveUniform(static_cast<unsigned>(inv.experts));
        const unsigned K = waveUniform(static_cast<unsigned>(inv.top_k));
        const unsigned F = waveUniform(static_cast<unsigned>(inv.routed_columns));
        const unsigned S = waveUniform(static_cast<unsigned>(inv.shared_columns));
        const unsigned live = waveUniform(static_cast<unsigned>(
            grouped_verifier::readLiveRows(inv.live_rows, static_cast<int>(cap))));

        std::size_t hc_tail = 0u;
        const grouped_verifier::VerifierHCScratch hc_sc = grouped_verifier::bindHCScratch(
            inv.scratch, static_cast<int>(cap), static_cast<int>(H), static_cast<int>(R), hc_tail);
        unsigned barrier_phase = 0u;

        // Scratch sub-banks after HC prefix scratch.
        auto *tail_base = static_cast<std::uint8_t *>(inv.scratch) + hc_tail;
        const std::size_t router_bytes = grouped_verifier::align64(std::size_t(cap) * E * sizeof(float));
        const std::size_t routed_gp_bytes = grouped_verifier::align64(std::size_t(cap) * K * F * sizeof(float));
        auto *router_logits_buf = reinterpret_cast<float *>(tail_base);
        auto *routed_gate_partials = reinterpret_cast<float *>(tail_base + router_bytes);
        auto *shared_gate_partials = reinterpret_cast<float *>(tail_base + router_bytes + routed_gp_bytes);

        if (tid == 0u)
        {
            shared.iq_tables.iq3s = inv.iq_tables.iq3s;
            shared.iq_tables.iq3xxs = inv.iq_tables.iq3xxs;
            shared.iq_tables.iq2s = inv.iq_tables.iq2s;
            shared.iq_tables.iq2xs = inv.iq_tables.iq2xs;
            shared.iq_tables.iq2xxs = inv.iq_tables.iq2xxs;
            shared.iq_tables.iq1s = inv.iq_tables.iq1s;
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

        // =====================================================================
        // Phase 0: Empty live batch (`live == 0`): zero outputs, write sentinels, wake CPU ticket!
        // =====================================================================
        if (__builtin_expect(live == 0u, 0))
        {
            const std::size_t total_rc = std::size_t(cap) * K * H;
            for (std::size_t idx = std::size_t(bid) * 256u + tid; idx < total_rc; idx += std::size_t(gdim) * 256u)
                asGlobal(inv.route_contributions)[idx] = 0.0f;
            const std::size_t total_sh = std::size_t(cap) * H;
            for (std::size_t idx = std::size_t(bid) * 256u + tid; idx < total_sh; idx += std::size_t(gdim) * 256u)
                asGlobal(inv.shared_output)[idx] = 0.0f;

            if (bid == 0u)
            {
                if (wave == 0u)
                {
                    auto *rt = reinterpret_cast<DeviceMoELayerRuntimeView *>(waveUniform(inv.runtime));
                    mgvAcquireRuntimeBank(
                        asLds<FastValidatedRuntimeBank>(&shared.bank), rt,
                        E, K, false, inv.intermediate_shard_runtime, inv.original, lane);
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                auto *rt = asGlobal(shared.bank.runtime);
                const unsigned total_slots = cap * K;
                for (unsigned idx = tid; idx < total_slots; idx += 256u)
                {
                    if (rt->route_expert_ids) asGlobal(rt->route_expert_ids)[idx] = -1;
                    if (rt->route_weights) asGlobal(rt->route_weights)[idx] = 0.0f;
                    if (rt->route_participant_ids) asGlobal(rt->route_participant_ids)[idx] = -1;
                    if (idx < rt->deferred_verifier_route_capacity)
                    {
                        if (rt->deferred_verifier_route_expert_ids)
                            asGlobal(rt->deferred_verifier_route_expert_ids)[idx] = -1;
                        if (rt->deferred_verifier_route_participant_ids)
                            asGlobal(rt->deferred_verifier_route_participant_ids)[idx] = -1;
                    }
                    if (inv.router_indices && inv.router_weights_output)
                    {
                        asGlobal(inv.router_indices)[idx] = -1.0f;
                        asGlobal(inv.router_weights_output)[idx] = 0.0f;
                    }
                }
                if (cap == 1u && tid < K)
                {
                    asGlobal(rt->topk_expert_ids)[tid] = -1;
                    asGlobal(rt->topk_weights)[tid] = 0.0f;
                }
            }
            grouped_verifier::gridBarrier(hc_sc.bar, gdim, barrier_phase);
            if (inv.ticket_publish.valid())
            {
                mapped_overlay_device::cooperativePublishMappedDispatchTicket(
                    inv.ticket_publish, 0,
                    [&]() { grouped_verifier::gridBarrier(hc_sc.bar, gdim, barrier_phase); });
            }
            if (inv.dispatch_batch_lanes != nullptr && inv.dispatch_batch_lane_count > 0u)
            {
                namespace pkt = llaminar2::moe_activation_packet_device;
                const auto *lanes = inv.dispatch_batch_lanes;
                const std::uint32_t lane_count = inv.dispatch_batch_lane_count;
                for (std::uint32_t lane_idx = bid; lane_idx < lane_count; lane_idx += gdim)
                {
                    const auto &dl = lanes[lane_idx];
                    if (tid == 0u)
                    {
                        if (dl.wait_stage0_admission)
                            pkt::waitSystemAcquire64(dl.stage0_admission_wait);
                        pkt::packDispatchMetadata(dl.pack);
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
                __threadfence_system();
                grouped_verifier::gridBarrier(hc_sc.bar, gdim, barrier_phase);
                if (bid == 0u)
                {
                    __threadfence_system();
                    for (std::uint32_t lane_idx = tid; lane_idx < lane_count; lane_idx += 256u)
                        pkt::storeSystemRelease64(lanes[lane_idx].publish);
                }
            }
            return;
        }

        rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);

        // =====================================================================
        // Phase 1: Multi-row 0-ULP HC Prefix (specialized Q8_0 / IQ4_NL fast path; all-19 in compat)
        // =====================================================================
        if constexpr (GateCB == kFastDynamicCodebook || DownCB == kFastDynamicCodebook ||
                      SharedCB == kFastDynamicCodebook || SharedDownCB == kFastDynamicCodebook)
        {
            grouped_verifier::executeVerifierHCPrefix<-1, -1, true>(
                inv.hc, hc_sc, static_cast<int>(live), decoder,
                reinterpret_cast<float *>(dynamic_storage), barrier_phase);
        }
        else if constexpr (GateCB == 4u || DownCB == 4u || SharedCB == 4u)
        {
            if (waveUniform(inv.hc.hc_down.quantised.codebook_id) == 4u &&
                waveUniform(inv.hc.hc_up.quantised.codebook_id) == 4u)
            {
                grouped_verifier::executeVerifierHCPrefix<4, 4, true>(
                    inv.hc, hc_sc, static_cast<int>(live), decoder,
                    reinterpret_cast<float *>(dynamic_storage), barrier_phase);
            }
            else
            {
                grouped_verifier::executeVerifierHCPrefix<19, 19, true>(
                    inv.hc, hc_sc, static_cast<int>(live), decoder,
                    reinterpret_cast<float *>(dynamic_storage), barrier_phase);
            }
        }
        else if constexpr (GateCB == 7u && DownCB == 7u && SharedCB == 7u)
        {
            if (waveUniform(inv.hc.hc_down.quantised.codebook_id) == 7u &&
                waveUniform(inv.hc.hc_up.quantised.codebook_id) == 7u)
            {
                grouped_verifier::executeVerifierHCPrefix<7, 7, true>(
                    inv.hc, hc_sc, static_cast<int>(live), decoder,
                    reinterpret_cast<float *>(dynamic_storage), barrier_phase);
            }
            else
            {
                grouped_verifier::executeVerifierHCPrefix<19, 19, true>(
                    inv.hc, hc_sc, static_cast<int>(live), decoder,
                    reinterpret_cast<float *>(dynamic_storage), barrier_phase);
            }
        }
        else
        {
            grouped_verifier::executeVerifierHCPrefix<19, 19, true>(
                inv.hc, hc_sc, static_cast<int>(live), decoder,
                reinterpret_cast<float *>(dynamic_storage), barrier_phase);
        }

        // =====================================================================
        // Phase 2: Multi-row Exact K_PART=8 Router across all live * E pairs (4 waves/CTA)
        // =====================================================================
        {
            const auto rwt = waveUniform(inv.router_weight_type);
            if (__builtin_expect(rwt == MappedGroupedRouterWeightType::FP16, 1))
            {
                const unsigned pair_count = H >> 1;
                auto h2_lds = asLds<std::uint32_t>(dynamic_storage);
                const std::uint32_t *mixed_h2_all = hc_sc.mixedHalf2();
                const auto *w_all = reinterpret_cast<const __half2 *>(waveUniform(inv.router_weights));
                const unsigned total_tasks = live * E;
                int cached_row = -1;
#pragma unroll 1
                for (unsigned row = 0u; row < live; ++row)
                {
                    const auto router_rows = NativeLayoutDownGeometry::rows(E, bid, gdim);
                    const unsigned nl = waveUniform(router_rows.end - router_rows.begin);
                    if (nl > 0u)
                    {
                        if (cached_row != static_cast<int>(row))
                        {
                            const std::uint32_t *src_h2 = mixed_h2_all + std::size_t(row) * pair_count;
                            for (unsigned p = tid; p < pair_count; p += 256u)
                                h2_lds[p] = globalWeight<std::uint32_t>(src_h2 + p);
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                            cached_row = static_cast<int>(row);
                        }
                        float *row_logits = router_logits_buf + std::size_t(row) * E;
#pragma unroll 1
                        for (unsigned task = wave; task < nl; task += 4u)
                        {
                            const unsigned expert = router_rows.begin + task;
                            const float val = fastRouter128(
                                h2_lds, w_all + std::size_t(expert) * pair_count, pair_count, lane);
                            if (lane == 0u) asGlobal(row_logits)[expert] = val;
                        }
                        if (row + 1u < live) workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                }
                (void)total_tasks;
            }
            else if (rwt == MappedGroupedRouterWeightType::FP32)
            {
                const auto *w_all = reinterpret_cast<const float *>(waveUniform(inv.router_weights));
                const unsigned part_q4 = H >> 5;
                const std::size_t h_lds_bytes = std::size_t(H) * sizeof(float);
                const std::size_t w_lds_bytes = 4u * 72u * sizeof(float4);
                const bool can_fast_fp32 =
                    ((H & 31u) == 0u) && (part_q4 > 0u) &&
                    ((reinterpret_cast<std::uintptr_t>(w_all) & 15u) == 0u) &&
                    ((reinterpret_cast<std::uintptr_t>(inv.hc.mixed_out) & 15u) == 0u) &&
                    (waveUniform(inv.dynamic_lds_bytes) >= h_lds_bytes + w_lds_bytes);
                if (__builtin_expect(can_fast_fp32, 1))
                {
                    auto h_lds4 = asLds<RawFloat4>(dynamic_storage);
                    auto h_lds4_ro = asLds<const RawFloat4>(dynamic_storage);
                    auto my_w = asLds<RawFloat4>(dynamic_storage + h_lds_bytes) + wave * 72u;
                    auto my_w_ro = asLds<const RawFloat4>(dynamic_storage + h_lds_bytes) + wave * 72u;
                    const auto router_rows = NativeLayoutDownGeometry::rows(E, bid, gdim);
                    const unsigned nl = waveUniform(router_rows.end - router_rows.begin);
                    const unsigned wp = lane >> 3;
                    const unsigned wc = lane & 7u;
                    const unsigned w_wr = wp * 9u + wc;
                    const unsigned w_rd = lane * 9u;
                    const unsigned hb_i = lane * part_q4;
                    const unsigned h_q4 = H >> 2;
                    if (nl > 0u)
                    {
#pragma unroll 1
                        for (unsigned row = 0u; row < live; ++row)
                        {
                            const float4 *src_h4 = reinterpret_cast<const float4 *>(inv.hc.mixed_out + std::size_t(row) * H);
                            for (unsigned q = tid; q < h_q4; q += 256u)
                                ldsStoreFloat4(h_lds4, q, globalWeight<float4>(src_h4 + q));
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                            float *row_logits = router_logits_buf + std::size_t(row) * E;
#pragma unroll 1
                            for (unsigned task = wave; task < nl; task += 4u)
                            {
                                const unsigned expert = router_rows.begin + task;
                                const float4 *w4 = reinterpret_cast<const float4 *>(w_all + std::size_t(expert) * H);
                                float acc = 0.0f;
#pragma unroll 1
                                for (unsigned j0 = 0u; j0 < part_q4; j0 += 8u)
                                {
                                    const unsigned rem = min(8u, part_q4 - j0);
                                    float4 wv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                    if (wc < rem)
                                        wv = globalWeight<float4>(w4 + wp * part_q4 + j0 + wc);
                                    ldsStoreFloat4(my_w, w_wr, wv);
                                    __builtin_amdgcn_wave_barrier();
                                    if (lane < 8u)
                                    {
#pragma unroll
                                        for (unsigned k = 0u; k < 8u; ++k)
                                        {
                                            if (k < rem)
                                            {
                                                const float4 ww = ldsLoadFloat4(my_w_ro, w_rd + k);
                                                const float4 xv = ldsLoadFloat4(h_lds4_ro, hb_i + j0 + k);
                                                acc = fmaf(xv.x, ww.x, acc);
                                                acc = fmaf(xv.y, ww.y, acc);
                                                acc = fmaf(xv.z, ww.z, acc);
                                                acc = fmaf(xv.w, ww.w, acc);
                                            }
                                        }
                                    }
                                    __builtin_amdgcn_wave_barrier();
                                }
                                const float val = router_native::router_fp16_reduce_kparts8(acc);
                                if (lane == 0u) asGlobal(row_logits)[expert] = val;
                            }
                            if (row + 1u < live) workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        }
                    }
                }
                else
                {
                    const unsigned total_tasks = live * E;
#pragma unroll 1
                    for (unsigned task = bid * 4u + wave; task < total_tasks; task += gdim * 4u)
                    {
                        const unsigned row = task / E;
                        const unsigned expert = task - row * E;
                        const float val = mgvRouterFP32_128(
                            inv.hc.mixed_out + std::size_t(row) * H,
                            w_all + std::size_t(expert) * H, H, lane);
                        if (lane == 0u) asGlobal(router_logits_buf)[task] = val;
                    }
                }
            }
            else
            {
                const auto *w_all = reinterpret_cast<const std::uint16_t *>(waveUniform(inv.router_weights));
                const unsigned total_tasks = live * E;
#pragma unroll 1
                for (unsigned task = bid * 4u + wave; task < total_tasks; task += gdim * 4u)
                {
                    const unsigned row = task / E;
                    const unsigned expert = task - row * E;
                    const float val = mgvRouterBF16_128(
                        inv.hc.mixed_out + std::size_t(row) * H,
                        w_all + std::size_t(expert) * H, H, lane);
                    if (lane == 0u) asGlobal(router_logits_buf)[task] = val;
                }
            }
        }
        grouped_verifier::gridBarrier(hc_sc.bar, gdim, barrier_phase);

        // =====================================================================
        // Phase 3: Parallel 1-CTA-per-row Canonical TopK + Publish + Inline CPU Ticket
        // =====================================================================
        {
            for (unsigned row = bid; row < live; row += gdim)
            {
                if (wave == 0u)
                {
                    auto *rt = reinterpret_cast<DeviceMoELayerRuntimeView *>(waveUniform(inv.runtime));
                    mgvAcquireRuntimeBank(
                        asLds<FastValidatedRuntimeBank>(&shared.bank), rt,
                        E, K, inv.observe_histogram, inv.intermediate_shard_runtime, inv.original, lane);
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                router_native::selectProbabilities<false, 256, false, WorkgroupJoinMemory::LDSOnly,
                    router_native::TopKTransferPolicy::RowNativeRoot,
                    router_native::SelectorIntermediateStorage::ThreadPair, true, true>(
                    router_logits_buf + std::size_t(row) * E, nullptr,
                    static_cast<int>(E), static_cast<int>(K),
                    inv.normalize_router_weights, shared.phase.selection);
                if (tid < K)
                {
                    mgvPublishGroupedRouteSlot(
                        asLds<const FastValidatedRuntimeBank>(&shared.bank),
                        row, cap, static_cast<int>(tid), K,
                        asLds<const int>(shared.phase.selection.selected_ids),
                        asLds<const float>(shared.phase.selection.selected_weights),
                        E, inv.router_indices, inv.router_weights_output, inv.observe_histogram,
                        inv.intermediate_shard_runtime);
                }
                if (row + gdim < live) workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }

            if (bid == 0u && live < cap)
            {
                auto *rt = asGlobal(shared.bank.runtime);
                const unsigned total_tail = (cap - live) * K;
                const std::size_t base_linear = std::size_t(live) * K;
                for (unsigned idx = tid; idx < total_tail; idx += 256u)
                {
                    const std::size_t linear = base_linear + idx;
                    if (rt->route_expert_ids) asGlobal(rt->route_expert_ids)[linear] = -1;
                    if (rt->route_weights) asGlobal(rt->route_weights)[linear] = 0.0f;
                    if (rt->route_participant_ids) asGlobal(rt->route_participant_ids)[linear] = -1;
                    if (linear < static_cast<std::size_t>(rt->deferred_verifier_route_capacity))
                    {
                        if (rt->deferred_verifier_route_expert_ids)
                            asGlobal(rt->deferred_verifier_route_expert_ids)[linear] = -1;
                        if (rt->deferred_verifier_route_participant_ids)
                            asGlobal(rt->deferred_verifier_route_participant_ids)[linear] = -1;
                    }
                    if (inv.router_indices && inv.router_weights_output)
                    {
                        asGlobal(inv.router_indices)[linear] = -1.0f;
                        asGlobal(inv.router_weights_output)[linear] = 0.0f;
                    }
                }
            }
        }
        grouped_verifier::gridBarrier(hc_sc.bar, gdim, barrier_phase);

        // Inline zero-node early CPU dispatch ticket + remote mapped dispatch pack batch.
        // When BOTH are present (e.g. ROCm+2xCPU colocated+remote), fuse metadata/hidden copies
        // into one combined fence+barrier so Rank 0 and Rank 1 wake simultaneously with 1 fewer
        // system fence and 1 fewer gridBarrier per layer!
        const bool has_ticket_pub = inv.ticket_publish.valid();
        const bool has_batch_lanes =
            (inv.dispatch_batch_lanes != nullptr && inv.dispatch_batch_lane_count > 0u);
        if (has_ticket_pub && has_batch_lanes)
        {
            namespace pkt = llaminar2::moe_activation_packet_device;
            const auto &targs = inv.ticket_publish;
            const int clamped_rows =
                static_cast<int>(live) > targs.bucket_rows ? targs.bucket_rows : static_cast<int>(live);
            const std::size_t route_elems =
                static_cast<std::size_t>(clamped_rows) * static_cast<std::size_t>(targs.top_k);
            const std::size_t hidden_elems =
                static_cast<std::size_t>(clamped_rows) * static_cast<std::size_t>(targs.d_model);
            const std::size_t global_tid = static_cast<std::size_t>(bid) * 256u + tid;
            const std::size_t global_stride = static_cast<std::size_t>(gdim) * 256u;

            // Step 1: Ticket header + routes + hidden AND dispatch_batch D0 metadata in parallel!
            if (bid == 0u && tid == 0u)
            {
                if (targs.logical_row_count_dst)
                {
                    *targs.logical_row_count_dst = targs.logical_row_count_src
                                                       ? *targs.logical_row_count_src
                                                       : static_cast<std::int32_t>(clamped_rows);
                }
                if (targs.residency_epoch_dst && targs.residency_epoch_src)
                    *targs.residency_epoch_dst = *targs.residency_epoch_src;
            }
            for (std::size_t i = global_tid; i < route_elems; i += global_stride)
            {
                targs.routing_indices_dst[i] = targs.routing_indices_src[i];
                targs.routing_weights_dst[i] = targs.routing_weights_src[i];
            }
            const bool t_vec4_ok =
                ((targs.d_model & 3) == 0) &&
                (((reinterpret_cast<std::uintptr_t>(targs.hidden_rows_src) |
                   reinterpret_cast<std::uintptr_t>(targs.hidden_rows_dst)) & 15u) == 0u);
            if (t_vec4_ok)
            {
                const std::size_t vecs = hidden_elems >> 2u;
                const auto *__restrict__ src4 = reinterpret_cast<const float4 *>(targs.hidden_rows_src);
                auto *__restrict__ dst4 = reinterpret_cast<float4 *>(targs.hidden_rows_dst);
                for (std::size_t v = global_tid; v < vecs; v += global_stride)
                    dst4[v] = src4[v];
            }
            else
            {
                for (std::size_t i = global_tid; i < hidden_elems; i += global_stride)
                    targs.hidden_rows_dst[i] = targs.hidden_rows_src[i];
            }

            const auto *lanes = inv.dispatch_batch_lanes;
            const std::uint32_t lane_count = inv.dispatch_batch_lane_count;
            for (std::uint32_t lane_idx = bid; lane_idx < lane_count; lane_idx += gdim)
            {
                const auto &dl = lanes[lane_idx];
                if (tid == 0u)
                {
                    if (dl.wait_stage0_admission)
                        pkt::waitSystemAcquire64(dl.stage0_admission_wait);
                    pkt::packDispatchMetadata(dl.pack);
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            grouped_verifier::gridBarrier(hc_sc.bar, gdim, barrier_phase);

            // Step 2: Cooperative hidden row copies for dispatch_batch lanes.
            for (std::uint32_t lane_idx = 0u; lane_idx < lane_count; ++lane_idx)
            {
                const auto &pack = lanes[lane_idx].pack;
                const std::size_t width = static_cast<std::size_t>(pack.packet.d_model);
                if (pack.hidden_payload_layout == MoEOverlayActivationHiddenPayloadLayout::CompactRows)
                {
                    const std::uint32_t max_rows = static_cast<std::uint32_t>(pack.physical_rows);
                    for (std::uint32_t cr = bid; cr < max_rows; cr += gdim)
                    {
                        if (tid == 0u)
                        {
                            shared.phase.dispatch.flag = 0u;
                            shared.phase.dispatch.src_row = 0;
                            shared.phase.dispatch.use_q8 = 0u;
                            if (pack.grant->state == pkt::raw(MoEOverlayActivationEndpointState::Active) &&
                                cr < pack.grant->live_rows)
                            {
                                shared.phase.dispatch.src_row = pack.grant->live_rows == 1u
                                    ? pack.grant->single_row_id
                                    : pkt::loadPeerPublished(pack.packet.row_ids + cr);
                                shared.phase.dispatch.use_q8 = moeOverlayUsesExactQ8DispatchWire(
                                    pack.prefill_wire_policy, pack.grant->graph_role, pack.physical_rows) ? 1u : 0u;
                                shared.phase.dispatch.flag = 1u;
                            }
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        if (shared.phase.dispatch.flag != 0u)
                        {
                            const float *src = pack.hidden_rows_fp32 +
                                static_cast<std::size_t>(shared.phase.dispatch.src_row) * width;
                            float *dst = pack.packet.hidden_rows_fp32 + static_cast<std::size_t>(cr) * width;
                            mgvCopyDispatchHiddenRow(
                                src, dst, width, shared.phase.dispatch.use_q8 != 0u,
                                shared.phase.dispatch.q8_scratch, nullptr);
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                }
                else if (pack.shared_row_writer)
                {
                    for (std::uint32_t row = bid; row < cap; row += gdim)
                    {
                        if (tid == 0u)
                        {
                            shared.phase.dispatch.flag = 0u;
                            shared.phase.dispatch.use_q8 = 0u;
                            const std::int32_t active =
                                pack.active_row_count_device ? *pack.active_row_count_device : pack.physical_rows;
                            if (pack.grant->state == pkt::raw(MoEOverlayActivationEndpointState::Active) &&
                                static_cast<std::int32_t>(row) < active)
                            {
                                const auto bank_idx = static_cast<std::uint32_t>(pack.placement.ticket->selector & 1u);
                                const auto *routes = pkt::selectPlacementBank(pack.placement, bank_idx).route_participants;
                                if (selectMoEOverlaySharedRow(
                                        pack, routes, pack.grant->placement_epoch, static_cast<std::int32_t>(row)) ==
                                    MoEOverlaySharedRowDecision::Needed)
                                {
                                    shared.phase.dispatch.flag = 1u;
                                    shared.phase.dispatch.use_q8 = moeOverlayUsesExactQ8DispatchWire(
                                        pack.prefill_wire_policy, pack.grant->graph_role, pack.physical_rows) ? 1u : 0u;
                                }
                            }
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        if (shared.phase.dispatch.flag != 0u)
                        {
                            const std::size_t base = static_cast<std::size_t>(row) * width;
                            std::size_t wire_bytes = 0u;
                            mgvCopyDispatchHiddenRow(
                                pack.hidden_rows_fp32 + base,
                                pack.packet.hidden_rows_fp32 + base,
                                width,
                                shared.phase.dispatch.use_q8 != 0u,
                                shared.phase.dispatch.q8_scratch,
                                &wire_bytes);
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                            if (tid == 0u)
                            {
                                atomicAdd(
                                    reinterpret_cast<unsigned long long *>(&pack.grant->published_shared_hidden_bytes),
                                    static_cast<unsigned long long>(wire_bytes));
                            }
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                }
            }

            // Step 3: ONE combined system fence + gridBarrier, then wake BOTH Rank 0 & Rank 1!
            __threadfence_system();
            grouped_verifier::gridBarrier(hc_sc.bar, gdim, barrier_phase);
            if (bid == 0u)
            {
                __threadfence_system();
                if (tid == 0u)
                {
                    __hip_atomic_store(
                        targs.publication_signal_dst,
                        std::uint64_t{1u},
                        __ATOMIC_RELEASE,
                        __HIP_MEMORY_SCOPE_SYSTEM);
                }
                for (std::uint32_t lane_idx = tid; lane_idx < lane_count; lane_idx += 256u)
                    pkt::storeSystemRelease64(lanes[lane_idx].publish);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }
        else if (has_ticket_pub)
        {
            mapped_overlay_device::cooperativePublishMappedDispatchTicket(
                inv.ticket_publish, static_cast<int>(live),
                [&]() { grouped_verifier::gridBarrier(hc_sc.bar, gdim, barrier_phase); });
        }
        else if (has_batch_lanes)
        {
            namespace pkt = llaminar2::moe_activation_packet_device;
            const auto *lanes = inv.dispatch_batch_lanes;
            const std::uint32_t lane_count = inv.dispatch_batch_lane_count;

            // D0: Stage-0 admission wait (if stage 0) + per-lane CSR route metadata compaction.
            for (std::uint32_t lane_idx = bid; lane_idx < lane_count; lane_idx += gdim)
            {
                const auto &dl = lanes[lane_idx];
                if (tid == 0u)
                {
                    if (dl.wait_stage0_admission)
                        pkt::waitSystemAcquire64(dl.stage0_admission_wait);
                    pkt::packDispatchMetadata(dl.pack);
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            grouped_verifier::gridBarrier(hc_sc.bar, gdim, barrier_phase);

            // D1: Cooperative hidden row copies across all lanes (CompactRows or shared union writer).
            for (std::uint32_t lane_idx = 0u; lane_idx < lane_count; ++lane_idx)
            {
                const auto &pack = lanes[lane_idx].pack;
                const std::size_t width = static_cast<std::size_t>(pack.packet.d_model);
                if (pack.hidden_payload_layout == MoEOverlayActivationHiddenPayloadLayout::CompactRows)
                {
                    const std::uint32_t max_rows = static_cast<std::uint32_t>(pack.physical_rows);
                    for (std::uint32_t cr = bid; cr < max_rows; cr += gdim)
                    {
                        if (tid == 0u)
                        {
                            shared.phase.dispatch.flag = 0u;
                            shared.phase.dispatch.src_row = 0;
                            shared.phase.dispatch.use_q8 = 0u;
                            if (pack.grant->state == pkt::raw(MoEOverlayActivationEndpointState::Active) &&
                                cr < pack.grant->live_rows)
                            {
                                shared.phase.dispatch.src_row = pack.grant->live_rows == 1u
                                    ? pack.grant->single_row_id
                                    : pkt::loadPeerPublished(pack.packet.row_ids + cr);
                                shared.phase.dispatch.use_q8 = moeOverlayUsesExactQ8DispatchWire(
                                    pack.prefill_wire_policy, pack.grant->graph_role, pack.physical_rows) ? 1u : 0u;
                                shared.phase.dispatch.flag = 1u;
                            }
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        if (shared.phase.dispatch.flag != 0u)
                        {
                            const float *src = pack.hidden_rows_fp32 +
                                static_cast<std::size_t>(shared.phase.dispatch.src_row) * width;
                            float *dst = pack.packet.hidden_rows_fp32 + static_cast<std::size_t>(cr) * width;
                            mgvCopyDispatchHiddenRow(
                                src, dst, width, shared.phase.dispatch.use_q8 != 0u,
                                shared.phase.dispatch.q8_scratch, nullptr);
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                }
                else if (pack.shared_row_writer)
                {
                    for (std::uint32_t row = bid; row < cap; row += gdim)
                    {
                        if (tid == 0u)
                        {
                            shared.phase.dispatch.flag = 0u;
                            shared.phase.dispatch.use_q8 = 0u;
                            const std::int32_t active =
                                pack.active_row_count_device ? *pack.active_row_count_device : pack.physical_rows;
                            if (pack.grant->state == pkt::raw(MoEOverlayActivationEndpointState::Active) &&
                                static_cast<std::int32_t>(row) < active)
                            {
                                const auto bank_idx = static_cast<std::uint32_t>(pack.placement.ticket->selector & 1u);
                                const auto *routes = pkt::selectPlacementBank(pack.placement, bank_idx).route_participants;
                                if (selectMoEOverlaySharedRow(
                                        pack, routes, pack.grant->placement_epoch, static_cast<std::int32_t>(row)) ==
                                    MoEOverlaySharedRowDecision::Needed)
                                {
                                    shared.phase.dispatch.flag = 1u;
                                    shared.phase.dispatch.use_q8 = moeOverlayUsesExactQ8DispatchWire(
                                        pack.prefill_wire_policy, pack.grant->graph_role, pack.physical_rows) ? 1u : 0u;
                                }
                            }
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        if (shared.phase.dispatch.flag != 0u)
                        {
                            const std::size_t base = static_cast<std::size_t>(row) * width;
                            std::size_t wire_bytes = 0u;
                            mgvCopyDispatchHiddenRow(
                                pack.hidden_rows_fp32 + base,
                                pack.packet.hidden_rows_fp32 + base,
                                width,
                                shared.phase.dispatch.use_q8 != 0u,
                                shared.phase.dispatch.q8_scratch,
                                &wire_bytes);
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                            if (tid == 0u)
                            {
                                atomicAdd(
                                    reinterpret_cast<unsigned long long *>(&pack.grant->published_shared_hidden_bytes),
                                    static_cast<unsigned long long>(wire_bytes));
                            }
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                }
            }

            __threadfence_system();
            grouped_verifier::gridBarrier(hc_sc.bar, gdim, barrier_phase);

            // D2: System-release every lane's dispatch timeline once to wake CUDA followers immediately.
            if (bid == 0u)
            {
                __threadfence_system();
                for (std::uint32_t lane_idx = tid; lane_idx < lane_count; lane_idx += 256u)
                    pkt::storeSystemRelease64(lanes[lane_idx].publish);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }

        // =====================================================================
        // Phase 4: Build Expert-Grouped Active Task Lists + Coalesced Multi-Row Gate/Up/SwiGLU
        // =====================================================================
        const unsigned blocks_h = H >> 5;
        const unsigned f_blocks = F >> 5;
        const unsigned s_blocks = S >> 5;
        const unsigned dyn_bytes = waveUniform(inv.dynamic_lds_bytes);
        const unsigned up_stage_bytes = kMgvUpStageFloats * sizeof(float);
        const unsigned q8_row_bytes = blocks_h * static_cast<unsigned>(sizeof(FastQ8Block48));
        const unsigned d_f_row_bytes = f_blocks * static_cast<unsigned>(sizeof(FastQ8Block48));
        const unsigned d_s_row_bytes = s_blocks * static_cast<unsigned>(sizeof(FastQ8Block48));
        const unsigned max_q8_rows = max(1u, min(kMgvMaxGroupRows,
            (dyn_bytes > up_stage_bytes && q8_row_bytes > 0u) ? ((dyn_bytes - up_stage_bytes) / q8_row_bytes) : 1u));
        const unsigned max_df_rows = max(1u, min(kMgvMaxGroupRows,
            (d_f_row_bytes > 0u) ? (dyn_bytes / d_f_row_bytes) : 1u));
        const unsigned max_ds_rows = max(1u, min(kMgvMaxGroupRows,
            (d_s_row_bytes > 0u) ? (dyn_bytes / d_s_row_bytes) : 1u));
        const unsigned max_rt_group_c = min(max_q8_rows, max_df_rows);

        {
            if (wave == 0u)
            {
                auto *rt = reinterpret_cast<DeviceMoELayerRuntimeView *>(waveUniform(inv.runtime));
                mgvAcquireRuntimeBank(
                    asLds<FastValidatedRuntimeBank>(&shared.bank), rt,
                    E, K, false, inv.intermediate_shard_runtime, inv.original, lane);
                if (lane == 0u)
                {
                    const auto *v_rt = reinterpret_cast<const volatile DeviceMoELayerRuntimeView *>(rt);
                    const bool use_grouped_table = (v_rt->route_expert_ids != nullptr);
                    unsigned lc = 0u, rc = 0u;
                    for (unsigned r = 0u; r < live; ++r)
                    {
                        const std::size_t row_base = std::size_t(r) * K;
                        for (unsigned s = 0u; s < K; ++s)
                        {
                            const int eid = use_grouped_table
                                ? asGlobal(v_rt->route_expert_ids)[row_base + s]
                                : v_rt->topk_expert_ids[s];
                            const std::uint16_t packed_rs = static_cast<std::uint16_t>((r << 8u) | s);
                            if (eid >= 0)
                            {
                                const float rw = use_grouped_table
                                    ? (v_rt->route_weights ? asGlobal(v_rt->route_weights)[row_base + s] : 1.0f)
                                    : v_rt->topk_weights[s];
                                shared.phase.tasks.local_row_slot[lc] = packed_rs;
                                shared.phase.tasks.local_expert[lc] = eid;
                                shared.phase.tasks.local_weight[lc] = rw;
                                ++lc;
                            }
                            else
                            {
                                shared.phase.tasks.remote_row_slot[rc] = packed_rs;
                                ++rc;
                            }
                        }
                    }
                    // Group local tasks by identical expert (chunks <= max_rt_group_c) using dynamic LDS as scratch.
                    auto visited = asLds<std::uint8_t>(dynamic_storage);
                    for (unsigned i = 0u; i < lc; ++i) visited[i] = 0u;
                    unsigned ng = 0u, pos = 0u;
                    for (unsigned i = 0u; i < lc; ++i)
                    {
                        if (visited[i]) continue;
                        const int target_e = shared.phase.tasks.local_expert[i];
                        const unsigned g_begin = pos;
                        unsigned g_cnt = 0u;
                        for (unsigned j = i; j < lc && g_cnt < max_rt_group_c; ++j)
                        {
                            if (!visited[j] && shared.phase.tasks.local_expert[j] == target_e)
                            {
                                visited[j] = 1u;
                                shared.phase.tasks.group_task[pos++] = static_cast<std::uint8_t>(j);
                                ++g_cnt;
                            }
                        }
                        shared.phase.tasks.group_start[ng] = static_cast<std::uint8_t>(g_begin);
                        shared.phase.tasks.group_len[ng] = static_cast<std::uint8_t>(g_cnt);
                        ++ng;
                    }
                    shared.local_count = lc;
                    shared.remote_count = rc;
                    shared.group_count = ng;
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }

        const unsigned local_count = waveUniform(shared.local_count);
        const unsigned remote_count = waveUniform(shared.remote_count);
        const unsigned group_count = waveUniform(shared.group_count);
        auto q8_lds = asLds<FastQ8Block48>(dynamic_storage);
        auto up_stage = asLds<float>(dynamic_storage + (dyn_bytes - up_stage_bytes));

        // Phase 4a: Shared Expert Gate + Up + SwiGLU
        // Specialized codebooks: Split-Wave 128-col/tile (Waves 0..1 Gate, Waves 2..3 Up, 64 coalesced
        // cols/wave) grouped across <=4 rows so weights are read ONCE per 4 rows (4x less HBM2 traffic!).
        if (live > 0u)
        {
            const FastPhaseProjection s_g_rec = makeFastProjectionDescFromValue(
                inv.shared_gate, inv.shared_gate_policy.maximum, inv.execution.shared_gate, H);
            const FastPhaseProjection s_u_rec = makeFastProjectionDescFromValue(
                inv.shared_up, inv.shared_gate_policy.maximum, inv.execution.shared_gate, H);
            if constexpr (SharedCB != kFastDynamicCodebook)
            {
                if (__builtin_expect((s_g_rec.ready && waveUniform(s_g_rec.codebook) != SharedCB) ||
                                     (s_u_rec.ready && waveUniform(s_u_rec.codebook) != SharedCB), 0))
                    __builtin_trap();

                const unsigned sh_groups = (live + max_q8_rows - 1u) / max_q8_rows;
                const unsigned tiles_per_grp = (S + 127u) >> 7;
                const unsigned total_sh_tiles = sh_groups * tiles_per_grp;
                const bool use_sh_q8_tile16 =
                    (SharedCB == 19u) && ((S & 15u) == 0u) &&
                    waveUniform(s_g_rec.parts <= 16u && s_u_rec.parts <= 16u) &&
                    (dyn_bytes >= max_q8_rows * q8_row_bytes + max_q8_rows * 1024u);
                const bool use_sh_splitk =
                    (SharedCB != 19u) &&
                    (live <= 4u) && (total_sh_tiles < (gdim >> 1)) &&
                    waveUniform(s_g_rec.parts <= 16u && s_u_rec.parts <= 16u);
                if constexpr (SharedCB == 19u)
                {
                    if (use_sh_q8_tile16)
                    {
                        const unsigned q8_tiles_per_grp = S >> 4;
                        const unsigned total_q8_sh = sh_groups * q8_tiles_per_grp;
                        auto part_lds = asLds<float>(dynamic_storage + (dyn_bytes - max_q8_rows * 1024u));
                        int loaded_sh_grp = -1;
#pragma unroll 1
                        for (unsigned tile_idx = bid; tile_idx < total_q8_sh; tile_idx += gdim)
                        {
                            const unsigned grp = tile_idx / q8_tiles_per_grp;
                            const unsigned col_tile = (tile_idx - grp * q8_tiles_per_grp) << 4;
                            const unsigned r_base = grp * max_q8_rows;
                            const unsigned cnt = min(max_q8_rows, live - r_base);
                            if (loaded_sh_grp != static_cast<int>(grp))
                            {
                                if (loaded_sh_grp != -1) workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                                for (unsigned ri = 0u; ri < cnt; ++ri)
                                    mgvLoadMixedQ8RowToLds(hc_sc.mixed_q8, hc_sc.mixed_meta, r_base + ri, H, tid, q8_lds + ri * blocks_h);
                                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                                loaded_sh_grp = static_cast<int>(grp);
                            }
                            mgvQ8GateUpTile16(
                                s_g_rec, s_u_rec, col_tile, S, blocks_h, cnt,
                                q8_lds, part_lds, shared_gate_partials,
                                r_base, r_base + 1u, r_base + 2u, r_base + 3u,
                                tid, wave, lane);
                        }
                    }
                }
                if (use_sh_q8_tile16)
                {
                    // Handled by 16-col 512B-coalesced double-buffered SLC Q8_0 fast path above.
                }
                else
                {
                    bool handled_sh_splitk = false;
                    if constexpr (SharedCB != 19u)
                    {
                        if (use_sh_splitk)
                        {
                            handled_sh_splitk = true;
                    // Small-M / TP-sharded Split-K fast path: 8 cols/CTA (Waves 0..1 Gate 4 cols x 16 K-parts,
                    // Waves 2..3 Up 4 cols x 16 K-parts), 0-ULP bit-identical to mgvCoalescedMultiRow!
                    const unsigned sk_tiles_per_row = (S + 7u) >> 3;
                    const unsigned total_sk_tiles = live * sk_tiles_per_row;
                    const unsigned row_in_wave = lane & 3u;
                    const unsigned part = lane >> 2;
                    const bool is_up = (wave >= 2u);
                    const unsigned local_wave = is_up ? (wave - 2u) : wave;
                    const FastPhaseProjection &rec = is_up ? s_u_rec : s_g_rec;
                    const unsigned parts = waveUniform(rec.parts);
                    const unsigned width = waveUniform(rec.partition_blocks);
                    int loaded_sh_row = -1;
#pragma unroll 1
                    for (unsigned tile_idx = bid; tile_idx < total_sk_tiles; tile_idx += gdim)
                    {
                        const unsigned row = tile_idx / sk_tiles_per_row;
                        const unsigned col_tile = (tile_idx - row * sk_tiles_per_row) * 8u;
                        if (loaded_sh_row != static_cast<int>(row))
                        {
                            if (loaded_sh_row != -1) workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                            mgvLoadMixedQ8RowToLds(hc_sc.mixed_q8, hc_sc.mixed_meta, row, H, tid, q8_lds);
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                            loaded_sh_row = static_cast<int>(row);
                        }
                        const unsigned col = col_tile + local_wave * 4u + row_in_wave;
                        float partial = 0.0f;
                        if (col < S && waveUniform(rec.ready) && part < parts)
                        {
                            const unsigned bf = part * width;
                            const unsigned bl = (bf < blocks_h) ? min(blocks_h, bf + width) : bf;
                            partial = fastPartition<SharedCB>(
                                decoder, waveUniform(rec.payload), waveUniform(rec.scales),
                                waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                                col, S, bf, bl, q8_lds);
                        }
                        const float folded = fastFoldFourColumns(partial, parts, lane);
                        if (is_up && lane < 4u && (col_tile + local_wave * 4u + lane) < S)
                            up_stage[local_wave * 4u + lane] = folded;
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        if (!is_up && lane < 4u && (col_tile + local_wave * 4u + lane) < S)
                        {
                            const unsigned out_c = col_tile + local_wave * 4u + lane;
                            asGlobal(shared_gate_partials)[std::size_t(row) * S + out_c] =
                                decode_equivalent::swigluValue(folded, up_stage[local_wave * 4u + lane]);
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                        }
                    }
                    if (!handled_sh_splitk)
                {
                const unsigned sh_chunk = (total_sh_tiles + gdim - 1u) / gdim;
                const unsigned sh_begin = bid * sh_chunk;
                const unsigned sh_end = min(total_sh_tiles, sh_begin + sh_chunk);
                int loaded_sh_grp = -1;
#pragma unroll 1
                for (unsigned tile_idx = sh_begin; tile_idx < sh_end; ++tile_idx)
                {
                    const unsigned grp = tile_idx / tiles_per_grp;
                    const unsigned col_tile = (tile_idx - grp * tiles_per_grp) * 128u;
                    const unsigned r_base = grp * max_q8_rows;
                    const unsigned cnt = min(max_q8_rows, live - r_base);
                    if (loaded_sh_grp != static_cast<int>(grp))
                    {
                        if (loaded_sh_grp != -1) workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        for (unsigned ri = 0u; ri < cnt; ++ri)
                            mgvLoadMixedQ8RowToLds(hc_sc.mixed_q8, hc_sc.mixed_meta, r_base + ri, H, tid, q8_lds + ri * blocks_h);
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        loaded_sh_grp = static_cast<int>(grp);
                    }
                    const bool is_up = (wave >= 2u);
                    const unsigned local_col = (wave & 1u) * 64u + lane;
                    const unsigned col = col_tile + local_col;
                    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                    const FastPhaseProjection &rec = is_up ? s_u_rec : s_g_rec;
                    if (col < S && waveUniform(rec.ready))
                    {
                        mgvCoalescedMultiRow<SharedCB, false>(
                            decoder, rec, col, S, blocks_h, cnt,
                            q8_lds, blocks_h,
                            v0, v1, v2, v3);
                    }
                    if (is_up && col < S)
                    {
                        up_stage[local_col] = v0;
                        if (cnt > 1u) up_stage[128u + local_col] = v1;
                        if (cnt > 2u) up_stage[256u + local_col] = v2;
                        if (cnt > 3u) up_stage[384u + local_col] = v3;
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (!is_up && col < S)
                    {
                        asGlobal(shared_gate_partials)[std::size_t(r_base) * S + col] =
                            decode_equivalent::swigluValue(v0, up_stage[local_col]);
                        if (cnt > 1u)
                            asGlobal(shared_gate_partials)[std::size_t(r_base + 1u) * S + col] =
                                decode_equivalent::swigluValue(v1, up_stage[128u + local_col]);
                        if (cnt > 2u)
                            asGlobal(shared_gate_partials)[std::size_t(r_base + 2u) * S + col] =
                                decode_equivalent::swigluValue(v2, up_stage[256u + local_col]);
                        if (cnt > 3u)
                            asGlobal(shared_gate_partials)[std::size_t(r_base + 3u) * S + col] =
                                decode_equivalent::swigluValue(v3, up_stage[384u + local_col]);
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
                }
                }
            }
            else
            {
                const unsigned tiles_per_row = (S + 7u) >> 3;
                const unsigned total_sh_tiles = live * tiles_per_row;
                const unsigned sh_chunk = (total_sh_tiles + gdim - 1u) / gdim;
                const unsigned sh_begin = bid * sh_chunk;
                const unsigned sh_end = min(total_sh_tiles, sh_begin + sh_chunk);
                int loaded_row = -1;
#pragma unroll 1
                for (unsigned tile_idx = sh_begin; tile_idx < sh_end; ++tile_idx)
                {
                    const unsigned row = tile_idx / tiles_per_row;
                    const unsigned col_tile = (tile_idx - row * tiles_per_row) * 8u;
                    const unsigned tile_cols = min(8u, S - col_tile);
                    if (loaded_row != static_cast<int>(row))
                    {
                        mgvLoadMixedQ8RowToLds(hc_sc.mixed_q8, hc_sc.mixed_meta, row, H, tid, q8_lds);
                        loaded_row = static_cast<int>(row);
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                    const unsigned wave_col = wave * 2u;
                    if (wave_col < tile_cols)
                    {
                        const bool paired = waveUniform((wave_col + 1u) < tile_cols);
                        float gf = 0.0f, uf = 0.0f;
#pragma unroll 1
                        for (unsigned r_idx = 0u; r_idx < 2u; ++r_idx)
                        {
                            const FastPhaseProjection &rec = (r_idx == 0u) ? s_g_rec : s_u_rec;
                            const unsigned parts = waveUniform(rec.parts);
                            const unsigned width = waveUniform(rec.partition_blocks);
                            const unsigned cur_lane = threadIdx.x & 63u;
                            const unsigned cur_col = cur_lane & 1u;
                            const unsigned cur_role = (cur_lane >> 1) & 1u;
                            const unsigned cur_part = cur_lane >> 2;
                            const unsigned local_col = wave_col + cur_col;
                            float partial = 0.0f;
                            if (local_col < tile_cols && cur_role == r_idx && waveUniform(rec.ready) && cur_part < parts)
                            {
                                const unsigned bf = cur_part * width;
                                const unsigned bl = (bf < blocks_h) ? min(blocks_h, bf + width) : bf;
                                partial = fastPartitionDynamicLds(
                                    waveUniform(rec.codebook),
                                    asLds<const FastIQTablesLds>(&shared.iq_tables),
                                    waveUniform(rec.payload), waveUniform(rec.scales),
                                    waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                                    col_tile + local_col, S, bf, bl, q8_lds);
                            }
                            const float folded = __builtin_expect(paired, 1)
                                ? fastFoldFourColumns(partial, parts, threadIdx.x & 63u)
                                : fastFoldStrided(partial, parts, r_idx * 2u, 4u);
                            if (r_idx == 0u) gf = folded;
                            else uf = __builtin_expect(paired, 1) ? moe_wave_contract::rowShiftNativeBits<2>(folded) : folded;
                        }
                        const unsigned lane_out = threadIdx.x & 63u;
                        if (lane_out < 2u && (wave_col + lane_out) < tile_cols)
                        {
                            asGlobal(shared_gate_partials)[std::size_t(row) * S + col_tile + wave_col + lane_out] =
                                fastDynamicSwiglu(gf, uf);
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
        }

        // Phase 4b: Expert-Grouped Coalesced Active Local Routed Gate + Up + SwiGLU
        // Specialized codebooks: Split-Wave 128-col/tile (Waves 0..1 Gate, Waves 2..3 Up, 64 coalesced
        // cols/wave) across <=4 grouped rows sharing the exact same expert weight!
        if (local_count > 0u)
        {
            auto bank = asLds<const FastValidatedRuntimeBank>(&shared.bank);
            const DeviceMoEExpertDescriptorView *experts_table = waveUniform(bank->experts);
            const std::uint8_t *local_mask = waveUniform(bank->local_compute_mask);
            const unsigned expert_count = waveUniform(bank->expert_count);
            constexpr bool kDynamicGate = (GateCB == kFastDynamicCodebook);
            if constexpr (!kDynamicGate)
            {
                const unsigned tiles_per_grp = (F + 127u) >> 7;
                const unsigned total_rt_tiles = group_count * tiles_per_grp;
                const bool use_rt_q8_tile16 =
                    (GateCB == 19u && UpCB == 19u) && ((F & 15u) == 0u) &&
                    waveUniform(inv.routed_gate_policy.maximum <= 16u) &&
                    (dyn_bytes >= max_rt_group_c * q8_row_bytes + max_rt_group_c * 1024u);
                const bool use_rt_splitk =
                    !use_rt_q8_tile16 &&
                    (live <= 4u) && (total_rt_tiles < gdim) &&
                    waveUniform(inv.routed_gate_policy.maximum <= 16u);
                if constexpr (GateCB == 19u && UpCB == 19u)
                {
                    if (use_rt_q8_tile16)
                    {
                        const unsigned q8_tiles_per_grp = F >> 4;
                        const unsigned total_q8_rt = group_count * q8_tiles_per_grp;
                        // Offset Routed start past Shared Q8_0 tiles so Shared + Routed run simultaneously!
                        const unsigned sh_groups_off = (live + max_q8_rows - 1u) / max_q8_rows;
                        const unsigned sh_off = (SharedCB == 19u && ((S & 15u) == 0u))
                            ? ((sh_groups_off * (S >> 4)) % gdim)
                            : ((live * ((S + 7u) >> 3)) % gdim);
                        const unsigned rt_bid = (bid >= sh_off) ? (bid - sh_off) : (bid + gdim - sh_off);
                        auto part_lds = asLds<float>(dynamic_storage + (dyn_bytes - max_rt_group_c * 1024u));
                        int loaded_rt_grp = -1;
#pragma unroll 1
                        for (unsigned tile_idx = rt_bid; tile_idx < total_q8_rt; tile_idx += gdim)
                        {
                            const unsigned grp = tile_idx / q8_tiles_per_grp;
                            const unsigned col_tile = (tile_idx - grp * q8_tiles_per_grp) << 4;
                            const unsigned g_start = waveUniform(static_cast<unsigned>(shared.phase.tasks.group_start[grp]));
                            const unsigned cnt = waveUniform(static_cast<unsigned>(shared.phase.tasks.group_len[grp]));
                            const unsigned t0 = waveUniform(static_cast<unsigned>(shared.phase.tasks.group_task[g_start]));
                            const unsigned t1 = (cnt > 1u) ? waveUniform(static_cast<unsigned>(shared.phase.tasks.group_task[g_start + 1u])) : t0;
                            const unsigned t2 = (cnt > 2u) ? waveUniform(static_cast<unsigned>(shared.phase.tasks.group_task[g_start + 2u])) : t0;
                            const unsigned t3 = (cnt > 3u) ? waveUniform(static_cast<unsigned>(shared.phase.tasks.group_task[g_start + 3u])) : t0;
                            const int expert = waveUniform(shared.phase.tasks.local_expert[t0]);
                            if (__builtin_expect(expert < 0 || static_cast<unsigned>(expert) >= expert_count, 0))
                                __builtin_trap();
                            if (loaded_rt_grp != static_cast<int>(grp))
                            {
                                if (loaded_rt_grp != -1) workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                                const unsigned r0 = waveUniform(static_cast<unsigned>(shared.phase.tasks.local_row_slot[t0]) >> 8u);
                                mgvLoadMixedQ8RowToLds(hc_sc.mixed_q8, hc_sc.mixed_meta, r0, H, tid, q8_lds);
                                if (cnt > 1u)
                                {
                                    const unsigned r1 = waveUniform(static_cast<unsigned>(shared.phase.tasks.local_row_slot[t1]) >> 8u);
                                    mgvLoadMixedQ8RowToLds(hc_sc.mixed_q8, hc_sc.mixed_meta, r1, H, tid, q8_lds + blocks_h);
                                }
                                if (cnt > 2u)
                                {
                                    const unsigned r2 = waveUniform(static_cast<unsigned>(shared.phase.tasks.local_row_slot[t2]) >> 8u);
                                    mgvLoadMixedQ8RowToLds(hc_sc.mixed_q8, hc_sc.mixed_meta, r2, H, tid, q8_lds + 2u * blocks_h);
                                }
                                if (cnt > 3u)
                                {
                                    const unsigned r3 = waveUniform(static_cast<unsigned>(shared.phase.tasks.local_row_slot[t3]) >> 8u);
                                    mgvLoadMixedQ8RowToLds(hc_sc.mixed_q8, hc_sc.mixed_meta, r3, H, tid, q8_lds + 3u * blocks_h);
                                }
                                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                                loaded_rt_grp = static_cast<int>(grp);
                            }
                            const FastGateUpDescPair pair = mgvMakeGateUpDescPair<GateCB, AllowExpanded, UpCB>(
                                experts_table, local_mask, static_cast<unsigned>(expert),
                                inv.routed_gate_policy.maximum, inv.execution.routed_gate, H,
                                inv.intermediate_shard_runtime);
                            if (__builtin_expect(!pair.local_native || (!pair.gate.ready && !pair.up.ready), 0))
                            {
                                if (tid < 16u && (col_tile + tid) < F)
                                {
                                    asGlobal(routed_gate_partials)[std::size_t(t0) * F + col_tile + tid] = 0.0f;
                                    if (cnt > 1u) asGlobal(routed_gate_partials)[std::size_t(t1) * F + col_tile + tid] = 0.0f;
                                    if (cnt > 2u) asGlobal(routed_gate_partials)[std::size_t(t2) * F + col_tile + tid] = 0.0f;
                                    if (cnt > 3u) asGlobal(routed_gate_partials)[std::size_t(t3) * F + col_tile + tid] = 0.0f;
                                }
                                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                                continue;
                            }
                            const FastPhaseProjection &g_rec = pair.gate;
                            const FastPhaseProjection &u_rec = pair.up;
                            if constexpr (!AllowExpanded)
                            {
                                if (__builtin_expect(!g_rec.ready || !u_rec.ready ||
                                                     g_rec.codebook != 19u || u_rec.codebook != 19u, 0))
                                    __builtin_trap();
                            }
                            mgvQ8GateUpTile16(
                                g_rec, u_rec, col_tile, F, blocks_h, cnt,
                                q8_lds, part_lds, routed_gate_partials,
                                t0, t1, t2, t3, tid, wave, lane);
                        }
                    }
                }
                if (use_rt_q8_tile16)
                {
                    // Handled by 16-col 512B-coalesced double-buffered SLC Q8_0 fast path above.
                }
                else
                {
                    bool handled_rt_splitk = false;
                    if constexpr (!(GateCB == 19u && UpCB == 19u))
                    {
                        if (use_rt_splitk)
                        {
                            handled_rt_splitk = true;
                    // Small-M / TP-sharded Split-K fast path: 8 cols/CTA (Waves 0..1 Gate 4 cols x 16 K-parts,
                    // Waves 2..3 Up 4 cols x 16 K-parts) across all CTAs — fills all 54 CUs on TP=4 F=128!
                    const unsigned sk_tiles_per_task = (F + 7u) >> 3;
                    const unsigned total_sk_rt = local_count * sk_tiles_per_task;
                    // Offset start block past Shared Split-K tiles so Shared + Routed balance cleanly across CTAs!
                    const unsigned sh_off = (live * ((S + 7u) >> 3)) % gdim;
                    const unsigned rt_bid = (bid >= sh_off) ? (bid - sh_off) : (bid + gdim - sh_off);
                    const unsigned row_in_wave = lane & 3u;
                    const unsigned part = lane >> 2;
                    const bool is_up = (wave >= 2u);
                    const unsigned local_wave = is_up ? (wave - 2u) : wave;
                    int loaded_rt_row = -1;
#pragma unroll 1
                    for (unsigned tile_idx = rt_bid; tile_idx < total_sk_rt; tile_idx += gdim)
                    {
                        const unsigned task_i = tile_idx / sk_tiles_per_task;
                        const unsigned col_tile = (tile_idx - task_i * sk_tiles_per_task) * 8u;
                        const std::uint16_t packed_rs = waveUniform(shared.phase.tasks.local_row_slot[task_i]);
                        const unsigned row = packed_rs >> 8u;
                        const int expert = waveUniform(shared.phase.tasks.local_expert[task_i]);
                        if (__builtin_expect(expert < 0 || static_cast<unsigned>(expert) >= expert_count, 0))
                            __builtin_trap();
                        if (loaded_rt_row != static_cast<int>(row))
                        {
                            if (loaded_rt_row != -1) workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                            mgvLoadMixedQ8RowToLds(hc_sc.mixed_q8, hc_sc.mixed_meta, row, H, tid, q8_lds);
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                            loaded_rt_row = static_cast<int>(row);
                        }
                        const FastGateUpDescPair pair = mgvMakeGateUpDescPair<GateCB, AllowExpanded, UpCB>(
                            experts_table, local_mask, static_cast<unsigned>(expert),
                            inv.routed_gate_policy.maximum, inv.execution.routed_gate, H,
                            inv.intermediate_shard_runtime);
                        if (__builtin_expect(!pair.local_native || (!pair.gate.ready && !pair.up.ready), 0))
                        {
                            if (tid < 8u && (col_tile + tid) < F)
                                asGlobal(routed_gate_partials)[std::size_t(task_i) * F + col_tile + tid] = 0.0f;
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                            continue;
                        }
                        const FastPhaseProjection &g_rec = pair.gate;
                        const FastPhaseProjection &u_rec = pair.up;
                        if constexpr (!AllowExpanded)
                        {
                            if constexpr (GateCB == UpCB)
                            {
                                if (__builtin_expect(!g_rec.ready || !u_rec.ready ||
                                                     g_rec.codebook != GateCB || u_rec.codebook != GateCB, 0))
                                    __builtin_trap();
                            }
                            else
                            {
                                const bool g_ok = (g_rec.codebook == GateCB || g_rec.codebook == UpCB);
                                const bool u_ok = (u_rec.codebook == GateCB || u_rec.codebook == UpCB);
                                if (__builtin_expect(!g_rec.ready || !u_rec.ready || !g_ok || !u_ok, 0))
                                    __builtin_trap();
                            }
                        }
                        const FastPhaseProjection &rec = is_up ? u_rec : g_rec;
                        const unsigned parts = waveUniform(rec.parts);
                        const unsigned width = waveUniform(rec.partition_blocks);
                        const unsigned col = col_tile + local_wave * 4u + row_in_wave;
                        float partial = 0.0f;
                        if (col < F && waveUniform(rec.ready) && part < parts)
                        {
                            const unsigned bf = part * width;
                            const unsigned bl = (bf < blocks_h) ? min(blocks_h, bf + width) : bf;
                            if (__builtin_expect(rec.codebook == GateCB, 1))
                            {
                                partial = fastPartition<GateCB>(
                                    decoder, waveUniform(rec.payload), waveUniform(rec.scales),
                                    waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                                    col, F, bf, bl, q8_lds);
                            }
                            else if constexpr (UpCB != GateCB)
                            {
                                if (rec.codebook == UpCB)
                                    partial = fastPartition<UpCB>(
                                        decoder, waveUniform(rec.payload), waveUniform(rec.scales),
                                        waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                                        col, F, bf, bl, q8_lds);
                                else
                                    __builtin_trap();
                            }
                            else
                            {
                                __builtin_trap();
                            }
                        }
                        const float folded = fastFoldFourColumns(partial, parts, lane);
                        if (is_up && lane < 4u && (col_tile + local_wave * 4u + lane) < F)
                            up_stage[local_wave * 4u + lane] = folded;
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        if (!is_up && lane < 4u && (col_tile + local_wave * 4u + lane) < F)
                        {
                            const unsigned out_c = col_tile + local_wave * 4u + lane;
                            asGlobal(routed_gate_partials)[std::size_t(task_i) * F + out_c] =
                                decode_equivalent::swigluValue(folded, up_stage[local_wave * 4u + lane]);
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                        }
                    }
                    if (!handled_rt_splitk)
                {
                const unsigned rt_chunk = (total_rt_tiles + gdim - 1u) / gdim;
                const unsigned rt_begin = bid * rt_chunk;
                const unsigned rt_end = min(total_rt_tiles, rt_begin + rt_chunk);
                int loaded_rt_grp = -1;
#pragma unroll 1
                for (unsigned tile_idx = rt_begin; tile_idx < rt_end; ++tile_idx)
                {
                    const unsigned grp = tile_idx / tiles_per_grp;
                    const unsigned col_tile = (tile_idx - grp * tiles_per_grp) * 128u;
                    const unsigned g_start = waveUniform(static_cast<unsigned>(shared.phase.tasks.group_start[grp]));
                    const unsigned cnt = waveUniform(static_cast<unsigned>(shared.phase.tasks.group_len[grp]));
                    const unsigned t0 = waveUniform(static_cast<unsigned>(shared.phase.tasks.group_task[g_start]));
                    const unsigned t1 = (cnt > 1u) ? waveUniform(static_cast<unsigned>(shared.phase.tasks.group_task[g_start + 1u])) : t0;
                    const unsigned t2 = (cnt > 2u) ? waveUniform(static_cast<unsigned>(shared.phase.tasks.group_task[g_start + 2u])) : t0;
                    const unsigned t3 = (cnt > 3u) ? waveUniform(static_cast<unsigned>(shared.phase.tasks.group_task[g_start + 3u])) : t0;
                    const int expert = waveUniform(shared.phase.tasks.local_expert[t0]);
                    if (__builtin_expect(expert < 0 || static_cast<unsigned>(expert) >= expert_count, 0))
                        __builtin_trap();

                    if (loaded_rt_grp != static_cast<int>(grp))
                    {
                        if (loaded_rt_grp != -1) workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        const unsigned r0 = waveUniform(static_cast<unsigned>(shared.phase.tasks.local_row_slot[t0]) >> 8u);
                        mgvLoadMixedQ8RowToLds(hc_sc.mixed_q8, hc_sc.mixed_meta, r0, H, tid, q8_lds);
                        if (cnt > 1u)
                        {
                            const unsigned r1 = waveUniform(static_cast<unsigned>(shared.phase.tasks.local_row_slot[t1]) >> 8u);
                            mgvLoadMixedQ8RowToLds(hc_sc.mixed_q8, hc_sc.mixed_meta, r1, H, tid, q8_lds + blocks_h);
                        }
                        if (cnt > 2u)
                        {
                            const unsigned r2 = waveUniform(static_cast<unsigned>(shared.phase.tasks.local_row_slot[t2]) >> 8u);
                            mgvLoadMixedQ8RowToLds(hc_sc.mixed_q8, hc_sc.mixed_meta, r2, H, tid, q8_lds + 2u * blocks_h);
                        }
                        if (cnt > 3u)
                        {
                            const unsigned r3 = waveUniform(static_cast<unsigned>(shared.phase.tasks.local_row_slot[t3]) >> 8u);
                            mgvLoadMixedQ8RowToLds(hc_sc.mixed_q8, hc_sc.mixed_meta, r3, H, tid, q8_lds + 3u * blocks_h);
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        loaded_rt_grp = static_cast<int>(grp);
                    }

                    const FastGateUpDescPair pair = mgvMakeGateUpDescPair<GateCB, AllowExpanded, UpCB>(
                        experts_table, local_mask, static_cast<unsigned>(expert),
                        inv.routed_gate_policy.maximum, inv.execution.routed_gate, H,
                        inv.intermediate_shard_runtime);
                    if (__builtin_expect(!pair.local_native || (!pair.gate.ready && !pair.up.ready), 0))
                    {
                        if (tid < 128u && (col_tile + tid) < F)
                        {
                            asGlobal(routed_gate_partials)[std::size_t(t0) * F + col_tile + tid] = 0.0f;
                            if (cnt > 1u) asGlobal(routed_gate_partials)[std::size_t(t1) * F + col_tile + tid] = 0.0f;
                            if (cnt > 2u) asGlobal(routed_gate_partials)[std::size_t(t2) * F + col_tile + tid] = 0.0f;
                            if (cnt > 3u) asGlobal(routed_gate_partials)[std::size_t(t3) * F + col_tile + tid] = 0.0f;
                        }
                        continue;
                    }

                    const FastPhaseProjection &g_rec = pair.gate;
                    const FastPhaseProjection &u_rec = pair.up;
                    if constexpr (!AllowExpanded)
                    {
                        if constexpr (GateCB == UpCB)
                        {
                            if (__builtin_expect(!g_rec.ready || !u_rec.ready ||
                                                 g_rec.codebook != GateCB || u_rec.codebook != GateCB, 0))
                                __builtin_trap();
                        }
                        else
                        {
                            const bool g_ok = (g_rec.codebook == GateCB || g_rec.codebook == UpCB);
                            const bool u_ok = (u_rec.codebook == GateCB || u_rec.codebook == UpCB);
                            if (__builtin_expect(!g_rec.ready || !u_rec.ready || !g_ok || !u_ok, 0))
                                __builtin_trap();
                        }
                    }

                    const bool is_up = (wave >= 2u);
                    const unsigned local_col = (wave & 1u) * 64u + lane;
                    const unsigned col = col_tile + local_col;
                    const FastPhaseProjection &rec = is_up ? u_rec : g_rec;
                    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                    if (col < F && waveUniform(rec.ready))
                    {
                        if (__builtin_expect(rec.codebook == GateCB, 1))
                        {
                            mgvCoalescedMultiRow<GateCB, false>(
                                decoder, rec, col, F, blocks_h, cnt,
                                q8_lds, blocks_h,
                                v0, v1, v2, v3);
                        }
                        else if constexpr (UpCB != GateCB)
                        {
                            if (rec.codebook == UpCB)
                                mgvCoalescedMultiRow<UpCB, false>(
                                    decoder, rec, col, F, blocks_h, cnt,
                                    q8_lds, blocks_h,
                                    v0, v1, v2, v3);
                            else
                                __builtin_trap();
                        }
                        else
                        {
                            __builtin_trap();
                        }
                    }
                    if (is_up && col < F)
                    {
                        up_stage[local_col] = v0;
                        if (cnt > 1u) up_stage[128u + local_col] = v1;
                        if (cnt > 2u) up_stage[256u + local_col] = v2;
                        if (cnt > 3u) up_stage[384u + local_col] = v3;
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (!is_up && col < F)
                    {
                        asGlobal(routed_gate_partials)[std::size_t(t0) * F + col] =
                            decode_equivalent::swigluValue(v0, up_stage[local_col]);
                        if (cnt > 1u)
                            asGlobal(routed_gate_partials)[std::size_t(t1) * F + col] =
                                decode_equivalent::swigluValue(v1, up_stage[128u + local_col]);
                        if (cnt > 2u)
                            asGlobal(routed_gate_partials)[std::size_t(t2) * F + col] =
                                decode_equivalent::swigluValue(v2, up_stage[256u + local_col]);
                        if (cnt > 3u)
                            asGlobal(routed_gate_partials)[std::size_t(t3) * F + col] =
                                decode_equivalent::swigluValue(v3, up_stage[384u + local_col]);
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
                }
                }
            }
            else
            {
                const unsigned tiles_per_task = (F + 15u) >> 4;
                const unsigned total_rt_tiles = local_count * tiles_per_task;
                const unsigned rt_chunk = (total_rt_tiles + gdim - 1u) / gdim;
                const unsigned rt_begin = bid * rt_chunk;
                const unsigned rt_end = min(total_rt_tiles, rt_begin + rt_chunk);
                int loaded_row = -1;
#pragma unroll 1
                for (unsigned tile_idx = rt_begin; tile_idx < rt_end; ++tile_idx)
                {
                    const unsigned task_i = tile_idx / tiles_per_task;
                    const unsigned col_tile = (tile_idx - task_i * tiles_per_task) * 16u;
                    const unsigned tile_cols = min(16u, F - col_tile);
                    const std::uint16_t packed_rs = waveUniform(shared.phase.tasks.local_row_slot[task_i]);
                    const unsigned row = packed_rs >> 8u;
                    const int expert = waveUniform(shared.phase.tasks.local_expert[task_i]);
                    if (__builtin_expect(expert < 0 || static_cast<unsigned>(expert) >= expert_count, 0))
                        __builtin_trap();

                    if (loaded_row != static_cast<int>(row))
                    {
                        mgvLoadMixedQ8RowToLds(hc_sc.mixed_q8, hc_sc.mixed_meta, row, H, tid, q8_lds);
                        loaded_row = static_cast<int>(row);
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }

                    const FastGateUpDescPair pair = mgvMakeGateUpDescPair<GateCB, AllowExpanded, UpCB>(
                        experts_table, local_mask, static_cast<unsigned>(expert),
                        inv.routed_gate_policy.maximum, inv.execution.routed_gate, H,
                        inv.intermediate_shard_runtime);
                    if (__builtin_expect(!pair.local_native || (!pair.gate.ready && !pair.up.ready), 0))
                    {
                        if (tid < tile_cols)
                            asGlobal(routed_gate_partials)[std::size_t(task_i) * F + col_tile + tid] = 0.0f;
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        continue;
                    }

                    const FastPhaseProjection &g_rec = pair.gate;
                    const FastPhaseProjection &u_rec = pair.up;
                    const unsigned wave_col = wave * 4u;
                    if (wave_col < tile_cols)
                    {
                        float gg = 0.0f, uu = 0.0f;
#pragma unroll 1
                        for (unsigned role = 0u; role < 2u; ++role)
                        {
                            const FastPhaseProjection &rec = (role == 0u) ? g_rec : u_rec;
                            const unsigned cur_lane = threadIdx.x & 63u;
                            const unsigned cur_local = wave_col + (cur_lane & 3u);
                            const unsigned cur_part = cur_lane >> 2;
                            const unsigned parts = waveUniform(rec.parts);
                            float val = 0.0f;
                            if (cur_local < tile_cols && waveUniform(rec.ready) && cur_part < parts)
                            {
                                const unsigned width = waveUniform(rec.partition_blocks);
                                const unsigned bf = cur_part * width;
                                const unsigned bl = (bf < blocks_h) ? min(blocks_h, bf + width) : bf;
                                val = fastPartitionDynamicLds(
                                    waveUniform(rec.codebook),
                                    asLds<const FastIQTablesLds>(&shared.iq_tables),
                                    waveUniform(rec.payload), waveUniform(rec.scales),
                                    waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                                    col_tile + cur_local, F, bf, bl, q8_lds);
                            }
                            const float folded = fastFoldFourColumns(val, parts, threadIdx.x & 63u);
                            if (role == 0u) gg = folded; else uu = folded;
                        }
                        const unsigned lane_out = threadIdx.x & 63u;
                        if (lane_out < 4u && (wave_col + lane_out) < tile_cols)
                        {
                            asGlobal(routed_gate_partials)[std::size_t(task_i) * F + col_tile + wave_col + lane_out] =
                                fastDynamicSwiglu(gg, uu);
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
        }
        grouped_verifier::gridBarrier(hc_sc.bar, gdim, barrier_phase);

        // =====================================================================
        // Phase 5: Expert-Grouped Multi-Row Direct Coalesced Down + Zero Remote/Tail
        // =====================================================================
        {
            auto d_q8 = asLds<FastQ8Block48>(dynamic_storage);
            const unsigned h_tiles = (H + 255u) >> 8;
            auto bank = asLds<const FastValidatedRuntimeBank>(&shared.bank);
            const DeviceMoEExpertDescriptorView *experts_table = waveUniform(bank->experts);
            const unsigned expert_count = waveUniform(bank->expert_count);
            const bool unweighted = waveUniform(inv.route_partials_unweighted);

            // Phase 5a: Expert-Grouped Active Local Routed Down
            // For Q8_0 (`DownCB == 19u`): 128 cols/CTA (32 cols/wave x 2 16B halves = 1024B coalesced
            // SLC double-buffered loads, 2x tile parallelism across all 108 CTAs).
            if (local_count > 0u)
            {
                if constexpr (DownCB == 19u)
                {
                    const unsigned h_tiles_128 = (H + 127u) >> 7;
                    const unsigned total_dn_tiles = group_count * h_tiles_128;
                    const unsigned hp = lane & 1u;
                    const unsigned col_in_cta = (wave << 5) | (lane >> 1);
                    int loaded_dn_grp = -1;
#pragma unroll 1
                    for (unsigned tile_idx = bid; tile_idx < total_dn_tiles; tile_idx += gdim)
                    {
                        const unsigned grp = tile_idx / h_tiles_128;
                        const unsigned col_base = (tile_idx - grp * h_tiles_128) << 7;
                        const unsigned g_start = waveUniform(static_cast<unsigned>(shared.phase.tasks.group_start[grp]));
                        const unsigned cnt = waveUniform(static_cast<unsigned>(shared.phase.tasks.group_len[grp]));
                        const unsigned t0 = waveUniform(static_cast<unsigned>(shared.phase.tasks.group_task[g_start]));
                        const unsigned t1 = (cnt > 1u) ? waveUniform(static_cast<unsigned>(shared.phase.tasks.group_task[g_start + 1u])) : t0;
                        const unsigned t2 = (cnt > 2u) ? waveUniform(static_cast<unsigned>(shared.phase.tasks.group_task[g_start + 2u])) : t0;
                        const unsigned t3 = (cnt > 3u) ? waveUniform(static_cast<unsigned>(shared.phase.tasks.group_task[g_start + 3u])) : t0;
                        if (loaded_dn_grp != static_cast<int>(grp))
                        {
                            if (loaded_dn_grp != -1) workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                            for (unsigned ri = 0u; ri < cnt; ++ri)
                            {
                                const unsigned ti = waveUniform(static_cast<unsigned>(shared.phase.tasks.group_task[g_start + ri]));
                                const auto *gp4 = reinterpret_cast<const float4 *>(routed_gate_partials + std::size_t(ti) * F);
                                for (unsigned quad = tid; quad < (F >> 2); quad += 256u)
                                    fastQuantizeFourLds(globalWeight<float4>(gp4 + quad), quad, d_q8 + ri * f_blocks);
                            }
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                            loaded_dn_grp = static_cast<int>(grp);
                        }
                        const int expert = waveUniform(shared.phase.tasks.local_expert[t0]);
                        if (__builtin_expect(expert < 0 || static_cast<unsigned>(expert) >= expert_count, 0))
                            __builtin_trap();
                        const FastPhaseProjection rec = makeFastProjectionDesc(
                            &experts_table[static_cast<unsigned>(expert)].down,
                            inv.routed_down_policy.maximum, inv.execution.routed_down, F);
                        const unsigned col = col_base + col_in_cta;
                        if (col < H)
                        {
                            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                            if (__builtin_expect(waveUniform(rec.ready), 1))
                            {
                                if (__builtin_expect(waveUniform(rec.codebook) != 19u, 0))
                                    __builtin_trap();
                                mgvQ8DownMultiRow128(
                                    rec, col, hp, H, f_blocks, cnt,
                                    d_q8, f_blocks,
                                    v0, v1, v2, v3);
                            }
                            if (hp == 0u)
                            {
                                const auto storeRoute = [&](unsigned ti, float val) {
                                    const std::uint16_t packed_rs = waveUniform(shared.phase.tasks.local_row_slot[ti]);
                                    const unsigned row = packed_rs >> 8u;
                                    const unsigned slot = packed_rs & 0xFFu;
                                    const float rw = waveUniform(shared.phase.tasks.local_weight[ti]);
                                    const float out_v = unweighted ? val : device_fp32_contract::multiply(rw, val);
                                    asGlobal(inv.route_contributions)[(std::size_t(row) * K + slot) * H + col] = out_v;
                                };
                                storeRoute(t0, v0);
                                if (cnt > 1u) storeRoute(t1, v1);
                                if (cnt > 2u) storeRoute(t2, v2);
                                if (cnt > 3u) storeRoute(t3, v3);
                            }
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
                else if constexpr (DownCB != kFastDynamicCodebook)
                {
                    const unsigned total_dn_tiles = group_count * h_tiles;
                    const unsigned dn_chunk = (total_dn_tiles + gdim - 1u) / gdim;
                    const unsigned dn_begin = bid * dn_chunk;
                    const unsigned dn_end = min(total_dn_tiles, dn_begin + dn_chunk);
                    int loaded_dn_grp = -1;
#pragma unroll 1
                    for (unsigned tile_idx = dn_begin; tile_idx < dn_end; ++tile_idx)
                    {
                        const unsigned grp = tile_idx / h_tiles;
                        const unsigned col_base = (tile_idx - grp * h_tiles) * 256u;
                        const unsigned g_start = waveUniform(static_cast<unsigned>(shared.phase.tasks.group_start[grp]));
                        const unsigned cnt = waveUniform(static_cast<unsigned>(shared.phase.tasks.group_len[grp]));
                        const unsigned t0 = waveUniform(static_cast<unsigned>(shared.phase.tasks.group_task[g_start]));
                        const unsigned t1 = (cnt > 1u) ? waveUniform(static_cast<unsigned>(shared.phase.tasks.group_task[g_start + 1u])) : t0;
                        const unsigned t2 = (cnt > 2u) ? waveUniform(static_cast<unsigned>(shared.phase.tasks.group_task[g_start + 2u])) : t0;
                        const unsigned t3 = (cnt > 3u) ? waveUniform(static_cast<unsigned>(shared.phase.tasks.group_task[g_start + 3u])) : t0;
                        if (loaded_dn_grp != static_cast<int>(grp))
                        {
                            if (loaded_dn_grp != -1) workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                            for (unsigned ri = 0u; ri < cnt; ++ri)
                            {
                                const unsigned ti = waveUniform(static_cast<unsigned>(shared.phase.tasks.group_task[g_start + ri]));
                                const auto *gp4 = reinterpret_cast<const float4 *>(routed_gate_partials + std::size_t(ti) * F);
                                for (unsigned quad = tid; quad < (F >> 2); quad += 256u)
                                    fastQuantizeFourLds(globalWeight<float4>(gp4 + quad), quad, d_q8 + ri * f_blocks);
                            }
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                            loaded_dn_grp = static_cast<int>(grp);
                        }
                        const int expert = waveUniform(shared.phase.tasks.local_expert[t0]);
                        if (__builtin_expect(expert < 0 || static_cast<unsigned>(expert) >= expert_count, 0))
                            __builtin_trap();
                        const FastPhaseProjection rec = makeFastProjectionDesc(
                            &experts_table[static_cast<unsigned>(expert)].down,
                            inv.routed_down_policy.maximum, inv.execution.routed_down, F);
                        const unsigned col = col_base + tid;
                        if (col < H)
                        {
                            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                            if (__builtin_expect(waveUniform(rec.ready), 1))
                            {
                                if (__builtin_expect(waveUniform(rec.codebook) != DownCB, 0))
                                    __builtin_trap();
                                mgvCoalescedMultiRow<DownCB, true>(
                                    decoder, rec, col, H, f_blocks, cnt,
                                    d_q8, f_blocks,
                                    v0, v1, v2, v3);
                            }
                            const auto storeRoute = [&](unsigned ti, float val) {
                                const std::uint16_t packed_rs = waveUniform(shared.phase.tasks.local_row_slot[ti]);
                                const unsigned row = packed_rs >> 8u;
                                const unsigned slot = packed_rs & 0xFFu;
                                const float rw = waveUniform(shared.phase.tasks.local_weight[ti]);
                                const float out_v = unweighted ? val : device_fp32_contract::multiply(rw, val);
                                asGlobal(inv.route_contributions)[(std::size_t(row) * K + slot) * H + col] = out_v;
                            };
                            storeRoute(t0, v0);
                            if (cnt > 1u) storeRoute(t1, v1);
                            if (cnt > 2u) storeRoute(t2, v2);
                            if (cnt > 3u) storeRoute(t3, v3);
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
                else
                {
                    const unsigned total_dn_tiles = local_count * h_tiles;
                    const unsigned dn_chunk = (total_dn_tiles + gdim - 1u) / gdim;
                    const unsigned dn_begin = bid * dn_chunk;
                    const unsigned dn_end = min(total_dn_tiles, dn_begin + dn_chunk);
                    int loaded_task = -1;
#pragma unroll 1
                    for (unsigned tile_idx = dn_begin; tile_idx < dn_end; ++tile_idx)
                    {
                        const unsigned task_i = tile_idx / h_tiles;
                        const unsigned col_base = (tile_idx - task_i * h_tiles) * 256u;
                        if (loaded_task != static_cast<int>(task_i))
                        {
                            const auto *gp4 = reinterpret_cast<const float4 *>(routed_gate_partials + std::size_t(task_i) * F);
                            for (unsigned quad = tid; quad < (F >> 2); quad += 256u)
                                fastQuantizeFourLds(globalWeight<float4>(gp4 + quad), quad, d_q8);
                            loaded_task = static_cast<int>(task_i);
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        }
                        const std::uint16_t packed_rs = waveUniform(shared.phase.tasks.local_row_slot[task_i]);
                        const unsigned row = packed_rs >> 8u;
                        const unsigned slot = packed_rs & 0xFFu;
                        const int expert = waveUniform(shared.phase.tasks.local_expert[task_i]);
                        const float rw = waveUniform(shared.phase.tasks.local_weight[task_i]);
                        if (__builtin_expect(expert < 0 || static_cast<unsigned>(expert) >= expert_count, 0))
                            __builtin_trap();
                        const FastPhaseProjection rec = makeFastProjectionDesc(
                            &experts_table[static_cast<unsigned>(expert)].down,
                            inv.routed_down_policy.maximum, inv.execution.routed_down, F);
                        const unsigned col = col_base + tid;
                        if (col < H)
                        {
                            float out_val = 0.0f;
                            if (__builtin_expect(waveUniform(rec.ready), 1))
                            {
                                const float val = fastDownRowDynamicLds(
                                    waveUniform(rec.codebook), asLds<const FastIQTablesLds>(&shared.iq_tables),
                                    waveUniform(rec.payload), waveUniform(rec.scales),
                                    waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                                    col, H, f_blocks, waveUniform(rec.parts), waveUniform(rec.partition_blocks), d_q8);
                                out_val = unweighted ? val : device_fp32_contract::multiply(rw, val);
                            }
                            asGlobal(inv.route_contributions)[(std::size_t(row) * K + slot) * H + col] = out_val;
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                }
            }

            // Phase 5b: Multi-Row Shared Expert Down
            if (live > 0u)
            {
                const FastPhaseProjection rec = makeFastProjectionDescFromValue(
                    inv.shared_down, inv.shared_down_policy.maximum, inv.execution.shared_down, S);
                if constexpr (SharedDownCB == 19u)
                {
                    if (__builtin_expect(rec.ready && waveUniform(rec.codebook) != 19u, 0))
                        __builtin_trap();
                    const unsigned h_tiles_128 = (H + 127u) >> 7;
                    const unsigned sh_dn_groups = (live + max_ds_rows - 1u) / max_ds_rows;
                    const unsigned total_sh_dn_tiles = sh_dn_groups * h_tiles_128;
                    const unsigned rt_dn_off = (group_count * ((DownCB == 19u) ? h_tiles_128 : h_tiles)) % gdim;
                    const unsigned sh_dn_bid = (bid >= rt_dn_off) ? (bid - rt_dn_off) : (bid + gdim - rt_dn_off);
                    const unsigned hp = lane & 1u;
                    const unsigned col_in_cta = (wave << 5) | (lane >> 1);
                    int loaded_sh_grp = -1;
#pragma unroll 1
                    for (unsigned tile_idx = sh_dn_bid; tile_idx < total_sh_dn_tiles; tile_idx += gdim)
                    {
                        const unsigned grp = tile_idx / h_tiles_128;
                        const unsigned col_base = (tile_idx - grp * h_tiles_128) << 7;
                        const unsigned r_base = grp * max_ds_rows;
                        const unsigned cnt = min(max_ds_rows, live - r_base);
                        if (loaded_sh_grp != static_cast<int>(grp))
                        {
                            if (loaded_sh_grp != -1) workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                            for (unsigned ri = 0u; ri < cnt; ++ri)
                            {
                                const auto *gp4 = reinterpret_cast<const float4 *>(shared_gate_partials + std::size_t(r_base + ri) * S);
                                for (unsigned quad = tid; quad < (S >> 2); quad += 256u)
                                    fastQuantizeFourLds(globalWeight<float4>(gp4 + quad), quad, d_q8 + ri * s_blocks);
                            }
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                            loaded_sh_grp = static_cast<int>(grp);
                        }
                        const unsigned col = col_base + col_in_cta;
                        if (col < H)
                        {
                            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                            if (__builtin_expect(waveUniform(rec.ready), 1))
                            {
                                mgvQ8DownMultiRow128(
                                    rec, col, hp, H, s_blocks, cnt,
                                    d_q8, s_blocks,
                                    v0, v1, v2, v3);
                            }
                            if (hp == 0u)
                            {
                                asGlobal(inv.shared_output)[std::size_t(r_base) * H + col] = v0;
                                if (cnt > 1u) asGlobal(inv.shared_output)[std::size_t(r_base + 1u) * H + col] = v1;
                                if (cnt > 2u) asGlobal(inv.shared_output)[std::size_t(r_base + 2u) * H + col] = v2;
                                if (cnt > 3u) asGlobal(inv.shared_output)[std::size_t(r_base + 3u) * H + col] = v3;
                            }
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
                else if constexpr (SharedDownCB != kFastDynamicCodebook)
                {
                    if (__builtin_expect(rec.ready && waveUniform(rec.codebook) != SharedDownCB, 0))
                        __builtin_trap();
                    const unsigned sh_dn_groups = (live + max_ds_rows - 1u) / max_ds_rows;
                    const unsigned total_sh_dn_tiles = sh_dn_groups * h_tiles;
                    // Offset Shared Down past Routed Down tiles so idle CTAs overlap Shared Down with Routed Down!
                    const unsigned rt_dn_off = (group_count * h_tiles) % gdim;
                    const unsigned sh_dn_bid = (bid >= rt_dn_off) ? (bid - rt_dn_off) : (bid + gdim - rt_dn_off);
                    const unsigned sh_dn_chunk = (total_sh_dn_tiles + gdim - 1u) / gdim;
                    const unsigned sh_dn_begin = sh_dn_bid * sh_dn_chunk;
                    const unsigned sh_dn_end = min(total_sh_dn_tiles, sh_dn_begin + sh_dn_chunk);
                    int loaded_sh_grp = -1;
#pragma unroll 1
                    for (unsigned tile_idx = sh_dn_begin; tile_idx < sh_dn_end; ++tile_idx)
                    {
                        const unsigned grp = tile_idx / h_tiles;
                        const unsigned col_base = (tile_idx - grp * h_tiles) * 256u;
                        const unsigned r_base = grp * max_ds_rows;
                        const unsigned cnt = min(max_ds_rows, live - r_base);
                        if (loaded_sh_grp != static_cast<int>(grp))
                        {
                            if (loaded_sh_grp != -1) workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                            for (unsigned ri = 0u; ri < cnt; ++ri)
                            {
                                const auto *gp4 = reinterpret_cast<const float4 *>(shared_gate_partials + std::size_t(r_base + ri) * S);
                                for (unsigned quad = tid; quad < (S >> 2); quad += 256u)
                                    fastQuantizeFourLds(globalWeight<float4>(gp4 + quad), quad, d_q8 + ri * s_blocks);
                            }
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                            loaded_sh_grp = static_cast<int>(grp);
                        }
                        const unsigned col = col_base + tid;
                        if (col < H)
                        {
                            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                            if (__builtin_expect(waveUniform(rec.ready), 1))
                            {
                                mgvCoalescedMultiRow<SharedDownCB, true>(
                                    decoder, rec, col, H, s_blocks, cnt,
                                    d_q8, s_blocks,
                                    v0, v1, v2, v3);
                            }
                            asGlobal(inv.shared_output)[std::size_t(r_base) * H + col] = v0;
                            if (cnt > 1u) asGlobal(inv.shared_output)[std::size_t(r_base + 1u) * H + col] = v1;
                            if (cnt > 2u) asGlobal(inv.shared_output)[std::size_t(r_base + 2u) * H + col] = v2;
                            if (cnt > 3u) asGlobal(inv.shared_output)[std::size_t(r_base + 3u) * H + col] = v3;
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
                else
                {
                    const unsigned total_sh_dn_tiles = live * h_tiles;
                    const unsigned sh_dn_chunk = (total_sh_dn_tiles + gdim - 1u) / gdim;
                    const unsigned sh_dn_begin = bid * sh_dn_chunk;
                    const unsigned sh_dn_end = min(total_sh_dn_tiles, sh_dn_begin + sh_dn_chunk);
                    int loaded_sh_row = -1;
#pragma unroll 1
                    for (unsigned tile_idx = sh_dn_begin; tile_idx < sh_dn_end; ++tile_idx)
                    {
                        const unsigned row = tile_idx / h_tiles;
                        const unsigned col_base = (tile_idx - row * h_tiles) * 256u;
                        if (loaded_sh_row != static_cast<int>(row))
                        {
                            const auto *gp4 = reinterpret_cast<const float4 *>(shared_gate_partials + std::size_t(row) * S);
                            for (unsigned quad = tid; quad < (S >> 2); quad += 256u)
                                fastQuantizeFourLds(globalWeight<float4>(gp4 + quad), quad, d_q8);
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                            loaded_sh_row = static_cast<int>(row);
                        }
                        const unsigned col = col_base + tid;
                        if (col < H)
                        {
                            float out_val = 0.0f;
                            if (__builtin_expect(waveUniform(rec.ready), 1))
                            {
                                out_val = fastDownRowDynamicLds(
                                    waveUniform(rec.codebook),
                                    asLds<const FastIQTablesLds>(&shared.iq_tables),
                                    waveUniform(rec.payload), waveUniform(rec.scales),
                                    waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                                    col, H, s_blocks, waveUniform(rec.parts), waveUniform(rec.partition_blocks), d_q8);
                            }
                            asGlobal(inv.shared_output)[std::size_t(row) * H + col] = out_val;
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                }
            }

            // Phase 5c: Zero remote slots (`route_contributions`) and inactive tail rows (`live..cap-1`)
            if (remote_count > 0u)
            {
                const std::size_t total_rem_elems = std::size_t(remote_count) * H;
                for (std::size_t idx = std::size_t(bid) * 256u + tid; idx < total_rem_elems; idx += std::size_t(gdim) * 256u)
                {
                    const unsigned rem_i = static_cast<unsigned>(idx / H);
                    const unsigned col = static_cast<unsigned>(idx - std::size_t(rem_i) * H);
                    const std::uint16_t packed_rs = shared.phase.tasks.remote_row_slot[rem_i];
                    const unsigned row = packed_rs >> 8u;
                    const unsigned slot = packed_rs & 0xFFu;
                    asGlobal(inv.route_contributions)[(std::size_t(row) * K + slot) * H + col] = 0.0f;
                }
            }
            if (live < cap)
            {
                const std::size_t tail_rc_base = std::size_t(live) * K * H;
                const std::size_t tail_rc_elems = std::size_t(cap - live) * K * H;
                for (std::size_t idx = std::size_t(bid) * 256u + tid; idx < tail_rc_elems; idx += std::size_t(gdim) * 256u)
                    asGlobal(inv.route_contributions)[tail_rc_base + idx] = 0.0f;
                const std::size_t tail_sh_base = std::size_t(live) * H;
                const std::size_t tail_sh_elems = std::size_t(cap - live) * H;
                for (std::size_t idx = std::size_t(bid) * 256u + tid; idx < tail_sh_elems; idx += std::size_t(gdim) * 256u)
                    asGlobal(inv.shared_output)[tail_sh_base + idx] = 0.0f;
            }
        }
    }

} // namespace llaminar2::rocm::fast_full_hc_ffn
