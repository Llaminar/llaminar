/**
 * @file CUDACooperativeWeightDecode.cuh
 * @brief Reusable 32-lane warp-cooperative B-fragment weight decoder for all 19 NativeQuantised codebooks.
 *
 * Each warp owns an 8-column x 32-byte (`m16n8k32` B-operand) tile in shared memory.
 * Four adjacent lanes (`group = lane & 3`) cooperate on each output column (`local_col = lane >> 2`),
 * keeping all 32 lanes 100% active across every NativeQuantised codebook with zero spills and
 * exact byte-for-byte equivalence to `decode_groups_vec<CB>`.
 */
#pragma once

#include "CUDANativeQuantisedDecodeCommon.cuh"

#include <cstdint>

namespace llaminar2::cuda_native_quantised
{
    /**
     * @brief Decode an 8-column x 32-byte signed-INT8 B fragment cooperatively across all 32 lanes.
     * @tparam CodebookId Compile-time NativeQuantised physical codebook id.
     * @param d_payload Device payload base for this matrix.
     * @param shared_warp_weights 256-byte (8 x 32B) 16B-aligned warp-private shared destination.
     * @param block K32 quantization block index.
     * @param N Matrix output column width.
     * @param column_base First output column owned by this warp.
     * @param lane Lane index in [0, 32).
     */
    template <uint8_t CodebookId>
    __device__ __forceinline__ void decodeMmaBFragment32Lane(
        const uint8_t *__restrict__ d_payload,
        int8_t *__restrict__ shared_warp_weights,
        int block,
        int N,
        int column_base,
        int lane)
    {
        constexpr int kQuantBlock = 32;
        constexpr int kPayloadBytes = CodebookTraits<CodebookId>::payload_bytes;
        const int local_column = lane >> 2;
        const int group = lane & 3;
        const int column = column_base + local_column;
        const bool valid_col = column < N;
        const uint8_t *payload = valid_col
            ? (d_payload + (static_cast<size_t>(block) * N + column) * kPayloadBytes)
            : nullptr;

        if constexpr (CodebookId == 19)
        {
            // 16-lane 128-bit int4 copy (LDG.E.128 + STS.128): half the load/store ops of uint64_t.
            if (lane < 16)
            {
                const int col16 = lane >> 1;
                const int half = lane & 1;
                const int gcol = column_base + col16;
                const int4 v = (gcol < N)
                    ? reinterpret_cast<const int4 *>(
                          d_payload + (static_cast<size_t>(block) * N + gcol) * kPayloadBytes)[half]
                    : make_int4(0, 0, 0, 0);
                reinterpret_cast<int4 *>(shared_warp_weights + col16 * kQuantBlock)[half] = v;
            }
        }
        else if constexpr (CodebookId == 0 || CodebookId == 5 || CodebookTraits<CodebookId>::is_nibble_lut)
        {
            uint32_t low = 0u, high = 0u;
            if (valid_col)
            {
                const uint32_t raw = reinterpret_cast<const uint32_t *>(payload)[group];
                if constexpr (CodebookId == 0)
                {
                    low = __vsub4(raw & 0x0F0F0F0Fu, 0x08080808u);
                    high = __vsub4((raw >> 4) & 0x0F0F0F0Fu, 0x08080808u);
                }
                else if constexpr (CodebookId == 5)
                {
                    low = raw & 0x0F0F0F0Fu;
                    high = (raw >> 4) & 0x0F0F0F0Fu;
                }
                else
                {
                    nibble_lut_decode_word<CodebookId>(raw, low, high);
                }
            }
            uint32_t *column_groups = reinterpret_cast<uint32_t *>(
                shared_warp_weights + local_column * kQuantBlock);
            column_groups[group] = low;
            column_groups[group + 4] = high;
        }
        else if constexpr (CodebookId == 6 || CodebookId == 7)
        {
            uint32_t low = 0u, high = 0u;
            if (valid_col)
            {
                const auto *p32 = reinterpret_cast<const uint32_t *>(payload);
                const uint32_t raw = p32[group];
                const uint32_t qh = p32[4];
                const uint32_t hb_lo = ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (group * 4)) & 0xFu);
                const uint32_t hb_hi = ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (group * 4 + 16)) & 0xFu);
                low = (raw & 0x0F0F0F0Fu) | hb_lo;
                high = ((raw >> 4) & 0x0F0F0F0Fu) | hb_hi;
                if constexpr (CodebookId == 6)
                {
                    low = centered_sub_16(low);
                    high = centered_sub_16(high);
                }
            }
            uint32_t *column_groups = reinterpret_cast<uint32_t *>(
                shared_warp_weights + local_column * kQuantBlock);
            column_groups[group] = low;
            column_groups[group + 4] = high;
        }
        else if constexpr (CodebookId == 8)
        {
            uint32_t low = 0u, high = 0u;
            if (valid_col)
            {
                const uint32_t raw = reinterpret_cast<const uint32_t *>(payload)[group];
                const uint32_t qhl = payload[16 + group];
                const uint32_t qhh = payload[20 + group];
                const uint32_t hb_lo = ((qhl & 0x03u) << 4) | ((qhl & 0x0Cu) << 10) |
                                       ((qhl & 0x30u) << 16) | ((qhl & 0xC0u) << 22);
                const uint32_t hb_hi = ((qhh & 0x03u) << 4) | ((qhh & 0x0Cu) << 10) |
                                       ((qhh & 0x30u) << 16) | ((qhh & 0xC0u) << 22);
                low = __vsub4((raw & 0x0F0F0F0Fu) | hb_lo, 0x20202020u);
                high = __vsub4(((raw >> 4) & 0x0F0F0F0Fu) | hb_hi, 0x20202020u);
            }
            uint32_t *column_groups = reinterpret_cast<uint32_t *>(
                shared_warp_weights + local_column * kQuantBlock);
            column_groups[group] = low;
            column_groups[group + 4] = high;
        }
        else if constexpr (CodebookId == 9)
        {
            uint32_t low = 0u, high = 0u;
            if (valid_col)
            {
                const auto *p32 = reinterpret_cast<const uint32_t *>(payload);
                const uint32_t raw_lo = p32[0];
                const uint32_t raw_hi = p32[1];
                const uint32_t hbits = p32[2];
                low = centered_sub_4(((raw_lo >> (group * 2)) & 0x03030303u) |
                    q3k_highbit_pack((hbits >> (group * 4)) & 0xFu));
                high = centered_sub_4(((raw_hi >> (group * 2)) & 0x03030303u) |
                    q3k_highbit_pack((hbits >> (16 + group * 4)) & 0xFu));
            }
            uint32_t *column_groups = reinterpret_cast<uint32_t *>(
                shared_warp_weights + local_column * kQuantBlock);
            column_groups[group] = low;
            column_groups[group + 4] = high;
        }
        else if constexpr (CodebookId == 10)
        {
            uint32_t low = 0u, high = 0u;
            if (valid_col)
            {
                const auto *p32 = reinterpret_cast<const uint32_t *>(payload);
                low = (p32[0] >> (group * 2)) & 0x03030303u;
                high = (p32[1] >> (group * 2)) & 0x03030303u;
            }
            uint32_t *column_groups = reinterpret_cast<uint32_t *>(
                shared_warp_weights + local_column * kQuantBlock);
            column_groups[group] = low;
            column_groups[group + 4] = high;
        }
        else if constexpr (CodebookId == 11 || CodebookId == 12)
        {
            constexpr int kSignBase = (CodebookId == 11) ? 9 : 8;
            uint64_t packed = 0u;
            if (valid_col)
            {
                const int g0 = group * 2;
                const int g1 = g0 + 1;
                int idx0 = static_cast<int>(payload[g0]);
                int idx1 = static_cast<int>(payload[g1]);
                if constexpr (CodebookId == 11)
                {
                    const uint8_t qh = payload[8];
                    idx0 |= static_cast<int>((qh >> g0) & 1u) << 8;
                    idx1 |= static_cast<int>((qh >> g1) & 1u) << 8;
                }
                const uint32_t grid0 = iq3_grid_lookup<CodebookId>(idx0);
                const uint32_t grid1 = iq3_grid_lookup<CodebookId>(idx1);
                uint8_t signs = payload[kSignBase + group];
                if constexpr (CodebookId == 12)
                    signs = static_cast<uint8_t>((signs & 0x7Fu) | ((__popc(signs & 0x7Fu) & 1u) << 7));
                const uint32_t w0 = iq_apply_signs_4(grid0, signs & 0x0Fu);
                const uint32_t w1 = iq_apply_signs_4(grid1, signs >> 4);
                packed = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1) << 32);
            }
            *reinterpret_cast<uint64_t *>(
                shared_warp_weights + local_column * kQuantBlock + group * sizeof(uint64_t)) = packed;
        }
        else if constexpr (CodebookId == 13 || CodebookId == 14 || CodebookId == 15)
        {
            constexpr int kSignBase = (CodebookId == 15) ? 4 : 5;
            uint64_t signed_grid = 0u;
            if (valid_col)
            {
                int index = static_cast<int>(payload[group]);
                if constexpr (CodebookId == 13)
                    index |= static_cast<int>((payload[4] >> (2 * group)) & 0x3u) << 8;
                else if constexpr (CodebookId == 14)
                    index |= static_cast<int>((payload[4] >> group) & 0x1u) << 8;
                const uint64_t grid = iq2_grid_lookup<CodebookId>(index);
                uint8_t signs = payload[kSignBase + group];
                if constexpr (CodebookId == 14 || CodebookId == 15)
                    signs = static_cast<uint8_t>((signs & 0x7Fu) | ((__popc(signs & 0x7Fu) & 1u) << 7));
                const uint32_t low = iq_apply_signs_4(static_cast<uint32_t>(grid), signs & 0x0Fu);
                const uint32_t high = iq_apply_signs_4(static_cast<uint32_t>(grid >> 32), signs >> 4);
                signed_grid = static_cast<uint64_t>(low) | (static_cast<uint64_t>(high) << 32);
            }
            *reinterpret_cast<uint64_t *>(
                shared_warp_weights + local_column * kQuantBlock + group * sizeof(uint64_t)) = signed_grid;
        }
        else if constexpr (CodebookId == 16 || CodebookId == 17)
        {
            uint64_t grid8 = 0u;
            if (valid_col)
            {
                const uint16_t qh = static_cast<uint16_t>(payload[4]) |
                                    (static_cast<uint16_t>(payload[5]) << 8);
                constexpr int kShiftStep = (CodebookId == 16) ? 3 : 4;
                const int idx = static_cast<int>(payload[group]) |
                                (static_cast<int>((qh >> (kShiftStep * group)) & 0x7u) << 8);
                grid8 = iq1_grid_lookup(idx);
            }
            *reinterpret_cast<uint64_t *>(
                shared_warp_weights + local_column * kQuantBlock + group * sizeof(uint64_t)) = grid8;
        }
        else if constexpr (CodebookId == ::llaminar2::kNativeQuantisedQ2_0Codebook)
        {
            uint64_t packed = 0u;
            if (valid_col)
            {
                const uint16_t b2 = reinterpret_cast<const uint16_t *>(payload)[group];
                const uint32_t b0 = b2 & 0xFFu;
                const uint32_t b1 = b2 >> 8;
                const uint32_t u0 = (b0 & 0x03u) | ((b0 & 0x0Cu) << 6) | ((b0 & 0x30u) << 12) | ((b0 & 0xC0u) << 18);
                const uint32_t u1 = (b1 & 0x03u) | ((b1 & 0x0Cu) << 6) | ((b1 & 0x30u) << 12) | ((b1 & 0xC0u) << 18);
                const uint32_t w0 = (u0 + 0x7F7F7F7Fu) ^ 0x80808080u;
                const uint32_t w1 = (u1 + 0x7F7F7F7Fu) ^ 0x80808080u;
                packed = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1) << 32);
            }
            *reinterpret_cast<uint64_t *>(
                shared_warp_weights + local_column * kQuantBlock + group * sizeof(uint64_t)) = packed;
        }
        else if (lane < 8)
        {
            int32_t packed_groups[8] = {};
            const int col_s = column_base + lane;
            if (col_s < N)
            {
                const size_t linear = static_cast<size_t>(block) * N + col_s;
                decode_groups_vec<CodebookId>(d_payload + linear * kPayloadBytes, packed_groups);
            }
            *reinterpret_cast<int4 *>(shared_warp_weights + lane * kQuantBlock) =
                make_int4(packed_groups[0], packed_groups[1], packed_groups[2], packed_groups[3]);
            *reinterpret_cast<int4 *>(shared_warp_weights + lane * kQuantBlock + sizeof(int4)) =
                make_int4(packed_groups[4], packed_groups[5], packed_groups[6], packed_groups[7]);
        }
    }
} // namespace llaminar2::cuda_native_quantised
