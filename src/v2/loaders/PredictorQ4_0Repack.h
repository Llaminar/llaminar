/**
 * @file PredictorQ4_0Repack.h
 * @brief Exact block-wise `Q8_0 -> Q4_0` repacker for Track 77 Lever C (`blk.48` predictor weights).
 *
 * Converts 32-weight `Q8_0Block` (`34 B`) payloads into 32-weight `Q4_0Block` (`18 B`) payloads
 * once at model load / window read using a 3-iteration alternating L2-optimal scale fit.
 *
 * Invariants:
 *   - Block size is identical (`32` elements/block) for `Q8_0` and `Q4_0`, so every row,
 *     column, and expert TP shard boundary remains 1-to-1 aligned with zero padding change.
 *   - Nibble packing matches `Q4_0Tensor` (`lo = elements [0..15] + 8`, `hi = elements [16..31] + 8`).
 *   - Scoped strictly to consumed external predictor (`blk.<main_layers>.*`) `Q8_0` tensors;
 *     main target trunk layers (`blk.0..47`), embeddings, and `output.weight` are never touched.
 *   - Zero co-resident GPU VRAM peak: transcoding occurs on CPU directly from the mmap'd
 *     source window before GPU upload/packing.
 */

#pragma once

#include "../tensors/BlockStructures.h"
#include "../tensors/FP16Utils.h"
#include "../utils/OpenMPUtils.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace llaminar2
{
    /** @brief Exact byte size of `num_elements` quantized in `Q4_0` (32 elements / 18 B block). */
    [[nodiscard]] constexpr std::size_t predictorQ4_0ByteSize(std::size_t num_elements) noexcept
    {
        return (num_elements / Q4_0Block::BLOCK_SIZE) * sizeof(Q4_0Block);
    }

    /**
     * @brief Transcode one 32-weight `Q8_0Block` (`34 B`) to one L2-fitted `Q4_0Block` (`18 B`).
     *
     * Runs 3 alternating L2-minimization iterations (`u_i = clamp(round(q_i / alpha), -8, 7)`,
     * `alpha = dot(q, u) / dot(u, u)`) directly in scale-free `q8` coordinates, then multiplies
     * by `fp16_to_fp32(src.d)` once into `dst.d`. Zero blocks emit `d = 0` and all nibbles `8`.
     */
    inline void transcodeQ8_0BlockToQ4_0(const Q8_0Block &src, Q4_0Block &dst) noexcept
    {
        const float d_q8 = fp16_to_fp32(src.d);
        int amax = 0;
        for (int i = 0; i < 32; ++i)
        {
            const int v = static_cast<int>(src.qs[i]);
            const int av = v < 0 ? -v : v;
            if (av > amax)
                amax = av;
        }

        if (amax == 0 || !std::isfinite(d_q8) || d_q8 == 0.0f)
        {
            dst.d = 0u;
            std::memset(dst.qs, 0x88, sizeof(dst.qs));
            return;
        }

        float qf[32];
        for (int i = 0; i < 32; ++i)
            qf[i] = static_cast<float>(src.qs[i]);

        // Initial scale from symmetric range [-8, 7] followed by 3 L2-optimal alternating steps.
        float alpha = static_cast<float>(amax) / 7.5f;
        int8_t u[32];
        for (int iter = 0; iter < 3; ++iter)
        {
            const float inv_alpha = 1.0f / alpha;
            float num = 0.0f;
            float den = 0.0f;
            for (int i = 0; i < 32; ++i)
            {
                const int qi = std::clamp(static_cast<int>(std::nearbyint(qf[i] * inv_alpha)), -8, 7);
                u[i] = static_cast<int8_t>(qi);
                const float uf = static_cast<float>(qi);
                num += qf[i] * uf;
                den += uf * uf;
            }
            if (!(den > 0.0f) || !(num > 0.0f))
                break;
            alpha = num / den;
        }

        // Final quantization with the converged FP16-representable scale.
        const float final_d = alpha * d_q8;
        dst.d = fp32_to_fp16(final_d);
        const float quant_d = fp16_to_fp32(dst.d);
        const float inv_eff_alpha = (quant_d != 0.0f && std::isfinite(quant_d))
                                        ? (d_q8 / quant_d)
                                        : (1.0f / alpha);

        for (int j = 0; j < 16; ++j)
        {
            const int lo = std::clamp(static_cast<int>(std::nearbyint(qf[j] * inv_eff_alpha)), -8, 7) + 8;
            const int hi = std::clamp(static_cast<int>(std::nearbyint(qf[16 + j] * inv_eff_alpha)), -8, 7) + 8;
            dst.qs[j] = static_cast<std::uint8_t>((lo & 0x0F) | ((hi & 0x0F) << 4));
        }
    }

    /**
     * @brief Transcode `num_blocks` contiguous `Q8_0Block`s into `Q4_0Block`s.
     *
     * Uses `OMP_WORKSHARE_REGION` on large matrices (`>= 4096` blocks) so repacking the full
     * `2.67 GB` `blk.48` routed-expert bank finishes in `< 0.25 s` at startup while staying
     * safe when called from inside or outside an outer OpenMP team.
     */
    inline void transcodeQ8_0BlocksToQ4_0(
        const Q8_0Block *src,
        Q4_0Block *dst,
        std::size_t num_blocks) noexcept
    {
        if (!src || !dst || num_blocks == 0u)
            return;

        if (num_blocks < 4096u || omp_in_parallel())
        {
            for (std::size_t i = 0; i < num_blocks; ++i)
                transcodeQ8_0BlockToQ4_0(src[i], dst[i]);
            return;
        }

        const auto n = static_cast<std::ptrdiff_t>(num_blocks);
        auto do_work = [&]()
        {
#pragma omp for schedule(static)
            for (std::ptrdiff_t i = 0; i < n; ++i)
            {
                transcodeQ8_0BlockToQ4_0(src[static_cast<std::size_t>(i)],
                                         dst[static_cast<std::size_t>(i)]);
            }
        };
        OMP_WORKSHARE_REGION(do_work);
    }

} // namespace llaminar2
