#pragma once
/** @file CUDADeepSeekV4PrefillHCWriteMix.cuh
 * @brief Attention HC write and FFN mixer of a BF16 trunk in one pass over the residual streams.
 *
 * Two passes with a grid join between them read the 32 KB of a trunk row twice. Here a tile owns 128 rows and
 * 2,048 columns of all four streams, which is exactly four of the mixer's eight K2048 partitions. Each new
 * column block goes to global memory and, through shared memory, straight into the mixer products.
 *
 * Arithmetic is that of the two passes: hc_row::writeBF16()'s FP32 chain with one rounding, then for every
 * ascending K16 step the products with the leading value and with the residual of the weight, and the partitions
 * added in ascending order. A stored BF16 stream has no residual of its own. HCWriteMixReplay compares every bit.
 */
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM90_ALL)
#error "The joint HC pass issues sm_90a tensor instructions: compile this unit for compute_90a only"
#endif
#include "CUDADeepSeekV4PrefillHCMixerCompensated.cuh"
#include "CUDADeepSeekV4PrefillHCReadWarp.cuh"

namespace llaminar2::deepseek4::cuda::post_attention::hc_write_mix
{
    constexpr unsigned kK = 32, kN = 24, kHalf = 2048, kLanes = 128, kStreams = 4, kReduction = 16384, kPartitions = 8;

    /** @brief One block of 32 columns for 128 rows and the matching mixer weights, both in 64-byte rows (SW64). */
    struct Stage
    {
        std::uint16_t a[2][kStreams][64][kK]; ///< [64-row half][stream][row][column]
        std::uint16_t b[kStreams][2][kN][kK]; ///< [stream][leading value, residual][output][column]
    };
    /** @brief One stage is filled while the products of the other one still read it. */
    struct Bank
    {
        Stage stage[2];
    };
    static_assert(sizeof(Stage) % 512u == 0u);

    /** @brief SW64 xors address bits 4-5 with bits 7-8: two neighbouring 64-byte rows share one pattern. */
    __device__ __forceinline__ unsigned swizzle(unsigned chunk, unsigned row) { return chunk ^ ((row >> 1u) & 3u); }

    /** @brief The old streams and the compact attention block of one 8-column word. */
    struct Word
    {
        uint4 block, stream[kStreams];
    };

    /** @brief The lane number, read where it is used: indices derived from it and hoisted out of the tile loop would occupy
     * registers next to the accumulators, also in the groups that never use them. */
    __device__ __forceinline__ unsigned freshLane()
    {
        unsigned thread;
        asm volatile("mov.u32 %0, %tid.x;" : "=r"(thread));
        return thread % kLanes;
    }

    /** @brief Word i (0 or 1) of a lane: 64 rows x 32 columns are 256 words. */
    __device__ __forceinline__ void place(unsigned lane, unsigned i, unsigned &row, unsigned &column)
    {
        const unsigned word = lane + kLanes * i;
        row = word / 4u;
        column = (word % 4u) * 8u;
    }

    __device__ __forceinline__ float4 widen4(uint2 w)
    {
        return make_float4(__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xffff0000u), __uint_as_float(w.y << 16),
            __uint_as_float(w.y & 0xffff0000u));
    }

    /** @brief Request a word of the block at @p d; rows past the last live one repeat it and are never published. */
    __device__ __forceinline__ Word request(const HCWriteArgs &h, bool block16, unsigned first, unsigned rows, unsigned d,
        unsigned i)
    {
        Word w;
        unsigned r, c;
        place(freshLane(), i, r, c);
        const std::size_t row = min(first + r, rows - 1u), at = row * hc_row::kHidden + d + c;
        w.block = block16 ? *reinterpret_cast<const uint4 *>(reinterpret_cast<const std::uint16_t *>(h.block) + at) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (unsigned s = 0; s < kStreams; ++s)
            w.stream[s] = *reinterpret_cast<const uint4 *>(hc_row::row16(h.trunk, row) + s * hc_row::kHidden + d + c);
        return w;
    }

    /** @brief Publish the new streams of a word to the trunk and to the stage. request() read every old stream of it. */
    __device__ __forceinline__ void write(const HCWriteArgs &h, bool block16, Stage &stage, unsigned half, unsigned first,
        unsigned rows, unsigned d, unsigned i, const Word &w)
    {
        unsigned r, c;
        place(freshLane(), i, r, c);
        const unsigned row = first + r;
        const std::size_t valid = min(row, rows - 1u);
        const bool live = row < rows;
        const float *post = h.post + valid * kStreams, *comb = h.comb + valid * kStreams * kStreams;
        // Half a word at a time: eight widened columns of every stream exceed the 168 registers of a 384-lane CTA.
        uint2 out[2][kStreams];
#pragma unroll
        for (unsigned p = 0; p < 2u; ++p)
        {
            const auto part = [&](const uint4 &v) {
                uint2 x = p ? make_uint2(v.z, v.w) : make_uint2(v.x, v.y);
                asm volatile("" : "+r"(x.x), "+r"(x.y) :: "memory"); // Widened here, not with the first half.
                return widen4(x);
            };
            const float4 x0 = part(w.stream[0]), x1 = part(w.stream[1]), x2 = part(w.stream[2]), x3 = part(w.stream[3]);
            // An FP32 block is read at its use: held ahead it would take twice the registers.
            const float4 b = block16 ? part(w.block)
                : *reinterpret_cast<const float4 *>(h.block + valid * hc_row::kHidden + d + c + 4u * p);
#pragma unroll
            for (unsigned k = 0; k < kStreams; ++k)
            {
                const auto chain = [&](float v, float e0, float e1, float e2, float e3) {
                    float y = post[k] * v;
                    y = fmaf(comb[k], e0, y);
                    y = fmaf(comb[4u + k], e1, y);
                    y = fmaf(comb[8u + k], e2, y);
                    return fmaf(comb[12u + k], e3, y);
                };
                const float y0 = chain(b.x, x0.x, x1.x, x2.x, x3.x), y1 = chain(b.y, x0.y, x1.y, x2.y, x3.y);
                const float y2 = chain(b.z, x0.z, x1.z, x2.z, x3.z), y3 = chain(b.w, x0.w, x1.w, x2.w, x3.w);
                out[p][k] = make_uint2(hc_row::roundPair(y0, y1), hc_row::roundPair(y2, y3));
            }
        }
#pragma unroll
        for (unsigned k = 0; k < kStreams; ++k)
        {
            uint4 v = make_uint4(out[0][k].x, out[0][k].y, out[1][k].x, out[1][k].y);
            if (live) *reinterpret_cast<uint4 *>(hc_row::row16(h.trunk, row) + k * hc_row::kHidden + d + c) = v;
            else v = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4 *>(&stage.a[half][k][r][swizzle(c / 8u, r) * 8u]) = v;
        }
    }

    /** @brief Six words of four weights per lane: 24 outputs x 32 columns x 4 streams. */
    __device__ __forceinline__ void requestWeights(const float *weights, unsigned d, float4 (&v)[6])
    {
        const unsigned own = freshLane();
#pragma unroll
        for (unsigned j = 0; j < 6u; ++j)
        {
            const unsigned i = own + kLanes * j, s = i / (kN * 8u), n = (i / 8u) % kN, q = i % 8u;
            v[j] = *reinterpret_cast<const float4 *>(weights + std::size_t(n) * kReduction + s * hc_row::kHidden + d + q * 4u);
        }
    }

    /** @brief Store the leading BF16 value of every weight and the BF16 value of its rounding error. */
    __device__ __forceinline__ void splitWeights(Stage &stage, const float4 (&v)[6])
    {
        const unsigned own = freshLane();
        const auto split = [](float a, float b) {
            const unsigned high = hc_row::roundPair(a, b);
            return make_uint2(high, hc_row::roundPair(__fsub_rn(a, __uint_as_float(high << 16)),
                __fsub_rn(b, __uint_as_float(high & 0xffff0000u))));
        };
#pragma unroll
        for (unsigned j = 0; j < 6u; ++j)
        {
            const unsigned i = own + kLanes * j, s = i / (kN * 8u), n = (i / 8u) % kN, q = i % 8u;
            const uint2 l = split(v[j].x, v[j].y), r = split(v[j].z, v[j].w);
            const unsigned at = swizzle(q / 2u, n) * 8u + (q & 1u) * 4u;
            *reinterpret_cast<uint2 *>(&stage.b[s][0][n][at]) = make_uint2(l.x, r.x);
            *reinterpret_cast<uint2 *>(&stage.b[s][1][n][at]) = make_uint2(l.y, r.y);
        }
    }

    /** @brief Operand descriptor of 64-byte rows in SW64: groups of eight rows are 512 bytes apart. */
    __device__ __forceinline__ std::uint64_t descriptor(unsigned at)
    {
        return std::uint64_t(at >> 4u) | (1ull << 16u) | (32ull << 32u) | (2ull << 62u);
    }

    /** @brief c[64][24] += a[64][16] * b[24][16]^T for the lanes of one warpgroup. */
    __device__ __forceinline__ void product(float (&c)[12], std::uint64_t a, std::uint64_t b)
    {
        asm volatile("{ .reg .pred p; setp.eq.b32 p, 0, 0;\n"
            "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, %12, %13, p, 1, 1, 0, 0; }"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]),
              "+f"(c[9]), "+f"(c[10]), "+f"(c[11])
            : "l"(a), "l"(b));
    }
    /** @brief Bind the asynchronous accumulators to program order. */
    __device__ __forceinline__ void hold(float (&c)[kStreams][12])
    {
#pragma unroll
        for (unsigned s = 0; s < kStreams; ++s)
#pragma unroll
            for (unsigned i = 0; i < 12u; ++i) asm volatile("" : "+f"(c[s][i]) :: "memory");
    }
    __device__ __forceinline__ void open(float (&c)[kStreams][12])
    {
        hold(c);
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    }
    __device__ __forceinline__ void commit()
    {
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    }
    __device__ __forceinline__ void await(float (&c)[kStreams][12])
    {
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        hold(c);
    }

    /**
     * @brief Update every live row of the trunk and publish the mixer output.
     * @param parts Unpublished bank of 8 x rows x 24 floats, one plane per partition; the caller joins the grid before reuse.
     * @param storage CTA storage aligned for a swizzled operand.
     */
    __device__ __forceinline__ void project(const HCWriteArgs &h, bool block16, const wave::ResidentProjectionWave<1> &mix,
        unsigned rows, float *parts, Bank &storage, cooperative_groups::grid_group grid)
    {
        const auto &p = mix.projections[0];
        if (h.hc != int(kStreams) || h.hidden != static_cast<int>(hc_row::kHidden) || h.trunk != h.output || mix.input != h.trunk ||
            ((reinterpret_cast<std::uintptr_t>(h.block) | reinterpret_cast<std::uintptr_t>(h.trunk) |
                reinterpret_cast<std::uintptr_t>(p.floating)) & 15u) || mix.count != 1 || mix.packs || mix.reduction != kReduction ||
            p.columns != kN || p.kind != wave::ResidentProjectionEncoding::F32 || blockDim.x != 3u * kLanes)
            cuda_detail::invalidDeviceState();
        const unsigned group = threadIdx.x / kLanes, lane = threadIdx.x % kLanes;
        const auto *weights = static_cast<const float *>(p.floating);
        constexpr unsigned blocks = kHalf / kK;
        const auto join = [] {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncthreads();
        };
#pragma unroll 1
        for (unsigned tile = blockIdx.x; tile < 2u * ((rows + 127u) / 128u); tile += gridDim.x)
        {
            // The products of block c-2 read stage c&1 last. Their warpgroup awaits them before it joins for block c-1,
            // so after that join the stage may be filled again.
            const unsigned base = (tile & 1u) * kHalf, first = (tile >> 1u) * 128u + group * 64u;
            if (group == 2u) // The weights serve all 128 rows.
            {
                float4 v[6];
                requestWeights(weights, base, v);
#pragma unroll 1
                for (unsigned c = 0; c < blocks; ++c)
                {
                    splitWeights(storage.stage[c & 1u], v);
                    if (c + 1u < blocks) requestWeights(weights, base + (c + 1u) * kK, v);
                    join();
                }
                __syncthreads();
                continue;
            }
            float acc[kStreams][12]{};
            Word next = request(h, block16, first, rows, base, 0u); // One word ahead of the arithmetic.
#pragma unroll 1
            for (unsigned c = 0; c < blocks; ++c)
            {
                auto &stage = storage.stage[c & 1u];
                const unsigned d = base + c * kK;
                Word word = next;
                next = request(h, block16, first, rows, d, 1u);
                write(h, block16, stage, group, first, rows, d, 0u, word);
                word = next;
                if (c + 1u < blocks) next = request(h, block16, first, rows, d + kK, 0u);
                write(h, block16, stage, group, first, rows, d, 1u, word);
                if (c) await(acc);
                join();
                open(acc);
#pragma unroll
                for (unsigned s = 0; s < kStreams; ++s)
#pragma unroll
                    for (unsigned k = 0; k < kK / 16u; ++k)
                    {
                        const unsigned at = static_cast<unsigned>(__cvta_generic_to_shared(&stage)) + k * 32u;
                        const auto a = descriptor(at + (group * kStreams + s) * unsigned(sizeof(stage.a[0][0])));
                        const unsigned b = at + unsigned(sizeof(stage.a)) + s * unsigned(sizeof(stage.b[0]));
                        product(acc[s], a, descriptor(b));
                        product(acc[s], a, descriptor(b + unsigned(sizeof(stage.b[0][0]))));
                    }
                commit();
            }
            await(acc);
            __syncthreads();
            const unsigned warp = lane / 32u, t0 = lane % 4u, t1 = (lane % 32u) / 4u;
#pragma unroll
            for (unsigned s = 0; s < kStreams; ++s)
#pragma unroll
                for (unsigned e = 0; e < 12u; ++e)
                {
                    const unsigned n = 2u * t0 + (e & 1u) + 8u * (e >> 2u), row = first + 16u * warp + t1 + 8u * ((e >> 1u) & 1u);
                    if (row < rows) parts[(std::size_t(2u * s + (tile & 1u)) * rows + row) * kN + n] = acc[s][e];
                }
        }
        grid.sync();
        mixer_compensated::foldPartitions(parts, rows, p.output);
    }
}
