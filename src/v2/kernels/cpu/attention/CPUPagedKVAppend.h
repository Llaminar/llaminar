/**
 * @file CPUPagedKVAppend.h
 * @brief Store projected K and V rows in the codec of a CPU serving page.
 *
 * Every codec writes the bytes that the ring cache stores for the same rows.
 * Heads are independent of each other, so a long append is shared by a team.
 */
#pragma once

#include "kernels/common/KVHadamardQ81Contract.h"
#include "kernels/cpu/attention/CPUAttentionKeyQ8.h"
#include "kernels/cpu/rotation/ActivationRotation.h"
#include "kernels/cpu/turboquant/TurboQuantKVParallelPolicy.h"
#include "kernels/cpu/turboquant/TurboQuantQuantizeTQ4.h"
#include "kernels/cpu/turboquant/TurboQuantQuantizeTQ8.h"
#include "kernels/kvcache/KVStorageLayout.h"
#include "tensors/BlockStructures.h"
#include "tensors/Q16AdaptiveBlockEncoder.h"
#include "tensors/SIMDHelpers.h"
#include "utils/OpenMPUtils.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <span>
#include <stdexcept>
#include <type_traits>

namespace llaminar2
{
/** @brief How the rows of one layer are stored. */
struct CPUPagedKVCodec
{
    KVStorageFormat format = KVStorageFormat::FP32;
    int heads = 0;
    int dimension = 0;
    const ActivationRotation *rotation = nullptr; ///< Basis of q16_1 codes, if the graph rotates K and V.
    std::span<const TurboQuantContext *const> value_rotations; ///< One per head, for tq4 and tq values.
};

/**
 * @brief Encode consecutive token rows into their pages.
 * @param codec Codec and head geometry of the pages.
 * @param keys FP32 key rows, all heads of a token together.
 * @param values FP32 value rows of the same tokens.
 * @param basis Key basis of the request, all heads; empty for codecs without one.
 * @param row_target Returns the address of the stored row of a token; called by several threads.
 * @throws std::domain_error When a key is not finite and the codec cannot store it.
 */
template <typename RowTarget>
void appendCPUPagedKVRows(const CPUPagedKVCodec &codec, std::span<const float> keys,
    std::span<const float> values, std::span<const float> basis, const RowTarget &row_target)
{
    const auto layout = KVNativeStorageLayout::forCPUPages(codec.format, codec.heads, codec.dimension).page();
    const auto heads = static_cast<std::size_t>(codec.heads);
    const auto dimension = static_cast<std::size_t>(codec.dimension);
    const auto items = keys.size() / dimension;
    if (keys.empty() || keys.size() % (heads * dimension) || values.size() != keys.size() ||
        basis.size_bytes() != layout.basis_bytes ||
        (codec.rotation && (codec.format != KVStorageFormat::Q16_1 ||
            codec.dimension % codec.rotation->block_dim() != 0)))
        throw std::invalid_argument("Paged KV append requires whole token rows and the bases of its codec");

    // One item is K and V of one head of one token.
    const auto each_head = [&](std::size_t team_items, const auto &encode) {
        const auto item = [&](std::size_t index) {
            const auto head = index % heads;
            auto *row = row_target(static_cast<int>(index / heads));
            encode(head, keys.data() + index * dimension, values.data() + index * dimension,
                row + head * (layout.key_bytes / heads),
                row + layout.key_bytes + head * (layout.value_bytes / heads));
        };
        if (items < team_items && !::llaminar::v2::inLexicalWorkshare())
        {
            for (std::size_t index = 0; index < items; ++index) item(index);
            return;
        }
        std::atomic<bool> invalid{false}; // An exception must not leave the team.
        const auto work = [&] {
#pragma omp for schedule(static)
            for (std::size_t index = 0; index < items; ++index)
            {
                try { item(index); }
                catch (...) { invalid.store(true, std::memory_order_relaxed); }
            }
        };
        OMP_WORKSHARE_REGION(work);
        if (invalid.load(std::memory_order_relaxed))
            throw std::domain_error("Paged KV append cannot store a key projection that is not finite");
    };
    // Copying and halving are cheap: a team pays off only for a large prompt chunk.
    constexpr std::size_t kCopyTeamItems = 2048;
    constexpr std::size_t kEncodeTeamItems = kTurboQuantKVParallelWorkItems;

    const auto q16 = [&]<typename Block>() {
        each_head(kEncodeTeamItems, [&](std::size_t, const float *key, const float *value,
                                        std::byte *key_target, std::byte *value_target) {
            alignas(64) float rotated[Q16KVBlockLayout::kMaxAttentionHeadDimension];
            const auto encode = [&](const float *source, std::byte *target) {
                if (codec.rotation)
                {
                    std::copy_n(source, dimension, rotated);
                    codec.rotation->rotate_inplace(rotated, codec.dimension);
                    source = rotated;
                }
                for (std::size_t at = 0; at < dimension; at += Block::BLOCK_SIZE, target += sizeof(Block))
                    encodeAdaptiveQ16Block(source + at, Block::BLOCK_SIZE, *reinterpret_cast<Block *>(target));
            };
            encode(key, key_target);
            encode(value, value_target);
        });
    };
    const auto anchored = [&]<int D>() {
        if (codec.format != KVStorageFormat::Q8_1 && codec.value_rotations.size() != heads)
            throw std::invalid_argument("Paged tq4 and tq values require one rotation per head");
        const auto isa = cpu::attention_key_q8::resolveISA(cpu::attention_key_q8::ISA::Automatic);
        each_head(kEncodeTeamItems, [&](std::size_t head, const float *key, const float *value,
                                        std::byte *key_target, std::byte *value_target) {
            cpu::attention_key_q8::quantize<D>(std::span<const float, D>(key, D),
                std::span<const float, D>(basis.data() + head * D, D),
                *reinterpret_cast<AttentionKeyQ8Block<D> *>(key_target), isa);
            alignas(64) float scratch0[D], scratch1[D];
            if (codec.format == KVStorageFormat::Q8_1)
                kv_hadamard::quantizeHeadToQ81Host(value, reinterpret_cast<Q8_1Block *>(value_target), scratch0, D,
                    kv_hadamard::resolveKVHadamardValueBasis(D));
            else if (codec.format == KVStorageFormat::TQ4)
                turboquant_quantize_tq4<D>(value, *codec.value_rotations[head],
                    *reinterpret_cast<TQ4Block<D> *>(value_target), scratch0, scratch1);
            else
                turboquant_quantize_tq8<D>(value, *codec.value_rotations[head],
                    *reinterpret_cast<TQ8Block<D> *>(value_target), scratch0, scratch1);
        });
    };

    switch (codec.format)
    {
    case KVStorageFormat::FP32:
        return each_head(kCopyTeamItems, [&](std::size_t, const float *key, const float *value,
                                             std::byte *key_target, std::byte *value_target) {
            std::memcpy(key_target, key, dimension * sizeof(float));
            std::memcpy(value_target, value, dimension * sizeof(float));
        });
    case KVStorageFormat::FP16:
        return each_head(kCopyTeamItems, [&](std::size_t, const float *key, const float *value,
                                             std::byte *key_target, std::byte *value_target) {
            simd::convert_fp32_to_fp16(key, reinterpret_cast<std::uint16_t *>(key_target), dimension);
            simd::convert_fp32_to_fp16(value, reinterpret_cast<std::uint16_t *>(value_target), dimension);
        });
    case KVStorageFormat::Q16_1:
        switch (Q16KVBlockLayout::forHead(codec.dimension).blockSize())
        {
        case Q16BlockSize::BLOCK_32: return q16.template operator()<Q16_1Block>();
        case Q16BlockSize::BLOCK_64: return q16.template operator()<Q16_1Block_64>();
        case Q16BlockSize::BLOCK_128: return q16.template operator()<Q16_1Block_128>();
        }
        break;
    case KVStorageFormat::Q8_1:
    case KVStorageFormat::TQ4:
    case KVStorageFormat::TQ8:
        switch (codec.dimension)
        {
        case 64: return anchored.template operator()<64>();
        case 128: return anchored.template operator()<128>();
        case 256: return anchored.template operator()<256>();
        }
        break;
    case KVStorageFormat::BF16: break;
    }
    throw std::logic_error("Paged KV append has no encoder for this codec");
}
} // namespace llaminar2
