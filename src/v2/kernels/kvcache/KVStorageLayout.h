/**
 * @file KVStorageLayout.h
 * @brief Native KV token/basis geometry shared by admission and paged cache construction.
 *
 * AQ8 keys are stored relative to a basis: the first key of the request in
 * that layer. All pages, copies and shared prefixes of a request use that one
 * basis. A page starts with a copy of it, so a page can be read and moved
 * alone; an empty page never gets a basis of its own. Model codebooks/rotations
 * and allocation rounding are separate owners; this descriptor contains only
 * native payload.
 */
#pragma once
#include "backends/DeviceId.h"
#include <cstddef>
#include <cstdint>
#include <string>

namespace llaminar2
{
/** @brief Actual cache construction family, not a precision alias. */
enum class KVCacheFamily { AttentionOnly, Hybrid };
/** @brief Installed storage codecs; unknown tokens never select another codec. */
enum class KVStorageFormat { FP32, BF16, FP16, Q8_1, Q16_1, TQ4, TQ8 };
/** @brief Native Q16_1 code width in coordinates, selected by the cache codec. */
enum class Q16BlockSize : std::uint8_t;

/** @brief Interpret one native Q16_1 head as separately scaled integer blocks. */
class Q16KVBlockLayout final
{
public:
    /// Existing CPU integer attention scratch limit; packed encoding uses the same head bound.
    static constexpr int kMaxAttentionHeadDimension = 256;

    /**
     * @brief Derive the block width and exact padded head extent used by Q16_1 KV.
     * @param dimension Positive coordinates per local head.
     * @return Immutable codec geometry used by admission and CPU operands.
     */
    [[nodiscard]] static Q16KVBlockLayout forHead(int dimension);
    /** @return Native block width selected by the same policy as the CPU ring. */
    [[nodiscard]] Q16BlockSize blockSize() const noexcept { return size_; }
    /** @return Number of native blocks held by one physical head. */
    [[nodiscard]] std::size_t blocksPerHead() const noexcept { return blocks_; }
    /** @return Native bytes per head, including all scales and sums. */
    [[nodiscard]] std::size_t headBytes() const noexcept { return bytes_; }
    /** @return Whether each logical head ends on a native block boundary. */
    [[nodiscard]] bool wholeHeadBlocks() const noexcept { return whole_; }
private:
    Q16KVBlockLayout(Q16BlockSize size, std::size_t blocks, std::size_t bytes, bool whole) noexcept
        : size_(size), blocks_(blocks), bytes_(bytes), whole_(whole) {}
    Q16BlockSize size_;
    std::size_t blocks_;
    std::size_t bytes_;
    bool whole_;
};
/** @brief Resolve existing public codec tokens with their established case/alias behavior. */
KVStorageFormat parseKVStorageFormat(const std::string &precision);
/** @brief Canonical installed codec token; the inverse of parseKVStorageFormat. */
const char *KVStorageFormatName(KVStorageFormat format);
/** @brief Native logical payload extent; fixed basis bytes are included once when serialized. */
struct LogicalKVPayload
{
    std::size_t k_bytes = 0;
    std::size_t v_bytes = 0;
    /** @return Combined native payload; construction checks representability. */
    std::size_t totalBytes() const noexcept { return k_bytes + v_bytes; }
};
/** @brief One kind of row that a page keeps for the tokens it covers. */
struct KVPageSection
{
    std::size_t row_bytes = 0;
    std::size_t lead_bytes = 0; ///< In front of the rows, written with the first token.
    int row_tokens = 1;         ///< Tokens that one row stands for; it exists once all of them are stored.
    /** @return Complete rows of the first @p tokens tokens. */
    int rows(int tokens) const noexcept { return tokens / row_tokens; }
    /** @return Where a row starts inside the section. */
    std::size_t offset(int row) const noexcept { return lead_bytes + static_cast<std::size_t>(row) * row_bytes; }
    /** @return Bytes in use with @p tokens tokens stored. */
    std::size_t bytes(int tokens) const noexcept { return tokens > 0 ? offset(rows(tokens)) : 0; }
    bool operator==(const KVPageSection &) const = default;
};
/** @brief How a section keeps K and V of one layer: the key basis, then K and V of each token. */
struct KVPageLayout
{
    std::size_t basis_bytes = 0; ///< Copy of the request's key basis; zero for codecs without one.
    std::size_t key_bytes = 0;   ///< K of one token, all heads.
    std::size_t value_bytes = 0; ///< V of one token, all heads.
    /** @return Bytes from one token to the next. */
    std::size_t rowBytes() const noexcept { return key_bytes + value_bytes; }
    /** @return The section that holds such rows. */
    KVPageSection section() const noexcept { return {.row_bytes = rowBytes(), .lead_bytes = basis_bytes}; }
};
/** @brief Immutable basis scope; page assignment cannot change this policy. */
enum class KVKeyBasisScope { None, RequestFirstSerialKey };
/** @brief Native per-position and separate request-basis bytes for one local layer. */
class KVNativeStorageLayout final
{
public:
    const KVStorageFormat format;
    const KVKeyBasisScope basis_scope;
    const std::size_t key_position_bytes;
    const std::size_t value_position_bytes;
    const std::size_t request_basis_bytes;
    /**
     * @brief Resolve codec-native block geometry without observing cache state.
     * @param family Actual main/predictor cache family.
     * @param heads Participant-local KV heads.
     * @param head_dim Coordinates per head.
     * @param precision Canonical configured codec token.
     * @param device Actual CPU/CUDA/ROCm owner, not a tuning architecture.
     * @return Checked native payload geometry, not an allocation/grant decision.
     */
    static KVNativeStorageLayout resolve(KVCacheFamily family, int heads, int head_dim,
        const std::string &precision, DeviceId device);
    /** @copydoc resolve(KVCacheFamily,int,int,const std::string&,DeviceId) */
    static KVNativeStorageLayout resolve(KVCacheFamily family, int heads, int head_dim,
        KVStorageFormat precision, DeviceId device);
    /**
     * @brief Resolve the layout of CPU serving pages.
     * @throws std::invalid_argument For a codec or head size that CPU pages do not hold.
     */
    static KVNativeStorageLayout forCPUPages(KVStorageFormat format, int heads, int head_dim);
    /** @brief Rows alone, without the request basis. */
    LogicalKVPayload pagePayload(int tokens) const;
    /** @brief Rows with one copy of the request basis; a page and an archive hold exactly this. */
    LogicalKVPayload archivePayload(int tokens) const;
    /** @return Where these bytes lie inside one layer of a page. */
    KVPageLayout page() const noexcept { return {request_basis_bytes, key_position_bytes, value_position_bytes}; }
private:
    /** @brief Only the validated native factory may issue a layout. */
    KVNativeStorageLayout(KVStorageFormat codec, KVKeyBasisScope basis, std::size_t key,
        std::size_t value, std::size_t anchor)
        : format(codec), basis_scope(basis), key_position_bytes(key), value_position_bytes(value), request_basis_bytes(anchor) {}
};
}
