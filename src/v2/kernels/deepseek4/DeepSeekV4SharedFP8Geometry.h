#pragma once
/** @file DeepSeekV4SharedFP8Geometry.h
 * @brief Workspace and scale geometry of the Hopper shared-expert diagnostic.
 */
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace llaminar2::deepseek4 {
struct SharedFP8Geometry {
    static constexpr unsigned hidden = 4096;
    static constexpr unsigned intermediate = 1024;
    static constexpr unsigned scaleBlock = 128;
    static constexpr unsigned tileRows = 64;
    static constexpr unsigned tileColumns = 64;

    struct WeightPlane {
        std::size_t codes;
        std::size_t scales;
        [[nodiscard]] constexpr std::size_t bytes() const { return codes + scales; }
    };

    /** @brief Price only the packed TP-local planes; caller still owns allocation alignment. */
    [[nodiscard]] static constexpr WeightPlane weightPlane(unsigned output, unsigned reduction) {
        if (!output || !reduction || output % scaleBlock || reduction % scaleBlock)
            throw std::invalid_argument("DeepSeek-V4 shared FP8 requires complete weight scale blocks");
        const auto cells = std::size_t(output) * reduction;
        return {cells, cells / (scaleBlock * scaleBlock)};
    }

    /** @brief Each Gate64/Up64 half has its own scale row, copied from
     * the original N128 block. Price the duplicate rows explicitly. */
    [[nodiscard]] static constexpr WeightPlane pairedGateUpPlane() {
        const auto ordinary = weightPlane(intermediate, hidden);
        return {2 * ordinary.codes, 4 * ordinary.scales};
    }

    /** @brief All packed planes, before allocation alignment. The joint Gate/Up
     * plane precedes Down; its byte size is a multiple of the TMA base alignment. */
    [[nodiscard]] static constexpr std::size_t packedTripletBytes() {
        return pairedGateUpPlane().bytes() + weightPlane(hidden, intermediate).bytes();
    }

    /** @brief Physical code row for a logical Gate or Up output row. */
#if defined(__CUDACC__) || defined(__HIPCC__)
    __host__ __device__
#endif
    [[nodiscard]] static constexpr unsigned pairedRow(unsigned row, bool up) noexcept {
        return (row / tileColumns) * (2 * tileColumns) + (up ? tileColumns : 0) + row % tileColumns;
    }

    /** @brief Logical projections share two physical payloads: paired Gate/Up and Down. */
    enum class Matrix : unsigned char { Gate, Up, Down };

    /** @brief Only Gate and Down create physical payloads; Up aliases Gate. */
    [[nodiscard]] static constexpr std::size_t ownerPayloadBytes(Matrix matrix) {
        switch (matrix) {
            case Matrix::Gate: return pairedGateUpPlane().bytes();
            case Matrix::Up: return 0;
            case Matrix::Down: return weightPlane(hidden, intermediate).bytes();
        }
        throw std::invalid_argument("DeepSeek-V4 shared FP8 unknown logical matrix");
    }

    /** @brief A packed payload is not a BF16 matrix. The raw loader may split
     * it in alignment-sized byte records without changing the model geometry. */
    static constexpr unsigned payloadRecordBytes = 256;

    /** @brief Raw transport record count; zero denotes the non-allocating Up alias. */
    [[nodiscard]] static constexpr unsigned payloadRecords(Matrix matrix) {
        return static_cast<unsigned>(ownerPayloadBytes(matrix) / payloadRecordBytes);
    }

    /** @brief Original persistent BF16 payload before allocator alignment. */
    [[nodiscard]] static constexpr std::size_t replacedBF16TripletBytes() {
        return 3 * std::size_t(hidden) * intermediate * sizeof(std::uint16_t);
    }

    /** @brief Cold staging for the two logical matrices before interleaving. */
    [[nodiscard]] static constexpr std::size_t packStagingBytes() {
        return 2 * weightPlane(intermediate, hidden).bytes();
    }

    /** @brief Cold host bytes while packing one triplet into the upload slot.
     * The destination belongs to the existing pinned ring and is charged there. */
    [[nodiscard]] static constexpr std::size_t packSourceAndScratchBytes() {
        return replacedBF16TripletBytes() + packStagingBytes();
    }

    /** @brief Activation workspace is reused at the original Gate/Up retirement join. */
    [[nodiscard]] static constexpr std::size_t activationCodes(unsigned capacity) {
        return std::size_t(capacity) * hidden;
    }
    [[nodiscard]] static constexpr std::size_t activationScaleWords(unsigned capacity) {
        return activationCodes(capacity) / scaleBlock;
    }
    [[nodiscard]] static constexpr bool supports(unsigned width, unsigned localIntermediate) {
        return width == hidden && localIntermediate == intermediate;
    }
    [[nodiscard]] static constexpr unsigned liveRowTiles(unsigned rows) {
        return rows / tileRows + unsigned(rows % tileRows != 0);
    }
};
static_assert(SharedFP8Geometry::tileColumns * 2 == SharedFP8Geometry::scaleBlock,
    "Paired Gate/Up interleave and ordinary Down scale addressing require N64/K128");
static_assert(SharedFP8Geometry::weightPlane(1024, 4096).bytes() == 4194560);
static_assert(SharedFP8Geometry::pairedGateUpPlane().bytes() == 8389632);
static_assert(SharedFP8Geometry::pairedGateUpPlane().bytes() % 16 == 0);
static_assert(SharedFP8Geometry::packedTripletBytes() == 12584192);
static_assert(SharedFP8Geometry::replacedBF16TripletBytes() == 25165824);
static_assert(SharedFP8Geometry::packSourceAndScratchBytes() == 33554944);
static_assert(SharedFP8Geometry::pairedGateUpPlane().bytes() % SharedFP8Geometry::payloadRecordBytes == 0);
static_assert(SharedFP8Geometry::weightPlane(4096, 1024).bytes() % SharedFP8Geometry::payloadRecordBytes == 0);
static_assert(SharedFP8Geometry::ownerPayloadBytes(SharedFP8Geometry::Matrix::Gate) +
    SharedFP8Geometry::ownerPayloadBytes(SharedFP8Geometry::Matrix::Up) +
    SharedFP8Geometry::ownerPayloadBytes(SharedFP8Geometry::Matrix::Down) ==
    SharedFP8Geometry::packedTripletBytes());
static_assert(SharedFP8Geometry::pairedRow(64, false) == 128 &&
    SharedFP8Geometry::pairedRow(64, true) == 192);
static_assert(SharedFP8Geometry::activationCodes(4096) == 16777216);
static_assert(SharedFP8Geometry::activationScaleWords(4096) == 131072);
static_assert(SharedFP8Geometry::liveRowTiles(0) == 0 && SharedFP8Geometry::liveRowTiles(65) == 2);
}
