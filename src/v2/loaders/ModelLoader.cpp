/**
 * @file ModelLoader.cpp
 * @brief Streamlined GGUF model loader implementation for Llaminar V2
 * @author David Sanftenberg
 *
 * The retained directory supplies native shape, block geometry and source
 * format identity to both execution loading and bounded planning samples.
 * ggufToTensorType is the shared native-format decoder used by file loading
 * and admitted MPI sample reception; adding a format must not create a second
 * name/size catalog in the distributed planner. Native owned/borrowed payload
 * factories preserve bytes rather than dequantizing them for transport.
 * Original expert projections compact exact K blocks/N rows in the same final
 * storage owner; they neither reinterpret a full-parent stride nor requantize.
 */

#include "memory/CPUStorageRoot.h"
#include <string_view>
#include "planning/PhysicalMemoryAuthority.h"
#include "../utils/Logger.h"
#include "../utils/WeightLoadingProfiler.h"
#include "../utils/PerfStatsCollector.h"
#include "../utils/OpenMPUtils.h"
#include "ModelLoader.h"
#include "ImmutableRowTable.h"
#include "BoundedGPUExpertSource.h"
#include "PredictorQ4_0Repack.h"
#include "PreparedWeightRepresentationContract.h"
#include "WeightIdentity.h"
#include "models/ModelCapabilities.h"
#include "../models/qwen4exp/Qwen4ExpSidecarManifest.h"
#include "models/deepseek4/DeepSeekV4DrafterManifest.h"
#include "../models/nemochonk/NemoChonkSidecarManifest.h"
#include "utils/HostPageSize.h"
#include "utils/Sha256.h"
#include "../tensors/Tensors.h"
#include "../tensors/TensorFactory.h"
#include "../utils/MPIContext.h"
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <unordered_set>
#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#include <fstream>
#endif

namespace llaminar2
{
    namespace
    {
        /** Bounded per-thread batch buffer for strided K-slice pread() calls. */
        constexpr size_t kStridedPreadScratchBytes = 256u * 1024u;

#if !defined(_WIN32)
        int openReadOnlyDescriptor(const std::string &path)
        {
            const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd < 0)
            {
                throw std::runtime_error(
                    "[ModelLoader] Failed to open read descriptor for '" + path +
                    "' errno=" + std::to_string(errno));
            }
#ifdef POSIX_FADV_SEQUENTIAL
            (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
            return fd;
        }

        void preadExact(int fd, std::byte *out, size_t bytes, uint64_t offset, const std::string &name)
        {
            size_t completed = 0;
            while (completed < bytes)
            {
                ssize_t got = -1;
                do
                {
                    got = ::pread(
                        fd,
                        out + completed,
                        bytes - completed,
                        static_cast<off_t>(offset + completed));
                } while (got < 0 && errno == EINTR);
                if (got <= 0)
                {
                    throw std::runtime_error(
                        "Short/error buffered pread of original native weight source: " + name);
                }
                completed += static_cast<size_t>(got);
            }
        }
#endif

        /** Minimum selected payload that repays one OpenMP team launch. */
        constexpr size_t kParallelExpertSelectionCopyBytes =
            8u * 1024u * 1024u;

        /** Disjoint first-touch chunks let one contiguous expert span use the socket. */
        constexpr size_t kExpertSelectionCopyChunkBytes = 1024u * 1024u;

        /**
         * @brief Copy into final native storage, first-touching disjoint pages.
         * @param destination Uninitialized final tensor allocation.
         * @param source Validated mapped source interval.
         * @param bytes Exact native payload size, including its final partial chunk.
         *
         * Existing OpenMP workers may each load an unrelated tensor. They must
         * not enter a collective workshare or create another nested team.
         */
        void copyMappedNativePayload(void *destination, const void *source, size_t bytes)
        {
            if (omp_in_parallel() || bytes < kParallelExpertSelectionCopyBytes)
            {
                std::memcpy(destination, source, bytes);
                return;
            }
            const size_t chunks = bytes / kExpertSelectionCopyChunkBytes +
                                  (bytes % kExpertSelectionCopyChunkBytes != 0u);
            auto copy_work = [&]()
            {
#pragma omp for schedule(static)
                for (size_t chunk = 0; chunk < chunks; ++chunk)
                {
                    const size_t offset = chunk * kExpertSelectionCopyChunkBytes;
                    std::memcpy(static_cast<uint8_t *>(destination) + offset,
                        static_cast<const uint8_t *>(source) + offset,
                        std::min(kExpertSelectionCopyChunkBytes, bytes - offset));
                }
            };
            OMP_WORKSHARE_REGION(copy_work);
        }

        /**
         * @brief Adopt one aligned native-codebook expert selection.
         *
         * Explicit expert selections cannot generally borrow one contiguous mmap
         * interval. This helper preserves the original tensor format while
         * placing the packed bytes through the loader's NUMA-aware factory when
         * available. The already populated allocation becomes final tensor
         * storage; this function performs no byte copy, dequantization, or
         * format substitution.
         */
        std::shared_ptr<TensorBase> createOwnedNativeQuantizedTensor(
            TensorFactory *factory,
            TensorType type,
            const std::vector<size_t> &shape,
            AlignedVector<uint8_t> raw)
        {
            if (factory)
                return std::shared_ptr<TensorBase>(
                    factory->createQuantizedOwned(type, shape, std::move(raw)));

            switch (type)
            {
            case TensorType::Q4_0:
                return std::make_shared<Q4_0Tensor>(shape, std::move(raw));
            case TensorType::Q4_1:
                return std::make_shared<Q4_1Tensor>(shape, std::move(raw));
            case TensorType::Q5_0:
                return std::make_shared<Q5_0Tensor>(shape, std::move(raw));
            case TensorType::Q5_1:
                return std::make_shared<Q5_1Tensor>(shape, std::move(raw));
            case TensorType::Q8_0:
                return std::make_shared<Q8_0Tensor>(shape, std::move(raw));
            case TensorType::Q2_K:
                return std::make_shared<Q2_KTensor>(shape, std::move(raw));
            case TensorType::Q3_K:
                return std::make_shared<Q3_KTensor>(shape, std::move(raw));
            case TensorType::Q4_K:
                return std::make_shared<Q4_KTensor>(shape, std::move(raw));
            case TensorType::Q5_K:
                return std::make_shared<Q5_KTensor>(shape, std::move(raw));
            case TensorType::Q6_K:
                return std::make_shared<Q6_KTensor>(shape, std::move(raw));
            case TensorType::Q8_K:
                return std::make_shared<Q8_KTensor>(shape, std::move(raw));
            case TensorType::IQ4_NL:
                return std::make_shared<IQ4_NLTensor>(shape, std::move(raw));
            case TensorType::IQ4_XS:
                return std::make_shared<IQ4_XSTensor>(shape, std::move(raw));
            case TensorType::IQ3_S:
                return std::make_shared<IQ3_STensor>(shape, std::move(raw));
            case TensorType::IQ3_XXS:
                return std::make_shared<IQ3_XXSTensor>(shape, std::move(raw));
            case TensorType::IQ2_S:
                return std::make_shared<IQ2_STensor>(shape, std::move(raw));
            case TensorType::IQ2_XS:
                return std::make_shared<IQ2_XSTensor>(shape, std::move(raw));
            case TensorType::IQ2_XXS:
                return std::make_shared<IQ2_XXSTensor>(shape, std::move(raw));
            case TensorType::IQ1_S:
                return std::make_shared<IQ1_STensor>(shape, std::move(raw));
            case TensorType::IQ1_M:
                return std::make_shared<IQ1_MTensor>(shape, std::move(raw));
            case TensorType::MXFP4:
                return std::make_shared<MXFP4Tensor>(shape, std::move(raw));
            case TensorType::Q2_0:
                return std::make_shared<Q2_0Tensor>(shape, std::move(raw));
            default:
                throw std::runtime_error(
                    "ModelLoader cannot materialize selected experts for tensor type " +
                    std::to_string(static_cast<int>(type)));
            }
        }
    } // namespace

    // =============================================================================
    // GGUF VALUE ACCESSORS
    // =============================================================================

    namespace
    {
        /**
         * @brief Decode fixed-width integers without float conversion or unaligned loads.
         * @tparam Destination Exact signed or unsigned 64-bit result type.
         * @tparam Source On-disk integer element type.
         * @param value Retained metadata payload.
         * @param count Number of expected elements.
         * @return Losslessly widened elements.
         * @throws std::invalid_argument If payload size or integer range is invalid.
         */
        template <typename Destination, typename Source>
        std::vector<Destination> decodeMetadataIntegers(const GGUFValue &value, uint64_t count)
        {
            if (count > std::numeric_limits<size_t>::max() / sizeof(Source) ||
                value.data.size() != static_cast<size_t>(count) * sizeof(Source))
                throw std::invalid_argument("GGUF integer metadata payload length mismatch");
            std::vector<Destination> result;
            result.reserve(static_cast<size_t>(count));
            for (size_t i = 0; i < static_cast<size_t>(count); ++i)
            {
                Source source;
                std::memcpy(&source, value.data.data() + i * sizeof(Source), sizeof(Source));
                if constexpr (std::is_signed_v<Source> && !std::is_signed_v<Destination>)
                {
                    if (source < 0)
                        throw std::invalid_argument("Negative GGUF integer cannot become uint64");
                }
                if constexpr (!std::is_signed_v<Source> && std::is_signed_v<Destination>)
                {
                    if (static_cast<uint64_t>(source) > static_cast<uint64_t>(INT64_MAX))
                        throw std::invalid_argument("GGUF unsigned integer exceeds int64 range");
                }
                result.push_back(static_cast<Destination>(source));
            }
            return result;
        }

        /** @brief Dispatch only true GGUF integer subtypes to the exact decoder. */
        template <typename Destination>
        std::vector<Destination> metadataIntegers(
            const GGUFValue &value, GGUFValueType element_type, uint64_t count)
        {
            switch (element_type)
            {
            case GGUFValueType::UINT8: return decodeMetadataIntegers<Destination, uint8_t>(value, count);
            case GGUFValueType::INT8: return decodeMetadataIntegers<Destination, int8_t>(value, count);
            case GGUFValueType::UINT16: return decodeMetadataIntegers<Destination, uint16_t>(value, count);
            case GGUFValueType::INT16: return decodeMetadataIntegers<Destination, int16_t>(value, count);
            case GGUFValueType::UINT32: return decodeMetadataIntegers<Destination, uint32_t>(value, count);
            case GGUFValueType::INT32: return decodeMetadataIntegers<Destination, int32_t>(value, count);
            case GGUFValueType::UINT64: return decodeMetadataIntegers<Destination, uint64_t>(value, count);
            case GGUFValueType::INT64: return decodeMetadataIntegers<Destination, int64_t>(value, count);
            default: throw std::invalid_argument("GGUF metadata requires an integer subtype");
            }
        }
    }

    uint64_t GGUFValue::asUInt64Checked() const
    {
        return metadataIntegers<uint64_t>(*this, type, 1).front();
    }

    std::vector<uint64_t> GGUFValue::asUInt64Array() const
    {
        if (type != GGUFValueType::ARRAY || !array_element_type)
            throw std::invalid_argument("GGUF integer array requires its retained element subtype");
        return metadataIntegers<uint64_t>(*this, *array_element_type, array_length);
    }

    std::vector<int64_t> GGUFValue::asInt64Array() const
    {
        if (type != GGUFValueType::ARRAY || !array_element_type)
            throw std::invalid_argument("GGUF integer array requires its retained element subtype");
        return metadataIntegers<int64_t>(*this, *array_element_type, array_length);
    }

    uint32_t GGUFValue::asUInt32() const
    {
        // Handle all integer types that fit in uint32_t (widening conversion)
        switch (type)
        {
        case GGUFValueType::UINT8:
            if (data.size() >= 1)
            {
                return static_cast<uint32_t>(data[0]);
            }
            break;
        case GGUFValueType::INT8:
            if (data.size() >= 1)
            {
                int8_t val;
                std::memcpy(&val, data.data(), 1);
                return static_cast<uint32_t>(val);
            }
            break;
        case GGUFValueType::UINT16:
            if (data.size() >= 2)
            {
                uint16_t val;
                std::memcpy(&val, data.data(), 2);
                return static_cast<uint32_t>(val);
            }
            break;
        case GGUFValueType::INT16:
            if (data.size() >= 2)
            {
                int16_t val;
                std::memcpy(&val, data.data(), 2);
                return static_cast<uint32_t>(val);
            }
            break;
        case GGUFValueType::UINT32:
            if (data.size() >= 4)
            {
                uint32_t val;
                std::memcpy(&val, data.data(), 4);
                return val;
            }
            break;
        case GGUFValueType::INT32:
            if (data.size() >= 4)
            {
                int32_t val;
                std::memcpy(&val, data.data(), 4);
                return static_cast<uint32_t>(val);
            }
            break;
        default:
            break;
        }
        return 0;
    }

    uint64_t GGUFValue::asUInt64() const
    {
        // Handle all integer types via widening
        switch (type)
        {
        case GGUFValueType::UINT8:
        case GGUFValueType::INT8:
        case GGUFValueType::UINT16:
        case GGUFValueType::INT16:
        case GGUFValueType::UINT32:
        case GGUFValueType::INT32:
            return static_cast<uint64_t>(asUInt32());
        case GGUFValueType::UINT64:
            if (data.size() >= 8)
            {
                uint64_t val;
                std::memcpy(&val, data.data(), 8);
                return val;
            }
            break;
        case GGUFValueType::INT64:
            if (data.size() >= 8)
            {
                int64_t val;
                std::memcpy(&val, data.data(), 8);
                return static_cast<uint64_t>(val);
            }
            break;
        default:
            break;
        }
        return 0;
    }

    float GGUFValue::asFloat32() const
    {
        if (type != GGUFValueType::FLOAT32 || data.size() < 4)
            return 0.0f;
        float val;
        std::memcpy(&val, data.data(), 4);
        return val;
    }

    std::string GGUFValue::asString() const
    {
        if (type != GGUFValueType::STRING || data.size() < 8)
            return {};
        uint64_t len;
        std::memcpy(&len, data.data(), 8);
        if (8 + len > data.size())
            return {};
        return std::string(reinterpret_cast<const char *>(data.data() + 8), len);
    }

    // =============================================================================
    // GGUF TENSOR INFO HELPERS
    // =============================================================================

    /**
     * @brief Resolve the shared native source format for loading and MPI sample reception.
     * @throws std::invalid_argument for formats with no native GGUF weight implementation.
     */
    TensorType ggufToTensorType(GGUFTensorType type)
    {
        switch (type)
        {
        case GGUFTensorType::F32:
            return TensorType::FP32;
        case GGUFTensorType::F16:
            return TensorType::FP16;
        case GGUFTensorType::BF16:
            return TensorType::BF16;
        case GGUFTensorType::Q4_0:
            return TensorType::Q4_0;
        case GGUFTensorType::Q4_1:
            return TensorType::Q4_1;
        case GGUFTensorType::Q5_0:
            return TensorType::Q5_0;
        case GGUFTensorType::Q5_1:
            return TensorType::Q5_1;
        case GGUFTensorType::Q8_0:
            return TensorType::Q8_0;
        case GGUFTensorType::Q2_K:
            return TensorType::Q2_K;
        case GGUFTensorType::Q3_K:
            return TensorType::Q3_K;
        case GGUFTensorType::Q4_K:
            return TensorType::Q4_K;
        case GGUFTensorType::Q5_K:
            return TensorType::Q5_K;
        case GGUFTensorType::Q6_K:
            return TensorType::Q6_K;
        case GGUFTensorType::Q8_K:
            return TensorType::Q8_K;
        case GGUFTensorType::IQ4_NL:
            return TensorType::IQ4_NL;
        case GGUFTensorType::IQ4_XS:
            return TensorType::IQ4_XS;
        case GGUFTensorType::IQ2_XXS:
            return TensorType::IQ2_XXS;
        case GGUFTensorType::IQ2_XS:
            return TensorType::IQ2_XS;
        case GGUFTensorType::IQ3_XXS:
            return TensorType::IQ3_XXS;
        case GGUFTensorType::IQ2_S:
            return TensorType::IQ2_S;
        case GGUFTensorType::IQ3_S:
            return TensorType::IQ3_S;
        case GGUFTensorType::IQ1_S:
            return TensorType::IQ1_S;
        case GGUFTensorType::IQ1_M:
            return TensorType::IQ1_M;
        case GGUFTensorType::MXFP4:
            return TensorType::MXFP4;
        case GGUFTensorType::Q2_0:
            return TensorType::Q2_0;
        case GGUFTensorType::I32:
            return TensorType::INT32;
        default:
            throw std::invalid_argument(
                "[ModelLoader] Unsupported GGUF tensor type " +
                std::to_string(static_cast<int>(type)));
        }
    }

    bool GGUFTensorInfo::isQuantized() const
    {
        switch (type)
        {
        case GGUFTensorType::Q4_0:
        case GGUFTensorType::Q4_1:
        case GGUFTensorType::Q5_0:
        case GGUFTensorType::Q5_1:
        case GGUFTensorType::Q8_0:
        case GGUFTensorType::Q2_K:
        case GGUFTensorType::Q3_K:
        case GGUFTensorType::Q4_K:
        case GGUFTensorType::Q5_K:
        case GGUFTensorType::Q6_K:
        case GGUFTensorType::Q8_K:
        case GGUFTensorType::IQ2_XXS:
        case GGUFTensorType::IQ2_XS:
        case GGUFTensorType::IQ3_XXS:
        case GGUFTensorType::IQ1_S:
        case GGUFTensorType::IQ4_NL:
        case GGUFTensorType::IQ3_S:
        case GGUFTensorType::IQ2_S:
        case GGUFTensorType::IQ4_XS:
        case GGUFTensorType::IQ1_M:
        case GGUFTensorType::MXFP4:
        case GGUFTensorType::Q2_0:
            return true;
        default:
            return false;
        }
    }

    size_t GGUFTensorInfo::getTypeSize() const
    {
        switch (type)
        {
        case GGUFTensorType::F32:
            return 4;
        case GGUFTensorType::F16:
            return 2;
        case GGUFTensorType::BF16:
            return 2;
        case GGUFTensorType::I32:
            return 4;
        case GGUFTensorType::Q4_0:
            return 18;
        case GGUFTensorType::Q4_1:
            return 20;
        case GGUFTensorType::Q5_0:
            return 22;
        case GGUFTensorType::Q5_1:
            return 24;
        case GGUFTensorType::Q8_0:
            return 34;
        case GGUFTensorType::Q2_K:
            return 84;
        case GGUFTensorType::Q3_K:
            return 110;
        case GGUFTensorType::Q4_K:
            return 144;
        case GGUFTensorType::Q5_K:
            return 176;
        case GGUFTensorType::Q6_K:
            return 210;
        case GGUFTensorType::Q8_K:
            return sizeof(Q8_KBlock);
        case GGUFTensorType::IQ2_XXS:
            return 66;
        case GGUFTensorType::IQ2_XS:
            return 74;
        case GGUFTensorType::IQ3_XXS:
            return 98;
        case GGUFTensorType::IQ1_S:
            return 50;
        case GGUFTensorType::IQ4_NL:
            return 18;
        case GGUFTensorType::IQ3_S:
            return 110;
        case GGUFTensorType::IQ2_S:
            return 82;
        case GGUFTensorType::IQ4_XS:
            return 136; // IQ4_XS uses 256-element super-blocks (136 bytes), not 32-element blocks
        case GGUFTensorType::IQ1_M:
            return 56;
        case GGUFTensorType::MXFP4:
            return 17;
        case GGUFTensorType::Q2_0:
            return sizeof(Q2_0Block); // 18 bytes per 64 elements
        default:
            return 0;
        }
    }

    size_t GGUFTensorInfo::getBlockSize() const
    {
        switch (type)
        {
        case GGUFTensorType::Q4_0:
        case GGUFTensorType::Q4_1:
        case GGUFTensorType::Q5_0:
        case GGUFTensorType::Q5_1:
        case GGUFTensorType::Q8_0:
        case GGUFTensorType::IQ4_NL:
        case GGUFTensorType::MXFP4:
            return 32;
        case GGUFTensorType::Q2_0:
            return Q2_0Block::BLOCK_SIZE; // 64 elements per block
        case GGUFTensorType::IQ4_XS: // IQ4_XS uses 256-element super-blocks like K-quants
        case GGUFTensorType::Q2_K:
        case GGUFTensorType::Q3_K:
        case GGUFTensorType::Q4_K:
        case GGUFTensorType::Q5_K:
        case GGUFTensorType::Q6_K:
        case GGUFTensorType::Q8_K:
        case GGUFTensorType::IQ2_XXS:
        case GGUFTensorType::IQ2_XS:
        case GGUFTensorType::IQ3_XXS:
        case GGUFTensorType::IQ1_S:
        case GGUFTensorType::IQ3_S:
        case GGUFTensorType::IQ2_S:
        case GGUFTensorType::IQ1_M:
            return 256;
        default:
            return 0;
        }
    }

    namespace
    {
        /**
         * @brief Normalize llama.cpp fused 2D row-concatenated Qwen GGUF tensors into
         *        exact disjoint canonical row-slice directory entries without copying bytes.
         *
         * Upstream llama.cpp exports of Qwen3.5, Qwen3.5-MoE and Qwen4Exp pack adjacent
         * 2D projections contiguously along the output-row axis:
         *   - blk.<L>.attn_qkv_gate.weight       -> [0:N_qkv) attn_qkv + [N_qkv:N_qkv+N_z) attn_gate
         *   - blk.<L>.ssm_beta_alpha.weight      -> [0:n_v) ssm_beta   + [n_v:2*n_v) ssm_alpha
         * and, for Qwen4Exp only:
         *   - blk.<L>.hc_attn_down_inject.weight -> [0:R) hc_attn_down + [R:R+B) hc_attn_inject
         *   - blk.<L>.hc_ffn_down_inject.weight  -> [0:R) hc_ffn_down  + [R:R+B) hc_ffn_inject
         *
         * Row counts are derived strictly from authenticated GGUF metadata (no hardcoded
         * constants). Dimension, byte-extent, alignment, or duplicate-name mismatches fail
         * closed with std::invalid_argument.
         */
        void normalizeFusedRowTensors(GGUFModel &model)
        {
            const std::string &arch = model.architecture;
            const bool hyper_connected = arch == "qwen4exp";
            if (!hyper_connected && arch != "qwen35" && arch != "qwen35moe")
                return;

            struct FusedPairSpec
            {
                std::string_view fused_suffix;
                std::string_view first_suffix;
                std::string_view second_suffix;
                uint64_t first_rows = 0;
                uint64_t second_rows = 0;
            };

            auto parseBlockPrefixAndSuffix = [](std::string_view name,
                                                std::string_view &prefix,
                                                std::string_view &suffix) -> bool {
                if (!name.starts_with("blk."))
                    return false;
                const size_t dot = name.find('.', 4);
                if (dot == std::string_view::npos || dot == 4)
                    return false;
                for (size_t i = 4; i < dot; ++i)
                {
                    if (name[i] < '0' || name[i] > '9')
                        return false;
                }
                prefix = name.substr(0, dot + 1);
                suffix = name.substr(dot + 1);
                return true;
            };

            auto isFusedSuffix = [&](std::string_view suffix) noexcept -> bool {
                return (hyper_connected && (suffix == "hc_attn_down_inject.weight" ||
                                            suffix == "hc_ffn_down_inject.weight")) ||
                       suffix == "attn_qkv_gate.weight" ||
                       suffix == "ssm_beta_alpha.weight";
            };

            // Canonicalize 2D [1, hidden] shared-expert input gates (GGUF [hidden, 1],
            // e.g. blk.40.ffn_gate_inp_shexp.weight in UD-Q8_K_XL) to canonical 1D [hidden].
            for (auto &t : model.tensors)
            {
                std::string_view prefix, suffix;
                if (parseBlockPrefixAndSuffix(t.name, prefix, suffix) &&
                    suffix == "ffn_gate_inp_shexp.weight" &&
                    t.dimensions.size() == 2u && t.dimensions[0] == 1u && t.dimensions[1] > 1u)
                {
                    t.dimensions = {t.dimensions[1]};
                }
            }

            bool has_any_fused = false;
            for (const auto &t : model.tensors)
            {
                std::string_view prefix, suffix;
                if (parseBlockPrefixAndSuffix(t.name, prefix, suffix) && isFusedSuffix(suffix))
                {
                    has_any_fused = true;
                    break;
                }
            }
            if (!has_any_fused)
                return;

            auto requirePositiveMeta = [&](const std::string &key) -> uint64_t {
                const auto it = model.metadata.find(key);
                if (it == model.metadata.end())
                {
                    throw std::invalid_argument(
                        "[ModelLoader] " + arch + " fused tensor normalization requires metadata key: " + key);
                }
                const uint64_t v = it->second.asUInt64Checked();
                if (v == 0)
                {
                    throw std::invalid_argument(
                        "[ModelLoader] " + arch + " fused tensor normalization requires positive metadata key: " + key);
                }
                return v;
            };

            const uint64_t ssm_k_heads = requirePositiveMeta(arch + ".ssm.group_count");
            const uint64_t ssm_state = requirePositiveMeta(arch + ".ssm.state_size");
            const uint64_t ssm_inner = requirePositiveMeta(arch + ".ssm.inner_size");
            const uint64_t ssm_v_heads = requirePositiveMeta(arch + ".ssm.time_step_rank");

            if (ssm_k_heads > std::numeric_limits<uint64_t>::max() / 2u ||
                (2u * ssm_k_heads) > std::numeric_limits<uint64_t>::max() / ssm_state ||
                (2u * ssm_k_heads * ssm_state) > std::numeric_limits<uint64_t>::max() - ssm_inner)
            {
                throw std::invalid_argument(
                    "[ModelLoader] " + arch + " fused GDN metadata dimensions overflow uint64");
            }
            const uint64_t qkv_rows = 2u * ssm_k_heads * ssm_state + ssm_inner;

            std::vector<FusedPairSpec> specs{
                {"attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight", qkv_rows, ssm_inner},
                {"ssm_beta_alpha.weight", "ssm_beta.weight", "ssm_alpha.weight", ssm_v_heads, ssm_v_heads},
            };
            if (hyper_connected)
            {
                const uint64_t low_rank = requirePositiveMeta(arch + ".hyper_connection.low_rank");
                const uint64_t hc_branches = requirePositiveMeta(arch + ".hyper_connection.count");
                specs.push_back({"hc_attn_down_inject.weight", "hc_attn_down.weight", "hc_attn_inject.weight", low_rank, hc_branches});
                specs.push_back({"hc_ffn_down_inject.weight", "hc_ffn_down.weight", "hc_ffn_inject.weight", low_rank, hc_branches});
            }

            std::unordered_set<std::string> seen_names;
            seen_names.reserve(model.tensors.size() * 2u);
            for (const auto &t : model.tensors)
                seen_names.insert(t.name);

            std::vector<GGUFTensorInfo> expanded;
            expanded.reserve(model.tensors.size() + 256u);
            size_t split_count = 0;

            for (const auto &t : model.tensors)
            {
                std::string_view prefix, suffix;
                const FusedPairSpec *matched = nullptr;
                if (parseBlockPrefixAndSuffix(t.name, prefix, suffix))
                {
                    for (const auto &spec : specs)
                    {
                        if (suffix == spec.fused_suffix)
                        {
                            matched = &spec;
                            break;
                        }
                    }
                }
                if (!matched)
                {
                    expanded.push_back(t);
                    continue;
                }

                if (t.dimensions.size() != 2u)
                {
                    throw std::invalid_argument(
                        "[ModelLoader] " + arch + " fused tensor '" + t.name + "' must be 2D");
                }
                const uint64_t rows = t.dimensions[0];
                const uint64_t cols = t.dimensions[1];
                const uint64_t expected_rows = matched->first_rows + matched->second_rows;
                if (rows != expected_rows || cols == 0)
                {
                    throw std::invalid_argument(
                        "[ModelLoader] " + arch + " fused tensor '" + t.name + "' row count " +
                        std::to_string(rows) + " disagrees with metadata split " +
                        std::to_string(matched->first_rows) + "+" + std::to_string(matched->second_rows));
                }

                const uint64_t block_size = t.isQuantized() ? static_cast<uint64_t>(t.getBlockSize()) : 1u;
                const uint64_t type_size = static_cast<uint64_t>(t.getTypeSize());
                if (block_size == 0 || type_size == 0 || (cols % block_size) != 0)
                {
                    throw std::invalid_argument(
                        "[ModelLoader] " + arch + " fused tensor '" + t.name +
                        "' columns (" + std::to_string(cols) + ") are not aligned to block size " +
                        std::to_string(block_size));
                }
                const uint64_t blocks_per_row = cols / block_size;
                if (blocks_per_row > std::numeric_limits<uint64_t>::max() / type_size)
                {
                    throw std::invalid_argument(
                        "[ModelLoader] " + arch + " fused tensor '" + t.name + "' row byte stride overflows");
                }
                const uint64_t row_bytes = blocks_per_row * type_size;
                if (rows > std::numeric_limits<uint64_t>::max() / row_bytes ||
                    rows * row_bytes != t.size_bytes)
                {
                    throw std::invalid_argument(
                        "[ModelLoader] " + arch + " fused tensor '" + t.name +
                        "' byte extent disagrees with row_bytes * rows");
                }

                const uint64_t first_bytes = matched->first_rows * row_bytes;
                const uint64_t second_bytes = matched->second_rows * row_bytes;
                if (t.offset > std::numeric_limits<uint64_t>::max() - first_bytes)
                {
                    throw std::invalid_argument(
                        "[ModelLoader] " + arch + " fused tensor '" + t.name + "' slice offset overflows");
                }

                std::string name_a(prefix);
                name_a.append(matched->first_suffix);
                std::string name_b(prefix);
                name_b.append(matched->second_suffix);
                if (seen_names.count(name_a) != 0 || seen_names.count(name_b) != 0)
                {
                    throw std::invalid_argument(
                        "[ModelLoader] " + arch + " fused tensor '" + t.name +
                        "' collides with existing canonical tensor '" + name_a + "' or '" + name_b + "'");
                }
                seen_names.insert(name_a);
                seen_names.insert(name_b);

                GGUFTensorInfo slice_a = t;
                slice_a.name = std::move(name_a);
                slice_a.dimensions = {matched->first_rows, cols};
                slice_a.offset = t.offset;
                slice_a.size_bytes = first_bytes;

                GGUFTensorInfo slice_b = t;
                slice_b.name = std::move(name_b);
                slice_b.dimensions = {matched->second_rows, cols};
                slice_b.offset = t.offset + first_bytes;
                slice_b.size_bytes = second_bytes;

                expanded.push_back(std::move(slice_a));
                expanded.push_back(std::move(slice_b));
                ++split_count;
            }

            model.tensors = std::move(expanded);
            model.tensor_count = model.tensors.size();
            LOG_INFO("[ModelLoader] Normalized " << split_count
                     << " fused " << arch << " GGUF tensors into exact disjoint canonical row slices (total tensors="
                     << model.tensors.size() << ")");
        }

        /**
         * @brief Canonicalize GGML tensor dimensions from GGUF header storage.
         *
         * GGML tensors are 4D internally; exporters such as Unsloth/llama-quantize may emit
         * 1D/2D/3D tensors with n_dims == 4 and trailing singleton dimensions (e.g.
         * [3072, 262144, 1, 1], [3072, 1, 1, 1], [768, 4096, 512, 1]). Strip trailing 1s
         * when exported as 4D, then swap 2D dimensions to row-major [rows, cols].
         */
        void normalizeGGUFTensorDimensions(std::vector<uint64_t> &dims, uint32_t raw_n_dims)
        {
            while (dims.size() > 2 && dims.back() == 1)
            {
                dims.pop_back();
            }
            if (raw_n_dims == 4 && dims.size() == 2 && dims[1] == 1)
            {
                dims.pop_back();
            }
            if (dims.size() == 2)
            {
                std::swap(dims[0], dims[1]);
            }
        }

        /**
         * @brief Split NemoChonk GDP step-grouped tensors into exact zero-copy per-step slices.
         *
         * In upstream PR #35028 NemoChonk GGUF exports, GDP layers store:
         *   - attn_k.weight    [3 * H * d_k, d_model] -> gdp_k{0,1,2}.weight [H * d_k, d_model]
         *   - attn_v.weight    [3 * H * d_v, d_model] -> gdp_v{0,1,2}.weight [H * d_v, d_model]
         *   - ssm_beta.weight  [3 * H,       d_model] -> gdp_beta{0,1,2}.weight [H, d_model]
         *   - ssm_conv1d.weight [H*(d_k + 3*(d_k+d_v)), 4] -> gdp_conv_{q,k0..2,v0..2}.weight
         *
         * Splitting into zero-copy offset slices allows standard ColumnParallel + ProportionalHeads
         * sharding across any TP degree dividing H=24 without touching WeightManager or copying bytes.
         */
        void normalizeNemoChonkGDPTensors(GGUFModel &model)
        {
            if (model.architecture != "nemochonk")
                return;

            auto getPositiveMeta = [&](const std::string &key) -> uint64_t {
                const auto it = model.metadata.find(key);
                if (it == model.metadata.end())
                    throw std::invalid_argument("[ModelLoader] nemochonk GDP normalization missing " + key);
                const uint64_t v = it->second.asUInt64Checked();
                if (v == 0)
                    throw std::invalid_argument("[ModelLoader] nemochonk GDP normalization requires positive " + key);
                return v;
            };

            const uint64_t h = getPositiveMeta("nemochonk.ssm.group_count");
            const uint64_t d = getPositiveMeta("nemochonk.ssm.state_size");
            const uint64_t inner = getPositiveMeta("nemochonk.ssm.inner_size");
            const uint64_t r = 3u;
            const uint64_t hd = h * d;
            const uint64_t hv = inner;

            auto parseBlock = [](std::string_view name, std::string_view &prefix, std::string_view &suffix) -> bool {
                if (!name.starts_with("blk."))
                    return false;
                const size_t dot = name.find('.', 4);
                if (dot == std::string_view::npos || dot == 4)
                    return false;
                for (size_t i = 4; i < dot; ++i)
                    if (name[i] < '0' || name[i] > '9')
                        return false;
                prefix = name.substr(0, dot + 1);
                suffix = name.substr(dot + 1);
                return true;
            };

            auto appendRowSlices = [](std::vector<GGUFTensorInfo> &out,
                                      const GGUFTensorInfo &src,
                                      std::string_view prefix,
                                      const std::vector<std::pair<const char *, uint64_t>> &slices) {
                if (src.dimensions.size() != 2u)
                    throw std::invalid_argument("[ModelLoader] nemochonk GDP tensor '" + src.name + "' must be 2D");
                const uint64_t total_rows = src.dimensions[0];
                const uint64_t cols = src.dimensions[1];
                uint64_t sum_rows = 0;
                for (const auto &s : slices)
                    sum_rows += s.second;
                if (sum_rows != total_rows || cols == 0)
                    throw std::invalid_argument("[ModelLoader] nemochonk GDP tensor '" + src.name + "' row mismatch");
                const uint64_t block_size = src.isQuantized() ? static_cast<uint64_t>(src.getBlockSize()) : 1u;
                const uint64_t type_size = static_cast<uint64_t>(src.getTypeSize());
                if (block_size == 0 || type_size == 0 || (cols % block_size) != 0)
                    throw std::invalid_argument("[ModelLoader] nemochonk GDP tensor '" + src.name + "' block alignment mismatch");
                const uint64_t row_bytes = (cols / block_size) * type_size;
                uint64_t byte_off = 0;
                for (const auto &[suffix, rows] : slices)
                {
                    const uint64_t slice_bytes = rows * row_bytes;
                    GGUFTensorInfo part = src;
                    part.name = std::string(prefix) + suffix;
                    part.dimensions = {rows, cols};
                    part.offset = src.offset + byte_off;
                    part.size_bytes = slice_bytes;
                    out.push_back(std::move(part));
                    byte_off += slice_bytes;
                }
            };

            std::vector<GGUFTensorInfo> expanded;
            expanded.reserve(model.tensors.size() + 384u);
            size_t split_count = 0;

            for (const auto &t : model.tensors)
            {
                std::string_view prefix, suffix;
                if (parseBlock(t.name, prefix, suffix) && t.dimensions.size() == 2u)
                {
                    if (suffix == "attn_k.weight" && t.dimensions[0] == r * hd)
                    {
                        appendRowSlices(expanded, t, prefix, {
                            {"gdp_k0.weight", hd}, {"gdp_k1.weight", hd}, {"gdp_k2.weight", hd}});
                        ++split_count;
                        continue;
                    }
                    if (suffix == "attn_v.weight" && t.dimensions[0] == r * hv)
                    {
                        appendRowSlices(expanded, t, prefix, {
                            {"gdp_v0.weight", hv}, {"gdp_v1.weight", hv}, {"gdp_v2.weight", hv}});
                        ++split_count;
                        continue;
                    }
                    if (suffix == "ssm_beta.weight" && t.dimensions[0] == r * h)
                    {
                        appendRowSlices(expanded, t, prefix, {
                            {"gdp_beta0.weight", h}, {"gdp_beta1.weight", h}, {"gdp_beta2.weight", h}});
                        ++split_count;
                        continue;
                    }
                    if (suffix == "ssm_conv1d.weight" && t.dimensions[0] == hd + r * (hd + hv))
                    {
                        appendRowSlices(expanded, t, prefix, {
                            {"gdp_conv_q.weight", hd},
                            {"gdp_conv_k0.weight", hd}, {"gdp_conv_k1.weight", hd}, {"gdp_conv_k2.weight", hd},
                            {"gdp_conv_v0.weight", hv}, {"gdp_conv_v1.weight", hv}, {"gdp_conv_v2.weight", hv}});
                        ++split_count;
                        continue;
                    }
                }
                expanded.push_back(t);
            }

            if (split_count > 0)
            {
                model.tensors = std::move(expanded);
                model.tensor_count = model.tensors.size();
                LOG_INFO("[ModelLoader] Normalized " << split_count
                         << " nemochonk GDP tensors into zero-copy per-step head-shardable slices (total tensors="
                         << model.tensors.size() << ")");
            }
        }

        bool isNemoChonkFP32ControlTensor(const std::string &architecture, const std::string &name)
        {
            if (architecture != "nemochonk")
                return false;
            return name == "hc_head_read.weight" ||
                   name.find(".hc_attn_") != std::string::npos ||
                   name.find(".hc_ffn_") != std::string::npos ||
                   name.find(".hc_moe_") != std::string::npos ||
                   name.find(".gdp_conv_") != std::string::npos ||
                   name.find(".ssm_a.weight") != std::string::npos ||
                   name.find(".ssm_dt.bias") != std::string::npos ||
                   name.find(".ssm_norm.weight") != std::string::npos ||
                   name.find(".indexer.q_norm.") != std::string::npos ||
                   name.find(".indexer.k_norm.") != std::string::npos ||
                   name.find(".exp_probs_b.bias") != std::string::npos ||
                   name.find(".ffn_routed_norm.weight") != std::string::npos ||
                   name.find(".ffn_pre_exp_norm.weight") != std::string::npos;
        }

        float decodeF16Control(uint16_t h) noexcept
        {
            const uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
            const uint32_t exp = (h >> 10) & 0x1Fu;
            const uint32_t mant = h & 0x3FFu;
            uint32_t bits = 0;
            if (exp == 0)
            {
                if (mant == 0)
                    bits = sign;
                else
                {
                    const float v = static_cast<float>(mant) * (1.0f / 16777216.0f);
                    return sign ? -v : v;
                }
            }
            else if (exp == 31)
                bits = sign | 0x7F800000u | (mant << 13);
            else
                bits = sign | ((exp + 112u) << 23) | (mant << 13);
            float out = 0.0f;
            std::memcpy(&out, &bits, sizeof(float));
            return out;
        }

        float decodeBF16Control(uint16_t b) noexcept
        {
            const uint32_t bits = static_cast<uint32_t>(b) << 16;
            float out = 0.0f;
            std::memcpy(&out, &bits, sizeof(float));
            return out;
        }
    } // namespace

    // =============================================================================
    // GGUF MODEL HELPERS
    // =============================================================================

    void GGUFModel::rebuildTensorIndex()
    {
        tensor_index.clear();
        tensor_index.reserve(tensors.size());
        for (size_t i = 0; i < tensors.size(); ++i)
        {
            tensor_index.emplace(tensors[i].name, i);
        }
    }

    bool GGUFModel::hasMetadata(const std::string &key) const
    {
        return metadata.find(key) != metadata.end();
    }

    GGUFTensorInfo *GGUFModel::findTensor(const std::string &name)
    {
        if (tensor_index.size() == tensors.size())
        {
            const auto it = tensor_index.find(name);
            if (it != tensor_index.end() && it->second < tensors.size() &&
                tensors[it->second].name == name)
            {
                return &tensors[it->second];
            }
            return nullptr;
        }
        for (auto &t : tensors)
        {
            if (t.name == name)
                return &t;
        }
        return nullptr;
    }

    const GGUFTensorInfo *GGUFModel::findTensor(const std::string &name) const
    {
        if (tensor_index.size() == tensors.size())
        {
            const auto it = tensor_index.find(name);
            if (it != tensor_index.end() && it->second < tensors.size() &&
                tensors[it->second].name == name)
            {
                return &tensors[it->second];
            }
            return nullptr;
        }
        for (const auto &t : tensors)
        {
            if (t.name == name)
                return &t;
        }
        return nullptr;
    }

    // =============================================================================
    // GGUF LOADER
    // =============================================================================

    /** @brief Keeps duplicate block names in their original draft namespace for its entire lifetime. */
    struct ModelLoader::DrafterSource
    {
        DrafterOrigin origin;
        std::unique_ptr<ModelLoader> loader;
        deepseek4::DeepSeekV4DrafterManifest manifest;
        std::string artifact_identity;

        /** @brief Authenticate the exact child directory and seal its ordered source revision at setup. */
        DrafterSource(const ModelLoader &target, std::unique_ptr<ModelLoader> draft, DrafterOrigin source)
            : origin(source), loader(std::move(draft)), manifest(target.getModel(), loader->getModel())
        {
            const auto &record = loader->drafter_record_;
            if (record && record->method != manifest.method())
                throw std::invalid_argument("DeepSeek-V4 drafter manifest names method '" +
                    std::string(drafterMethodName(record->method)) + "', its directory is '" +
                    std::string(drafterMethodName(manifest.method())) + "'");
            requireOriginalTarget(target);
            // Prefix identity uses the same source revision convention as the SSD
            // archive namespace. Do not query path revisions on later requests.
            const auto paths = target.artifactPaths();
            std::vector<std::filesystem::path> pair(paths.begin(), paths.end());
            if (origin == DrafterOrigin::External)
                for (const auto &path : loader->artifactPaths()) pair.emplace_back(path);
            std::string error;
            const auto identity = sha256FileSetIdentityHex(pair, &error);
            if (!identity) throw std::invalid_argument("DeepSeek-V4 drafter source revision is unavailable: " + error);
            artifact_identity = *identity;
        }

    private:
        /**
         * @brief Reject a drafter trained against another checkpoint of the same shape.
         * @details Equal geometry proves nothing: V4-Flash and Vision-Exp agree in every
         * shape and in the tokenizer. The drafter borrows the target's embedding and head,
         * so sampled rows of these tables identify the checkpoint it belongs to. A target
         * whose tables are requantized cannot be compared by bits; then both files must
         * not name different base models.
         */
        void requireOriginalTarget(const ModelLoader &target) const
        {
            const auto &record = loader->drafter_record_;
            const std::array names{"token_embd.weight", "output.weight"};
            const auto observed = target.sampledBF16Rows(names, DrafterArtifactManifest::kDigestRows);
            const auto foreign = [](const std::string &why) {
                return std::invalid_argument("DeepSeek-V4 drafter belongs to another target checkpoint: " + why);
            };
            if (observed && record)
            {
                if (sha256BytesHex(*observed) != record->targetRowsSha256)
                    throw foreign("its source embedding/head rows differ from this target");
                return;
            }
            // llama.cpp's MTP-only file repeats both tables instead of a digest.
            if (const auto repeated = observed ? loader->sampledBF16Rows(names, DrafterArtifactManifest::kDigestRows) : std::nullopt)
            {
                if (*repeated != *observed) throw foreign("its repeated embedding/head rows differ from this target");
                return;
            }
            const auto name = [](std::string url) {
                while (!url.empty() && url.back() == '/') url.pop_back();
                url.erase(0, url.rfind('/') == std::string::npos ? 0 : url.rfind('/') + 1);
                std::ranges::transform(url, url.begin(), [](unsigned char c) { return std::tolower(c); });
                return url;
            };
            const auto base = target.getModel().metadata.find("general.base_model.0.repo_url");
            if (record && !record->sourceRepository.empty() && base != target.getModel().metadata.end())
            {
                if (name(record->sourceRepository) != name(base->second.asString()))
                    throw foreign("it was exported from " + record->sourceRepository + ", the target from " + base->second.asString());
                return;
            }
            LOG_WARN("[ModelLoader] The drafter carries no identity that can be compared with this target; only its "
                     "geometry and token space were checked. Export it with scripts/deepseek4/export_drafter_gguf.py");
        }
    };

    ModelLoader::ModelLoader(TensorFactory *factory)
        : factory_(factory), loaded_(false)
    {
        // Create default factory if none provided
        // This is only really used to simplify testing. Normally we expect a factory.
        if (!factory_)
        {
            // Create a single-rank IMPIContext for the factory
            // (rank=0, world_size=1, no actual MPI comm)
            owned_mpi_ctx_ = std::make_shared<MPIContext>(0, 1, MPI_COMM_NULL);
            owned_factory_ = std::make_unique<TensorFactory>(*owned_mpi_ctx_);
            factory_ = owned_factory_.get();
            LOG_WARN("[ModelLoader] Created internal TensorFactory with single-rank MPI context (testing only!)");
        }
    }

    ModelLoader::~ModelLoader()
    {
        closeReadFds();
    }

    void ModelLoader::closeReadFds() noexcept
    {
#if !defined(_WIN32)
        for (const int fd : read_fds_)
        {
            if (fd >= 0)
                ::close(fd);
        }
#endif
        read_fds_.clear();
    }

    void ModelLoader::bindSharedPredictor(
        const SharedPredictorGGUFSource &source,
        SharedPredictorMaterialization materialization,
        bool repack_q4_0)
    {
        std::lock_guard lock(source_mutex_);
        if (!loaded_ || predictor_loader_ || drafter_source_ || tensor_sources_sealed_.load(std::memory_order_relaxed))
            throw std::logic_error("Shared predictor binding requires one loaded, unbound, unmaterialized target");
        if (materialization != SharedPredictorMaterialization::Active && materialization != SharedPredictorMaterialization::Inactive)
            throw std::invalid_argument("Unknown shared predictor materialization policy");
        const auto capabilities = modelCapabilitiesOf(model_.architecture);
        if (capabilities.predictor_pairing == ModelPredictorPairing::None)
            throw std::invalid_argument(std::string(capabilities.drafter_message));
        const bool target_owned = capabilities.predictor_pairing == ModelPredictorPairing::TargetOwnedDrafter;
        auto candidate = std::make_unique<ModelLoader>(factory_);
        // Disabled DSpark authenticates metadata and keeps the file identity, not a payload mapping.
        candidate->setUseMmap(use_mmap_ && (!target_owned || materialization == SharedPredictorMaterialization::Active));
        candidate->setSkipMmapCacheEviction(skip_mmap_cache_eviction_);
        candidate->setPayloadAccessPattern(payload_access_pattern_ == ModelPayloadAccessPattern::DenseCpuResident
            ? ModelPayloadAccessPattern::SparseSelection : payload_access_pattern_);
        candidate->loadModel(source.path());
        repacked_q4_0_tensor_infos_.clear();
        if (model_.architecture == "nemochonk")
        {
            auto nc_manifest = std::make_unique<NemoChonkSidecarManifest>(model_, candidate->getModel());
            predictor_materialization_ = materialization;
            predictor_repack_q4_0_ = repack_q4_0;
            nemochonk_predictor_manifest_ = std::move(nc_manifest);
            predictor_loader_ = std::move(candidate);
            return;
        }
        if (target_owned)
        {
            // The Q4_0 lever rewrites Qwen's sidecar predictor manifest. A V4
            // drafter has no such manifest, so the request would be silently lost.
            if (repack_q4_0)
                throw std::invalid_argument("Predictor Q4_0 repack does not apply to a DeepSeek-V4 drafter");
            // V4 target and draft both contain blk.* roles. Never install the draft as a main
            // name-based source: even identical roles must resolve to their own file and context.
            candidate->sealTensorSources();
            drafter_source_ = std::make_unique<DrafterSource>(*this, std::move(candidate), DrafterOrigin::External);
        }
        else
        {
            auto manifest = std::make_unique<Qwen4ExpSidecarManifest>(model_, candidate->getModel());
            if (repack_q4_0)
            {
                for (const auto &entry : manifest->sources())
                {
                    if (entry.source == Qwen4ExpTensorSource::Predictor &&
                        PreparedWeightRepresentationContract::isPredictorQ4_0RepackCandidate(
                            entry.tensor.name, ggufToTensorType(entry.tensor.type), entry.consumed, true))
                    {
                        GGUFTensorInfo repacked = entry.tensor;
                        repacked.type = GGUFTensorType::Q4_0;
                        size_t total_elements = 1;
                        for (const auto dim : repacked.dimensions)
                            total_elements *= static_cast<size_t>(dim);
                        repacked.size_bytes = predictorQ4_0ByteSize(total_elements);
                        repacked_q4_0_tensor_infos_.emplace(repacked.name, std::move(repacked));
                    }
                }
            }
            predictor_manifest_ = std::move(manifest);
            predictor_loader_ = std::move(candidate);
        }
        predictor_materialization_ = materialization;
        predictor_repack_q4_0_ = repack_q4_0;
        // Publish the completed pair only after both source ownership and policy are set.
        if (target_owned) tensor_sources_sealed_.store(true, std::memory_order_release);
    }

    void ModelLoader::bindEmbeddedDrafter(SharedPredictorMaterialization materialization)
    {
        std::lock_guard lock(source_mutex_);
        if (!loaded_ || !embedsDrafter() || predictor_loader_ || drafter_source_ ||
            tensor_sources_sealed_.load(std::memory_order_relaxed))
            throw std::logic_error("Embedded drafter binding requires one loaded, unbound, unmaterialized target that embeds a drafter");
        auto candidate = std::make_unique<ModelLoader>(factory_);
        candidate->setUseMmap(use_mmap_ && materialization == SharedPredictorMaterialization::Active);
        candidate->setSkipMmapCacheEviction(skip_mmap_cache_eviction_);
        candidate->setPayloadAccessPattern(payload_access_pattern_ == ModelPayloadAccessPattern::DenseCpuResident
            ? ModelPayloadAccessPattern::SparseSelection : payload_access_pattern_);
        candidate->directory_view_ = GGUFDirectoryView::EmbeddedDrafter;
        candidate->loadModel(file_path_);
        candidate->sealTensorSources();
        drafter_source_ = std::make_unique<DrafterSource>(*this, std::move(candidate), DrafterOrigin::Embedded);
        predictor_materialization_ = materialization;
        tensor_sources_sealed_.store(true, std::memory_order_release);
    }

    void ModelLoader::bindRequestedDrafter(const std::optional<SharedPredictorGGUFSource> &external,
        SharedPredictorMaterialization materialization, bool repack_q4_0)
    {
        if (external) bindSharedPredictor(*external, materialization, repack_q4_0);
        else if (embedsDrafter()) bindEmbeddedDrafter(materialization);
    }

    std::optional<std::string> ModelLoader::sampledBF16Rows(std::span<const char *const> names, std::uint64_t rows) const
    {
        std::string bytes;
        for (const auto *name : names)
        {
            const auto *info = model_.findTensor(name);
            if (!info || info->dimensions.size() != 2 || info->dimensions[0] == 0 ||
                (info->type != GGUFTensorType::BF16 && info->type != GGUFTensorType::F32))
                return std::nullopt;
            const auto count = info->dimensions[0], width = info->dimensions[1];
            const auto cell = info->type == GGUFTensorType::BF16 ? sizeof(std::uint16_t) : sizeof(std::uint32_t);
            std::ifstream file(info->split_idx == 0 ? file_path_ : model_.split_paths.at(info->split_idx), std::ios::binary);
            std::vector<char> row(width * cell);
            for (std::uint64_t i = 0; i < rows; ++i)
            {
                file.seekg(static_cast<std::streamoff>(getDataOffset(info) + info->offset + i * count / rows * row.size()));
                if (!file.read(row.data(), static_cast<std::streamsize>(row.size())))
                    throw std::runtime_error(std::string("Cannot read identity rows of ") + name);
                // BF16 is the upper half of a little-endian F32. A set lower half is
                // not a rounding difference to ignore: it is another checkpoint's value.
                if (cell == sizeof(std::uint16_t)) bytes.append(row.begin(), row.end());
                else
                    for (std::uint64_t c = 0; c < width; ++c)
                    {
                        if (row[4 * c] != 0 || row[4 * c + 1] != 0) return std::string{};
                        bytes.append({row[4 * c + 2], row[4 * c + 3]});
                    }
            }
        }
        return bytes;
    }

    std::shared_ptr<TensorBase> ModelLoader::maybeRepackQ8ToQ4_0(
        const std::string &tensor_name,
        std::shared_ptr<TensorBase> loaded,
        WeightPrecision requested_precision)
    {
        if (!loaded)
            return loaded;
        const auto info_it = repacked_q4_0_tensor_infos_.find(tensor_name);
        if (info_it == repacked_q4_0_tensor_infos_.end())
            return loaded;
        if (loaded->native_type() != TensorType::Q8_0)
            throw std::logic_error(
                "[ModelLoader] Predictor Q4_0 repack expected native Q8_0 source for " + tensor_name);
        const size_t src_bytes = loaded->size_bytes();
        if (src_bytes % sizeof(Q8_0Block) != 0u)
            throw std::logic_error(
                "[ModelLoader] Predictor Q4_0 repack byte count is not block-aligned for " + tensor_name);
        const size_t num_blocks = src_bytes / sizeof(Q8_0Block);
        const size_t dst_bytes = num_blocks * sizeof(Q4_0Block);
        std::vector<uint8_t> q4_raw(dst_bytes);
        transcodeQ8_0BlocksToQ4_0(
            reinterpret_cast<const Q8_0Block *>(loaded->raw_data()),
            reinterpret_cast<Q4_0Block *>(q4_raw.data()),
            num_blocks);
        const auto shape = loaded->shape();
        switch (requested_precision)
        {
        case WeightPrecision::CONVERT_TO_FP32:
            return dequantizeToFP32(&info_it->second, shape, q4_raw);
        case WeightPrecision::CONVERT_TO_INT8:
            return dequantizeToINT8(&info_it->second, shape, q4_raw);
        default:
            if (factory_)
                return factory_->createQuantized(TensorType::Q4_0, shape, q4_raw);
            return std::make_shared<Q4_0Tensor>(shape, q4_raw);
        }
    }

    void ModelLoader::sealTensorSources()
    {
        std::lock_guard lock(source_mutex_);
        tensor_sources_sealed_.store(true, std::memory_order_release);
    }

    ModelLoader *ModelLoader::sealAndSelectTensorSource(const std::string &name)
    {
        if (!tensor_sources_sealed_.load(std::memory_order_acquire))
        {
            std::lock_guard lock(source_mutex_);
            tensor_sources_sealed_.store(true, std::memory_order_release);
        }
        if (predictor_loader_ && predictor_loader_->hasTensor(name))
        {
            if (predictor_materialization_ != SharedPredictorMaterialization::Active)
                throw std::logic_error("Inactive shared predictor is metadata-only and cannot materialize tensor " + name);
            return predictor_loader_.get();
        }
        return nullptr;
    }

    void ModelLoader::requireSharedPredictorSource(
        const std::optional<SharedPredictorGGUFSource>& requested,
        SharedPredictorMaterialization materialization,
        bool repack_q4_0) const
    {
        std::lock_guard lock(source_mutex_);
        const auto *retained = drafter_source_ ? drafter_source_->loader.get() : predictor_loader_.get();
        const bool embedded = drafter_source_ && drafter_source_->origin == DrafterOrigin::Embedded;
        if (embedded ? requested.has_value()
                     : bool(retained) != requested.has_value() || (retained && retained->file_path_ != requested->path()))
            throw std::invalid_argument("Preloaded ModelContext shared predictor source does not match --mtp-model");
        if (retained && predictor_materialization_ != materialization)
            throw std::invalid_argument("Preloaded ModelContext shared predictor materialization policy does not match active MTP");
        if(predictor_loader_ && predictor_repack_q4_0_!=repack_q4_0)
            throw std::invalid_argument("Preloaded ModelContext shared predictor Q4_0 repack policy does not match --mtp-draft-q4-predictor");
    }

    const GGUFModel *ModelLoader::ggufPredictorDirectory() const noexcept
    {
        return predictor_loader_ ? &predictor_loader_->getModel() : nullptr;
    }

    const Qwen4ExpSidecarManifest *ModelLoader::predictorManifest() const noexcept
    {
        return predictor_manifest_.get();
    }

    const deepseek4::DeepSeekV4DrafterManifest *ModelLoader::drafterManifest() const noexcept
    {
        return drafter_source_ ? &drafter_source_->manifest : nullptr;
    }

    std::optional<std::string_view> ModelLoader::drafterArtifactIdentity() const noexcept
    {
        return drafter_source_ ? std::optional<std::string_view>{drafter_source_->artifact_identity} : std::nullopt;
    }

    std::optional<DrafterOrigin> ModelLoader::drafterOrigin() const noexcept
    {
        return drafter_source_ ? std::optional{drafter_source_->origin} : std::nullopt;
    }

    ModelLoader &ModelLoader::requireActiveDrafterSource()
    {
        if (!drafter_source_ || predictor_materialization_ != SharedPredictorMaterialization::Active)
            throw std::logic_error("DSpark preparation requires an active authenticated draft source");
        return *drafter_source_->loader;
    }

    const NemoChonkSidecarManifest *ModelLoader::nemoChonkPredictorManifest() const noexcept
    {
        return nemochonk_predictor_manifest_.get();
    }

    std::vector<std::string> ModelLoader::artifactPaths() const
    {
        auto paths = model_.split_paths;
        if (paths.empty() && !file_path_.empty()) paths.push_back(file_path_);
        // An embedded drafter lives in the target's own files.
        const bool embedded = drafter_source_ && drafter_source_->origin == DrafterOrigin::Embedded;
        if (const auto *source = drafter_source_ ? drafter_source_->loader.get() : predictor_loader_.get(); source && !embedded)
        {
            const auto predictor_paths = source->artifactPaths();
            paths.insert(paths.end(), predictor_paths.begin(), predictor_paths.end());
        }
        return paths;
    }

    ImmutableRowTableSource ModelLoader::immutableRowTableSource() const
    {
        const auto *table = model_.findTensor("per_layer_token_embd.weight");
        if (!table || table->dimensions.size() != 2)
            throw std::invalid_argument("native table requires its original canonical [rows,columns] tensor");
        const auto split = static_cast<std::size_t>(table->split_idx);
        const auto paths = artifactPaths();
        if (split >= paths.size())
            throw std::invalid_argument("native table source shard is absent from immutable artifact identity");
        const auto data_offset = model_.split_count > 1
            ? model_.split_data_offsets.at(split) : model_.data_offset;
        if (table->offset > std::numeric_limits<std::uint64_t>::max() - data_offset)
            throw std::overflow_error("native table source file offset overflow");
        ImmutableRowTableSource source{
            .path = paths.at(split),
            .tensor_name = table->name,
            .file_offset = data_offset + table->offset,
            .rows = table->dimensions[0],
            .row_elements = table->dimensions[1],
            .format = table->type,
        };
        if (source.tensorBytes() != table->size_bytes)
            throw std::invalid_argument("native table extent differs from its original tensor directory");
        return source;
    }

    bool ModelLoader::loadModel(const std::string &file_path)
    {
        std::lock_guard lock(source_mutex_);
        if (predictor_loader_ || tensor_sources_sealed_.load(std::memory_order_relaxed))
            throw std::logic_error("Cannot replace model source after predictor binding or tensor materialization");
        // Close any existing file
        closeReadFds();
        model_.tensor_index.clear();
        if (file_stream_.is_open())
        {
            file_stream_.close();
        }

        // Open Model file
        file_stream_.open(file_path, std::ios::binary);
        if (!file_stream_)
        {
            throw std::runtime_error("[ModelLoader] Failed to open GGUF file: " + file_path);
        }
#if !defined(_WIN32)
        read_fds_.assign(1u, openReadOnlyDescriptor(file_path));
#endif

        file_path_ = file_path;

        // Parse Model structure
        if (!parseHeader())
        {
            throw std::runtime_error("[ModelLoader] Invalid GGUF header (corrupted or truncated): " + file_path);
        }

        if (!parseMetadata())
        {
            throw std::runtime_error("[ModelLoader] Failed to parse GGUF metadata (corrupted): " + file_path);
        }

        if (!parseTensorInfo())
        {
            throw std::runtime_error("[ModelLoader] Failed to parse GGUF tensor directory (corrupted): " + file_path);
        }

        // One file may hold a target and its drafter. Select one directory
        // before any architecture, layer count or tensor role is derived.
        embeds_drafter_ = declaresEmbeddedDrafter(model_);
        drafter_record_ = projectDrafterMetadata(model_, directory_view_);

        // Extract model hyperparameters from metadata
        extractModelMetadata();

        // Check for multi-part GGUF metadata
        auto split_count_it = model_.metadata.find("split.count");
        if (split_count_it != model_.metadata.end())
        {
            model_.split_count = static_cast<uint16_t>(split_count_it->second.asUInt32());
        }

        auto split_no_it = model_.metadata.find("split.no");
        if (split_no_it != model_.metadata.end())
        {
            model_.split_no = static_cast<uint16_t>(split_no_it->second.asUInt32());
        }

        // Calculate data offset (32-byte aligned after header/metadata)
        std::streampos pos = file_stream_.tellg();
        uint64_t cur = static_cast<uint64_t>(pos);
        uint64_t align = model_.alignment ? model_.alignment : 32;
        uint64_t aligned = (cur + align - 1) / align * align;

        if (aligned != cur)
        {
            file_stream_.seekg(static_cast<std::streamoff>(aligned), std::ios::beg);
            if (!file_stream_)
            {
                throw std::runtime_error("[ModelLoader] Failed to seek to aligned data offset (file corruption or disk error): " + file_path);
            }
        }

        model_.data_offset = aligned;

        // Load additional split files if this is a multi-part GGUF
        if (model_.split_count > 1)
        {
            if (!loadSplitFiles())
            {
                throw std::runtime_error("[ModelLoader] Failed to load split files for multi-part GGUF: " + file_path);
            }
        }
        projectDrafterTensors(model_, directory_view_, drafter_record_, embeds_drafter_);
        if (embedsDrafter() && modelCapabilitiesOf(model_.architecture).predictor_pairing != ModelPredictorPairing::TargetOwnedDrafter)
            throw std::invalid_argument("[ModelLoader] Architecture '" + model_.architecture + "' does not support an embedded drafter directory");
        normalizeFusedRowTensors(model_);
        normalizeNemoChonkGDPTensors(model_);
        model_.rebuildTensorIndex();

        LOG_DEBUG("[ModelLoader] Loaded " << file_path);
        LOG_DEBUG("  Architecture: " << model_.architecture);
        LOG_DEBUG("  Layers: " << model_.block_count);
        LOG_DEBUG("  Hidden size: " << model_.embedding_length);
        LOG_DEBUG("  Vocab size: " << model_.vocab_size);
        LOG_DEBUG("  Heads: " << model_.head_count << " (KV: " << model_.head_count_kv << ")");
        LOG_DEBUG("  Tensors: " << model_.tensor_count);
        if (model_.split_count > 1)
        {
            LOG_DEBUG("  Split files: " << model_.split_count);
        }

        // The merged original directory is available before any source mmap.
        // A separately owned row table forbids whole-source prefault even when
        // ordinary CPU weights retain borrowed source pages for inference.
        for (const auto &tensor : model_.tensors)
            payload_access_pattern_ = resolveModelPayloadAccessPattern(
                payload_access_pattern_, inferWeightRole(tensor.name));

        // Source mappings retain only original address/file provenance. Final
        // CPU population now has an admitted consumer root and bounded reads;
        // no socket count, dense role or source access hint may prefault the
        // complete GGUF before that owner exists. SSD row-table final mappings
        // are a separate explicit storage policy, not these source views.
        const bool device_staging = payload_access_pattern_ == ModelPayloadAccessPattern::DeviceStaging;
        const int mmap_numa_node = device_staging ? -1 : (factory_ ? factory_->getNumaNode() : -1);
        constexpr auto mmap_prefault_policy = MmapRegion::PrefaultPolicy::DemandPaged;
        if (use_mmap_)
        {
            mmap_region_ = MmapRegion::create(
                file_path,
                mmap_numa_node,
                skip_mmap_cache_eviction_,
                mmap_prefault_policy);
            if (mmap_region_)
            {
                LOG_DEBUG("[ModelLoader] mmap enabled: " << file_path
                                                         << " (" << (mmap_region_->size() / (1024 * 1024)) << " MB)"
                                                         << (skip_mmap_cache_eviction_ ? " [cache-warm]" : "")
                                                         << " [payload-access="
                                                         << toString(payload_access_pattern_) << "]");

                // If multi-part, also mmap the split files
                if (model_.split_count > 1)
                {
                    split_mmap_regions_.resize(model_.split_count - 1);
                    for (uint16_t idx = 1; idx < model_.split_count; ++idx)
                    {
                        split_mmap_regions_[idx - 1] = MmapRegion::create(
                            model_.split_paths[idx],
                            mmap_numa_node,
                            skip_mmap_cache_eviction_,
                            mmap_prefault_policy);
                        if (!split_mmap_regions_[idx - 1])
                        {
                            if (mmap_numa_node >= 0)
                            {
                                throw std::runtime_error(
                                    "[ModelLoader] Required NUMA mmap failed for split file " +
                                    std::to_string(idx) + " (" + model_.split_paths[idx] +
                                    "); refusing to fall back to unbound stream loading");
                            }
                            LOG_WARN("[ModelLoader] Failed to mmap split file " << idx
                                                                                << ", falling back to ifstream for all files");
                            mmap_region_.reset();
                            split_mmap_regions_.clear();
                            break;
                        }
                    }
                }
            }
            else
            {
                if (mmap_numa_node >= 0)
                {
                    throw std::runtime_error(
                        "[ModelLoader] Required NUMA mmap failed for " + file_path +
                        "; refusing to fall back to unbound stream loading");
                }
                LOG_WARN("[ModelLoader] mmap failed, falling back to ifstream loading");
            }
        }
        else
        {
            LOG_DEBUG("[ModelLoader] mmap disabled (--no-mmap), using ifstream loading");
        }

        loaded_ = true;
        return true;
    }

    const uint8_t *ModelLoader::getMmapPtr(const GGUFTensorInfo *info) const
    {
        uint64_t data_offset = getDataOffset(info);
        if (model_.split_count > 1 && info->split_idx > 0)
        {
            // Tensor is in a split file
            const auto &region = split_mmap_regions_[info->split_idx - 1];
            return region->data() + data_offset + info->offset;
        }
        return mmap_region_->data() + data_offset + info->offset;
    }

    uint64_t ModelLoader::getDataOffset(const GGUFTensorInfo *info) const
    {
        if (model_.split_count > 1)
        {
            if (info->split_idx == 0)
            {
                return model_.split_data_offsets[0];
            }
            else if (info->split_idx < model_.split_count)
            {
                return model_.split_data_offsets[info->split_idx];
            }
        }
        return model_.data_offset;
    }

    void ModelLoader::initializeTestModel(uint32_t block_count)
    {
        // Initialize minimal valid GGUFModel structure for testing
        model_.version = 3;
        model_.tensor_count = 0;
        model_.metadata_kv_count = 0;
        model_.alignment = 32;
        model_.architecture = "test";
        model_.context_length = 2048;
        model_.embedding_length = 512;
        model_.block_count = block_count;
        model_.head_count = 8;
        model_.head_count_kv = 8;
        model_.vocab_size = 1000;
        model_.rope_theta = 10000.0f;
        model_.data_offset = 0;
        model_.split_count = 1;
        model_.split_no = 0;
        model_.split_paths.resize(1, "test.gguf");
        model_.split_data_offsets.resize(1, 0);

        loaded_ = true; // Mark as "loaded" so tests don't try to load actual file

        LOG_DEBUG("[ModelLoader] Initialized test model (no file loaded)");
    }

    const GGUFTensorInfo *ModelLoader::tensorInfo(const std::string &name) const
    {
        if (const auto *info = model_.findTensor(name)) return info;
        if (const auto it = repacked_q4_0_tensor_infos_.find(name);
            it != repacked_q4_0_tensor_infos_.end())
            return &it->second;
        return predictor_loader_ ? predictor_loader_->tensorInfo(name) : nullptr;
    }

    bool ModelLoader::hasTensor(const std::string &tensor_name) const
    {
        if (!loaded_)
        {
            return false;
        }
        return model_.findTensor(tensor_name) != nullptr ||
               (predictor_loader_ && predictor_loader_->hasTensor(tensor_name));
    }

    std::optional<std::vector<size_t>> ModelLoader::getTensorShape(const std::string &name) const
    {
        if (!loaded_)
        {
            return std::nullopt;
        }
        const GGUFTensorInfo *info = model_.findTensor(name);
        if (!info && predictor_loader_) return predictor_loader_->getTensorShape(name);
        if (!info)
        {
            return std::nullopt;
        }
        return info->dimensions;
    }

    bool ModelLoader::uploadsMappedBF16(const GGUFTensorInfo &info, DeviceId device) const
    {
        return model_.architecture == "deepseek41" && device.is_gpu() && info.type == GGUFTensorType::BF16;
    }

    std::shared_ptr<TensorBase> ModelLoader::loadTensor(const std::string &tensor_name,
                                                        DeviceId device,
                                                        WeightPrecision weight_precision)
    {
        if (auto *source = sealAndSelectTensorSource(tensor_name))
        {
            if (repacked_q4_0_tensor_infos_.count(tensor_name))
                return maybeRepackQ8ToQ4_0(
                    tensor_name,
                    source->loadTensor(tensor_name, device, WeightPrecision::NATIVE),
                    weight_precision);
            return source->loadTensor(tensor_name, device, weight_precision);
        }

        if (!loaded_)
        {
            LOG_ERROR("[ModelLoader] Model not loaded");
            return nullptr;
        }

        // Find tensor metadata
        const GGUFTensorInfo *info = model_.findTensor(tensor_name);
        if (!info)
        {
            // LOG_DEBUG, not LOG_ERROR: returning nullptr is a valid result.
            // The caller (WeightManager/InferenceRunnerFactory) decides severity
            // based on whether the schema declares this weight as required or optional.
            LOG_DEBUG("[ModelLoader] Tensor not found: " << tensor_name);
            return nullptr;
        }

        // Ensure NUMA binding before allocating the temporary read buffer.
        // This guarantees raw's pages land on the correct NUMA node even if
        // membind was reset by an intervening library call or OpenMP region.
        if (factory_)
        {
            factory_->ensureNumaBinding();
        }

        // =====================================================================
        // ZERO-COPY FAST PATH: mmap + quantized + NATIVE → no allocation/copy
        //
        // When all conditions are met, we create tensors that point directly
        // into the mmap region. This eliminates:
        //   1. The ~N MB std::vector<uint8_t> raw allocation
        //   2. memcpy from mmap → raw
        //   3. memcpy from raw → tensor's internal raw_data_
        // The tensor holds a shared_ptr<MmapRegion> to keep the mapping alive.
        // =====================================================================
        if (mmap_region_ && (info->isQuantized() || uploadsMappedBF16(*info, device)) &&
            weight_precision == WeightPrecision::NATIVE && factory_)
        {
            // Bounds check
            uint64_t data_offset = getDataOffset(info);
            const MmapRegion *region = mmap_region_.get();
            if (model_.split_count > 1 && info->split_idx > 0)
            {
                region = split_mmap_regions_[info->split_idx - 1].get();
            }

            uint64_t end_offset = data_offset + info->offset + info->size_bytes;
            if (end_offset > region->size())
            {
                LOG_ERROR("[ModelLoader] Tensor data extends past end of file: " << tensor_name
                                                                                 << " (need " << end_offset << " bytes, file is " << region->size() << " bytes)");
                return nullptr;
            }

            // Direct pointer into mmap region — no allocation, no copy
            const uint8_t *src = region->data() + data_offset + info->offset;

            // Compute shape
            std::vector<size_t> shape;
            for (auto d : info->dimensions)
            {
                shape.push_back(static_cast<size_t>(d));
            }

            // Create tensor with zero-copy mmap backing
            auto mmap_owner = getMmapRegion(info);
            if (info->type == GGUFTensorType::BF16)
                return factory_->createBF16ZeroCopy(shape, src, info->size_bytes, std::move(mmap_owner));
            return factory_->createQuantizedZeroCopy(
                ggufToTensorType(info->type), shape, src, info->size_bytes, std::move(mmap_owner));
        }

        // Native floating payloads read directly into their final typed owner.
        // The raw-byte vector remains for quantized/conversion paths only: a
        // float read must not zero then copy two or three full-model buffers.
        std::vector<uint8_t> raw;
        AlignedVector<float> fp32_storage;
        AlignedVector<uint16_t> fp16_storage, bf16_storage;
        auto allocate_payload = [&]() -> uint8_t *
        {
            switch (info->type)
            {
            case GGUFTensorType::F32:
                fp32_storage.resize_uninitialized(info->size_bytes / sizeof(float));
                return reinterpret_cast<uint8_t *>(fp32_storage.data());
            case GGUFTensorType::F16:
                fp16_storage.resize_uninitialized(info->size_bytes / sizeof(uint16_t));
                return reinterpret_cast<uint8_t *>(fp16_storage.data());
            case GGUFTensorType::BF16:
                bf16_storage.resize_uninitialized(info->size_bytes / sizeof(uint16_t));
                return reinterpret_cast<uint8_t *>(bf16_storage.data());
            default:
                raw.resize(info->size_bytes);
                return raw.data();
            }
        };
        if (mmap_region_)
        {
            // MMAP FAST PATH: No mutex, no syscall — memcpy from mapped region
            uint64_t data_offset = getDataOffset(info);
            uint64_t end_offset = data_offset + info->offset + info->size_bytes;

            // Bounds check: ensure the tensor data fits within the mmap region
            const MmapRegion *region = mmap_region_.get();
            if (model_.split_count > 1 && info->split_idx > 0)
            {
                region = split_mmap_regions_[info->split_idx - 1].get();
            }

            if (end_offset > region->size())
            {
                LOG_ERROR("[ModelLoader] Tensor data extends past end of file: " << tensor_name
                                                                                 << " (need " << end_offset << " bytes, file is " << region->size() << " bytes)");
                return nullptr;
            }

            const uint8_t *src = region->data() + data_offset + info->offset;
            copyMappedNativePayload(allocate_payload(), src, info->size_bytes);
        }
        else
        {
            // IFSTREAM PATH: Original seekg+read under file_mutex_ (--no-mmap fallback)
            std::lock_guard<std::mutex> lock(file_mutex_);

            // Select correct file stream based on split index
            std::ifstream *stream = &file_stream_;
            uint64_t data_offset = model_.data_offset;

            if (model_.split_count > 1)
            {
                if (info->split_idx == 0)
                {
                    // Tensor in main file
                    stream = &file_stream_;
                    data_offset = model_.split_data_offsets[0];
                }
                else if (info->split_idx < model_.split_count)
                {
                    // Tensor in split file
                    stream = &split_streams_[info->split_idx - 1];
                    data_offset = model_.split_data_offsets[info->split_idx];
                }
                else
                {
                    LOG_ERROR("[ModelLoader] Invalid split index " << info->split_idx << " for tensor: " << tensor_name);
                    return nullptr;
                }
            }

            // Seek to tensor data
            stream->seekg(data_offset + info->offset, std::ios::beg);
            if (!(*stream))
            {
                LOG_ERROR("[ModelLoader] Failed to seek to tensor: " << tensor_name);
                return nullptr;
            }

            // Read raw bytes
            if (!stream->read(reinterpret_cast<char *>(allocate_payload()), info->size_bytes))
            {
                LOG_ERROR("[ModelLoader] Failed to read tensor data: " << tensor_name);
                return nullptr;
            }
        } // Release file_mutex_ - tensor creation can proceed in parallel

        // Convert dimensions to size_t vector (V2 uses size_t, not int)
        std::vector<size_t> shape;
        for (auto d : info->dimensions)
        {
            shape.push_back(static_cast<size_t>(d));
        }

        // TODO: Use device for device placement when V2 supports it
        (void)device; // Suppress unused parameter warning

        // WEIGHT PRECISION HANDLING:
        // - NATIVE (default): Keep weights in original GGUF format, no conversion
        // - CONVERT_TO_FP32/BF16/FP16/INT8: Convert all weights to target format at load

        bool should_convert = (weight_precision != WeightPrecision::NATIVE) && info->isQuantized();

        if (should_convert)
        {
            switch (weight_precision)
            {
            case WeightPrecision::CONVERT_TO_INT8:
                return dequantizeToINT8(info, shape, raw);
            case WeightPrecision::CONVERT_TO_FP32:
                return dequantizeToFP32(info, shape, raw);
            case WeightPrecision::CONVERT_TO_BF16:
                // TODO: Implement dequantizeToBF16()
                LOG_WARN("[ModelLoader] BF16 dequantization not yet implemented, keeping quantized");
                break;
            case WeightPrecision::CONVERT_TO_FP16:
                // TODO: Implement dequantizeToFP16()
                LOG_WARN("[ModelLoader] FP16 dequantization not yet implemented, keeping quantized");
                break;
            default:
                break;
            }
        }

        // NATIVE MODE: Create typed tensor based on GGUF type (no conversion)
        std::shared_ptr<TensorBase> tensor;

        switch (info->type)
        {
        case GGUFTensorType::F32:
            tensor = factory_
                ? std::shared_ptr<TensorBase>(factory_->createFP32Owned(shape, std::move(fp32_storage)))
                : std::make_shared<FP32Tensor>(shape, std::move(fp32_storage));
            break;

        case GGUFTensorType::F16:
            if (isNemoChonkFP32ControlTensor(model_.architecture, tensor_name))
            {
                AlignedVector<float> f32(fp16_storage.size());
                for (size_t i = 0; i < fp16_storage.size(); ++i)
                    f32[i] = decodeF16Control(fp16_storage[i]);
                tensor = factory_
                    ? std::shared_ptr<TensorBase>(factory_->createFP32Owned(shape, std::move(f32)))
                    : std::make_shared<FP32Tensor>(shape, std::move(f32));
            }
            else
            {
                tensor = factory_
                    ? std::shared_ptr<TensorBase>(factory_->createFP16Owned(shape, std::move(fp16_storage)))
                    : std::make_shared<FP16Tensor>(shape, std::move(fp16_storage));
            }
            break;

        case GGUFTensorType::I32:
        {
            // Integer tables (DeepSeek-V4 token-id hash routing) keep exact
            // native INT32 values; they are never dequantized or packed.
            AlignedVector<int32_t> values;
            values.resize_uninitialized(raw.size() / sizeof(int32_t));
            std::memcpy(values.data(), raw.data(), values.size() * sizeof(int32_t));
            tensor = std::make_shared<INT32Tensor>(shape, std::move(values));
            break;
        }

        case GGUFTensorType::BF16:
            if (isNemoChonkFP32ControlTensor(model_.architecture, tensor_name))
            {
                AlignedVector<float> f32(bf16_storage.size());
                for (size_t i = 0; i < bf16_storage.size(); ++i)
                    f32[i] = decodeBF16Control(bf16_storage[i]);
                tensor = factory_
                    ? std::shared_ptr<TensorBase>(factory_->createFP32Owned(shape, std::move(f32)))
                    : std::make_shared<FP32Tensor>(shape, std::move(f32));
            }
            else
            {
                tensor = factory_
                    ? std::shared_ptr<TensorBase>(factory_->createBF16Owned(shape, std::move(bf16_storage)))
                    : std::make_shared<BF16Tensor>(shape, std::move(bf16_storage));
            }
            break;

        // IQ formats (4-bit, 2-bit, 3-bit, 1-bit non-linear quantization)
        case GGUFTensorType::IQ4_NL:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::IQ4_NL, shape, raw);
            }
            else
            {
                tensor = std::make_shared<IQ4_NLTensor>(shape, raw);
            }
            break;

        case GGUFTensorType::IQ4_XS:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::IQ4_XS, shape, raw);
            }
            else
            {
                tensor = std::make_shared<IQ4_XSTensor>(shape, raw);
            }
            break;

        case GGUFTensorType::IQ2_XXS:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::IQ2_XXS, shape, raw);
            }
            else
            {
                tensor = std::make_shared<IQ2_XXSTensor>(shape, raw);
            }
            break;

        case GGUFTensorType::IQ2_XS:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::IQ2_XS, shape, raw);
            }
            else
            {
                tensor = std::make_shared<IQ2_XSTensor>(shape, raw);
            }
            break;

        case GGUFTensorType::IQ3_XXS:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::IQ3_XXS, shape, raw);
            }
            else
            {
                tensor = std::make_shared<IQ3_XXSTensor>(shape, raw);
            }
            break;

        case GGUFTensorType::IQ2_S:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::IQ2_S, shape, raw);
            }
            else
            {
                tensor = std::make_shared<IQ2_STensor>(shape, raw);
            }
            break;

        case GGUFTensorType::IQ3_S:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::IQ3_S, shape, raw);
            }
            else
            {
                tensor = std::make_shared<IQ3_STensor>(shape, raw);
            }
            break;

        case GGUFTensorType::IQ1_S:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::IQ1_S, shape, raw);
            }
            else
            {
                tensor = std::make_shared<IQ1_STensor>(shape, raw);
            }
            break;

        case GGUFTensorType::IQ1_M:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::IQ1_M, shape, raw);
            }
            else
            {
                tensor = std::make_shared<IQ1_MTensor>(shape, raw);
            }
            break;

        case GGUFTensorType::MXFP4:
            if (factory_)
                tensor = factory_->createQuantized(TensorType::MXFP4, shape, raw);
            else
                tensor = std::make_shared<MXFP4Tensor>(shape, raw);
            break;

        // Simple quantization formats (8-bit, 4-bit)
        case GGUFTensorType::Q8_0:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::Q8_0, shape, raw);
            }
            else
            {
                tensor = std::make_shared<Q8_0Tensor>(shape, raw);
            }
            break;

        case GGUFTensorType::Q4_0:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::Q4_0, shape, raw);
            }
            else
            {
                tensor = std::make_shared<Q4_0Tensor>(shape, raw);
            }
            break;

        case GGUFTensorType::Q4_1:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::Q4_1, shape, raw);
            }
            else
            {
                tensor = std::make_shared<Q4_1Tensor>(shape, raw);
            }
            break;

        case GGUFTensorType::Q5_0:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::Q5_0, shape, raw);
            }
            else
            {
                tensor = std::make_shared<Q5_0Tensor>(shape, raw);
            }
            break;

        case GGUFTensorType::Q5_1:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::Q5_1, shape, raw);
            }
            else
            {
                tensor = std::make_shared<Q5_1Tensor>(shape, raw);
            }
            break;

        // K-quant formats (6-bit, 5-bit, 3-bit, 2-bit with hierarchical scales)
        case GGUFTensorType::Q6_K:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::Q6_K, shape, raw);
            }
            else
            {
                tensor = std::make_shared<Q6_KTensor>(shape, raw);
            }
            break;

        case GGUFTensorType::Q5_K:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::Q5_K, shape, raw);
            }
            else
            {
                tensor = std::make_shared<Q5_KTensor>(shape, raw);
            }
            break;

        case GGUFTensorType::Q3_K:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::Q3_K, shape, raw);
            }
            else
            {
                tensor = std::make_shared<Q3_KTensor>(shape, raw);
            }
            break;

        case GGUFTensorType::Q2_K:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::Q2_K, shape, raw);
            }
            else
            {
                tensor = std::make_shared<Q2_KTensor>(shape, raw);
            }
            break;

        case GGUFTensorType::Q4_K:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::Q4_K, shape, raw);
            }
            else
            {
                tensor = std::make_shared<Q4_KTensor>(shape, raw);
            }
            break;

        case GGUFTensorType::Q8_K:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::Q8_K, shape, raw);
            }
            else
            {
                tensor = std::make_shared<Q8_KTensor>(shape, raw);
            }
            break;

        case GGUFTensorType::Q2_0:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::Q2_0, shape, raw);
            }
            else
            {
                tensor = std::make_shared<Q2_0Tensor>(shape, raw);
            }
            break;

        default:
            LOG_ERROR("[ModelLoader] Unsupported tensor type: "
                      << static_cast<int>(info->type) << " for tensor: " << tensor_name);
            return nullptr;
        }

        return tensor;
    }

    // =============================================================================
    // ROW-SLICED TENSOR LOADING (Memory-Efficient Tensor Parallelism)
    // =============================================================================

    std::shared_ptr<TensorBase> ModelLoader::loadTensorRowSlice(
        const std::string &tensor_name,
        size_t row_start, size_t row_end,
        DeviceId device,
        WeightPrecision weight_precision)
    {
        if (auto *source = sealAndSelectTensorSource(tensor_name))
        {
            if (repacked_q4_0_tensor_infos_.count(tensor_name))
                return maybeRepackQ8ToQ4_0(
                    tensor_name,
                    source->loadTensorRowSlice(tensor_name, row_start, row_end, device, WeightPrecision::NATIVE),
                    weight_precision);
            return source->loadTensorRowSlice(tensor_name, row_start, row_end, device, weight_precision);
        }

        if (!loaded_)
        {
            LOG_ERROR("[ModelLoader] Model not loaded");
            return nullptr;
        }

        // Find tensor metadata
        const GGUFTensorInfo *info = model_.findTensor(tensor_name);
        if (!info)
        {
            LOG_ERROR("[ModelLoader] Tensor not found: " << tensor_name);
            return nullptr;
        }

        // An original FP32 vector has one scalar per logical output row.
        // Read exactly the selected elements rather than materializing a full
        // vector and copying a second owner (e.g. DeepSeek-V4 sinks).
        const bool scalar_rows = info->dimensions.size() == 1 && info->type == GGUFTensorType::F32 &&
            weight_precision == WeightPrecision::NATIVE;
        if (info->dimensions.size() != 2 && !scalar_rows)
        {
            LOG_ERROR("[ModelLoader] Row slicing requires a 2D tensor or native FP32 vector, got "
                      << info->dimensions.size() << "D for: " << tensor_name);
            return nullptr;
        }

        size_t total_rows = info->dimensions[0];
        size_t cols = scalar_rows ? 1 : info->dimensions[1];

        // Validate row range
        if (row_start >= total_rows || row_end > total_rows || row_start >= row_end)
        {
            LOG_ERROR("[ModelLoader] Invalid row range [" << row_start << ", " << row_end
                                                          << ") for tensor with " << total_rows << " rows: " << tensor_name);
            return nullptr;
        }

        size_t slice_rows = row_end - row_start;

        // Calculate bytes per row based on tensor type
        size_t bytes_per_row = 0;
        size_t block_size = info->getBlockSize();
        size_t type_size = info->getTypeSize();

        if (block_size > 0)
        {
            // Quantized tensor: cols must be divisible by block_size
            if (cols % block_size != 0)
            {
                LOG_ERROR("[ModelLoader] Columns (" << cols << ") not divisible by block size ("
                                                    << block_size << ") for: " << tensor_name);
                return nullptr;
            }
            size_t blocks_per_row = cols / block_size;
            bytes_per_row = blocks_per_row * type_size;
        }
        else
        {
            // Non-quantized tensor (F32, F16, BF16)
            bytes_per_row = cols * type_size;
        }

        // Calculate slice byte range
        size_t slice_offset = row_start * bytes_per_row;
        size_t slice_bytes = slice_rows * bytes_per_row;
        const auto slice_shape = scalar_rows ? std::vector<size_t>{slice_rows} : std::vector<size_t>{slice_rows, cols};

        LOG_TRACE("[ModelLoader] Row slice " << tensor_name << ": rows [" << row_start << ", " << row_end
                                             << "), " << slice_bytes << " bytes (of " << info->size_bytes << " total)");

        // Row slices are contiguous in GGUF. Keep them as a view into
        // the demand-paged mapping instead of allocating and copying the entire
        // TP shard into anonymous RAM before GPU preparation begins.
        if (mmap_region_ && (info->isQuantized() || uploadsMappedBF16(*info, device)) &&
            weight_precision == WeightPrecision::NATIVE && factory_)
        {
            auto mmap_owner = getMmapRegion(info);
            const uint64_t end_offset = getDataOffset(info) + info->offset +
                                        slice_offset + slice_bytes;
            if (!mmap_owner || end_offset > mmap_owner->size())
            {
                LOG_ERROR("[ModelLoader] Row slice extends past end of mapped file: " << tensor_name);
                return nullptr;
            }
            if (info->type == GGUFTensorType::BF16)
                return factory_->createBF16ZeroCopy(slice_shape, getMmapPtr(info) + slice_offset, slice_bytes, std::move(mmap_owner));
            return factory_->createQuantizedZeroCopy(
                ggufToTensorType(info->type), slice_shape,
                getMmapPtr(info) + slice_offset, slice_bytes,
                std::move(mmap_owner));
        }

        // Ensure NUMA binding before allocating the temporary read buffer
        if (factory_)
        {
            factory_->ensureNumaBinding();
        }

        // Read only the slice bytes
        std::vector<uint8_t> raw;
        if (mmap_region_)
        {
            // MMAP FAST PATH: pointer arithmetic + memcpy, no mutex
            const uint8_t *tensor_base = getMmapPtr(info);
            const uint8_t *src = tensor_base + slice_offset;
            raw.resize(slice_bytes);
            std::memcpy(raw.data(), src, slice_bytes);
        }
        else
        {
            // IFSTREAM PATH: seekg+read under file_mutex_ (--no-mmap fallback)
            std::lock_guard<std::mutex> lock(file_mutex_);

            // Select correct file stream based on split index
            std::ifstream *stream = &file_stream_;
            uint64_t data_offset = model_.data_offset;

            if (model_.split_count > 1)
            {
                if (info->split_idx == 0)
                {
                    stream = &file_stream_;
                    data_offset = model_.split_data_offsets[0];
                }
                else if (info->split_idx < model_.split_count)
                {
                    stream = &split_streams_[info->split_idx - 1];
                    data_offset = model_.split_data_offsets[info->split_idx];
                }
                else
                {
                    LOG_ERROR("[ModelLoader] Invalid split index for tensor: " << tensor_name);
                    return nullptr;
                }
            }

            // Seek to slice start within tensor data
            stream->seekg(data_offset + info->offset + slice_offset, std::ios::beg);
            if (!(*stream))
            {
                LOG_ERROR("[ModelLoader] Failed to seek to row slice for: " << tensor_name);
                return nullptr;
            }

            // Read only the slice bytes
            raw.resize(slice_bytes);
            if (!stream->read(reinterpret_cast<char *>(raw.data()), raw.size()))
            {
                LOG_ERROR("[ModelLoader] Failed to read row slice data for: " << tensor_name);
                return nullptr;
            }
        } // Release file_mutex_ - tensor creation can proceed in parallel

        // Handle weight precision conversion (same as loadTensor)
        bool should_convert = (weight_precision != WeightPrecision::NATIVE) && info->isQuantized();

        if (should_convert)
        {
            switch (weight_precision)
            {
            case WeightPrecision::CONVERT_TO_FP32:
                return dequantizeToFP32(info, slice_shape, raw);
            case WeightPrecision::CONVERT_TO_INT8:
                return dequantizeToINT8(info, slice_shape, raw);
            default:
                LOG_WARN("[ModelLoader] Unsupported conversion for sliced tensor, keeping native");
                break;
            }
        }

        // Create tensor with sliced shape and data
        // Use factory_ when available for NUMA-aware allocation and device placement
        std::shared_ptr<TensorBase> tensor;

        switch (info->type)
        {
        case GGUFTensorType::F32:
            if (factory_)
            {
                auto fp32_tensor = factory_->createFP32(slice_shape, device);
                TensorFactory::numaMemcpy(fp32_tensor->mutable_data(), raw.data(), raw.size());
                tensor = std::move(fp32_tensor);
            }
            else
            {
                tensor = std::make_shared<FP32Tensor>(slice_shape);
                TensorFactory::numaMemcpy(tensor->mutable_data(), raw.data(), raw.size());
            }
            break;

        case GGUFTensorType::F16:
        {
            std::vector<uint16_t> fp16_data(raw.size() / 2);
            std::memcpy(fp16_data.data(), raw.data(), raw.size());
            if (isNemoChonkFP32ControlTensor(model_.architecture, tensor_name))
            {
                AlignedVector<float> f32(fp16_data.size());
                for (size_t i = 0; i < fp16_data.size(); ++i)
                    f32[i] = decodeF16Control(fp16_data[i]);
                tensor = factory_
                    ? std::shared_ptr<TensorBase>(factory_->createFP32Owned(slice_shape, std::move(f32)))
                    : std::make_shared<FP32Tensor>(slice_shape, std::move(f32));
            }
            else if (factory_)
            {
                tensor = factory_->createFP16(slice_shape, fp16_data);
            }
            else
            {
                tensor = std::make_shared<FP16Tensor>(slice_shape, fp16_data);
            }
            break;
        }

        case GGUFTensorType::BF16:
        {
            std::vector<uint16_t> bf16_data(raw.size() / 2);
            std::memcpy(bf16_data.data(), raw.data(), raw.size());
            if (isNemoChonkFP32ControlTensor(model_.architecture, tensor_name))
            {
                AlignedVector<float> f32(bf16_data.size());
                for (size_t i = 0; i < bf16_data.size(); ++i)
                    f32[i] = decodeBF16Control(bf16_data[i]);
                tensor = factory_
                    ? std::shared_ptr<TensorBase>(factory_->createFP32Owned(slice_shape, std::move(f32)))
                    : std::make_shared<FP32Tensor>(slice_shape, std::move(f32));
            }
            else if (factory_)
            {
                tensor = factory_->createBF16(slice_shape, bf16_data);
            }
            else
            {
                tensor = std::make_shared<BF16Tensor>(slice_shape, bf16_data);
            }
            break;
        }

        case GGUFTensorType::Q4_0:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::Q4_0, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<Q4_0Tensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::Q4_1:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::Q4_1, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<Q4_1Tensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::Q5_0:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::Q5_0, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<Q5_0Tensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::Q5_1:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::Q5_1, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<Q5_1Tensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::Q8_0:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::Q8_0, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<Q8_0Tensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::Q2_K:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::Q2_K, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<Q2_KTensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::Q3_K:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::Q3_K, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<Q3_KTensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::Q4_K:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::Q4_K, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<Q4_KTensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::Q5_K:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::Q5_K, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<Q5_KTensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::Q6_K:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::Q6_K, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<Q6_KTensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::Q8_K:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::Q8_K, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<Q8_KTensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::IQ4_NL:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::IQ4_NL, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<IQ4_NLTensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::IQ4_XS:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::IQ4_XS, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<IQ4_XSTensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::IQ3_S:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::IQ3_S, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<IQ3_STensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::IQ3_XXS:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::IQ3_XXS, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<IQ3_XXSTensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::IQ2_S:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::IQ2_S, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<IQ2_STensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::IQ2_XS:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::IQ2_XS, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<IQ2_XSTensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::IQ2_XXS:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::IQ2_XXS, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<IQ2_XXSTensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::IQ1_S:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::IQ1_S, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<IQ1_STensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::IQ1_M:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::IQ1_M, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<IQ1_MTensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::MXFP4:
            if (factory_)
                tensor = factory_->createQuantized(TensorType::MXFP4, slice_shape, raw);
            else
                tensor = std::make_shared<MXFP4Tensor>(slice_shape, raw);
            break;

        case GGUFTensorType::Q2_0:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::Q2_0, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<Q2_0Tensor>(slice_shape, raw);
            }
            break;

        default:
            LOG_ERROR("[ModelLoader] Unsupported tensor type for row slicing: "
                      << static_cast<int>(info->type));
            return nullptr;
        }

        return tensor;
    }

    /**
     * @brief Adapt a contiguous expert interval to the canonical selection loader.
     *
     * Contiguity changes source addressing, not allocation ownership. In
     * particular, floating weights must be copied once into their final native
     * storage rather than passing through raw, typed, and tensor copies.
     * Invalid intervals retain this API's null-result validation contract.
     */
    std::shared_ptr<TensorBase> ModelLoader::loadTensorExpertSlice(
        const std::string &tensor_name,
        size_t expert_start, size_t expert_end,
        DeviceId device,
        WeightPrecision weight_precision)
    {
        if (auto *source = sealAndSelectTensorSource(tensor_name))
        {
            if (repacked_q4_0_tensor_infos_.count(tensor_name))
                return maybeRepackQ8ToQ4_0(
                    tensor_name,
                    source->loadTensorExpertSlice(tensor_name, expert_start, expert_end, device, WeightPrecision::NATIVE),
                    weight_precision);
            return source->loadTensorExpertSlice(tensor_name, expert_start, expert_end, device, weight_precision);
        }

        const GGUFTensorInfo *info = loaded_ ? model_.findTensor(tensor_name) : nullptr;
        if (!info || info->dimensions.size() != 3u ||
            expert_start >= expert_end || expert_end > info->dimensions[2])
        {
            LOG_ERROR("[ModelLoader] Invalid expert interval [" << expert_start
                      << ", " << expert_end << ") for " << tensor_name);
            return nullptr;
        }

        std::vector<size_t> expert_ids(expert_end - expert_start);
        std::iota(expert_ids.begin(), expert_ids.end(), expert_start);
        return loadTensorExpertSelection(
            tensor_name, expert_ids, device, weight_precision);
    }

    /**
     * @brief Load ordered experts directly into one final native allocation.
     *
     * Consecutive quantized experts may retain a checked mapping lease; every
     * other selection copies into uninitialized tensor-owned pages. No second
     * tensor constructor copy or redundant zero-fill is permitted here.
     */
    std::shared_ptr<TensorBase> ModelLoader::loadTensorExpertSelection(
        const std::string &tensor_name,
        const std::vector<size_t> &expert_ids,
        DeviceId device,
        WeightPrecision weight_precision)
    {
        return loadTensorExpertSelectionImpl(tensor_name,expert_ids,nullptr,device,weight_precision);
    }

    /** @copydoc IModelLoader::loadTensorExpertProjectionSlice */
    std::shared_ptr<TensorBase> ModelLoader::loadTensorExpertProjectionSlice(
        const std::string &tensor_name,const WeightSliceSpec &slice,
        DeviceId device,WeightPrecision weight_precision)
    {
        if (weight_precision != WeightPrecision::NATIVE || slice.inner_is_presliced ||
            !slice.source_rows || !slice.source_cols || !slice.row_count || !slice.col_count ||
            !slice.expert_count || slice.row_start > slice.source_rows ||
            slice.row_count > slice.source_rows-slice.row_start || slice.col_start > slice.source_cols ||
            slice.col_count > slice.source_cols-slice.col_start)
            throw std::invalid_argument("Original native expert projection requires complete bounded GGUF source coordinates");
        return loadTensorExpertSelectionImpl(tensor_name,{},&slice,device,weight_precision);
    }

    /** @copydoc IModelLoader::nativeWeightSourcePlacement */
    CPUStoragePlacement ModelLoader::nativeWeightSourcePlacement() const
    {
        if (!factory_)
            throw std::logic_error("Native source placement requires its original CPU tensor factory");
        const int node = factory_->getNumaNode();
        return node >= 0 ? CPUStoragePlacement::onNode(node) : CPUStoragePlacement::local();
    }

    /** @copydoc IModelLoader::nativeWeightSourceGeometry */
    NativeWeightSourceGeometry ModelLoader::nativeWeightSourceGeometry(const std::string &name)
    {
        if (auto *source = sealAndSelectTensorSource(name))
        {
            auto geometry = source->nativeWeightSourceGeometry(name);
            if (repacked_q4_0_tensor_infos_.count(name))
            {
                if (geometry.original_type != TensorType::Q8_0)
                    throw std::logic_error(
                        "[ModelLoader] Predictor Q4_0 repack geometry expected Q8_0 source for " + name);
                geometry.original_type = TensorType::Q4_0;
                geometry.native_group_elements = Q4_0Block::BLOCK_SIZE;
                geometry.native_group_bytes = sizeof(Q4_0Block);
            }
            return geometry;
        }
        const auto *info = loaded_ ? model_.findTensor(name) : nullptr;
        if (!info || info->dimensions.empty() || !info->getTypeSize())
            throw std::invalid_argument("Native weight source geometry requires an original tensor: " + name);
        NativeWeightSourceGeometry result{
            .original_shape = {},
            .original_type = ggufToTensorType(info->type),
            .native_group_elements = std::max(size_t(1), info->getBlockSize()),
            .native_group_bytes = info->getTypeSize()};
        for (auto dimension : info->dimensions) {
            if (!dimension || dimension > std::numeric_limits<size_t>::max())
                throw std::invalid_argument("Native weight source has an invalid original dimension");
            result.original_shape.push_back(size_t(dimension));
        }
        // The GGUF parser normalizes only rank-two descriptors to runtime
        // [N,K]. Source windows always retain actual on-disk [K,N] axes.
        if (result.original_shape.size() == 2)
            std::swap(result.original_shape[0], result.original_shape[1]);
        if (result.original_shape.front() % result.native_group_elements)
            throw std::invalid_argument("Native weight source K extent splits an original encoded group");
        return result;
    }

    /** @copydoc IModelLoader::nativeWeightSourceFileLocation */
    std::optional<IModelLoader::NativeWeightSourceFileLocation>
    ModelLoader::nativeWeightSourceFileLocation(const std::string &name) const
    {
        if (predictor_loader_ && predictor_loader_->hasTensor(name))
        {
            if (repacked_q4_0_tensor_infos_.count(name))
                return std::nullopt; // Transcoded view must go through readNativeWeightSourceWindow.
            if (predictor_materialization_ != SharedPredictorMaterialization::Active)
                return std::nullopt;
            return predictor_loader_->nativeWeightSourceFileLocation(name);
        }
        if (!loaded_)
            return std::nullopt;
        const auto *info = model_.findTensor(name);
        if (!info || info->dimensions.empty())
            return std::nullopt;
        uint64_t base = model_.data_offset;
        std::string shard_path = file_path_;
        if (model_.split_count > 1)
        {
            if (info->split_idx >= model_.split_count ||
                info->split_idx >= model_.split_paths.size() ||
                info->split_idx >= model_.split_data_offsets.size())
                return std::nullopt;
            base = model_.split_data_offsets[info->split_idx];
            shard_path = model_.split_paths[info->split_idx];
        }
        if (shard_path.empty() || info->offset > std::numeric_limits<uint64_t>::max() - base)
            return std::nullopt;
        return NativeWeightSourceFileLocation{
            .file_path = std::move(shard_path),
            .data_offset = base + info->offset,
            .byte_size = info->size_bytes,
        };
    }

    /** @copydoc IModelLoader::readNativeWeightSourceWindow */
    void ModelLoader::readNativeWeightSourceWindow(
        const std::string &name, const NativeWeightSourceWindow &window,
        std::span<std::byte> destination)
    {
        if (auto *source = sealAndSelectTensorSource(name))
        {
            if (!repacked_q4_0_tensor_infos_.count(name))
                return source->readNativeWeightSourceWindow(name, window, destination);
            if (window.first_column % Q4_0Block::BLOCK_SIZE != 0u ||
                window.columns % Q4_0Block::BLOCK_SIZE != 0u)
                throw std::invalid_argument(
                    "[ModelLoader] Predictor Q4_0 repack window splits a 32-element block for " + name);
            const size_t blocks_per_row = window.columns / Q4_0Block::BLOCK_SIZE;
            if (window.native_row_bytes != blocks_per_row * sizeof(Q4_0Block) ||
                (!destination.data() && window.nativeBytes() > 0u) ||
                destination.size() != window.nativeBytes())
                throw std::invalid_argument(
                    "[ModelLoader] Predictor Q4_0 repack window disagrees with Q4_0 destination geometry for " + name);
            if (window.rows == 0u || blocks_per_row == 0u)
                return;
            NativeWeightSourceWindow q8_window = window;
            q8_window.native_row_bytes = blocks_per_row * sizeof(Q8_0Block);
            std::vector<std::byte> q8_tmp(q8_window.nativeBytes());
            source->readNativeWeightSourceWindow(name, q8_window, q8_tmp);
            const size_t total_blocks = window.rows * blocks_per_row;
            transcodeQ8_0BlocksToQ4_0(
                reinterpret_cast<const Q8_0Block *>(q8_tmp.data()),
                reinterpret_cast<Q4_0Block *>(destination.data()),
                total_blocks);
            return;
        }
        if (!loaded_)
            throw std::logic_error("Native source read requires a loaded original directory");
        const auto *info = model_.findTensor(name);
        if (!info || info->dimensions.empty())
            throw std::invalid_argument("Native source read has no original tensor: " + name);
        const auto multiply = [](size_t a, size_t b) {
            if (b && a > std::numeric_limits<size_t>::max() / b)
                throw std::overflow_error("Native source coordinate extent overflows");
            return a * b;
        };
        const size_t columns = info->dimensions.size() == 2 ? info->dimensions[1] : info->dimensions[0];
        const size_t rows = info->dimensions.size() == 2 ? info->dimensions[0] :
            info->dimensions.size() > 1 ? info->dimensions[1] : 1;
        size_t outer = 1;
        for (size_t axis = 2; axis < info->dimensions.size(); ++axis)
            outer = multiply(outer, info->dimensions[axis]);
        const size_t group = std::max(size_t(1), info->getBlockSize());
        const size_t block_bytes = info->getTypeSize();
        if (!columns || !rows || !outer || !block_bytes || columns % group ||
            window.original_expert >= outer || window.first_row > rows ||
            window.rows > rows - window.first_row || window.first_column > columns ||
            window.columns > columns - window.first_column ||
            window.first_column % group || window.columns % group ||
            window.native_row_bytes != multiply(window.columns / group, block_bytes) ||
            (!destination.data() || destination.size() != window.nativeBytes()))
            throw std::invalid_argument("Native source window disagrees with original coordinates/format: " + name);
        const size_t row_bytes = multiply(columns / group, block_bytes);
        const size_t outer_bytes = multiply(rows, row_bytes);
        if (multiply(outer, outer_bytes) != info->size_bytes)
            throw std::invalid_argument("Native source directory byte extent disagrees with its original format: " + name);
        const size_t outer_offset = multiply(window.original_expert, outer_bytes);
        const size_t row_offset = multiply(window.first_row, row_bytes);
        const size_t column_offset = multiply(window.first_column / group, block_bytes);
        if (row_offset > std::numeric_limits<size_t>::max() - outer_offset ||
            column_offset > std::numeric_limits<size_t>::max() - outer_offset - row_offset)
            throw std::overflow_error("Native source window offset overflows");
        const size_t source_offset = outer_offset + row_offset + column_offset;
        uint64_t base = model_.data_offset;
        uint16_t split_idx = 0;
        if (model_.split_count > 1) {
            if (info->split_idx >= model_.split_count)
                throw std::invalid_argument("Native source window has a foreign split index");
            base = model_.split_data_offsets[info->split_idx];
            split_idx = info->split_idx;
        }
        if (info->offset > std::numeric_limits<uint64_t>::max() - base ||
            source_offset > std::numeric_limits<uint64_t>::max() - base - info->offset ||
            base + info->offset + source_offset > uint64_t(std::numeric_limits<std::streamoff>::max()))
            throw std::overflow_error("Native source file offset exceeds stream extent");
        const uint64_t file_offset = base + info->offset + source_offset;
        const size_t gap = row_bytes - window.native_row_bytes;
#if !defined(_WIN32)
        // Lock-free POSIX pread() lets every GPU staging lane read concurrently
        // without contending on file_mutex_, without faulting mmap_region_ pages,
        // and without paying libstdc++ 8 KiB filebuf seekg/ignore syscall storms.
        if (split_idx >= read_fds_.size() || read_fds_[split_idx] < 0)
            throw std::runtime_error("Native source window has no open read descriptor: " + name);
        const int fd = read_fds_[split_idx];
        if (!gap || window.rows <= 1u) {
            preadExact(fd, destination.data(), destination.size(), file_offset, name);
#if defined(POSIX_FADV_DONTNEED)
            // Release raw GGUF page-cache copies once transferred to caller staging/final buffers
            // so loading tens of GiB into packed RAM never triggers kernel reclaim storms against
            // our own process RSS. Round strictly inward to host pages to leave adjacent tensors intact.
            if (!skip_mmap_cache_eviction_ && destination.size() >= 262144u) {
                const uint64_t kPage = static_cast<uint64_t>(hostPageBytes());
                const uint64_t drop_begin = (file_offset + kPage - 1u) & ~(kPage - 1u);
                const uint64_t drop_end = (file_offset + destination.size()) & ~(kPage - 1u);
                if (drop_end > drop_begin) {
                    (void)::posix_fadvise(
                        fd,
                        static_cast<off_t>(drop_begin),
                        static_cast<off_t>(drop_end - drop_begin),
                        POSIX_FADV_DONTNEED);
                }
            }
#endif
        } else if (row_bytes <= kStridedPreadScratchBytes) {
            // Bounded per-thread scratch batches consecutive strided rows into
            // one contiguous pread(), then extracts exact K-slice columns in L2.
            thread_local std::unique_ptr<std::byte[]> strided_scratch;
            if (!strided_scratch)
                strided_scratch = std::make_unique<std::byte[]>(kStridedPreadScratchBytes);
            const size_t batch_rows = std::min(window.rows, kStridedPreadScratchBytes / row_bytes);
            const size_t copy_bytes = window.native_row_bytes;
            for (size_t row = 0; row < window.rows; row += batch_rows) {
                const size_t n = std::min(batch_rows, window.rows - row);
                const size_t span_bytes = (n - 1u) * row_bytes + copy_bytes;
                preadExact(fd, strided_scratch.get(), span_bytes,
                    file_offset + static_cast<uint64_t>(row) * row_bytes, name);
                std::byte *dst = destination.data() + row * copy_bytes;
                const std::byte *src = strided_scratch.get();
                for (size_t i = 0; i < n; ++i) {
                    std::memcpy(dst, src, copy_bytes);
                    dst += copy_bytes;
                    src += row_bytes;
                }
            }
        } else {
            const size_t copy_bytes = window.native_row_bytes;
            for (size_t row = 0; row < window.rows; ++row) {
                preadExact(fd, destination.data() + row * copy_bytes, copy_bytes,
                    file_offset + static_cast<uint64_t>(row) * row_bytes, name);
            }
        }
#else
        std::lock_guard<std::mutex> lock(file_mutex_);
        auto *stream = &file_stream_;
        if (split_idx) stream = &split_streams_[split_idx - 1];
        stream->clear();
        stream->seekg(std::streamoff(file_offset), std::ios::beg);
        if (!*stream) throw std::runtime_error("Cannot seek original native weight source: " + name);
        const auto read = [&](std::byte *out, size_t bytes) {
            if (bytes > size_t(std::numeric_limits<std::streamsize>::max()) ||
                !stream->read(reinterpret_cast<char *>(out), std::streamsize(bytes)))
                throw std::runtime_error("Short/error buffered read of original native weight source: " + name);
        };
        if (!gap) read(destination.data(), destination.size());
        else {
            if (gap > size_t(std::numeric_limits<std::streamsize>::max()))
                throw std::overflow_error("Native source row gap exceeds stream extent");
            for (size_t row = 0; row < window.rows; ++row) {
                read(destination.data() + row * window.native_row_bytes, window.native_row_bytes);
                if (row + 1 < window.rows) {
                    stream->ignore(std::streamsize(gap));
                    if (!*stream || stream->gcount() != std::streamsize(gap))
                        throw std::runtime_error("Short/error buffered gap in original native weight source: " + name);
                }
            }
        }
#endif
    }

    /** @copydoc ModelLoader::loadTensorExpertSelectionImpl */
    std::shared_ptr<TensorBase> ModelLoader::loadTensorExpertSelectionImpl(
        const std::string &tensor_name,const std::vector<size_t> &selection,
        const WeightSliceSpec *projection,DeviceId device,WeightPrecision weight_precision)
    {
        if (auto *source = sealAndSelectTensorSource(tensor_name))
        {
            const WeightPrecision source_precision =
                repacked_q4_0_tensor_infos_.count(tensor_name)
                    ? WeightPrecision::NATIVE : weight_precision;
            auto loaded = projection
                ? source->loadTensorExpertProjectionSlice(tensor_name, *projection, device, source_precision)
                : source->loadTensorExpertSelection(tensor_name, selection, device, source_precision);
            return maybeRepackQ8ToQ4_0(tensor_name, std::move(loaded), weight_precision);
        }

        if (!loaded_)
            throw std::runtime_error(
                "[ModelLoader] Explicit expert selection requires a loaded model");
        const GGUFTensorInfo *info = model_.findTensor(tensor_name);
        if (!info)
            throw std::invalid_argument(
                "[ModelLoader] Tensor not found for explicit expert selection: " + tensor_name);
        if (info->dimensions.size() != 3u)
            throw std::invalid_argument(
                "[ModelLoader] Explicit expert selection requires a 3D tensor: " + tensor_name);

        const size_t ne0 = info->dimensions[0];
        const size_t ne1 = info->dimensions[1];
        const size_t ne2 = info->dimensions[2];
        if (!ne0 || !ne1 || !ne2)
            throw std::invalid_argument("Expert selection requires nonempty original GGUF axes");
        std::vector<size_t> projected_ids;
        if (projection)
        {
            if (projection->expert_count>ne2)
                throw std::invalid_argument("Expert projection exceeds original expert inventory");
            if (!projection->expert_ids.empty())
            {
                if (projection->expert_count!=projection->expert_ids.size())
                    throw std::invalid_argument("Expert projection count disagrees with explicit original IDs");
                projected_ids.reserve(projection->expert_count);
                for (int id:projection->expert_ids)
                {
                    if (id<0) throw std::invalid_argument("Expert projection has a negative original expert ID");
                    projected_ids.push_back(static_cast<size_t>(id));
                }
            }
            else
            {
                if (projection->expert_start>ne2 || projection->expert_count>ne2-projection->expert_start)
                    throw std::invalid_argument("Expert projection interval exceeds original expert inventory");
                projected_ids.reserve(projection->expert_count);
                for (size_t i=0;i<projection->expert_count;++i) projected_ids.push_back(projection->expert_start+i);
            }
        }
        const auto &expert_ids=projection ? projected_ids : selection;
        if (expert_ids.empty())
            throw std::invalid_argument("Explicit expert selection cannot be empty");
        for (size_t index = 0; index < expert_ids.size(); ++index)
        {
            if (expert_ids[index] >= ne2 ||
                (index > 0u && expert_ids[index] <= expert_ids[index - 1u]))
            {
                throw std::invalid_argument(
                    "[ModelLoader] Explicit expert IDs must be unique, strictly increasing, and in range for " +
                    tensor_name);
            }
        }

        bool contiguous = true;
        for (size_t index = 1; index < expert_ids.size(); ++index)
            contiguous = contiguous && expert_ids[index] == expert_ids[index - 1u] + 1u;
        const size_t block_size = info->getBlockSize();
        const size_t type_size = info->getTypeSize();
        if (block_size > 0u && ne0 % block_size != 0u)
        {
            throw std::runtime_error(
                "[ModelLoader] Expert columns are not aligned to the tensor block size for " +
                tensor_name);
        }
        const size_t row_units=block_size ? ne0/block_size : ne0;
        if (!type_size || row_units>std::numeric_limits<size_t>::max()/type_size)
            throw std::overflow_error("Expert selection original row-byte geometry overflows size_t");
        const size_t bytes_per_row=row_units*type_size;
        if (bytes_per_row==0 || ne1 > std::numeric_limits<size_t>::max()/bytes_per_row ||
            ne2 > std::numeric_limits<size_t>::max()/(ne1*bytes_per_row))
            throw std::overflow_error("Expert projection original source extent overflows size_t");
        const size_t bytes_per_expert = ne1 * bytes_per_row;
        const size_t first_k=projection ? projection->row_start : 0;
        const size_t local_k=projection ? projection->row_count : ne0;
        const size_t first_n=projection ? projection->col_start : 0;
        const size_t local_n=projection ? projection->col_count : ne1;
        if (projection && (projection->source_rows!=ne0 || projection->source_cols!=ne1 ||
            (block_size && (first_k%block_size || local_k%block_size))))
            throw std::invalid_argument("Expert projection differs from original GGUF shape or native block boundaries");
        const bool complete_projection=first_k==0 && local_k==ne0 && first_n==0 && local_n==ne1;
        const size_t local_row_bytes=block_size ? local_k/block_size*type_size : local_k*type_size;
        const size_t first_k_bytes=block_size ? first_k/block_size*type_size : first_k*type_size;
        const size_t local_expert_bytes=local_n*local_row_bytes;
        if (bytes_per_expert == 0u ||
            expert_ids.size() > std::numeric_limits<size_t>::max() / local_expert_bytes)
        {
            throw std::overflow_error(
                "[ModelLoader] Explicit expert selection byte size overflow for " + tensor_name);
        }

        const size_t packed_byte_count = expert_ids.size() * local_expert_bytes;
        const std::vector<size_t> packed_shape = {local_k, local_n, expert_ids.size()};
        if (mmap_region_)
        {
            // Validate before pointer arithmetic or allocation. The final selected
            // expert bounds every preceding run because IDs are strictly ordered.
            auto owner = getMmapRegion(info);
            const uint64_t data_offset = getDataOffset(info);
            if (!owner || data_offset > owner->size() ||
                info->offset > owner->size() - data_offset ||
                expert_ids.back() >=
                    (owner->size() - data_offset - info->offset) / bytes_per_expert)
                throw std::runtime_error(
                    "[ModelLoader] Expert selection exceeds mapped file: " + tensor_name);
            if (complete_projection && contiguous && info->isQuantized() &&
                weight_precision == WeightPrecision::NATIVE && factory_)
                return factory_->createQuantizedZeroCopy(
                    ggufToTensorType(info->type), packed_shape,
                    getMmapPtr(info) + expert_ids.front() * bytes_per_expert,
                    packed_byte_count, std::move(owner));
        }
        if (factory_)
            factory_->ensureNumaBinding();
        std::vector<uint8_t> raw;
        AlignedVector<uint8_t> quantized_storage;
        AlignedVector<float> fp32_storage;
        AlignedVector<uint16_t> fp16_storage;
        AlignedVector<uint16_t> bf16_storage;
        uint8_t *packed_destination = nullptr;
        const auto allocate_native = [&]<typename T>(AlignedVector<T> &storage,size_t count) {
            storage.resize_uninitialized(count);
        };
        {
            ScopedWeightLoadDetailTimer timer(
                "weights.expert_selection.allocate");
            switch (info->type)
            {
            case GGUFTensorType::F32:
                if (packed_byte_count % sizeof(float) != 0u)
                    throw std::runtime_error(
                        "[ModelLoader] Invalid FP32 expert-selection byte count for " + tensor_name);
                allocate_native(fp32_storage, packed_byte_count / sizeof(float));
                packed_destination = reinterpret_cast<uint8_t *>(
                    fp32_storage.data());
                break;
            case GGUFTensorType::F16:
                if (packed_byte_count % sizeof(uint16_t) != 0u)
                    throw std::runtime_error(
                        "[ModelLoader] Invalid FP16 expert-selection byte count for " + tensor_name);
                allocate_native(fp16_storage, packed_byte_count / sizeof(uint16_t));
                packed_destination = reinterpret_cast<uint8_t *>(
                    fp16_storage.data());
                break;
            case GGUFTensorType::BF16:
                if (packed_byte_count % sizeof(uint16_t) != 0u)
                    throw std::runtime_error(
                        "[ModelLoader] Invalid BF16 expert-selection byte count for " + tensor_name);
                allocate_native(bf16_storage, packed_byte_count / sizeof(uint16_t));
                packed_destination = reinterpret_cast<uint8_t *>(
                    bf16_storage.data());
                break;
            default:
                if (info->isQuantized() &&
                    weight_precision == WeightPrecision::NATIVE)
                {
                    // The GGUF copy first-touches the exact final tensor pages.
                    // Avoid zeroing tens of gigabytes that are immediately
                    // overwritten, and retain the allocation through packing.
                    allocate_native(quantized_storage,packed_byte_count);
                    packed_destination = quantized_storage.data();
                }
                else
                {
                    raw.resize(packed_byte_count);
                    packed_destination = raw.data();
                }
                break;
            }
        }

        /** One disjoint native-byte interval in source and destination storage. */
        struct ExpertCopyRun
        {
            size_t source_offset;
            size_t destination_offset;
            size_t byte_count;
        };
        std::vector<ExpertCopyRun> copy_runs;
        copy_runs.reserve(expert_ids.size());
        {
            size_t packed_begin = 0u;
            while (complete_projection && packed_begin < expert_ids.size())
            {
                size_t packed_end = packed_begin + 1u;
                while (packed_end < expert_ids.size() &&
                       expert_ids[packed_end] == expert_ids[packed_end - 1u] + 1u)
                {
                    ++packed_end;
                }
                copy_runs.push_back(ExpertCopyRun{
                    .source_offset =
                        expert_ids[packed_begin] * bytes_per_expert,
                    .destination_offset =
                        packed_begin * bytes_per_expert,
                    .byte_count =
                        (packed_end - packed_begin) * bytes_per_expert});
                packed_begin = packed_end;
            }
        }

        auto for_each_run = [&](auto &&copy_run)
        {
            for (const ExpertCopyRun &run : copy_runs)
                copy_run(
                    run.source_offset,
                    run.destination_offset,
                    run.byte_count);
        };

        if (!complete_projection)
        {
            // Compact each exact original K-block interval into its final row.
            // There is no full-parent copy, requantization or per-row run vector.
            const auto copy_expert=[&](size_t packed,const auto &copy_row)
            {
                for (size_t row=0;row<local_n;++row)
                    copy_row(expert_ids[packed]*bytes_per_expert+(first_n+row)*bytes_per_row+first_k_bytes,
                             packed*local_expert_bytes+row*local_row_bytes,local_row_bytes);
            };
            ScopedWeightLoadDetailTimer timer("weights.expert_projection.source_copy");
            if (mmap_region_)
            {
                const uint8_t *base=getMmapPtr(info);
                if (!base) throw std::runtime_error("Expert projection lost original mapped source");
                const auto copy=[&](size_t packed) {
                    copy_expert(packed,[&](size_t source,size_t destination,size_t bytes) {
                        std::memcpy(packed_destination+destination,base+source,bytes);
                    });
                };
                if (omp_in_parallel() || packed_byte_count<kParallelExpertSelectionCopyBytes)
                    for (size_t i=0;i<expert_ids.size();++i) copy(i);
                else
                {
                    auto work=[&]() {
#pragma omp for schedule(static)
                        for (size_t i=0;i<expert_ids.size();++i) copy(i);
                    };
                    OMP_WORKSHARE_REGION(work);
                }
            }
            else
            {
                std::lock_guard<std::mutex> lock(file_mutex_);
                auto *stream=&file_stream_;
                uint64_t data_offset=model_.data_offset;
                if (model_.split_count>1)
                {
                    if (info->split_idx>=model_.split_count)
                        throw std::runtime_error("Expert projection has invalid original shard index");
                    data_offset=model_.split_data_offsets[info->split_idx];
                    if (info->split_idx) stream=&split_streams_[info->split_idx-1];
                }
                for (size_t i=0;i<expert_ids.size();++i)
                    copy_expert(i,[&](size_t source,size_t destination,size_t bytes) {
                        stream->clear();stream->seekg(data_offset+info->offset+source,std::ios::beg);
                        if (!*stream || !stream->read(reinterpret_cast<char *>(packed_destination+destination),
                                                     static_cast<std::streamsize>(bytes)))
                            throw std::runtime_error("Failed reading original native expert projection");
                    });
            }
        }
        else if (mmap_region_)
        {
            const uint8_t *tensor_base = getMmapPtr(info);
            if (!tensor_base)
                throw std::runtime_error(
                    "[ModelLoader] Missing mmap base for explicit expert selection: " + tensor_name);
            {
                ScopedWeightLoadDetailTimer timer(
                    "weights.expert_selection.source_copy");
                // A single contiguous selection is often hundreds of MiB. Split
                // it, too, so page faults and the sole copy use physical workers.
                std::vector<ExpertCopyRun> chunks;
                for (const auto &run : copy_runs)
                {
                    for (size_t offset = 0; offset < run.byte_count;)
                    {
                        const size_t bytes = std::min(
                            kExpertSelectionCopyChunkBytes, run.byte_count - offset);
                        chunks.push_back({run.source_offset + offset,
                                          run.destination_offset + offset, bytes});
                        offset += bytes;
                    }
                }
                auto copy_chunk = [&](size_t index)
                {
                    const auto &run = chunks[index];
                    std::memcpy(
                        packed_destination + run.destination_offset,
                        tensor_base + run.source_offset,
                        run.byte_count);
                };
                // An existing worker may be loading its own independent tensor;
                // it cannot enlist unrelated workers in a collective omp-for.
                if (omp_in_parallel() || packed_byte_count < kParallelExpertSelectionCopyBytes)
                {
                    for (size_t index = 0; index < chunks.size(); ++index)
                        copy_chunk(index);
                }
                else
                {
                    auto copy_work = [&]()
                    {
#pragma omp for schedule(static)
                        for (size_t index = 0; index < chunks.size(); ++index)
                            copy_chunk(index);
                    };
                    OMP_WORKSHARE_REGION(copy_work);
                }
            }
        }
        else
        {
            std::lock_guard<std::mutex> lock(file_mutex_);
            std::ifstream *stream = &file_stream_;
            uint64_t data_offset = model_.data_offset;
            if (model_.split_count > 1)
            {
                if (info->split_idx == 0)
                {
                    data_offset = model_.split_data_offsets[0];
                }
                else if (info->split_idx < model_.split_count)
                {
                    stream = &split_streams_[info->split_idx - 1u];
                    data_offset = model_.split_data_offsets[info->split_idx];
                }
                else
                {
                    throw std::runtime_error(
                        "[ModelLoader] Invalid split index for explicit expert selection: " + tensor_name);
                }
            }

            {
                ScopedWeightLoadDetailTimer timer(
                    "weights.expert_selection.source_copy");
                for_each_run(
                    [&](size_t source_offset, size_t destination_offset, size_t byte_count)
                    {
                        stream->clear();
                        stream->seekg(
                            data_offset + info->offset + source_offset,
                            std::ios::beg);
                        if (!(*stream) ||
                            !stream->read(
                                reinterpret_cast<char *>(packed_destination + destination_offset),
                                static_cast<std::streamsize>(byte_count)))
                        {
                            throw std::runtime_error(
                                "[ModelLoader] Failed reading explicit expert selection for " + tensor_name);
                        }
                    });
            }
        }

        if (info->isQuantized() && weight_precision != WeightPrecision::NATIVE)
        {
            if (weight_precision == WeightPrecision::CONVERT_TO_FP32)
                return dequantizeToFP32(info, packed_shape, raw);
            if (weight_precision == WeightPrecision::CONVERT_TO_INT8)
                return dequantizeToINT8(info, packed_shape, raw);
            throw std::invalid_argument(
                "[ModelLoader] Explicit expert selection does not support the requested weight conversion for " +
                tensor_name);
        }

        LOG_TRACE("[ModelLoader] Packed " << expert_ids.size()
                                           << "/" << ne2
                                           << " explicit experts for " << tensor_name
                                           << " into " << packed_byte_count << " bytes");
        ScopedWeightLoadDetailTimer tensor_timer(
            "weights.expert_selection.create_owned_tensor");
        if (info->type == GGUFTensorType::F32)
        {
            return factory_
                       ? std::shared_ptr<TensorBase>(factory_->createFP32Owned(
                             packed_shape, std::move(fp32_storage), device))
                       : std::make_shared<FP32Tensor>(
                             packed_shape, std::move(fp32_storage), device);
        }
        if (info->type == GGUFTensorType::F16)
        {
            return factory_
                       ? std::shared_ptr<TensorBase>(factory_->createFP16Owned(
                             packed_shape, std::move(fp16_storage)))
                       : std::make_shared<FP16Tensor>(
                             packed_shape, std::move(fp16_storage));
        }
        if (info->type == GGUFTensorType::BF16)
        {
            return factory_
                       ? std::shared_ptr<TensorBase>(factory_->createBF16Owned(
                             packed_shape, std::move(bf16_storage)))
                       : std::make_shared<BF16Tensor>(
                             packed_shape, std::move(bf16_storage));
        }
        return createOwnedNativeQuantizedTensor(
            factory_,
            ggufToTensorType(info->type),
            packed_shape,
            std::move(quantized_storage));
    }

    std::shared_ptr<TensorBase> ModelLoader::loadTensorColumnSlice(
        const std::string &tensor_name,
        size_t col_start, size_t col_end,
        DeviceId device,
        WeightPrecision weight_precision)
    {
        if (auto *source = sealAndSelectTensorSource(tensor_name))
        {
            if (repacked_q4_0_tensor_infos_.count(tensor_name))
                return maybeRepackQ8ToQ4_0(
                    tensor_name,
                    source->loadTensorColumnSlice(tensor_name, col_start, col_end, device, WeightPrecision::NATIVE),
                    weight_precision);
            return source->loadTensorColumnSlice(tensor_name, col_start, col_end, device, weight_precision);
        }

        if (!loaded_)
        {
            LOG_ERROR("[ModelLoader] Model not loaded");
            return nullptr;
        }

        // Find tensor metadata
        const GGUFTensorInfo *info = model_.findTensor(tensor_name);
        if (!info)
        {
            LOG_ERROR("[ModelLoader] Tensor not found: " << tensor_name);
            return nullptr;
        }

        // Validate tensor is 2D
        if (info->dimensions.size() != 2)
        {
            LOG_ERROR("[ModelLoader] Column slicing requires 2D tensor, got "
                      << info->dimensions.size() << "D for: " << tensor_name);
            return nullptr;
        }

        size_t total_rows = info->dimensions[0];
        size_t total_cols = info->dimensions[1];

        // Validate column range
        if (col_start >= total_cols || col_end > total_cols || col_start >= col_end)
        {
            LOG_ERROR("[ModelLoader] Invalid column range [" << col_start << ", " << col_end
                                                             << ") for tensor with " << total_cols << " columns: " << tensor_name);
            return nullptr;
        }

        size_t slice_cols = col_end - col_start;
        size_t block_size = info->getBlockSize();
        size_t type_size = info->getTypeSize();

        // GPU preparation selects exact logical K32 blocks from an original
        // source-aligned cover. Only the existing bounded upload ring reads
        // those native bytes; no host dequantization or requantization occurs.
        if (device.is_gpu() && weight_precision == WeightPrecision::NATIVE && block_size > 32 &&
            (col_start % block_size || col_end % block_size))
            return BoundedGPUExpertSource::declareColumns(*this, tensor_name,
                nativeWeightSourceGeometry(tensor_name), col_start, slice_cols, device);

        // For quantized tensors, validate block alignment
        if (block_size > 0)
        {
            if (col_start % block_size != 0)
            {
                LOG_DEBUG("[ModelLoader] Column start (" << col_start
                                                         << ") must be aligned to block size (" << block_size
                                                         << ") for: " << tensor_name);
                return nullptr;
            }
            if (col_end % block_size != 0)
            {
                LOG_DEBUG("[ModelLoader] Column end (" << col_end
                                                       << ") must be aligned to block size (" << block_size
                                                       << ") for: " << tensor_name);
                return nullptr;
            }
            if (total_cols % block_size != 0)
            {
                LOG_DEBUG("[ModelLoader] Total columns (" << total_cols
                                                          << ") not divisible by block size (" << block_size
                                                          << ") for: " << tensor_name);
                return nullptr;
            }
        }

        // Calculate byte layout
        size_t bytes_per_row = 0;
        size_t bytes_per_slice_row = 0;
        size_t block_offset_bytes = 0;

        if (block_size > 0)
        {
            // Quantized tensor
            size_t blocks_per_row = total_cols / block_size;
            size_t slice_blocks_per_row = slice_cols / block_size;
            size_t start_block = col_start / block_size;

            bytes_per_row = blocks_per_row * type_size;
            bytes_per_slice_row = slice_blocks_per_row * type_size;
            block_offset_bytes = start_block * type_size;
        }
        else
        {
            // Non-quantized tensor (F32, F16, BF16)
            bytes_per_row = total_cols * type_size;
            bytes_per_slice_row = slice_cols * type_size;
            block_offset_bytes = col_start * type_size;
        }

        size_t slice_bytes = total_rows * bytes_per_slice_row;

        LOG_TRACE("[ModelLoader] Column slice " << tensor_name << ": cols [" << col_start << ", " << col_end
                                                << "), " << slice_bytes << " bytes (of " << info->size_bytes << " total)"
                                                << ", reading " << bytes_per_slice_row << " bytes from each of " << total_rows << " rows");

        // Ensure NUMA binding before allocating the temporary read buffer
        if (factory_)
        {
            factory_->ensureNumaBinding();
        }

        // Allocate buffer for sliced data
        std::vector<uint8_t> raw(slice_bytes);

        // Read row by row, extracting only the needed column range
        if (mmap_region_)
        {
            // MMAP FAST PATH: scatter-gather memcpy from mapped region, no mutex
            const uint8_t *tensor_base = getMmapPtr(info);
            for (size_t row = 0; row < total_rows; ++row)
            {
                const uint8_t *src = tensor_base + (row * bytes_per_row) + block_offset_bytes;
                uint8_t *dst = raw.data() + (row * bytes_per_slice_row);
                std::memcpy(dst, src, bytes_per_slice_row);
            }
        }
        else
        {
            // IFSTREAM PATH: seek+read per row under file_mutex_ (--no-mmap fallback)
            std::lock_guard<std::mutex> lock(file_mutex_);

            // Select correct file stream based on split index
            std::ifstream *stream = &file_stream_;
            uint64_t data_offset = model_.data_offset;

            if (model_.split_count > 1)
            {
                if (info->split_idx == 0)
                {
                    stream = &file_stream_;
                    data_offset = model_.split_data_offsets[0];
                }
                else if (info->split_idx < model_.split_count)
                {
                    stream = &split_streams_[info->split_idx - 1];
                    data_offset = model_.split_data_offsets[info->split_idx];
                }
                else
                {
                    LOG_ERROR("[ModelLoader] Invalid split index for tensor: " << tensor_name);
                    return nullptr;
                }
            }

            uint64_t tensor_start = data_offset + info->offset;
            for (size_t row = 0; row < total_rows; ++row)
            {
                // Seek to the start of this row's slice
                uint64_t row_offset = tensor_start + (row * bytes_per_row) + block_offset_bytes;
                stream->seekg(row_offset, std::ios::beg);
                if (!(*stream))
                {
                    LOG_ERROR("[ModelLoader] Failed to seek to column slice for row " << row
                                                                                      << " of: " << tensor_name);
                    return nullptr;
                }

                // Read the slice bytes for this row
                uint8_t *dst = raw.data() + (row * bytes_per_slice_row);
                if (!stream->read(reinterpret_cast<char *>(dst), bytes_per_slice_row))
                {
                    LOG_ERROR("[ModelLoader] Failed to read column slice data for row " << row
                                                                                        << " of: " << tensor_name);
                    return nullptr;
                }
            }
        } // Release file_mutex_ - tensor creation can proceed in parallel

        // Create shape for sliced tensor
        std::vector<size_t> slice_shape = {total_rows, slice_cols};

        // Handle weight precision conversion (same as loadTensor)
        bool should_convert = (weight_precision != WeightPrecision::NATIVE) && info->isQuantized();

        if (should_convert)
        {
            switch (weight_precision)
            {
            case WeightPrecision::CONVERT_TO_FP32:
                return dequantizeToFP32(info, slice_shape, raw);
            case WeightPrecision::CONVERT_TO_INT8:
                return dequantizeToINT8(info, slice_shape, raw);
            default:
                LOG_WARN("[ModelLoader] Unsupported conversion for sliced tensor, keeping native");
                break;
            }
        }

        // Create tensor with sliced shape and data (same switch as loadTensorRowSlice)
        std::shared_ptr<TensorBase> tensor;

        switch (info->type)
        {
        case GGUFTensorType::F32:
            if (factory_)
            {
                auto fp32_tensor = factory_->createFP32(slice_shape, device);
                TensorFactory::numaMemcpy(fp32_tensor->mutable_data(), raw.data(), raw.size());
                tensor = std::move(fp32_tensor);
            }
            else
            {
                tensor = std::make_shared<FP32Tensor>(slice_shape);
                TensorFactory::numaMemcpy(tensor->mutable_data(), raw.data(), raw.size());
            }
            break;

        case GGUFTensorType::F16:
        {
            std::vector<uint16_t> fp16_data(raw.size() / 2);
            std::memcpy(fp16_data.data(), raw.data(), raw.size());
            if (isNemoChonkFP32ControlTensor(model_.architecture, tensor_name))
            {
                AlignedVector<float> f32(fp16_data.size());
                for (size_t i = 0; i < fp16_data.size(); ++i)
                    f32[i] = decodeF16Control(fp16_data[i]);
                tensor = factory_
                    ? std::shared_ptr<TensorBase>(factory_->createFP32Owned(slice_shape, std::move(f32)))
                    : std::make_shared<FP32Tensor>(slice_shape, std::move(f32));
            }
            else if (factory_)
            {
                tensor = factory_->createFP16(slice_shape, fp16_data);
            }
            else
            {
                tensor = std::make_shared<FP16Tensor>(slice_shape, fp16_data);
            }
            break;
        }

        case GGUFTensorType::BF16:
        {
            std::vector<uint16_t> bf16_data(raw.size() / 2);
            std::memcpy(bf16_data.data(), raw.data(), raw.size());
            if (isNemoChonkFP32ControlTensor(model_.architecture, tensor_name))
            {
                AlignedVector<float> f32(bf16_data.size());
                for (size_t i = 0; i < bf16_data.size(); ++i)
                    f32[i] = decodeBF16Control(bf16_data[i]);
                tensor = factory_
                    ? std::shared_ptr<TensorBase>(factory_->createFP32Owned(slice_shape, std::move(f32)))
                    : std::make_shared<FP32Tensor>(slice_shape, std::move(f32));
            }
            else if (factory_)
            {
                tensor = factory_->createBF16(slice_shape, bf16_data);
            }
            else
            {
                tensor = std::make_shared<BF16Tensor>(slice_shape, bf16_data);
            }
            break;
        }

        case GGUFTensorType::Q4_0:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::Q4_0, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<Q4_0Tensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::Q4_1:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::Q4_1, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<Q4_1Tensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::Q5_0:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::Q5_0, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<Q5_0Tensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::Q5_1:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::Q5_1, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<Q5_1Tensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::Q8_0:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::Q8_0, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<Q8_0Tensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::Q2_K:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::Q2_K, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<Q2_KTensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::Q3_K:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::Q3_K, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<Q3_KTensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::Q4_K:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::Q4_K, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<Q4_KTensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::Q5_K:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::Q5_K, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<Q5_KTensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::Q6_K:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::Q6_K, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<Q6_KTensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::Q8_K:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::Q8_K, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<Q8_KTensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::IQ4_NL:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::IQ4_NL, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<IQ4_NLTensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::IQ4_XS:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::IQ4_XS, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<IQ4_XSTensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::IQ3_S:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::IQ3_S, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<IQ3_STensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::IQ3_XXS:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::IQ3_XXS, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<IQ3_XXSTensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::IQ2_S:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::IQ2_S, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<IQ2_STensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::IQ2_XS:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::IQ2_XS, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<IQ2_XSTensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::IQ2_XXS:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::IQ2_XXS, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<IQ2_XXSTensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::IQ1_S:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::IQ1_S, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<IQ1_STensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::IQ1_M:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::IQ1_M, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<IQ1_MTensor>(slice_shape, raw);
            }
            break;

        case GGUFTensorType::MXFP4:
            if (factory_)
                tensor = factory_->createQuantized(TensorType::MXFP4, slice_shape, raw);
            else
                tensor = std::make_shared<MXFP4Tensor>(slice_shape, raw);
            break;

        case GGUFTensorType::Q2_0:
            if (factory_)
            {
                tensor = factory_->createQuantized(TensorType::Q2_0, slice_shape, raw);
            }
            else
            {
                tensor = std::make_shared<Q2_0Tensor>(slice_shape, raw);
            }
            break;

        default:
            LOG_ERROR("[ModelLoader] Unsupported tensor type for column slicing: "
                      << static_cast<int>(info->type));
            return nullptr;
        }

        return tensor;
    }

    // =============================================================================
    // PARSING HELPERS
    // =============================================================================

    bool ModelLoader::parseHeader()
    {
        // Read GGUF magic number
        char magic[4];
        if (!file_stream_.read(magic, 4) || std::string(magic, 4) != "GGUF")
        {
            throw std::runtime_error("[ModelLoader] Invalid magic number (not a GGUF file): " + file_path_);
        }

        // Read version
        if (!readValue(model_.version))
        {
            throw std::runtime_error("[ModelLoader] Failed to read GGUF version (truncated header)");
        }

        // Read tensor count
        if (!readValue(model_.tensor_count))
        {
            throw std::runtime_error("[ModelLoader] Failed to read tensor count (truncated header)");
        }

        // Read metadata count
        if (!readValue(model_.metadata_kv_count))
        {
            throw std::runtime_error("[ModelLoader] Failed to read metadata count (truncated header)");
        }

        LOG_DEBUG("[ModelLoader] Header: version=" << model_.version
                                                   << ", tensors=" << model_.tensor_count
                                                   << ", metadata=" << model_.metadata_kv_count);

        return true;
    }

    bool ModelLoader::readString(std::string &str)
    {
        uint64_t len;
        if (!readValue(len))
            throw std::runtime_error("[ModelLoader] Failed to read string length (truncated)");

        if (len > 1000000)
        { // 1MB sanity check
            throw std::runtime_error("[ModelLoader] String length too large: " + std::to_string(len) + " bytes (>1MB)");
        }

        std::vector<char> buffer(len);
        if (!file_stream_.read(buffer.data(), len))
            throw std::runtime_error("[ModelLoader] Failed to read string data (" + std::to_string(len) + " bytes, truncated)");

        str.assign(buffer.data(), len);
        return true;
    }

    bool ModelLoader::readArray(GGUFValue &value)
    {
        // Read array element type
        uint32_t elem_type;
        if (!readValue(elem_type))
            throw std::runtime_error("[ModelLoader] Failed to read array element type (truncated)");

        // Read array length
        uint64_t array_len;
        if (!readValue(array_len))
            throw std::runtime_error("[ModelLoader] Failed to read array length (truncated)");

        // Sanity check on array length
        if (array_len > 1000000)
        {
            throw std::runtime_error("[ModelLoader] Array length too large: " + std::to_string(array_len) + " elements (>1M)");
        }

        // Actually read the array data (don't skip it!)
        value.type = GGUFValueType::ARRAY;
        value.array_length = array_len; // Store array length
        value.array_element_type = static_cast<GGUFValueType>(elem_type);

        // Determine element size
        size_t elem_size = 0;
        GGUFValueType elem_value_type = static_cast<GGUFValueType>(elem_type);

        switch (elem_value_type)
        {
        case GGUFValueType::UINT8:
        case GGUFValueType::INT8:
        case GGUFValueType::BOOL:
            elem_size = 1;
            break;
        case GGUFValueType::UINT16:
        case GGUFValueType::INT16:
            elem_size = 2;
            break;
        case GGUFValueType::UINT32:
        case GGUFValueType::INT32:
        case GGUFValueType::FLOAT32:
            elem_size = 4;
            break;
        case GGUFValueType::UINT64:
        case GGUFValueType::INT64:
        case GGUFValueType::FLOAT64:
            elem_size = 8;
            break;
        case GGUFValueType::STRING:
            // String arrays need special handling (variable length)
            // Store them in string_array_value for tokenizer access
            value.string_array_value.reserve(array_len);
            for (uint64_t i = 0; i < array_len; ++i)
            {
                std::string str;
                if (!readString(str))
                    throw std::runtime_error("[ModelLoader] Failed to read string array element " + std::to_string(i) + " (truncated)");
                value.string_array_value.push_back(std::move(str));
            }
            return true;
        default:
            throw std::runtime_error("[ModelLoader] Unsupported array element type: " + std::to_string(elem_type));
        }

        // Read fixed-size array elements
        size_t total_bytes = elem_size * array_len;
        value.data.resize(total_bytes);
        if (!file_stream_.read(reinterpret_cast<char *>(value.data.data()), total_bytes))
        {
            throw std::runtime_error("[ModelLoader] Failed to read array data (" + std::to_string(total_bytes) + " bytes, truncated or corrupted)");
        }

        return true;
    }

    bool ModelLoader::parseMetadata()
    {
        for (uint64_t i = 0; i < model_.metadata_kv_count; ++i)
        {
            // Read key
            std::string key;
            if (!readString(key))
            {
                throw std::runtime_error("[ModelLoader] Failed to read metadata key " + std::to_string(i) + " (truncated)");
            }

            // Read value type
            uint32_t value_type;
            if (!readValue(value_type))
            {
                throw std::runtime_error("[ModelLoader] Failed to read metadata value type for key: " + key);
            }

            GGUFValue value;
            value.type = static_cast<GGUFValueType>(value_type);

            // Handle different value types
            if (value.type == GGUFValueType::ARRAY)
            {
                if (!readArray(value))
                    throw std::runtime_error("[ModelLoader] Failed to read metadata array value for key: " + key);
            }
            else if (value.type == GGUFValueType::STRING)
            {
                uint64_t str_len;
                if (!readValue(str_len))
                    throw std::runtime_error("[ModelLoader] Failed to read metadata string length for key: " + key);

                if (str_len > 1000000)
                {
                    throw std::runtime_error("[ModelLoader] Metadata string too large for key '" + key + "': " + std::to_string(str_len) + " bytes (>1MB)");
                }

                value.data.resize(8 + str_len);
                std::memcpy(value.data.data(), &str_len, 8);
                if (!file_stream_.read(reinterpret_cast<char *>(value.data.data() + 8), str_len))
                {
                    throw std::runtime_error("[ModelLoader] Failed to read metadata string data for key: " + key);
                }
            }
            else
            {
                // Read fixed-size value
                size_t value_size = 0;
                switch (value.type)
                {
                case GGUFValueType::UINT8:
                case GGUFValueType::INT8:
                case GGUFValueType::BOOL:
                    value_size = 1;
                    break;
                case GGUFValueType::UINT16:
                case GGUFValueType::INT16:
                    value_size = 2;
                    break;
                case GGUFValueType::UINT32:
                case GGUFValueType::INT32:
                case GGUFValueType::FLOAT32:
                    value_size = 4;
                    break;
                case GGUFValueType::UINT64:
                case GGUFValueType::INT64:
                case GGUFValueType::FLOAT64:
                    value_size = 8;
                    break;
                default:
                    throw std::runtime_error("[ModelLoader] Unsupported metadata value type " + std::to_string(value_type) + " for key: " + key);
                }

                value.data.resize(value_size);
                if (!file_stream_.read(reinterpret_cast<char *>(value.data.data()), value_size))
                {
                    throw std::runtime_error("[ModelLoader] Failed to read metadata value for key: " + key);
                }
            }

            model_.metadata[key] = std::move(value);
        }

        return true;
    }

    bool ModelLoader::parseTensorInfo()
    {
        model_.tensors.resize(model_.tensor_count);

        for (uint64_t i = 0; i < model_.tensor_count; ++i)
        {
            auto &tensor = model_.tensors[i];

            // Read tensor name
            if (!readString(tensor.name))
            {
                throw std::runtime_error("[ModelLoader] Failed to read tensor name " + std::to_string(i) + " (truncated)");
            }

            // Read number of dimensions
            uint32_t n_dims;
            if (!readValue(n_dims))
            {
                throw std::runtime_error("[ModelLoader] Failed to read dimension count for tensor: " + tensor.name);
            }

            // Read dimensions
            tensor.dimensions.resize(n_dims);
            for (uint32_t j = 0; j < n_dims; ++j)
            {
                if (!readValue(tensor.dimensions[j]))
                {
                    throw std::runtime_error("[ModelLoader] Failed to read dimension " + std::to_string(j) + " for tensor: " + tensor.name);
                }
            }

            // Canonicalize GGML 4D trailing singleton dims and swap 2D to [rows, cols]
            normalizeGGUFTensorDimensions(tensor.dimensions, n_dims);

            // Read tensor type
            uint32_t type_val;
            if (!readValue(type_val))
            {
                throw std::runtime_error("[ModelLoader] Failed to read tensor type for: " + tensor.name);
            }
            tensor.type = static_cast<GGUFTensorType>(type_val);

            // Read tensor offset
            if (!readValue(tensor.offset))
            {
                throw std::runtime_error("[ModelLoader] Failed to read tensor offset for: " + tensor.name);
            }

            // Calculate size in bytes
            size_t n_elems = 1;
            for (auto d : tensor.dimensions)
                n_elems *= d;

            if (tensor.type == GGUFTensorType::F32)
            {
                tensor.size_bytes = n_elems * 4;
            }
            else if (tensor.type == GGUFTensorType::F16)
            {
                tensor.size_bytes = n_elems * 2;
            }
            else if (tensor.type == GGUFTensorType::BF16)
            {
                tensor.size_bytes = n_elems * 2;
            }
            else if (tensor.type == GGUFTensorType::I32)
            {
                tensor.size_bytes = n_elems * 4;
            }
            else if (tensor.isQuantized())
            {
                size_t block_size = tensor.getBlockSize();
                size_t type_size = tensor.getTypeSize();
                size_t n_blocks = (n_elems + block_size - 1) / block_size;
                tensor.size_bytes = n_blocks * type_size;
            }
            else
            {
                throw std::runtime_error("[ModelLoader] Unsupported tensor type " + std::to_string(type_val) + " for: " + tensor.name);
            }

            // Initialize split index to 0 (main file) - will be updated by loadSplitFiles() if needed
            tensor.split_idx = 0;
        }

        return true;
    }

    void ModelLoader::extractModelMetadata()
    {
        // Debug: Print all metadata keys
        LOG_TRACE("[ModelLoader] Available metadata keys:\n");
        for (const auto &kv : model_.metadata)
        {
            LOG_TRACE("  " << kv.first << " (type=" << static_cast<int>(kv.second.type) << ")\n");
        }

        // Extract common hyperparameters from metadata
        auto get_uint = [this](const std::string &key) -> uint64_t
        {
            auto it = model_.metadata.find(key);
            if (it != model_.metadata.end())
            {
                // asUInt64() handles all integer types via widening
                return it->second.asUInt64();
            }
            return 0;
        };

        auto get_float = [this](const std::string &key) -> float
        {
            auto it = model_.metadata.find(key);
            if (it != model_.metadata.end())
            {
                return it->second.asFloat32();
            }
            return 0.0f;
        };

        auto get_string = [this](const std::string &key) -> std::string
        {
            auto it = model_.metadata.find(key);
            if (it != model_.metadata.end())
            {
                return it->second.asString();
            }
            return "";
        };

        // Extract architecture
        model_.architecture = get_string("general.architecture");

        // Extract hyperparameters using architecture-specific keys
        // Qwen2 uses "qwen2." prefix
        std::string arch_prefix = model_.architecture + ".";

        model_.context_length = get_uint(arch_prefix + "context_length");
        model_.embedding_length = get_uint(arch_prefix + "embedding_length");
        model_.block_count = get_uint(arch_prefix + "block_count");
        model_.head_count = get_uint(arch_prefix + "attention.head_count");
        {
            const auto kv_it = model_.metadata.find(arch_prefix + "attention.head_count_kv");
            if (kv_it != model_.metadata.end() && kv_it->second.type == GGUFValueType::ARRAY)
            {
                uint64_t max_kv = 0;
                for (const uint64_t v : kv_it->second.asUInt64Array())
                    max_kv = std::max(max_kv, v);
                model_.head_count_kv = max_kv;
            }
            else
            {
                model_.head_count_kv = get_uint(arch_prefix + "attention.head_count_kv");
            }
        }

        // Optional: explicit head dimension (Qwen3, Llama3 etc. may have head_dim != d_model/n_heads)
        model_.key_length = get_uint(arch_prefix + "attention.key_length");
        model_.value_length = get_uint(arch_prefix + "attention.value_length");

        // RoPE theta
        float theta = get_float(arch_prefix + "rope.freq_base");
        if (theta > 0.0f)
        {
            model_.rope_theta = theta;
        }

        // RMSNorm epsilon (default 1e-6 for Qwen2/LLaMA)
        float eps = get_float(arch_prefix + "attention.layer_norm_rms_epsilon");
        if (eps > 0.0f)
        {
            model_.rms_norm_eps = eps;
        }

        // Vocab size from tokenizer metadata
        // Try multiple common locations
        model_.vocab_size = get_uint("tokenizer.ggml.token_count");
        if (model_.vocab_size == 0)
        {
            model_.vocab_size = get_uint("tokenizer.ggml.tokens.length");
        }

        // Fallback: Read array length from tokenizer.ggml.tokens (most common case)
        if (model_.vocab_size == 0)
        {
            auto it = model_.metadata.find("tokenizer.ggml.tokens");
            if (it != model_.metadata.end() && it->second.type == GGUFValueType::ARRAY)
            {
                model_.vocab_size = it->second.asArrayLength();
                LOG_DEBUG("[ModelLoader] Extracted vocab_size from tokenizer.ggml.tokens array: " << model_.vocab_size);
            }
        }

        // Debug output
        LOG_DEBUG("[ModelLoader] Extracted metadata:\n");
        LOG_DEBUG("  architecture: " << model_.architecture);
        LOG_DEBUG("  context_length: " << model_.context_length);
        LOG_DEBUG("  embedding_length: " << model_.embedding_length);
        LOG_DEBUG("  block_count: " << model_.block_count);
        LOG_DEBUG("  head_count: " << model_.head_count);
        LOG_DEBUG("  head_count_kv: " << model_.head_count_kv);
        LOG_DEBUG("  key_length: " << model_.key_length << (model_.key_length > 0 ? "" : " (will use d_model/n_heads)"));
        LOG_DEBUG("  value_length: " << model_.value_length << (model_.value_length > 0 ? "" : " (will use key_length)"));
        LOG_DEBUG("  vocab_size: " << model_.vocab_size);
        LOG_DEBUG("  rope_theta: " << model_.rope_theta);
        LOG_DEBUG("  rms_norm_eps: " << model_.rms_norm_eps);
    }

    // =============================================================================
    // MULTI-PART GGUF HELPERS
    // =============================================================================

    std::string ModelLoader::generateSplitPath(const std::string &base_path, uint16_t split_no, uint16_t split_count)
    {
        // If base_path already has a split suffix (e.g. "model-00001-of-00002.gguf"),
        // strip it to get the true prefix, then re-generate with the new split index.
        std::string stripped_prefix;
        uint16_t existing_no, existing_count;
        if (parseSplitPath(base_path, stripped_prefix, existing_no, existing_count))
        {
            // base_path already has split formatting — use its prefix
            char buffer[512];
            snprintf(buffer, sizeof(buffer), "%s-%05d-of-%05d.gguf",
                     stripped_prefix.c_str(), split_no + 1, split_count);
            return std::string(buffer);
        }

        // No existing split suffix — append one
        size_t last_slash = base_path.find_last_of("/\\");
        std::string dir = (last_slash != std::string::npos) ? base_path.substr(0, last_slash + 1) : "";
        std::string filename = (last_slash != std::string::npos) ? base_path.substr(last_slash + 1) : base_path;

        // Remove .gguf extension if present
        size_t gguf_pos = filename.rfind(".gguf");
        std::string prefix = (gguf_pos != std::string::npos) ? filename.substr(0, gguf_pos) : filename;

        // Format: prefix-00001-of-00005.gguf (1-based indexing for filename)
        char buffer[512];
        snprintf(buffer, sizeof(buffer), "%s%s-%05d-of-%05d.gguf",
                 dir.c_str(), prefix.c_str(), split_no + 1, split_count);
        return std::string(buffer);
    }

    bool ModelLoader::parseSplitPath(const std::string &split_path, std::string &prefix,
                                     uint16_t &split_no, uint16_t &split_count)
    {
        // Look for pattern: prefix-NNNNN-of-MMMMM.gguf
        size_t gguf_pos = split_path.rfind(".gguf");
        if (gguf_pos == std::string::npos)
            return false;

        std::string without_ext = split_path.substr(0, gguf_pos);

        // Find last "-of-"
        size_t of_pos = without_ext.rfind("-of-");
        if (of_pos == std::string::npos)
            return false;

        // Extract split count (after "-of-")
        std::string count_str = without_ext.substr(of_pos + 4);
        split_count = static_cast<uint16_t>(std::stoul(count_str));

        // Find second-to-last dash (before split number)
        size_t second_dash = without_ext.rfind('-', of_pos - 1);
        if (second_dash == std::string::npos)
            return false;

        // Extract split number (1-based in filename, convert to 0-based)
        std::string num_str = without_ext.substr(second_dash + 1, of_pos - second_dash - 1);
        split_no = static_cast<uint16_t>(std::stoul(num_str)) - 1;

        // Extract prefix
        prefix = without_ext.substr(0, second_dash);

        return true;
    }

    bool ModelLoader::loadSplitFiles()
    {
        // Check if this is a split model
        if (model_.split_count <= 1)
            return true; // Single file, nothing to do

        LOG_INFO("[ModelLoader] Loading multi-part GGUF: " << model_.split_count << " splits");

        // Verify main file is split 0
        if (model_.split_no != 0)
        {
            throw std::runtime_error("[ModelLoader] Main file must be split 0, got split " + std::to_string(model_.split_no) + " for: " + file_path_);
        }

        // Generate paths for all splits
        model_.split_paths.resize(model_.split_count);
        model_.split_data_offsets.resize(model_.split_count);

        model_.split_paths[0] = file_path_;
        model_.split_data_offsets[0] = model_.data_offset;

        // Load additional split files (1 to split_count-1)
        split_streams_.resize(model_.split_count - 1);
#if !defined(_WIN32)
        read_fds_.resize(model_.split_count, -1);
#endif

        for (uint16_t idx = 1; idx < model_.split_count; ++idx)
        {
            std::string split_path = generateSplitPath(file_path_, idx, model_.split_count);
            model_.split_paths[idx] = split_path;

            LOG_DEBUG("[ModelLoader] Loading split " << idx << ": " << split_path);

            // Open split file
            split_streams_[idx - 1].open(split_path, std::ios::binary);
            if (!split_streams_[idx - 1])
            {
                throw std::runtime_error("[ModelLoader] Failed to open split file: " + split_path);
            }
#if !defined(_WIN32)
            read_fds_[idx] = openReadOnlyDescriptor(split_path);
#endif

            // Parse split header to get tensor info
            std::ifstream &stream = split_streams_[idx - 1];

            // Read GGUF magic
            uint32_t magic;
            stream.read(reinterpret_cast<char *>(&magic), sizeof(magic));
            if (magic != 0x46554747) // "GGUF"
            {
                throw std::runtime_error("[ModelLoader] Invalid GGUF magic in split " + std::to_string(idx) + ": " + split_path);
            }

            // Read version
            uint32_t version;
            stream.read(reinterpret_cast<char *>(&version), sizeof(version));

            // Read tensor and metadata counts
            uint64_t tensor_count, kv_count;
            stream.read(reinterpret_cast<char *>(&tensor_count), sizeof(tensor_count));
            stream.read(reinterpret_cast<char *>(&kv_count), sizeof(kv_count));

            // Skip metadata KV pairs
            for (uint64_t i = 0; i < kv_count; ++i)
            {
                // Skip key
                uint64_t key_len;
                stream.read(reinterpret_cast<char *>(&key_len), sizeof(key_len));
                stream.seekg(key_len, std::ios::cur);

                // Skip value type
                uint32_t value_type;
                stream.read(reinterpret_cast<char *>(&value_type), sizeof(value_type));

                // Skip value data based on type
                // Must handle ALL GGUFValueType values with correct sizes
                switch (value_type)
                {
                case 0: // UINT8
                case 1: // INT8
                case 7: // BOOL
                    stream.seekg(1, std::ios::cur);
                    break;
                case 2: // UINT16
                case 3: // INT16
                    stream.seekg(2, std::ios::cur);
                    break;
                case 4: // UINT32
                case 5: // INT32
                case 6: // FLOAT32
                    stream.seekg(4, std::ios::cur);
                    break;
                case 10: // UINT64
                case 11: // INT64
                case 12: // FLOAT64
                    stream.seekg(8, std::ios::cur);
                    break;
                case 8: // STRING
                {
                    uint64_t str_len;
                    stream.read(reinterpret_cast<char *>(&str_len), sizeof(str_len));
                    stream.seekg(str_len, std::ios::cur);
                    break;
                }
                case 9: // ARRAY
                {
                    uint32_t arr_type;
                    uint64_t arr_len;
                    stream.read(reinterpret_cast<char *>(&arr_type), sizeof(arr_type));
                    stream.read(reinterpret_cast<char *>(&arr_len), sizeof(arr_len));

                    // Handle string arrays specially (variable-length elements)
                    if (arr_type == 8) // STRING array
                    {
                        for (uint64_t ai = 0; ai < arr_len; ++ai)
                        {
                            uint64_t str_len;
                            stream.read(reinterpret_cast<char *>(&str_len), sizeof(str_len));
                            stream.seekg(str_len, std::ios::cur);
                        }
                    }
                    else
                    {
                        // Fixed-size array elements
                        size_t elem_size = 0;
                        switch (arr_type)
                        {
                        case 0:
                        case 1:
                        case 7:
                            elem_size = 1;
                            break; // UINT8, INT8, BOOL
                        case 2:
                        case 3:
                            elem_size = 2;
                            break; // UINT16, INT16
                        case 4:
                        case 5:
                        case 6:
                            elem_size = 4;
                            break; // UINT32, INT32, FLOAT32
                        case 10:
                        case 11:
                        case 12:
                            elem_size = 8;
                            break; // UINT64, INT64, FLOAT64
                        default:
                            throw std::runtime_error("[ModelLoader] Unsupported array element type " + std::to_string(arr_type) + " in split " + std::to_string(idx));
                        }
                        stream.seekg(static_cast<std::streamoff>(elem_size * arr_len), std::ios::cur);
                    }
                    break;
                }
                default:
                    throw std::runtime_error("[ModelLoader] Unsupported metadata value type " + std::to_string(value_type) + " in split " + std::to_string(idx));
                }
            }

            // Parse tensor info from this split
            for (uint64_t i = 0; i < tensor_count; ++i)
            {
                GGUFTensorInfo info;

                // Read tensor name
                uint64_t name_len;
                stream.read(reinterpret_cast<char *>(&name_len), sizeof(name_len));
                info.name.resize(name_len);
                stream.read(&info.name[0], name_len);

                // Read n_dims
                uint32_t n_dims;
                stream.read(reinterpret_cast<char *>(&n_dims), sizeof(n_dims));

                // Read dimensions
                info.dimensions.resize(n_dims);
                for (uint32_t d = 0; d < n_dims; ++d)
                {
                    stream.read(reinterpret_cast<char *>(&info.dimensions[d]), sizeof(uint64_t));
                }

                // Canonicalize GGML 4D trailing singleton dims and swap 2D to [rows, cols]
                // Must match normalizeGGUFTensorDimensions() in parseTensorInfo() above
                normalizeGGUFTensorDimensions(info.dimensions, n_dims);

                // Read tensor type
                uint32_t type_val;
                stream.read(reinterpret_cast<char *>(&type_val), sizeof(type_val));
                info.type = static_cast<GGUFTensorType>(type_val);

                // Read offset
                stream.read(reinterpret_cast<char *>(&info.offset), sizeof(info.offset));

                // Calculate size
                info.size_bytes = 1;
                for (auto dim : info.dimensions)
                {
                    info.size_bytes *= dim;
                }
                size_t type_size = info.getTypeSize();
                size_t block_size = info.getBlockSize();
                if (block_size > 0)
                {
                    info.size_bytes = (info.size_bytes / block_size) * type_size;
                }
                else
                {
                    info.size_bytes *= type_size;
                }

                // Mark which split this tensor belongs to
                info.split_idx = idx;

                // Add to model's tensor list
                model_.tensors.push_back(info);
            }

            // Calculate data offset (32-byte aligned)
            std::streampos pos = stream.tellg();
            uint64_t cur = static_cast<uint64_t>(pos);
            uint64_t align = model_.alignment ? model_.alignment : 32;
            uint64_t aligned = (cur + align - 1) / align * align;
            model_.split_data_offsets[idx] = aligned;

            LOG_DEBUG("[ModelLoader] Split " << idx << " has " << tensor_count << " tensors");
        }

        LOG_DEBUG("[ModelLoader] Total tensors across all splits: " << model_.tensors.size());
        return true;
    }

    // =============================================================================
    // INT8 DEQUANTIZATION HELPERS
    // =============================================================================

    std::shared_ptr<TensorBase> ModelLoader::dequantizeToINT8(
        const GGUFTensorInfo *info,
        const std::vector<size_t> &shape,
        const std::vector<uint8_t> &raw)
    {
        // Ensure NUMA binding before allocating temporary tensors
        if (factory_)
        {
            factory_->ensureNumaBinding();
        }

        // Step 1: Create temporary quantized tensor using factory
        std::unique_ptr<TensorBase> temp_unique;

        if (factory_)
        {
            // Use factory for NUMA-aware allocation
            switch (info->type)
            {
            case GGUFTensorType::IQ4_NL:
                temp_unique = factory_->createQuantized(TensorType::IQ4_NL, shape, raw);
                break;
            case GGUFTensorType::IQ4_XS:
                temp_unique = factory_->createQuantized(TensorType::IQ4_XS, shape, raw);
                break;
            case GGUFTensorType::Q8_0:
                temp_unique = factory_->createQuantized(TensorType::Q8_0, shape, raw);
                break;
            case GGUFTensorType::Q4_0:
                temp_unique = factory_->createQuantized(TensorType::Q4_0, shape, raw);
                break;
            case GGUFTensorType::Q4_1:
                temp_unique = factory_->createQuantized(TensorType::Q4_1, shape, raw);
                break;
            case GGUFTensorType::Q5_0:
                std::cerr << "ModelLoader calling createQuantized for Q5_0" << std::endl;
                temp_unique = factory_->createQuantized(TensorType::Q5_0, shape, raw);
                break;
            case GGUFTensorType::Q5_1:
                temp_unique = factory_->createQuantized(TensorType::Q5_1, shape, raw);
                break;
            case GGUFTensorType::Q6_K:
                temp_unique = factory_->createQuantized(TensorType::Q6_K, shape, raw);
                break;
            case GGUFTensorType::Q2_K:
                temp_unique = factory_->createQuantized(TensorType::Q2_K, shape, raw);
                break;
            case GGUFTensorType::Q3_K:
                temp_unique = factory_->createQuantized(TensorType::Q3_K, shape, raw);
                break;
            case GGUFTensorType::Q4_K:
                temp_unique = factory_->createQuantized(TensorType::Q4_K, shape, raw);
                break;
            case GGUFTensorType::Q5_K:
                temp_unique = factory_->createQuantized(TensorType::Q5_K, shape, raw);
                break;
            case GGUFTensorType::Q8_K:
                temp_unique = factory_->createQuantized(TensorType::Q8_K, shape, raw);
                break;
            case GGUFTensorType::IQ2_XXS:
                temp_unique = factory_->createQuantized(TensorType::IQ2_XXS, shape, raw);
                break;
            case GGUFTensorType::IQ2_XS:
                temp_unique = factory_->createQuantized(TensorType::IQ2_XS, shape, raw);
                break;
            case GGUFTensorType::IQ3_XXS:
                temp_unique = factory_->createQuantized(TensorType::IQ3_XXS, shape, raw);
                break;
            case GGUFTensorType::IQ2_S:
                temp_unique = factory_->createQuantized(TensorType::IQ2_S, shape, raw);
                break;
            case GGUFTensorType::IQ3_S:
                temp_unique = factory_->createQuantized(TensorType::IQ3_S, shape, raw);
                break;
            case GGUFTensorType::IQ1_S:
                temp_unique = factory_->createQuantized(TensorType::IQ1_S, shape, raw);
                break;
            case GGUFTensorType::IQ1_M:
                temp_unique = factory_->createQuantized(TensorType::IQ1_M, shape, raw);
                break;
            case GGUFTensorType::MXFP4:
                temp_unique = factory_->createQuantized(TensorType::MXFP4, shape, raw);
                break;
            case GGUFTensorType::Q2_0:
                temp_unique = factory_->createQuantized(TensorType::Q2_0, shape, raw);
                break;
            default:
                LOG_ERROR("[ModelLoader] INT8 dequantization not supported for type: "
                          << static_cast<int>(info->type));
                return nullptr;
            }
        }
        else
        {
            // Fallback: create without factory
            switch (info->type)
            {
            case GGUFTensorType::IQ4_NL:
                temp_unique = std::make_unique<IQ4_NLTensor>(shape, raw);
                break;
            case GGUFTensorType::IQ4_XS:
                temp_unique = std::make_unique<IQ4_XSTensor>(shape, raw);
                break;
            case GGUFTensorType::Q8_0:
                temp_unique = std::make_unique<Q8_0Tensor>(shape, raw);
                break;
            case GGUFTensorType::Q4_0:
                temp_unique = std::make_unique<Q4_0Tensor>(shape, raw);
                break;
            case GGUFTensorType::Q4_1:
                temp_unique = std::make_unique<Q4_1Tensor>(shape, raw);
                break;
            case GGUFTensorType::Q5_0:
                temp_unique = std::make_unique<Q5_0Tensor>(shape, raw);
                break;
            case GGUFTensorType::Q5_1:
                temp_unique = std::make_unique<Q5_1Tensor>(shape, raw);
                break;
            case GGUFTensorType::Q6_K:
                temp_unique = std::make_unique<Q6_KTensor>(shape, raw);
                break;
            case GGUFTensorType::Q2_K:
                temp_unique = std::make_unique<Q2_KTensor>(shape, raw);
                break;
            case GGUFTensorType::Q3_K:
                temp_unique = std::make_unique<Q3_KTensor>(shape, raw);
                break;
            case GGUFTensorType::Q4_K:
                temp_unique = std::make_unique<Q4_KTensor>(shape, raw);
                break;
            case GGUFTensorType::Q5_K:
                temp_unique = std::make_unique<Q5_KTensor>(shape, raw);
                break;
            case GGUFTensorType::Q8_K:
                temp_unique = std::make_unique<Q8_KTensor>(shape, raw);
                break;
            case GGUFTensorType::IQ2_XXS:
                temp_unique = std::make_unique<IQ2_XXSTensor>(shape, raw);
                break;
            case GGUFTensorType::IQ2_XS:
                temp_unique = std::make_unique<IQ2_XSTensor>(shape, raw);
                break;
            case GGUFTensorType::IQ3_XXS:
                temp_unique = std::make_unique<IQ3_XXSTensor>(shape, raw);
                break;
            case GGUFTensorType::IQ2_S:
                temp_unique = std::make_unique<IQ2_STensor>(shape, raw);
                break;
            case GGUFTensorType::IQ3_S:
                temp_unique = std::make_unique<IQ3_STensor>(shape, raw);
                break;
            case GGUFTensorType::IQ1_S:
                temp_unique = std::make_unique<IQ1_STensor>(shape, raw);
                break;
            case GGUFTensorType::IQ1_M:
                temp_unique = std::make_unique<IQ1_MTensor>(shape, raw);
                break;
            case GGUFTensorType::MXFP4:
                temp_unique = std::make_unique<MXFP4Tensor>(shape, raw);
                break;
            case GGUFTensorType::Q2_0:
                temp_unique = std::make_unique<Q2_0Tensor>(shape, raw);
                break;
            default:
                LOG_ERROR("[ModelLoader] INT8 dequantization not supported for type: "
                          << static_cast<int>(info->type));
                return nullptr;
            }
        }

        if (!temp_unique)
        {
            LOG_ERROR("[ModelLoader] Failed to create temporary tensor for INT8 dequantization");
            return nullptr;
        }

        // Step 2: Use tensor's built-in to_int8_blocked() method
        TensorBase *temp_tensor = temp_unique.get();
        size_t total_elements = 1;
        for (auto dim : shape)
            total_elements *= dim;

        // Use per-tensor quantization (single scale for entire tensor)
        constexpr size_t BLOCK_SIZE = 256; // Standard block size
        size_t num_blocks = (total_elements + BLOCK_SIZE - 1) / BLOCK_SIZE;

        std::vector<int8_t> int8_data(total_elements);
        std::vector<float> scales(num_blocks);

        temp_tensor->to_int8_blocked(int8_data.data(), scales.data(), BLOCK_SIZE);

        // Step 3: Create INT8Tensor with per-tensor scale (average of block scales)
        float avg_scale = 0.0f;
        for (auto scale : scales)
            avg_scale += scale;
        avg_scale /= static_cast<float>(num_blocks);

        return std::make_shared<INT8Tensor>(shape, int8_data, avg_scale);
    }

    // =============================================================================
    // FP32 DEQUANTIZATION
    // =============================================================================

    std::shared_ptr<TensorBase> ModelLoader::dequantizeToFP32(
        const GGUFTensorInfo *info,
        const std::vector<size_t> &shape,
        const std::vector<uint8_t> &raw)
    {
        // Ensure NUMA binding before allocating the dequantized output buffer
        if (factory_)
        {
            factory_->ensureNumaBinding();
        }

        // Calculate total elements
        size_t total_elements = 1;
        for (auto dim : shape)
            total_elements *= dim;

        // Allocate FP32 buffer
        std::vector<float> fp32_data(total_elements);

        // Dequantize based on tensor type
        switch (info->type)
        {
        case GGUFTensorType::F32:
            // Already FP32 - just copy
            std::memcpy(fp32_data.data(), raw.data(), total_elements * sizeof(float));
            break;

        case GGUFTensorType::F16:
        {
            // FP16 -> FP32 conversion
            // Reinterpret uint8_t raw bytes as uint16_t
            const uint16_t *fp16_raw = reinterpret_cast<const uint16_t *>(raw.data());
            std::vector<uint16_t> fp16_data(fp16_raw, fp16_raw + total_elements);
            auto temp_tensor = std::make_shared<FP16Tensor>(shape, fp16_data);
            temp_tensor->to_fp32(fp32_data.data());
            break;
        }

        case GGUFTensorType::Q4_0:
        {
            auto temp_tensor = std::make_shared<Q4_0Tensor>(shape, raw);
            temp_tensor->to_fp32(fp32_data.data());
            break;
        }

        case GGUFTensorType::Q4_1:
        {
            auto temp_tensor = std::make_shared<Q4_1Tensor>(shape, raw);
            temp_tensor->to_fp32(fp32_data.data());
            break;
        }

        case GGUFTensorType::Q5_0:
        {
            auto temp_tensor = std::make_shared<Q5_0Tensor>(shape, raw);
            temp_tensor->to_fp32(fp32_data.data());
            break;
        }

        case GGUFTensorType::Q5_1:
        {
            auto temp_tensor = std::make_shared<Q5_1Tensor>(shape, raw);
            temp_tensor->to_fp32(fp32_data.data());
            break;
        }

        case GGUFTensorType::Q8_0:
        {
            auto temp_tensor = std::make_shared<Q8_0Tensor>(shape, raw);
            temp_tensor->to_fp32(fp32_data.data());
            break;
        }

        case GGUFTensorType::Q6_K:
        {
            auto temp_tensor = std::make_shared<Q6_KTensor>(shape, raw);
            temp_tensor->to_fp32(fp32_data.data());
            break;
        }

        case GGUFTensorType::Q2_K:
        {
            auto temp_tensor = std::make_shared<Q2_KTensor>(shape, raw);
            temp_tensor->to_fp32(fp32_data.data());
            break;
        }

        case GGUFTensorType::Q3_K:
        {
            auto temp_tensor = std::make_shared<Q3_KTensor>(shape, raw);
            temp_tensor->to_fp32(fp32_data.data());
            break;
        }

        case GGUFTensorType::Q4_K:
        {
            auto temp_tensor = std::make_shared<Q4_KTensor>(shape, raw);
            temp_tensor->to_fp32(fp32_data.data());
            break;
        }

        case GGUFTensorType::Q5_K:
        {
            auto temp_tensor = std::make_shared<Q5_KTensor>(shape, raw);
            temp_tensor->to_fp32(fp32_data.data());
            break;
        }

        case GGUFTensorType::Q8_K:
        {
            auto temp_tensor = std::make_shared<Q8_KTensor>(shape, raw);
            temp_tensor->to_fp32(fp32_data.data());
            break;
        }

        case GGUFTensorType::IQ4_NL:
        {
            auto temp_tensor = std::make_shared<IQ4_NLTensor>(shape, raw);
            temp_tensor->to_fp32(fp32_data.data());
            break;
        }

        case GGUFTensorType::IQ4_XS:
        {
            auto temp_tensor = std::make_shared<IQ4_XSTensor>(shape, raw);
            temp_tensor->to_fp32(fp32_data.data());
            break;
        }

        case GGUFTensorType::IQ2_XXS:
        {
            auto temp_tensor = std::make_shared<IQ2_XXSTensor>(shape, raw);
            temp_tensor->to_fp32(fp32_data.data());
            break;
        }

        case GGUFTensorType::IQ2_XS:
        {
            auto temp_tensor = std::make_shared<IQ2_XSTensor>(shape, raw);
            temp_tensor->to_fp32(fp32_data.data());
            break;
        }

        case GGUFTensorType::IQ3_XXS:
        {
            auto temp_tensor = std::make_shared<IQ3_XXSTensor>(shape, raw);
            temp_tensor->to_fp32(fp32_data.data());
            break;
        }

        case GGUFTensorType::IQ2_S:
        {
            auto temp_tensor = std::make_shared<IQ2_STensor>(shape, raw);
            temp_tensor->to_fp32(fp32_data.data());
            break;
        }

        case GGUFTensorType::IQ3_S:
        {
            auto temp_tensor = std::make_shared<IQ3_STensor>(shape, raw);
            temp_tensor->to_fp32(fp32_data.data());
            break;
        }

        case GGUFTensorType::IQ1_S:
        {
            auto temp_tensor = std::make_shared<IQ1_STensor>(shape, raw);
            temp_tensor->to_fp32(fp32_data.data());
            break;
        }

        case GGUFTensorType::IQ1_M:
        {
            auto temp_tensor = std::make_shared<IQ1_MTensor>(shape, raw);
            temp_tensor->to_fp32(fp32_data.data());
            break;
        }

        case GGUFTensorType::MXFP4:
        {
            auto temp_tensor = std::make_shared<MXFP4Tensor>(shape, raw);
            temp_tensor->to_fp32(fp32_data.data());
            break;
        }

        case GGUFTensorType::Q2_0:
        {
            auto temp_tensor = std::make_shared<Q2_0Tensor>(shape, raw);
            temp_tensor->to_fp32(fp32_data.data());
            break;
        }

        default:
            LOG_ERROR("[ModelLoader] FP32 dequantization not supported for type: "
                      << static_cast<int>(info->type));
            return nullptr;
        }

        // Create FP32 tensor using factory (NUMA-aware allocation)
        if (!factory_)
        {
            LOG_ERROR("[ModelLoader] TensorFactory is required for FP32 dequantization but is null");
            return nullptr;
        }

        auto fp32_tensor = factory_->createFP32(shape);
        TensorFactory::numaMemcpy(fp32_tensor->mutable_data(), fp32_data.data(), total_elements * sizeof(float));

        return fp32_tensor;
    }

    void ModelLoader::dequantizeIQ4_NLToFP32(
        const std::vector<uint8_t> &raw,
        std::vector<float> &fp32_buffer,
        const std::vector<size_t> &shape)
    {
        // Use IQ4_NLTensor to do the decoding
        auto temp_tensor = std::make_shared<IQ4_NLTensor>(shape, raw);
        temp_tensor->to_fp32(fp32_buffer.data());
    }

    void ModelLoader::dequantizeQ8_0ToFP32(
        const std::vector<uint8_t> &raw,
        std::vector<float> &fp32_buffer,
        const std::vector<size_t> &shape)
    {
        auto temp_tensor = std::make_shared<Q8_0Tensor>(shape, raw);
        temp_tensor->to_fp32(fp32_buffer.data());
    }

    void ModelLoader::dequantizeQ4_0ToFP32(
        const std::vector<uint8_t> &raw,
        std::vector<float> &fp32_buffer,
        const std::vector<size_t> &shape)
    {
        auto temp_tensor = std::make_shared<Q4_0Tensor>(shape, raw);
        temp_tensor->to_fp32(fp32_buffer.data());
    }

    void ModelLoader::dequantizeQ6_KToFP32(
        const std::vector<uint8_t> &raw,
        std::vector<float> &fp32_buffer,
        const std::vector<size_t> &shape)
    {
        auto temp_tensor = std::make_shared<Q6_KTensor>(shape, raw);
        temp_tensor->to_fp32(fp32_buffer.data());
    }

    // =============================================================================
    // IModelLoader INTERFACE IMPLEMENTATIONS
    // =============================================================================

    std::vector<std::string> ModelLoader::tensorNames() const
    {
        std::vector<std::string> names;
        names.reserve(model_.tensors.size());
        for (const auto &t : model_.tensors)
        {
            names.push_back(t.name);
        }
        if (predictor_loader_)
        {
            auto extra = predictor_loader_->tensorNames();
            names.insert(names.end(), extra.begin(), extra.end());
        }
        return names;
    }

    std::vector<std::string> ModelLoader::materializationNames() const
    {
        std::vector<std::string> names;
        names.reserve(tensorCount());
        for (const auto &tensor : model_.tensors) names.push_back(tensor.name);
        if (predictor_manifest_ && predictor_materialization_ == SharedPredictorMaterialization::Active)
            for (const auto &source : predictor_manifest_->sources())
                if (source.source == Qwen4ExpTensorSource::Predictor && source.consumed)
                    names.push_back(source.tensor.name);
        return names;
    }

    size_t ModelLoader::tensorCount() const
    {
        return model_.tensors.size() + (predictor_loader_ ? predictor_loader_->tensorCount() : 0u);
    }

    size_t ModelLoader::totalBytes() const
    {
        size_t total = 0;
        for (const auto &t : model_.tensors)
        {
            if (t.size_bytes > std::numeric_limits<size_t>::max() - total)
                throw std::overflow_error("GGUF native tensor byte total overflow");
            total += t.size_bytes;
        }
        const auto predictor_bytes = predictor_loader_ ? predictor_loader_->totalBytes() : 0u;
        if (predictor_bytes > std::numeric_limits<size_t>::max() - total)
            throw std::overflow_error("Shared predictor native tensor byte total overflow");
        return total + predictor_bytes;
    }

    int ModelLoader::getInt(const std::string &key, int default_val) const
    {
        // Try direct model fields first (common hyperparameters)
        if (key == "block_count")
            return static_cast<int>(model_.block_count);
        if (key == "head_count")
            return static_cast<int>(model_.head_count);
        if (key == "head_count_kv")
            return static_cast<int>(model_.head_count_kv);

        // Search metadata with architecture prefix
        std::string full_key = model_.architecture + "." + key;
        auto it = model_.metadata.find(full_key);
        if (it != model_.metadata.end())
        {
            if (it->second.type == GGUFValueType::UINT32)
                return static_cast<int>(it->second.asUInt32());
            if (it->second.type == GGUFValueType::INT32)
            {
                int32_t val;
                std::memcpy(&val, it->second.data.data(), 4);
                return val;
            }
        }

        // Try without architecture prefix
        it = model_.metadata.find(key);
        if (it != model_.metadata.end())
        {
            if (it->second.type == GGUFValueType::UINT32)
                return static_cast<int>(it->second.asUInt32());
        }

        return default_val;
    }

    uint64_t ggufFeedForwardLength(const GGUFModel &model)
    {
        // Same scalar lookup as ModelLoader::getUInt64: architecture-prefixed
        // key first, then the unprefixed key, accepting only unsigned scalars.
        const auto scalar = [&](const std::string &key) -> uint64_t
        {
            for (const std::string &name : {model.architecture + "." + key, key})
            {
                const auto it = model.metadata.find(name);
                if (it == model.metadata.end())
                    continue;
                if (it->second.type == GGUFValueType::UINT64)
                    return it->second.asUInt64();
                if (it->second.type == GGUFValueType::UINT32)
                    return static_cast<uint64_t>(it->second.asUInt32());
            }
            return 0;
        };
        for (const char *key : {"feed_forward_length", "expert_shared_feed_forward_length",
                                "expert_feed_forward_length"})
            if (const uint64_t width = scalar(key))
                return width;
        const auto ends_with = [](const std::string &name, std::string_view suffix)
        {
            return name.size() >= suffix.size() &&
                   name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
        };
        for (const auto &tensor : model.tensors)
            if (tensor.dimensions.size() == 2 &&
                (ends_with(tensor.name, ".ffn_gate.weight") || ends_with(tensor.name, ".ffn_up.weight")))
                return tensor.dimensions[0];
        return 0;
    }

    uint64_t ModelLoader::getUInt64(const std::string &key, uint64_t default_val) const
    {
        // Try direct model fields first (common hyperparameters)
        if (key == "block_count")
            return model_.block_count;
        if (key == "embedding_length")
            return model_.embedding_length;
        if (key == "context_length")
            return model_.context_length;
        if (key == "head_count")
            return model_.head_count;
        if (key == "head_count_kv")
            return model_.head_count_kv;
        if (key == "vocab_size")
            return model_.vocab_size;

        // Search metadata with architecture prefix
        std::string full_key = model_.architecture + "." + key;
        auto it = model_.metadata.find(full_key);
        if (it != model_.metadata.end())
        {
            if (it->second.type == GGUFValueType::UINT64)
                return it->second.asUInt64();
            if (it->second.type == GGUFValueType::UINT32)
                return static_cast<uint64_t>(it->second.asUInt32());
        }

        // Try without architecture prefix
        it = model_.metadata.find(key);
        if (it != model_.metadata.end())
        {
            if (it->second.type == GGUFValueType::UINT64)
                return it->second.asUInt64();
            if (it->second.type == GGUFValueType::UINT32)
                return static_cast<uint64_t>(it->second.asUInt32());
        }

        return default_val;
    }

    float ModelLoader::getFloat(const std::string &key, float default_val) const
    {
        // Try direct model fields first
        if (key == "rope_theta")
            return model_.rope_theta;
        if (key == "rms_norm_eps")
            return model_.rms_norm_eps;

        // Search metadata with architecture prefix
        std::string full_key = model_.architecture + "." + key;
        auto it = model_.metadata.find(full_key);
        if (it != model_.metadata.end())
        {
            if (it->second.type == GGUFValueType::FLOAT32)
                return it->second.asFloat32();
        }

        // Try without architecture prefix
        it = model_.metadata.find(key);
        if (it != model_.metadata.end())
        {
            if (it->second.type == GGUFValueType::FLOAT32)
                return it->second.asFloat32();
        }

        return default_val;
    }

    std::string ModelLoader::getString(const std::string &key, const std::string &default_val) const
    {
        // Try direct model fields first
        if (key == "architecture")
            return model_.architecture;

        // Search metadata with prefix
        std::string full_key = model_.architecture + "." + key;
        auto it = model_.metadata.find(full_key);
        if (it != model_.metadata.end())
        {
            if (it->second.type == GGUFValueType::STRING)
                return it->second.asString();
        }

        // Try general prefix
        full_key = "general." + key;
        it = model_.metadata.find(full_key);
        if (it != model_.metadata.end())
        {
            if (it->second.type == GGUFValueType::STRING)
                return it->second.asString();
        }

        // Try without prefix
        it = model_.metadata.find(key);
        if (it != model_.metadata.end())
        {
            if (it->second.type == GGUFValueType::STRING)
                return it->second.asString();
        }

        return default_val;
    }

} // namespace llaminar2
