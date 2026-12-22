/**
 * @file DiskPrefixStorageBackend.cpp
 * @brief Crash-tolerant implementation of the model-specific prefix archive.
 *
 * The format is deliberately simple:
 *
 *   archive header
 *   [record preamble][JSON metadata][commit footer]
 *   [record preamble][JSON metadata][commit footer]
 *
 * Payload sections live in immutable files named by opaque storage generations
 * in the adjacent `.blocks` directory. Their native file and directory entries
 * become durable before the journal references them. After a replacement or
 * eviction commits, its retired file is unlinked; existing readers retain only
 * that exact inode. Restart removes files not named by committed live metadata.
 *
 * Metadata is parsed with nlohmann::json rather than ad-hoc string searching.
 * A record is visible only when its footer is present and its metadata
 * checksum matches. Payload sections are read once into their final owners;
 * no checksum, hash or equality scan ever examines their contents.
 * Compaction copies metadata only. Payload reclamation does not depend on the
 * worker catching a moving append frontier, so continuous cache churn cannot
 * accumulate obsolete multi-gigabyte payload copies in either journal inode.
 * Bulk maintenance uses bounded O_DSYNC writes on that worker. A bounded
 * scratch allocation alone cannot prevent a whole-archive dirty-page backlog
 * from starving the small fsync that a live RAM-capacity receipt depends on.
 * Range writeback is insufficient on container OverlayFS mappings, so there
 * is no separate submit/join lifecycle or filesystem-dependent alternate path.
 * RAM demotion authenticates its backing under the existing archive lock.
 * Unchanged payload identity, layout and flags reuse durable bytes with a small touch.
 * Lookup can reconcile a batch of participant hints against one committed
 * metadata snapshot without opening payloads or changing archive recency.
 * Each cached index retains its metadata inode until refresh replaces that
 * generation. Native read errors preserve the journal and fail the operation;
 * they do not authorize the incomplete-append recovery truncation.
 * Once commit framing is verified, semantic errors preserve the journal and payloads.
 * Old CPU encodings remain opaque records under the same index and byte budget:
 * lookup cannot hydrate them, while compaction preserves their original metadata
 * and ordinary eviction may retire their payload. A malformed current CPU
 * encoding fails initialization without truncating a committed journal.
 * Independent archive maintenance inherits the admitted CPU partition rather
 * than the inference creator's single OpenMP place; caller placement is restored.
 */

#include "execution/prefix_cache/DiskPrefixStorageBackend.h"

#include "execution/prefix_cache/BlockHash.h"
#include "execution/prefix_cache/RamPrefixStorageBackend.h"
#include "execution/prefix_cache/PrefixArchiveMaintenanceWriter.h"
#include "utils/PerfStatsCollector.h"
#include "utils/ScopedOpenMPPartitionAffinity.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <limits>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <sys/file.h>
#include <sys/stat.h>
#include <utility>
#include <unordered_set>
#include <unistd.h>
#include <filesystem>

namespace llaminar2
{
    namespace
    {
        using json = nlohmann::json;

        constexpr std::array<char, 8> kArchiveMagic = {'L', 'L', 'K', 'V', 'C', '0', '0', '1'};
        constexpr std::array<char, 8> kRecordMagic = {'L', 'L', 'K', 'V', 'R', '0', '0', '1'};
        constexpr std::array<char, 8> kCommitMagic = {'L', 'L', 'K', 'V', 'D', 'O', 'N', 'E'};
        // Version 6: model auxiliary blocks are one packed per-layer-variable
        // extent (block_bytes), and layouts count model-state layers.
        constexpr uint32_t kArchiveVersion = 6;
        constexpr uint32_t kRecordVersion = 6;
        // The journal envelope is unchanged. Only a DSpark PUT has a v7
        // record; ordinary PUT, touch and delete retain their exact v6 codec.
        constexpr uint32_t kDrafterPutRecordVersion = 7;
        constexpr uint32_t kPutRecord = 1;
        constexpr uint32_t kDeleteRecord = 2;
        constexpr uint32_t kTouchRecord = 3;
        constexpr uint64_t kArchiveHeaderBytes = 80;
        constexpr uint64_t kRecordPreambleBytes = 56;
        constexpr uint64_t kRecordFooterBytes = 16;
        constexpr uint64_t kMaximumMetadataBytes = 1024ull * 1024ull;
        constexpr uint64_t kMaximumRecordBytes =
            kRecordPreambleBytes + kMaximumMetadataBytes + kRecordFooterBytes;
        constexpr std::array<const char *, 7> kSectionNames = {
            "kv",
            "hybrid",
            "mtp",
            "terminal_hidden",
            "terminal_logits",
            "model_auxiliary",
            "model_runtime_state",
        };

        /** @brief Move-only native descriptor; an open inode survives rename. */
        class FileDescriptor
        {
        public:
            /** @brief Adopt one descriptor returned by a native open operation. */
            explicit FileDescriptor(int value = -1) : value_(value) {}
            /** @brief Close exactly the owned descriptor; no pathname mutation. */
            ~FileDescriptor()
            {
                if (value_ >= 0)
                    ::close(value_);
            }
            FileDescriptor(const FileDescriptor &) = delete;
            FileDescriptor &operator=(const FileDescriptor &) = delete;
            /** @brief Transfer ownership, leaving the old handle empty. */
            FileDescriptor(FileDescriptor &&other) noexcept : value_(other.value_)
            {
                other.value_ = -1;
            }
            /** @brief Retire the previous descriptor before taking ownership. */
            FileDescriptor &operator=(FileDescriptor &&other) noexcept
            {
                if (this != &other)
                {
                    if (value_ >= 0)
                        ::close(value_);
                    value_ = std::exchange(other.value_, -1);
                }
                return *this;
            }
            /** @return Borrowed descriptor; ownership stays with this handle. */
            int get() const { return value_; }
            /** @return Transfer the descriptor to an index lease or hydration ticket. */
            int release() noexcept { return std::exchange(value_, -1); }
            /** @return Whether a native descriptor was successfully acquired. */
            explicit operator bool() const { return value_ >= 0; }

        private:
            int value_ = -1;
        };

        /** @brief Cross-process serialization for index publication or copying. */
        class AdvisoryLock
        {
        public:
            /** @brief A try-lock is used only for the sole compaction writer. */
            enum class Acquisition { Exclusive, TryExclusive };
            /** @brief Acquire without borrowing the foreground index mutex. */
            explicit AdvisoryLock(
                const std::filesystem::path &path,
                Acquisition acquisition = Acquisition::Exclusive)
                : fd_(::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600))
            {
                if (!fd_)
                {
                    error_ = errno;
                    return;
                }
                const int operation = LOCK_EX |
                    (acquisition == Acquisition::TryExclusive ? LOCK_NB : 0);
                locked_ = ::flock(fd_.get(), operation) == 0;
                if (!locked_)
                    error_ = errno;
            }
            /** @brief Release only this descriptor's native advisory lock. */
            ~AdvisoryLock()
            {
                if (locked_)
                    (void)::flock(fd_.get(), LOCK_UN);
            }
            /** @return Whether this scope owns the requested process lease. */
            bool locked() const { return locked_; }
            /** @return Native acquisition error, distinct from peer ownership. */
            int error() const noexcept { return error_; }

        private:
            FileDescriptor fd_;
            bool locked_ = false;
            int error_ = 0;
        };

        void storeU32(uint8_t *destination, uint32_t value)
        {
            for (int byte = 0; byte < 4; ++byte)
                destination[byte] = static_cast<uint8_t>((value >> (byte * 8)) & 0xffu);
        }

        void storeU64(uint8_t *destination, uint64_t value)
        {
            for (int byte = 0; byte < 8; ++byte)
                destination[byte] = static_cast<uint8_t>((value >> (byte * 8)) & 0xffu);
        }

        uint32_t loadU32(const uint8_t *source)
        {
            uint32_t value = 0;
            for (int byte = 0; byte < 4; ++byte)
                value |= static_cast<uint32_t>(source[byte]) << (byte * 8);
            return value;
        }

        uint64_t loadU64(const uint8_t *source)
        {
            uint64_t value = 0;
            for (int byte = 0; byte < 8; ++byte)
                value |= static_cast<uint64_t>(source[byte]) << (byte * 8);
            return value;
        }

        bool writeAll(int fd, const void *bytes, size_t byte_count)
        {
            const auto *cursor = static_cast<const uint8_t *>(bytes);
            size_t remaining = byte_count;
            while (remaining > 0)
            {
                const ssize_t written = ::write(fd, cursor, remaining);
                if (written < 0 && errno == EINTR)
                    continue;
                if (written <= 0)
                    return false;
                cursor += static_cast<size_t>(written);
                remaining -= static_cast<size_t>(written);
            }
            return true;
        }

        bool preadAll(int fd, void *bytes, size_t byte_count, uint64_t offset)
        {
            auto *cursor = static_cast<uint8_t *>(bytes);
            size_t remaining = byte_count;
            while (remaining > 0)
            {
                const ssize_t read_bytes = ::pread(
                    fd,
                    cursor,
                    remaining,
                    static_cast<off_t>(offset));
                if (read_bytes < 0 && errno == EINTR)
                    continue;
                if (read_bytes <= 0)
                    return false;
                cursor += static_cast<size_t>(read_bytes);
                offset += static_cast<uint64_t>(read_bytes);
                remaining -= static_cast<size_t>(read_bytes);
            }
            return true;
        }

        uint64_t fileSize(int fd)
        {
            struct stat state
            {
            };
            return ::fstat(fd, &state) == 0
                       ? static_cast<uint64_t>(state.st_size)
                       : 0;
        }

        bool isLowerHexDigest(const std::string &value)
        {
            if (value.size() != 64)
                return false;
            return std::all_of(
                value.begin(),
                value.end(),
                [](char character)
                {
                    return (character >= '0' && character <= '9') ||
                           (character >= 'a' && character <= 'f');
                });
        }

        /** @return Digest of the small serialized metadata record, never payload storage. */
        uint64_t metadataChecksum(const std::string &metadata)
        { return hashPrefixBytes(metadata.data(), metadata.size()); }

        uint64_t recordCommitChecksum(
            uint32_t type,
            uint64_t sequence,
            uint64_t metadata_checksum,
            const json &sections)
        {
            uint64_t checksum = combinePrefixHash(metadata_checksum, type);
            checksum = combinePrefixHash(checksum, sequence);
            for (const auto &section : sections)
            {
                checksum = combinePrefixHash(
                    checksum,
                    section.value("bytes", uint64_t{0}));
            }
            return checksum;
        }

        json keyToJson(const PrefixCacheKey &key)
        {
            return {
                {"fingerprint", key.fingerprint},
                {"parent_hash", key.parent_hash},
                {"token_hash", key.token_hash},
                {"block_index", key.block_index},
                {"token_start", key.token_start},
                {"token_count", key.token_count},
            };
        }

        bool keyFromJson(const json &value, PrefixCacheKey *key)
        {
            if (!key || !value.is_object())
                return false;
            try
            {
                key->fingerprint = value.at("fingerprint").get<uint64_t>();
                key->parent_hash = value.at("parent_hash").get<uint64_t>();
                key->token_hash = value.at("token_hash").get<uint64_t>();
                key->block_index = value.at("block_index").get<int>();
                key->token_start = value.at("token_start").get<int>();
                key->token_count = value.at("token_count").get<int>();
                return key->valid();
            }
            catch (const json::exception &)
            {
                return false;
            }
        }

        /** @brief Serialize exact auxiliary shape without touching its payload. */
        json auxiliaryLayoutToJson(const PrefixAuxiliaryPayloadLayout &layout)
        {
            return {{"kind", layout.kind ? static_cast<uint32_t>(*layout.kind) : 0u},
                {"block_bytes", layout.block_bytes},
                {"endpoint_bytes", layout.endpoint_bytes}, {"includes_endpoint", layout.includes_endpoint}};
        }
        /** @brief Decode an explicit versioned auxiliary descriptor; missing fields are invalid. */
        PrefixAuxiliaryPayloadLayout auxiliaryLayoutFromJson(const json &value)
        {
            PrefixAuxiliaryPayloadLayout layout;
            const auto kind = value.at("kind").get<uint32_t>();
            if (kind != 0u) layout.kind = static_cast<CacheAuxiliaryStateKind>(kind);
            layout.block_bytes = value.at("block_bytes").get<size_t>();
            layout.endpoint_bytes = value.at("endpoint_bytes").get<size_t>();
            layout.includes_endpoint = value.at("includes_endpoint").get<bool>();
            (void)layout.blockBytes();
            return layout;
        }

        /** @brief Bind a serialized draft endpoint to the same immutable prefix as the target banks. */
        bool drafterEndpointMatchesKey(const PrefixPayloadLayout &layout, const PrefixCacheKey &key)
        {
            if (!layout.drafter_endpoint) return true;
            const int frontier = layout.drafter_endpoint->frontier();
            if (!layout.main_auxiliary.includes_endpoint) return frontier == 0;
            return key.token_start >= 0 && key.token_count > 0 && frontier >= key.token_count &&
                frontier - key.token_count == key.token_start && layout.drafterEndpointBytes() != 0;
        }

        /** @brief Read an explicitly bounded nonnegative wire integer, without JSON narrowing. */
        uint64_t readDrafterGeometry(const json &value, const char *key, uint64_t maximum)
        {
            const auto &field = value.at(key);
            if (!field.is_number_unsigned() || field.get<uint64_t>() > maximum)
                throw std::invalid_argument("Invalid DSpark disk-prefix geometry field");
            return field.get<uint64_t>();
        }

        /** @brief Decode the typed drafter endpoint descriptor; byte extents are derived, not trusted fields. */
        PrefixDrafterEndpointLayout drafterLayoutFromJson(const json &value)
        {
            constexpr auto intMax = static_cast<uint64_t>(std::numeric_limits<int>::max());
            constexpr auto sizeMax = std::numeric_limits<std::size_t>::max();
            if (readDrafterGeometry(value, "version", std::numeric_limits<uint32_t>::max()) !=
                PrefixDrafterEndpointLayout::kWireVersion)
                throw std::invalid_argument("Unknown drafter disk-prefix endpoint format");
            return PrefixDrafterEndpointLayout(deepseek4::DeepSeekV4DrafterContextLayout(
                static_cast<int>(readDrafterGeometry(value, "context_limit", intMax)),
                static_cast<int>(readDrafterGeometry(value, "window", intMax)),
                static_cast<std::size_t>(readDrafterGeometry(value, "stages", sizeMax)),
                static_cast<std::size_t>(readDrafterGeometry(value, "entry_bytes", sizeMax)),
                static_cast<int>(readDrafterGeometry(value, "lag", intMax)),
                static_cast<std::size_t>(readDrafterGeometry(value, "carry_bytes", sizeMax))),
                static_cast<int>(readDrafterGeometry(value, "context_capacity", intMax)),
                static_cast<int>(readDrafterGeometry(value, "frontier", intMax)));
        }

        json layoutToJson(const PrefixPayloadLayout &layout)
        {
            json result{
                {"device_type", static_cast<int>(layout.device.type)},
                {"device_ordinal", layout.device.ordinal},
                {"block_size", layout.block_size},
                {"first_layer_index", layout.first_layer_index},
                {"total_layers", layout.total_layers},
                {"fa_layers", layout.fa_layers},
                {"gdn_layers", layout.gdn_layers},
                {"model_state_layers", layout.model_state_layers},
                {"local_kv_heads", layout.local_kv_heads},
                {"kv_head_start", layout.kv_head_start},
                {"head_dim", layout.head_dim},
                {"k_precision", static_cast<int>(layout.k_precision)},
                {"v_precision", static_cast<int>(layout.v_precision)},
                {"kv_layout", static_cast<int>(layout.kv_layout)},
                {"bytes_per_fa_layer_k", layout.bytes_per_fa_layer_k},
                {"bytes_per_fa_layer_v", layout.bytes_per_fa_layer_v},
                {"hybrid_host_state_bytes", layout.hybrid_host_state_bytes},
                {"hybrid_device_state_bytes", layout.hybrid_device_state_bytes},
                {"hybrid_state_bytes", layout.hybrid_state_bytes},
                {"mtp_origin", static_cast<uint8_t>(layout.mtp_origin)},
                {"mtp_layers", layout.mtp_layers},
                {"mtp_local_kv_heads", layout.mtp_local_kv_heads},
                {"mtp_kv_head_start", layout.mtp_kv_head_start},
                {"mtp_head_dim", layout.mtp_head_dim},
                {"mtp_k_precision", static_cast<int>(layout.mtp_k_precision)},
                {"mtp_v_precision", static_cast<int>(layout.mtp_v_precision)},
                {"mtp_kv_layout", static_cast<int>(layout.mtp_kv_layout)},
                {"bytes_per_mtp_layer_k", layout.bytes_per_mtp_layer_k},
                {"bytes_per_mtp_layer_v", layout.bytes_per_mtp_layer_v},
                {"mtp_kv_bytes", layout.mtp_kv_bytes},
                {"terminal_hidden_bytes", layout.terminal_hidden_bytes},
                {"terminal_logits_bytes", layout.terminal_logits_bytes},
                {"main_auxiliary", auxiliaryLayoutToJson(layout.main_auxiliary)},
                {"mtp_auxiliary", auxiliaryLayoutToJson(layout.mtp_auxiliary)},
                {"includes_hybrid_state", layout.includes_hybrid_state},
                {"includes_mtp_state", layout.includes_mtp_state},
                {"includes_terminal_hidden", layout.includes_terminal_hidden},
                {"includes_terminal_logits", layout.includes_terminal_logits},
            };
            if (const auto &draft = layout.drafter_endpoint)
            {
                const auto &geometry = draft->geometry();
                result["drafter_endpoint"] = {{"version", PrefixDrafterEndpointLayout::kWireVersion},
                    {"context_limit", geometry.contextLimit()}, {"window", geometry.window()},
                    {"stages", geometry.stages()}, {"entry_bytes", geometry.entryBytes()},
                    {"lag", geometry.lag()}, {"carry_bytes", geometry.carryBytes()},
                    {"context_capacity", draft->contextCapacity()}, {"frontier", draft->frontier()}};
            }
            if (layout.device.is_cpu() && layout.gdn_layers > 0 && layout.hybrid_host_state_bytes > 0)
                {
                    if (layout.hybrid_host_encoding != HybridPrefixHostEncoding::CPUFixedEpochPackedV2 ||
                        layout.hybrid_host_state_capacity_bytes == 0 ||
                        layout.hybrid_host_state_bytes > layout.hybrid_host_state_capacity_bytes)
                        throw std::invalid_argument("CPU durable archive rejects local/legacy host images");
                    result["hybrid_host_encoding"] = static_cast<uint32_t>(layout.hybrid_host_encoding);
                    result["hybrid_host_state_capacity_bytes"] = layout.hybrid_host_state_capacity_bytes;
                }
            if (layout.includes_hybrid_state)
            {
                if (layout.hybrid_host_state_bytes > 0)
                    result["hybrid_host_recurrence_layout"] =
                        static_cast<uint8_t>(layout.hybrid_host_recurrence_layout);
                if (layout.hybrid_device_state_bytes > 0)
                    result["hybrid_device_recurrence_layout"] =
                        static_cast<uint8_t>(layout.hybrid_device_recurrence_layout);
            }
            return result;
        }

        /** @brief Parsed layout support, distinct from committed metadata corruption. */
        enum class LayoutDecodeStatus { Supported, UnsupportedCPUHost, Malformed, MalformedCPUHost };

        /**
         * @brief Decode bounded geometry without treating old CPU formats as usable.
         * @param value Original metadata retained verbatim by the journal index.
         * @param layout Destination for common section geometry and known format fields.
         * @param record_version Explicit wire version of this put record.
         * @param key Original logical prefix coordinates for the auxiliary endpoint.
         * @return Supported, opaque CPU generation, or malformed committed metadata.
         */
        LayoutDecodeStatus layoutFromJson(const json &value, PrefixPayloadLayout *layout,
            uint32_t record_version, const PrefixCacheKey &key)
        {
            if (!layout || !value.is_object() || value.contains("drafter_endpoint") != (record_version == kDrafterPutRecordVersion))
                return LayoutDecodeStatus::Malformed;
            bool cpu_host = false;
            bool cpu_generation = false;
            bool supported = true;
            try
            {
                layout->device = DeviceId(
                    static_cast<DeviceType>(value.at("device_type").get<int>()),
                    value.at("device_ordinal").get<int>());
                // Ownership precedes fallible geometry parsing. A committed
                // CPU GDN record with an early malformed/missing field cannot
                // become an incomplete-tail truncation merely because parsing
                // has not reached gdn_layers yet. Known pure-attention CPU
                // records retain their existing classification.
                cpu_generation = layout->device.is_cpu();
                if (cpu_generation && value.contains("gdn_layers") &&
                    value.at("gdn_layers").is_number_integer() && value.at("gdn_layers").get<int64_t>() == 0)
                    cpu_generation = false;
                layout->block_size = value.at("block_size").get<int>();
                layout->first_layer_index = value.at("first_layer_index").get<int>();
                layout->total_layers = value.at("total_layers").get<int>();
                layout->fa_layers = value.at("fa_layers").get<int>();
                layout->gdn_layers = value.at("gdn_layers").get<int>();
                layout->model_state_layers = value.at("model_state_layers").get<int>();
                cpu_generation = layout->device.is_cpu() && layout->gdn_layers > 0;
                layout->local_kv_heads = value.at("local_kv_heads").get<int>();
                layout->kv_head_start = value.at("kv_head_start").get<int>();
                layout->head_dim = value.at("head_dim").get<int>();
                layout->k_precision =
                    static_cast<ActivationPrecision>(value.at("k_precision").get<int>());
                layout->v_precision =
                    static_cast<ActivationPrecision>(value.at("v_precision").get<int>());
                layout->kv_layout =
                    static_cast<TensorLayout>(value.at("kv_layout").get<int>());
                layout->bytes_per_fa_layer_k =
                    value.at("bytes_per_fa_layer_k").get<size_t>();
                layout->bytes_per_fa_layer_v =
                    value.at("bytes_per_fa_layer_v").get<size_t>();
                layout->hybrid_host_state_bytes =
                    value.at("hybrid_host_state_bytes").get<size_t>();
                layout->hybrid_device_state_bytes =
                    value.at("hybrid_device_state_bytes").get<size_t>();
                layout->hybrid_state_bytes =
                    value.at("hybrid_state_bytes").get<size_t>();
                cpu_host = layout->device.is_cpu() && layout->gdn_layers > 0 &&
                    layout->hybrid_host_state_bytes > 0;
                if (cpu_host)
                {
                    supported = false;
                    if (value.contains("hybrid_host_encoding"))
                    {
                        const auto &word = value.at("hybrid_host_encoding");
                        if (!word.is_number_integer() ||
                            (word.is_number_integer() && !word.is_number_unsigned() && word.get<int64_t>() < 0) ||
                            word.get<uint64_t>() > std::numeric_limits<uint32_t>::max())
                            throw std::invalid_argument("Malformed CPU host encoding word");
                        supported = word.get<uint64_t>() ==
                            static_cast<uint32_t>(HybridPrefixHostEncoding::CPUFixedEpochPackedV2);
                    }
                    if (supported)
                    {
                        layout->hybrid_host_encoding = HybridPrefixHostEncoding::CPUFixedEpochPackedV2;
                        const auto &capacity = value.at("hybrid_host_state_capacity_bytes");
                        if (!capacity.is_number_integer() ||
                            (!capacity.is_number_unsigned() && capacity.get<int64_t>() < 0))
                            throw std::invalid_argument("Malformed CPU packed capacity");
                        layout->hybrid_host_state_capacity_bytes = capacity.get<size_t>();
                        if (layout->hybrid_host_state_capacity_bytes == 0 ||
                            layout->hybrid_host_state_bytes > layout->hybrid_host_state_capacity_bytes)
                            throw std::invalid_argument("Invalid CPU packed live/capacity extent");
                    }
                    // Unknown CPU encodings retain only their common bounded
                    // geometry here; the exact opaque JSON stays in RecordIndex's
                    // original committed journal extent, including unknown fields.
                }
                // Pure-attention and omitted state sections preserve their legacy archive identity.
                // A real recurrent payload must authenticate its format before any hydration.
                if (value.at("includes_hybrid_state").get<bool>())
                {
                    const auto read_layout = [&](const char *name)
                    {
                        if (!value.at(name).is_number_integer())
                            throw std::invalid_argument(
                                "GDN recurrence layout must be an integer word");
                        const auto word = value.at(name).get<uint64_t>();
                        if (word > 1)
                            throw std::invalid_argument("Unknown archived GDN recurrence layout");
                        return static_cast<GDNRecurrenceStateLayout>(word);
                    };
                    if (layout->hybrid_host_state_bytes > 0 && (!cpu_host || supported))
                        layout->hybrid_host_recurrence_layout =
                            read_layout("hybrid_host_recurrence_layout");
                    if (layout->hybrid_device_state_bytes > 0)
                        layout->hybrid_device_recurrence_layout =
                            read_layout("hybrid_device_recurrence_layout");
                }
                layout->mtp_origin=static_cast<MTPShiftedCacheOrigin>(value.at("mtp_origin").get<uint8_t>());
                if(!validMTPShiftedCacheOrigin(layout->mtp_origin))throw std::invalid_argument("Unknown archived predictor cache origin");
                layout->mtp_layers = value.at("mtp_layers").get<int>();
                layout->mtp_local_kv_heads =
                    value.at("mtp_local_kv_heads").get<int>();
                layout->mtp_kv_head_start =
                    value.at("mtp_kv_head_start").get<int>();
                layout->mtp_head_dim = value.at("mtp_head_dim").get<int>();
                layout->mtp_k_precision =
                    static_cast<ActivationPrecision>(value.at("mtp_k_precision").get<int>());
                layout->mtp_v_precision =
                    static_cast<ActivationPrecision>(value.at("mtp_v_precision").get<int>());
                layout->mtp_kv_layout =
                    static_cast<TensorLayout>(value.at("mtp_kv_layout").get<int>());
                layout->bytes_per_mtp_layer_k =
                    value.at("bytes_per_mtp_layer_k").get<size_t>();
                layout->bytes_per_mtp_layer_v =
                    value.at("bytes_per_mtp_layer_v").get<size_t>();
                layout->mtp_kv_bytes = value.at("mtp_kv_bytes").get<size_t>();
                layout->terminal_hidden_bytes =
                    value.at("terminal_hidden_bytes").get<size_t>();
                layout->terminal_logits_bytes =
                    value.at("terminal_logits_bytes").get<size_t>();
                layout->main_auxiliary = auxiliaryLayoutFromJson(value.at("main_auxiliary"));
                layout->mtp_auxiliary = auxiliaryLayoutFromJson(value.at("mtp_auxiliary"));
                if (record_version == kDrafterPutRecordVersion)
                    layout->drafter_endpoint = drafterLayoutFromJson(value.at("drafter_endpoint"));
                layout->includes_hybrid_state =
                    value.at("includes_hybrid_state").get<bool>();
                layout->includes_mtp_state =
                    value.at("includes_mtp_state").get<bool>();
                layout->includes_terminal_hidden =
                    value.at("includes_terminal_hidden").get<bool>();
                layout->includes_terminal_logits =
                    value.at("includes_terminal_logits").get<bool>();
                if (!layout->device.is_valid() || layout->block_size <= 0 ||
                    layout->total_layers < 0 || layout->gdn_layers < 0 ||
                    layout->gdn_layers > layout->total_layers || layout->model_state_layers < 0 ||
                    layout->model_state_layers > layout->total_layers ||
                    (cpu_generation && (layout->hybrid_host_state_bytes > std::numeric_limits<size_t>::max() - layout->hybrid_device_state_bytes ||
                     layout->hybrid_state_bytes != layout->hybrid_host_state_bytes + layout->hybrid_device_state_bytes)))
                    throw std::invalid_argument("Malformed prefix section geometry");
                if (!drafterEndpointMatchesKey(*layout, key))
                    throw std::invalid_argument("DSpark disk-prefix endpoint does not match the record frontier");
                const auto common = PrefixPayloadAllocationPlan::archive(*layout);
                if (!common.totalBytes())
                    throw std::invalid_argument("Empty prefix record geometry");
                if (!supported) return LayoutDecodeStatus::UnsupportedCPUHost;
                if (!layout->totalBytes()) throw std::invalid_argument("Invalid supported prefix layout");
                return LayoutDecodeStatus::Supported;
            }
            catch (const std::exception &)
            {
                return cpu_generation ? LayoutDecodeStatus::MalformedCPUHost : LayoutDecodeStatus::Malformed;
            }
        }

        std::array<std::pair<const void *, size_t>, 7> payloadSections(
            const PrefixBlockHandle &handle)
        {
            const auto runtime_bytes =
                handle.model_runtime_state_storage
                    ? handle.model_runtime_state_storage->size()
                    : 0u;
            return {{
                {handle.kv_payload, handle.kvBytes()},
                {handle.hybrid_payload, handle.hybridBytes()},
                {handle.mtp_payload, handle.layout.mtpKVBytes()},
                {handle.terminal_hidden, handle.terminalHiddenBytes()},
                {handle.terminal_logits, handle.terminalLogitsBytes()},
                {handle.model_auxiliary_payload, handle.layout.modelAuxiliaryBytes()},
                {runtime_bytes > 0 ? handle.model_runtime_state_storage->data() : nullptr,
                 runtime_bytes},
            }};
        }

        bool fullLayoutMatch(
            const PrefixPayloadLayout &lhs,
            const PrefixPayloadLayout &rhs)
        {
            return lhs.compatiblePayloadShape(rhs) &&
                   lhs.main_auxiliary == rhs.main_auxiliary && lhs.mtp_auxiliary == rhs.mtp_auxiliary &&
                   lhs.drafter_endpoint == rhs.drafter_endpoint && lhs.includes_hybrid_state == rhs.includes_hybrid_state &&
                   lhs.includes_terminal_hidden == rhs.includes_terminal_hidden &&
                   lhs.includes_terminal_logits == rhs.includes_terminal_logits &&
                   lhs.totalBytes() == rhs.totalBytes();
        }

        /**
         * @brief Match a lookup schema while retaining the record's exact CPU live extent.
         * @param record Stored layout with authenticated exact section lengths.
         * @param runtime Stable runtime capacity schema.
         * @return True only when all non-live geometry and section flags match.
         */
        bool lookupLayoutMatch(const PrefixPayloadLayout &record, PrefixPayloadLayout runtime)
        {
            if (record.hybrid_host_encoding == HybridPrefixHostEncoding::CPUFixedEpochPackedV2 &&
                record.compatiblePayloadShape(runtime))
            {
                runtime.hybrid_host_state_bytes = record.hybrid_host_state_bytes;
                runtime.hybrid_state_bytes = record.hybrid_state_bytes;
            }
            return fullLayoutMatch(record, runtime);
        }

        bool runtimeLayoutMatch(
            const PrefixPayloadLayout &record,
            const PrefixPayloadLayout &runtime)
        {
            /*
             * Non-terminal blocks deliberately omit hybrid and terminal
             * payloads, but retain the same byte geometry in their layout.
             * compatiblePayloadShape() captures that relationship while still
             * requiring every KV/MTP geometry and precision field to match.
             */
            return record.compatiblePayloadShape(runtime);
        }

        std::string errnoMessage(const std::string &operation)
        {
            return operation + ": " + std::strerror(errno);
        }

        /**
         * @brief Serialize a payload-free touch without mutating any live index.
         * @param sequence Authoritative recency already assigned by the archive.
         * @param record_bytes Receives the exact appended native write extent.
         *
         * Compaction preserves recency with these records rather than calling a
         * live-index mutator on an unpublished destination. This also makes a
         * cancelled or failed rewrite incapable of corrupting live offsets.
         */
        bool appendTouchRecord(
            int fd,
            const PrefixCacheKey &key,
            uint64_t sequence,
            uint64_t *record_bytes,
            std::string *error)
        {
            const json metadata_json = {
                {"type", "touch"}, {"key", keyToJson(key)},
                {"sections", json::array()},
            };
            const std::string metadata = metadata_json.dump();
            const uint64_t checksum = metadataChecksum(metadata);
            *record_bytes = kRecordPreambleBytes + metadata.size() + kRecordFooterBytes;
            std::array<uint8_t, kRecordPreambleBytes> preamble{};
            std::memcpy(preamble.data(), kRecordMagic.data(), kRecordMagic.size());
            storeU32(preamble.data() + 8, kRecordVersion);
            storeU32(preamble.data() + 12, kTouchRecord);
            storeU64(preamble.data() + 16, *record_bytes);
            storeU64(preamble.data() + 24, metadata.size());
            storeU64(preamble.data() + 40, sequence);
            storeU64(preamble.data() + 48, checksum);
            std::array<uint8_t, kRecordFooterBytes> footer{};
            std::memcpy(footer.data(), kCommitMagic.data(), kCommitMagic.size());
            storeU64(footer.data() + 8, recordCommitChecksum(
                kTouchRecord, sequence, checksum, metadata_json["sections"]));
            if (::lseek(fd, 0, SEEK_END) < 0 ||
                !writeAll(fd, preamble.data(), preamble.size()) ||
                !writeAll(fd, metadata.data(), metadata.size()) ||
                !writeAll(fd, footer.data(), footer.size()))
            {
                if (error)
                    *error = errnoMessage("failed to append archive LRU touch");
                return false;
            }
            return true;
        }

        /** @brief Unpublished replacement is unlinked on cancellation or error. */
        class TemporaryArchive final
        {
        public:
            /** @brief Own one exact worker pathname, never an archive directory. */
            explicit TemporaryArchive(std::filesystem::path path)
                : path_(std::move(path)) {}
            TemporaryArchive(const TemporaryArchive &) = delete;
            TemporaryArchive &operator=(const TemporaryArchive &) = delete;
            /** @brief Rename consumes this name; unlink then harmlessly sees ENOENT. */
            ~TemporaryArchive() { (void)::unlink(path_.c_str()); }
            /** @return The one unpublished output pathname. */
            const std::filesystem::path &path() const noexcept { return path_; }
        private:
            std::filesystem::path path_;
        };
    } // namespace

    /**
     * @brief Immutable native inode lifetime for an index or selected payload.
     *
     * A metadata index pins the inode addressed by its cached offsets; a
     * hydration cohort pins the exact payload selected before a peer retires it.
     * Each instance owns one descriptor, independent of the number of borrowers.
     */
    class PrefixArchiveReadInode final
    {
    public:
        /** @brief Adopt the authenticated descriptor exactly once. */
        PrefixArchiveReadInode(int descriptor, uint64_t device, uint64_t inode)
            : descriptor(descriptor), device(device), inode(inode) {}
        /** @brief Close after the final metadata/read ticket retires. */
        ~PrefixArchiveReadInode() { if (descriptor >= 0) (void)::close(descriptor); }
        PrefixArchiveReadInode(const PrefixArchiveReadInode &) = delete;
        PrefixArchiveReadInode &operator=(const PrefixArchiveReadInode &) = delete;
        const int descriptor;
        const uint64_t device;
        const uint64_t inode;
    };

    DiskPrefixStorageBackend::HydrationTicket::~HydrationTicket()
    {
        release();
    }

    DiskPrefixStorageBackend::HydrationTicket::HydrationTicket(
        HydrationTicket &&other) noexcept
        : backend_(std::move(other.backend_)),
          handle_(std::move(other.handle_)),
          inode_(std::move(other.inode_)),
          sections_(other.sections_),
          phase_(std::exchange(other.phase_, Phase::Consumed)),
          read_set_(other.read_set_),
          hydrated_payload_bytes_(std::exchange(other.hydrated_payload_bytes_, 0u))
    {
    }

    DiskPrefixStorageBackend::HydrationTicket &
    DiskPrefixStorageBackend::HydrationTicket::operator=(
        HydrationTicket &&other) noexcept
    {
        if (this == &other)
            return *this;
        release();
        backend_ = std::move(other.backend_);
        handle_ = std::move(other.handle_);
        inode_ = std::move(other.inode_);
        sections_ = other.sections_;
        phase_ = std::exchange(other.phase_, Phase::Consumed);
        read_set_ = other.read_set_;
        hydrated_payload_bytes_ = std::exchange(other.hydrated_payload_bytes_, 0u);
        return *this;
    }

    DiskPrefixStorageBackend::HydrationTicket::HydrationTicket(
        std::shared_ptr<DiskPrefixStorageBackend> backend,
        PrefixBlockHandle handle,
        std::shared_ptr<PrefixArchiveReadInode> inode,
        std::array<SectionSnapshot, 7> sections)
        : backend_(std::move(backend)),
          handle_(std::move(handle)),
          inode_(std::move(inode)),
          sections_(std::move(sections))
    {
    }

    bool DiskPrefixStorageBackend::HydrationTicket::valid() const noexcept
    {
        return backend_ && inode_ && handle_.valid() && phase_ != Phase::Consumed;
    }

    size_t DiskPrefixStorageBackend::HydrationTicket::totalBytes() const noexcept
    {
        return handle_.total_bytes;
    }

    const PrefixBlockHandle &
    DiskPrefixStorageBackend::HydrationTicket::diskHandle() const noexcept
    {
        return handle_;
    }

    void DiskPrefixStorageBackend::HydrationTicket::release() noexcept
    {
        inode_.reset();
        backend_.reset();
        phase_ = Phase::Consumed;
    }

    DiskPrefixStorageBackend::DiskPrefixStorageBackend(
        std::filesystem::path archive_path,
        size_t budget_bytes,
        std::string model_artifact_identity)
        : DiskPrefixStorageBackend(
              std::move(archive_path),
              budget_bytes,
              std::move(model_artifact_identity),
              nullptr)
    {
    }

    DiskPrefixStorageBackend::DiskPrefixStorageBackend(
        std::filesystem::path archive_path,
        size_t budget_bytes,
        std::string model_artifact_identity,
        std::shared_ptr<PhysicalMemoryAuthority> memory_authority)
        : archive_path_(std::move(archive_path)),
          lock_path_(archive_path_.string() + ".lock"),
          payload_directory_(archive_path_.string() + ".blocks"),
          budget_bytes_(budget_bytes),
          model_artifact_identity_(std::move(model_artifact_identity)),
          memory_authority_(std::move(memory_authority))
    {
        /*
         * Claim before allocating.  Direct construction deliberately has no
         * live production topology and remains available only to focused unit
         * tests; openShared() hard-requires and retains the canonical ledger.
         */
        if (memory_authority_)
        {
            archive_scratch_memory_lease_ =
                memory_authority_->claimNewAllocation(
                    DeviceId::cpu(),
                    PhysicalMemoryOwner::PrefixArchiveStaging,
                    PrefixArchiveIOGeometry::scratchBytes());
        }
        archive_scratch_.resize(PrefixArchiveIOGeometry::scratchBytes());

        std::string error;
        ready_ = initialize(&error);
        initialization_error_ = std::move(error);
        if (ready_)
        {
            {
                // Metadata maintenance is independent of the compute owner.
                // Restore the creator before the next service is constructed.
                const ScopedOpenMPPartitionAffinity maintenance_affinity;
                compaction_worker_ = std::jthread(
                    [this](std::stop_token stop) { maintainArchive(stop); });
            }
            persistence_ = std::make_unique<PrefixArchivePersistence>(*this);
        }
    }

    DiskPrefixStorageBackend::~DiskPrefixStorageBackend()
    {
        // Durable puts may request compaction. Finish their FIFO before closing
        // the maintenance worker or releasing its singly admitted I/O scratch.
        persistence_.reset();
        compaction_worker_.request_stop();
        compaction_changed_.notify_all();
        if (compaction_worker_.joinable())
            compaction_worker_.join();
    }

    PrefixArchivePersistenceTicket DiskPrefixStorageBackend::scheduleWrite(PrefixBlockHandle handle)
    {
        if (!persistence_)
            throw std::runtime_error(initialization_error_);
        return persistence_->write(std::move(handle));
    }

    PrefixArchivePersistenceTicket DiskPrefixStorageBackend::scheduleRetirement(const PrefixCacheKey &key)
    {
        if (!persistence_)
            throw std::runtime_error(initialization_error_);
        return persistence_->retire(key);
    }

    bool DiskPrefixStorageBackend::waitForPersistence(std::string *error)
    {
        if (!persistence_)
        {
            if (error)
                *error = initialization_error_;
            return false;
        }
        return persistence_->waitUntilIdle(error);
    }

    std::shared_ptr<DiskPrefixStorageBackend> DiskPrefixStorageBackend::openShared(
        const std::filesystem::path &archive_path,
        size_t budget_bytes,
        const std::string &model_artifact_identity,
        std::shared_ptr<PhysicalMemoryAuthority> memory_authority,
        std::string *error)
    {
        static std::mutex registry_mutex;
        static std::unordered_map<std::string, std::weak_ptr<DiskPrefixStorageBackend>> registry;

        std::error_code path_error;
        const auto absolute = std::filesystem::absolute(archive_path, path_error);
        const std::string key =
            (path_error ? archive_path.lexically_normal() : absolute.lexically_normal()).string();

        std::lock_guard<std::mutex> lock(registry_mutex);
        if (!memory_authority ||
            !memory_authority->contains(DeviceId::cpu()))
        {
            if (error)
                *error = "shared prefix archive requires the rank-local CPU memory authority";
            return nullptr;
        }
        if (auto existing = registry[key].lock())
        {
            if (existing->budgetBytes() != budget_bytes)
            {
                if (error)
                    *error = "archive already opened with a different disk budget";
                return nullptr;
            }
            if (existing->memory_authority_.get() != memory_authority.get())
            {
                if (error)
                    *error = "archive already belongs to a different physical-memory authority";
                return nullptr;
            }
            return existing;
        }

        std::shared_ptr<DiskPrefixStorageBackend> backend;
        try
        {
            backend.reset(new DiskPrefixStorageBackend(
                archive_path,
                budget_bytes,
                model_artifact_identity,
                std::move(memory_authority)));
        }
        catch (const std::exception &exception)
        {
            if (error)
                *error = exception.what();
            return nullptr;
        }
        if (!backend->ready())
        {
            if (error)
                *error = backend->initializationError();
            return nullptr;
        }
        registry[key] = backend;
        return backend;
    }

    bool DiskPrefixStorageBackend::canStore(size_t bytes) const
    {
        return bytes > 0 && (budget_bytes_ == 0 || bytes <= budget_bytes_);
    }

    PrefixBlockHandle DiskPrefixStorageBackend::allocate(
        const PrefixCacheKey &key,
        const PrefixPayloadLayout &layout)
    {
        PrefixBlockHandle handle;
        handle.key = key;
        handle.tier = PrefixStorageTier::Disk;
        handle.layout = layout;
        handle.total_bytes = layout.totalBytes();
        return canStore(handle.total_bytes) ? handle : PrefixBlockHandle{};
    }

    bool DiskPrefixStorageBackend::ready() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return ready_;
    }

    std::string DiskPrefixStorageBackend::initializationError() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return initialization_error_;
    }

    size_t DiskPrefixStorageBackend::usedBytes() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return static_cast<size_t>(active_bytes_);
    }

    bool DiskPrefixStorageBackend::initialize(std::string *error)
    {
        if (!isLowerHexDigest(model_artifact_identity_))
        {
            if (error)
                *error = "model artifact identity must be 64 lowercase hexadecimal characters";
            return false;
        }
        if (archive_path_.filename() !=
            model_artifact_identity_ + ".kvcache")
        {
            if (error)
                *error = "prefix archive filename must be <model-artifact-identity>.kvcache";
            return false;
        }

        std::error_code filesystem_error;
        std::filesystem::create_directories(
            archive_path_.parent_path(),
            filesystem_error);
        if (filesystem_error)
        {
            if (error)
                *error = filesystem_error.message();
            return false;
        }
        std::filesystem::permissions(
            archive_path_.parent_path(),
            std::filesystem::perms::owner_all,
            std::filesystem::perm_options::replace,
            filesystem_error);
        if (filesystem_error)
        {
            if (error)
                *error = filesystem_error.message();
            return false;
        }

        AdvisoryLock lock(lock_path_);
        if (!lock.locked())
        {
            if (error)
                *error = errnoMessage("failed to lock prefix archive");
            return false;
        }

        // The lock inode is stable across journal compaction and pathname
        // aliases. A small opaque identity lets shutdown planning distinguish
        // independent disks on different hosts while recognizing a shared
        // filesystem. Existing empty lock files receive metadata once; no
        // archive payload or model bytes participate in this identity.
        FileDescriptor identity_file(::open(lock_path_.c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW));
        if (!identity_file)
        {
            if (error) *error = errnoMessage("failed to open prefix archive identity");
            return false;
        }
        std::array<uint8_t, 16> identity_bytes{};
        if (fileSize(identity_file.get()) == 0)
        {
            const auto identity = PrefixPayloadIdentity::fresh();
            storeU64(identity_bytes.data(), identity.high);
            storeU64(identity_bytes.data() + 8, identity.low);
            if (!writeAll(identity_file.get(), identity_bytes.data(), identity_bytes.size()) ||
                ::fsync(identity_file.get()) != 0)
            {
                if (error) *error = errnoMessage("failed to publish prefix archive identity");
                return false;
            }
        }
        else if (fileSize(identity_file.get()) != identity_bytes.size() ||
                 !preadAll(identity_file.get(), identity_bytes.data(), identity_bytes.size(), 0))
        {
            if (error) *error = "invalid prefix archive lock identity metadata";
            return false;
        }
        archive_identity_ = {loadU64(identity_bytes.data()), loadU64(identity_bytes.data() + 8)};
        if (!archive_identity_.valid())
        {
            if (error) *error = "empty prefix archive identity";
            return false;
        }

        FileDescriptor archive(::open(
            archive_path_.c_str(),
            O_RDWR | O_CREAT | O_CLOEXEC,
            0600));
        if (!archive)
        {
            if (error)
                *error = errnoMessage("failed to open prefix archive");
            return false;
        }
        (void)::fchmod(archive.get(), 0600);

        if (fileSize(archive.get()) == 0)
        {
            std::array<uint8_t, kArchiveHeaderBytes> header{};
            std::memcpy(header.data(), kArchiveMagic.data(), kArchiveMagic.size());
            storeU32(header.data() + 8, kArchiveVersion);
            storeU32(header.data() + 12, static_cast<uint32_t>(kArchiveHeaderBytes));
            std::memcpy(
                header.data() + 16,
                model_artifact_identity_.data(),
                model_artifact_identity_.size());
            if (!writeAll(archive.get(), header.data(), header.size()) ||
                ::fsync(archive.get()) != 0)
            {
                if (error)
                    *error = errnoMessage("failed to initialize prefix archive");
                return false;
            }
        }

        if (!refreshIndexLocked(archive.get(), error))
            return false;
        std::filesystem::create_directory(payload_directory_, filesystem_error);
        if (filesystem_error || std::filesystem::is_symlink(payload_directory_))
        {
            if (error) *error = "failed to create prefix payload directory: " + filesystem_error.message();
            return false;
        }
        std::filesystem::permissions(payload_directory_, std::filesystem::perms::owner_all,
            std::filesystem::perm_options::replace, filesystem_error);
        if (filesystem_error)
        {
            if (error) *error = filesystem_error.message();
            return false;
        }
        // Recovery may have discarded an incomplete journal tail. Commit that
        // frontier before orphan reclamation so a later crash cannot resurrect
        // a journal reference to a file which recovery already unlinked.
        FileDescriptor parent(::open(archive_path_.parent_path().c_str(),
            O_RDONLY | O_DIRECTORY | O_CLOEXEC));
        if (::fsync(archive.get()) != 0 || !parent || ::fsync(parent.get()) != 0)
        {
            if (error) *error = errnoMessage("failed to commit prefix archive recovery");
            return false;
        }
        return recoverPayloadFilesLocked(error);
    }

    std::filesystem::path DiskPrefixStorageBackend::payloadPath(
        const PrefixPayloadIdentity &identity) const
    {
        std::ostringstream name;
        name << std::hex << std::setfill('0') << std::setw(16) << identity.high
             << std::setw(16) << identity.low << ".kvblock";
        return payload_directory_ / name.str();
    }

    bool DiskPrefixStorageBackend::failMutationLocked(std::string message, std::string *error)
    {
        ready_ = false;
        initialization_error_ = std::move(message);
        if (error) *error = initialization_error_;
        return false;
    }

    bool DiskPrefixStorageBackend::syncPayloadDirectory(std::string *error) const
    {
        FileDescriptor directory(::open(payload_directory_.c_str(),
            O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW));
        if (!directory || ::fsync(directory.get()) != 0)
        {
            if (error) *error = errnoMessage("failed to persist prefix payload directory");
            return false;
        }
        return true;
    }

    bool DiskPrefixStorageBackend::retirePayloadsLocked(
        std::span<const PrefixPayloadIdentity> identities, std::string *error)
    {
        for (const auto &identity : identities)
        {
            if (::unlink(payloadPath(identity).c_str()) != 0)
            {
                initialization_error_ = errnoMessage("failed to retire committed prefix payload");
                ready_ = false;
                if (error) *error = initialization_error_;
                return false;
            }
        }
        if (identities.empty()) return true;
        if (!syncPayloadDirectory(error))
        {
            ready_ = false;
            initialization_error_ = error ? *error : "failed to persist prefix payload retirement";
            return false;
        }
        return true;
    }

    bool DiskPrefixStorageBackend::recoverPayloadFilesLocked(std::string *error)
    {
        std::unordered_set<std::string> live;
        for (auto &[key, record] : records_)
        {
            (void)key;
            if (!openPayloadLocked(record, error)) return false;
            live.insert(payloadPath(record.storage_identity).filename().string());
        }
        for (const auto &entry : std::filesystem::directory_iterator(payload_directory_))
        {
            const auto name = entry.path().filename().string();
            if (name.size() != 40u || name.substr(32u) != ".kvblock" ||
                !std::all_of(name.begin(), name.begin() + 32u,
                    [](char ch) { return (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'); }) ||
                !std::filesystem::is_regular_file(entry.symlink_status()))
            {
                if (error) *error = "unexpected entry in prefix payload directory: " + name;
                return false;
            }
            // The archive lock excludes writers while this small metadata
            // inventory is inspected. A file absent from the committed index
            // is an interrupted put or an eviction whose unlink was interrupted.
            if (!live.contains(name) && ::unlink(entry.path().c_str()) != 0)
            {
                if (error) *error = errnoMessage("failed to reclaim orphan prefix payload");
                return false;
            }
        }
        return syncPayloadDirectory(error);
    }

    std::shared_ptr<PrefixArchiveReadInode> DiskPrefixStorageBackend::openPayloadLocked(
        RecordIndex &record, std::string *error)
    {
        auto retained = record.lookup_inode.lock();
        if (retained) return retained;
        FileDescriptor payload(::open(payloadPath(record.storage_identity).c_str(),
            O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
        struct stat state{};
        if (!payload || ::fstat(payload.get(), &state) != 0 ||
            !S_ISREG(state.st_mode) || state.st_size < 0 ||
            static_cast<uint64_t>(state.st_size) != record.handle.total_bytes)
        {
            if (error) *error = "prefix payload file is absent or has an invalid committed extent";
            return nullptr;
        }
        retained = std::make_shared<PrefixArchiveReadInode>(
            payload.release(), static_cast<uint64_t>(state.st_dev), static_cast<uint64_t>(state.st_ino));
        record.lookup_inode = retained;
        return retained;
    }

    bool DiskPrefixStorageBackend::refreshIndexLocked(
        int archive_fd,
        std::string *error)
    {
        struct stat state
        {
        };
        if (::fstat(archive_fd, &state) != 0)
        {
            if (error)
                *error = errnoMessage("failed to stat prefix archive");
            return false;
        }
        const uint64_t bytes = static_cast<uint64_t>(state.st_size);
        if (bytes < kArchiveHeaderBytes)
        {
            if (error)
                *error = "prefix archive header is truncated";
            return false;
        }

        std::array<uint8_t, kArchiveHeaderBytes> header{};
        if (!preadAll(archive_fd, header.data(), header.size(), 0) ||
            !std::equal(kArchiveMagic.begin(), kArchiveMagic.end(), header.begin()) ||
            loadU32(header.data() + 12) != kArchiveHeaderBytes ||
            std::string(
                reinterpret_cast<const char *>(header.data() + 16),
                model_artifact_identity_.size()) !=
                model_artifact_identity_)
        {
            if (error)
                *error = "prefix archive header or model artifact identity mismatch";
            return false;
        }
        if (loadU32(header.data() + 8) != kArchiveVersion)
        {
            if (error) *error = "unsupported prefix archive header format version " +
                std::to_string(loadU32(header.data() + 8)) + "; expected " +
                std::to_string(kArchiveVersion) + "; use a fresh cache directory";
            return false;
        }

        const bool archive_replaced = archive_index_inode_ &&
            (archive_index_inode_->device != static_cast<uint64_t>(state.st_dev) ||
             archive_index_inode_->inode != static_cast<uint64_t>(state.st_ino));
        auto index_inode = archive_index_inode_;
        if (!index_inode || archive_replaced)
        {
            // Hold the actual generation while its index/offsets are cached.
            // Closing every foreground fd allowed a peer's later replacement
            // to recycle this inode number and masquerade as the old journal.
            FileDescriptor retained(::fcntl(archive_fd, F_DUPFD_CLOEXEC, 0));
            if (!retained)
            {
                if (error) *error = errnoMessage("failed to retain indexed prefix journal inode");
                return false;
            }
            index_inode = std::make_shared<PrefixArchiveReadInode>(retained.get(),
                static_cast<uint64_t>(state.st_dev), static_cast<uint64_t>(state.st_ino));
            (void)retained.release(); // Transfer only after allocation succeeds.
        }
        if (archive_replaced || scan_offset_ < kArchiveHeaderBytes || scan_offset_ > bytes)
        {
            records_.clear();
            active_bytes_ = 0;
            active_record_bytes_ = 0;
            next_sequence_ = 1;
            scan_offset_ = kArchiveHeaderBytes;
        }
        archive_index_inode_ = std::move(index_inode);

        uint64_t valid_end = scan_offset_;
        if (!scanRecordsLocked(
                archive_fd,
                scan_offset_,
                bytes,
                &valid_end,
                error))
        {
            return false;
        }

        /*
         * A missing footer identifies an interrupted final append. It is safe
         * to truncate only that uncommitted tail while retaining every earlier
         * committed record.
         */
        if (valid_end < bytes && ::ftruncate(archive_fd, static_cast<off_t>(valid_end)) != 0)
        {
            if (error)
                *error = errnoMessage("failed to discard incomplete archive tail");
            return false;
        }
        scan_offset_ = valid_end;
        telemetry_->publishUsage(active_bytes_, records_.size());
        return true;
    }

    bool DiskPrefixStorageBackend::scanRecordsLocked(
        int archive_fd,
        uint64_t start_offset,
        uint64_t file_bytes,
        uint64_t *valid_end,
        std::string *error)
    {
        uint64_t cursor = start_offset;
        while (cursor + kRecordPreambleBytes <= file_bytes)
        {
            std::array<uint8_t, kRecordPreambleBytes> preamble{};
            if (!preadAll(archive_fd, preamble.data(), preamble.size(), cursor))
            {
                if (error) *error = "failed or short native read of stat-bounded prefix record preamble at " + std::to_string(cursor);
                return false;
            }
            if (!std::equal(kRecordMagic.begin(), kRecordMagic.end(), preamble.begin()))
                break;

            const uint32_t version = loadU32(preamble.data() + 8);
            const uint32_t type = loadU32(preamble.data() + 12);
            const uint64_t record_bytes = loadU64(preamble.data() + 16);
            const uint64_t metadata_bytes = loadU64(preamble.data() + 24);
            const uint64_t payload_bytes = loadU64(preamble.data() + 32);
            const uint64_t sequence = loadU64(preamble.data() + 40);
            const uint64_t metadata_checksum = loadU64(preamble.data() + 48);

            if ((version != kRecordVersion && !(version == kDrafterPutRecordVersion && type == kPutRecord)) ||
                (type != kPutRecord &&
                 type != kDeleteRecord &&
                 type != kTouchRecord) ||
                payload_bytes != 0 || metadata_bytes == 0 ||
                metadata_bytes > kMaximumMetadataBytes ||
                record_bytes > kMaximumRecordBytes ||
                record_bytes != kRecordPreambleBytes + metadata_bytes +
                                    payload_bytes + kRecordFooterBytes ||
                cursor > std::numeric_limits<uint64_t>::max() - record_bytes ||
                cursor + record_bytes > file_bytes)
            {
                break;
            }

            std::string metadata(metadata_bytes, '\0');
            if (!preadAll(
                    archive_fd,
                    metadata.data(),
                    metadata.size(),
                    cursor + kRecordPreambleBytes))
            {
                if (error) *error = "failed or short native read of stat-bounded prefix record metadata at " + std::to_string(cursor + kRecordPreambleBytes);
                return false;
            }
            if (metadataChecksum(metadata) != metadata_checksum)
                break;

            json parsed = json::parse(metadata, nullptr, false);
            if (parsed.is_discarded())
                break;
            PrefixCacheKey key;
            if (!keyFromJson(parsed.value("key", json::object()), &key))
                break;

            std::array<uint8_t, kRecordFooterBytes> footer{};
            const uint64_t footer_offset = cursor + record_bytes - kRecordFooterBytes;
            if (!preadAll(archive_fd, footer.data(), footer.size(), footer_offset))
            {
                if (error) *error = "failed or short native read of stat-bounded prefix record footer at " + std::to_string(footer_offset);
                return false;
            }
            if (!std::equal(kCommitMagic.begin(), kCommitMagic.end(), footer.begin()) ||
                loadU64(footer.data() + 8) != recordCommitChecksum(
                    type,
                    sequence,
                    metadata_checksum,
                    parsed.value("sections", json::array())))
            {
                break;
            }

            if (type == kDeleteRecord)
            {
                applyDeleteRecord(key);
            }
            else if (type == kTouchRecord)
            {
                if (payload_bytes != 0 ||
                    !applyTouchRecord(key, sequence))
                {
                    if (error) *error = "Invalid committed prefix touch target; archive preserved";
                    return false;
                }
            }
            else
            {
                PrefixPayloadLayout layout;
                const json sections = parsed.value("sections", json::array());
                const auto decoded = layoutFromJson(parsed.value("layout", json::object()), &layout, version, key);
                if (decoded == LayoutDecodeStatus::MalformedCPUHost)
                {
                    if (error) *error = "Malformed committed CPU prefix layout; archive preserved";
                    return false;
                }
                if (decoded == LayoutDecodeStatus::Malformed || !sections.is_array() ||
                    sections.size() != kSectionNames.size())
                {
                    if (error) *error = "Malformed committed prefix layout or sections; archive preserved";
                    return false;
                }

                RecordIndex record;
                record.layout_support = decoded == LayoutDecodeStatus::UnsupportedCPUHost
                    ? RecordLayoutSupport::UnsupportedCPUHost : RecordLayoutSupport::Supported;
                record.handle.key = key;
                record.handle.tier = PrefixStorageTier::Disk;
                record.handle.layout = layout;
                const auto identity = parsed.value("payload_identity", json::array());
                if (!identity.is_array() || identity.size() != 2u ||
                    !identity[0].is_number_unsigned() || !identity[1].is_number_unsigned())
                {
                    if (error) *error = "Malformed committed prefix payload identity; archive preserved";
                    return false;
                }
                record.handle.payload_identity = {identity[0].get<uint64_t>(), identity[1].get<uint64_t>()};
                if (!record.handle.payload_identity.valid())
                {
                    if (error) *error = "Invalid committed prefix payload identity; archive preserved";
                    return false;
                }
                const auto storage = parsed.value("storage_identity", json::array());
                if (!storage.is_array() || storage.size() != 2u ||
                    !storage[0].is_number_unsigned() || !storage[1].is_number_unsigned())
                {
                    if (error) *error = "Malformed committed prefix storage identity; archive preserved";
                    return false;
                }
                record.storage_identity = {storage[0].get<uint64_t>(), storage[1].get<uint64_t>()};
                if (!record.storage_identity.valid())
                {
                    if (error) *error = "Invalid committed prefix storage identity; archive preserved";
                    return false;
                }
                record.handle.has_hybrid_state =
                    parsed.value("has_hybrid_state", false);
                record.handle.has_terminal_hidden =
                    parsed.value("has_terminal_hidden", false);
                record.handle.has_terminal_logits =
                    parsed.value("has_terminal_logits", false);
                record.handle.has_model_runtime_state =
                    parsed.value("has_model_runtime_state", false);
                record.record_offset = cursor;
                record.record_bytes = record_bytes;
                record.sequence = sequence;

                const uint64_t stored_payload_bytes = parsed.value("total_bytes", uint64_t{0});
                uint64_t section_offset = 0;
                uint64_t section_total = 0;
                bool sections_valid = true;
                for (size_t index = 0; index < sections.size(); ++index)
                {
                    if (sections[index].value("name", std::string{}) !=
                        kSectionNames[index])
                    {
                        sections_valid = false;
                        break;
                    }
                    const uint64_t section_bytes =
                        sections[index].value("bytes", uint64_t{0});
                    if (section_total > stored_payload_bytes || section_bytes > stored_payload_bytes - section_total)
                    {
                        sections_valid = false;
                        break;
                    }
                    record.sections[index] = {
                        section_offset,
                        section_bytes,
                    };
                    section_offset += section_bytes;
                    section_total += section_bytes;
                }
                if (!sections_valid ||
                    (layout.drafter_endpoint && record.sections[5].bytes != layout.modelAuxiliaryBytes()) ||
                    section_total != stored_payload_bytes ||
                    section_total != parsed.value("total_bytes", uint64_t{0}) ||
                    section_total < (decoded == LayoutDecodeStatus::UnsupportedCPUHost
                        ? PrefixPayloadAllocationPlan::archive(layout).totalBytes() : layout.totalBytes()))
                {
                    if (layout.device.is_cpu() && layout.gdn_layers > 0)
                    {
                        if (error) *error = "Malformed committed CPU prefix sections; archive preserved";
                        return false;
                    }
                    if (error) *error = "Malformed committed prefix section extents; archive preserved";
                    return false;
                }
                // Geometry authenticates section extents without examining
                // their contents. Malformed metadata cannot invent padding or
                // move bytes between KV, recurrent and terminal sections.
                try
                {
                    const auto expected = PrefixPayloadAllocationPlan::archive(
                        layout, record.sections[6].bytes);
                    for (size_t index = 0; index < kSectionCount; ++index)
                        if (record.sections[index].bytes != expected.sections()[index])
                            sections_valid = false;
                    if (record.handle.has_model_runtime_state != (record.sections[6].bytes != 0u))
                        sections_valid = false;
                }
                catch (const std::exception &)
                {
                    sections_valid = false;
                }
                if (!sections_valid)
                {
                    if (layout.device.is_cpu() && layout.gdn_layers > 0)
                    {
                        if (error) *error = "Malformed committed CPU prefix sections; archive preserved";
                        return false;
                    }
                    if (error) *error = "Malformed committed prefix section geometry; archive preserved";
                    return false;
                }
                record.handle.total_bytes = static_cast<size_t>(section_total);
                applyPutRecord(std::move(record));
            }

            next_sequence_ = std::max(next_sequence_, sequence + 1);
            cursor += record_bytes;
        }

        if (valid_end)
            *valid_end = cursor;
        if (cursor < file_bytes && error)
            *error = "discarded an incomplete or malformed archive tail";
        return true;
    }

    void DiskPrefixStorageBackend::applyPutRecord(RecordIndex record)
    {
        auto existing = records_.find(record.handle.key);
        if (existing != records_.end())
        {
            active_record_bytes_ -= existing->second.record_bytes;
            active_bytes_ -= std::min<uint64_t>(
                active_bytes_,
                existing->second.handle.total_bytes);
        }
        active_bytes_ += record.handle.total_bytes;
        active_record_bytes_ += record.record_bytes;
        records_[record.handle.key] = std::move(record);
    }

    void DiskPrefixStorageBackend::applyDeleteRecord(const PrefixCacheKey &key)
    {
        auto existing = records_.find(key);
        if (existing == records_.end())
            return;
        active_bytes_ -= std::min<uint64_t>(
            active_bytes_,
            existing->second.handle.total_bytes);
        active_record_bytes_ -= existing->second.record_bytes;
        records_.erase(existing);
    }

    bool DiskPrefixStorageBackend::applyTouchRecord(
        const PrefixCacheKey &key,
        uint64_t sequence)
    {
        auto existing = records_.find(key);
        if (existing == records_.end())
            return false;
        existing->second.sequence = sequence;
        return true;
    }

    bool DiskPrefixStorageBackend::appendDeleteLocked(
        int archive_fd,
        const PrefixCacheKey &key,
        std::string *error)
    {
        const uint64_t sequence = next_sequence_++;
        const json metadata_json = {
            {"type", "delete"},
            {"key", keyToJson(key)},
            {"sections", json::array()},
        };
        const std::string metadata = metadata_json.dump();
        const uint64_t metadata_checksum =
            metadataChecksum(metadata);
        const uint64_t record_bytes =
            kRecordPreambleBytes + metadata.size() + kRecordFooterBytes;

        std::array<uint8_t, kRecordPreambleBytes> preamble{};
        std::memcpy(preamble.data(), kRecordMagic.data(), kRecordMagic.size());
        storeU32(preamble.data() + 8, kRecordVersion);
        storeU32(preamble.data() + 12, kDeleteRecord);
        storeU64(preamble.data() + 16, record_bytes);
        storeU64(preamble.data() + 24, metadata.size());
        storeU64(preamble.data() + 32, 0);
        storeU64(preamble.data() + 40, sequence);
        storeU64(preamble.data() + 48, metadata_checksum);

        std::array<uint8_t, kRecordFooterBytes> footer{};
        std::memcpy(footer.data(), kCommitMagic.data(), kCommitMagic.size());
        storeU64(
            footer.data() + 8,
            recordCommitChecksum(
                kDeleteRecord,
                sequence,
                metadata_checksum,
                metadata_json["sections"]));

        if (::lseek(archive_fd, 0, SEEK_END) < 0 ||
            !writeAll(archive_fd, preamble.data(), preamble.size()) ||
            !writeAll(archive_fd, metadata.data(), metadata.size()) ||
            !writeAll(archive_fd, footer.data(), footer.size()))
        {
            if (error)
                *error = errnoMessage("failed to append archive tombstone");
            return false;
        }
        applyDeleteRecord(key);
        scan_offset_ += record_bytes;
        return true;
    }

    bool DiskPrefixStorageBackend::appendTouchLocked(
        int archive_fd,
        const PrefixCacheKey &key,
        std::string *error)
    {
        if (records_.find(key) == records_.end())
        {
            if (error)
                *error = "cannot touch a missing prefix archive record";
            return false;
        }

        const uint64_t sequence = next_sequence_++;
        uint64_t record_bytes = 0;
        if (!appendTouchRecord(archive_fd, key, sequence, &record_bytes, error))
            return false;
        if (!applyTouchRecord(key, sequence))
        {
            if (error)
                *error = "archive LRU touch lost its active payload record";
            return false;
        }
        scan_offset_ += record_bytes;
        return true;
    }

    /** @copydoc DiskPrefixStorageBackend::flushShutdown */
    PrefixCacheShutdownResult DiskPrefixStorageBackend::flushShutdown(
        std::span<const PrefixBlockHandle> handles,
        const PrefixShutdownArchivePlan &plan)
    {
        if (plan.archive != archive_identity_ || !plan.archive.valid() || plan.budget_bytes != budget_bytes_)
            throw std::invalid_argument("prefix shutdown selection belongs to another archive or budget");
        std::unordered_set<PrefixCacheKey, PrefixCacheKeyHasher> keys;
        uint64_t selected_bytes = 0;
        for (const auto &block : plan.retained)
        {
            if (!block.key.valid() || !block.payload_identity.valid() || block.bytes == 0 ||
                !keys.insert(block.key).second ||
                block.bytes > std::numeric_limits<uint64_t>::max() - selected_bytes)
                throw std::invalid_argument("invalid prefix shutdown retained-block metadata");
            selected_bytes += block.bytes;
        }
        if (budget_bytes_ != 0 && selected_bytes > budget_bytes_)
            throw std::invalid_argument("prefix shutdown selection exceeds the shared archive budget");
        keys.clear();
        for (const auto &handle : handles)
        {
            const auto selected = std::find_if(plan.retained.begin(), plan.retained.end(), [&](const auto &block) {
                return block.key == handle.key && block.payload_identity == handle.payload_identity &&
                    block.bytes == handle.total_bytes;
            });
            if (selected == plan.retained.end() || !keys.insert(handle.key).second)
                throw std::invalid_argument("prefix shutdown writer received an unselected or repeated owner");
        }
        std::string drain_error;
        if (!waitForPersistence(&drain_error))
            throw std::runtime_error("prefix shutdown could not complete its writer frontier: " + drain_error);
        PrefixCacheShutdownResult result;
        result.selected = handles.size();
        // Publish oldest selected owners first so a single writer preserves
        // its RAM retention order in the ordinary persistent LRU as well.
        for (auto iterator = handles.rbegin(); iterator != handles.rend(); ++iterator)
        {
            std::string error;
            PrefixArchiveWriteDisposition disposition;
            if (!writeBlockImpl(*iterator, nullptr, nullptr, &error, &disposition, plan.retained))
                throw std::runtime_error("prefix shutdown persistence failed: " + error);
            if (disposition == PrefixArchiveWriteDisposition::Stored)
            {
                ++result.written;
                result.payload_bytes_written += iterator->total_bytes;
            }
            else ++result.reused;
        }
        return result;
    }

    bool DiskPrefixStorageBackend::writeBlock(
        const PrefixBlockHandle &handle,
        PrefixBlockHandle *disk_handle,
        std::vector<PrefixCacheKey> *evicted_keys,
        std::string *error,
        PrefixArchiveWriteDisposition *disposition)
    {
        return writeBlockImpl(handle, disk_handle, evicted_keys, error, disposition, {});
    }

    /** @copydoc DiskPrefixStorageBackend::writeBlockImpl */
    bool DiskPrefixStorageBackend::writeBlockImpl(
        const PrefixBlockHandle &handle,
        PrefixBlockHandle *disk_handle,
        std::vector<PrefixCacheKey> *evicted_keys,
        std::string *error,
        PrefixArchiveWriteDisposition *disposition,
        std::span<const PrefixShutdownBlock> protected_blocks)
    {
        if (!handle.valid() || !handle.payload_identity.valid() || !canStore(handle.total_bytes))
        {
            if (error)
                *error = "invalid prefix block or block exceeds disk budget";
            return false;
        }
        if (!drafterEndpointMatchesKey(handle.layout, handle.key))
        {
            if (error) *error = "DSpark disk-prefix endpoint does not match the record frontier";
            return false;
        }
        if (!handle.waitForPayloadOnHost())
        {
            if (error)
                *error = "prefix payload is not ready for disk serialization";
            return false;
        }

        const auto sections = payloadSections(handle);
        uint64_t payload_bytes = 0;
        json section_metadata = json::array();
        for (size_t index = 0; index < sections.size(); ++index)
        {
            const auto &[pointer, bytes] = sections[index];
            if (bytes > 0 && !pointer)
            {
                if (error)
                    *error = std::string("missing payload for section ") +
                             kSectionNames[index];
                return false;
            }
            payload_bytes += bytes;
            section_metadata.push_back({
                {"name", kSectionNames[index]},
                {"bytes", bytes},
            });
        }
        if (payload_bytes != handle.total_bytes)
        {
            if (error)
                *error = "prefix block total does not equal serialized section bytes";
            return false;
        }

        std::lock_guard<std::mutex> process_lock(mutex_);
        if (!ready_)
        {
            if (error)
                *error = initialization_error_;
            return false;
        }
        AdvisoryLock file_lock(lock_path_);
        if (!file_lock.locked())
        {
            if (error)
                *error = errnoMessage("failed to lock prefix archive");
            return false;
        }
        FileDescriptor archive(::open(archive_path_.c_str(), O_RDWR | O_CLOEXEC));
        if (!archive || !refreshIndexLocked(archive.get(), error))
            return false;

        std::vector<PrefixCacheKey> evicted;
        std::vector<uint64_t> evicted_payload_bytes;
        std::unordered_map<PrefixCacheKey, const PrefixShutdownBlock *, PrefixCacheKeyHasher> protection;
        for (const auto &block : protected_blocks) protection.emplace(block.key, &block);
        const auto protected_record = [&](const auto &entry) {
            const auto selected = protection.find(entry.first);
            return selected != protection.end() &&
                entry.second.handle.payload_identity == selected->second->payload_identity &&
                entry.second.handle.total_bytes == selected->second->bytes;
        };
        auto same_key = records_.find(handle.key);
        if (same_key != records_.end())
        {
            const auto &existing = same_key->second;
            bool identical = existing.layout_support == RecordLayoutSupport::Supported &&
                existing.handle.payload_identity == handle.payload_identity &&
                fullLayoutMatch(existing.handle.layout, handle.layout) &&
                existing.handle.total_bytes == handle.total_bytes &&
                existing.handle.has_hybrid_state == handle.has_hybrid_state &&
                existing.handle.has_terminal_hidden == handle.has_terminal_hidden &&
                existing.handle.has_terminal_logits == handle.has_terminal_logits &&
                existing.handle.has_model_runtime_state == handle.has_model_runtime_state;
            for (size_t index = 0; index < sections.size() && identical; ++index)
            {
                identical = existing.sections[index].bytes == sections[index].second;
            }
            if (identical)
            {
                // A participant-local index cannot certify shared backing.
                // The archive lock authenticates that backing; publish recency
                // without copying a potentially large recurrent checkpoint.
                if (!appendTouchLocked(archive.get(), handle.key, error))
                    return failMutationLocked(error ? *error : "failed to append prefix backing reuse", error);
                if (::fsync(archive.get()) != 0)
                {
                    return failMutationLocked(errnoMessage("failed to commit existing prefix backing"), error);
                }
                if (disk_handle)
                    *disk_handle = records_.at(handle.key).handle;
                if (evicted_keys)
                    evicted_keys->clear();
                telemetry_->record(PrefixTierEvent::BackingReuse, 0);
                if (disposition)
                    *disposition = PrefixArchiveWriteDisposition::Reused;
                return compactIfNeededLocked(archive.get(), error);
            }
        }
        const uint64_t replace_bytes =
            same_key == records_.end() ? 0 : same_key->second.handle.total_bytes;
        std::vector<PrefixPayloadIdentity> retirements;
        if (same_key != records_.end()) retirements.push_back(same_key->second.storage_identity);
        while (budget_bytes_ != 0 &&
               active_bytes_ - std::min(active_bytes_, replace_bytes) +
                       handle.total_bytes >
                   budget_bytes_)
        {
            auto victim = std::min_element(
                records_.begin(),
                records_.end(),
                [&](const auto &lhs, const auto &rhs)
                {
                    if (lhs.first == handle.key || protected_record(lhs))
                        return false;
                    if (rhs.first == handle.key || protected_record(rhs))
                        return true;
                    return lhs.second.sequence < rhs.second.sequence;
                });
            if (victim == records_.end() || victim->first == handle.key || protected_record(*victim))
            {
                if (error)
                    *error = "disk budget cannot admit prefix block";
                return false;
            }
            const PrefixCacheKey victim_key = victim->first;
            const uint64_t victim_bytes = victim->second.handle.total_bytes;
            retirements.push_back(victim->second.storage_identity);
            if (!appendDeleteLocked(archive.get(), victim_key, error))
                return failMutationLocked(error ? *error : "failed to append capacity retirement", error);
            evicted_payload_bytes.push_back(victim_bytes);
            evicted.push_back(victim_key);
        }

        const uint64_t sequence = next_sequence_++;
        const PrefixPayloadIdentity storage_identity = PrefixPayloadIdentity::fresh();
        const json metadata_json = {
            {"type", "put"},
            {"key", keyToJson(handle.key)},
            {"layout", layoutToJson(handle.layout)},
            {"payload_identity", {handle.payload_identity.high, handle.payload_identity.low}},
            {"storage_identity", {storage_identity.high, storage_identity.low}},
            {"total_bytes", payload_bytes},
            {"has_hybrid_state", handle.has_hybrid_state},
            {"has_terminal_hidden", handle.has_terminal_hidden},
            {"has_terminal_logits", handle.has_terminal_logits},
            {"has_model_runtime_state", handle.has_model_runtime_state},
            {"sections", section_metadata},
        };
        const std::string metadata = metadata_json.dump();
        const uint64_t metadata_checksum =
            metadataChecksum(metadata);
        const uint64_t record_bytes =
            kRecordPreambleBytes + metadata.size() + kRecordFooterBytes;

        std::array<uint8_t, kRecordPreambleBytes> preamble{};
        std::memcpy(preamble.data(), kRecordMagic.data(), kRecordMagic.size());
        storeU32(preamble.data() + 8, handle.layout.drafter_endpoint ? kDrafterPutRecordVersion : kRecordVersion);
        storeU32(preamble.data() + 12, kPutRecord);
        storeU64(preamble.data() + 16, record_bytes);
        storeU64(preamble.data() + 24, metadata.size());
        storeU64(preamble.data() + 32, 0);
        storeU64(preamble.data() + 40, sequence);
        storeU64(preamble.data() + 48, metadata_checksum);

        std::array<uint8_t, kRecordFooterBytes> footer{};
        std::memcpy(footer.data(), kCommitMagic.data(), kCommitMagic.size());
        storeU64(
            footer.data() + 8,
            recordCommitChecksum(
                kPutRecord,
                sequence,
                metadata_checksum,
                section_metadata));

        // One new inode owns one durable payload generation. No compactor will
        // ever read it. Publication ordering is file -> directory -> journal;
        // a crash before the last edge leaves a reclaimable orphan, never a
        // committed reference to missing bytes. O_EXCL rejects identity reuse.
        FileDescriptor payload(::open(payloadPath(storage_identity).c_str(),
            O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600));
        if (!payload)
        {
            return failMutationLocked(errnoMessage("failed to create immutable prefix payload"), error);
        }
        for (const auto &[pointer, bytes] : sections)
        {
            if (bytes > 0 && !writeAll(payload.get(), pointer, bytes))
            {
                return failMutationLocked(errnoMessage("failed to append prefix payload"), error);
            }
        }
        if (::fsync(payload.get()) != 0)
            return failMutationLocked(errnoMessage("failed to commit immutable prefix payload"), error);
        if (!syncPayloadDirectory(error))
            return failMutationLocked(error ? *error : "failed to persist prefix payload directory", error);
        const off_t record_offset = ::lseek(archive.get(), 0, SEEK_END);
        if (record_offset < 0 ||
            !writeAll(archive.get(), preamble.data(), preamble.size()) ||
            !writeAll(archive.get(), metadata.data(), metadata.size()) ||
            !writeAll(archive.get(), footer.data(), footer.size()) ||
            ::fsync(archive.get()) != 0)
        {
            return failMutationLocked(errnoMessage("failed to commit prefix archive record"), error);
        }

        RecordIndex record;
        record.handle = handle;
        record.storage_identity = storage_identity;
        record.handle.tier = PrefixStorageTier::Disk;
        record.handle.kv_payload = nullptr;
        record.handle.hybrid_payload = nullptr;
        record.handle.mtp_payload = nullptr;
        record.handle.terminal_hidden = nullptr;
        record.handle.terminal_logits = nullptr;
        record.handle.model_auxiliary_payload = nullptr;
        record.handle.kv_storage.reset();
        record.handle.hybrid_storage.reset();
        record.handle.mtp_storage.reset();
        record.handle.terminal_hidden_storage.reset();
        record.handle.terminal_logits_storage.reset();
        record.handle.model_auxiliary_storage.reset();
        record.handle.model_runtime_state_storage.reset();
        record.handle.ram_section_memory_leases = {};
        record.handle.ram_runtime_state_memory_lease.reset();
        record.handle.payload_readiness.reset();
        record.handle.pinned_kv_storage.reset();
        record.handle.pinned_hybrid_storage.reset();
        record.handle.pinned_mtp_storage.reset();
        record.handle.pinned_terminal_hidden_storage.reset();
        record.handle.pinned_terminal_logits_storage.reset();
        record.handle.pinned_model_auxiliary_storage.reset();
        record.handle.device_kv_storage.reset();
        record.handle.device_hybrid_storage.reset();
        record.handle.device_mtp_storage.reset();
        record.handle.device_terminal_hidden_storage.reset();
        record.handle.device_terminal_logits_storage.reset();
        record.handle.device_kv_allocation.reset();
        record.handle.device_hybrid_allocation.reset();
        record.handle.device_mtp_allocation.reset();
        record.handle.device_terminal_hidden_allocation.reset();
        record.handle.device_terminal_logits_allocation.reset();
        record.handle.device_model_auxiliary_allocation.reset();
        record.record_offset = static_cast<uint64_t>(record_offset);
        record.record_bytes = record_bytes;
        record.sequence = sequence;
        uint64_t section_offset = 0;
        for (size_t index = 0; index < sections.size(); ++index)
        {
            record.sections[index] = {
                section_offset,
                static_cast<uint64_t>(sections[index].second),
            };
            section_offset += sections[index].second;
        }
        applyPutRecord(std::move(record));
        telemetry_->publishUsage(active_bytes_, records_.size());
        telemetry_->record(PrefixTierEvent::Write, payload_bytes);
        for (const auto bytes : evicted_payload_bytes) telemetry_->record(PrefixTierEvent::Eviction, bytes);
        scan_offset_ = static_cast<uint64_t>(record_offset) + record_bytes;
        if (!retirePayloadsLocked(retirements, error)) return false;

        if (disk_handle)
            *disk_handle = records_.at(handle.key).handle;
        if (evicted_keys)
            *evicted_keys = std::move(evicted);
        if (disposition)
            *disposition = PrefixArchiveWriteDisposition::Stored;

        /*
         * The record is already durable. Request background reclamation here;
         * never make a live inference command copy the whole archive or wait
         * for the maintenance worker to publish its replacement.
         */
        return compactIfNeededLocked(archive.get(), error);
    }

    bool DiskPrefixStorageBackend::release(const PrefixBlockHandle &handle)
    {
        std::lock_guard<std::mutex> process_lock(mutex_);
        if (!ready_)
            return false;
        AdvisoryLock file_lock(lock_path_);
        if (!file_lock.locked())
            return false;
        FileDescriptor archive(::open(archive_path_.c_str(), O_RDWR | O_CLOEXEC));
        std::string error;
        if (!archive || !refreshIndexLocked(archive.get(), &error))
            return false;
        if (records_.find(handle.key) == records_.end())
            return true;
        const std::array retired{records_.at(handle.key).storage_identity};
        if (!appendDeleteLocked(archive.get(), handle.key, &error))
            return failMutationLocked(error, nullptr);
        if (::fsync(archive.get()) != 0)
            return failMutationLocked(errnoMessage("failed to commit prefix retirement"), nullptr);
        telemetry_->publishUsage(active_bytes_, records_.size());
        if (!retirePayloadsLocked(retired, &error)) return false;
        return compactIfNeededLocked(archive.get(), &error);
    }

    bool DiskPrefixStorageBackend::readBlock(
        const PrefixCacheKey &key,
        const PrefixPayloadLayout &layout,
        PrefixBlockHandle *ram_handle,
        std::string *error)
    {
        /*
         * This convenience path is only a unit-test oracle.  Production owns
         * a bounded, admitted RamPrefixStorageBackend and calls the typed
         * direct-hydration transaction after beginHydration().
         */
        RamPrefixStorageBackend ram(std::numeric_limits<size_t>::max());
        return readBlockIntoRamBackend(
            key,
            layout,
            ram,
            ram_handle,
            error);
    }

    std::optional<DiskPrefixStorageBackend::HydrationTicket>
    DiskPrefixStorageBackend::beginHydration(
        const PrefixCacheKey &key,
        const PrefixPayloadLayout &layout,
        std::string *error)
    {
        auto ticket = captureLookupSource(key, layout, error);
        if (!ticket || !selectHydrationSections(*ticket, PrefixPayloadReadSet::WholeArchive, error))
            return std::nullopt;
        return ticket;
    }

    std::optional<DiskPrefixStorageBackend::HydrationTicket>
    DiskPrefixStorageBackend::captureLookupSource(
        const PrefixCacheKey &key, const PrefixPayloadLayout &layout,
        std::string *error)
    {
        std::lock_guard<std::mutex> process_lock(mutex_);
        if (error) error->clear();
        if (!ready_)
        {
            if (error)
                *error = initialization_error_;
            return std::nullopt;
        }
        AdvisoryLock file_lock(lock_path_);
        if (!file_lock.locked())
        {
            if (error)
                *error = errnoMessage("failed to lock prefix archive");
            return std::nullopt;
        }
        FileDescriptor archive(::open(archive_path_.c_str(), O_RDWR | O_CLOEXEC));
        if (!archive)
        {
            if (error) *error = errnoMessage("failed to open prefix archive lookup source");
            return std::nullopt;
        }
        if (!refreshIndexLocked(archive.get(), error))
            return std::nullopt;

        const auto record_it = records_.find(key);
        if (record_it == records_.end() ||
            record_it->second.layout_support != RecordLayoutSupport::Supported ||
            !lookupLayoutMatch(record_it->second.handle.layout, layout))
        {
            return std::nullopt;
        }
        std::shared_ptr<DiskPrefixStorageBackend> self = weak_from_this().lock();
        if (!self)
        {
            if (error)
                *error = "selected hydration requires a shared archive lifetime";
            return std::nullopt;
        }

        RecordIndex &touched_record = records_.at(key);
        std::array<HydrationTicket::SectionSnapshot, kSectionCount> sections{};
        for (size_t index = 0; index < sections.size(); ++index)
        {
            sections[index] = {
                .offset = touched_record.sections[index].offset,
                .bytes = touched_record.sections[index].bytes,
            };
        }
        auto inode = openPayloadLocked(touched_record, error);
        if (!inode) return std::nullopt;
        return HydrationTicket(std::move(self), touched_record.handle,
            std::move(inode), std::move(sections));
    }

    bool DiskPrefixStorageBackend::selectHydrationSections(
        HydrationTicket &ticket, PrefixPayloadReadSet read_set, std::string *error)
    {
        std::lock_guard lock(mutex_);
        if (!ticket.valid() || ticket.backend_.get() != this ||
            ticket.phase_ != HydrationTicket::Phase::Captured)
        {
            if (error) *error = "prefix read-set selection requires a fresh local snapshot";
            return false;
        }
        ticket.phase_ = HydrationTicket::Phase::Consumed;
        struct stat state{};
        if (::fstat(ticket.inode_->descriptor, &state) != 0 || state.st_size < 0 ||
            static_cast<uint64_t>(state.st_dev) != ticket.inode_->device ||
            static_cast<uint64_t>(state.st_ino) != ticket.inode_->inode)
        {
            if (error) *error = "prefix read-set source lost its inode metadata";
            return false;
        }
        const auto bytes = static_cast<uint64_t>(state.st_size);
        for (size_t index = 0; index < ticket.sections_.size(); ++index)
        {
            if (read_set == PrefixPayloadReadSet::SequenceRows && index != 0u && index != 2u && index != 5u) continue;
            const auto &section = ticket.sections_[index];
            if (section.offset > bytes || section.bytes > bytes - section.offset)
            {
                if (error) *error = "prefix read-set section exceeds retained file extent";
                return false;
            }
        }
        // Selection is the use frontier: admission may immediately demote RAM
        // victims into this archive. Publish recency before those writes choose
        // disk victims, without reading the selected payload. A retained older
        // version remains readable but must not touch a replacement's recency.
        AdvisoryLock file_lock(lock_path_);
        if (!file_lock.locked())
        {
            if (error) *error = errnoMessage("failed to lock selected prefix archive");
            return false;
        }
        FileDescriptor current(::open(archive_path_.c_str(), O_RDWR | O_CLOEXEC));
        if (!current)
        {
            if (error) *error = errnoMessage("failed to open selected prefix archive");
            return false;
        }
        if (!refreshIndexLocked(current.get(), error))
            return false;
        const auto resident = records_.find(ticket.handle_.key);
        if (resident != records_.end() &&
            resident->second.handle.payload_identity == ticket.handle_.payload_identity &&
            !appendTouchLocked(current.get(), ticket.handle_.key, error))
            return false;
        ticket.read_set_ = read_set;
        ticket.phase_ = HydrationTicket::Phase::Selected;
        return true;
    }

    bool DiskPrefixStorageBackend::hydrateSelected(
        HydrationTicket &ticket,
        RamPrefixStorageBackend &ram_backend,
        PrefixBlockHandle *ram_handle,
        std::string *error)
    {
        if (!ram_handle)
        {
            if (error)
                *error = "RAM hydration output is null";
            return false;
        }

        std::lock_guard<std::mutex> process_lock(mutex_);
        if (!ticket.valid() || ticket.backend_.get() != this ||
            ticket.phase_ != HydrationTicket::Phase::Selected)
        {
            if (error)
                *error = "selected hydration ticket is invalid, foreign, or consumed";
            return false;
        }
        ticket.phase_ = HydrationTicket::Phase::Consumed;

        AdvisoryLock file_lock(lock_path_);
        if (!file_lock.locked())
        {
            if (error)
                *error = errnoMessage("failed to lock prefix archive");
            return false;
        }
        struct stat archive_state
        {
        };
        if (::fstat(ticket.inode_->descriptor, &archive_state) != 0 ||
            static_cast<uint64_t>(archive_state.st_dev) != ticket.inode_->device ||
            static_cast<uint64_t>(archive_state.st_ino) != ticket.inode_->inode)
        {
            if (error)
                *error = "selected prefix archive descriptor lost its inode identity";
            return false;
        }

        const PrefixBlockHandle &selected = ticket.handle_;
        const bool whole = ticket.read_set_ == PrefixPayloadReadSet::WholeArchive;
        const auto read_layout = prefixReadLayout(selected.layout, ticket.read_set_);
        PrefixBlockHandle out =
            ram_backend.allocate(selected.key, read_layout);
        if (!out.valid())
        {
            if (error)
                *error = "failed to allocate RAM hydration handle";
            return false;
        }

        const size_t runtime_bytes =
            whole ? static_cast<size_t>(ticket.sections_[6].bytes) : 0u;
        if (runtime_bytes > 0)
        {
            auto runtime_state =
                std::make_shared<std::vector<uint8_t>>(runtime_bytes);
            if (!ram_backend.attachModelRuntimeState(
                    &out, std::move(runtime_state)))
            {
                ram_backend.release(out);
                if (error)
                    *error = "failed to allocate accounted RAM runtime-state payload";
                return false;
            }
        }
        out.payload_identity = selected.payload_identity;
        out.has_hybrid_state = whole && selected.has_hybrid_state;
        out.has_terminal_hidden = whole && selected.has_terminal_hidden;
        out.has_terminal_logits = whole && selected.has_terminal_logits;
        if (out.total_bytes != read_layout.totalBytes() + runtime_bytes ||
            out.has_model_runtime_state != (whole && selected.has_model_runtime_state))
        {
            ram_backend.release(out);
            if (error)
                *error = "prefix archive runtime-state accounting mismatch";
            return false;
        }

        const std::array<std::pair<void *, size_t>, 7> destinations = {{
            {out.kv_payload, out.kvBytes()},
            {out.hybrid_payload, out.hybridBytes()},
            {out.mtp_payload, out.layout.mtpKVBytes()},
            {out.terminal_hidden, out.terminalHiddenBytes()},
            {out.terminal_logits, out.terminalLogitsBytes()},
            {out.model_auxiliary_payload, out.layout.modelAuxiliaryBytes()},
            {runtime_bytes > 0
                 ? out.model_runtime_state_storage->data()
                 : nullptr,
             runtime_bytes},
        }};
        for (size_t index = 0; index < destinations.size(); ++index)
        {
            if (!whole && index != 0u && index != 2u && index != 5u)
                continue;
            const auto &[destination, destination_bytes] = destinations[index];
            const auto &section = ticket.sections_[index];
            const bool projected_auxiliary = !whole && index == 5u;
            const auto expected_stored = projected_auxiliary ? selected.layout.modelAuxiliaryBytes() : destination_bytes;
            if (section.bytes != expected_stored || destination_bytes > section.bytes ||
                (destination_bytes > 0 &&
                 (!destination ||
                  !preadAll(
                      ticket.inode_->descriptor,
                      destination,
                      destination_bytes,
                      section.offset))))
            {
                ram_backend.release(out);
                if (error)
                    *error = std::string("prefix payload read or size mismatch in ") +
                             kSectionNames[index];
                return false;
            }
            ticket.hydrated_payload_bytes_ += destination_bytes;
        }

        /*
         * Refresh the logical index after any intervening demotion.  Touch only
         * when the selected record remains resident on disk; an evicted record
         * now has RAM as its sole payload authority.
         */
        // The payload was read from its retained inode; logical recency belongs
        // to the current archive, which may have been compacted meanwhile.
        FileDescriptor current(::open(archive_path_.c_str(), O_RDWR | O_CLOEXEC));
        if (!current || !refreshIndexLocked(current.get(), error))
        {
            ram_backend.release(out);
            return false;
        }
        const auto resident = records_.find(selected.key);
        if (resident != records_.end() &&
            resident->second.handle.payload_identity == selected.payload_identity &&
            !appendTouchLocked(current.get(), selected.key, error))
        {
            ram_backend.release(out);
            return false;
        }

        *ram_handle = std::move(out);
        telemetry_->record(PrefixTierEvent::Read, ticket.hydrated_payload_bytes_);
        return true;
    }

    bool DiskPrefixStorageBackend::readBlockIntoRamBackend(
        const PrefixCacheKey &key,
        const PrefixPayloadLayout &layout,
        RamPrefixStorageBackend &ram_backend,
        PrefixBlockHandle *ram_handle,
        std::string *error)
    {
        if (!ram_handle)
        {
            if (error)
                *error = "RAM hydration output is null";
            return false;
        }

        std::lock_guard<std::mutex> process_lock(mutex_);
        if (!ready_)
        {
            if (error)
                *error = initialization_error_;
            return false;
        }
        AdvisoryLock file_lock(lock_path_);
        if (!file_lock.locked())
        {
            if (error)
                *error = errnoMessage("failed to lock prefix archive");
            return false;
        }
        FileDescriptor archive(::open(archive_path_.c_str(), O_RDWR | O_CLOEXEC));
        if (!archive || !refreshIndexLocked(archive.get(), error))
            return false;

        auto record_it = records_.find(key);
        if (record_it == records_.end() ||
            record_it->second.layout_support != RecordLayoutSupport::Supported ||
            !lookupLayoutMatch(record_it->second.handle.layout, layout))
        {
            if (error)
                *error = "prefix archive record not found or layout mismatch";
            return false;
        }
        RecordIndex &record = record_it->second;
        const auto payload = openPayloadLocked(record, error);
        if (!payload) return false;

        PrefixBlockHandle out = ram_backend.allocate(key, record.handle.layout);
        if (!out.valid())
        {
            if (error)
                *error = "failed to allocate RAM hydration handle";
            return false;
        }

        const size_t runtime_bytes =
            static_cast<size_t>(record.sections[6].bytes);
        if (runtime_bytes > 0)
        {
            auto runtime_state =
                std::make_shared<std::vector<uint8_t>>(runtime_bytes);
            if (!ram_backend.attachModelRuntimeState(
                    &out, std::move(runtime_state)))
            {
                ram_backend.release(out);
                if (error)
                    *error = "failed to allocate accounted RAM runtime-state payload";
                return false;
            }
        }
        out.payload_identity = record.handle.payload_identity;
        out.has_hybrid_state = record.handle.has_hybrid_state;
        out.has_terminal_hidden = record.handle.has_terminal_hidden;
        out.has_terminal_logits = record.handle.has_terminal_logits;
        if (out.total_bytes != record.handle.total_bytes ||
            out.has_model_runtime_state !=
                record.handle.has_model_runtime_state)
        {
            ram_backend.release(out);
            if (error)
                *error = "prefix archive runtime-state accounting mismatch";
            return false;
        }

        const std::array<std::pair<void *, size_t>, 7> destinations = {{
            {out.kv_payload, out.kvBytes()},
            {out.hybrid_payload, out.hybridBytes()},
            {out.mtp_payload, out.layout.mtpKVBytes()},
            {out.terminal_hidden, out.terminalHiddenBytes()},
            {out.terminal_logits, out.terminalLogitsBytes()},
            {out.model_auxiliary_payload, out.layout.modelAuxiliaryBytes()},
            {runtime_bytes > 0 ? out.model_runtime_state_storage->data() : nullptr,
             runtime_bytes},
        }};

        for (size_t index = 0; index < destinations.size(); ++index)
        {
            const auto &[destination, destination_bytes] = destinations[index];
            const SectionIndex &section = record.sections[index];
            if (section.bytes != destination_bytes ||
                (destination_bytes > 0 &&
                 (!destination ||
                  !preadAll(
                      payload->descriptor,
                      destination,
                      destination_bytes,
                      section.offset))))
            {
                ram_backend.release(out);
                if (error)
                    *error = std::string("prefix payload read or size mismatch in ") +
                             kSectionNames[index];
                return false;
            }
        }

        /*
         * Complete reads precede recency publication. A short native read must
         * never make a failed restore look newly used. Touches are metadata-only
         * append records, preserving durable LRU without
         * rewriting a multi-megabyte KV payload on every cache hit.
         */
        if (!appendTouchLocked(archive.get(), key, error))
        {
            ram_backend.release(out);
            return false;
        }
        *ram_handle = std::move(out);
        return compactIfNeededLocked(archive.get(), error);
    }

    /** @copydoc DiskPrefixStorageBackend::missingKeys */
    std::vector<PrefixCacheKey> DiskPrefixStorageBackend::missingKeys(
        std::span<const PrefixCacheKey> keys)
    {
        if (keys.empty()) return {};
        std::lock_guard<std::mutex> process_lock(mutex_);
        if (!ready_)
            throw std::runtime_error("prefix index reconciliation failed: " + initialization_error_);
        AdvisoryLock file_lock(lock_path_);
        if (!file_lock.locked())
            throw std::runtime_error(errnoMessage("failed to lock prefix index reconciliation"));
        FileDescriptor archive(::open(archive_path_.c_str(), O_RDWR | O_CLOEXEC));
        if (!archive)
            throw std::runtime_error(errnoMessage("failed to open prefix index reconciliation"));
        std::string error;
        if (!refreshIndexLocked(archive.get(), &error))
            throw std::runtime_error("prefix index reconciliation failed: " + error);
        std::vector<PrefixCacheKey> missing;
        for (const auto &key : keys)
        {
            if (!key.valid())
                throw std::invalid_argument("prefix index reconciliation requires valid keys");
            if (!records_.contains(key)) missing.push_back(key);
        }
        return missing;
    }

    std::vector<PrefixBlockHandle> DiskPrefixStorageBackend::compatibleEntries(
        uint64_t fingerprint,
        const PrefixPayloadLayout &layout,
        std::string *error)
    {
        std::lock_guard<std::mutex> process_lock(mutex_);
        std::vector<PrefixBlockHandle> entries;
        if (!ready_)
        {
            if (error)
                *error = initialization_error_;
            return entries;
        }
        AdvisoryLock file_lock(lock_path_);
        if (!file_lock.locked())
        {
            if (error)
                *error = errnoMessage("failed to lock prefix archive");
            return entries;
        }
        FileDescriptor archive(::open(archive_path_.c_str(), O_RDWR | O_CLOEXEC));
        if (!archive || !refreshIndexLocked(archive.get(), error))
            return entries;

        std::vector<const RecordIndex *> ordered;
        for (const auto &[key, record] : records_)
        {
            if (key.fingerprint == fingerprint &&
                record.layout_support == RecordLayoutSupport::Supported &&
                runtimeLayoutMatch(record.handle.layout, layout))
            {
                ordered.push_back(&record);
            }
        }
        std::sort(
            ordered.begin(),
            ordered.end(),
            [](const RecordIndex *lhs, const RecordIndex *rhs)
            {
                return lhs->sequence < rhs->sequence;
            });
        entries.reserve(ordered.size());
        for (const RecordIndex *record : ordered)
            entries.push_back(record->handle);
        return entries;
    }

    bool DiskPrefixStorageBackend::exceedsCompactionThresholdLocked(
        uint64_t physical_bytes) const
    {
        const uint64_t threshold = std::max<uint64_t>(
            64ull * 1024ull,
            kArchiveHeaderBytes + active_record_bytes_ * 2);
        return physical_bytes > threshold;
    }

    bool DiskPrefixStorageBackend::compactIfNeededLocked(
        int archive_fd,
        std::string *error)
    {
        return !exceedsCompactionThresholdLocked(fileSize(archive_fd)) ||
            scheduleCompactionLocked(error);
    }

    bool DiskPrefixStorageBackend::scheduleCompactionLocked(std::string *error)
    {
        if (!ready_ || compaction_status_.state == CompactionState::Stopping)
        {
            if (error)
                *error = initialization_error_;
            return false;
        }
        if (compaction_status_.state == CompactionState::Idle)
        {
            compaction_status_.state = CompactionState::Scheduled;
            compaction_changed_.notify_all();
        }
        return true;
    }

    bool DiskPrefixStorageBackend::requestCompaction(std::string *error)
    {
        std::lock_guard lock(mutex_);
        if (!scheduleCompactionLocked(error))
            return false;
        // Explicit requests made during a copy require another publication.
        // Automatic requests use the current archive's budget after publication.
        if (compaction_status_.state == CompactionState::Copying ||
            compaction_status_.state == CompactionState::Publishing)
        {
            compaction_requested_during_rewrite_ = true;
        }
        return true;
    }

    DiskPrefixStorageBackend::CompactionStatus
    DiskPrefixStorageBackend::compactionStatus() const
    {
        std::lock_guard lock(mutex_);
        return compaction_status_;
    }

    bool DiskPrefixStorageBackend::waitForCompaction(std::string *error)
    {
        std::unique_lock lock(mutex_);
        compaction_changed_.wait(lock, [this]
        {
            return compaction_status_.state == CompactionState::Idle ||
                   compaction_status_.state == CompactionState::Failed ||
                   compaction_status_.state == CompactionState::Stopping;
        });
        if (!ready_ && error)
            *error = initialization_error_;
        return ready_ && compaction_status_.state == CompactionState::Idle;
    }

    void DiskPrefixStorageBackend::maintainArchive(std::stop_token stop) noexcept
    {
        std::unique_lock lock(mutex_);
        while (compaction_changed_.wait(lock, stop, [this]
                   { return compaction_status_.state == CompactionState::Scheduled; }))
        {
            compaction_status_.state = CompactionState::Copying;
            lock.unlock();
            std::string error;
            CompactionOutcome outcome = CompactionOutcome::Failed;
            try
            {
                outcome = rewriteArchive(stop, &error);
            }
            catch (const std::exception &exception)
            {
                error = exception.what();
            }
            catch (...)
            {
                error = "unknown exception in prefix archive maintenance";
            }
            lock.lock();
            if (outcome == CompactionOutcome::Failed)
            {
                // A failed native operation is retained by the archive itself,
                // not disguised as a successful append or a second cache path.
                ready_ = false;
                initialization_error_ = "prefix archive compaction failed: " + error;
                compaction_status_.state = CompactionState::Failed;
                compaction_changed_.notify_all();
                return;
            }
            if (stop.stop_requested())
                break;
            // Only our own publication can make a repeat useful. The
            // finite tail can leave stale history even when no writer
            // explicitly requested another rewrite during this copy.
            const bool rewrite_again = outcome == CompactionOutcome::Published &&
                (compaction_requested_during_rewrite_ ||
                 exceedsCompactionThresholdLocked(scan_offset_));
            compaction_requested_during_rewrite_ = false;
            compaction_status_.state =
                rewrite_again ? CompactionState::Scheduled : CompactionState::Idle;
            compaction_changed_.notify_all();
        }
        compaction_status_.state = CompactionState::Stopping;
        compaction_changed_.notify_all();
    }

    DiskPrefixStorageBackend::CompactionOutcome
    DiskPrefixStorageBackend::rewriteArchive(std::stop_token stop, std::string *error)
    {
        // Only copying needs this lease. Appends and reads use the separate,
        // short-held archive lock and cannot queue behind a full-file rewrite.
        AdvisoryLock copier_lock(
            archive_path_.string() + ".compact.lock",
            AdvisoryLock::Acquisition::TryExclusive);
        if (!copier_lock.locked())
        {
            if (copier_lock.error() == EWOULDBLOCK)
                return CompactionOutcome::PeerOwned;
            if (error)
                *error = "failed to acquire prefix compaction lease: " +
                         std::string(std::strerror(copier_lock.error()));
            return CompactionOutcome::Failed;
        }

        FileDescriptor source;
        std::vector<RecordIndex> snapshot;
        uint64_t copied_end = 0;
        uint64_t source_device = 0;
        uint64_t source_inode = 0;
        {
            std::lock_guard lock(mutex_);
            AdvisoryLock archive_lock(lock_path_);
            source = FileDescriptor(::open(archive_path_.c_str(), O_RDWR | O_CLOEXEC));
            if (!archive_lock.locked() || !source ||
                !refreshIndexLocked(source.get(), error))
            {
                if (error && error->empty())
                    *error = errnoMessage("failed to snapshot prefix archive");
                return CompactionOutcome::Failed;
            }
            snapshot.reserve(records_.size());
            for (const auto &[key, record] : records_)
            {
                (void)key;
                snapshot.push_back(record);
            }
            copied_end = scan_offset_;
            source_device = archive_index_inode_->device;
            source_inode = archive_index_inode_->inode;
        }

        TemporaryArchive temporary(
            archive_path_.string() + ".compact." + std::to_string(::getpid()));
        FileDescriptor destination(::open(
            temporary.path().c_str(),
            O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC | O_DSYNC,
            0600));
        if (!destination)
        {
            if (error)
                *error = errnoMessage("failed to create compact prefix archive");
            return CompactionOutcome::Failed;
        }

        // Validate the actual kernel write contract before producing any bulk
        // output. This follows the filesystem's backing write path, including
        // OverlayFS, instead of flushing its potentially empty logical mapping.
        PrefixArchiveMaintenanceWriter maintenance_writer(destination.get());
        std::array<uint8_t, kArchiveHeaderBytes> header{};
        if (!preadAll(source.get(), header.data(), header.size(), 0))
        {
            if (error)
                *error = "failed to copy prefix archive header during compaction";
            return CompactionOutcome::Failed;
        }

        if (!maintenance_writer.write(std::as_bytes(std::span(header)), error))
            return CompactionOutcome::Failed;

        // Source offsets make the disk walk sequential. Each descriptor refers
        // to immutable committed bytes, even when another writer evicts the key.
        std::sort(
            snapshot.begin(), snapshot.end(),
            [](const RecordIndex &lhs, const RecordIndex &rhs)
            {
                return lhs.record_offset < rhs.record_offset;
            });

        // A completed range is not a published archive. Keep these outcomes
        // separate so cancellation cannot claim the final inode transition.
        enum class CopyOutcome { Complete, Cancelled, Failed };
        const auto copy_range = [&](uint64_t source_offset, uint64_t remaining)
        {
            uint8_t *const scratch = archive_scratch_.data();
            while (remaining > 0)
            {
                if (stop.stop_requested())
                    return CopyOutcome::Cancelled;
                const size_t chunk = static_cast<size_t>(
                    std::min<uint64_t>(remaining,
                        PrefixArchiveIOGeometry::compactionBytes()));
                if (!preadAll(source.get(), scratch, chunk, source_offset))
                {
                    if (error)
                        *error = "failed to copy active prefix record during compaction";
                    return CopyOutcome::Failed;
                }
                if (!maintenance_writer.write(std::as_bytes(std::span(scratch, chunk)), error))
                    return CopyOutcome::Failed;
                // Native O_DSYNC completion bounds this worker to one dirty
                // chunk. Only maintenance waits; inference keeps the source
                // inode and small capacity appends cannot inherit a bulk tail.
                source_offset += chunk;
                remaining -= chunk;
            }
            return CopyOutcome::Complete;
        };

        for (const RecordIndex &record : snapshot)
        {
            const auto outcome = copy_range(record.record_offset, record.record_bytes);
            if (outcome != CopyOutcome::Complete)
                return outcome == CopyOutcome::Cancelled
                    ? CompactionOutcome::Cancelled : CompactionOutcome::Failed;
        }

        // Touches use snapshotted authoritative sequences. In particular they
        // never advance scan_offset_/next_sequence_ in the live source index.
        for (const RecordIndex &record : snapshot)
        {
            uint64_t touch_bytes = 0;
            if (!appendTouchRecord(destination.get(), record.handle.key,
                    record.sequence, &touch_bytes, error))
                return CompactionOutcome::Failed;
        }

        // Join one finite metadata tail while holding the journal writer lease.
        // No payload bytes are in this file: copying the tail therefore cannot
        // chase ongoing bulk demotions, pin obsolete payloads, or make foreground
        // capacity depend on a full-cache rewrite. Reclamation already happened
        // at each durable eviction, independently of this worker's progress.
        {
            if (stop.stop_requested())
                return CompactionOutcome::Cancelled;
            std::lock_guard lock(mutex_);
            AdvisoryLock archive_lock(lock_path_);
            FileDescriptor current(::open(archive_path_.c_str(), O_RDWR | O_CLOEXEC));
            if (!archive_lock.locked() || !current ||
                !refreshIndexLocked(current.get(), error))
                return CompactionOutcome::Failed;
            if (!archive_index_inode_ || archive_index_inode_->device != source_device ||
                archive_index_inode_->inode != source_inode || scan_offset_ < copied_end)
            {
                if (error) *error = "prefix compaction source changed outside its writer lease";
                return CompactionOutcome::Failed;
            }
            const uint64_t next_end = scan_offset_;
            const auto outcome = copy_range(copied_end, next_end - copied_end);
            if (outcome != CopyOutcome::Complete)
                return outcome == CopyOutcome::Cancelled
                    ? CompactionOutcome::Cancelled : CompactionOutcome::Failed;
            copied_end = next_end;
            if (::fsync(destination.get()) != 0)
            {
                if (error) *error = errnoMessage("failed to commit compact prefix archive");
                return CompactionOutcome::Failed;
            }
            compaction_status_.state = CompactionState::Publishing;
            if (::rename(temporary.path().c_str(), archive_path_.c_str()) != 0)
            {
                if (error) *error = errnoMessage("failed to publish compact prefix archive");
                return CompactionOutcome::Failed;
            }
            // Retain the writer lease through rename durability. Otherwise a
            // peer could commit into the new inode and unlink an old payload
            // while a crash can still restore the old journal's directory entry.
            // Only small metadata is involved; payload writeback never joins
            // this publication frontier.
            FileDescriptor directory(::open(archive_path_.parent_path().c_str(),
                O_RDONLY | O_DIRECTORY | O_CLOEXEC));
            if (!directory || ::fsync(directory.get()) != 0)
            {
                (void)failMutationLocked(
                    errnoMessage("failed to persist prefix archive publication"), error);
                return CompactionOutcome::Failed;
            }
            if (!refreshIndexLocked(destination.get(), error))
            {
                (void)failMutationLocked(
                    error ? *error : "failed to authenticate compact prefix archive", error);
                return CompactionOutcome::Failed;
            }
            ++compaction_status_.publications;
            compaction_status_.last_executor = std::this_thread::get_id();
            compaction_status_.last_writeback = maintenance_writer.evidence();
        }

        // Observability is emitted after unlocking; it cannot make publication
        // wait for profiling or turn counters into the storage authority.
        PerfStatsCollector::addCounter(
            "prefix_archive", "background_compactions", 1.0,
            "maintenance", "disk",
            {{"source_bytes", std::to_string(copied_end)},
             {"published_bytes", std::to_string(fileSize(destination.get()))},
             {"payload_bytes_copied", "0"},
             {"authority", "archive_worker"}});
        return CompactionOutcome::Published;
    }
} // namespace llaminar2
