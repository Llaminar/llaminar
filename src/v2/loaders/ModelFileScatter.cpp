/**
 * @file ModelFileScatter.cpp
 * @brief Automatic root-to-peer model weight and PLE file scattering over MPI.
 */
#include "loaders/ModelFileScatter.h"

#include "config/OrchestrationConfig.h"
#include "interfaces/IMPIContext.h"
#include "utils/Logger.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <mutex>
#include <pwd.h>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>

namespace llaminar2
{
namespace
{
    constexpr std::uint32_t kManifestMagic = 0x53434154u; // "SCAT"
    constexpr std::uint32_t kManifestVersion = 1u;
    constexpr std::size_t kFingerprintWindowBytes = 64u * 1024u;
    constexpr std::uint64_t kFNVOffsetBasis = 14695981039346656037ULL;
    constexpr std::uint64_t kFNVPrime = 1099511628211ULL;

    struct ScopedFD
    {
        int fd = -1;
        explicit ScopedFD(int handle = -1) noexcept : fd(handle) {}
        ~ScopedFD()
        {
            if (fd >= 0) ::close(fd);
        }
        ScopedFD(const ScopedFD &) = delete;
        ScopedFD &operator=(const ScopedFD &) = delete;
        void closeNow()
        {
            if (fd >= 0)
            {
                const int rc = ::close(fd);
                fd = -1;
                if (rc != 0)
                    throw std::runtime_error(std::string("close() failed: ") + std::strerror(errno));
            }
        }
    };

    struct ScopedComm
    {
        MPI_Comm comm = MPI_COMM_NULL;
        ~ScopedComm()
        {
            if (comm != MPI_COMM_NULL && comm != MPI_COMM_WORLD && comm != MPI_COMM_SELF)
                MPI_Comm_free(&comm);
        }
        ScopedComm() = default;
        ScopedComm(const ScopedComm &) = delete;
        ScopedComm &operator=(const ScopedComm &) = delete;
    };

    std::uint64_t fnv1aUpdate(std::uint64_t hash, const void *data, std::size_t len) noexcept
    {
        const auto *bytes = static_cast<const unsigned char *>(data);
        for (std::size_t i = 0; i < len; ++i)
        {
            hash ^= static_cast<std::uint64_t>(bytes[i]);
            hash *= kFNVPrime;
        }
        return hash;
    }

    std::uint64_t fnv1aUpdateU64(std::uint64_t hash, std::uint64_t value) noexcept
    {
        return fnv1aUpdate(hash, &value, sizeof(value));
    }

    std::string hexU64(std::uint64_t value)
    {
        char buf[17];
        std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(value));
        return std::string(buf);
    }

    void preadAll(int fd, void *buf, std::size_t count, std::uint64_t offset, const std::string &path)
    {
        auto *dst = static_cast<unsigned char *>(buf);
        std::size_t done = 0;
        while (done < count)
        {
            const ssize_t n = ::pread(fd, dst + done, count - done, static_cast<off_t>(offset + done));
            if (n < 0 && errno == EINTR) continue;
            if (n < 0)
                throw std::runtime_error("ModelFileScatter: pread failed on " + path + ": " + std::strerror(errno));
            if (n == 0)
                throw std::runtime_error("ModelFileScatter: unexpected EOF reading " + path);
            done += static_cast<std::size_t>(n);
        }
    }

    void writeAll(int fd, const void *buf, std::size_t count, const std::string &path)
    {
        const auto *src = static_cast<const unsigned char *>(buf);
        std::size_t done = 0;
        while (done < count)
        {
            const ssize_t n = ::write(fd, src + done, count - done);
            if (n < 0 && errno == EINTR) continue;
            if (n < 0)
                throw std::runtime_error("ModelFileScatter: write failed on " + path + ": " + std::strerror(errno));
            done += static_cast<std::size_t>(n);
        }
    }

    bool parseGGUFSplitPattern(const std::string &split_path,
                               std::string &prefix,
                               std::uint16_t &split_no,
                               std::uint16_t &split_count)
    {
        const std::size_t gguf_pos = split_path.rfind(".gguf");
        if (gguf_pos == std::string::npos || gguf_pos + 5u != split_path.size())
            return false;
        const std::string without_ext = split_path.substr(0, gguf_pos);
        const std::size_t of_pos = without_ext.rfind("-of-");
        if (of_pos == std::string::npos || of_pos == 0)
            return false;
        const std::size_t second_dash = without_ext.rfind('-', of_pos - 1);
        if (second_dash == std::string::npos)
            return false;
        const std::string num_str = without_ext.substr(second_dash + 1, of_pos - second_dash - 1);
        const std::string count_str = without_ext.substr(of_pos + 4);
        if (num_str.empty() || count_str.empty())
            return false;
        auto isAllDigits = [](const std::string &s) {
            return std::all_of(s.begin(), s.end(), [](unsigned char c) { return c >= '0' && c <= '9'; });
        };
        if (!isAllDigits(num_str) || !isAllDigits(count_str))
            return false;
        try
        {
            const unsigned long num = std::stoul(num_str);
            const unsigned long cnt = std::stoul(count_str);
            if (num == 0 || cnt == 0 || num > cnt || cnt > 65535ul)
                return false;
            split_no = static_cast<std::uint16_t>(num - 1ul);
            split_count = static_cast<std::uint16_t>(cnt);
            prefix = without_ext.substr(0, second_dash);
            return true;
        }
        catch (...)
        {
            return false;
        }
    }

    std::string formatGGUFSplitPath(const std::string &prefix, std::uint16_t split_no, std::uint16_t split_count)
    {
        char suffix[64];
        std::snprintf(suffix, sizeof(suffix), "-%05u-of-%05u.gguf",
                      static_cast<unsigned>(split_no + 1u),
                      static_cast<unsigned>(split_count));
        return prefix + suffix;
    }

    void appendU32(std::vector<std::uint8_t> &out, std::uint32_t v)
    {
        const std::size_t pos = out.size();
        out.resize(pos + sizeof(v));
        std::memcpy(out.data() + pos, &v, sizeof(v));
    }

    void appendU64(std::vector<std::uint8_t> &out, std::uint64_t v)
    {
        const std::size_t pos = out.size();
        out.resize(pos + sizeof(v));
        std::memcpy(out.data() + pos, &v, sizeof(v));
    }

    void appendStr(std::vector<std::uint8_t> &out, const std::string &s)
    {
        appendU32(out, static_cast<std::uint32_t>(s.size()));
        const std::size_t pos = out.size();
        out.resize(pos + s.size());
        if (!s.empty())
            std::memcpy(out.data() + pos, s.data(), s.size());
    }

    struct ByteReader
    {
        const std::uint8_t *data = nullptr;
        std::size_t size = 0;
        std::size_t offset = 0;

        template <typename T>
        T readPod()
        {
            if (size - offset < sizeof(T))
                throw std::runtime_error("ModelFileScatter: truncated wire message");
            T v{};
            std::memcpy(&v, data + offset, sizeof(T));
            offset += sizeof(T);
            return v;
        }

        std::string readStr()
        {
            const std::uint32_t len = readPod<std::uint32_t>();
            if (size - offset < len)
                throw std::runtime_error("ModelFileScatter: truncated wire string");
            std::string s(reinterpret_cast<const char *>(data + offset), len);
            offset += len;
            return s;
        }
    };

    bool isDirectoryWritableOrCreatable(const std::filesystem::path &dir) noexcept
    {
        std::error_code ec;
        if (dir.empty()) return false;
        if (std::filesystem::exists(dir, ec))
        {
            if (!std::filesystem::is_directory(dir, ec)) return false;
            return ::access(dir.c_str(), W_OK | X_OK) == 0;
        }
        // Walk up to nearest existing ancestor and check if we can create subdirectories.
        auto probe = dir;
        while (!probe.empty() && !std::filesystem::exists(probe, ec))
        {
            auto parent = probe.parent_path();
            if (parent == probe) return false;
            probe = std::move(parent);
        }
        if (probe.empty() || !std::filesystem::is_directory(probe, ec))
            return false;
        return ::access(probe.c_str(), W_OK | X_OK) == 0;
    }

    std::mutex &mappingMutex()
    {
        static std::mutex mtx;
        return mtx;
    }

    std::unordered_map<std::string, std::string> &pathMappingTable()
    {
        static std::unordered_map<std::string, std::string> table;
        return table;
    }
} // namespace

std::uint64_t ModelFileScatter::computeFileFingerprint(const std::string &path,
                                                       std::uint64_t &out_size_bytes)
{
    ScopedFD fd(::open(path.c_str(), O_RDONLY | O_CLOEXEC));
    if (fd.fd < 0)
        throw std::runtime_error("ModelFileScatter: cannot open " + path + ": " + std::strerror(errno));
    struct stat st{};
    if (::fstat(fd.fd, &st) != 0)
        throw std::runtime_error("ModelFileScatter: fstat failed on " + path + ": " + std::strerror(errno));
    if (!S_ISREG(st.st_mode) || st.st_size < 0)
        throw std::runtime_error("ModelFileScatter: not a regular file: " + path);

    out_size_bytes = static_cast<std::uint64_t>(st.st_size);
    std::uint64_t hash = fnv1aUpdateU64(kFNVOffsetBasis, out_size_bytes);
    if (out_size_bytes == 0)
        return hash;

    const std::size_t head_len = static_cast<std::size_t>(
        std::min<std::uint64_t>(out_size_bytes, kFingerprintWindowBytes));
    std::vector<unsigned char> buf(head_len);
    preadAll(fd.fd, buf.data(), head_len, 0u, path);
    hash = fnv1aUpdate(hash, buf.data(), head_len);

    if (out_size_bytes > kFingerprintWindowBytes)
    {
        const std::uint64_t tail_offset = out_size_bytes - kFingerprintWindowBytes;
        buf.resize(kFingerprintWindowBytes);
        preadAll(fd.fd, buf.data(), kFingerprintWindowBytes, tail_offset, path);
        hash = fnv1aUpdate(hash, buf.data(), kFingerprintWindowBytes);
    }
    return hash;
}

bool ModelFileScatter::isFileVerifiedLocally(const std::string &path,
                                             std::uint64_t expected_size,
                                             std::uint64_t expected_fingerprint) noexcept
{
    if (path.empty()) return false;
    try
    {
        std::uint64_t actual_size = 0;
        const std::uint64_t actual_fp = computeFileFingerprint(path, actual_size);
        return actual_size == expected_size && actual_fp == expected_fingerprint;
    }
    catch (...)
    {
        return false;
    }
}

std::vector<std::string> ModelFileScatter::discoverModelFileSet(
    const std::string &model_path,
    const std::string &mmproj_path,
    const std::string &predictor_path)
{
    std::vector<std::string> result;
    const auto addUnique = [&](const std::string &p) {
        if (p.empty()) return;
        if (std::find(result.begin(), result.end(), p) == result.end())
            result.push_back(p);
    };
    const auto addPossiblySplit = [&](const std::string &path) {
        if (path.empty()) return;
        std::string prefix;
        std::uint16_t split_no = 0;
        std::uint16_t split_count = 1;
        if (parseGGUFSplitPattern(path, prefix, split_no, split_count) && split_count > 1)
        {
            addUnique(path);
            for (std::uint16_t i = 0; i < split_count; ++i)
                addUnique(formatGGUFSplitPath(prefix, i, split_count));
        }
        else
        {
            addUnique(path);
        }
    };
    addPossiblySplit(model_path);
    addPossiblySplit(mmproj_path);
    addPossiblySplit(predictor_path);
    return result;
}

std::string ModelFileScatter::defaultScatterCacheRoot()
{
    struct passwd pwd{};
    struct passwd *result = nullptr;
    std::vector<char> buf(4096);
    if (::getpwuid_r(::getuid(), &pwd, buf.data(), buf.size(), &result) == 0 &&
        result != nullptr && result->pw_dir != nullptr && result->pw_dir[0] != '\0')
    {
        return (std::filesystem::path(result->pw_dir) / ".cache" / "llaminar" / "scattered").string();
    }
    return "/tmp/llaminar-scattered";
}

void ModelFileScatter::registerLocalPathMapping(const std::string &root_path,
                                                const std::string &local_path)
{
    if (root_path.empty() || local_path.empty()) return;
    std::lock_guard<std::mutex> lock(mappingMutex());
    pathMappingTable()[root_path] = local_path;
}

std::string ModelFileScatter::resolveLocalPath(const std::string &root_path)
{
    if (root_path.empty()) return root_path;
    std::lock_guard<std::mutex> lock(mappingMutex());
    const auto it = pathMappingTable().find(root_path);
    return it != pathMappingTable().end() ? it->second : root_path;
}

void ModelFileScatter::clearLocalPathMappings()
{
    std::lock_guard<std::mutex> lock(mappingMutex());
    pathMappingTable().clear();
}

ModelFileScatterSummary ModelFileScatter::ensureLocalModelFiles(
    MPI_Comm comm,
    std::string &model_path,
    std::string &mmproj_path,
    std::string &predictor_path,
    const ModelFileScatterOptions &options)
{
    ModelFileScatterSummary summary;
    summary.resolved_model_path = model_path;
    summary.resolved_mmproj_path = mmproj_path;
    summary.resolved_predictor_path = predictor_path;

    if (!options.enabled || comm == MPI_COMM_NULL || model_path.empty())
        return summary;

    int world_rank = 0;
    int world_size = 1;
    MPI_Comm_rank(comm, &world_rank);
    MPI_Comm_size(comm, &world_size);
    if (world_size <= 1)
        return summary;

    const auto start_tp = std::chrono::steady_clock::now();

    // 1. Deduplicate per physical host via MPI_COMM_TYPE_SHARED.
    ScopedComm node_comm;
    int node_rank = 0;
    if (options.split_by_shared_memory)
    {
        MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, world_rank, MPI_INFO_NULL, &node_comm.comm);
        MPI_Comm_rank(node_comm.comm, &node_rank);
    }
    else
    {
        MPI_Comm_split(comm, world_rank, 0, &node_comm.comm);
        node_rank = 0;
    }

    const bool is_leader = (node_rank == 0);
    ScopedComm leaders_comm;
    MPI_Comm_split(comm, is_leader ? 0 : MPI_UNDEFINED, world_rank, &leaders_comm.comm);

    int leaders_size = 1;
    int leader_rank = 0;
    if (is_leader)
    {
        MPI_Comm_size(leaders_comm.comm, &leaders_size);
        MPI_Comm_rank(leaders_comm.comm, &leader_rank);
    }
    MPI_Bcast(&leaders_size, 1, MPI_INT, 0, node_comm.comm);
    if (leaders_size <= 1)
    {
        // All ranks share the same host filesystem; zero scatter work.
        return summary;
    }

    summary.ran = true;
    const std::size_t chunk_bytes = std::clamp<std::size_t>(
        options.chunk_bytes, 64u * 1024u, 64u * 1024u * 1024u);

    std::vector<std::pair<std::string, std::string>> local_mappings;
    std::string leader_error;

    if (is_leader)
    {
        // 2. Build and broadcast file manifest from root host leader.
        std::vector<ModelFileScatterEntry> manifest;
        std::uint64_t manifest_hash = kFNVOffsetBasis;
        std::int32_t model_idx = -1;
        std::int32_t mmproj_idx = -1;
        std::int32_t predictor_idx = -1;

        std::vector<std::uint8_t> wire;
        int root_ok = 1;
        if (leader_rank == 0)
        {
            try
            {
                const auto discovered = discoverModelFileSet(model_path, mmproj_path, predictor_path);
                manifest.reserve(discovered.size());
                for (std::size_t i = 0; i < discovered.size(); ++i)
                {
                    const auto &p = discovered[i];
                    std::uint64_t sz = 0;
                    const std::uint64_t fp = computeFileFingerprint(p, sz);
                    const std::string base = std::filesystem::path(p).filename().string();
                    manifest.push_back({p, base, sz, fp});
                    manifest_hash = fnv1aUpdateU64(manifest_hash, sz);
                    manifest_hash = fnv1aUpdateU64(manifest_hash, fp);
                    manifest_hash = fnv1aUpdate(manifest_hash, base.data(), base.size());
                    if (p == model_path) model_idx = static_cast<std::int32_t>(i);
                    if (!mmproj_path.empty() && p == mmproj_path) mmproj_idx = static_cast<std::int32_t>(i);
                    if (!predictor_path.empty() && p == predictor_path) predictor_idx = static_cast<std::int32_t>(i);
                }
                appendU32(wire, kManifestMagic);
                appendU32(wire, kManifestVersion);
                appendU64(wire, manifest_hash);
                appendU32(wire, static_cast<std::uint32_t>(manifest.size()));
                appendU32(wire, static_cast<std::uint32_t>(model_idx));
                appendU32(wire, static_cast<std::uint32_t>(mmproj_idx));
                appendU32(wire, static_cast<std::uint32_t>(predictor_idx));
                for (const auto &entry : manifest)
                {
                    appendStr(wire, entry.root_path);
                    appendStr(wire, entry.basename);
                    appendU64(wire, entry.size_bytes);
                    appendU64(wire, entry.fingerprint);
                }
            }
            catch (const std::exception &e)
            {
                root_ok = 0;
                leader_error = e.what();
            }
        }

        MPI_Bcast(&root_ok, 1, MPI_INT, 0, leaders_comm.comm);
        if (!root_ok)
        {
            std::uint32_t err_len = static_cast<std::uint32_t>(leader_error.size());
            MPI_Bcast(&err_len, 1, MPI_UINT32_T, 0, leaders_comm.comm);
            if (leader_rank != 0) leader_error.resize(err_len);
            if (err_len > 0)
                MPI_Bcast(leader_error.data(), static_cast<int>(err_len), MPI_CHAR, 0, leaders_comm.comm);
        }
        else
        {
            std::uint64_t wire_len = static_cast<std::uint64_t>(wire.size());
            MPI_Bcast(&wire_len, 1, MPI_UINT64_T, 0, leaders_comm.comm);
            if (leader_rank != 0) wire.resize(static_cast<std::size_t>(wire_len));
            if (wire_len > 0)
                MPI_Bcast(wire.data(), static_cast<int>(wire_len), MPI_BYTE, 0, leaders_comm.comm);

            if (leader_rank != 0)
            {
                ByteReader r{wire.data(), wire.size(), 0u};
                const auto magic = r.readPod<std::uint32_t>();
                const auto ver = r.readPod<std::uint32_t>();
                if (magic != kManifestMagic || ver != kManifestVersion)
                    throw std::runtime_error("ModelFileScatter: manifest protocol mismatch");
                manifest_hash = r.readPod<std::uint64_t>();
                const auto count = r.readPod<std::uint32_t>();
                model_idx = static_cast<std::int32_t>(r.readPod<std::uint32_t>());
                mmproj_idx = static_cast<std::int32_t>(r.readPod<std::uint32_t>());
                predictor_idx = static_cast<std::int32_t>(r.readPod<std::uint32_t>());
                manifest.reserve(count);
                for (std::uint32_t i = 0; i < count; ++i)
                {
                    ModelFileScatterEntry e;
                    e.root_path = r.readStr();
                    e.basename = r.readStr();
                    e.size_bytes = r.readPod<std::uint64_t>();
                    e.fingerprint = r.readPod<std::uint64_t>();
                    manifest.push_back(std::move(e));
                }
            }

            summary.files_checked = manifest.size();
            const std::string manifest_hex = hexU64(manifest_hash);

            // 3. Each peer host leader resolves destination paths and verifies local files.
            std::vector<std::string> dest_paths(manifest.size());
            std::vector<int> need_file(manifest.size(), 0);
            if (leader_rank == 0)
            {
                for (std::size_t i = 0; i < manifest.size(); ++i)
                    dest_paths[i] = manifest[i].root_path;
            }
            else
            {
                bool all_present_at_root_path = !options.force_cache_dir_on_peers;
                for (std::size_t i = 0; all_present_at_root_path && i < manifest.size(); ++i)
                {
                    if (!isFileVerifiedLocally(manifest[i].root_path,
                                               manifest[i].size_bytes,
                                               manifest[i].fingerprint))
                    {
                        all_present_at_root_path = false;
                        break;
                    }
                }
                if (all_present_at_root_path)
                {
                    for (std::size_t i = 0; i < manifest.size(); ++i)
                    {
                        dest_paths[i] = manifest[i].root_path;
                        need_file[i] = 0;
                    }
                }
                else
                {
                    // Decide one consistent local directory strategy per group of splits so
                    // ModelLoader::loadSplitFiles() finds every split in the same directory.
                    const std::filesystem::path root_model_dir =
                        std::filesystem::path(manifest[static_cast<std::size_t>(std::max(0, model_idx))].root_path)
                            .parent_path();
                    const bool use_explicit_cache = !options.cache_dir.empty();
                    const bool root_dir_writable = !use_explicit_cache &&
                        isDirectoryWritableOrCreatable(root_model_dir);
                    const std::filesystem::path fallback_dir =
                        std::filesystem::path(use_explicit_cache ? options.cache_dir : defaultScatterCacheRoot()) /
                        manifest_hex;

                    for (std::size_t i = 0; i < manifest.size(); ++i)
                    {
                        const std::filesystem::path src_parent =
                            std::filesystem::path(manifest[i].root_path).parent_path();
                        if (root_dir_writable && isDirectoryWritableOrCreatable(src_parent))
                        {
                            dest_paths[i] = manifest[i].root_path;
                        }
                        else
                        {
                            const std::string parent_str = src_parent.string();
                            const std::string parent_hex = hexU64(
                                fnv1aUpdate(kFNVOffsetBasis, parent_str.data(), parent_str.size()));
                            dest_paths[i] = (fallback_dir / parent_hex / manifest[i].basename).string();
                        }
                        need_file[i] = isFileVerifiedLocally(
                                           dest_paths[i], manifest[i].size_bytes, manifest[i].fingerprint)
                                           ? 0
                                           : 1;
                    }
                }
            }

            // 4. Stream each missing file from leader 0 to only the missing peer host leaders.
            // Double-buffer NVMe read (root) and NVMe write (peers) on dedicated I/O
            // threads overlapped with pipelined 1 MiB MPI chunks so disk I/O and
            // cross-host network transfers run concurrently near hardware ceilings.
            constexpr int kTagScatterBase = 4100;
            constexpr std::size_t kScatterSubChunkBytes = 1024u * 1024u;
            constexpr std::size_t kScatterFlushWindowBytes = 32u * 1024u * 1024u;
            std::array<std::vector<unsigned char>, 2> ring_bufs;
            char local_hostname[256]{};
            if (::gethostname(local_hostname, sizeof(local_hostname) - 1u) != 0)
                local_hostname[0] = '\0';
            local_hostname[sizeof(local_hostname) - 1u] = '\0';
            const std::string host_hex = hexU64(
                fnv1aUpdate(kFNVOffsetBasis, local_hostname, std::strlen(local_hostname)));
            int all_transfers_ok = 1;
            for (std::size_t i = 0; i < manifest.size(); ++i)
            {
                const int local_need = need_file[i];
                int peer_need_count = 0;
                MPI_Allreduce(&local_need, &peer_need_count, 1, MPI_INT, MPI_SUM, leaders_comm.comm);
                if (peer_need_count == 0)
                    continue;

                const bool participate = (leader_rank == 0) || (local_need != 0);
                ScopedComm file_comm;
                MPI_Comm_split(leaders_comm.comm, participate ? 0 : MPI_UNDEFINED, leader_rank, &file_comm.comm);
                if (!participate)
                    continue;

                int file_comm_rank = 0;
                int file_comm_size = 0;
                MPI_Comm_rank(file_comm.comm, &file_comm_rank);
                MPI_Comm_size(file_comm.comm, &file_comm_size);

                for (auto &buf : ring_bufs)
                {
                    if (buf.size() < chunk_bytes)
                        buf.resize(chunk_bytes);
                }

                const auto &entry = manifest[i];
                const double total_gib = static_cast<double>(entry.size_bytes) / (1024.0 * 1024.0 * 1024.0);
                if (file_comm_rank == 0)
                {
                    LOG_INFO("[ModelFileScatter] Scattering " << entry.basename << " ("
                             << std::fixed << std::setprecision(2) << total_gib
                             << " GiB) to " << peer_need_count << " peer host(s)...");
                }

                int step_ok = 1;
                std::string step_err;
                ScopedFD src_fd;
                ScopedFD dst_fd;
                std::string part_path;
                try
                {
                    if (file_comm_rank == 0)
                    {
                        src_fd.fd = ::open(entry.root_path.c_str(), O_RDONLY | O_CLOEXEC);
                        if (src_fd.fd < 0)
                            throw std::runtime_error("open source failed: " + std::string(std::strerror(errno)));
#ifdef __linux__
                        (void)::posix_fadvise(src_fd.fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
                    }
                    else
                    {
                        const std::filesystem::path dst_p(dest_paths[i]);
                        if (!dst_p.parent_path().empty())
                            std::filesystem::create_directories(dst_p.parent_path());
                        const auto nonce = static_cast<std::uint64_t>(
                            std::chrono::steady_clock::now().time_since_epoch().count());
                        part_path = dest_paths[i] + ".part." + host_hex +
                                    ".r" + std::to_string(world_rank) +
                                    ".p" + std::to_string(::getpid()) +
                                    "." + hexU64(nonce ^ static_cast<std::uint64_t>(i));
                        dst_fd.fd = ::open(part_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
                        if (dst_fd.fd < 0)
                            throw std::runtime_error("open dest failed (" + part_path + "): " +
                                                     std::string(std::strerror(errno)));
#ifdef __linux__
                        if (entry.size_bytes > 0)
                            (void)::posix_fallocate(dst_fd.fd, 0, static_cast<off_t>(entry.size_bytes));
#endif
                    }
                }
                catch (const std::exception &e)
                {
                    step_ok = 0;
                    step_err = e.what();
                }

                int open_ok = 0;
                MPI_Allreduce(&step_ok, &open_ok, 1, MPI_INT, MPI_MIN, file_comm.comm);
                if (!open_ok)
                {
                    if (dst_fd.fd >= 0) { ::close(dst_fd.fd); dst_fd.fd = -1; }
                    if (!part_path.empty()) ::unlink(part_path.c_str());
                    all_transfers_ok = 0;
                    if (leader_error.empty())
                        leader_error = step_err.empty()
                            ? ("ModelFileScatter: failed preparing transfer for " + entry.basename)
                            : step_err;
                    continue;
                }

                auto transferChunkMPI = [&](unsigned char *data, std::size_t n) {
                    if (file_comm_size >= 2 && file_comm_size <= 3 && n > kScatterSubChunkBytes)
                    {
                        // Concurrent 1 MiB eager fragment fanout for 1-2 peer hosts:
                        // keeps every TCP link saturated in parallel below tcp_wmem and
                        // stays well within a single host's NIC egress ceiling.
                        const std::size_t sub_count = (n + kScatterSubChunkBytes - 1u) / kScatterSubChunkBytes;
                        const std::size_t num_peers = static_cast<std::size_t>(file_comm_size - 1);
                        std::vector<MPI_Request> reqs;
                        reqs.reserve(file_comm_rank == 0 ? sub_count * num_peers : sub_count);
                        for (std::size_t s = 0; s < sub_count; ++s)
                        {
                            const std::size_t off = s * kScatterSubChunkBytes;
                            const std::size_t len = std::min(kScatterSubChunkBytes, n - off);
                            const int tag = kTagScatterBase + static_cast<int>(s & 1023u);
                            if (file_comm_rank == 0)
                            {
                                for (int peer = 1; peer < file_comm_size; ++peer)
                                {
                                    MPI_Request req = MPI_REQUEST_NULL;
                                    MPI_Isend(data + off, static_cast<int>(len), MPI_BYTE, peer, tag, file_comm.comm, &req);
                                    reqs.push_back(req);
                                }
                            }
                            else
                            {
                                MPI_Request req = MPI_REQUEST_NULL;
                                MPI_Irecv(data + off, static_cast<int>(len), MPI_BYTE, 0, tag, file_comm.comm, &req);
                                reqs.push_back(req);
                            }
                        }
                        MPI_Waitall(static_cast<int>(reqs.size()), reqs.data(), MPI_STATUSES_IGNORE);
                    }
                    else if (file_comm_size >= 4 && n > kScatterSubChunkBytes)
                    {
                        // Pipelined 1 MiB eager chain (rank 0 -> 1 -> ... -> P-1) for 4+ hosts:
                        // bounds every host to O(1) ingress + egress flows while overlapping
                        // sub-chunk forwarding across hops at full single-flow wire rate.
                        const std::size_t sub_count = (n + kScatterSubChunkBytes - 1u) / kScatterSubChunkBytes;
                        if (file_comm_rank == 0)
                        {
                            std::vector<MPI_Request> reqs(sub_count, MPI_REQUEST_NULL);
                            for (std::size_t s = 0; s < sub_count; ++s)
                            {
                                const std::size_t off = s * kScatterSubChunkBytes;
                                const std::size_t len = std::min(kScatterSubChunkBytes, n - off);
                                const int tag = kTagScatterBase + static_cast<int>(s & 1023u);
                                MPI_Isend(data + off, static_cast<int>(len), MPI_BYTE, 1, tag, file_comm.comm, &reqs[s]);
                            }
                            MPI_Waitall(static_cast<int>(reqs.size()), reqs.data(), MPI_STATUSES_IGNORE);
                        }
                        else if (file_comm_rank == file_comm_size - 1)
                        {
                            std::vector<MPI_Request> reqs(sub_count, MPI_REQUEST_NULL);
                            for (std::size_t s = 0; s < sub_count; ++s)
                            {
                                const std::size_t off = s * kScatterSubChunkBytes;
                                const std::size_t len = std::min(kScatterSubChunkBytes, n - off);
                                const int tag = kTagScatterBase + static_cast<int>(s & 1023u);
                                MPI_Irecv(data + off, static_cast<int>(len), MPI_BYTE, file_comm_rank - 1, tag, file_comm.comm, &reqs[s]);
                            }
                            MPI_Waitall(static_cast<int>(reqs.size()), reqs.data(), MPI_STATUSES_IGNORE);
                        }
                        else
                        {
                            std::vector<MPI_Request> recv_reqs(sub_count, MPI_REQUEST_NULL);
                            std::vector<MPI_Request> send_reqs(sub_count, MPI_REQUEST_NULL);
                            for (std::size_t s = 0; s < sub_count; ++s)
                            {
                                const std::size_t off = s * kScatterSubChunkBytes;
                                const std::size_t len = std::min(kScatterSubChunkBytes, n - off);
                                const int tag = kTagScatterBase + static_cast<int>(s & 1023u);
                                MPI_Irecv(data + off, static_cast<int>(len), MPI_BYTE, file_comm_rank - 1, tag, file_comm.comm, &recv_reqs[s]);
                            }
                            for (std::size_t s = 0; s < sub_count; ++s)
                            {
                                MPI_Wait(&recv_reqs[s], MPI_STATUS_IGNORE);
                                const std::size_t off = s * kScatterSubChunkBytes;
                                const std::size_t len = std::min(kScatterSubChunkBytes, n - off);
                                const int tag = kTagScatterBase + static_cast<int>(s & 1023u);
                                MPI_Isend(data + off, static_cast<int>(len), MPI_BYTE, file_comm_rank + 1, tag, file_comm.comm, &send_reqs[s]);
                            }
                            MPI_Waitall(static_cast<int>(send_reqs.size()), send_reqs.data(), MPI_STATUSES_IGNORE);
                        }
                    }
                    else
                    {
                        MPI_Bcast(data, static_cast<int>(n), MPI_BYTE, 0, file_comm.comm);
                    }
                };

                const auto file_t0 = std::chrono::steady_clock::now();
                auto last_log = file_t0;
                const std::uint64_t total_chunks =
                    (entry.size_bytes + chunk_bytes - 1u) / chunk_bytes;

                if (file_comm_rank == 0 && total_chunks > 0)
                {
                    // Root double-buffered pipeline: background thread prefetches chunk k+1
                    // from local SSD while main thread streams chunk k over MPI.
                    struct ReadRing
                    {
                        std::mutex mu;
                        std::condition_variable cv;
                        std::array<bool, 2> ready{false, false};
                        std::array<std::size_t, 2> len{0, 0};
                        bool abort = false;
                        std::string error;
                    } ring;

                    std::thread reader([&]() {
                        try
                        {
                            std::uint64_t read_off = 0;
                            for (std::uint64_t c = 0; c < total_chunks; ++c)
                            {
                                const int slot = static_cast<int>(c & 1u);
                                const std::size_t n = static_cast<std::size_t>(
                                    std::min<std::uint64_t>(chunk_bytes, entry.size_bytes - read_off));
                                {
                                    std::unique_lock<std::mutex> lk(ring.mu);
                                    ring.cv.wait(lk, [&]() { return !ring.ready[slot] || ring.abort; });
                                    if (ring.abort)
                                        return;
                                }
                                preadAll(src_fd.fd, ring_bufs[slot].data(), n, read_off, entry.root_path);
                                read_off += n;
                                {
                                    std::lock_guard<std::mutex> lk(ring.mu);
                                    ring.len[slot] = n;
                                    ring.ready[slot] = true;
                                }
                                ring.cv.notify_one();
                            }
                        }
                        catch (const std::exception &e)
                        {
                            std::lock_guard<std::mutex> lk(ring.mu);
                            ring.error = e.what();
                            ring.abort = true;
                            ring.cv.notify_all();
                        }
                    });

                    std::uint64_t offset = 0;
                    for (std::uint64_t c = 0; c < total_chunks; ++c)
                    {
                        const int slot = static_cast<int>(c & 1u);
                        const std::size_t n = static_cast<std::size_t>(
                            std::min<std::uint64_t>(chunk_bytes, entry.size_bytes - offset));
                        {
                            std::unique_lock<std::mutex> lk(ring.mu);
                            ring.cv.wait(lk, [&]() { return ring.ready[slot] || ring.abort; });
                            if (ring.abort && !ring.ready[slot])
                            {
                                step_ok = 0;
                                if (step_err.empty()) step_err = ring.error;
                            }
                        }
                        // Always execute the matching MPI transfer so peers never deadlock;
                        // step_ok is checked collectively via MPI_Allreduce before peers commit.
                        transferChunkMPI(ring_bufs[slot].data(), n);
                        {
                            std::lock_guard<std::mutex> lk(ring.mu);
                            ring.ready[slot] = false;
                        }
                        ring.cv.notify_one();

                        offset += n;
                        const auto now = std::chrono::steady_clock::now();
                        const double since_log = std::chrono::duration<double>(now - last_log).count();
                        if (since_log >= 2.0 && offset < entry.size_bytes)
                        {
                            const double elapsed = std::chrono::duration<double>(now - file_t0).count();
                            const double done_gib = static_cast<double>(offset) / (1024.0 * 1024.0 * 1024.0);
                            const double mbps = elapsed > 1e-6
                                ? (static_cast<double>(offset) / (1024.0 * 1024.0)) / elapsed
                                : 0.0;
                            LOG_INFO("[ModelFileScatter]   " << entry.basename << ": "
                                     << std::fixed << std::setprecision(2) << done_gib << " / " << total_gib
                                     << " GiB (" << std::setprecision(1) << mbps << " MB/s)");
                            last_log = now;
                        }
                    }
                    if (reader.joinable()) reader.join();
                    if (!ring.error.empty())
                    {
                        step_ok = 0;
                        if (step_err.empty()) step_err = ring.error;
                    }
                }
                else if (file_comm_rank != 0 && total_chunks > 0)
                {
                    // Peer double-buffered pipeline: main thread receives chunk k+1 over MPI
                    // while background writer thread flushes chunk k to local NVMe.
                    struct WriteRing
                    {
                        std::mutex mu;
                        std::condition_variable cv;
                        std::array<bool, 2> ready{false, false};
                        std::array<std::size_t, 2> len{0, 0};
                        bool abort = false;
                        std::string error;
                    } ring;

                    std::thread writer([&]() {
                        try
                        {
                            std::uint64_t written = 0;
                            std::uint64_t flushed = 0;
                            for (std::uint64_t c = 0; c < total_chunks; ++c)
                            {
                                const int slot = static_cast<int>(c & 1u);
                                std::size_t n = 0;
                                {
                                    std::unique_lock<std::mutex> lk(ring.mu);
                                    ring.cv.wait(lk, [&]() { return ring.ready[slot] || ring.abort; });
                                    if (ring.abort && !ring.ready[slot])
                                        return;
                                    n = ring.len[slot];
                                }
                                writeAll(dst_fd.fd, ring_bufs[slot].data(), n, part_path);
                                written += n;
#ifdef __linux__
                                if (written - flushed >= kScatterFlushWindowBytes)
                                {
                                    // Trigger non-blocking background NVMe writeback so dirty
                                    // pages stream continuously rather than stalling at fdatasync.
                                    (void)::sync_file_range(
                                        dst_fd.fd,
                                        static_cast<off64_t>(flushed),
                                        static_cast<off64_t>(written - flushed),
                                        SYNC_FILE_RANGE_WRITE);
                                    flushed = written;
                                }
#endif
                                {
                                    std::lock_guard<std::mutex> lk(ring.mu);
                                    ring.ready[slot] = false;
                                }
                                ring.cv.notify_one();
                            }
                        }
                        catch (const std::exception &e)
                        {
                            std::lock_guard<std::mutex> lk(ring.mu);
                            ring.error = e.what();
                            ring.abort = true;
                            ring.cv.notify_all();
                        }
                    });

                    std::uint64_t offset = 0;
                    for (std::uint64_t c = 0; c < total_chunks; ++c)
                    {
                        const int slot = static_cast<int>(c & 1u);
                        const std::size_t n = static_cast<std::size_t>(
                            std::min<std::uint64_t>(chunk_bytes, entry.size_bytes - offset));
                        {
                            std::unique_lock<std::mutex> lk(ring.mu);
                            ring.cv.wait(lk, [&]() { return !ring.ready[slot] || ring.abort; });
                        }
                        transferChunkMPI(ring_bufs[slot].data(), n);
                        {
                            std::lock_guard<std::mutex> lk(ring.mu);
                            if (!ring.abort)
                            {
                                ring.len[slot] = n;
                                ring.ready[slot] = true;
                            }
                        }
                        ring.cv.notify_one();
                        offset += n;
                    }
                    if (writer.joinable()) writer.join();
                    if (!ring.error.empty())
                    {
                        step_ok = 0;
                        if (step_err.empty()) step_err = ring.error;
                    }
                }

                if (file_comm_rank != 0 && !step_ok && !part_path.empty())
                {
                    if (dst_fd.fd >= 0) { ::close(dst_fd.fd); dst_fd.fd = -1; }
                    ::unlink(part_path.c_str());
                    part_path.clear();
                }
                if (file_comm_rank != 0 && step_ok)
                {
                    try
                    {
                        if (::fdatasync(dst_fd.fd) != 0)
                            throw std::runtime_error("fdatasync failed on " + part_path + ": " +
                                                     std::strerror(errno));
                        dst_fd.closeNow();
                        if (!isFileVerifiedLocally(part_path, entry.size_bytes, entry.fingerprint))
                            throw std::runtime_error("scattered file fingerprint mismatch on " + part_path);
                    }
                    catch (const std::exception &e)
                    {
                        step_ok = 0;
                        step_err = e.what();
                        if (dst_fd.fd >= 0) { ::close(dst_fd.fd); dst_fd.fd = -1; }
                        if (!part_path.empty())
                        {
                            ::unlink(part_path.c_str());
                            part_path.clear();
                        }
                    }
                }

                // Confirm root and every peer completed transfer & local verification BEFORE
                // any peer commits .part into the persistent cache via rename().
                int transfer_ok = 0;
                MPI_Allreduce(&step_ok, &transfer_ok, 1, MPI_INT, MPI_MIN, file_comm.comm);
                if (!transfer_ok)
                {
                    if (file_comm_rank != 0 && !part_path.empty())
                    {
                        if (dst_fd.fd >= 0) { ::close(dst_fd.fd); dst_fd.fd = -1; }
                        ::unlink(part_path.c_str());
                        part_path.clear();
                    }
                    all_transfers_ok = 0;
                    if (leader_error.empty())
                        leader_error = step_err.empty()
                            ? ("ModelFileScatter: transfer failed for " + entry.basename)
                            : step_err;
                    continue;
                }

                int rename_ok = 1;
                if (file_comm_rank != 0)
                {
                    if (::rename(part_path.c_str(), dest_paths[i].c_str()) != 0)
                    {
                        rename_ok = 0;
                        step_err = "atomic rename failed (" + part_path + " -> " +
                                   dest_paths[i] + "): " + std::strerror(errno);
                        ::unlink(part_path.c_str());
                    }
                }
                int file_ok = 0;
                MPI_Allreduce(&rename_ok, &file_ok, 1, MPI_INT, MPI_MIN, file_comm.comm);
                if (!file_ok)
                {
                    all_transfers_ok = 0;
                    if (leader_error.empty())
                        leader_error = step_err.empty()
                            ? ("ModelFileScatter: commit failed for " + entry.basename)
                            : step_err;
                    continue;
                }

                ++summary.files_transferred;
                summary.bytes_transferred += entry.size_bytes;
                if (file_comm_rank == 0)
                {
                    const double elapsed = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - file_t0).count();
                    const double mbps = elapsed > 1e-6
                        ? (static_cast<double>(entry.size_bytes) / (1024.0 * 1024.0)) / elapsed
                        : 0.0;
                    LOG_INFO("[ModelFileScatter] Scattered " << entry.basename << " ("
                             << std::fixed << std::setprecision(2) << total_gib << " GiB in "
                             << elapsed << "s, " << std::setprecision(1) << mbps << " MB/s)");
                }
            }

            int global_ok = 0;
            MPI_Allreduce(&all_transfers_ok, &global_ok, 1, MPI_INT, MPI_MIN, leaders_comm.comm);
            if (!global_ok)
            {
                if (leader_error.empty())
                    leader_error = "ModelFileScatter: one or more peer hosts failed to receive model files";
            }
            else
            {
                for (std::size_t i = 0; i < manifest.size(); ++i)
                    local_mappings.emplace_back(manifest[i].root_path, dest_paths[i]);
                if (model_idx >= 0) summary.resolved_model_path = dest_paths[static_cast<std::size_t>(model_idx)];
                if (mmproj_idx >= 0) summary.resolved_mmproj_path = dest_paths[static_cast<std::size_t>(mmproj_idx)];
                if (predictor_idx >= 0) summary.resolved_predictor_path = dest_paths[static_cast<std::size_t>(predictor_idx)];
            }
        }
    }

    // 5. Broadcast resolved paths, mappings, and status from each host leader to its intra-node siblings.
    std::vector<std::uint8_t> node_wire;
    int node_ok = leader_error.empty() ? 1 : 0;
    if (is_leader)
    {
        if (!node_ok)
        {
            appendStr(node_wire, leader_error);
        }
        else
        {
            appendStr(node_wire, summary.resolved_model_path);
            appendStr(node_wire, summary.resolved_mmproj_path);
            appendStr(node_wire, summary.resolved_predictor_path);
            appendU64(node_wire, static_cast<std::uint64_t>(summary.files_checked));
            appendU64(node_wire, static_cast<std::uint64_t>(summary.files_transferred));
            appendU64(node_wire, summary.bytes_transferred);
            appendU32(node_wire, static_cast<std::uint32_t>(local_mappings.size()));
            for (const auto &[k, v] : local_mappings)
            {
                appendStr(node_wire, k);
                appendStr(node_wire, v);
            }
        }
    }
    MPI_Bcast(&node_ok, 1, MPI_INT, 0, node_comm.comm);
    std::uint64_t node_wire_len = static_cast<std::uint64_t>(node_wire.size());
    MPI_Bcast(&node_wire_len, 1, MPI_UINT64_T, 0, node_comm.comm);
    if (!is_leader) node_wire.resize(static_cast<std::size_t>(node_wire_len));
    if (node_wire_len > 0)
        MPI_Bcast(node_wire.data(), static_cast<int>(node_wire_len), MPI_BYTE, 0, node_comm.comm);

    if (!node_ok)
    {
        if (!is_leader)
        {
            ByteReader r{node_wire.data(), node_wire.size(), 0u};
            leader_error = r.readStr();
        }
        throw std::runtime_error(leader_error);
    }

    if (!is_leader)
    {
        ByteReader r{node_wire.data(), node_wire.size(), 0u};
        summary.resolved_model_path = r.readStr();
        summary.resolved_mmproj_path = r.readStr();
        summary.resolved_predictor_path = r.readStr();
        summary.files_checked = static_cast<std::size_t>(r.readPod<std::uint64_t>());
        summary.files_transferred = static_cast<std::size_t>(r.readPod<std::uint64_t>());
        summary.bytes_transferred = r.readPod<std::uint64_t>();
        const auto map_count = r.readPod<std::uint32_t>();
        local_mappings.reserve(map_count);
        for (std::uint32_t i = 0; i < map_count; ++i)
        {
            auto k = r.readStr();
            auto v = r.readStr();
            local_mappings.emplace_back(std::move(k), std::move(v));
        }
    }

    for (const auto &[root_p, local_p] : local_mappings)
        registerLocalPathMapping(root_p, local_p);

    model_path = summary.resolved_model_path;
    mmproj_path = summary.resolved_mmproj_path;
    predictor_path = summary.resolved_predictor_path;
    summary.elapsed_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start_tp).count();

    if (world_rank == 0 && summary.files_transferred == 0 && summary.files_checked > 0)
    {
        LOG_INFO("[ModelFileScatter] All " << summary.files_checked
                 << " model file(s) already verified on all " << leaders_size
                 << " host(s) (0 B transferred, "
                 << std::fixed << std::setprecision(1) << summary.elapsed_seconds * 1000.0 << " ms)");
    }
    return summary;
}

ModelFileScatterSummary ModelFileScatter::ensureLocalModelFiles(
    const std::shared_ptr<IMPIContext> &mpi_ctx,
    OrchestrationConfig &config)
{
    ModelFileScatterOptions opts;
    opts.enabled = (config.scatter_weights != ModelWeightScatterMode::Off);
    opts.cache_dir = config.scatter_cache_dir;

    std::string model_p = config.model_path;
    std::string mmproj_p = config.mmproj_path;
    std::string pred_p = config.shared_predictor ? config.shared_predictor->path() : std::string{};

    if (!mpi_ctx)
        return {};

    auto summary = ensureLocalModelFiles(mpi_ctx->communicator(), model_p, mmproj_p, pred_p, opts);
    if (summary.ran)
    {
        config.model_path = summary.resolved_model_path;
        config.mmproj_path = summary.resolved_mmproj_path;
        if (config.shared_predictor && !summary.resolved_predictor_path.empty())
            config.shared_predictor = SharedPredictorGGUFSource(summary.resolved_predictor_path);
    }
    return summary;
}

} // namespace llaminar2
