/**
 * @file ModelFileScatter.h
 * @brief Automatic root-to-peer model weight and PLE file scattering over MPI.
 *
 * When running across multiple hosts via an MPI hostfile, remote hosts may not
 * share a network filesystem or have the GGUF model/PLE splits pre-staged on
 * local SSD. ModelFileScatter detects missing or mismatched files on peer host
 * leaders (deduplicated per physical host via MPI_COMM_TYPE_SHARED), streams
 * only missing files from rank 0 in bounded 8 MiB chunks into atomic `.part`
 * files with fdatasync + rename, and caches them persistently on local SSD so
 * subsequent runs verify size+head/tail fingerprints and skip transfer in <1 ms.
 */
#pragma once

#include <mpi.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace llaminar2
{
    class IMPIContext;
    struct OrchestrationConfig;

    /** @brief Execution options for root-to-peer model file scattering. */
    struct ModelFileScatterOptions
    {
        bool enabled = true;                          ///< False disables scattering (--scatter-weights off).
        std::string cache_dir;                        ///< Optional local cache directory override (--scatter-cache-dir).
        std::size_t chunk_bytes = 4u * 1024u * 1024u; ///< Streaming chunk size (default 4 MiB, aligned with TCP eager window).
        bool split_by_shared_memory = true;           ///< Deduplicate per physical host via MPI_COMM_TYPE_SHARED.
        bool force_cache_dir_on_peers = false;        ///< Skip root-path verification on peers (for single-host MPI tests).
    };

    /** @brief Metadata entry for one file in the scattered model manifest. */
    struct ModelFileScatterEntry
    {
        std::string root_path;
        std::string basename;
        std::uint64_t size_bytes = 0;
        std::uint64_t fingerprint = 0;
    };

    /** @brief Summary of one collective ensureLocalModelFiles() transaction. */
    struct ModelFileScatterSummary
    {
        bool ran = false;
        std::string resolved_model_path;
        std::string resolved_mmproj_path;
        std::string resolved_predictor_path;
        std::size_t files_checked = 0;
        std::size_t files_transferred = 0;
        std::uint64_t bytes_transferred = 0;
        double elapsed_seconds = 0.0;
    };

    /** @brief Collective root-to-peer GGUF / PLE / mmproj scatter service. */
    class ModelFileScatter final
    {
    public:
        /**
         * @brief Compute a fast deterministic size + head/tail 64 KiB FNV-1a fingerprint.
         * @param path Local regular file path.
         * @param out_size_bytes Receives exact file size in bytes.
         * @return 64-bit content+size fingerprint.
         * @throws std::runtime_error if the file cannot be opened, stat'd, or read.
         */
        static std::uint64_t computeFileFingerprint(const std::string &path,
                                                    std::uint64_t &out_size_bytes);

        /**
         * @brief Check whether a local file exists with the exact expected size and fingerprint.
         */
        static bool isFileVerifiedLocally(const std::string &path,
                                          std::uint64_t expected_size,
                                          std::uint64_t expected_fingerprint) noexcept;

        /**
         * @brief Discover all local files associated with a GGUF model (including multi-part splits,
         *        optional mmproj, and optional shared predictor GGUF).
         */
        static std::vector<std::string> discoverModelFileSet(
            const std::string &model_path,
            const std::string &mmproj_path = {},
            const std::string &predictor_path = {});

        /**
         * @brief Return the default local SSD scatter cache directory without reading raw getenv.
         */
        static std::string defaultScatterCacheRoot();

        /**
         * @brief Register a process-local remapping from a root path to this host's local path.
         */
        static void registerLocalPathMapping(const std::string &root_path,
                                             const std::string &local_path);

        /**
         * @brief Resolve a root path to this host's local scattered path, if remapped.
         */
        static std::string resolveLocalPath(const std::string &root_path);

        /**
         * @brief Clear all registered local path remappings (for unit tests).
         */
        static void clearLocalPathMappings();

        /**
         * @brief Ensure model, split GGUFs/PLE, mmproj, and predictor files exist locally on all hosts.
         *
         * Collective across all ranks of `comm`. Deduplicates disk I/O to one host
         * leader per physical node and transfers only files missing or mismatched
         * on remote hosts. Updates `model_path`, `mmproj_path`, and `predictor_path`
         * in place to the local paths on this host and registers path remappings.
         */
        static ModelFileScatterSummary ensureLocalModelFiles(
            MPI_Comm comm,
            std::string &model_path,
            std::string &mmproj_path,
            std::string &predictor_path,
            const ModelFileScatterOptions &options = {});

        /**
         * @brief Convenience overload operating directly on IMPIContext + OrchestrationConfig.
         */
        static ModelFileScatterSummary ensureLocalModelFiles(
            const std::shared_ptr<IMPIContext> &mpi_ctx,
            OrchestrationConfig &config);
    };
} // namespace llaminar2
