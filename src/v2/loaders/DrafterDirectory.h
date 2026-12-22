/**
 * @file DrafterDirectory.h
 * @brief Typed discovery of a speculative drafter packed inside a target GGUF.
 *
 * `scripts/deepseek4/export_drafter_gguf.py` stores a complete drafter directory
 * in the target's own file: each metadata key and tensor name of the standalone
 * drafter GGUF carries the prefix `drafter.`, and `drafter.manifest.*` states the
 * layout version, method and source identity. This file splits that container
 * into its two directories. The target view is identical to the target before
 * packing (same layer count, tensors and metadata); the drafter view is
 * identical to the standalone file. Everything after this point therefore has
 * one path for embedded and external drafters.
 *
 * Discovery reads metadata only. A file name, a bare `mtp.` prefix or a layer
 * count never selects a method.
 */
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace llaminar2
{
struct GGUFModel;

/** @brief How a drafter proposes tokens; the methods share no proposal graph and are never converted. */
enum class DrafterMethod : std::uint8_t
{
    DSparkBlock,  ///< Fixed anchor/noise block with a Markov head (Vision-Exp `mtp.0..2`).
    LearnedNextN, ///< Recurrent learned next-token layer (V4-Flash `mtp.0`).
};

/** @brief Where the one active drafter directory comes from. */
enum class DrafterOrigin : std::uint8_t
{
    Embedded, ///< Inside the target GGUF.
    External, ///< `--mtp-model`; replaces an embedded drafter as a whole.
};

/** @return Stable method name used in manifests, logs and telemetry. */
[[nodiscard]] constexpr std::string_view drafterMethodName(DrafterMethod method) noexcept
{
    return method == DrafterMethod::DSparkBlock ? "dspark" : "nextn";
}

/** @return Stable origin name used in logs and telemetry. */
[[nodiscard]] constexpr std::string_view drafterOriginName(DrafterOrigin origin) noexcept
{
    return origin == DrafterOrigin::Embedded ? "embedded" : "external";
}

/** @brief Which of the two directories of one container a loader presents. */
enum class GGUFDirectoryView : std::uint8_t { Target, EmbeddedDrafter };

/** @brief Parsed `drafter.manifest.*` record of an embedded or exporter-written external drafter. */
struct DrafterArtifactManifest
{
    static constexpr std::uint32_t kVersion = 1;
    /** @brief Evenly spaced rows of each borrowed table covered by targetRowsSha256. */
    static constexpr std::uint64_t kDigestRows = 64;

    DrafterMethod method = DrafterMethod::DSparkBlock;
    std::uint64_t tensorCount = 0;     ///< Exact number of drafter-owned tensors.
    std::string targetRowsSha256;      ///< Digest of BF16 rows of the source checkpoint's embedding, then head.
    std::string sourceRepository;      ///< Provenance; empty if the exporter was not told.
    std::string sourceRevision;        ///< Provenance; empty if the exporter was not told.
};

/**
 * @brief Project the parsed metadata of one file onto the requested directory.
 * @param model Metadata of the first (or only) shard, before architecture extraction.
 * @param view Directory to keep; the other directory's keys are removed.
 * @return The manifest, or nullopt for a file without drafter records.
 * @throws std::invalid_argument For an unknown version or method, an incomplete
 *         record, or a drafter view of a file that embeds none.
 * @details A standalone drafter keeps its own keys: only its manifest is removed.
 */
[[nodiscard]] std::optional<DrafterArtifactManifest> projectDrafterMetadata(GGUFModel &model, GGUFDirectoryView view);

/**
 * @brief Project the merged tensor directory of all shards onto the same view.
 * @param manifest Result of projectDrafterMetadata() for this container.
 * @throws std::invalid_argument If drafter tensors exist without a manifest, or
 *         their number differs from the declared one.
 */
void projectDrafterTensors(GGUFModel &model, GGUFDirectoryView view,
    const std::optional<DrafterArtifactManifest> &manifest, bool embedded);

/** @return Whether this unprojected metadata declares an embedded drafter directory. */
[[nodiscard]] bool declaresEmbeddedDrafter(const GGUFModel &model);
} // namespace llaminar2
