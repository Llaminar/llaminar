/**
 * @file DrafterDirectory.cpp
 * @brief Split one GGUF container into its target and drafter directories, failing closed.
 */
#include "DrafterDirectory.h"

#include "ModelLoader.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace llaminar2
{
namespace
{
constexpr std::string_view kPrefix = "drafter.";
constexpr std::string_view kManifest = "drafter.manifest.";
constexpr std::string_view kArchitecture = "drafter.general.architecture";

/** @brief Reject one malformed drafter record with the offending key. */
void require(bool valid, std::string_view key, std::string_view why)
{
    if (!valid) throw std::invalid_argument("Drafter GGUF: " + std::string(key) + ": " + std::string(why));
}

/** @return One manifest entry, or nullptr if absent. */
const GGUFValue *entry(const GGUFModel &model, std::string_view name)
{
    const auto it = model.metadata.find(std::string(kManifest) + std::string(name));
    return it == model.metadata.end() ? nullptr : &it->second;
}

/** @return One required integer manifest entry. */
std::uint64_t integer(const GGUFModel &model, std::string_view name)
{
    const auto *value = entry(model, name);
    require(value, name, "required manifest entry is missing");
    return value->asUInt64Checked();
}

/** @return One string manifest entry, empty if it is optional and absent. */
std::string text(const GGUFModel &model, std::string_view name, bool required)
{
    const auto *value = entry(model, name);
    require(value || !required, name, "required manifest entry is missing");
    require(!value || value->type == GGUFValueType::STRING, name, "requires a string");
    return value ? value->asString() : std::string{};
}

/** @return The authenticated record; the caller established that at least one manifest key exists. */
DrafterArtifactManifest parse(const GGUFModel &model)
{
    require(integer(model, "version") == DrafterArtifactManifest::kVersion, "manifest.version",
        "unsupported layout version; repack the drafter with this release's exporter");
    DrafterArtifactManifest result;
    const auto method = text(model, "method", true);
    if (method == drafterMethodName(DrafterMethod::DSparkBlock)) result.method = DrafterMethod::DSparkBlock;
    else if (method == drafterMethodName(DrafterMethod::LearnedNextN)) result.method = DrafterMethod::LearnedNextN;
    else require(false, "manifest.method", "unknown method '" + method + "'");
    result.tensorCount = integer(model, "tensor_count");
    require(result.tensorCount > 0, "manifest.tensor_count", "a drafter cannot be empty");
    const auto *borrowed = entry(model, "borrowed_tensors");
    require(borrowed && borrowed->string_array_value == std::vector<std::string>{"token_embd.weight", "output.weight"},
        "manifest.borrowed_tensors", "version 1 borrows exactly token_embd.weight and output.weight");
    if (result.method == DrafterMethod::DSparkBlock)
        require(integer(model, "target_layers_base") == 1, "manifest.target_layers_base", "version 1 uses one-based boundaries");
    result.targetRowsSha256 = text(model, "target_rows_sha256", true);
    require(result.targetRowsSha256.size() == 64 && std::ranges::all_of(result.targetRowsSha256,
        [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); }), "manifest.target_rows_sha256", "is not a SHA-256");
    result.sourceRepository = text(model, "source_repo", false);
    result.sourceRevision = text(model, "source_revision", false);
    return result;
}
} // namespace

bool declaresEmbeddedDrafter(const GGUFModel &model)
{
    return std::ranges::any_of(model.metadata, [](const auto &kv) {
        return kv.first.starts_with(kPrefix) && !kv.first.starts_with(kManifest);
    });
}

std::optional<DrafterArtifactManifest> projectDrafterMetadata(GGUFModel &model, GGUFDirectoryView view)
{
    const bool embedded = declaresEmbeddedDrafter(model);
    const bool recorded = std::ranges::any_of(model.metadata, [](const auto &kv) { return kv.first.starts_with(kManifest); });
    require(view == GGUFDirectoryView::Target || embedded, "manifest", "this file embeds no drafter");
    if (!recorded)
    {
        require(!embedded, "manifest", "drafter metadata has no manifest");
        return std::nullopt;
    }
    require(!embedded || model.metadata.contains(std::string(kArchitecture)), kArchitecture, "required metadata is missing");
    auto manifest = parse(model);
    if (view == GGUFDirectoryView::EmbeddedDrafter)
    {
        // The drafter keeps only container bookkeeping and the target's token
        // space. Its own records then replace target entries of the same name.
        std::map<std::string, GGUFValue> own;
        for (auto &[key, value] : model.metadata)
        {
            if (key.starts_with(kManifest)) continue;
            if (key.starts_with(kPrefix)) own.insert_or_assign(key.substr(kPrefix.size()), std::move(value));
            else if (key.starts_with("split.") || key.starts_with("tokenizer.ggml.") || key == "general.alignment")
                own.try_emplace(key, std::move(value));
        }
        model.metadata = std::move(own);
    }
    else
        std::erase_if(model.metadata, [](const auto &kv) { return kv.first.starts_with(kPrefix); });
    return manifest;
}

void projectDrafterTensors(GGUFModel &model, GGUFDirectoryView view,
    const std::optional<DrafterArtifactManifest> &manifest, bool embedded)
{
    const auto owned = [](const GGUFTensorInfo &tensor) { return tensor.name.starts_with(kPrefix); };
    const auto count = static_cast<std::uint64_t>(std::ranges::count_if(model.tensors, owned));
    if (!embedded)
    {
        require(count == 0, "tensors", "drafter tensors have no drafter metadata");
        require(!manifest || model.tensors.size() == manifest->tensorCount, "manifest.tensor_count",
            "differs from the drafter's tensor directory");
        return;
    }
    require(manifest && count == manifest->tensorCount, "manifest.tensor_count", "differs from the drafter's tensor directory");
    if (view == GGUFDirectoryView::Target) std::erase_if(model.tensors, owned);
    else
    {
        std::erase_if(model.tensors, [&](const auto &tensor) { return !owned(tensor); });
        for (auto &tensor : model.tensors) tensor.name.erase(0, kPrefix.size());
    }
    model.tensor_count = model.tensors.size();
}
} // namespace llaminar2
