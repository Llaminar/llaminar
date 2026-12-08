/**
 * @file ImagePrefixLogitsRecorder.h
 * @brief Opt-in, env-gated LM_HEAD logits capture at selected generated-token positions.
 *
 * This is a diagnostic-only observer: it reuses the graph-stable snapshot the
 * runner already published for the terminal vocabulary stage and writes the
 * raw FP32 words to disk together with the exact input history length at
 * selection time (prompt rows + position - 1). It does not change graph
 * topology, transfer policy, sampling, or any production default; without
 * LLAMINAR_IMAGE_PREFIX_LOGITS_DIR it is completely inert.
 */
#pragma once

#include <atomic>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>

namespace llaminar2
{
namespace detail
{
    /**
     * @brief Env-gated LM_HEAD logits writer for the image-prefix follow-up.
     * @tparam SnapshotReader Callable `SnapshotInfo(const std::string&)` for
     *        one request-local snapshot (runner.getSnapshotWithShape).
     */
    template <class SnapshotInfo, class SnapshotReader>
    class ImagePrefixLogitsRecorderT
    {
    public:
        explicit ImagePrefixLogitsRecorderT(SnapshotReader reader)
            : reader_(std::move(reader))
        {
            const char *dir = std::getenv("LLAMINAR_IMAGE_PREFIX_LOGITS_DIR");
            const char *steps = std::getenv("LLAMINAR_IMAGE_PREFIX_LOGITS_STEPS");
            if (!dir || !*dir)
                return;
            std::string steps_value = steps ? steps : "9,10,11";
            std::istringstream input(steps_value);
            std::string token;
            while (std::getline(input, token, ','))
            {
                if (!token.empty())
                    positions_.insert(std::stoi(token));
            }
            if (!positions_.empty())
            {
                output_dir_ = dir;
                (void)std::filesystem::create_directories(output_dir_);
                // One subdirectory per request so sequential questions in one
                // server lifetime never overwrite an earlier request's bytes.
                static std::atomic<unsigned> request_ordinal{0};
                request_dir_ = output_dir_ /
                    ("request_" + std::to_string(++request_ordinal));
                (void)std::filesystem::create_directories(request_dir_);
                std::ofstream request_index(
                    output_dir_ / "requests.tsv", std::ios::app);
                request_index << request_ordinal << '\n';
                active_ = true;
            }
        }

        /** @return Whether this recorder owns any requested position. */
        bool active() const { return active_; }

        /**
         * @brief Record one generated-token position's full-vocabulary logits.
         * @param position One-based generated-token position.
         * @param prompt_rows Prompt row count in the input history.
         * @param selected_id The token ID selected from this logit vector.
         * @return Number of FP32 words written, or zero when recorded none.
         */
        std::size_t record(int position, int prompt_rows, int selected_id)
        {
            if (!active_ || positions_.find(position) == positions_.end())
                return 0;
            const auto shot = reader_("LM_HEAD");
            if (!shot || shot.data == nullptr || shot.size == 0)
            {
                throw std::runtime_error(
                    "Image-prefix logits capture: LM_HEAD snapshot missing at position " +
                    std::to_string(position));
            }
            const auto path = request_dir_ /
                ("token_" + std::to_string(position) + ".fp32");
            std::ofstream output(path, std::ios::binary | std::ios::trunc);
            if (!output)
                throw std::runtime_error("Cannot open " + path.string());
            output.write(
                reinterpret_cast<const char *>(shot.data),
                static_cast<std::streamsize>(shot.size * sizeof(float)));
            if (!output)
                throw std::runtime_error("Failed writing " + path.string());
            std::ofstream manifest(
                request_dir_ / "manifest.tsv", std::ios::app);
            if (!manifest)
                throw std::runtime_error("Cannot open manifest.tsv");
            // History length = prompt rows + previously generated rows, which
            // is exactly the input length used to SELECT this token.
            manifest << position << '\t' << prompt_rows + position - 1 << '\t'
                     << selected_id << '\t' << shot.rows << '\t'
                     << shot.cols << '\t' << shot.size << '\n';
            return shot.size;
        }

    private:
        SnapshotReader reader_;
        bool active_ = false;
        std::filesystem::path output_dir_;
        std::filesystem::path request_dir_;
        std::set<int> positions_;
    };
} // namespace detail
} // namespace llaminar2
