/**
 * @file ImagePrefixLogitsRecorder.h
 * @brief Opt-in per-step main-logits capture at selected generated-token positions.
 *
 * This is a diagnostic-only observer for the PR #71 image-prefix follow-up.
 * It reads the **exact main logits row consumed by the device sampling
 * frontier** through the runner's authenticated host logits join
 * (`lastLogits()`, the same publication the KLD canary uses), immediately
 * after `decodeStep()` returned and before the next forward can reuse the
 * logits buffer. It never reads the graph-stable snapshot map: that map
 * reflects the last prefill publication, not the per-step decode row, so a
 * snapshot read at decode positions would be stale by construction.
 *
 * Every recorded row carries a **negative control**: for an unmodified
 * greedy request (temperature 0, no penalties, no MTP), the argmax of the
 * recorded row must equal the sampled token ID that `decodeStep()` returned.
 * A stale row fails that check, so a stale receipt is rejected even when a
 * cold and a warm request write identical bytes. Row identity is carried by
 * the manifest content (position, history length, selected ID, argmax,
 * producer index) and never inferred from file names.
 *
 * The observer is inert without LLAMINAR_IMAGE_PREFIX_LOGITS_DIR. There is
 * no production default change, no graph topology change, no transfer
 * policy change, and no eager surrogate execution.
 */
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace llaminar2
{
namespace detail
{
    /**
     * @brief One recorded row's independent verdict; the driver must treat
     *        `valid` == false as a hard failure, never as a waiver.
     */
    struct ImagePrefixLogitVerdict
    {
        bool recorded = false;          ///< Position was in the requested set.
        std::size_t words = 0;          ///< Complete vocabulary word count.
        int argmax = -1;                ///< Argmax index of the recorded row.
        float argmax_value = 0.0f;      ///< Argmax score of the recorded row.
        int selected_id = -1;           ///< Token ID returned by decodeStep().
        bool argmax_equals_selected = false; ///< Hard negative control.
        bool row_absent = false;        ///< No host row could be joined.
        bool identical_to_previous = false; ///< Same bytes as the prior row.
        bool valid = false;             ///< recorded && argmax_equals_selected.
    };

    /**
     * @brief Env-gated main-logits writer with independent per-row validation.
     * @tparam LogitsProvider Callable `const float*()` returning the exact row
     *         used by the just-completed sampling step.
     * @tparam VocabProvider Callable `int()` returning the complete vocabulary
     *         size for the same row.
     */
    template <class LogitsProvider, class VocabProvider>
    class ImagePrefixLogitsRecorderT
    {
    public:
        ImagePrefixLogitsRecorderT(LogitsProvider provider,
                                   VocabProvider vocab_provider)
            : provider_(std::move(provider)),
              vocab_provider_(std::move(vocab_provider))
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
            if (positions_.empty())
                return;
            output_dir_ = dir;
            (void)std::filesystem::create_directories(output_dir_);
            // One subdirectory per request so sequential questions in one
            // server lifetime never overwrite an earlier request's bytes.
            static std::atomic<unsigned> request_ordinal{0};
            request_dir_ = output_dir_ /
                ("request_" + std::to_string(++request_ordinal));
            (void)std::filesystem::create_directories(request_dir_);
            active_ = true;
        }

        /** @return Whether this recorder owns any requested position. */
        bool active() const { return active_; }

        /**
         * @brief Record and authenticate one sampled position.
         * @param position One-based generated-token position.
         * @param prompt_rows Prompt row count in the input history.
         * @param selected_id The token ID decodeStep() returned for this step.
         * @return Independent verdict; never throws on bad logits.
         */
        ImagePrefixLogitVerdict record(int position, int prompt_rows,
                                       int selected_id)
        {
            ImagePrefixLogitVerdict verdict;
            if (!active_ || positions_.find(position) == positions_.end())
                return verdict;

            const int vocab = vocab_provider_();
            const float *row = provider_();
            if (row == nullptr || vocab <= 0)
            {
                verdict.recorded = true;
                verdict.selected_id = selected_id;
                verdict.row_absent = true;
                verdict.words = static_cast<std::size_t>(vocab);
                appendManifest(position, prompt_rows + position - 1,
                               selected_id, verdict);
                return verdict;
            }

            verdict.recorded = true;
            verdict.words = static_cast<std::size_t>(vocab);
            verdict.selected_id = selected_id;
            const auto best =
                std::max_element(row, row + vocab);
            verdict.argmax = static_cast<int>(best - row);
            verdict.argmax_value = *best;
            verdict.argmax_equals_selected =
                verdict.argmax == selected_id;
            verdict.valid =
                verdict.argmax_equals_selected;

            // The driver computes the authoritative SHA-256 over the raw
            // bytes; this cheap digest only detects repeated rows here.
            const std::string digest = fnv64Digest(row, vocab);
            verdict.identical_to_previous =
                previous_digest_ == digest;
            previous_digest_ = digest;

            const auto path = request_dir_ /
                ("token_" + std::to_string(position) + ".fp32");
            std::ofstream output(path, std::ios::binary | std::ios::trunc);
            if (!output)
            {
                verdict.row_absent = true;
                verdict.valid = false;
            }
            else
            {
                output.write(
                    reinterpret_cast<const char *>(row),
                    static_cast<std::streamsize>(
                        verdict.words * sizeof(float)));
                if (!output)
                {
                    verdict.row_absent = true;
                    verdict.valid = false;
                }
            }
            appendManifest(position, prompt_rows + position - 1,
                           selected_id, verdict);
            return verdict;
        }

        /** @brief True once any recorded row failed its negative control. */
        bool anyInvalid() const { return any_invalid_; }

    private:
        static std::string fnv64Digest(const float *row, int vocab)
        {
            // FNV-1a style 64-bit digest: cheap, deterministic, and enough to
            // detect stale repeated rows without a crypto dependency in the
            // diagnostic header. Full SHA-256 remains the evidence authority
            // and is computed by the driver over the same bytes.
            std::uint64_t hash = 1469598103934665603ULL;
            const auto *bytes =
                reinterpret_cast<const std::byte *>(row);
            for (std::size_t i = 0;
                 i < static_cast<std::size_t>(vocab) * sizeof(float); ++i)
            {
                hash ^= static_cast<std::uint64_t>(bytes[i]);
                hash *= 1099511628211ULL;
            }
            std::ostringstream stream;
            stream << std::hex << hash;
            return stream.str();
        }

        void appendManifest(int position, int history_length,
                            int selected_id,
                            const ImagePrefixLogitVerdict &verdict)
        {
            if (!verdict.recorded)
                return;
            std::ofstream manifest(request_dir_ / "manifest.tsv",
                                   std::ios::app);
            if (!manifest)
                return;
            // Identity is the manifest content; file names are convenience.
            manifest << position << '\t' << history_length << '\t'
                     << selected_id << '\t' << verdict.argmax << '\t'
                     << verdict.argmax_value << '\t' << verdict.words << '\t'
                     << (verdict.row_absent ? "no_row" : "row") << '\t'
                     << (verdict.identical_to_previous ? "identical" : "new")
                     << '\t' << (verdict.valid ? "ok" : "FAIL")
                     << '\n';
            if (!verdict.valid)
                any_invalid_ = true;
        }

        LogitsProvider provider_;
        VocabProvider vocab_provider_;
        bool active_ = false;
        bool any_invalid_ = false;
        std::filesystem::path output_dir_;
        std::filesystem::path request_dir_;
        std::set<int> positions_;
        std::string previous_digest_;
    };
} // namespace detail
} // namespace llaminar2
