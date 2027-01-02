/**
 * @file ModelGenerationPolicy.cpp
 * @brief Revision-owned generation defaults selected by embedded GGUF identity.
 *
 * Architecture describes tensor layout, not post-training policy. Explicit
 * revision identities select the general text presets; task-specific coding or
 * vision recommendations remain explicit client overrides. No filename, API
 * alias, shape heuristic or network access participates in model admission.
 */
#include "ModelGenerationPolicy.h"
#include "ModelCapabilities.h"
#include "../loaders/IModelLoader.h"
#include "../utils/Tokenizer.h"
#include <array>
#include <cctype>
#include <string_view>

namespace llaminar2
{
    namespace
    {
        /** @brief Distinct published generation laws, independent of weight layout. */
        enum class QwenGenerationProfile
        {
            Qwen38FlashNext,
        };

        /** @brief Exact post-trained identity and its required GGUF architecture. */
        struct ProfileIdentity
        {
            std::string_view model;
            std::string_view architecture;
            QwenGenerationProfile profile;
        };

        // Pinned primary-source references and independent numeric expectations
        // live in Test__ModelGenerationPolicy.
        constexpr auto identities = std::to_array<ProfileIdentity>({
            {"qwen3.8-flash-next", "qwen4exp", QwenGenerationProfile::Qwen38FlashNext},
            {"qwen4-35b-a3b", "qwen4exp", QwenGenerationProfile::Qwen38FlashNext},
        });

        /**
         * @brief Canonicalize display-name whitespace/case without loosening identity boundaries.
         * @param text One embedded name, never a filesystem path.
         * @return Lowercase identifier with single hyphens between display-name words.
         */
        std::string normalizeIdentity(std::string_view text)
        {
            std::string result;
            bool separator = false;
            for (unsigned char c : text)
            {
                if (std::isspace(c))
                {
                    separator = !result.empty();
                    continue;
                }
                if (separator) result += '-';
                separator = false;
                result += static_cast<char>(std::tolower(c));
            }
            return result;
        }

        /**
         * @brief Extract only official Qwen repository identities from GGUF provenance.
         * @param url Embedded repository URL.
         * @return Model identifier, or empty for unrelated provenance.
         */
        std::string officialRepositoryIdentity(std::string_view url)
        {
            constexpr std::string_view prefix = "https://huggingface.co/Qwen/";
            if (!url.starts_with(prefix)) return {};
            url.remove_prefix(prefix.size());
            if (url.ends_with('/')) url.remove_suffix(1);
            return std::string(url);
        }

        /**
         * @brief Construct the complete neutral-plus-card sampling recommendation.
         * @param temperature Card's temperature.
         * @param top_p Card's nucleus threshold; all audited cards use top-k 20.
         * @param presence Card's additive presence penalty.
         * @param repetition Card's multiplicative repetition penalty.
         * @return Complete defaults with no frequency/DRY penalty or min-p filtering.
         */
        SamplingParams recommendation(float temperature, float top_p,
                                      float presence, float repetition = 1.0f)
        {
            SamplingParams params;
            params.temperature = temperature;
            params.top_p = top_p;
            params.top_k = 20;
            params.presence_penalty = presence;
            params.repetition_penalty = repetition;
            return params;
        }
    }

    ModelGenerationPolicy ModelGenerationPolicy::fromMetadata(const IModelLoader &loader)
    {
        const auto basename = loader.getString("general.basename");
        const auto size = loader.getString("general.size_label");
        const auto finetune = loader.getString("general.finetune");
        // Prefer the current artifact's identity over its training provenance:
        // a later named revision can still cite an earlier base model.
        const std::array candidates = {
            loader.getString("general.name"), basename,
            basename + "-" + finetune, basename + "-" + size,
            basename + "-" + size + "-" + finetune,
            loader.getString("general.base_model.0.name"),
            officialRepositoryIdentity(loader.getString("general.base_model.0.repo_url")),
            officialRepositoryIdentity(loader.getString("general.repo_url"))};
        const auto architecture = loader.architecture();
        ModelGenerationPolicy result;
        // DeepSeek-V4's prompt format is defined by its Python reference
        // encoder; converter-embedded Jinja ports differ between exporters and
        // in JSON spelling. Thinking defaults on and generation_config.json
        // (temperature 1.0, top_p 1.0) equals the standard SamplingParams.
        if (modelCapabilitiesOf(architecture).chat_template == ModelChatTemplateSource::DeepSeekV4Native)
        {
            result.template_source_ = TemplateSource::DeepSeekV4Native;
            return result;
        }
        // The same holds for DeepSeek-V4.1 (DeepSeekV41ChatEncoding.h names what its embedded template gets wrong).
        if (modelCapabilitiesOf(architecture).chat_template == ModelChatTemplateSource::DeepSeekV41Native)
        {
            result.template_source_ = TemplateSource::DeepSeekV41Native;
            return result;
        }
        if (modelCapabilitiesOf(architecture).chat_template == ModelChatTemplateSource::MistralV15Native)
        {
            result.template_source_ = TemplateSource::MistralV15Native;
            // Captured ordinary GPU sampler requires bounded top_k > 0 for stochastic sampling.
            result.thinking_.temperature = 0.7f;
            result.thinking_.top_p = 0.95f;
            result.thinking_.top_k = 40;
            result.non_thinking_ = result.thinking_;
            return result;
        }
        for (const auto &candidate : candidates)
        {
            const auto identity = normalizeIdentity(candidate);
            for (const auto &entry : identities)
            {
                if (entry.architecture != architecture || entry.model != identity) continue;
                switch (entry.profile)
                {
                case QwenGenerationProfile::Qwen38FlashNext:
                    result.thinking_ = recommendation(1.0f, 0.95f, 0.0f);
                    result.non_thinking_ = recommendation(0.7f, 0.8f, 1.5f);
                    break;
                }
                return result;
            }
        }
        return result;
    }
    void ModelGenerationPolicy::applyChatTemplate(ITokenizer &tokenizer) const
    {
        if (template_source_ == TemplateSource::DeepSeekV4Native)
            tokenizer.setChatTemplate(ChatTemplate::create(ChatTemplateType::DEEPSEEK_V4));
        else if (template_source_ == TemplateSource::DeepSeekV41Native)
            tokenizer.setChatTemplate(ChatTemplate::create(ChatTemplateType::DEEPSEEK_V41));
        else if (template_source_ == TemplateSource::MistralV15Native)
            tokenizer.setChatTemplate(ChatTemplate::create(ChatTemplateType::MISTRAL_V15));
    }

}
