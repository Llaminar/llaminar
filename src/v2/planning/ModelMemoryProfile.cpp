/**
 * @file ModelMemoryProfile.cpp
 * @brief Builds and serializes compact model weight inventories for placement planning.
 *
 * The memory profile keeps the planning layer independent of loaded Tensor objects
 * and concrete model architecture headers. Architecture-specific geometry extraction,
 * validation, and binary wire encoding are dispatched through PlanningGeometryCodecRegistry.
 * Wire decoding bounds all extents before allocating and consumes the complete
 * payload, so a stale or malformed directory cannot become an admitted model.
 */
#include "planning/ModelMemoryProfile.h"
#include "execution/mtp/MTPLearnedBlockCount.h"
#include "loaders/ModelContext.h"
#include "loaders/ModelLoader.h"
#include "models/ModelRegistrations.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <mutex>
#include <regex>
#include <stdexcept>
#include <string_view>

namespace llaminar2
{
    namespace
    {
        struct CodecRegistryState
        {
            std::mutex mutex;
            std::vector<std::shared_ptr<const IPlanningGeometryCodec>> codecs;
        };

        CodecRegistryState &codecRegistry()
        {
            static CodecRegistryState state;
            return state;
        }

        /** @brief Stable marker preceding every serialized memory profile. */
        constexpr uint32_t kProfileWireMagic = 0x4C4D5032U; // "LMP2"
        /** @brief Current profile layout (version 9: tagged registry-dispatched model geometry payload). */
        constexpr uint32_t kProfileWireVersion = 9U;

        std::string ggufTypeToString(GGUFTensorType type)
        {
            switch (type)
            {
            case GGUFTensorType::F32:
                return "F32";
            case GGUFTensorType::F16:
                return "F16";
            case GGUFTensorType::Q4_0:
                return "Q4_0";
            case GGUFTensorType::Q4_1:
                return "Q4_1";
            case GGUFTensorType::Q5_0:
                return "Q5_0";
            case GGUFTensorType::Q5_1:
                return "Q5_1";
            case GGUFTensorType::Q8_0:
                return "Q8_0";
            case GGUFTensorType::Q2_K:
                return "Q2_K";
            case GGUFTensorType::Q3_K:
                return "Q3_K";
            case GGUFTensorType::Q4_K:
                return "Q4_K";
            case GGUFTensorType::Q5_K:
                return "Q5_K";
            case GGUFTensorType::Q6_K:
                return "Q6_K";
            case GGUFTensorType::Q8_K:
                return "Q8_K";
            case GGUFTensorType::IQ2_XXS:
                return "IQ2_XXS";
            case GGUFTensorType::IQ2_XS:
                return "IQ2_XS";
            case GGUFTensorType::IQ3_XXS:
                return "IQ3_XXS";
            case GGUFTensorType::IQ1_S:
                return "IQ1_S";
            case GGUFTensorType::IQ4_NL:
                return "IQ4_NL";
            case GGUFTensorType::IQ3_S:
                return "IQ3_S";
            case GGUFTensorType::IQ2_S:
                return "IQ2_S";
            case GGUFTensorType::IQ4_XS:
                return "IQ4_XS";
            case GGUFTensorType::IQ1_M:
                return "IQ1_M";
            case GGUFTensorType::MXFP4:
                return "MXFP4";
            case GGUFTensorType::Q2_0:
                return "Q2_0";
            case GGUFTensorType::BF16:
                return "BF16";
            case GGUFTensorType::I32:
                return "I32";
            default:
                return "UNKNOWN";
            }
        }

        int parseLayerIndex(const std::string &tensor_name)
        {
            static const std::regex layer_regex(R"((?:blk|layers?)\.(\d+)\.)");
            std::smatch match;
            if (std::regex_search(tensor_name, match, layer_regex))
            {
                return std::stoi(match[1].str());
            }
            return -1;
        }

        size_t computeElements(const std::vector<uint64_t> &dimensions)
        {
            if (dimensions.empty())
                return 0;
            size_t result = 1;
            for (auto d : dimensions)
            {
                result *= static_cast<size_t>(d);
            }
            return result;
        }

        bool isRoutedExpertParent(std::string_view name)
        {
            return name.ends_with(".ffn_gate_exps.weight") ||
                   name.ends_with(".ffn_up_exps.weight") ||
                   name.ends_with(".ffn_down_exps.weight");
        }

        size_t logicalMatrixK(const GGUFTensorInfo &tensor, int expert_count)
        {
            if (tensor.dimensions.empty())
                return 0u;
            if (!isRoutedExpertParent(tensor.name))
                return static_cast<size_t>(tensor.dimensions.back());

            if (tensor.dimensions.size() != 3u || expert_count <= 0 ||
                tensor.dimensions[0] == 0u || tensor.dimensions[1] == 0u ||
                tensor.dimensions[2] != static_cast<uint64_t>(expert_count))
            {
                throw std::invalid_argument(
                    "Routed expert tensor has invalid [K, N, experts] geometry: " +
                    tensor.name);
            }
            return static_cast<size_t>(tensor.dimensions[0]);
        }

        int firstPositiveMetadataInt(
            const GGUFModel &model,
            const std::vector<std::string> &keys)
        {
            for (const auto &key : keys)
            {
                const auto it = model.metadata.find(key);
                if (it == model.metadata.end())
                    continue;
                const uint64_t value = it->second.asUInt64();
                if (value > 0)
                    return static_cast<int>(value);
            }
            return 0;
        }

        size_t addNativeBytes(size_t total, size_t bytes)
        {
            if (bytes > std::numeric_limits<size_t>::max() - total)
                throw std::overflow_error("Model native source byte total overflows");
            return total + bytes;
        }

        void appendNativeTensor(ModelMemoryProfile &profile, const GGUFTensorInfo &tensor)
        {
            TensorSizeInfo info;
            info.name = tensor.name;
            if (tensor.size_bytes > std::numeric_limits<size_t>::max())
                throw std::overflow_error("Model native source extent exceeds host byte geometry");
            info.native_bytes = static_cast<size_t>(tensor.size_bytes);
            info.quant_type = ggufTypeToString(tensor.type);
            info.elements = computeElements(tensor.dimensions);
            info.K = logicalMatrixK(tensor, profile.expert_count);
            info.layer_index = parseLayerIndex(tensor.name);
            profile.total_native_bytes = addNativeBytes(profile.total_native_bytes, info.native_bytes);
            profile.tensors.push_back(std::move(info));
        }

        template <typename T>
        void writeVal(std::vector<uint8_t> &buf, T value)
        {
            const auto *p = reinterpret_cast<const uint8_t *>(&value);
            buf.insert(buf.end(), p, p + sizeof(T));
        }

        void writeStr(std::vector<uint8_t> &buf, const std::string &s)
        {
            if (s.size() > std::numeric_limits<uint32_t>::max())
                throw std::length_error("ModelMemoryProfile string exceeds wire capacity");
            writeVal<uint32_t>(buf, static_cast<uint32_t>(s.size()));
            buf.insert(buf.end(), s.begin(), s.end());
        }

        template <typename T>
        T readVal(const uint8_t *&ptr, const uint8_t *end)
        {
            if (static_cast<size_t>(end - ptr) < sizeof(T))
                throw std::runtime_error("ModelMemoryProfile deserialization: buffer underflow");
            T v;
            std::memcpy(&v, ptr, sizeof(T));
            ptr += sizeof(T);
            return v;
        }

        std::string readStr(const uint8_t *&ptr, const uint8_t *end)
        {
            const uint32_t len = readVal<uint32_t>(ptr, end);
            if (static_cast<size_t>(end - ptr) < len)
                throw std::runtime_error("ModelMemoryProfile deserialization: string buffer underflow");
            std::string s(reinterpret_cast<const char *>(ptr), len);
            ptr += len;
            return s;
        }
    } // namespace

    // =========================================================================
    // PlanningGeometryCodecRegistry
    // =========================================================================

    void PlanningGeometryCodecRegistry::registerCodec(
        std::shared_ptr<const IPlanningGeometryCodec> codec)
    {
        if (!codec || !codec->architectureName() || codec->architectureName()[0] == '\0')
            throw std::invalid_argument("PlanningGeometryCodecRegistry requires a valid named codec");
        auto &reg = codecRegistry();
        std::lock_guard<std::mutex> lock(reg.mutex);
        const std::string tag = codec->architectureName();
        for (auto &existing : reg.codecs)
        {
            if (tag == existing->architectureName())
            {
                existing = std::move(codec);
                return;
            }
        }
        reg.codecs.push_back(std::move(codec));
    }

    std::shared_ptr<const IPlanningGeometryCodec> PlanningGeometryCodecRegistry::findForArchitecture(
        const std::string &architecture)
    {
        registerBuiltinModels();
        std::vector<std::shared_ptr<const IPlanningGeometryCodec>> snapshot;
        {
            auto &reg = codecRegistry();
            std::lock_guard<std::mutex> lock(reg.mutex);
            snapshot = reg.codecs;
        }
        for (const auto &codec : snapshot)
        {
            if (codec->matchesArchitecture(architecture))
                return codec;
        }
        return nullptr;
    }

    std::shared_ptr<const IPlanningGeometryCodec> PlanningGeometryCodecRegistry::findByTag(
        const std::string &tag)
    {
        registerBuiltinModels();
        auto &reg = codecRegistry();
        std::lock_guard<std::mutex> lock(reg.mutex);
        for (const auto &codec : reg.codecs)
        {
            if (tag == codec->architectureName())
                return codec;
        }
        return nullptr;
    }

    // =========================================================================
    // ModelMemoryProfile Queries & Construction
    // =========================================================================

    std::size_t ModelMemoryProfile::sparseQueryProgramCount() const
    {
        if (!model_geometry)
            return 1u;
        return model_geometry->sparseQueryProgramCount(mainLayerCount());
    }

    std::size_t ModelMemoryProfile::sparseLayerCount(int first_layer, int last_layer) const
    {
        if (!model_geometry)
            return 0u;
        return model_geometry->sparseLayerCount(first_layer, last_layer, totalLayerCount());
    }

    int ModelMemoryProfile::mainLayerCount() const
    {
        bool separate_mtp_blocks = model_geometry && model_geometry->hasSeparatePredictorLayers();
        if (!separate_mtp_blocks && !model_geometry && !architecture.empty())
        {
            if (const auto codec = PlanningGeometryCodecRegistry::findForArchitecture(architecture))
                separate_mtp_blocks = codec->hasSeparatePredictorLayersWithoutGeometry();
        }
        if (n_layers < 0 || mtp_layer_count < 0 || (!separate_mtp_blocks && mtp_layer_count > n_layers))
            throw std::invalid_argument("Model layer counts are inconsistent");
        return separate_mtp_blocks ? n_layers : n_layers - mtp_layer_count;
    }

    int ModelMemoryProfile::totalLayerCount() const
    {
        const int main = mainLayerCount();
        if (mtp_layer_count > std::numeric_limits<int>::max() - main)
            throw std::overflow_error("Model total layer count exceeds integer geometry");
        return main + mtp_layer_count;
    }

    ModelMemoryProfile ModelMemoryProfile::fromGGUF(const GGUFModel &model)
    {
        ModelMemoryProfile profile;
        profile.architecture = model.architecture;

        const auto codec = PlanningGeometryCodecRegistry::findForArchitecture(model.architecture);
        const bool handled_scalars = codec && codec->populateFromGGUF(model, profile);

        if (!handled_scalars)
        {
            profile.n_layers = static_cast<int>(model.block_count);
            profile.d_model = static_cast<int>(model.embedding_length);
            profile.n_heads = static_cast<int>(model.head_count);
            profile.n_kv_heads = static_cast<int>(model.head_count_kv);
            profile.vocab_size = static_cast<int>(model.vocab_size);
            profile.max_seq_len = static_cast<int>(model.context_length);
            profile.expert_count = firstPositiveMetadataInt(
                model, {model.architecture + ".expert_count"});
            profile.expert_used_count = firstPositiveMetadataInt(
                model, {model.architecture + ".expert_used_count"});
            profile.expert_feed_forward_length = firstPositiveMetadataInt(
                model, {model.architecture + ".expert_feed_forward_length"});
            profile.expert_shared_feed_forward_length = firstPositiveMetadataInt(
                model, {model.architecture + ".expert_shared_feed_forward_length"});
            // Count real directory-inferred predictors exactly as graph discovery does.
            profile.mtp_layer_count = mtpLearnedBlockCount(model);
            profile.full_attention_interval = firstPositiveMetadataInt(
                model, {model.architecture + ".full_attention_interval"});
            profile.rope_dimension_count = firstPositiveMetadataInt(
                model, {model.architecture + ".rope.dimension_count"});
            profile.gdn_conv_kernel_size = firstPositiveMetadataInt(
                model, {model.architecture + ".ssm.conv_kernel"});
            profile.gdn_state_size = firstPositiveMetadataInt(
                model, {model.architecture + ".ssm.state_size"});
            profile.gdn_inner_size = firstPositiveMetadataInt(
                model, {model.architecture + ".ssm.inner_size"});
            profile.gdn_group_count = firstPositiveMetadataInt(
                model, {model.architecture + ".ssm.group_count"});
            profile.gdn_time_step_rank = firstPositiveMetadataInt(
                model, {model.architecture + ".ssm.time_step_rank"});

            if (model.key_length > 0)
            {
                profile.head_dim = static_cast<int>(model.key_length);
            }
            else if (model.head_count > 0)
            {
                profile.head_dim = static_cast<int>(model.embedding_length / model.head_count);
            }

            profile.d_ff = static_cast<int>(ggufFeedForwardLength(model));
            if (profile.d_ff == 0)
                profile.d_ff = profile.d_model * 4;

            if (codec)
                codec->finalizeFromGGUF(model, profile);
        }

        // Build tensor inventory
        profile.total_native_bytes = 0;
        profile.tensors.reserve(model.tensors.size());
        for (const auto &tensor : model.tensors)
            appendNativeTensor(profile, tensor);

        return profile;
    }

    ModelMemoryProfile ModelMemoryProfile::fromGGUF(
        const GGUFModel &main,
        const GGUFModel &predictor,
        SharedPredictorMaterialization materialization,
        bool predictor_repack_q4_0)
    {
        if (materialization != SharedPredictorMaterialization::Active &&
            materialization != SharedPredictorMaterialization::Inactive)
            throw std::invalid_argument("Unknown shared predictor materialization policy");

        const auto codec = PlanningGeometryCodecRegistry::findForArchitecture(main.architecture);
        if (!codec)
            throw std::invalid_argument(
                "Shared predictor sidecar requires a registered planning geometry codec for architecture: " +
                main.architecture);

        auto profile = fromGGUF(main);
        codec->applySidecarPredictor(
            main,
            predictor,
            materialization,
            predictor_repack_q4_0,
            profile,
            [&](const GGUFTensorInfo &tensor) { appendNativeTensor(profile, tensor); });
        return profile;
    }

    ModelMemoryProfile ModelMemoryProfile::fromOriginalModelContext(const IModelContext &context)
    {
        const auto *original = dynamic_cast<const ModelContext *>(&context);
        if (!original || !context.ggufDirectory() ||
            context.ggufDirectory() != original->concreteLoader().ggufDirectory())
            throw std::invalid_argument("Shared expert TP requires its original sealed GGUF model context");
        return fromLoader(original->concreteLoader());
    }

    ModelMemoryProfile ModelMemoryProfile::fromLoader(const ModelLoader &loader)
    {
        if (loader.drafterManifest() &&
            loader.predictorMaterialization() == SharedPredictorMaterialization::Active)
            throw std::invalid_argument("Active drafter requires paired memory planning");
        if (const auto *predictor = loader.ggufPredictorDirectory())
        {
            if (!loader.predictorManifest() && !loader.nemoChonkPredictorManifest())
                throw std::invalid_argument("External predictor requires its authenticated source manifest");
            return fromGGUF(loader.getModel(), *predictor, loader.predictorMaterialization(),
                            loader.predictorRepackQ4_0());
        }
        if (loader.predictorManifest() || loader.nemoChonkPredictorManifest())
            throw std::invalid_argument("Predictor manifest has no original directory");
        return fromGGUF(loader.getModel());
    }

    size_t ModelMemoryProfile::weightBytesForLayers(int first_layer, int last_layer) const
    {
        size_t total = 0;
        for (const auto &t : tensors)
        {
            if (t.layer_index >= first_layer && t.layer_index <= last_layer)
            {
                total = addNativeBytes(total, t.native_bytes);
            }
        }
        return total;
    }

    size_t ModelMemoryProfile::embeddingBytes() const
    {
        for (const auto &t : tensors)
        {
            if (t.name == "token_embd.weight" || t.name == "embed_tokens.weight" ||
                t.name == "model.embed_tokens.weight")
            {
                return t.native_bytes;
            }
        }
        return 0;
    }

    size_t ModelMemoryProfile::lmHeadBytes() const
    {
        for (const auto &t : tensors)
        {
            if (t.name == "output.weight" || t.name.find("lm_head") != std::string::npos)
            {
                return t.native_bytes;
            }
        }
        return embeddingBytes();
    }

    size_t ModelMemoryProfile::normBytes() const
    {
        size_t total = 0;
        for (const auto &t : tensors)
        {
            if (t.layer_index == -1 &&
                (t.name.find("norm") != std::string::npos ||
                 t.name.find("ln_") != std::string::npos))
            {
                total = addNativeBytes(total, t.native_bytes);
            }
        }
        return total;
    }

    size_t ModelMemoryProfile::layerWeightBytes(int layer) const
    {
        size_t total = 0;
        for (const auto &t : tensors)
        {
            if (t.layer_index == layer)
            {
                total = addNativeBytes(total, t.native_bytes);
            }
        }
        return total;
    }

    // =========================================================================
    // ModelMemoryProfile::serialize / deserialize (Version 9 tagged codec wire)
    // =========================================================================

    std::vector<uint8_t> ModelMemoryProfile::serialize() const
    {
        std::shared_ptr<const IPlanningGeometryCodec> geom_codec;
        if (model_geometry)
        {
            const char *raw_tag = model_geometry->architectureName();
            const std::string tag = raw_tag ? raw_tag : "";
            geom_codec = PlanningGeometryCodecRegistry::findByTag(tag);
            if (!geom_codec)
                throw std::runtime_error(
                    "ModelMemoryProfile serialization: no registered planning geometry codec for tag '" + tag + "'");
            if (!geom_codec->matchesArchitecture(architecture))
                throw std::runtime_error(
                    "ModelMemoryProfile serialization: geometry tag '" + tag +
                    "' disagrees with profile architecture '" + architecture + "'");
            model_geometry->validate(*this);
        }
        else if (const auto arch_codec = PlanningGeometryCodecRegistry::findForArchitecture(architecture))
        {
            arch_codec->validateWithoutGeometry(*this);
        }

        if (tensors.size() > std::numeric_limits<uint32_t>::max())
            throw std::length_error("ModelMemoryProfile tensor inventory exceeds wire capacity");
        std::vector<uint8_t> buf;
        buf.reserve(4096);

        writeVal<uint32_t>(buf, kProfileWireMagic);
        writeVal<uint32_t>(buf, kProfileWireVersion);

        // Common scalar fields
        writeStr(buf, architecture);
        writeVal<int32_t>(buf, n_layers);
        writeVal<int32_t>(buf, d_model);
        writeVal<int32_t>(buf, d_ff);
        writeVal<int32_t>(buf, n_heads);
        writeVal<int32_t>(buf, n_kv_heads);
        writeVal<int32_t>(buf, head_dim);
        writeVal<int32_t>(buf, rope_dimension_count);
        writeVal<int32_t>(buf, vocab_size);
        writeVal<int32_t>(buf, max_seq_len);
        writeVal<int32_t>(buf, expert_count);
        writeVal<int32_t>(buf, expert_used_count);
        writeVal<int32_t>(buf, expert_feed_forward_length);
        writeVal<int32_t>(buf, expert_shared_feed_forward_length);
        writeVal<int32_t>(buf, mtp_layer_count);
        writeVal<int32_t>(buf, full_attention_interval);
        writeVal<int32_t>(buf, gdn_conv_kernel_size);
        writeVal<int32_t>(buf, gdn_state_size);
        writeVal<int32_t>(buf, gdn_inner_size);
        writeVal<int32_t>(buf, gdn_group_count);
        writeVal<int32_t>(buf, gdn_time_step_rank);
        writeVal<uint64_t>(buf, total_native_bytes);

        // Tagged model-owned planning geometry payload
        writeVal<uint8_t>(buf, model_geometry ? 1u : 0u);
        if (model_geometry)
        {
            const std::string tag = geom_codec->architectureName();
            const std::vector<uint8_t> payload = geom_codec->serialize(*model_geometry);
            if (payload.size() > std::numeric_limits<uint32_t>::max())
                throw std::length_error("ModelMemoryProfile geometry payload exceeds wire capacity");
            writeStr(buf, tag);
            writeVal<uint32_t>(buf, static_cast<uint32_t>(payload.size()));
            buf.insert(buf.end(), payload.begin(), payload.end());
        }

        // Tensor inventory
        writeVal<uint32_t>(buf, static_cast<uint32_t>(tensors.size()));
        for (const auto &t : tensors)
        {
            writeStr(buf, t.name);
            writeVal<uint64_t>(buf, t.native_bytes);
            writeStr(buf, t.quant_type);
            writeVal<uint64_t>(buf, t.elements);
            writeVal<uint64_t>(buf, t.K);
            writeVal<int32_t>(buf, t.layer_index);
        }

        return buf;
    }

    ModelMemoryProfile ModelMemoryProfile::deserialize(const uint8_t *data, size_t size)
    {
        if (!data || size < 2 * sizeof(uint32_t))
            throw std::runtime_error("ModelMemoryProfile deserialization: missing header");
        ModelMemoryProfile p;
        const uint8_t *ptr = data;
        const uint8_t *end = data + size;

        const uint32_t magic = readVal<uint32_t>(ptr, end);
        if (magic != kProfileWireMagic)
        {
            throw std::runtime_error(
                "ModelMemoryProfile deserialization: invalid wire-format magic");
        }
        const uint32_t version = readVal<uint32_t>(ptr, end);
        if (version != kProfileWireVersion)
        {
            throw std::runtime_error(
                "ModelMemoryProfile deserialization: unsupported wire-format version " +
                std::to_string(version));
        }

        p.architecture = readStr(ptr, end);
        p.n_layers = readVal<int32_t>(ptr, end);
        p.d_model = readVal<int32_t>(ptr, end);
        p.d_ff = readVal<int32_t>(ptr, end);
        p.n_heads = readVal<int32_t>(ptr, end);
        p.n_kv_heads = readVal<int32_t>(ptr, end);
        p.head_dim = readVal<int32_t>(ptr, end);
        p.rope_dimension_count = readVal<int32_t>(ptr, end);
        p.vocab_size = readVal<int32_t>(ptr, end);
        p.max_seq_len = readVal<int32_t>(ptr, end);
        p.expert_count = readVal<int32_t>(ptr, end);
        p.expert_used_count = readVal<int32_t>(ptr, end);
        p.expert_feed_forward_length = readVal<int32_t>(ptr, end);
        p.expert_shared_feed_forward_length = readVal<int32_t>(ptr, end);
        p.mtp_layer_count = readVal<int32_t>(ptr, end);
        p.full_attention_interval = readVal<int32_t>(ptr, end);
        p.gdn_conv_kernel_size = readVal<int32_t>(ptr, end);
        p.gdn_state_size = readVal<int32_t>(ptr, end);
        p.gdn_inner_size = readVal<int32_t>(ptr, end);
        p.gdn_group_count = readVal<int32_t>(ptr, end);
        p.gdn_time_step_rank = readVal<int32_t>(ptr, end);
        p.total_native_bytes = readVal<uint64_t>(ptr, end);

        const auto has_model_geometry = readVal<uint8_t>(ptr, end);
        if (has_model_geometry > 1u)
            throw std::runtime_error("ModelMemoryProfile deserialization: invalid model geometry presence tag");
        if (has_model_geometry == 1u)
        {
            const std::string tag = readStr(ptr, end);
            const uint32_t payload_bytes = readVal<uint32_t>(ptr, end);
            if (static_cast<size_t>(end - ptr) < payload_bytes)
                throw std::runtime_error("ModelMemoryProfile deserialization: truncated model geometry payload");
            const auto codec = PlanningGeometryCodecRegistry::findByTag(tag);
            if (!codec)
                throw std::runtime_error(
                    "ModelMemoryProfile deserialization: unknown planning geometry codec tag '" + tag + "'");
            if (!codec->matchesArchitecture(p.architecture))
                throw std::runtime_error(
                    "ModelMemoryProfile deserialization: geometry tag '" + tag +
                    "' disagrees with profile architecture '" + p.architecture + "'");
            p.model_geometry = codec->deserialize(ptr, payload_bytes, p);
            if (!p.model_geometry)
                throw std::runtime_error("ModelMemoryProfile deserialization: codec returned null geometry");
            ptr += payload_bytes;
            p.model_geometry->validate(p);
        }
        else if (const auto arch_codec = PlanningGeometryCodecRegistry::findForArchitecture(p.architecture))
        {
            arch_codec->validateWithoutGeometry(p);
        }

        const uint32_t n_tensors = readVal<uint32_t>(ptr, end);
        constexpr size_t kMinTensorWireBytes = 2u * sizeof(uint32_t) + 3u * sizeof(uint64_t) + sizeof(int32_t);
        if (static_cast<size_t>(end - ptr) / kMinTensorWireBytes < n_tensors)
            throw std::runtime_error("ModelMemoryProfile deserialization: tensor count exceeds wire payload");
        p.tensors.reserve(n_tensors);
        for (uint32_t i = 0; i < n_tensors; ++i)
        {
            TensorSizeInfo t;
            t.name = readStr(ptr, end);
            t.native_bytes = readVal<uint64_t>(ptr, end);
            t.quant_type = readStr(ptr, end);
            t.elements = readVal<uint64_t>(ptr, end);
            t.K = readVal<uint64_t>(ptr, end);
            t.layer_index = readVal<int32_t>(ptr, end);
            p.tensors.push_back(std::move(t));
        }

        if (ptr != end)
            throw std::runtime_error("ModelMemoryProfile deserialization: trailing wire bytes");

        return p;
    }

} // namespace llaminar2
