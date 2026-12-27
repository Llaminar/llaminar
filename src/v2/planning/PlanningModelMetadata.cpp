/**
 * @file PlanningModelMetadata.cpp
 * @brief Root-only GGUF discovery and authenticated planning-metadata publication.
 *
 * The descriptor wraps the existing ModelMemoryProfile wire format rather than
 * maintaining a second tensor directory. Read, receive allocation and decode
 * each reach the common planning-publication consensus before any rank advances.
 * Selected apply configurations use that same transport and failure lifecycle.
 * These are startup collectives, not host decisions in a captured request loop.
 * Native calibration samples use the same original-coordinate window reader as
 * model preparation. Reads populate the existing final sample owner directly;
 * there is no second matrix-sized reader allocation or retained source parent.
 * Derived role/layer indices retain only source ordinals and canonical enums;
 * tensor metadata and its wire format remain the original profile authority.
 */
#include "planning/PlanningModelMetadata.h"
#include "planning/PlanningPublication.h"
#include "planning/PhysicalMemoryAuthority.h"
#include "execution/mpi_orchestration/IExecutionPlanBuilder.h"
#include "execution/mtp/MTPWeightManifest.h"
#include "execution/moe/MoEExpertShardCohort.h"
#include "loaders/ModelLoader.h"
#include "models/deepseek4/DeepSeekV4DrafterManifest.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDADraftLayer.h"
#include "models/ModelCapabilities.h"
#include "loaders/WeightIdentity.h"
#include "loaders/NativeWeightLoadStaging.h"
#include "tensors/NativeWeightSourceRange.h"
#include "tensors/TensorFactory.h"
#include "utils/MPIContext.h"
#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>

namespace llaminar2
{
    namespace
    {
        constexpr std::array<uint8_t, 4> kDescriptorMagic{'L', 'P', 'M', 1};
        constexpr std::array<uint8_t, 4> kPairedDescriptorMagic{'L', 'P', 'M', 5};
        constexpr size_t kDescriptorHeaderBytes = 8;
        constexpr size_t kPairDigestBytes = 64;
        constexpr size_t kPairWords = 9;
        constexpr size_t kPairHeaderBytes = 4 * kPairWords + kPairDigestBytes;

        /** @brief Whether the target architecture pairs with a target-owned drafter directory. */
        bool pairsBlockDrafter(const ModelMemoryProfile &profile)
        {
            return modelCapabilitiesOf(profile.architecture).predictor_pairing == ModelPredictorPairing::TargetOwnedDrafter;
        }

        /** @brief Project capabilities from the original authenticated source, never guessed from weight names. */
        DrafterPlanningPair describeDrafterPair(const ModelLoader &loader)
        {
            const auto *manifest = loader.drafterManifest();
            const auto artifact = loader.drafterArtifactIdentity();
            const auto origin = loader.drafterOrigin();
            if (!manifest || !artifact || !origin || loader.predictorManifest() || loader.ggufPredictorDirectory())
                throw std::invalid_argument("Planning metadata requires a target with its bound drafter");
            const auto fits = [](const deepseek4::DrafterWeightSource &source) {
                return source.tensor.type == GGUFTensorType::Q8_0 || source.tensor.type == GGUFTensorType::BF16;
            };
            bool cudaContext = fits(manifest->global(manifest->method() == DrafterMethod::LearnedNextN
                ? deepseek4::DrafterGlobalWeight::JointProjection : deepseek4::DrafterGlobalWeight::MainProjection));
            for (std::size_t stage = 0; stage < manifest->stages(); ++stage)
                cudaContext = cudaContext && fits(manifest->stage(stage, deepseek4::DrafterStageWeight::KV));
            return {manifest->method(), *origin, static_cast<std::uint32_t>(manifest->stages()),
                static_cast<std::uint32_t>(manifest->blockSize()), static_cast<std::uint32_t>(manifest->proposalLimit()),
                static_cast<std::uint32_t>(manifest->window()), static_cast<std::uint32_t>(manifest->contextLimit()),
                cudaContext ? 1u : 0u, deepseek4::DSparkCUDADraftLayer::admits(*manifest) ? 1u : 0u, std::string(*artifact)};
        }

        /** @brief Pair fields use the same explicit little-endian integer wire as the main layer count. */
        void writeU32(std::vector<uint8_t> &bytes, size_t offset, std::uint32_t value)
        {
            for (unsigned byte = 0; byte < 4; ++byte) bytes[offset + byte] = static_cast<uint8_t>(value >> (8 * byte));
        }

        /** @brief Decode one integer only after verifying the complete fixed-size header. */
        std::uint32_t readU32(std::span<const uint8_t> bytes, size_t offset)
        {
            std::uint32_t result = 0;
            for (unsigned byte = 0; byte < 4; ++byte) result |= static_cast<std::uint32_t>(bytes[offset + byte]) << (8 * byte);
            return result;
        }
    }

    bool DrafterPlanningPair::validForTarget(int targetContext) const noexcept
    {
        constexpr auto ceiling = static_cast<std::uint32_t>(std::numeric_limits<int>::max());
        return targetContext > 0 && (method == DrafterMethod::DSparkBlock || method == DrafterMethod::LearnedNextN) &&
            (origin == DrafterOrigin::Embedded || origin == DrafterOrigin::External) &&
            cudaContext <= 1 && cudaHalves <= 1 && proposalLimit > 0 && proposalLimit <= ceiling && stages > 0 && stages <= ceiling && blockRows > 0 && window > 0 &&
            contextLimit <= static_cast<std::uint32_t>(targetContext) && blockRows <= contextLimit && window <= contextLimit &&
            window <= ceiling - blockRows && artifactIdentity.size() == kPairDigestBytes &&
            std::ranges::all_of(artifactIdentity, [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
    }

    PlanningTensorIndex::PlanningTensorIndex(ModelMemoryProfile profile):profile_(std::move(profile))
    {
        if(profile_.n_layers<=0)throw std::invalid_argument("Planning source has no positive layer geometry");
        roles_.reserve(profile_.tensors.size());
        for(size_t index=0;index<profile_.tensors.size();++index) {
            const auto &tensor=profile_.tensors[index];roles_.push_back(inferWeightRole(tensor.name));
            first_roles_.try_emplace(roles_.back(),index);names_.try_emplace(tensor.name,index);
            for(size_t dot=tensor.name.find('.');dot!=std::string::npos;dot=tensor.name.find('.',dot+1))
                layer_suffixes_.try_emplace(std::pair{tensor.layer_index,std::string_view(tensor.name).substr(dot)},index);
            if(tensor.layer_index<0)globals_.push_back(index);
            else layers_[tensor.layer_index].push_back(index);
        }
    }

    PlanningClassifiedTensor PlanningTensorIndex::classifiedTensor(size_t index) const
    { return PlanningClassifiedTensor(profile_,index,roles_.at(index)); }

    std::span<const size_t> PlanningTensorIndex::layerTensorIndices(int layer) const
    {
        if(layer<0)throw std::invalid_argument("Planning tensor layer is outside original source");
        const auto found=layers_.find(layer);
        if(found!=layers_.end())return found->second;
        if(layer>=profile_.n_layers)throw std::invalid_argument("Planning tensor layer is outside original source");
        return {};
    }

    std::optional<size_t> PlanningTensorIndex::firstTensorWithRole(WeightRole role) const noexcept
    {
        const auto found=first_roles_.find(role);if(found==first_roles_.end())return std::nullopt;return found->second;
    }

    const TensorSizeInfo *PlanningTensorIndex::findTensor(std::string_view name) const noexcept
    {
        const auto found=names_.find(name);return found==names_.end()?nullptr:&profile_.tensors[found->second];
    }

    void PlanningTensorIndex::requireProfile(const ModelMemoryProfile &profile) const
    { if(&profile!=&profile_)throw std::invalid_argument("Planning source index belongs to another immutable profile"); }

    std::optional<WeightRole> PlanningTensorIndex::roleForOriginal(const TensorSizeInfo &tensor) const noexcept
    {
        const auto view=classifyOriginal(tensor);return view?std::optional<WeightRole>(view->role()):std::nullopt;
    }

    std::optional<PlanningClassifiedTensor> PlanningTensorIndex::classifyOriginal(const TensorSizeInfo &tensor) const noexcept
    {
        const auto begin=reinterpret_cast<std::uintptr_t>(profile_.tensors.data());
        const auto address=reinterpret_cast<std::uintptr_t>(&tensor);
        if(address<begin || (address-begin)%sizeof(TensorSizeInfo)!=0)return std::nullopt;
        const auto index=(address-begin)/sizeof(TensorSizeInfo);
        return index<roles_.size()?std::optional<PlanningClassifiedTensor>(PlanningClassifiedTensor(profile_,index,roles_[index])):std::nullopt;
    }

    const TensorSizeInfo *PlanningTensorIndex::findLayerTensor(int layer,std::string_view suffix) const noexcept
    {
        const auto found=layer_suffixes_.find({layer,suffix});
        return found==layer_suffixes_.end()?nullptr:&profile_.tensors[found->second];
    }

    PlanningModelMetadata::PlanningModelMetadata(ModelMemoryProfile profile,int main_layer_count)
        :source_index_(std::make_shared<const PlanningTensorIndex>(std::move(profile))),main_layer_count_(main_layer_count)
    {
        if(main_layer_count<=0 || main_layer_count>memoryProfile().n_layers)
            throw std::invalid_argument("Planning metadata has an invalid main-layer interval");
        const auto errors=executionModelConfig().validate();
        if(!errors.empty())throw std::invalid_argument("Invalid planning model geometry: "+errors.front());
    }

    PlanningClassifiedTensor PlanningModelMetadata::classifiedTensor(size_t index) const
    { return source_index_->classifiedTensor(index); }

    std::span<const size_t> PlanningModelMetadata::layerTensorIndices(int layer) const
    { return source_index_->layerTensorIndices(layer); }

    bool supportsOriginalRoutedIntermediateShardDegree(
        const PlanningModelMetadata &model, int degree, bool gpu)
    {
        const auto &profile = model.memoryProfile();
        bool has_original_down = false;
        for (std::size_t i = 0; i < profile.tensors.size(); ++i)
        {
            const auto original = model.classifiedTensor(i);
            if (original.role() != WeightRole::MoEExpertDown)
                continue;
            const auto &tensor = original.tensor();
            ExpertWeightFormat format;
            if (const auto *native = native_quantised_formats::forQuantType(tensor.quant_type))
                format = ExpertWeightFormat::nativeQuantised({native->codebook_id, native->is_superblock, true});
            else if (tensor.quant_type == "F32")
                format = ExpertWeightFormat::floating(TensorType::FP32);
            else if (tensor.quant_type == "F16" || tensor.quant_type == "FP16")
                format = ExpertWeightFormat::floating(TensorType::FP16);
            else if (tensor.quant_type == "BF16")
                format = ExpertWeightFormat::floating(TensorType::BF16);
            if (!MoEExpertShardCohort::supportsIntermediateDegree(tensor.K, format, degree, gpu))
                return false;
            has_original_down = true;
        }
        return has_original_down;
    }

    std::optional<size_t> PlanningModelMetadata::firstTensorWithRole(WeightRole role) const noexcept
    { return source_index_->firstTensorWithRole(role); }

    ModelConfig PlanningModelMetadata::executionModelConfig() const
    {
        NativeQuantisedSourceIdentity terminal_head_source;
        // Tensor-directory provenance bounds measured defaults without loading
        // weights or inferring a quantizer from a model filename.
        for (const auto &tensor : memoryProfile().tensors)
            if (tensor.name == "output.weight")
                if (const auto *format = native_quantised_formats::forQuantType(tensor.quant_type))
                    terminal_head_source = {.codebook_id = format->codebook_id,
                        .is_superblock = format->is_superblock, .present = true};
        return {
            .name = memoryProfile().architecture,
            .n_layers = main_layer_count_,
            .n_heads = memoryProfile().n_heads,
            .n_kv_heads = memoryProfile().n_kv_heads,
            .hidden_size = memoryProfile().d_model,
            .intermediate_size = memoryProfile().d_ff,
            .vocab_size = memoryProfile().vocab_size,
            .head_dim = memoryProfile().head_dim,
            .estimated_weight_bytes = memoryProfile().total_native_bytes,
            .terminal_head_source = terminal_head_source,
        };
    }

    PlanningModelMetadata PlanningModelMetadata::fromLoader(const ModelLoader &loader)
    {
        const int layers = mainLayerCountExcludingMTP(
            loader, loader.architecture(), static_cast<int>(loader.blockCount()));
        return PlanningModelMetadata(ModelMemoryProfile::fromLoader(loader), layers);
    }

    PlanningModelMetadata PlanningModelMetadata::fromPairedTarget(const ModelLoader &loader)
    {
        auto pair = describeDrafterPair(loader);
        auto profile = ModelMemoryProfile::fromGGUF(loader.getModel());
        if (!pairsBlockDrafter(profile) || profile.mtp_layer_count != 0 || !pair.validForTarget(profile.max_seq_len))
            throw std::invalid_argument("Drafter planning source is not an unchanged DeepSeek-V4 target and bounded draft");
        const int layers = profile.mainLayerCount();
        PlanningModelMetadata metadata(std::move(profile), layers);
        metadata.drafter_pair_.emplace(std::move(pair));
        return metadata;
    }

    void PlanningModelMetadata::requireOriginalDrafterPair(const ModelLoader &loader) const
    {
        if (!drafter_pair_ || *drafter_pair_ != describeDrafterPair(loader))
            throw std::invalid_argument("Planning drafter source revision or geometry changed before paired admission");
    }

    std::vector<uint8_t> PlanningModelMetadata::serialize() const
    {
        auto payload = memoryProfile().serialize();
        const auto &magic = drafter_pair_ ? kPairedDescriptorMagic : kDescriptorMagic;
        std::vector<uint8_t> bytes(kDescriptorHeaderBytes + (drafter_pair_ ? kPairHeaderBytes : 0));
        std::copy(magic.begin(), magic.end(), bytes.begin());
        writeU32(bytes, 4, static_cast<std::uint32_t>(main_layer_count_));
        if (const auto &pair = drafter_pair_)
        {
            const auto start = kDescriptorHeaderBytes;
            const std::array<std::uint32_t, kPairWords> words{static_cast<std::uint32_t>(pair->method),
                static_cast<std::uint32_t>(pair->origin), pair->stages, pair->blockRows, pair->proposalLimit,
                pair->window, pair->contextLimit, pair->cudaContext, pair->cudaHalves};
            for (size_t i = 0; i < words.size(); ++i) writeU32(bytes, start + 4 * i, words[i]);
            std::copy(pair->artifactIdentity.begin(), pair->artifactIdentity.end(), bytes.begin() + start + 4 * kPairWords);
        }
        bytes.insert(bytes.end(), payload.begin(), payload.end());
        return bytes;
    }

    PlanningModelMetadata PlanningModelMetadata::deserialize(std::span<const uint8_t> bytes)
    {
        if (bytes.size() <= kDescriptorHeaderBytes)
            throw std::runtime_error("Truncated planning model descriptor header");
        const bool paired = std::equal(kPairedDescriptorMagic.begin(), kPairedDescriptorMagic.end(), bytes.begin());
        const auto header = kDescriptorHeaderBytes + (paired ? kPairHeaderBytes : 0);
        if (bytes.size() <= header || (!paired && !std::equal(kDescriptorMagic.begin(), kDescriptorMagic.end(), bytes.begin())))
            throw std::runtime_error("Invalid or stale planning model descriptor header");
        const auto layers = readU32(bytes, 4);
        if (layers > static_cast<uint32_t>(std::numeric_limits<int>::max()))
            throw std::runtime_error("Planning main-layer count exceeds supported geometry");
        PlanningModelMetadata metadata(ModelMemoryProfile::deserialize(bytes.data() + header, bytes.size() - header), static_cast<int>(layers));
        if (paired)
        {
            const auto start = kDescriptorHeaderBytes;
            const auto word = [&](size_t i) { return readU32(bytes, start + 4 * i); };
            if (word(0) > 1 || word(1) > 1 || word(7) > 1 || word(8) > 1) throw std::runtime_error("Planning drafter descriptor has an unknown method or origin");
            DrafterPlanningPair pair{static_cast<DrafterMethod>(word(0)), static_cast<DrafterOrigin>(word(1)), word(2), word(3),
                word(4), word(5), word(6), word(7), word(8), std::string(bytes.begin() + start + 4 * kPairWords, bytes.begin() + header)};
            const auto &profile = metadata.memoryProfile();
            if (!pairsBlockDrafter(profile) || profile.mtp_layer_count != 0 || metadata.mainLayerCount() != profile.mainLayerCount() ||
                !pair.validForTarget(profile.max_seq_len))
                throw std::runtime_error("Planning drafter descriptor has invalid source geometry or identity");
            metadata.drafter_pair_.emplace(std::move(pair));
        }
        return metadata;
    }

    /** @brief One destruction-ordered metadata transaction with stable borrowed addresses. */
    struct PlanningModelSource::Storage
    {
        std::string path;
        std::optional<SharedPredictorGGUFSource> predictor;
        std::shared_ptr<IMPIContext> local_context;
        TensorFactory factory;
        ModelLoader loader;
        PlanningModelMetadata metadata;

        /** @brief Bind process-local metadata infrastructure before reading once. */
        Storage(const std::string &model_path, const std::optional<SharedPredictorGGUFSource> &predictor_source,
            bool predictor_repack_q4_0, PlanningPairPublication publication)
            : path(model_path), predictor(predictor_source), local_context(MPIContextFactory::self()), factory(*local_context),
              loader(&factory), metadata(read(loader, model_path, predictor, predictor_repack_q4_0, publication)) {}

        /** @return Metadata from this exact loader, without touching weight payloads. */
        static PlanningModelMetadata read(ModelLoader &loader, const std::string &path,
            const std::optional<SharedPredictorGGUFSource> &predictor, bool predictor_repack_q4_0,
            PlanningPairPublication publication)
        {
            loader.setUseMmap(false);
            if (!loader.loadModel(path))
                throw std::runtime_error("Cannot read planning metadata from " + path);
            // Startup and the automatic search resolve the one drafter source here.
            // Measurements of the target alone leave an embedded drafter unbound;
            // an explicit one is never dropped.
            if (publication == PlanningPairPublication::IncludeDrafterCapability || predictor)
                loader.bindRequestedDrafter(predictor, SharedPredictorMaterialization::Active, predictor_repack_q4_0);
            loader.sealTensorSources();
            if (publication == PlanningPairPublication::IncludeDrafterCapability && loader.drafterManifest())
                return PlanningModelMetadata::fromPairedTarget(loader);
            return PlanningModelMetadata::fromLoader(loader);
        }
    };

    PlanningModelSource::PlanningModelSource(const std::string &model_path,
        const std::optional<SharedPredictorGGUFSource> &predictor, bool predictor_repack_q4_0,
        PlanningPairPublication publication)
    {
        if (model_path.empty()) throw std::invalid_argument("Planning requires a GGUF model path");
        storage_ = std::make_unique<Storage>(model_path, predictor, predictor_repack_q4_0, publication);
    }
    PlanningModelSource::~PlanningModelSource() = default;
    PlanningModelSource::PlanningModelSource(PlanningModelSource &&) noexcept = default;
    PlanningModelSource &PlanningModelSource::operator=(PlanningModelSource &&) noexcept = default;

    const PlanningModelMetadata &PlanningModelSource::metadata() const
    {
        if (!storage_) throw std::logic_error("Planning model source was moved from");
        return storage_->metadata;
    }
    const ModelLoader &PlanningModelSource::loader() const
    {
        if (!storage_) throw std::logic_error("Planning model source was moved from");
        return storage_->loader;
    }

    ModelLoader &PlanningModelSource::drafterLoader() const
    {
        if (!storage_) throw std::logic_error("Planning model source was moved from");
        (void)storage_->loader.requireActiveDrafterSource();
        return storage_->loader;
    }

    const std::string &PlanningModelSource::path() const
    {
        if (!storage_) throw std::logic_error("Planning model source was moved from");
        return storage_->path;
    }

    const std::optional<SharedPredictorGGUFSource> &PlanningModelSource::predictorSource() const
    {
        if (!storage_) throw std::logic_error("Planning model source was moved from");
        return storage_->predictor;
    }

    PlanningModelSampleGeometry PlanningModelSource::sampleGeometry(const PlanningModelSampleRequest &request) const
    {
        const auto *info = loader().tensorInfo(request.tensor_name);
        if (!info) throw std::invalid_argument("Planning sample tensor is absent: " + request.tensor_name);
        const bool expert = std::holds_alternative<PlanningExpertMatrix>(request.selection);
        if (info->dimensions.size() != (expert ? 3u : 2u))
            throw std::invalid_argument("Planning sample selection does not match the source tensor rank");
        // ModelLoader normalizes ordinary 2-D GGUF weights to [N,K], but keeps
        // routed parent directories in [K,N,experts] order. Do not flatten all
        // experts into N or use the expert count as the inner GEMM dimension.
        size_t n = info->dimensions[expert ? 1 : 0];
        size_t k = info->dimensions[expert ? 0 : 1];
        const size_t block = std::max(size_t{1}, info->getBlockSize());
        const size_t block_bytes = info->getTypeSize();
        if (n == 0 || k == 0 || block_bytes == 0 || k % block != 0)
            throw std::invalid_argument("Planning sample has unsupported native format or unaligned K");
        const auto multiply = [](size_t a, size_t b) {
            if (b && a > std::numeric_limits<size_t>::max() / b)
                throw std::overflow_error("Planning sample source extent overflow");
            return a * b;
        };
        const size_t matrix_bytes = multiply(n, multiply(k / block, block_bytes));
        const size_t directory_bytes = expert ? multiply(matrix_bytes, info->dimensions[2]) : matrix_bytes;
        if (directory_bytes != info->size_bytes)
            throw std::invalid_argument("Planning sample directory extent disagrees with its native geometry");
        const auto requireRange = [](size_t first, size_t last, size_t extent) {
            if (first >= last || last > extent)
                throw std::invalid_argument("Planning sample interval is empty or outside its source");
        };
        std::visit([&](const auto &selection) {
            using Selection = std::decay_t<decltype(selection)>;
            if constexpr (std::is_same_v<Selection, PlanningMatrixRows>)
            {
                requireRange(selection.first, selection.last, n);
                n = selection.last - selection.first;
            }
            else if constexpr (std::is_same_v<Selection, PlanningMatrixColumns>)
            {
                requireRange(selection.first, selection.last, k);
                if (selection.first % block || selection.last % block)
                    throw std::invalid_argument("Planning sample column interval splits a source codebook block");
                k = selection.last - selection.first;
            }
            else if constexpr (std::is_same_v<Selection, PlanningExpertMatrix>)
            {
                if (selection.index >= info->dimensions[2])
                    throw std::invalid_argument("Planning sample expert is outside its source parent");
            }
        }, request.selection);
        if (n > static_cast<size_t>(std::numeric_limits<int>::max()) ||
            k > static_cast<size_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("Planning sample exceeds supported GEMM geometry");
        return {n, k, multiply(n, multiply(k / block, block_bytes))};
    }

    /** @brief Retain the final native sample whose storage carries its own admission lease. */
    struct PlanningLoadedModelSample::Storage final
    {
        std::shared_ptr<TensorBase> matrix;
    };

    PlanningLoadedModelSample::PlanningLoadedModelSample(std::shared_ptr<Storage> storage)
        : storage_(std::move(storage)) {}

    const TensorBase &PlanningLoadedModelSample::tensor() const
    {
        if (!storage_) throw std::logic_error("Loaded planning sample was moved from");
        return *storage_->matrix;
    }

    PlanningLoadedModelSample PlanningLoadedModelSample::allocateReceive(TensorType type,
        PlanningModelSampleGeometry geometry, const std::shared_ptr<PhysicalMemoryAuthority> &memory,
        DeviceId host_device)
    {
        if (!memory || !host_device.is_cpu())
            throw std::invalid_argument("Planning sample reception requires an admitted CPU allocator");
        auto payload = std::make_shared<Storage>();
        const auto allocate = [&]<typename T>(size_t count) {
            return CPUStorageRoot<T>(count, PhysicalMemoryOwner::ModelSourcePayload, host_device,
                CPUStoragePlacement::local(), CPUStorageInitialization::Uninitialized).allocate(memory);
        };
        const std::vector<size_t> shape{geometry.n, geometry.k};
        // Allocation/first touch runs on the rank's affined setup thread. The
        // initialized tensor is the final receive address, not a staging copy.
        if (type == TensorType::FP32) payload->matrix = std::make_shared<FP32Tensor>(
            shape, allocate.template operator()<float>(geometry.n * geometry.k), host_device);
        else if (type == TensorType::FP16) payload->matrix = std::make_shared<FP16Tensor>(
            shape, allocate.template operator()<uint16_t>(geometry.source_bytes / sizeof(uint16_t)), host_device);
        else if (type == TensorType::BF16) payload->matrix = std::make_shared<BF16Tensor>(
            shape, allocate.template operator()<uint16_t>(geometry.source_bytes / sizeof(uint16_t)), host_device);
        else payload->matrix = TensorFactory::adoptQuantizedFinalStorage(
            type, shape, allocate.template operator()<uint8_t>(geometry.source_bytes), host_device);
        if (!payload->matrix || payload->matrix->size_bytes() != geometry.source_bytes)
            throw std::runtime_error("Planning sample receive allocation disagrees with native extent");
        return PlanningLoadedModelSample(std::move(payload));
    }

    void *PlanningLoadedModelSample::receiveData()
    {
        if (!storage_) throw std::logic_error("Planning receive sample was moved from");
        return storage_->matrix->raw_mutable_data();
    }

    PlanningLoadedModelSample PlanningModelSource::loadSample(const PlanningModelSampleRequest &request,
        const std::shared_ptr<PhysicalMemoryAuthority> &memory, DeviceId host_device) const
    {
        const auto geometry = sampleGeometry(request);
        if (!memory || !host_device.is_cpu())
            throw std::invalid_argument("Planning source sampling requires an admitted CPU allocator");
        // Share the original authority's source transaction with every model
        // manager. The final sample survives this scope, but no temporary input
        // allocation escapes it (the reader writes directly to final storage).
        const auto transaction = memory->acquireCPUWeightSourceTransaction(host_device);
        const auto original = storage_->loader.nativeWeightSourceGeometry(request.tensor_name);
        auto result = PlanningLoadedModelSample::allocateReceive(
            original.original_type, geometry, memory, host_device);
        NativeWeightSourceWindow range{
            .rows = geometry.n,
            .columns = geometry.k,
            .native_row_bytes = geometry.source_bytes / geometry.n};
        std::visit([&](const auto &selection) {
            using Selection = std::decay_t<decltype(selection)>;
            if constexpr (std::is_same_v<Selection, PlanningMatrixColumns>)
                range.first_column = selection.first;
            else if constexpr (std::is_same_v<Selection, PlanningExpertMatrix>)
                range.original_expert = selection.index;
            else if constexpr (std::is_same_v<Selection, PlanningMatrixRows>)
                range.first_row = selection.first;
        }, request.selection);
        const auto budget = configuredNativeWeightLoadStagingBudgetBytes();
        const size_t capacity = budget ? std::min(*budget, geometry.source_bytes) : geometry.source_bytes;
        auto destination = std::span<std::byte>(static_cast<std::byte *>(result.receiveData()), geometry.source_bytes);
        forEachNativeWeightSourceWindow(original, range, capacity, [&](const NativeWeightSourceWindow &window) {
            // A complete-row window is contiguous in the final selected matrix.
            // Oversized rows instead write one native-group strip at a time.
            const size_t offset = (window.first_row - range.first_row) * range.native_row_bytes +
                ((window.first_column - range.first_column) / original.native_group_elements) * original.native_group_bytes;
            if (offset > destination.size() || window.nativeBytes() > destination.size() - offset)
                throw std::logic_error("Planning source window exceeds its final native sample");
            storage_->loader.readNativeWeightSourceWindow(request.tensor_name, window,
                destination.subspan(offset, window.nativeBytes()));
        });
        return result;
    }

    size_t maximumGGUFTensorPayloadBytes(const GGUFModel &model)
    {
        uint64_t maximum = 0;
        for (const auto &tensor : model.tensors)
        {
            if (inferWeightRole(tensor.name) == WeightRole::ImmutableRowTable) continue;
            maximum = std::max(maximum, tensor.size_bytes);
        }
        if (maximum == 0)
            throw std::invalid_argument("GPU upload admission requires a nonempty GGUF tensor manifest");
        if (maximum > std::numeric_limits<size_t>::max())
            throw std::overflow_error("Maximum GGUF tensor payload exceeds size_t");
        return static_cast<size_t>(maximum);
    }

    PlanningModelMetadata readPlanningModelMetadata(const std::string &model_path,
        const std::optional<SharedPredictorGGUFSource> &predictor, PlanningPairPublication publication)
    {
        return PlanningModelSource(model_path, predictor, false, publication).metadata();
    }

    PlanningModelMetadata exchangePlanningModelMetadata(
        const std::shared_ptr<IMPIContext> &mpi,
        const std::function<PlanningModelMetadata()> &root_reader)
    {
        std::optional<PlanningModelMetadata> descriptor;
        exchangePlanningArtifact(mpi, PlanningArtifact::ModelMetadata,
            [&] { return root_reader().serialize(); },
            [&](std::span<const uint8_t> payload) {
                descriptor.emplace(PlanningModelMetadata::deserialize(payload));
            });
        return std::move(*descriptor);
    }
}
