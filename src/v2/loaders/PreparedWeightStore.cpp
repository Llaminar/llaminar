#include "PreparedWeightStore.h"
#include "kernels/deepseek4/DeepSeekV4ProjectionFP8Planes.h"
#include "tensors/PreparedCPUWeightTensor.h"
#include "execution/moe/ExpertShardSourceSelection.h"
#include "loaders/PreparedWeightIdentityContract.h"
#include "planning/PhysicalMemoryAuthority.h"
#include "backends/BackendManager.h"
#include "backends/IBackend.h"
#include "utils/Logger.h"
#include "GPUVramPreflight.h"
#include "transfer/TransferEngine.h"
#include "../tensors/TensorClasses.h"
#include "../tensors/TensorKernels.h"

#include <algorithm>
#include <type_traits>
#include <stdexcept>
#include <limits>
#include <unordered_set>
#include <utility>

/**
 * @file PreparedWeightStore.cpp
 * @brief Implementation of model-owned prepared weight and kernel state storage.
 *
 * The store owns prepared handles for model-weight kernels and provides lookup
 * APIs used by graph stages during execution. It also participates in session
 * cleanup by resetting dynamic kernel state while preserving long-lived packed
 * weights. Real kernel registration also authenticates the sealed floating
 * operand policy before publishing tensor state or an adoptable prepared ref.
 * Adoption and physical weight-plan lowering share one representation identity
 * contract, including normalized intervals and original projection control blocks.
 * CPU packed preparation binds final allocator-rounded storage directly to the
 * persistent owner; borrowed floating sources create no second storage claim.
 */

namespace llaminar2
{
    namespace
    {
        /** @return Whether an owner is legal for persistent prepared weights. */
        bool isPersistentWeightOwner(PhysicalMemoryOwner owner) noexcept
        {
            return owner == PhysicalMemoryOwner::PrimaryModelWeights ||
                   owner == PhysicalMemoryOwner::AdditionalModelWeights ||
                   owner == PhysicalMemoryOwner::RoutedExpertWeights;
        }

        void validateBindingForStore(const WeightBinding &binding, ModelContextId model_id, PreparedWeightKind kind)
        {
            if (binding.binding_id == 0)
                throw std::runtime_error("PreparedWeightStore requires a non-zero binding id");
            if (kind == PreparedWeightKind::None)
                throw std::runtime_error("PreparedWeightStore cannot register PreparedWeightKind::None");
            if (model_id.value != 0 && binding.identity.model_id.value != 0 &&
                binding.identity.model_id != model_id)
            {
                throw std::runtime_error("PreparedWeightStore binding model id mismatch");
            }
        }

        /**
         * @brief Authenticate the complete native source representation before adoption.
         * @param binding Frozen source identity and exact device/slice binding.
         * @param device Physical allocation endpoint being adopted.
         * @param handle Existing model-owned native embedding state.
         * @throws std::runtime_error For stale source/device/geometry/extent ownership.
         * @throws std::invalid_argument For a source without native quantized geometry.
         */
        void validatePreparedEmbeddingHandle(
            const WeightBinding &binding,
            DeviceId device,
            const PreparedEmbeddingHandle *handle)
        {
            if (!binding.tensor)
                throw std::runtime_error(
                    "PreparedWeightStore requires a source tensor for prepared embedding registration");
            if (!handle)
                throw std::runtime_error(
                    "PreparedWeightStore cannot register a null prepared embedding handle");
            if (handle->tensor != binding.tensor)
                throw std::runtime_error(
                    "PreparedWeightStore prepared embedding source tensor mismatch");
            if (handle->device_id != device)
                throw std::runtime_error(
                    "PreparedWeightStore prepared embedding handle device mismatch");
            if (!handle->weights)
                throw std::runtime_error(
                    "PreparedWeightStore cannot register prepared embedding state without owned weights");
            if (handle->weights->device_id != device)
                throw std::runtime_error(
                    "PreparedWeightStore prepared embedding allocation device mismatch");

            const auto expected_layout = NativeEmbeddingLayout::forSource(
                binding.tensor->native_type(), binding.tensor->rows(),
                static_cast<int>(binding.tensor->cols()));
            if (handle->weights->layout != expected_layout ||
                handle->weights->vocab_size != binding.tensor->rows() ||
                handle->weights->d_model != static_cast<int>(binding.tensor->cols()) ||
                handle->weights->vocab_offset > handle->weights->total_vocab ||
                handle->weights->vocab_size >
                    handle->weights->total_vocab - handle->weights->vocab_offset)
                throw std::runtime_error(
                    "PreparedWeightStore native embedding source layout or vocabulary extent mismatch");

            const DeviceId binding_device =
                binding.residency.resident_device.value_or(binding.residency.home_device);
            if (binding_device != device)
                throw std::runtime_error(
                    "PreparedWeightStore prepared embedding binding device mismatch");
        }

        bool samePreparedRef(const PreparedWeightRef &stored, const PreparedWeightRef &requested)
        {
            return stored.model_id == requested.model_id &&
                   stored.binding_id == requested.binding_id &&
                   stored.kind == requested.kind &&
                   stored.device == requested.device;
        }

        bool sameExpertSlabDescriptor(const ExpertSlabDescriptor &stored, const ExpertSlabDescriptor &requested)
        {
            return stored.layer_idx == requested.layer_idx &&
                   stored.role == requested.role &&
                   stored.device == requested.device &&
                   stored.num_experts == requested.num_experts &&
                   stored.rows_per_expert == requested.rows_per_expert &&
                   stored.cols_per_expert == requested.cols_per_expert;
        }

        /** @brief Compare the shared production identity after existing store/source checks. */
        bool compatiblePreparedAdoptionBinding(const WeightBinding &stored, const WeightBinding &requested)
        {
            const auto a = PreparedWeightIdentityContract::fromBinding(stored);
            const auto b = PreparedWeightIdentityContract::fromBinding(requested);
            return a && b && a->compatible(*b);
        }

    }

    PreparedWeightStore::PreparedWeightStore(ModelContextId model_id)
        : model_id_(model_id)
    {
    }

    ModelContextId PreparedWeightStore::modelId() const
    {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        return model_id_;
    }

    bool PreparedWeightStore::bindModelIdIfUnset(ModelContextId model_id)
    {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        if (model_id.value == 0)
            return model_id_.value == 0;
        if (model_id_.value == 0)
        {
            model_id_ = model_id;
            return true;
        }
        return model_id_ == model_id;
    }

    void PreparedWeightStore::installPhysicalMemoryAuthority(
        std::shared_ptr<PhysicalMemoryAuthority> authority)
    {
        if (!authority)
        {
            throw std::invalid_argument(
                "PreparedWeightStore requires a non-null physical-memory authority");
        }
        std::unique_lock<std::shared_mutex> lock(mutex_);
        if (physical_memory_authority_ &&
            physical_memory_authority_.get() != authority.get())
        {
            throw std::logic_error(
                "PreparedWeightStore cannot replace a live physical-memory authority");
        }
        physical_memory_authority_ = std::move(authority);
    }

    std::shared_ptr<PhysicalMemoryAuthority>
    PreparedWeightStore::physicalMemoryAuthority() const
    {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        return physical_memory_authority_;
    }

    PreparedWeightKind PreparedWeightStore::inferPreparedKind(DeviceId device) const
    {
        if (device.is_cuda())
            return PreparedWeightKind::CudaInt8PackedGemm;
        if (device.is_rocm())
            return PreparedWeightKind::RocmInt8PackedGemm;
        return PreparedWeightKind::CpuPackedGemm;
    }

    PreparedWeightRef PreparedWeightStore::makeRef(uint64_t binding_id, PreparedWeightKind kind, DeviceId device) const
    {
        PreparedWeightRef ref;
        ref.model_id = model_id_;
        ref.binding_id = binding_id;
        ref.kind = kind;
        ref.device = device;
        return ref;
    }

    PreparedWeightRef PreparedWeightStore::prepareGemm(
        const WeightBinding &binding)
    {
        return prepareGemm(
            binding,
            PhysicalMemoryOwner::PrimaryModelWeights);
    }

    PreparedWeightRef PreparedWeightStore::prepareGemm(
        const WeightBinding &binding,
        PhysicalMemoryOwner memory_owner)
    {
        if (!isPersistentWeightOwner(memory_owner))
        {
            throw std::invalid_argument(
                "PreparedWeightStore::prepareGemm requires a persistent-weight memory owner");
        }
        if (!binding.tensor)
            throw std::runtime_error("PreparedWeightStore::prepareGemm requires a tensor binding: " + binding.identity.canonical_name);

        const DeviceId device = binding.residency.resident_device.value_or(binding.residency.home_device);
        const PreparedWeightKind kind = inferPreparedKind(device);
        validateBindingForStore(binding, model_id_, kind);

        auto requested_placement = CPUWeightStoragePlacement::local();
        if(binding.joint_source) {
            const auto& selection=*binding.joint_source;
            const auto& member=selection.participant();
            if(device!=DeviceId::cpu() || !binding.projection_ownership ||
               selection.ownership()!=*binding.projection_ownership ||
               selection.layer()!=binding.identity.layer || !selection.contains(binding.identity.expert) ||
               member.domain_name!=binding.identity.overlay_domain ||
               member.world_rank!=binding.identity.overlay_participant_world_rank ||
               member.domain_participant_index!=binding.identity.overlay_participant_index)
                throw std::invalid_argument("CPU joint preparation changed its original source/NUMA member");
            requested_placement=CPUWeightStoragePlacement::onNode(member.address.numa_node);
        }
        // Resolve the requested physical node before the single accounting
        // boundary. Final factory calls receive only this normalized placement;
        // no joint-fragment branch may overwrite its admitted authority.
        auto placement = CPUWeightStoragePlacement::local();
        if (device.is_cpu())
        {
            if (const auto authority = physicalMemoryAuthority())
                placement = CPUWeightStoragePlacement::accounted(authority, device, memory_owner, requested_placement);
            else
                throw std::logic_error("CPU GEMM preparation requires the admitted physical-memory authority");
        }

        using Factory=llaminar::v2::kernels::KernelFactory;
        std::shared_ptr<Factory::PreparedGemmHandle> owned;
        if(binding.joint_source) {
            if(binding.floating_operand_precision!=FloatingActivationOperandPrecision::Native)
                throw std::invalid_argument("CPU joint source requires its original native arithmetic");
            // The existing expert factory owns final floating bytes as well as
            // native packed bytes on the declared NUMA node. Dense GEMM's
            // borrowed floating source is not a fragment placement certificate.
            auto kernel=Factory::prepareExpertGemmLocal(
                std::shared_ptr<const TensorBase>(binding.tensor_owner),device,
                Factory::GemmPreparationKind::AUTO, placement);
            if(kernel) {
                const auto* unpackable=IINT8Unpackable::fromTensor(binding.tensor);
                const auto kind=unpackable && unpackable->vnniFormatInfo()
                    ? Factory::GemmPreparationKind::CPU_PACKED : Factory::GemmPreparationKind::FLOATING_POINT;
                owned=std::make_shared<Factory::PreparedGemmHandle>();
                owned->tensor=binding.tensor;owned->device_id=device;owned->kind=kind;
                owned->variant=static_cast<int>(binding.tensor->native_type());
                owned->prepared_weights=std::make_shared<Factory::PreparedGemmWeights>();
                owned->prepared_weights->kind=kind;
                owned->prepared_weights->owned_kernel=std::move(kernel);
                owned->prepared_weights->kernel=owned->prepared_weights->owned_kernel.get();
            }
        } else {
            owned=Factory::prepareGemmHandleLocal(binding.tensor,device,Factory::GemmPreparationKind::AUTO,
                binding.floating_operand_precision, placement);
        }
        if (!owned)
            throw std::runtime_error("PreparedWeightStore::prepareGemm failed for: " + binding.identity.canonical_name);

        auto ref = makeRef(binding.binding_id, kind, device);
        WeightBinding stored = binding;
        stored.prepared = ref;

        std::unique_lock<std::shared_mutex> lock(mutex_);
        publishGemmEntry(keyFor(ref), Entry{std::move(stored), ref, std::move(owned), memory_owner});
        WeightLifecycleTrace::record(
            WeightLifecycleEventType::RegisterPrepared,
            binding.identity.canonical_name,
            binding.identity.role,
            binding.identity.layer,
            device,
            toString(kind));
        return ref;
    }

    PreparedWeightRef PreparedWeightStore::registerPreparedForTest(
        const WeightBinding &binding,
        PreparedWeightKind kind,
        DeviceId device)
    {
        validateBindingForStore(binding, model_id_, kind);
        auto ref = makeRef(binding.binding_id, kind, device);
        WeightBinding stored = binding;
        stored.prepared = ref;

        std::unique_lock<std::shared_mutex> lock(mutex_);
        publishGemmEntry(keyFor(ref), Entry{std::move(stored), ref, nullptr});
        WeightLifecycleTrace::record(
            WeightLifecycleEventType::RegisterPrepared,
            binding.identity.canonical_name,
            binding.identity.role,
            binding.identity.layer,
            device,
            toString(kind));
        return ref;
    }

    PreparedWeightRef PreparedWeightStore::registerPreparedGemmHandle(
        const WeightBinding &binding,
        PreparedWeightKind kind,
        DeviceId device,
        std::shared_ptr<llaminar::v2::kernels::KernelFactory::PreparedGemmHandle> handle,
        std::optional<PhysicalMemoryOwner> memory_owner,
        std::shared_ptr<const deepseek4::SharedFP8PreparedOwner> sharedFP8,
        std::shared_ptr<const deepseek4::ProjectionFP8PreparedOwner> projectionFP8,
        std::shared_ptr<const deepseek4::ProjectionFP8PreparedOwner> lowRankFP8)
    {
        if (projectionFP8)
        {
            const auto role = deepseek4::ProjectionFP8Identity::parse(binding.identity.canonical_name);
            if (!role || role->layer != binding.identity.layer || sharedFP8 || !device.is_cuda() || !memory_owner ||
                !binding.immutable || !binding.tensor || binding.tensor->native_type() != TensorType::BF16 ||
                !handle || !handle->prepared_weights || !handle->prepared_weights->kernel)
                throw std::invalid_argument("Prepared FP8 projection requires the original immutable CUDA BF16 GEMM");
            projectionFP8->requireBinding(*role, device.ordinal, binding.tensor->rows(), binding.tensor->cols());
        }
        if (lowRankFP8)
        {
            // The rows of Wo-A are the reduction of the Wo-B behind it.
            if (!projectionFP8 || projectionFP8->identity.role != deepseek4::ProjectionFP8Role::OutputB)
                throw std::invalid_argument("Prepared FP8 low-rank projection belongs to the output projection behind it");
            lowRankFP8->requireBinding({projectionFP8->identity.layer, deepseek4::ProjectionFP8Role::OutputA}, device.ordinal,
                projectionFP8->layout.width(), lowRankFP8->layout.width());
        }
        if (memory_owner && !isPersistentWeightOwner(*memory_owner))
            throw std::invalid_argument("Registered prepared GEMM requires an explicit persistent owner");
        if (sharedFP8 && (!device.is_cuda() || !memory_owner || !binding.immutable ||
            !isSharedExpertRole(binding.identity.role)))
            throw std::invalid_argument("Registered shared FP8 requires an immutable CUDA shared expert owner");
        validateBindingForStore(binding, model_id_, kind);
        // A real engine is the arithmetic authority. Reject a contradictory
        // advertised binding before publishing either tensor state or a ref.
        // Metadata-only fixture handles intentionally have no executable kernel.
        if (handle && handle->prepared_weights && handle->prepared_weights->kernel &&
            handle->prepared_weights->kernel->floatingActivationOperandPrecision() !=
                binding.floating_operand_precision)
            throw std::invalid_argument(
                "PreparedWeightStore real GEMM arithmetic differs from its sealed binding: " +
                binding.identity.canonical_name);
        auto ref = makeRef(binding.binding_id, kind, device);
        WeightBinding stored = binding;
        stored.prepared = ref;

        if (stored.tensor)
            stored.tensor->publishPreparedDeviceState();

        std::unique_lock<std::shared_mutex> lock(mutex_);
        publishGemmEntry(keyFor(ref), Entry{std::move(stored), ref, std::move(handle), memory_owner, std::move(sharedFP8), std::move(projectionFP8), std::move(lowRankFP8)});
        WeightLifecycleTrace::record(
            WeightLifecycleEventType::RegisterPrepared,
            binding.identity.canonical_name,
            binding.identity.role,
            binding.identity.layer,
            device,
            toString(kind));
        return ref;
    }

    void PreparedWeightStore::removeGemmMembership(const AdoptionNameKey& name,
        AdoptionTensorKey tensor, PreparedBindingKey key) noexcept
    {
        const auto remove = [&](auto& index, const auto& lookup) {
            const auto found = index.find(lookup);
            if (found == index.end()) return;
            auto& keys = found->second;
            const auto member = std::find(keys.begin(), keys.end(), key);
            if (member != keys.end()) keys.erase(member);
            if (keys.empty()) index.erase(found);
        };
        if (!name.name.empty()) remove(adoption_names_, name);
        if (tensor.tensor) remove(adoption_tensors_, tensor);
    }

    void PreparedWeightStore::publishGemmEntry(PreparedBindingKey key, Entry entry)
    {
        static_assert(std::is_nothrow_move_assignable_v<Entry>);
        const AdoptionNameKey name{entry.binding.identity.canonical_name, key.device};
        const AdoptionTensorKey tensor{entry.binding.tensor, key.device};
        const auto old = entries_.find(key);
        // Copy all potentially allocating old metadata before touching the store.
        const AdoptionNameKey old_name{old == entries_.end() ? std::string{} : old->second.binding.identity.canonical_name, key.device};
        const AdoptionTensorKey old_tensor{old == entries_.end() ? nullptr : old->second.binding.tensor, key.device};
        const AdoptionNameKey absent_name{{}, key.device};
        bool name_added = false, tensor_added = false;
        try {
            if (!name.name.empty()) {
                auto [bucket, inserted] = adoption_names_.try_emplace(name);
                try { bucket->second.push_back(key); }
                catch (...) { if (inserted) adoption_names_.erase(bucket); throw; }
                name_added = true;
            }
            if (tensor.tensor) {
                auto [bucket, inserted] = adoption_tensors_.try_emplace(tensor);
                try { bucket->second.push_back(key); }
                catch (...) { if (inserted) adoption_tensors_.erase(bucket); throw; }
                tensor_added = true;
            }
            // Allocation failure leaves an existing owner untouched; replacing
            // its Entry is noexcept, so both memberships commit together.
            entries_.insert_or_assign(key, std::move(entry));
            mutation_epoch_.fetch_add(1u, std::memory_order_release);
        } catch (...) {
            removeGemmMembership(name_added ? name : absent_name,
                tensor_added ? tensor : AdoptionTensorKey{nullptr, key.device}, key);
            throw;
        }
        removeGemmMembership(old_name, old_tensor, key);
    }

    bool PreparedWeightStore::adoptPreparedGemmForBinding(
        WeightBinding &binding,
        DeviceId device)
    {
        if (!binding.tensor || !binding.prepared.has_value())
            return false;

        std::unique_lock<std::shared_mutex> lock(mutex_);
        const auto exact = entries_.find(keyFor(binding.binding_id, device));
        if (exact != entries_.end())
        {
            const Entry &entry = exact->second;
            const bool same_canonical_name =
                !entry.binding.identity.canonical_name.empty() &&
                entry.binding.identity.canonical_name == binding.identity.canonical_name;
            const bool same_prepared_kind =
                binding.prepared->kind == PreparedWeightKind::None ||
                binding.prepared->kind == entry.ref.kind;
            if (!same_canonical_name ||
                !same_prepared_kind ||
                !compatiblePreparedAdoptionBinding(entry.binding, binding))
            {
                throw std::runtime_error(
                    "PreparedWeightStore stable binding identity collision for " +
                    binding.identity.canonical_name + " on " + device.to_string());
            }

            /*
             * The prepared handle is tensor-affine and may outlive any one
             * graph.  A repeated materialization must therefore consume the
             * store-owned tensor, not publish a new pointer as an informal
             * shadow of the same immutable model value.
             */
            binding.tensor_owner = entry.binding.tensor_owner;
            binding.tensor = entry.binding.tensor;
            binding.prepared = entry.ref;
            if (!binding.tensor)
            {
                throw std::runtime_error(
                    "PreparedWeightStore exact binding has no authoritative source tensor for " +
                    binding.identity.canonical_name + " on " + device.to_string());
            }
            binding.tensor->publishPreparedDeviceState();
            return true;
        }

        const Entry* selected = nullptr;
        const auto consider = [&](const AdoptionKeys& candidates) {
            for (const auto& key : candidates) {
                const auto found = entries_.find(key);
                if (found == entries_.end())
                    throw std::logic_error("Prepared GEMM candidate lost its original entry");
                const auto& entry = found->second;
                if (entry.ref.device != device ||
                    (binding.prepared->kind != PreparedWeightKind::None && binding.prepared->kind != entry.ref.kind) ||
                    !compatiblePreparedAdoptionBinding(entry.binding, binding) ||
                    !entry.owned_handle || !entry.owned_handle->prepared_weights)
                    continue;
                selected = &entry;
                return;
            }
        };
        // Tensor and name are two original ways to identify a candidate, never
        // permission to reuse it: full source/slice/arithmetic checks run above.
        const auto tensor_candidates = adoption_tensors_.find({binding.tensor, device});
        if (tensor_candidates != adoption_tensors_.end()) consider(tensor_candidates->second);
        if (!selected && !binding.identity.canonical_name.empty()) {
            const auto named = adoption_names_.find({binding.identity.canonical_name, device});
            if (named != adoption_names_.end()) consider(named->second);
        }
        if (selected) {
            validateBindingForStore(binding, model_id_, selected->ref.kind);
            WeightBinding stored = binding;
            auto ref = makeRef(binding.binding_id, selected->ref.kind, device);
            stored.prepared = ref;
            if (stored.tensor) stored.tensor->publishPreparedDeviceState();
            // Copy the actual handle/owner before publish can rehash entries_.
            auto handle = selected->owned_handle;
            const auto owner = selected->memory_owner;
            auto sharedFP8 = selected->sharedFP8;
            auto projectionFP8 = selected->projectionFP8;
            auto lowRankFP8 = selected->lowRankFP8;
            publishGemmEntry(keyFor(ref), Entry{std::move(stored), ref, std::move(handle), owner, std::move(sharedFP8), std::move(projectionFP8), std::move(lowRankFP8)});
            return true;
        }

        return false;
    }

    bool PreparedWeightStore::adoptPreparedEmbeddingForBinding(
        WeightBinding &binding,
        DeviceId device)
    {
        if (!binding.tensor)
            return false;

        std::unique_lock<std::shared_mutex> lock(mutex_);
        const auto exact = embedding_entries_.find(
            keyFor(binding.binding_id, device));
        if (exact != embedding_entries_.end())
        {
            const EmbeddingEntry &entry = exact->second;
            const bool same_canonical_name =
                !entry.binding.identity.canonical_name.empty() &&
                entry.binding.identity.canonical_name ==
                    binding.identity.canonical_name;
            if (!same_canonical_name ||
                !compatiblePreparedAdoptionBinding(entry.binding, binding) ||
                !entry.activeHandle())
            {
                throw std::runtime_error(
                    "PreparedWeightStore stable embedding binding identity collision for " +
                    binding.identity.canonical_name + " on " +
                    device.to_string());
            }

            binding.tensor_owner = entry.binding.tensor_owner;
            binding.tensor = entry.binding.tensor;
            binding.prepared = entry.ref;
            binding.tensor->publishPreparedDeviceState();
            return true;
        }

        for (const auto &[id, entry] : embedding_entries_)
        {
            (void)id;
            const PreparedEmbeddingHandle *active_handle = entry.activeHandle();
            if (entry.ref.device != device || !active_handle)
                continue;

            const bool same_tensor = entry.binding.tensor == binding.tensor;
            const bool same_canonical_name =
                !entry.binding.identity.canonical_name.empty() &&
                entry.binding.identity.canonical_name ==
                    binding.identity.canonical_name;
            if ((!same_tensor && !same_canonical_name) ||
                !compatiblePreparedAdoptionBinding(entry.binding, binding))
            {
                continue;
            }

            validateBindingForStore(
                binding,
                model_id_,
                PreparedWeightKind::PreparedEmbedding);

            /*
             * Prepared embedding handles are tensor-affine. Preserve the
             * first model-lifetime tensor as the sole authority when a later
             * graph materialization assigns the same frozen weight a new
             * binding id.
             */
            binding.tensor_owner = entry.binding.tensor_owner;
            binding.tensor = entry.binding.tensor;
            WeightBinding stored = binding;
            auto ref = makeRef(
                binding.binding_id,
                PreparedWeightKind::PreparedEmbedding,
                device);
            stored.prepared = ref;

            auto owned = entry.owned_handle;
            if (!owned)
            {
                owned = std::make_shared<PreparedEmbeddingHandle>();
                owned->tensor = active_handle->tensor;
                owned->device_id = active_handle->device_id;
                owned->weights = active_handle->weights;
            }
            embedding_entries_[keyFor(ref)] = EmbeddingEntry{
                std::move(stored),
                ref,
                std::move(owned),
                nullptr,
            };
            mutation_epoch_.fetch_add(1u, std::memory_order_release);
            binding.prepared = ref;
            binding.tensor->publishPreparedDeviceState();
            return true;
        }

        return false;
    }

    bool PreparedWeightStore::adoptPreparedForBinding(
        WeightBinding &binding,
        DeviceId device)
    {
        if (!binding.prepared.has_value())
            return false;

        switch (binding.prepared->kind)
        {
        case PreparedWeightKind::CpuPackedGemm:
        case PreparedWeightKind::CudaInt8PackedGemm:
        case PreparedWeightKind::RocmInt8PackedGemm:
            return adoptPreparedGemmForBinding(binding, device);
        case PreparedWeightKind::PreparedEmbedding:
            return adoptPreparedEmbeddingForBinding(binding, device);
        case PreparedWeightKind::None:
        case PreparedWeightKind::MoeExpertSlab:
            return false;
        }
        return false;
    }

    OriginalOutputSlice PreparedWeightStore::originalOutputSlice(
        const PreparedWeightRef &ref, const TensorBase &source) const
    {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        const auto found = entries_.find(keyFor(ref));
        if (found == entries_.end() || !samePreparedRef(found->second.ref, ref))
            throw std::invalid_argument("Original output slice requires an exact prepared reference");
        const auto &entry = found->second;
        const auto &binding = entry.binding;
        const auto *handle = entry.activeHandle();
        const auto *kernel = handle && handle->prepared_weights
            ? handle->prepared_weights->kernel : nullptr;
        const auto &slice = binding.slice;
        constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
        if (!binding.immutable || binding.tensor != &source || !kernel ||
            !binding.tensor_owner || binding.tensor_owner.get() != &source ||
            !handle->prepared_weights->owned_kernel ||
            handle->prepared_weights->owned_kernel.get() != kernel ||
            handle->tensor != &source || handle->device_id != ref.device ||
            source.shape().size() != 2 || kernel->get_n() <= 0 || kernel->get_k() <= 0 ||
            slice.source_rows == 0 || slice.source_rows > limit ||
            slice.source_cols == 0 || slice.source_cols > limit ||
            slice.row_count == 0 || slice.row_count > slice.source_rows ||
            slice.row_start > slice.source_rows - slice.row_count ||
            slice.col_start != 0 || slice.col_count != slice.source_cols ||
            slice.expert_start != 0 || slice.expert_count != 0 || !slice.expert_ids.empty() ||
            slice.row_count != static_cast<std::size_t>(kernel->get_n()) ||
            slice.source_cols != static_cast<std::size_t>(kernel->get_k()) ||
            source.rows() != slice.row_count || source.cols() != slice.source_cols)
            throw std::invalid_argument("Original output slice requires a frozen original matrix row interval with complete K");
        const auto *native_source = IINT8Unpackable::fromTensor(&source);
        const auto *format = native_source ? native_source->vnniFormatInfo() : nullptr;
        NativeQuantisedSourceIdentity prepared_source;
        if (!format || !kernel->exportNativeQuantisedSourceIdentity(prepared_source) ||
            !prepared_source.present || prepared_source.codebook_id != format->codebook_id ||
            prepared_source.is_superblock != format->is_superblock)
            throw std::invalid_argument("Original output slice requires matching original native quantized source/prepared format; floating ordinary arithmetic is unsupported");
        // Canonical Factory-to-store publication is the source/payload affinity
        // boundary. Freeze actual owners, not mutable handle/weights wrappers:
        // replacing an index later cannot destroy or substitute this binding.
        return OriginalOutputSlice(handle->prepared_weights->owned_kernel, binding.tensor_owner,
            ref.binding_id, ref.model_id.value, ref.kind, ref.device, static_cast<int>(slice.source_rows), static_cast<int>(slice.row_start),
            kernel->get_n(), kernel->get_k(), prepared_source);
    }

    ITensorGemm *PreparedWeightStore::gemmKernel(const PreparedWeightRef &ref) const
    {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        auto it = entries_.find(keyFor(ref));
        if (it == entries_.end() || !samePreparedRef(it->second.ref, ref))
            return nullptr;
        const auto *handle = it->second.activeHandle();
        if (!handle || !handle->prepared_weights)
            return nullptr;
        // Phase 8: Direct kernel resolution — no KernelFactory delegation.
        return handle->prepared_weights->kernel;
    }

    std::shared_ptr<const deepseek4::SharedFP8PreparedOwner>
    PreparedWeightStore::sharedFP8Lifetime(const PreparedWeightRef &ref) const
    {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        const auto found = entries_.find(keyFor(ref));
        if (found == entries_.end() || !samePreparedRef(found->second.ref, ref)) return {};
        return found->second.sharedFP8;
    }

    std::shared_ptr<const deepseek4::ProjectionFP8PreparedOwner>
    PreparedWeightStore::projectionFP8Lifetime(const PreparedWeightRef &ref) const
    {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        const auto found = entries_.find(keyFor(ref));
        if (found == entries_.end() || !samePreparedRef(found->second.ref, ref)) return {};
        return found->second.projectionFP8;
    }

    std::shared_ptr<const deepseek4::ProjectionFP8PreparedOwner>
    PreparedWeightStore::lowRankFP8Lifetime(const PreparedWeightRef &ref) const
    {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        const auto found = entries_.find(keyFor(ref));
        if (found == entries_.end() || !samePreparedRef(found->second.ref, ref)) return {};
        return found->second.lowRankFP8;
    }

    std::shared_ptr<ITensorGemm> PreparedWeightStore::gemmKernelLifetime(const PreparedWeightRef& ref) const
    {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        const auto found=entries_.find(keyFor(ref));
        if(found==entries_.end() || !samePreparedRef(found->second.ref,ref))return {};
        const auto& handle=found->second.owned_handle;
        if(!handle || !handle->prepared_weights || !handle->prepared_weights->kernel)return {};
        return std::shared_ptr<ITensorGemm>(handle,handle->prepared_weights->kernel);
    }

    struct PreparedWeightStore::LMHeadShadowEntry
    {
        DeviceId device = DeviceId::invalid();
        IBackend *backend = nullptr;
        void *slab_ptr = nullptr;
        std::optional<PhysicalMemoryAllocationLease> memory_lease;
        LMHeadShadowDeviceView view{};

        ~LMHeadShadowEntry()
        {
            if (slab_ptr && backend && device.is_gpu())
            {
                backend->free(slab_ptr, device.gpu_ordinal());
                slab_ptr = nullptr;
            }
            // Release PMA lease strictly after freeing the device allocation.
            memory_lease.reset();
        }
    };

    std::optional<LMHeadShadowDeviceView> PreparedWeightStore::findLMHeadShadow(
        const PreparedWeightRef &ref) const
    {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        const auto it = lm_head_shadows_.find(keyFor(ref));
        if (it == lm_head_shadows_.end() || !it->second || !it->second->view.valid())
            return std::nullopt;
        return it->second->view;
    }

    std::optional<LMHeadShadowDeviceView> PreparedWeightStore::getOrBuildLMHeadShadow(
        const PreparedWeightRef &ref,
        void *stream)
    {
        if (!stream || !ref.device.is_gpu())
            return std::nullopt;

        std::unique_lock<std::shared_mutex> lock(mutex_);
        const auto key = keyFor(ref);
        if (const auto existing = lm_head_shadows_.find(key);
            existing != lm_head_shadows_.end() && existing->second && existing->second->view.valid())
        {
            return existing->second->view;
        }

        const auto entry_it = entries_.find(key);
        if (entry_it == entries_.end() || !samePreparedRef(entry_it->second.ref, ref))
            return std::nullopt;
        const auto *handle = entry_it->second.activeHandle();
        if (!handle || !handle->prepared_weights || !handle->prepared_weights->kernel)
            return std::nullopt;

        auto *provider = dynamic_cast<ILMHeadShadowProvider *>(handle->prepared_weights->kernel);
        if (!provider)
            return std::nullopt;

        const auto source_opt = provider->queryLMHeadShadowSource();
        if (!source_opt.has_value() || !source_opt->eligible())
            return std::nullopt;

        const auto geom = computeLMHeadShadowMemoryGeometry(
            source_opt->N,
            source_opt->K,
            source_opt->native_codebook_id,
            source_opt->native_meta_coded,
            source_opt->superblock_phase);
        if (!geom.valid())
            return std::nullopt;

        IBackend *backend = getBackendFor(ref.device);
        if (!backend)
            return std::nullopt;

        auto shadow = std::make_shared<LMHeadShadowEntry>();
        shadow->device = ref.device;
        shadow->backend = backend;

        if (physical_memory_authority_)
        {
            shadow->memory_lease.emplace(
                physical_memory_authority_->claimNewAllocation(
                    ref.device,
                    PhysicalMemoryOwner::AdditionalModelWeights,
                    geom.total_device_bytes));
        }

        shadow->slab_ptr = backend->allocate(geom.total_device_bytes, ref.device.gpu_ordinal());
        if (!shadow->slab_ptr)
        {
            LOG_ERROR("[PreparedWeightStore] Failed to allocate " << geom.total_device_bytes
                      << " B LMHead shadow slab on " << ref.device.toString());
            return std::nullopt;
        }

        const auto mutable_view = makeLMHeadShadowMutableView(shadow->slab_ptr, *source_opt, geom);
        if (!provider->buildLMHeadShadowWeights(mutable_view, stream))
        {
            LOG_ERROR("[PreparedWeightStore] Failed to build LMHead shadow weights on "
                      << ref.device.toString());
            return std::nullopt;
        }

        shadow->view = mutable_view.asConstView();
        lm_head_shadows_[key] = shadow;
        LOG_INFO("[PreparedWeightStore] Built Track 70 Q4_0_L2opt LMHead shadow slab on "
                 << ref.device.toString() << " (N=" << source_opt->N << ", K=" << source_opt->K
                 << ", cb=" << static_cast<unsigned>(source_opt->native_codebook_id)
                 << ", coded=" << (source_opt->native_meta_coded ? 1 : 0)
                 << ", slab=" << (geom.total_device_bytes / (1024u * 1024u)) << " MiB)");
        return shadow->view;
    }

    std::optional<PreparedWeightRef> PreparedWeightStore::preparedRefForBinding(
        uint64_t binding_id,
        DeviceId device) const
    {
        if (binding_id == 0)
            return std::nullopt;

        std::shared_lock<std::shared_mutex> lock(mutex_);
        const auto key = keyFor(binding_id, device);
        auto it = entries_.find(key);
        auto emb_it = embedding_entries_.find(key);
        if (it != entries_.end() && emb_it != embedding_entries_.end())
            return std::nullopt;
        if (it != entries_.end())
            return it->second.ref;
        if (emb_it != embedding_entries_.end())
            return emb_it->second.ref;

        return std::nullopt;
    }

    std::optional<PreparedWeightRef> PreparedWeightStore::preparedRefForBinding(
        uint64_t binding_id,
        DeviceId device,
        PreparedWeightKind expected_kind) const
    {
        if (binding_id == 0 || expected_kind == PreparedWeightKind::None)
            return std::nullopt;

        std::shared_lock<std::shared_mutex> lock(mutex_);
        const auto key = keyFor(binding_id, device);
        if (expected_kind == PreparedWeightKind::PreparedEmbedding)
        {
            const auto embedding = embedding_entries_.find(key);
            if (embedding == embedding_entries_.end() ||
                embedding->second.ref.kind != expected_kind)
            {
                return std::nullopt;
            }
            return embedding->second.ref;
        }

        const auto gemm = entries_.find(key);
        if (gemm == entries_.end() || gemm->second.ref.kind != expected_kind)
            return std::nullopt;
        return gemm->second.ref;
    }

    ITensorFusedGateUpGemm *PreparedWeightStore::fusedGateUpKernel(
        const PreparedWeightRef &gate_ref,
        const PreparedWeightRef &up_ref) const
    {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        auto gate_it = entries_.find(keyFor(gate_ref));
        auto up_it = entries_.find(keyFor(up_ref));
        if (gate_it == entries_.end() || up_it == entries_.end())
            return nullptr;
        if (!samePreparedRef(gate_it->second.ref, gate_ref) ||
            !samePreparedRef(up_it->second.ref, up_ref))
            return nullptr;
        auto *gate_tensor = gate_it->second.binding.tensor;
        auto *up_tensor = up_it->second.binding.tensor;
        if (!gate_tensor || !up_tensor)
            return nullptr;

        // Phase 8: Check local fused cache first
        FusedCacheKey fkey{
            .gate_binding_id = gate_ref.binding_id,
            .up_binding_id = up_ref.binding_id,
            .gate_device = gate_ref.device,
            .up_device = up_ref.device,
        };
        auto fc_it = fused_cache_.find(fkey);
        if (fc_it != fused_cache_.end())
            return fc_it->second.get();

        auto fused = llaminar::v2::kernels::KernelFactory::createFusedGateUpGemmLocal(
            gate_it->second.activeHandle(), up_it->second.activeHandle(), gate_ref.device);
        if (!fused)
            return nullptr;
        auto *raw = fused.get();
        fused_cache_[fkey] = std::move(fused);
        return raw;
    }

    // =========================================================================
    // Embedding Preparation & Resolution
    // =========================================================================

    PreparedWeightRef PreparedWeightStore::prepareEmbedding(
        const WeightBinding &binding,
        int d_model,
        size_t vocab_offset,
        size_t total_vocab)
    {
        return prepareEmbedding(
            binding,
            d_model,
            vocab_offset,
            total_vocab,
            PhysicalMemoryOwner::PrimaryModelWeights);
    }

    PreparedWeightRef PreparedWeightStore::prepareEmbedding(
        const WeightBinding &binding,
        int d_model,
        size_t vocab_offset,
        size_t total_vocab,
        PhysicalMemoryOwner memory_owner)
    {
        if (!isPersistentWeightOwner(memory_owner))
        {
            throw std::invalid_argument(
                "PreparedWeightStore::prepareEmbedding requires a persistent-weight memory owner");
        }
        if (!binding.tensor)
            throw std::runtime_error("PreparedWeightStore::prepareEmbedding requires a tensor binding: " + binding.identity.canonical_name);

        const DeviceId device = binding.residency.resident_device.value_or(binding.residency.home_device);

        if(device.is_cpu() && binding.prepared && binding.prepared->kind==PreparedWeightKind::CPUResidentTensor) {
            // The common reader has already committed the only persistent raw
            // root. Embedding execution borrows that exact Store-owned tensor;
            // it must neither copy nor acquire another physical allocation.
            {
                std::unique_lock<std::shared_mutex> lock(mutex_);
                const auto it=entries_.find(keyFor(*binding.prepared));
                if(it==entries_.end() || !samePreparedRef(it->second.ref,*binding.prepared) ||
                   !it->second.binding.identity.sameSourceDefinition(binding.identity) ||
                   !(it->second.binding.slice==binding.slice) ||
                   it->second.binding.native_source!=binding.native_source ||
                   it->second.binding.tensor_owner!=binding.tensor_owner ||
                   !binding.tensor_owner || binding.tensor_owner.get()!=binding.tensor)
                    throw std::invalid_argument("CPU embedding alias requires its exact completed final source owner");
            }
            auto handle=llaminar::v2::kernels::KernelFactory::prepareEmbeddingHandleFromFinalCPUStorage(
                std::shared_ptr<const TensorBase>(binding.tensor_owner),d_model,vocab_offset,total_vocab);
            validatePreparedEmbeddingHandle(binding,device,handle.get());
            auto ref=makeRef(binding.binding_id,PreparedWeightKind::PreparedEmbedding,device);
            auto stored=binding;stored.prepared=ref;
            std::unique_lock<std::shared_mutex> lock(mutex_);
            if(embedding_entries_.contains(keyFor(ref)))throw std::logic_error("CPU embedding final owner already published");
            embedding_entries_.emplace(keyFor(ref),EmbeddingEntry{std::move(stored),ref,std::move(handle),nullptr});
            mutation_epoch_.fetch_add(1u, std::memory_order_release);
            binding.tensor->publishPreparedDeviceState();
            return ref;
        }

        /*
         * Acquire the exact claim before entering the backend allocator. The
         * handle takes ownership only after allocation succeeds; every throw
         * before that point rolls the claim back through local RAII.
         */
        std::optional<PhysicalMemoryAllocationLease> allocation_lease;
        if (const auto authority = physicalMemoryAuthority())
        {
            const size_t allocation_bytes =
                NativeEmbeddingLayout::forSource(
                    binding.tensor->native_type(), binding.tensor->rows(), d_model).byte_size;
            allocation_lease.emplace(
                authority->claimNewAllocation(
                    device,
                    memory_owner,
                    allocation_bytes));
        }
        else if (device.is_gpu())
        {
            throw std::logic_error(
                "PreparedWeightStore GPU embedding preparation requires the admitted physical-memory authority");
        }

        // The existing weight-load policy owns stream division, alignment and
        // unlimited semantics. One sequential pinned slot fits that admitted ring;
        // no second budget or device staging allocation is introduced here.
        // Declaration order frees host storage before its exact ledger lease.
        std::optional<PhysicalMemoryAllocationLease> host_staging_lease;
        std::shared_ptr<PinnedHostTransferBuffer> upload_staging;
        if (device.is_gpu())
        {
            const auto layout = NativeEmbeddingLayout::forSource(
                binding.tensor->native_type(), binding.tensor->rows(), d_model);
            const auto geometry = resolveGPUWeightLoadMemoryGeometry(
                layout.byte_size, configuredGPUWeightLoadMemoryPolicy());
            host_staging_lease.emplace(physicalMemoryAuthority()->claimNewAllocation(
                DeviceId::cpu(), PhysicalMemoryOwner::WeightLoadStaging,
                geometry.staging_slot_bytes));
            upload_staging = TransferEngine::instance().allocatePinnedHostBuffer(
                geometry.staging_slot_bytes, device);
        }
        auto owned = llaminar::v2::kernels::KernelFactory::prepareEmbeddingHandleLocal(
            binding.tensor, d_model, device, upload_staging.get(), vocab_offset, total_vocab);
        if (!owned)
            throw std::runtime_error("PreparedWeightStore::prepareEmbedding failed for: " + binding.identity.canonical_name);

        validateBindingForStore(binding, model_id_, PreparedWeightKind::PreparedEmbedding);
        validatePreparedEmbeddingHandle(binding, device, owned.get());
        if (allocation_lease)
        {
            owned->weights->bindPhysicalMemoryLease(
                std::move(*allocation_lease));
        }

        auto ref = makeRef(binding.binding_id, PreparedWeightKind::PreparedEmbedding, device);
        WeightBinding stored = binding;
        stored.prepared = ref;

        std::unique_lock<std::shared_mutex> lock(mutex_);
        embedding_entries_[keyFor(ref)] =
            EmbeddingEntry{std::move(stored), ref, std::move(owned), nullptr};
        mutation_epoch_.fetch_add(1u, std::memory_order_release);

        // Mark tensor as having prepared device state
        binding.tensor->publishPreparedDeviceState();

        return ref;
    }

    PreparedWeightRef PreparedWeightStore::registerPreparedEmbeddingFromPipeline(
        const WeightBinding &binding,
        DeviceId device,
        const PreparedEmbeddingHandle *handle)
    {
        validateBindingForStore(binding, model_id_, PreparedWeightKind::PreparedEmbedding);
        validatePreparedEmbeddingHandle(binding, device, handle);

        auto ref = makeRef(binding.binding_id, PreparedWeightKind::PreparedEmbedding, device);
        WeightBinding stored = binding;
        stored.prepared = ref;

        auto owned = std::make_shared<PreparedEmbeddingHandle>();
        owned->tensor = handle->tensor;
        owned->device_id = handle->device_id;
        owned->weights = handle->weights;

        std::unique_lock<std::shared_mutex> lock(mutex_);
        embedding_entries_[keyFor(ref)] =
            EmbeddingEntry{std::move(stored), ref, std::move(owned), handle};
        mutation_epoch_.fetch_add(1u, std::memory_order_release);

        if (binding.tensor)
            binding.tensor->publishPreparedDeviceState();

        return ref;
    }

    const PreparedEmbeddingHandle *PreparedWeightStore::embeddingHandle(const PreparedWeightRef &ref) const
    {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        auto it = embedding_entries_.find(keyFor(ref));
        if (it == embedding_entries_.end() || !samePreparedRef(it->second.ref, ref))
            return nullptr;
        return it->second.activeHandle();
    }

    // =========================================================================
    // Sliced GEMM (TP row-range) Resolution
    // =========================================================================

    ITensorGemm *PreparedWeightStore::slicedGemmKernel(
        const PreparedWeightRef &ref,
        size_t row_start,
        size_t row_end) const
    {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        auto entry_it = entries_.find(keyFor(ref));
        if (entry_it == entries_.end() || !samePreparedRef(entry_it->second.ref, ref))
            return nullptr;

        const TensorBase *tensor = entry_it->second.binding.tensor;
        if (!tensor)
            return nullptr;

        SlicedKey key{
            .binding_id = ref.binding_id,
            .device = ref.device,
            .tensor = tensor,
            .row_start = row_start,
            .row_end = row_end,
        };
        auto cache_it = sliced_cache_.find(key);
        if (cache_it != sliced_cache_.end())
            return cache_it->second.get();

        if (!ref.device.is_cpu() || !physical_memory_authority_ || !entry_it->second.memory_owner)
            throw std::logic_error("Prepared CPU GEMM slice requires its original admitted allocation owner");
        const auto placement = CPUWeightStoragePlacement::accounted(
            physical_memory_authority_, ref.device, *entry_it->second.memory_owner,
            CPUWeightStoragePlacement::local());
        auto kernel = llaminar::v2::kernels::KernelFactory::createGemmSlicedLocal(
            tensor, row_start, row_end, placement);
        if (kernel)
        {
            auto *raw = kernel.get();
            sliced_cache_[key] = std::move(kernel);
            return raw;
        }
        return nullptr;
    }

    bool PreparedWeightStore::contains(const PreparedWeightRef &ref) const
    {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        auto it = entries_.find(keyFor(ref));
        if (it != entries_.end())
        {
            if (samePreparedRef(it->second.ref, ref))
                return true;
        }

        auto emb_it = embedding_entries_.find(keyFor(ref));
        if (emb_it == embedding_entries_.end())
            return false;
        return samePreparedRef(emb_it->second.ref, ref);
    }

    std::optional<WeightBinding> PreparedWeightStore::binding(const PreparedWeightRef &ref) const
    {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        auto it = entries_.find(keyFor(ref));
        if (it != entries_.end() && samePreparedRef(it->second.ref, ref))
            return it->second.binding;

        auto emb_it = embedding_entries_.find(keyFor(ref));
        if (emb_it == embedding_entries_.end() || !samePreparedRef(emb_it->second.ref, ref))
            return std::nullopt;
        return emb_it->second.binding;
    }

    size_t PreparedWeightStore::size() const
    {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        return entries_.size();
    }

    size_t PreparedWeightStore::sizeForDevice(DeviceId device) const
    {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        size_t count = 0;

        // GEMM and embedding registries use the exact backend+ordinal in their
        // stable key, so aliases cannot accidentally credit a sibling device.
        for (const auto &[key, _] : entries_)
        {
            if (key.device == device)
                ++count;
        }
        for (const auto &[key, _] : embedding_entries_)
        {
            if (key.device == device)
                ++count;
        }

        // Expert slabs have their own stable ids but retain the same exact
        // device identity in the public reference.
        for (const auto &[_, slab] : expert_slabs_)
        {
            if (slab && slab->ref.device == device)
                ++count;
        }
        return count;
    }

    size_t PreparedWeightStore::preparedEmbeddingAllocationBytesForDevice(
        DeviceId device) const
    {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        std::unordered_set<const PreparedEmbeddingWeights *> owners;
        size_t bytes = 0u;
        for (const auto &[_, entry] : embedding_entries_)
        {
            const auto *handle = entry.activeHandle();
            if (!handle || handle->device_id != device || !handle->weights ||
                handle->weights->device_id != device ||
                handle->weights->layout.byte_size == 0u ||
                !owners.insert(handle->weights.get()).second)
            {
                continue;
            }
            if (handle->weights->layout.byte_size >
                std::numeric_limits<size_t>::max() - bytes)
            {
                throw std::overflow_error(
                    "Prepared embedding allocation BOM overflows size_t");
            }
            bytes += handle->weights->layout.byte_size;
        }
        return bytes;
    }

    void PreparedWeightStore::resetDynamicState()
    {
        std::unique_lock<std::shared_mutex> lock(mutex_);

        for (auto &[_, entry] : entries_)
        {
            auto *handle = entry.activeHandle();
            if (handle && handle->prepared_weights && handle->prepared_weights->kernel)
            {
                handle->prepared_weights->kernel->resetDynamicState();
                handle->prepared_weights->kernel->clearGPUStreamBinding();
            }
        }

        for (auto &[_, fused] : fused_cache_)
        {
            if (fused)
            {
                fused->resetDynamicState();
                fused->clearGPUStreamBinding();
            }
        }

        for (auto &[_, sliced] : sliced_cache_)
        {
            if (sliced)
            {
                sliced->resetDynamicState();
                sliced->clearGPUStreamBinding();
            }
        }

        for (auto &[_, slab] : expert_slabs_)
        {
            if (!slab)
                continue;

            std::unique_lock<std::shared_mutex> slab_lock(slab->slab_mutex);
            for (auto &expert : slab->experts)
            {
                if (expert.engine)
                {
                    expert.engine->resetDynamicState();
                    expert.engine->clearGPUStreamBinding();
                }
            }
        }
    }

    void PreparedWeightStore::dumpEntries(const char *prefix) const
    {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        LOG_ERROR(prefix << " PreparedWeightStore dump (" << entries_.size() << " entries):");
        for (const auto &[key, entry] : entries_)
        {
            LOG_ERROR(prefix << "   id=" << key.binding_id
                             << " device=" << key.device.toString()
                             << " name='" << entry.binding.identity.canonical_name << "'"
                             << " tensor_ptr=" << (void *)entry.binding.tensor
                             << " has_handle=" << (entry.activeHandle() != nullptr));
        }
    }

    void PreparedWeightStore::clear()
    {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        adoption_names_.clear();
        adoption_tensors_.clear();
        entries_.clear();
        fused_cache_.clear();
        embedding_entries_.clear();
        sliced_cache_.clear();
        expert_slabs_.clear();
        mutation_epoch_.fetch_add(1u, std::memory_order_release);
    }

    PreparedWeightStore::~PreparedWeightStore()
    {
        // Automatically release prepared state on destruction.
        // This ensures model teardown cleans global registries before tensors die.
        releaseAllPreparedState();
    }

    void PreparedWeightStore::releaseAllPreparedState()
    {
        std::unique_lock<std::shared_mutex> lock(mutex_);

        if (entries_.empty() && fused_cache_.empty() &&
            embedding_entries_.empty() && sliced_cache_.empty() &&
            expert_slabs_.empty() && lm_head_shadows_.empty())
            return;

        // This store owns prepared handles directly via shared_ptr. Clearing entries_
        // releases owned kernels through PreparedGemmWeights::owned_kernel. Expert
        // slabs own MoE expert GEMM engines through ExpertEntry::engine_lifetime.

        lm_head_shadows_.clear();
        adoption_names_.clear();
        adoption_tensors_.clear();
        entries_.clear();
        fused_cache_.clear();
        embedding_entries_.clear();
        sliced_cache_.clear();
        expert_slabs_.clear();
        mutation_epoch_.fetch_add(1u, std::memory_order_release);
    }

    // =========================================================================
    // MoE Expert Slab Implementation
    // =========================================================================

    ExpertSlabRef PreparedWeightStore::registerExpertSlab(const ExpertSlabDescriptor &desc)
    {
        if (desc.num_experts <= 0)
            throw std::runtime_error("ExpertSlabDescriptor requires num_experts > 0");
        if (desc.layer_idx < 0)
            throw std::runtime_error("ExpertSlabDescriptor requires layer_idx >= 0");

        std::unique_lock<std::shared_mutex> lock(mutex_);
        for (const auto &[_, entry] : expert_slabs_)
        {
            if (sameExpertSlabDescriptor(entry->descriptor, desc))
                return entry->ref;
        }

        ExpertSlabRef ref;
        ref.model_id = model_id_;
        ref.layer_idx = desc.layer_idx;
        ref.role = desc.role;
        ref.device = desc.device;

        auto entry = std::make_shared<ExpertSlabEntry>();
        entry->descriptor = desc;
        entry->experts.resize(static_cast<size_t>(desc.num_experts));

        ref.slab_id = next_slab_id_++;
        entry->ref = ref;
        expert_slabs_[ref.slab_id] = std::move(entry);
        return ref;
    }

    std::optional<ExpertSlabRef> PreparedWeightStore::findExpertSlab(const ExpertSlabDescriptor &desc) const
    {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        for (const auto &[_, entry] : expert_slabs_)
        {
            if (sameExpertSlabDescriptor(entry->descriptor, desc))
                return entry->ref;
        }
        return std::nullopt;
    }

    ITensorGemm *PreparedWeightStore::expertGemmKernel(const ExpertSlabRef &slab, int expert_id) const
    {
        // Hot path: find slab entry under brief outer lock, then release outer lock
        // before taking per-slab shared_lock (allows concurrent reads across slabs).
        // Hold shared_ptr to keep slab alive if releaseExpertSlab() races.
        std::shared_ptr<ExpertSlabEntry> slab_ptr;
        {
            std::shared_lock<std::shared_mutex> outer_lock(mutex_);
            auto it = expert_slabs_.find(slab.slab_id);
            if (it == expert_slabs_.end())
                return nullptr;
            slab_ptr = it->second;
        }

        std::shared_lock<std::shared_mutex> slab_lock(slab_ptr->slab_mutex);
        if (expert_id < 0 || expert_id >= static_cast<int>(slab_ptr->experts.size()))
            return nullptr;
        const auto &expert = slab_ptr->experts[static_cast<size_t>(expert_id)];
        return expert.available ? expert.engine : nullptr;
    }

    std::shared_ptr<ITensorGemm> PreparedWeightStore::expertGemmKernelLifetime(
        const ExpertSlabRef &slab,
        int expert_id) const
    {
        std::shared_ptr<ExpertSlabEntry> slab_ptr;
        {
            std::shared_lock<std::shared_mutex> outer_lock(mutex_);
            auto it = expert_slabs_.find(slab.slab_id);
            if (it == expert_slabs_.end())
                return nullptr;
            slab_ptr = it->second;
        }

        std::shared_lock<std::shared_mutex> slab_lock(slab_ptr->slab_mutex);
        if (expert_id < 0 || expert_id >= static_cast<int>(slab_ptr->experts.size()))
            return nullptr;
        const auto &expert = slab_ptr->experts[static_cast<size_t>(expert_id)];
        return expert.available ? expert.engine_lifetime : nullptr;
    }

    std::optional<GpuDirectTransferCompletion> PreparedWeightStore::expertGpuDirectCompletion(
        const ExpertSlabRef &slab,
        int expert_id) const
    {
        std::shared_ptr<ExpertSlabEntry> slab_ptr;
        {
            std::shared_lock<std::shared_mutex> outer_lock(mutex_);
            auto it = expert_slabs_.find(slab.slab_id);
            if (it == expert_slabs_.end())
                return std::nullopt;
            slab_ptr = it->second;
        }

        std::shared_lock<std::shared_mutex> slab_lock(slab_ptr->slab_mutex);
        if (expert_id < 0 || expert_id >= static_cast<int>(slab_ptr->experts.size()))
            return std::nullopt;
        const auto &expert = slab_ptr->experts[static_cast<size_t>(expert_id)];
        if (!expert.available || !expert.gpu_direct_completion.has_value())
            return std::nullopt;
        return expert.gpu_direct_completion;
    }

    std::vector<int> PreparedWeightStore::registerArrivedExperts(
        const ExpertSlabRef &slab,
        const std::vector<ExpertArrival> &arrivals)
    {
        std::unique_lock<std::shared_mutex> outer_lock(mutex_);
        auto it = expert_slabs_.find(slab.slab_id);
        if (it == expert_slabs_.end())
            throw std::runtime_error("registerArrivedExperts: slab not found (id=" + std::to_string(slab.slab_id) + ")");

        auto &entry = *it->second;
        std::unique_lock<std::shared_mutex> slab_lock(entry.slab_mutex);

        std::vector<int> actually_new;
        actually_new.reserve(arrivals.size());

        for (const auto &arrival : arrivals)
        {
            if (arrival.expert_id < 0 || arrival.expert_id >= static_cast<int>(entry.experts.size()))
                continue;

            auto &slot = entry.experts[static_cast<size_t>(arrival.expert_id)];
            if (slot.available)
                continue; // Already populated — skip

            slot.engine = arrival.engine;
            slot.engine_lifetime = arrival.engine_lifetime;
            slot.view_lifetime = arrival.view_lifetime;
            slot.derivation = arrival.derivation;
            slot.source_device = arrival.source_device;
            slot.gpu_direct_completion = arrival.gpu_direct_completion;
            slot.available = true;
            actually_new.push_back(arrival.expert_id);
        }
        return actually_new;
    }

    void PreparedWeightStore::releaseDepartedExperts(
        const ExpertSlabRef &slab,
        const std::vector<int> &expert_ids)
    {
        std::unique_lock<std::shared_mutex> outer_lock(mutex_);
        auto it = expert_slabs_.find(slab.slab_id);
        if (it == expert_slabs_.end())
            return;

        auto &entry = *it->second;
        std::unique_lock<std::shared_mutex> slab_lock(entry.slab_mutex);

        for (int expert_id : expert_ids)
        {
            if (expert_id < 0 || expert_id >= static_cast<int>(entry.experts.size()))
                continue;

            auto &slot = entry.experts[static_cast<size_t>(expert_id)];
            slot.engine = nullptr;
            slot.engine_lifetime.reset();
            slot.view_lifetime.reset();
            slot.source_device.reset();
            slot.gpu_direct_completion.reset();
            slot.available = false;
        }
    }

    std::vector<bool> PreparedWeightStore::expertAvailabilityMask(const ExpertSlabRef &slab) const
    {
        std::shared_ptr<ExpertSlabEntry> slab_ptr;
        {
            std::shared_lock<std::shared_mutex> outer_lock(mutex_);
            auto it = expert_slabs_.find(slab.slab_id);
            if (it == expert_slabs_.end())
                return {};
            slab_ptr = it->second;
        }

        std::shared_lock<std::shared_mutex> slab_lock(slab_ptr->slab_mutex);
        std::vector<bool> mask(slab_ptr->experts.size(), false);
        for (size_t i = 0; i < slab_ptr->experts.size(); ++i)
            mask[i] = slab_ptr->experts[i].available;
        return mask;
    }

    void PreparedWeightStore::releaseExpertSlab(const ExpertSlabRef &slab)
    {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        expert_slabs_.erase(slab.slab_id);
    }

    size_t PreparedWeightStore::expertSlabCount() const
    {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        return expert_slabs_.size();
    }

    size_t PreparedWeightStore::totalPopulatedExperts() const
    {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        size_t count = 0;
        for (const auto &[id, entry] : expert_slabs_)
        {
            std::shared_lock<std::shared_mutex> slab_lock(entry->slab_mutex);
            for (const auto &expert : entry->experts)
            {
                if (expert.available)
                    ++count;
            }
        }
        return count;
    }
#include "CPUPreparedWeightStore.inc"

}
