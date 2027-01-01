/**
 * @file TensorFactory.cpp
 * @brief Tensor construction governed by the admitted rank CPU allocation domain.
 *
 * Aggregate CPU admission must remain aggregate even when this thread happens to
 * run on one socket. Only an explicitly node-bound CPU backend permits this
 * factory to install the existing persistent thread allocation policy.
 * @author David Sanftenberg
 */

#include "utils/NUMATopology.h"
#include "TensorFactory.h"
#include "../utils/OpenMPUtils.h"
#include "BlockStructures.h"
#include "TensorClasses.h"
#include "../utils/Logger.h"
#include "../backends/BackendManager.h"
#include "../backends/HostMemoryCapacity.h"
#include <cerrno>
#include <stdexcept>
#include <sstream>
#include <cstring> // For std::memcpy in numaMemcpy
#include <omp.h>   // For parallel numaMemcpy

#include <numa.h>
#include <numaif.h>

#if defined(HAVE_ROCM)
#include <hip/hip_runtime.h>
#endif

namespace llaminar2
{
    TensorFactory::TensorFactory(const IMPIContext &mpi_ctx)
        : mpi_rank_(mpi_ctx.rank()), numa_node_(cpuBackendNUMANode())
    {
        // CPUBackend owns rank allocation locality. Aggregate (-1) intentionally
        // leaves the caller policy untouched; execution affinity is not admission.
        // Explicit bound-node mode retains its existing persistent policy.
        if (numa_node_ >= 0)
        {
            bindToNumaNode();
        }
    }

    std::unique_ptr<FP32Tensor> TensorFactory::createFP32(const std::vector<size_t> &shape, DeviceId device)
    {
        // Ensure we're on the correct NUMA node
        if (numa_node_ >= 0)
        {
            bindToNumaNode();
        }

        // Generic tensor construction always creates ordinary storage. Shared
        // GPU-visible host pages are an explicit TransferEngine allocation so
        // graph activation placement cannot change through factory state.
        return std::make_unique<FP32Tensor>(shape, device);
    }

    std::unique_ptr<FP32Tensor> TensorFactory::createFP32Owned(
        const std::vector<size_t> &shape,
        AlignedVector<float> host_data,
        DeviceId device)
    {
        if (numa_node_ >= 0)
            bindToNumaNode();
        return std::make_unique<FP32Tensor>(
            shape, std::move(host_data), device);
    }

    std::unique_ptr<FP16Tensor> TensorFactory::createFP16(const std::vector<size_t> &shape)
    {
        if (numa_node_ >= 0)
        {
            bindToNumaNode();
        }

        return std::make_unique<FP16Tensor>(shape);
    }

    std::unique_ptr<FP16Tensor> TensorFactory::createFP16(const std::vector<size_t> &shape,
                                                          const std::vector<uint16_t> &fp16_data)
    {
        if (numa_node_ >= 0)
        {
            bindToNumaNode();
        }

        return std::make_unique<FP16Tensor>(shape, fp16_data);
    }

    std::unique_ptr<FP16Tensor> TensorFactory::createFP16Owned(
        const std::vector<size_t> &shape,
        AlignedVector<uint16_t> fp16_data)
    {
        if (numa_node_ >= 0)
            bindToNumaNode();
        return std::make_unique<FP16Tensor>(shape, std::move(fp16_data));
    }

    std::unique_ptr<BF16Tensor> TensorFactory::createBF16(const std::vector<size_t> &shape)
    {
        if (numa_node_ >= 0)
        {
            bindToNumaNode();
        }

        return std::make_unique<BF16Tensor>(shape);
    }

    std::unique_ptr<BF16Tensor> TensorFactory::createBF16(const std::vector<size_t> &shape,
                                                          const std::vector<uint16_t> &bf16_data)
    {
        if (numa_node_ >= 0)
        {
            bindToNumaNode();
        }

        return std::make_unique<BF16Tensor>(shape, bf16_data);
    }

    std::unique_ptr<BF16Tensor> TensorFactory::createBF16Owned(
        const std::vector<size_t> &shape,
        AlignedVector<uint16_t> bf16_data)
    {
        if (numa_node_ >= 0)
            bindToNumaNode();
        return std::make_unique<BF16Tensor>(shape, std::move(bf16_data));
    }

    std::unique_ptr<BF16Tensor> TensorFactory::createBF16ZeroCopy(const std::vector<size_t> &shape, const uint8_t *mapped, size_t bytes, std::shared_ptr<void> mapping)
    {
        return std::make_unique<BF16Tensor>(shape, mapped, bytes, std::move(mapping));
    }

    std::unique_ptr<INT32Tensor> TensorFactory::createINT32(const std::vector<size_t> &shape)
    {
        if (numa_node_ >= 0)
        {
            bindToNumaNode();
        }

        return std::make_unique<INT32Tensor>(shape);
    }

    std::unique_ptr<Q8_1Tensor> TensorFactory::createQ8_1(const std::vector<size_t> &shape, DeviceId device)
    {
        if (numa_node_ >= 0)
        {
            bindToNumaNode();
        }

        // Use the mutable activation buffer constructor (no raw_data, allocates internally)
        // This creates a Q8_1Tensor that supports mutable_data() and quantize_from_cache()
        return std::make_unique<Q8_1Tensor>(shape, device);
    }

    std::unique_ptr<Q8_1Tensor> TensorFactory::createQ8_1(const std::vector<size_t> &shape,
                                                          const std::vector<uint8_t> &raw_data)
    {
        if (numa_node_ >= 0)
        {
            bindToNumaNode();
        }

        return std::make_unique<Q8_1Tensor>(shape, raw_data);
    }

    std::unique_ptr<Q16_1Tensor> TensorFactory::createQ16_1(const std::vector<size_t> &shape,
                                                            DeviceId device)
    {
        if (numa_node_ >= 0)
        {
            bindToNumaNode();
        }

        // Use the mutable activation buffer constructor
        // Q16_1Tensor(shape, device) creates an empty tensor for residual accumulation
        return std::make_unique<Q16_1Tensor>(shape, device);
    }

    std::unique_ptr<Q16_1Tensor> TensorFactory::createQ16_1(const std::vector<size_t> &shape,
                                                            Q16BlockSize block_size,
                                                            DeviceId device)
    {
        if (numa_node_ >= 0)
        {
            bindToNumaNode();
        }

        // Use the mutable activation buffer constructor with custom block size
        return std::make_unique<Q16_1Tensor>(shape, block_size, device);
    }

    std::unique_ptr<TensorBase> TensorFactory::createActivation(const std::vector<size_t> &shape,
                                                                ActivationPrecision precision,
                                                                DeviceId device)
    {
        if (numa_node_ >= 0)
        {
            bindToNumaNode();
        }

        std::unique_ptr<TensorBase> tensor;

        switch (precision)
        {
        case ActivationPrecision::FP32:
            // FP32 createFP32 already accepts device
            return createFP32(shape, device);

        case ActivationPrecision::BF16:
            tensor = createBF16(shape);
            break;

        case ActivationPrecision::FP16:
            tensor = createFP16(shape);
            break;

        case ActivationPrecision::Q8_1:
            tensor = createQ8_1(shape, device);
            break;

        case ActivationPrecision::Q16_1:
            // Q16_1: High-precision quantized format for residual stream
            return createQ16_1(shape, device);

        case ActivationPrecision::HybridQ16:
            // For HybridQ16 mode, createActivation returns Q16_1 for residual buffers
            // Buffer allocation logic in DeviceGraphOrchestrator handles specific buffer types
            return createQ16_1(shape, device);

        default:
            LOG_ERROR("TensorFactory::createActivation: unknown precision, defaulting to FP32");
            return createFP32(shape, device);
        }

        // Note: Device is set through constructor for tensor types that support it
        // (FP32, Q8_1, Q16_1). Other types (BF16, FP16) are CPU-only for now.

        return tensor;
    }

    std::unique_ptr<TensorBase> TensorFactory::createActivation(const std::vector<size_t> &shape,
                                                                ActivationPrecision precision,
                                                                int head_dim,
                                                                DeviceId device)
    {
        // For Q16_1 and HybridQ16, use optimal block size based on head_dim
        if (precision == ActivationPrecision::Q16_1 ||
            precision == ActivationPrecision::HybridQ16)
        {
            Q16BlockSize block_size = optimal_q16_block_size(head_dim);
            LOG_DEBUG("TensorFactory::createActivation: Q16 with head_dim=" << head_dim
                                                                            << " -> block_size=" << static_cast<int>(block_size));
            return createQ16_1(shape, block_size, device);
        }

        // All other precisions: delegate to base overload
        return createActivation(shape, precision, device);
    }

    std::unique_ptr<TensorBase> TensorFactory::createQuantized(TensorType type,
                                                               const std::vector<size_t> &shape,
                                                               const std::vector<uint8_t> &raw_data)
    {
        if (numa_node_ >= 0)
        {
            bindToNumaNode();
        }

        switch (type)
        {
        case TensorType::IQ4_NL:
            return std::make_unique<IQ4_NLTensor>(shape, raw_data);
        case TensorType::Q8_0:
            return std::make_unique<Q8_0Tensor>(shape, raw_data);
        case TensorType::Q4_0:
            return std::make_unique<Q4_0Tensor>(shape, raw_data);
        case TensorType::Q4_1:
            return std::make_unique<Q4_1Tensor>(shape, raw_data);
        case TensorType::Q5_0:
            return std::make_unique<Q5_0Tensor>(shape, raw_data);
        case TensorType::Q5_1:
            return std::make_unique<Q5_1Tensor>(shape, raw_data);
        case TensorType::Q6_K:
            return std::make_unique<Q6_KTensor>(shape, raw_data);
        case TensorType::Q2_K:
            return std::make_unique<Q2_KTensor>(shape, raw_data);
        case TensorType::Q5_K:
            return std::make_unique<Q5_KTensor>(shape, raw_data);
        case TensorType::Q3_K:
            return std::make_unique<Q3_KTensor>(shape, raw_data);
        case TensorType::Q4_K:
            return std::make_unique<Q4_KTensor>(shape, raw_data);
        case TensorType::Q8_K:
            return std::make_unique<Q8_KTensor>(shape, raw_data);
        case TensorType::IQ4_XS:
            return std::make_unique<IQ4_XSTensor>(shape, raw_data);
        case TensorType::IQ2_XXS:
            return std::make_unique<IQ2_XXSTensor>(shape, raw_data);
        case TensorType::IQ2_XS:
            return std::make_unique<IQ2_XSTensor>(shape, raw_data);
        case TensorType::IQ3_XXS:
            return std::make_unique<IQ3_XXSTensor>(shape, raw_data);
        case TensorType::IQ2_S:
            return std::make_unique<IQ2_STensor>(shape, raw_data);
        case TensorType::IQ3_S:
            return std::make_unique<IQ3_STensor>(shape, raw_data);
        case TensorType::IQ1_S:
            return std::make_unique<IQ1_STensor>(shape, raw_data);
        case TensorType::IQ1_M:
            return std::make_unique<IQ1_MTensor>(shape, raw_data);
        case TensorType::MXFP4:
            return std::make_unique<MXFP4Tensor>(shape, raw_data);
        case TensorType::Q2_0:
            return std::make_unique<Q2_0Tensor>(shape, raw_data);
        default:
            LOG_ERROR("TensorFactory::createQuantized: unsupported type " << static_cast<int>(type));
            std::ostringstream oss;
            oss << "TensorFactory::createQuantized: unsupported type " << static_cast<int>(type);
            throw std::runtime_error(oss.str());
        }
    }

    std::unique_ptr<TensorBase> TensorFactory::createQuantizedOwned(
        TensorType type,
        const std::vector<size_t> &shape,
        AlignedVector<uint8_t> raw_data,DeviceId original_allocator)
    {
        if (numa_node_ >= 0)
            bindToNumaNode();

        return adoptQuantizedFinalStorage(type,shape,std::move(raw_data),original_allocator);
    }

    std::unique_ptr<TensorBase> TensorFactory::adoptQuantizedFinalStorage(
        TensorType type,const std::vector<size_t>& shape,AlignedVector<uint8_t> raw_data,DeviceId original_allocator)
    {
        if(!original_allocator.is_valid() || !original_allocator.is_cpu())
            throw std::invalid_argument("Final native tensor requires its original valid CPU allocator");
        switch (type)
        {
        case TensorType::IQ4_NL:
            return std::make_unique<IQ4_NLTensor>(shape, std::move(raw_data),original_allocator);
        case TensorType::Q8_1:
            return Q8_1Tensor::adoptImmutableCPUStorage(shape,std::move(raw_data),original_allocator);
        case TensorType::Q8_0:
            return std::make_unique<Q8_0Tensor>(shape, std::move(raw_data),original_allocator);
        case TensorType::Q4_0:
            return std::make_unique<Q4_0Tensor>(shape, std::move(raw_data),original_allocator);
        case TensorType::Q4_1:
            return std::make_unique<Q4_1Tensor>(shape, std::move(raw_data),original_allocator);
        case TensorType::Q5_0:
            return std::make_unique<Q5_0Tensor>(shape, std::move(raw_data),original_allocator);
        case TensorType::Q5_1:
            return std::make_unique<Q5_1Tensor>(shape, std::move(raw_data),original_allocator);
        case TensorType::Q6_K:
            return std::make_unique<Q6_KTensor>(shape, std::move(raw_data),original_allocator);
        case TensorType::Q2_K:
            return std::make_unique<Q2_KTensor>(shape, std::move(raw_data),original_allocator);
        case TensorType::Q5_K:
            return std::make_unique<Q5_KTensor>(shape, std::move(raw_data),original_allocator);
        case TensorType::Q3_K:
            return std::make_unique<Q3_KTensor>(shape, std::move(raw_data),original_allocator);
        case TensorType::Q4_K:
            return std::make_unique<Q4_KTensor>(shape, std::move(raw_data),original_allocator);
        case TensorType::Q8_K:
            return std::make_unique<Q8_KTensor>(shape, std::move(raw_data),original_allocator);
        case TensorType::IQ4_XS:
            return std::make_unique<IQ4_XSTensor>(shape, std::move(raw_data),original_allocator);
        case TensorType::IQ2_XXS:
            return std::make_unique<IQ2_XXSTensor>(shape, std::move(raw_data),original_allocator);
        case TensorType::IQ2_XS:
            return std::make_unique<IQ2_XSTensor>(shape, std::move(raw_data),original_allocator);
        case TensorType::IQ3_XXS:
            return std::make_unique<IQ3_XXSTensor>(shape, std::move(raw_data),original_allocator);
        case TensorType::IQ2_S:
            return std::make_unique<IQ2_STensor>(shape, std::move(raw_data),original_allocator);
        case TensorType::IQ3_S:
            return std::make_unique<IQ3_STensor>(shape, std::move(raw_data),original_allocator);
        case TensorType::IQ1_S:
            return std::make_unique<IQ1_STensor>(shape, std::move(raw_data),original_allocator);
        case TensorType::IQ1_M:
            return std::make_unique<IQ1_MTensor>(shape, std::move(raw_data),original_allocator);
        case TensorType::MXFP4:
            return std::make_unique<MXFP4Tensor>(shape, std::move(raw_data), original_allocator);
        case TensorType::Q2_0:
            return std::make_unique<Q2_0Tensor>(shape, std::move(raw_data),original_allocator);
        default:
            throw std::runtime_error(
                "TensorFactory::createQuantizedOwned: unsupported type " +
                std::to_string(static_cast<int>(type)));
        }
    }

    void TensorFactory::visitNativeWeightWindow(TensorType type,size_t rows,size_t columns,
        std::span<const std::byte> native_bytes,
        const std::function<void(const TensorBase&)>& consume)
    {
        if(!rows || !columns || native_bytes.empty() || !consume)
            throw std::invalid_argument("Native codec window requires exact nonempty bytes and callback");
        auto window=borrowQuantizedNativeStorage(type,{rows,columns},
            reinterpret_cast<const uint8_t*>(native_bytes.data()),native_bytes.size(),{});
        consume(*window);
    }

    std::unique_ptr<TensorBase> TensorFactory::createQuantizedZeroCopy(
        TensorType type,
        const std::vector<size_t> &shape,
        const uint8_t *mmap_data,
        size_t byte_size,
        std::shared_ptr<void> mmap_lifetime_owner)
    {
        return borrowQuantizedNativeStorage(type,shape,mmap_data,byte_size,std::move(mmap_lifetime_owner));
    }

    std::unique_ptr<TensorBase> TensorFactory::borrowQuantizedNativeStorage(
        TensorType type,const std::vector<size_t>& shape,const uint8_t* mmap_data,
        size_t byte_size,std::shared_ptr<void> mmap_lifetime_owner)
    {
        // No NUMA binding needed — data lives in mmap'd memory, not heap-allocated

        switch (type)
        {
        case TensorType::IQ4_NL:
            return std::make_unique<IQ4_NLTensor>(shape, mmap_data, byte_size, std::move(mmap_lifetime_owner));
        case TensorType::Q8_1:
            return std::make_unique<Q8_1Tensor>(shape,mmap_data,byte_size,std::move(mmap_lifetime_owner));
        case TensorType::Q8_0:
            return std::make_unique<Q8_0Tensor>(shape, mmap_data, byte_size, std::move(mmap_lifetime_owner));
        case TensorType::Q4_0:
            return std::make_unique<Q4_0Tensor>(shape, mmap_data, byte_size, std::move(mmap_lifetime_owner));
        case TensorType::Q4_1:
            return std::make_unique<Q4_1Tensor>(shape, mmap_data, byte_size, std::move(mmap_lifetime_owner));
        case TensorType::Q5_0:
            return std::make_unique<Q5_0Tensor>(shape, mmap_data, byte_size, std::move(mmap_lifetime_owner));
        case TensorType::Q5_1:
            return std::make_unique<Q5_1Tensor>(shape, mmap_data, byte_size, std::move(mmap_lifetime_owner));
        case TensorType::Q6_K:
            return std::make_unique<Q6_KTensor>(shape, mmap_data, byte_size, std::move(mmap_lifetime_owner));
        case TensorType::Q2_K:
            return std::make_unique<Q2_KTensor>(shape, mmap_data, byte_size, std::move(mmap_lifetime_owner));
        case TensorType::Q5_K:
            return std::make_unique<Q5_KTensor>(shape, mmap_data, byte_size, std::move(mmap_lifetime_owner));
        case TensorType::Q3_K:
            return std::make_unique<Q3_KTensor>(shape, mmap_data, byte_size, std::move(mmap_lifetime_owner));
        case TensorType::Q4_K:
            return std::make_unique<Q4_KTensor>(shape, mmap_data, byte_size, std::move(mmap_lifetime_owner));
        case TensorType::Q8_K:
            return std::make_unique<Q8_KTensor>(shape, mmap_data, byte_size, std::move(mmap_lifetime_owner));
        case TensorType::IQ4_XS:
            return std::make_unique<IQ4_XSTensor>(shape, mmap_data, byte_size, std::move(mmap_lifetime_owner));
        case TensorType::IQ2_XXS:
            return std::make_unique<IQ2_XXSTensor>(shape, mmap_data, byte_size, std::move(mmap_lifetime_owner));
        case TensorType::IQ2_XS:
            return std::make_unique<IQ2_XSTensor>(shape, mmap_data, byte_size, std::move(mmap_lifetime_owner));
        case TensorType::IQ3_XXS:
            return std::make_unique<IQ3_XXSTensor>(shape, mmap_data, byte_size, std::move(mmap_lifetime_owner));
        case TensorType::IQ2_S:
            return std::make_unique<IQ2_STensor>(shape, mmap_data, byte_size, std::move(mmap_lifetime_owner));
        case TensorType::IQ3_S:
            return std::make_unique<IQ3_STensor>(shape, mmap_data, byte_size, std::move(mmap_lifetime_owner));
        case TensorType::IQ1_S:
            return std::make_unique<IQ1_STensor>(shape, mmap_data, byte_size, std::move(mmap_lifetime_owner));
        case TensorType::IQ1_M:
            return std::make_unique<IQ1_MTensor>(shape, mmap_data, byte_size, std::move(mmap_lifetime_owner));
        case TensorType::MXFP4:
            return std::make_unique<MXFP4Tensor>(shape, mmap_data, byte_size, std::move(mmap_lifetime_owner));
        case TensorType::Q2_0:
            return std::make_unique<Q2_0Tensor>(shape, mmap_data, byte_size, std::move(mmap_lifetime_owner));
        default:
            LOG_ERROR("TensorFactory::createQuantizedZeroCopy: unsupported type " << static_cast<int>(type));
            std::ostringstream oss;
            oss << "TensorFactory::createQuantizedZeroCopy: unsupported type " << static_cast<int>(type);
            throw std::runtime_error(oss.str());
        }
    }

    void TensorFactory::ensureNumaBinding()
    {
        if (numa_node_ >= 0)
        {
            bindToNumaNode();
        }
    }

    void TensorFactory::numaMemcpy(void *dst, const void *src, size_t bytes)
    {
        // For small buffers, single-threaded memcpy is faster (avoids OMP overhead)
        constexpr size_t PARALLEL_THRESHOLD = 128 * 1024; // 128 KB
        if (bytes < PARALLEL_THRESHOLD)
        {
            std::memcpy(dst, src, bytes);
            return;
        }

        // Each worker first-touches a contiguous range under its existing
        // allocation policy. Copying must not introduce a node constraint into
        // aggregate admission or overwrite a caller-established worker policy.
        auto *d = static_cast<char *>(dst);
        const auto *s = static_cast<const char *>(src);

::llaminar::v2::noteOpenMPTeamFork();
#pragma omp parallel
        {
            int tid = omp_get_thread_num();
            int nthreads = omp_get_num_threads();
            size_t chunk = bytes / nthreads;
            size_t start = tid * chunk;
            size_t end = (tid == nthreads - 1) ? bytes : start + chunk;
            std::memcpy(d + start, s + start, end - start);
        }
    }

    bool TensorFactory::isNumaAvailable()
    {
        if (numa_available() < 0)
        {
            return false;
        }

        // Check if system has multiple NUMA nodes
        int max_node = numa_max_node();
        return max_node > 0;
    }

    void TensorFactory::bindToNumaNode()
    {
        if (numa_node_ < 0 || nonNUMAKernelSingleNode(numa_node_))
        {
            return;
        }

        if (numa_available() < 0)
        {
            throw std::runtime_error("[TensorFactory] NUMA node " + std::to_string(numa_node_) +
                                     " requested but NUMA policy APIs are unavailable");
        }
        if (numa_node_ > numa_max_node())
        {
            throw std::runtime_error("[TensorFactory] NUMA node " + std::to_string(numa_node_) +
                                     " exceeds max " + std::to_string(numa_max_node()));
        }

        struct bitmask *mask = numa_allocate_nodemask();
        if (!mask)
        {
            throw std::runtime_error("[TensorFactory] Failed to allocate NUMA nodemask");
        }

        numa_bitmask_clearall(mask);
        numa_bitmask_setbit(mask, numa_node_);

        errno = 0;
        int rc = set_mempolicy(MPOL_BIND, mask->maskp, mask->size);
        int bind_errno = errno;
        numa_free_nodemask(mask);

        if (rc != 0)
        {
            // Report the parsed fact and the syscall result as two separate
            // facts. No cause is inferred from errno alone: EPERM may indicate
            // a seccomp or container policy, but it does not establish one.
            std::ostringstream oss;
            oss << "[TensorFactory] set_mempolicy(MPOL_BIND, node="
                << numa_node_
                << ") failed: errno=" << bind_errno
                << " (" << std::strerror(bind_errno) << ");"
                << " the memory nodes this process may allocate on are "
                << describeAllowedMemoryNodes(observeProcessAllowedMemoryNodes());
            throw std::runtime_error(oss.str());
        }
    }

} // namespace llaminar2
