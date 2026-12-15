/**
 * @file CUDARingKVCacheBase.cpp
 * @brief Implementation of CUDARingKVCacheBase common ring buffer operations
 *
 * Owns canonical device sequence metadata and graph append-count bindings.
 * Persistent host sequence mirrors are intentionally not part of this layer.
 */

#include "CUDARingKVCacheBase.h"
#include "../../../backends/BackendManager.h"
#include "../../../backends/GPUDeviceContextPool.h"
#include "../../../execution/local_execution/graph/GraphCaptureGuard.h"
#include "../../../utils/DebugEnv.h"
#include "../../../utils/Logger.h"
#include <cuda_runtime.h>
#include <algorithm>
#include "../../KVCacheMetadataInitialization.h"
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <exception>
#include <unistd.h>

namespace llaminar2
{
    namespace
    {
        /**
         * @brief Emit a fatal CUDA cache diagnostic without stdio buffering.
         *
         * MPI abort teardown can discard buffered stdio owned by a worker
         * process. Request-reset failures are fatal and immediately terminate,
         * so write the already-formatted line directly to descriptor 2.
         */
        void writeFatalResetDiagnostic(const char *message, size_t length)
        {
            if (message && length > 0)
                (void)::write(STDERR_FILENO, message, length);
        }

        /**
         * @brief Check whether the opt-in MTP publication trace is enabled.
         *
         * The dynamic KV metadata path is normally device-owned and should not
         * synchronize just to make logs pretty.  This helper is intentionally
         * local to the CUDA KV cache translation unit so diagnostic D2H probes
         * stay gated behind the same explicit environment variable used by the
         * orchestrator publication trace.
         */
        bool mtpKVPublicationDiagnosticsEnabled()
        {
            return debugEnv().runtime_debug.mtp_publication_diagnostics;
        }
    } // namespace

    extern "C" bool cuda_kv_sequence_state_publish(
        int *d_heads,
        int *d_counts,
        const int32_t *target_cached_tokens,
        const int32_t *accepted_state_counts,
        const int32_t *publication_ok_flags,
        const int *base_sequence_state_checkpoint,
        int n_layers,
        int batch_size,
        int first_seq_idx,
        int request_count,
        int max_seq_len,
        cudaStream_t stream);

    extern "C" bool cuda_kv_sequence_state_set(
        int *d_head,
        int *d_count,
        int head,
        int count,
        int max_seq_len,
        cudaStream_t stream);

    extern "C" bool cuda_kv_sequence_state_checkpoint_capture(
        const int *d_heads,
        const int *d_counts,
        int *checkpoint,
        int n_layers,
        int batch_size,
        int seq_idx,
        cudaStream_t stream);

    extern "C" bool cuda_kv_sequence_state_checkpoint_restore(
        int *d_heads,
        int *d_counts,
        const int *checkpoint,
        int n_layers,
        int batch_size,
        int seq_idx,
        cudaStream_t stream);

    extern "C" bool cuda_kv_sequence_state_truncate(
        int *d_heads,
        int *d_counts,
        int n_layers,
        int batch_size,
        int seq_idx,
        int cached_tokens,
        int max_seq_len,
        cudaStream_t stream);

    extern "C" bool cuda_kv_sequence_state_evict_oldest(
        int *d_heads,
        int *d_counts,
        int n_layers,
        int batch_size,
        int layer,
        int seq_idx,
        int num_tokens,
        int max_seq_len,
        cudaStream_t stream);

    // =========================================================================
    // Construction / Destruction
    // =========================================================================

    CUDARingKVCacheBase::CUDARingKVCacheBase(
        int n_layers, int batch_size, int max_seq_len,
        int n_kv_heads, int head_dim, int kv_dim, int device_id)
        : n_layers_(n_layers), sequence_geometry_(n_layers),
          batch_size_(batch_size), max_seq_len_(max_seq_len),
          n_kv_heads_(n_kv_heads), head_dim_(head_dim), kv_dim_(kv_dim),
          device_id_(device_id),
          append_count_sources_(static_cast<size_t>(std::max(0, n_layers)) *
                                    static_cast<size_t>(std::max(0, batch_size)),
                                nullptr)
    {
    }

    CUDARingKVCacheBase::~CUDARingKVCacheBase()
    {
        // Derived class destructors have already run and called cudaSetDevice().
        // cudaFree/cudaFreeHost work on the allocating device's memory.
        freeDeviceParams();
    }

    bool CUDARingKVCacheBase::activateOwningDevice(
        const char *operation,
        std::string *error) const
    {
        /*
         * CUDA's current device is thread-local ambient state. Re-establish the
         * cache owner at this public execution boundary so a LocalTP sibling
         * cannot influence which context receives the following kernel launch.
         */
        const cudaError_t status = cudaSetDevice(device_id_);
        if (status == cudaSuccess)
            return true;

        const std::string message =
            std::string("CUDA KV ") +
            (operation && operation[0] != '\0' ? operation : "device operation") +
            " could not activate owning device " +
            std::to_string(device_id_) + ": " +
            cudaGetErrorString(status);
        if (error)
            *error = message;
        LOG_ERROR("[CUDARingKVCacheBase] " << message);
        return false;
    }

    // =========================================================================
    // Graph Capture Device Params Management
    // =========================================================================

    /**
     * @brief Construct and complete canonical sequence rows before publishing raw device pointers.
     * @throws std::logic_error If invoked inside captured execution.
     * @throws std::runtime_error If original allocation, zero submission or cold event completion fails.
     * @note Constructor/allocation only; ordinary reset and append keep their caller-stream ordering.
     */
    void CUDARingKVCacheBase::allocateDeviceParams()
    {
        if (isGraphCaptureActive())
            throw std::logic_error("CUDARingKVCacheBase metadata construction is cold setup, never captured execution");
        // Recurrent-only slices still checkpoint one frontier per request;
        // payload entry tables remain empty and no attention horizon is allocated.
        const int num_entries = sequence_geometry_.rows() * batch_size_;
        if (!activateOwningDevice("device-parameter allocation"))
            return;

        auto *backend = getCUDABackend();
        if (!backend)
        {
            throw std::runtime_error(
                "[CUDARingKVCacheBase] CUDA backend unavailable during metadata allocation");
        }

        const size_t metadata_bytes =
            static_cast<size_t>(num_entries) * sizeof(int);
        d_head_params_ =
            static_cast<int *>(backend->allocate(metadata_bytes, device_id_));
        d_count_params_ =
            static_cast<int *>(backend->allocate(metadata_bytes, device_id_));
        if (!d_head_params_ || !d_count_params_)
        {
            freeDeviceParams();
            throw std::runtime_error(
                "[CUDARingKVCacheBase] Failed to allocate mandatory device sequence metadata");
        }

        cudaStream_t init_stream = static_cast<cudaStream_t>(
            GPUDeviceContextPool::instance().getNvidiaContext(device_id_).defaultStream());
        if (!init_stream ||
            !backend->memset(
                d_head_params_, 0, metadata_bytes, device_id_, init_stream) ||
            !backend->memset(
                d_count_params_, 0, metadata_bytes, device_id_, init_stream))
        {
            freeDeviceParams();
            throw std::runtime_error(
                "[CUDARingKVCacheBase] Failed to initialize mandatory device sequence metadata");
        }

        // These two zeroes were enqueued on the exact original setup stream,
        // while later callers may append/reset/capture on unrelated nonblocking
        // streams. Complete only this cold producer event before publishing raw
        // sequence pointers. No request/token operation waits or rerecords it.
        try
        {
            detail::completeColdKVMetadataInitialization(*backend, device_id_, init_stream);
        }
        catch (...)
        {
            freeDeviceParams();
            throw;
        }

        LOG_DEBUG("[CUDARingKVCacheBase] Allocated device params for graph capture: "
                  << num_entries << " entries (" << num_entries * sizeof(int) * 2 << " bytes)");
    }

    void CUDARingKVCacheBase::freeDeviceParams()
    {
        auto *backend = getCUDABackend();
        if ((d_head_params_ || d_count_params_) && !backend)
        {
            throw std::runtime_error(
                "[CUDARingKVCacheBase] CUDA backend unavailable during metadata release");
        }
        if (d_head_params_)
        {
            backend->free(d_head_params_, device_id_);
            d_head_params_ = nullptr;
        }
        if (d_count_params_)
        {
            backend->free(d_count_params_, device_id_);
            d_count_params_ = nullptr;
        }
        std::fill(
            append_count_sources_.begin(),
            append_count_sources_.end(),
            nullptr);
    }

    // =========================================================================
    // IKVCache Basic Operations
    // =========================================================================

    int CUDARingKVCacheBase::get_cached_tokens(int layer, int seq_idx) const
    {
        KVCacheSequenceState state;
        return observeDeviceSequenceState(layer, seq_idx, &state)
                   ? state.cached_tokens
                   : 0;
    }

    int CUDARingKVCacheBase::get_head_position(int layer, int seq_idx) const
    {
        KVCacheSequenceState state;
        return observeDeviceSequenceState(layer, seq_idx, &state)
                   ? state.implementation_head
                   : 0;
    }

    bool CUDARingKVCacheBase::is_wrapped(int layer, int seq_idx) const
    {
        KVCacheSequenceState state;
        return observeDeviceSequenceState(layer, seq_idx, &state) && state.wrapped;
    }

    IKVCache::KVCacheSequenceState CUDARingKVCacheBase::sequenceState(
        int global_layer,
        int seq_idx) const
    {
        KVCacheSequenceState state;
        (void)observeDeviceSequenceState(global_layer, seq_idx, &state);
        return state;
    }

    bool CUDARingKVCacheBase::truncateSequence(
        int seq_idx,
        int cached_tokens,
        void *stream)
    {
        requireGPUExecutionStream(
            stream,
            "CUDARingKVCacheBase::truncateSequence");
        if (seq_idx < 0 || seq_idx >= batch_size_ ||
            cached_tokens < 0 || cached_tokens > max_seq_len_ ||
            !d_head_params_ || !d_count_params_)
        {
            return false;
        }
        if (!activateOwningDevice("sequence-state truncation"))
            return false;

        if (!cuda_kv_sequence_state_truncate(
                d_head_params_,
                d_count_params_,
                sequence_geometry_.rows(),
                batch_size_,
                seq_idx,
                cached_tokens,
                max_seq_len_,
                static_cast<cudaStream_t>(stream)))
        {
            return false;
        }
        for (int layer = 0; layer < n_layers_; ++layer)
        {
            onResetLayerSequenceState(layer, seq_idx);
        }
        return true;
    }

    bool CUDARingKVCacheBase::observeDeviceSequenceState(
        int layer,
        int seq_idx,
        KVCacheSequenceState *state) const
    {
        if (!state || !validLayerSeq(layer, seq_idx) ||
            !d_head_params_ || !d_count_params_)
        {
            return false;
        }
        if (isGraphCaptureActive())
        {
            LOG_ERROR("[CUDARingKVCacheBase] Host sequence-state observation is forbidden during graph capture");
            return false;
        }

        if (!activateOwningDevice("sequence-state observation"))
            return false;

        const int index = layer * batch_size_ + seq_idx;
        int head = 0;
        int count = 0;
        cudaError_t status = cudaDeviceSynchronize();
        if (status == cudaSuccess)
        {
            status = cudaMemcpy(
                &head,
                &d_head_params_[index],
                sizeof(head),
                cudaMemcpyDeviceToHost);
        }
        if (status == cudaSuccess)
        {
            status = cudaMemcpy(
                &count,
                &d_count_params_[index],
                sizeof(count),
                cudaMemcpyDeviceToHost);
        }
        if (status != cudaSuccess || head < 0 || head >= max_seq_len_ ||
            count < 0 || count > max_seq_len_)
        {
            LOG_ERROR("[CUDARingKVCacheBase] Failed to observe canonical device sequence state"
                      << " layer=" << layer
                      << " seq_idx=" << seq_idx
                      << " status=" << cudaGetErrorString(status)
                      << " head=" << head
                      << " count=" << count);
            return false;
        }

        const int tail = count > 0
                             ? (head - count + max_seq_len_) % max_seq_len_
                             : head;
        *state = KVCacheSequenceState{
            .cached_tokens = count,
            .implementation_head = head,
            .wrapped = count > 0 && tail >= head,
        };
        return true;
    }

    /**
     * @brief Reset committed metadata and auxiliary state on one exact stream.
     * @param context Named owner boundary and original producer stream.
     * @return Whether every metadata reset was accepted by the native backend.
     * @throws Propagates the original cache-owned exception after logging it.
     *
     * The function-try-block observes the original exception before the
     * orchestrator's unpublished-reset guard terminates during unwinding.
     * Rethrowing preserves its type and all existing fatal semantics.
     */
    bool CUDARingKVCacheBase::resetRequestState(
        const StateResetContext &context)
    try
    {
        requireGPUExecutionStream(
            context.execution_stream,
            "CUDARingKVCacheBase::resetRequestState");
        if (!context.permitsRequestReset() || !context.hasReason() ||
            !d_head_params_ || !d_count_params_ ||
            !activateOwningDevice("request-state reset"))
        {
            LOG_ERROR("[CUDARingKVCacheBase] Request-state reset requires an explicit stream, reason, and device metadata");
            return false;
        }

        const size_t entry_count =
            static_cast<size_t>(sequence_geometry_.rows()) * static_cast<size_t>(batch_size_);
        const size_t metadata_bytes = entry_count * sizeof(int);
        auto stream = static_cast<cudaStream_t>(context.execution_stream);
        const cudaError_t head_status =
            cudaMemsetAsync(d_head_params_, 0, metadata_bytes, stream);
        if (head_status != cudaSuccess)
        {
            LOG_ERROR("[CUDARingKVCacheBase] Failed to enqueue request-state head reset"
                      << " reason=" << context.reason
                      << " status=" << cudaGetErrorString(head_status)
                      << " stream=" << context.execution_stream
                      << " bytes=" << metadata_bytes);
            char message[512];
            const int length = std::snprintf(
                message,
                sizeof(message),
                "[FATAL] CUDA KV request reset failed: field=head status=%s "
                "stream=%p bytes=%zu reason=%s\n",
                cudaGetErrorString(head_status),
                context.execution_stream,
                metadata_bytes,
                context.reason);
            if (length > 0)
                writeFatalResetDiagnostic(
                    message,
                    std::min(static_cast<size_t>(length), sizeof(message) - 1));
            return false;
        }

        const cudaError_t count_status =
            cudaMemsetAsync(d_count_params_, 0, metadata_bytes, stream);
        if (count_status != cudaSuccess)
        {
            LOG_ERROR("[CUDARingKVCacheBase] Failed to enqueue request-state count reset"
                      << " reason=" << context.reason
                      << " status=" << cudaGetErrorString(count_status)
                      << " stream=" << context.execution_stream
                      << " bytes=" << metadata_bytes);
            char message[512];
            const int length = std::snprintf(
                message,
                sizeof(message),
                "[FATAL] CUDA KV request reset failed: field=count status=%s "
                "stream=%p bytes=%zu reason=%s\n",
                cudaGetErrorString(count_status),
                context.execution_stream,
                metadata_bytes,
                context.reason);
            if (length > 0)
                writeFatalResetDiagnostic(
                    message,
                    std::min(static_cast<size_t>(length), sizeof(message) - 1));
            return false;
        }

        std::fill(append_count_sources_.begin(), append_count_sources_.end(), nullptr);
        for (int layer = 0; layer < n_layers_; ++layer)
        {
            for (int seq_idx = 0; seq_idx < batch_size_; ++seq_idx)
                onResetLayerSequenceState(layer, seq_idx);
        }
        wrap_warned_ = false;
        clearQ81DataWritten();
        if(auto *aux=auxiliaryState())aux->reset({0,2147483647,0,batch_size_},context.execution_stream);
        return true;
    }

    catch (const std::exception &error)
    {
        std::fprintf(
            stderr,
            "[FATAL] CUDA KV request reset threw: "
            "device=%d reason=%s boundary=%d stream=%p exception=%s\n",
            device_id_,
            context.reason ? context.reason : "<unnamed>",
            static_cast<int>(context.boundary),
            context.execution_stream,
            error.what());
        std::fflush(stderr);
        throw;
    }
    catch (...)
    {
        std::fprintf(
            stderr,
            "[FATAL] CUDA KV request reset threw: "
            "device=%d reason=%s boundary=%d stream=%p "
            "exception=<non-standard exception>\n",
            device_id_,
            context.reason ? context.reason : "<unnamed>",
            static_cast<int>(context.boundary),
            context.execution_stream);
        std::fflush(stderr);
        throw;
    }

    bool CUDARingKVCacheBase::resetSequenceState(
        int seq_idx,
        const StateResetContext &context)
    {
        requireGPUExecutionStream(
            context.execution_stream,
            "CUDARingKVCacheBase::resetSequenceState");
        if (!context.permitsSequenceReset() || !context.hasReason() ||
            seq_idx < 0 || seq_idx >= batch_size_)
        {
            LOG_ERROR("[CUDARingKVCacheBase] Sequence-state reset has invalid ownership"
                      << " seq_idx=" << seq_idx);
            return false;
        }
        if (!truncateSequence(seq_idx, 0, context.execution_stream))
            return false;

        for (int layer = 0; layer < n_layers_; ++layer)
        {
            append_count_sources_[static_cast<size_t>(
                layer * batch_size_ + seq_idx)] = nullptr;
        }
        if(auto *aux=auxiliaryState())aux->reset({0,2147483647,seq_idx,1},context.execution_stream);
        return true;
    }

    bool CUDARingKVCacheBase::resetLayerSequenceState(
        int layer,
        int seq_idx,
        const StateResetContext &context)
    {
        requireGPUExecutionStream(
            context.execution_stream,
            "CUDARingKVCacheBase::resetLayerSequenceState");
        if (!context.permitsLayerSequenceReset() || !context.hasReason() ||
            !validLayerSeq(layer, seq_idx))
        {
            LOG_ERROR("[CUDARingKVCacheBase] Layer/sequence reset has invalid ownership"
                      << " layer=" << layer
                      << " seq_idx=" << seq_idx);
            return false;
        }
        append_count_sources_[static_cast<size_t>(
            layer * batch_size_ + seq_idx)] = nullptr;
        if (!setDeviceSequenceState(
                layer,
                seq_idx,
                0,
                0,
                context.execution_stream))
        {
            return false;
        }
        onResetLayerSequenceState(layer, seq_idx);
        if(auto *aux=auxiliaryState())aux->reset({modelLayerForAttentionStorage(layer),1,seq_idx,1},context.execution_stream);
        return true;
    }

    bool CUDARingKVCacheBase::resetLayerState(
        int layer,
        const StateResetContext &context)
    {
        requireGPUExecutionStream(
            context.execution_stream,
            "CUDARingKVCacheBase::resetLayerState");
        if (!context.permitsLayerReset() || !context.hasReason() ||
            layer < 0 || layer >= n_layers_ ||
            !d_head_params_ || !d_count_params_ ||
            !activateOwningDevice("layer-state reset"))
        {
            LOG_ERROR("[CUDARingKVCacheBase] Layer-state reset has invalid ownership"
                      << " layer=" << layer);
            return false;
        }

        const size_t first_entry =
            static_cast<size_t>(layer) * static_cast<size_t>(batch_size_);
        const size_t metadata_bytes =
            static_cast<size_t>(batch_size_) * sizeof(int);
        auto stream = static_cast<cudaStream_t>(context.execution_stream);
        if (cudaMemsetAsync(
                d_head_params_ + first_entry,
                0,
                metadata_bytes,
                stream) != cudaSuccess ||
            cudaMemsetAsync(
                d_count_params_ + first_entry,
                0,
                metadata_bytes,
                stream) != cudaSuccess)
        {
            return false;
        }

        for (int seq_idx = 0; seq_idx < batch_size_; ++seq_idx)
        {
            append_count_sources_[first_entry + static_cast<size_t>(seq_idx)] =
                nullptr;
            onResetLayerSequenceState(layer, seq_idx);
        }
        if(auto *aux=auxiliaryState())aux->reset({modelLayerForAttentionStorage(layer),1,0,batch_size_},context.execution_stream);
        return true;
    }

    // =========================================================================
    // Graph Capture Support
    // =========================================================================

    bool CUDARingKVCacheBase::bindGraphAppendCountSource(
        int layer,
        int seq_idx,
        const int32_t *append_tokens_device,
        int captured_max_tokens,
        void *gpu_stream)
    {
        requireGPUExecutionStream(
            gpu_stream,
            "CUDARingKVCacheBase::bindGraphAppendCountSource");
        if (!validLayerSeq(layer, seq_idx) ||
            captured_max_tokens <= 0 ||
            !d_head_params_ ||
            !d_count_params_)
        {
            return false;
        }
        const int idx = layer * batch_size_ + seq_idx;
        append_count_sources_[static_cast<size_t>(idx)] =
            append_tokens_device;
        if (mtpKVPublicationDiagnosticsEnabled())
        {
            LOG_INFO("[MTPPublicationDiagnostics] phase=cuda_kv_graph_append_binding"
                     << " mode="
                     << (append_tokens_device ? "resident_device_count" : "captured_exact_shape")
                     << " layer=" << layer
                     << " seq_idx=" << seq_idx
                     << " captured_max_tokens=" << captured_max_tokens
                     << " count_source="
                     << static_cast<const void *>(append_tokens_device)
                     << " stream=" << gpu_stream);
        }
        return true;
    }

    const int *CUDARingKVCacheBase::deviceCachedTokenCountPtr(int layer, int seq_idx) const
    {
        if (!d_count_params_ || !validLayerSeq(layer, seq_idx))
            return nullptr;
        const int idx = layer * batch_size_ + seq_idx;
        return &d_count_params_[idx];
    }

    const int *CUDARingKVCacheBase::deviceRingHeadPtr(int layer, int seq_idx) const
    {
        if (!d_head_params_ || !validLayerSeq(layer, seq_idx))
            return nullptr;
        const int idx = layer * batch_size_ + seq_idx;
        return &d_head_params_[idx];
    }

    int *CUDARingKVCacheBase::mutableDeviceCachedTokenCountPtr(int layer, int seq_idx)
    {
        if (!d_count_params_ || !validLayerSeq(layer, seq_idx))
            return nullptr;
        const int idx = layer * batch_size_ + seq_idx;
        return &d_count_params_[idx];
    }

    int *CUDARingKVCacheBase::mutableDeviceRingHeadPtr(int layer, int seq_idx)
    {
        if (!d_head_params_ || !validLayerSeq(layer, seq_idx))
            return nullptr;
        const int idx = layer * batch_size_ + seq_idx;
        return &d_head_params_[idx];
    }

    const int *CUDARingKVCacheBase::deviceSequenceCachedTokenCountPtr(int seq_idx) const
    {
        return d_count_params_ && seq_idx >= 0 && seq_idx < batch_size_
                   ? d_count_params_ + seq_idx : nullptr;
    }

    extern "C" void cuda_kv_sequence_state_advance_dynamic(
        int *head, int *count, const int *append_count,
        int captured_rows, int max_seq_len, cudaStream_t stream);

    bool CUDARingKVCacheBase::advanceSequenceOnlyState(
        int request_count, const int32_t *rows_device,
        int captured_rows, void *stream)
    {
        requireGPUExecutionStream(stream, "CUDARingKVCacheBase::advanceSequenceOnlyState");
        if (n_layers_ != 0 || request_count <= 0 || request_count > batch_size_ ||
            captured_rows <= 0 || !d_head_params_ || !d_count_params_ ||
            !activateOwningDevice("recurrent sequence advancement"))
            return false;
        // This is the same resident real-length kernel as an attention append.
        // There is no payload copy, host count, allocation, or synchronization.
        for (int request = 0; request < request_count; ++request)
            cuda_kv_sequence_state_advance_dynamic(
                d_head_params_ + request, d_count_params_ + request,
                rows_device ? rows_device + request : nullptr,
                captured_rows, max_seq_len_, static_cast<cudaStream_t>(stream));
        return cudaGetLastError() == cudaSuccess;
    }

    bool CUDARingKVCacheBase::importSequenceOnlyState(int seq_idx, int tokens, void *stream)
    {
        requireGPUExecutionStream(stream, "CUDARingKVCacheBase::importSequenceOnlyState");
        if (n_layers_ != 0 || seq_idx < 0 || seq_idx >= batch_size_ ||
            tokens < 0 || tokens > max_seq_len_ || !d_head_params_ || !d_count_params_ ||
            !activateOwningDevice("recurrent prefix frontier import"))
            return false;
        return cuda_kv_sequence_state_set(
            d_head_params_ + seq_idx, d_count_params_ + seq_idx,
            tokens % max_seq_len_, tokens, max_seq_len_,
            static_cast<cudaStream_t>(stream));
    }

    size_t CUDARingKVCacheBase::deviceSequenceStateCheckpointBytes() const
    {
        if (!d_head_params_ || !d_count_params_)
            return 0;
        size_t auxiliaryBytes=0;
        if(const auto *aux=auxiliaryState())
            for(int sequence=0;sequence<batch_size_;++sequence)
                auxiliaryBytes=std::max(auxiliaryBytes,aux->checkpointCapacity(sequence));
        return sequence_geometry_.checkpointBytes()+auxiliaryBytes;
    }

    bool CUDARingKVCacheBase::captureDeviceSequenceStateCheckpoint(
        int seq_idx,
        void *checkpoint_device,
        size_t checkpoint_bytes,
        void *stream,
        std::string *error) const
    {
        requireGPUExecutionStream(
            stream,
            "CUDARingKVCacheBase::captureDeviceSequenceStateCheckpoint");
        const size_t required_bytes = deviceSequenceStateCheckpointBytes();
        if (!checkpoint_device ||
            seq_idx < 0 || seq_idx >= batch_size_ ||
            required_bytes == 0 || checkpoint_bytes < required_bytes)
        {
            if (error)
            {
                *error =
                    "invalid CUDA device sequence-state checkpoint capture request";
            }
            return false;
        }
        if (!activateOwningDevice(
                "device sequence-state checkpoint capture",
                error))
        {
            return false;
        }

        const bool enqueued = cuda_kv_sequence_state_checkpoint_capture(
            d_head_params_,
            d_count_params_,
            static_cast<int *>(checkpoint_device),
            sequence_geometry_.rows(),
            batch_size_,
            seq_idx,
            static_cast<cudaStream_t>(stream));
        if (!enqueued && error)
        {
            *error =
                "failed to enqueue CUDA device sequence-state checkpoint capture";
        }
        if(enqueued)if(const auto *aux=auxiliaryState())
            aux->captureCheckpoint(seq_idx,
                {static_cast<std::byte *>(checkpoint_device)+sequence_geometry_.checkpointBytes(),
                 checkpoint_bytes-sequence_geometry_.checkpointBytes(),CacheAuxiliaryMemoryDomain::Device},stream);
        return enqueued;
    }

    bool CUDARingKVCacheBase::restoreDeviceSequenceStateCheckpoint(
        int seq_idx,
        const void *checkpoint_device,
        size_t checkpoint_bytes,
        void *stream,
        std::string *error)
    {
        requireGPUExecutionStream(
            stream,
            "CUDARingKVCacheBase::restoreDeviceSequenceStateCheckpoint");
        const size_t required_bytes = deviceSequenceStateCheckpointBytes();
        if (!checkpoint_device ||
            seq_idx < 0 || seq_idx >= batch_size_ ||
            required_bytes == 0 || checkpoint_bytes < required_bytes)
        {
            if (error)
            {
                *error =
                    "invalid CUDA device sequence-state checkpoint restore request";
            }
            return false;
        }
        if (!activateOwningDevice(
                "device sequence-state checkpoint restore",
                error))
        {
            return false;
        }

        const bool enqueued = cuda_kv_sequence_state_checkpoint_restore(
            d_head_params_,
            d_count_params_,
            static_cast<const int *>(checkpoint_device),
            sequence_geometry_.rows(),
            batch_size_,
            seq_idx,
            static_cast<cudaStream_t>(stream));
        if (!enqueued)
        {
            if (error)
            {
                *error =
                    "failed to enqueue CUDA device sequence-state checkpoint restore";
            }
            return false;
        }

        for (int layer = 0; layer < n_layers_; ++layer)
        {
            onResetLayerSequenceState(layer, seq_idx);
        }
        if(auto *aux=auxiliaryState())aux->restoreCheckpoint(seq_idx,
            {const_cast<std::byte *>(static_cast<const std::byte *>(checkpoint_device))+sequence_geometry_.checkpointBytes(),
             checkpoint_bytes-sequence_geometry_.checkpointBytes(),CacheAuxiliaryMemoryDomain::Device},stream);
        return true;
    }

    const int *CUDARingKVCacheBase::deviceDynamicAppendCountPtr(int layer, int seq_idx) const
    {
        if (!validLayerSeq(layer, seq_idx) || append_count_sources_.empty())
            return nullptr;
        const int idx = layer * batch_size_ + seq_idx;
        return append_count_sources_[static_cast<size_t>(idx)];
    }

    bool CUDARingKVCacheBase::setDeviceSequenceState(
        int layer,
        int seq_idx,
        int head,
        int count,
        void *gpu_stream)
    {
        requireGPUExecutionStream(
            gpu_stream,
            "CUDARingKVCacheBase::setDeviceSequenceState");
        if (!validLayerSeq(layer, seq_idx) ||
            !d_head_params_ ||
            !d_count_params_ ||
            head < 0 ||
            head >= max_seq_len_ ||
            count < 0 ||
            count > max_seq_len_)
            return false;
        if (!activateOwningDevice("sequence-state replacement"))
            return false;

        const int idx = layer * batch_size_ + seq_idx;
        return cuda_kv_sequence_state_set(
            &d_head_params_[idx],
            &d_count_params_[idx],
            head,
            count,
            max_seq_len_,
            static_cast<cudaStream_t>(gpu_stream));
    }

    bool CUDARingKVCacheBase::evictOldestDeviceSequenceState(
        int layer,
        int seq_idx,
        int num_tokens,
        void *gpu_stream)
    {
        requireGPUExecutionStream(
            gpu_stream,
            "CUDARingKVCacheBase::evictOldestDeviceSequenceState");
        if (!validLayerSeq(layer, seq_idx) ||
            num_tokens < 0 ||
            !d_head_params_ ||
            !d_count_params_)
        {
            return false;
        }
        if (!activateOwningDevice("oldest-sequence-state eviction"))
            return false;

        return cuda_kv_sequence_state_evict_oldest(
            d_head_params_,
            d_count_params_,
            n_layers_,
            batch_size_,
            layer,
            seq_idx,
            num_tokens,
            max_seq_len_,
            static_cast<cudaStream_t>(gpu_stream));
    }

    bool CUDARingKVCacheBase::publishSequenceStateFromDeviceMetadata(
        const DeviceSequenceStatePublicationRequest &request,
        std::string *error)
    {
        requireGPUExecutionStream(
            request.stream,
            "CUDARingKVCacheBase::publishSequenceStateFromDeviceMetadata");
        if (!request.valid())
        {
            if (error)
            {
                *error =
                    "invalid CUDA KV device sequence-state publication request";
            }
            return false;
        }
        if (!d_head_params_ || !d_count_params_)
        {
            if (error)
            {
                *error =
                    "CUDA KV device sequence-state publication requires canonical device head/count rows";
            }
            return false;
        }
        if (request.first_seq_idx + request.request_count > batch_size_)
        {
            if (error)
            {
                *error =
                    "CUDA KV device sequence-state publication request exceeds batch size";
            }
            return false;
        }
        const bool captured_base =
            request.basis ==
            DeviceSequenceStatePublicationBasis::CapturedBase;
        const size_t required_checkpoint_bytes =
            deviceSequenceStateCheckpointBytes();
        if (captured_base &&
            (request.request_count != 1 ||
             request.base_sequence_state_checkpoint_device == nullptr ||
             request.base_sequence_state_checkpoint_bytes <
                 required_checkpoint_bytes))
        {
            if (error)
            {
                *error =
                    "CUDA KV captured-base publication requires one complete "
                    "pre-verifier device sequence-state checkpoint";
            }
            return false;
        }
        if (!activateOwningDevice(
                "device sequence-state publication",
                error))
        {
            return false;
        }

        const bool enqueued = cuda_kv_sequence_state_publish(
            d_head_params_,
            d_count_params_,
            request.target_cached_tokens_device,
            request.accepted_state_counts_device,
            request.publication_ok_flags_device,
            captured_base
                ? static_cast<const int *>(
                      request.base_sequence_state_checkpoint_device)
                : nullptr,
            sequence_geometry_.rows(),
            batch_size_,
            request.first_seq_idx,
            request.request_count,
            max_seq_len_,
            static_cast<cudaStream_t>(request.stream));
        if (!enqueued && error)
        {
            *error = "failed to enqueue CUDA KV device sequence-state publication";
        }
        return enqueued;
    }

} // namespace llaminar2
