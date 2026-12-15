/**
 * @file CapturedTransferChannelDevice.inl
 * @brief Shared bounded CUDA/HIP fused kernels for retained byte lanes.
 *
 * Included by backend bridges which supply system-scope mapped atomics. One
 * lane handles protocol metadata while all lanes copy payload. Small messages
 * use one block; large messages use a separate acquire followed by a parallel
 * copy whose last completed block publishes. No block waits for another block
 * to become resident. CTA barriers and an acquire/release completion chain
 * carry all writers to one system-release publisher. Exact streams and private
 * phase claims protect replay
 * without host observation or allocation. The cursor retains the acquired
 * source offset alongside its exact message until payload publication.
 */

/** @return Fresh peer descriptor word after its release epoch has been acquired. */
__device__ __forceinline__ std::uint64_t capturedTransferPeerWord(const std::uint64_t *word)
{
#if defined(__CUDA_ARCH__)
    return __ldcv(reinterpret_cast<const unsigned long long *>(word));
#elif defined(__HIP_DEVICE_COMPILE__)
    return __builtin_nontemporal_load(word);
#else
    return *word;
#endif
}

/** @return Device/agent-scope acquire load from endpoint-private VRAM cursor state. */
__device__ __forceinline__ std::uint64_t capturedTransferDeviceAcquire64(const std::uint64_t *word)
{
#if defined(__CUDA_ARCH__)
    ::cuda::atomic_ref<std::uint64_t, ::cuda::thread_scope_device> ref(*const_cast<std::uint64_t *>(word));
    return ref.load(::cuda::memory_order_acquire);
#elif defined(__HIP_DEVICE_COMPILE__)
    return __hip_atomic_load(word, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
#else
    return *word;
#endif
}

/** @brief Device/agent-scope release store into endpoint-private VRAM cursor state. */
__device__ __forceinline__ void capturedTransferDeviceRelease64(std::uint64_t *word, std::uint64_t value)
{
#if defined(__CUDA_ARCH__)
    ::cuda::atomic_ref<std::uint64_t, ::cuda::thread_scope_device> ref(*word);
    ref.store(value, ::cuda::memory_order_release);
#elif defined(__HIP_DEVICE_COMPILE__)
    __hip_atomic_store(word, value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#else
    *word = value;
#endif
}

/**
 * @return A fixed-rate device wall timer, independent of shader DVFS.
 * A stalled peer must fail at the declared deadline even while this GPU is
 * power-throttled; converting the maximum shader frequency would stretch it.
 */
__device__ __forceinline__ std::uint64_t capturedTransferWallClock()
{
#if defined(__CUDA_ARCH__)
    unsigned long long value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
    return value;
#elif defined(__HIP_DEVICE_COMPILE__)
    return static_cast<std::uint64_t>(wall_clock64());
#else
    return 0;
#endif
}

/** @return Only this physical channel's original CPU parent requested terminal drain. */
__device__ __forceinline__ bool capturedTransferCancellationRequested(
    CapturedTransferChannelDeviceBinding binding)
{
    return binding.expected.valid() && binding.control->identity.nonce == binding.expected.nonce &&
        binding.control->identity.capacity == binding.expected.capacity &&
        mappedSystemAcquire64(&binding.control->cancelled_nonce) == binding.expected.nonce;
}

/** @brief Publish a terminal peer-visible abort before trapping the failed device work. */
__device__ __forceinline__ void capturedTransferFail(
    CapturedTransferChannelDeviceBinding binding, CapturedTransferStatus status)
{
    auto *phase = reinterpret_cast<unsigned int *>(&binding.cursor->phase);
    bool drain = false;
    if (status == CapturedTransferStatus::Cancelled)
    {
        const bool original = capturedTransferCancellationRequested(binding);
        for (;;)
        {
            const auto previous = atomicCAS(phase, 0u, 0u);
            drain = CapturedTransferChannelProtocol::drainsCancellation(
                static_cast<CapturedTransferPhase>(previous), status, original);
            if (!drain)
            {
                atomicExch(phase, static_cast<unsigned int>(CapturedTransferPhase::Failed));
                break;
            }
            if (atomicCAS(phase, previous, static_cast<unsigned int>(CapturedTransferPhase::Cancelled)) == previous)
                break;
        }
    }
    else
        atomicExch(phase, static_cast<unsigned int>(CapturedTransferPhase::Failed));
    auto *publication = binding.role == CapturedTransferEndpoint::Producer
        ? &binding.control->producer : &binding.control->consumer;
    if (binding.role == CapturedTransferEndpoint::Producer)
        mappedSystemRelease64(&binding.control->producer_header.epoch, kCapturedTransferAbortEpoch);
    mappedSystemRelease64(&publication->epoch, kCapturedTransferAbortEpoch);
    if (drain)
    {
        if (binding.extent_source == CapturedTransferExtentSource::ProducerPublication && binding.device_extent)
            *binding.device_extent = 0;
        return;
    }
#if defined(__CUDA_ARCH__)
    printf("captured_transfer_channel_failure status=%u role=%u nonce=%llu key=%llu completed=%llu\n",
        static_cast<unsigned>(status), static_cast<unsigned>(binding.role),
        static_cast<unsigned long long>(binding.expected.nonce),
        static_cast<unsigned long long>(binding.message.key),
        static_cast<unsigned long long>(binding.cursor->completed_epoch));
    asm volatile("trap;");
#elif defined(__HIP_DEVICE_COMPILE__)
    // The abort epoch is already visible to the peer. A HIP device printf
    // would require a PCIe hostcall buffer on every successful transfer.
    __builtin_verbose_trap("Llaminar transfer", "captured channel published a terminal abort");
#endif
}

/**
 * @brief Acquire one next-generation lease and reject overlapping endpoint execution.
 * @param binding Complete graph-stable alias, message and timeout identity.
 *
 * Atomic phase ownership covers the whole acquire/copy/publication interval.
 * Peer waits use system-scope loads; a stale GPU cache line is never sufficient
 * proof. Only the consumer loads the descriptor, and only after acquiring its
 * exact new epoch. The timeout is per no-progress boundary, not per request.
 */
__device__ __forceinline__ void capturedTransferAcquire(
    CapturedTransferChannelDeviceBinding binding, bool allow_striped = false)
{
    const bool striped = allow_striped && capturedTransferUsesStripedPipeline(binding.message.bytes);
    auto *phase = reinterpret_cast<unsigned int *>(&binding.cursor->phase);
    const auto previous = atomicCAS(phase, static_cast<unsigned int>(CapturedTransferPhase::Idle),
        static_cast<unsigned int>(CapturedTransferPhase::Acquired));
    if (previous != static_cast<unsigned int>(CapturedTransferPhase::Idle))
    {
        if (previous == static_cast<unsigned int>(CapturedTransferPhase::Cancelled) && capturedTransferCancellationRequested(binding))
            capturedTransferFail(binding, CapturedTransferStatus::Cancelled);
        else
            capturedTransferFail(binding, CapturedTransferStatus::InvalidPhase);
        return;
    }
    auto cursor = *binding.cursor;
    // The atomic claim already excludes other invocations. The pure decision
    // sees its own pre-acquisition state, not a second live controller.
    cursor.phase = CapturedTransferPhase::Idle;
    const auto actual = binding.control->identity;
    const auto *peer = binding.role == CapturedTransferEndpoint::Producer
        ? &binding.control->consumer : &binding.control->producer;
    // The graph orders the count writer before acquire. Snapshot once: a
    // producer waiting for the previous acknowledgement must not change the
    // extent of the transaction it is trying to publish.
    const auto source_slice = binding.source_slice ? *binding.source_slice : CapturedTransferSourceSlice{};
    // The original materializer precedes acquire. Snapshot the local signed
    // rows once; the producer's published uint64 extent remains wire authority.
    const auto rows = binding.device_rows
        ? capturedTransferRowBytes(*binding.device_rows, binding.row_bytes, binding.message.bytes)
        : CapturedTransferRowBytes{true, 0};
    if (!rows.valid)
    {
        capturedTransferFail(binding, CapturedTransferStatus::InvalidBinding);
        return;
    }
    const std::uint64_t producer_bytes = binding.source_slice ? source_slice.live_bytes :
        binding.extent_source == CapturedTransferExtentSource::ProducerDevice
            ? (binding.device_rows ? rows.bytes : *binding.device_extent) : 0;
    const auto started = capturedTransferWallClock();
    for (;;)
    {
        CapturedTransferPublication observed;
        const auto full_epoch = mappedSystemAcquire64(&peer->epoch);
        if (binding.role == CapturedTransferEndpoint::Consumer && striped)
        {
            const auto header_epoch = mappedSystemAcquire64(&binding.control->producer_header.epoch);
            if (full_epoch == kCapturedTransferAbortEpoch || header_epoch == kCapturedTransferAbortEpoch)
                observed.epoch = kCapturedTransferAbortEpoch;
            else if (header_epoch == cursor.completed_epoch + 1u)
            {
                observed.epoch = header_epoch;
                observed.message.key = capturedTransferPeerWord(&binding.control->producer_header.message.key);
                observed.message.bytes = capturedTransferPeerWord(&binding.control->producer_header.message.bytes);
            }
            else
            {
                observed.epoch = full_epoch;
                if (full_epoch == cursor.completed_epoch + 1u)
                {
                    observed.message.key = capturedTransferPeerWord(&peer->message.key);
                    observed.message.bytes = capturedTransferPeerWord(&peer->message.bytes);
                }
            }
        }
        else
        {
            observed.epoch = full_epoch;
            if (binding.role == CapturedTransferEndpoint::Consumer &&
                observed.epoch != kCapturedTransferAbortEpoch && observed.epoch == cursor.completed_epoch + 1u)
            {
                observed.message.key = capturedTransferPeerWord(&peer->message.key);
                observed.message.bytes = capturedTransferPeerWord(&peer->message.bytes);
            }
        }
        const auto decision = CapturedTransferChannelProtocol::acquire(
            binding.role, binding.expected, actual, cursor, observed, binding.message,
            binding.extent_source, producer_bytes, source_slice.byte_offset, binding.source_span_bytes, binding.source_offset_origin,
            mappedSystemAcquire64(&binding.control->cancelled_nonce));
        if (decision.ready())
        {
            if (binding.device_rows && binding.role == CapturedTransferEndpoint::Consumer &&
                cursor.acquired_message.bytes != rows.bytes)
            {
                capturedTransferFail(binding, CapturedTransferStatus::MessageMismatch);
                return;
            }
            binding.cursor->acquired_message = cursor.acquired_message;
            binding.cursor->acquired_source_offset = cursor.acquired_source_offset;
            // Only this acquired invocation can initialize the completion
            // cohort. All copy blocks follow this write through the stream
            // dependency or the single-block barrier.
            binding.cursor->completed_payload_blocks = 0;
            if (striped)
            {
                if (binding.role == CapturedTransferEndpoint::Producer)
                {
                    for (unsigned s = 0u; s < kCapturedTransferProtocolStripeCount; ++s)
                        binding.cursor->stripe_completed[s] = 0u;
                    // Publish early header so the consumer can enter its striped copy
                    // grid immediately and overlap H2D with producer D2H across PCIe.
                    binding.control->producer_header.message = cursor.acquired_message;
                    mappedSystemRelease64(&binding.control->producer_header.epoch, decision.epoch);
                }
                else
                {
                    for (unsigned s = 0u; s < kCapturedTransferProtocolStripeCount; ++s)
                        binding.cursor->stripe_poller[s] = 0u;
                }
            }
            if (binding.extent_source == CapturedTransferExtentSource::ProducerPublication && binding.device_extent)
                *binding.device_extent = cursor.acquired_message.bytes;
            return;
        }
        if (decision.status != CapturedTransferStatus::WaitForPeer)
        {
            capturedTransferFail(binding, decision.status);
            return;
        }
        if (capturedTransferWallClock() - started >= binding.timeout_ticks)
        {
            capturedTransferFail(binding, CapturedTransferStatus::TimedOut);
            return;
        }
#if defined(__CUDA_ARCH__)
        __nanosleep(64u);
#elif defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_s_sleep(1u);
#endif
    }
}

/**
 * @brief Release the exact message after acquiring every payload writer.
 * @param binding Same immutable endpoint/message as the acquire operation.
 *
 * Publishing is a distinct transient phase so a duplicate release cannot
 * race the successful publisher. Descriptor stores precede the system-release
 * epoch; the local Idle store is last so the next replay cannot acquire a
 * half-published cursor. No other endpoint's publication is ever overwritten.
 */
__device__ __forceinline__ void capturedTransferPublish(CapturedTransferChannelDeviceBinding binding)
{
    auto *phase = reinterpret_cast<unsigned int *>(&binding.cursor->phase);
    if (atomicCAS(phase, static_cast<unsigned int>(CapturedTransferPhase::Acquired),
            static_cast<unsigned int>(CapturedTransferPhase::Publishing)) !=
        static_cast<unsigned int>(CapturedTransferPhase::Acquired))
    {
        capturedTransferFail(binding, CapturedTransferStatus::InvalidPhase);
        return;
    }
    auto cursor = *binding.cursor;
    cursor.phase = CapturedTransferPhase::Acquired;
    auto *owned = binding.role == CapturedTransferEndpoint::Producer
        ? &binding.control->producer : &binding.control->consumer;
    CapturedTransferPublication publication{.epoch = mappedSystemAcquire64(&owned->epoch)};
    // Existing phase, message and epoch faults win before explicit cancellation.
    // Copies have all joined this final publisher; no CTA barrier can diverge.
    const auto decision = CapturedTransferChannelProtocol::preparePublication(cursor, publication,
        binding.message,binding.extent_source,mappedSystemAcquire64(&binding.control->cancelled_nonce),binding.expected.nonce);
    if (!decision.ready())
    {
        capturedTransferFail(binding, decision.status);
        return;
    }
    owned->message = publication.message;
    mappedSystemRelease64(&owned->epoch, publication.epoch);
    binding.cursor->completed_epoch = cursor.completed_epoch;
    binding.cursor->acquired_message = {};
    binding.cursor->acquired_source_offset = 0;
    __threadfence();
    atomicExch(phase, static_cast<unsigned int>(CapturedTransferPhase::Idle));
}

/**
 * @brief Copy the acquired extent and let the last completed block publish it.
 * @tparam VectorAligned Whether both immutable addresses are sixteen-byte aligned.
 * @param binding Acquired private cursor and complete message identity.
 * @param destination Stable mapped or device destination.
 * @param source Stable device or mapped source.
 * @param copy_block Block index within this original message, independent of batch grid Y.
 * @param copy_blocks Positive block count for this original cursor and publication.
 *
 * A CTA barrier orders every writer before its block's release/acquire RMW.
 * The RMW modification order chains all blocks to the last one, which performs
 * the existing system-release publication. That transitive happens-before
 * chain covers the payload without a system fence in every lane. A relaxed
 * atomic counter would not suffice. CUDA's PTX causality-order contract and
 * HIP's workgroup barrier/agent acquire-release semantics provide these edges.
 *
 * This is a completion counter, not a grid barrier: finished blocks retire
 * immediately, leaving resources for unscheduled blocks. The consumer follows
 * the same rule before acknowledging, so a producer cannot overwrite a slot
 * while any consumer lane still reads it. Empty extents still release once.
 */
/**
 * @brief Wait until producer stripe s is published and system-coherent for this consumer CTA.
 *
 * Uses a single-claimant VRAM-cached poller so at most one CTA polls PCIe while
 * all other CTAs spin on L2-cached VRAM (zero PCIe polling storm, zero inter-block
 * residency deadlock even on a 1-SM device). After observing readiness, every
 * non-poller CTA performs one system-scope acquire load against the exact producer
 * release address to guarantee L1/L2 coherence on both CUDA PTX and AMD HSA/gfx906.
 *
 * @return 0 if ready, 1 on PeerAborted, 2 on Cancelled, 3 on TimedOut.
 */
__device__ __forceinline__ unsigned int capturedTransferAwaitConsumerStripe(
    CapturedTransferChannelDeviceBinding binding, unsigned int s, std::uint64_t lease_epoch)
{
    const auto acquire_exact_peer = [&]() {
        if (s + 1u < kCapturedTransferProtocolStripeCount)
        {
            const auto se = mappedSystemAcquire64(&binding.control->producer_stripe_epoch[s]);
            if (se != lease_epoch)
                (void)mappedSystemAcquire64(&binding.control->producer.epoch);
        }
        else
        {
            (void)mappedSystemAcquire64(&binding.control->producer.epoch);
        }
    };

    const auto local_ready = capturedTransferDeviceAcquire64(&binding.cursor->consumer_stripe_ready[s]);
    if (local_ready == lease_epoch)
    {
        acquire_exact_peer();
        return 0u;
    }
    if (local_ready == kCapturedTransferAbortEpoch)
        return capturedTransferCancellationRequested(binding) ? 2u : 1u;

    if (atomicCAS(&binding.cursor->stripe_poller[s], 0u, 1u) == 0u)
    {
        const auto started = capturedTransferWallClock();
        for (;;)
        {
            const auto full_ep = mappedSystemAcquire64(&binding.control->producer.epoch);
            if (full_ep == kCapturedTransferAbortEpoch)
            {
                capturedTransferDeviceRelease64(&binding.cursor->consumer_stripe_ready[s], kCapturedTransferAbortEpoch);
                return capturedTransferCancellationRequested(binding) ? 2u : 1u;
            }
            const auto stripe_ep = (s + 1u < kCapturedTransferProtocolStripeCount)
                ? mappedSystemAcquire64(&binding.control->producer_stripe_epoch[s])
                : full_ep;
            if (stripe_ep == lease_epoch || full_ep == lease_epoch)
            {
                capturedTransferDeviceRelease64(&binding.cursor->consumer_stripe_ready[s], lease_epoch);
                return 0u;
            }
            if (capturedTransferCancellationRequested(binding))
            {
                capturedTransferDeviceRelease64(&binding.cursor->consumer_stripe_ready[s], kCapturedTransferAbortEpoch);
                return 2u;
            }
            if (capturedTransferWallClock() - started >= binding.timeout_ticks)
            {
                capturedTransferDeviceRelease64(&binding.cursor->consumer_stripe_ready[s], kCapturedTransferAbortEpoch);
                return 3u;
            }
#if defined(__CUDA_ARCH__)
            __nanosleep(64u);
#elif defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_s_sleep(1u);
#endif
        }
    }

    for (;;)
    {
        const auto v = capturedTransferDeviceAcquire64(&binding.cursor->consumer_stripe_ready[s]);
        if (v == lease_epoch)
        {
            acquire_exact_peer();
            return 0u;
        }
        if (v == kCapturedTransferAbortEpoch)
            return capturedTransferCancellationRequested(binding) ? 2u : 1u;
#if defined(__CUDA_ARCH__)
        __nanosleep(64u);
#elif defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_s_sleep(1u);
#endif
    }
}

template<bool VectorAligned, bool AllowStriped = false>
__device__ __forceinline__ void capturedTransferCopyAndPublish(
    CapturedTransferChannelDeviceBinding binding, void *destination, const void *source,
    unsigned copy_block, unsigned copy_blocks)
{
    if (binding.cursor->phase == CapturedTransferPhase::Cancelled && capturedTransferCancellationRequested(binding))
    {
        if (threadIdx.x == 0) capturedTransferFail(binding, CapturedTransferStatus::Cancelled);
        return;
    }
    const auto bytes = binding.cursor->acquired_message.bytes;
    if (binding.cursor->phase != CapturedTransferPhase::Acquired || bytes > binding.message.bytes || !copy_blocks || copy_block >= copy_blocks ||
        binding.cursor->acquired_message.key != binding.message.key)
    {
        if (threadIdx.x == 0) capturedTransferFail(binding, CapturedTransferStatus::MessageMismatch);
        return;
    }
    const auto source_offset = binding.cursor->acquired_source_offset;
    if (binding.source_slice ? source_offset > binding.source_span_bytes || bytes > binding.source_span_bytes - source_offset
        : source_offset != 0)
    {
        if (threadIdx.x == 0) capturedTransferFail(binding, CapturedTransferStatus::InvalidBinding);
        return;
    }
    // Only producers have a source slice. Acquire retained this offset before
    // any wait; copy never reloads a later descriptor or sends its source span.
    source = static_cast<const std::uint8_t *>(source) + source_offset;

    if constexpr (AllowStriped)
    {
        if (capturedTransferUsesStripedPipeline(binding.message.bytes))
        {
            const std::uint64_t lease_epoch = binding.cursor->completed_epoch + 1u;
            auto *const dst_bytes = static_cast<std::uint8_t *>(destination);
            const auto *const src_bytes = static_cast<const std::uint8_t *>(source);
            if (binding.role == CapturedTransferEndpoint::Producer)
            {
                for (unsigned s = 0u; s < kCapturedTransferProtocolStripeCount; ++s)
                {
                    const auto span = capturedTransferStripeSpan(bytes, s, kCapturedTransferProtocolStripeCount);
                    const std::uint64_t stripe_bytes = span.end - span.begin;
                    if (stripe_bytes > 0u)
                    {
                        if constexpr (VectorAligned)
                            mappedHostCopyVectorBody(
                                reinterpret_cast<uint4 *>(dst_bytes + span.begin),
                                reinterpret_cast<const uint4 *>(src_bytes + span.begin),
                                stripe_bytes, copy_block, copy_blocks);
                        else
                            mappedHostCopyByteBody(
                                dst_bytes + span.begin, src_bytes + span.begin,
                                stripe_bytes, copy_block, copy_blocks);
                    }
                    __syncthreads();
                    if (threadIdx.x == 0u)
                    {
                        const auto completed = copy_blocks == 1u ? 0u
                            : capturedTransferJoinBlock(&binding.cursor->stripe_completed[s]);
                        if (completed >= copy_blocks)
                            capturedTransferFail(binding, CapturedTransferStatus::InvalidPhase);
                        else if (completed + 1u == copy_blocks)
                        {
                            if (s + 1u < kCapturedTransferProtocolStripeCount)
                                mappedSystemRelease64(&binding.control->producer_stripe_epoch[s], lease_epoch);
                            else
                                capturedTransferPublish(binding);
                        }
                    }
                }
                return;
            }
            else
            {
                // One shared status slot per stripe avoids any cross-iteration WAR hazard
                // between warps when a stripe is empty (e.g. live_bytes == 0 replays).
                __shared__ unsigned int s_stripe_status[kCapturedTransferProtocolStripeCount];
                for (unsigned s = 0u; s < kCapturedTransferProtocolStripeCount; ++s)
                {
                    if (threadIdx.x == 0u)
                        s_stripe_status[s] = capturedTransferAwaitConsumerStripe(binding, s, lease_epoch);
                    __syncthreads();
                    const unsigned int status_code = s_stripe_status[s];
                    if (status_code != 0u)
                    {
                        if (threadIdx.x == 0u)
                        {
                            const auto status = (status_code == 2u)
                                ? CapturedTransferStatus::Cancelled
                                : (status_code == 3u
                                    ? CapturedTransferStatus::TimedOut
                                    : CapturedTransferStatus::PeerAborted);
                            capturedTransferFail(binding, status);
                        }
                        return;
                    }
                    const auto span = capturedTransferStripeSpan(bytes, s, kCapturedTransferProtocolStripeCount);
                    const std::uint64_t stripe_bytes = span.end - span.begin;
                    if (stripe_bytes > 0u)
                    {
                        if constexpr (VectorAligned)
                            mappedHostCopyVectorBody(
                                reinterpret_cast<uint4 *>(dst_bytes + span.begin),
                                reinterpret_cast<const uint4 *>(src_bytes + span.begin),
                                stripe_bytes, copy_block, copy_blocks);
                        else
                            mappedHostCopyByteBody(
                                dst_bytes + span.begin, src_bytes + span.begin,
                                stripe_bytes, copy_block, copy_blocks);
                    }
                }
                __syncthreads();
                if (threadIdx.x == 0u)
                {
                    const auto completed = copy_blocks == 1u ? 0u
                        : capturedTransferJoinBlock(&binding.cursor->completed_payload_blocks);
                    if (completed >= copy_blocks)
                        capturedTransferFail(binding, CapturedTransferStatus::InvalidPhase);
                    else if (completed + 1u == copy_blocks)
                        capturedTransferPublish(binding);
                }
                return;
            }
        }
    }

    if constexpr (VectorAligned)
        mappedHostCopyVectorBody(static_cast<uint4 *>(destination), static_cast<const uint4 *>(source), bytes, copy_block, copy_blocks);
    else
        mappedHostCopyByteBody(static_cast<std::uint8_t *>(destination), static_cast<const std::uint8_t *>(source), bytes, copy_block, copy_blocks);
    __syncthreads();
    if (threadIdx.x == 0)
    {
        // The single-block case needs no counter. In the multi-block case,
        // acquire/release tickets both identify the last *completed* copy
        // block and acquire all previous blocks' payload accesses. The final
        // peer-visible release belongs to that one publisher, not each lane.
        const auto completed = copy_blocks == 1 ? 0u
            : capturedTransferJoinBlock(&binding.cursor->completed_payload_blocks);
        if (completed >= copy_blocks)
            capturedTransferFail(binding, CapturedTransferStatus::InvalidPhase);
        else if (completed + 1u == copy_blocks)
            capturedTransferPublish(binding);
    }
}

/** @brief One-wave protocol acquire preceding a large parallel copy.
 * @param binding Complete immutable message and private cursor. */
__global__ void capturedTransferAcquireKernel(CapturedTransferChannelDeviceBinding binding)
{
    if (threadIdx.x == 0) capturedTransferAcquire(binding, /*allow_striped=*/true);
}

/** @brief Large-message parallel copy with completion-owned publication.
 * @tparam VectorAligned Capture-frozen source/destination alignment.
 * @param binding Stream-ordered acquired contract.
 * @param destination Stable destination alias.
 * @param source Stable source alias. */
template<bool VectorAligned>
__global__ __launch_bounds__(256) void capturedTransferCopyPublishKernel(
    CapturedTransferChannelDeviceBinding binding, void *destination, const void *source)
{
    capturedTransferCopyAndPublish<VectorAligned, true>(binding, destination, source, blockIdx.x, gridDim.x);
}

/** @brief Complete bounded message in one cooperative block, without a host boundary.
 * @tparam VectorAligned Capture-frozen source/destination alignment.
 * @param binding Complete protocol identity and extent authority.
 * @param destination Stable destination alias.
 * @param source Stable source alias. */
template<bool VectorAligned>
__global__ __launch_bounds__(256) void capturedTransferFusedKernel(
    CapturedTransferChannelDeviceBinding binding, void *destination, const void *source)
{
    if (binding.skip_if_device_word_nonzero && *binding.skip_if_device_word_nonzero != 0)
        return;
    if (threadIdx.x == 0) capturedTransferAcquire(binding);
    __syncthreads();
    capturedTransferCopyAndPublish<VectorAligned>(binding, destination, source, blockIdx.x, gridDim.x);
}

/**
 * @brief Complete one independent small endpoint per CTA, preserving its original cursor.
 * @param batch Validated by-value packet; each CTA publishes only its own message.
 */
__global__ __launch_bounds__(256) void capturedTransferBatchFusedKernel(CapturedTransferChannelBatch batch)
{
    const auto &entry = batch.entries[blockIdx.y];
    if (threadIdx.x == 0) capturedTransferAcquire(entry.binding);
    __syncthreads();
    if (entry.vector_aligned)
        capturedTransferCopyAndPublish<true>(entry.binding, entry.destination, entry.source, 0, 1);
    else
        capturedTransferCopyAndPublish<false>(entry.binding, entry.destination, entry.source, 0, 1);
}

/** @brief Acquire every independent large endpoint before the same-stream payload grid.
 * @param batch Original per-endpoint identities; there is no batch cursor. */
__global__ void capturedTransferBatchAcquireKernel(CapturedTransferChannelBatch batch)
{
    if (threadIdx.x == 0) capturedTransferAcquire(batch.entries[blockIdx.y].binding);
}

/**
 * @brief Copy large messages with local block coordinates and one original publisher each.
 * @param batch Original endpoint aliases plus immutable backend copy geometry.
 */
__global__ __launch_bounds__(256) void capturedTransferBatchCopyPublishKernel(CapturedTransferChannelBatch batch)
{
    const auto &entry = batch.entries[blockIdx.y];
    if (blockIdx.x >= entry.copy_blocks) return;
    if (entry.vector_aligned)
        capturedTransferCopyAndPublish<true>(entry.binding, entry.destination, entry.source, blockIdx.x, entry.copy_blocks);
    else
        capturedTransferCopyAndPublish<false>(entry.binding, entry.destination, entry.source, blockIdx.x, entry.copy_blocks);
}

/**
 * @brief Acquire, gather/scatter up to 8 contiguous INT32 fields, and publish in 1 CTA / 1 RTT.
 * @param packet Validated by-value descriptor retaining the single channel cursor and all field pointers.
 */
__global__ __launch_bounds__(256) void capturedTransferPackedFusedKernel(
    CapturedTransferPackedMessage packet)
{
    if (threadIdx.x == 0) capturedTransferAcquire(packet.binding);
    __syncthreads();
    if (packet.binding.cursor->phase == CapturedTransferPhase::Cancelled &&
        capturedTransferCancellationRequested(packet.binding))
    {
        if (threadIdx.x == 0) capturedTransferFail(packet.binding, CapturedTransferStatus::Cancelled);
        return;
    }
    const auto bytes = packet.binding.cursor->acquired_message.bytes;
    if (packet.binding.cursor->phase != CapturedTransferPhase::Acquired ||
        bytes != packet.binding.message.bytes ||
        packet.binding.cursor->acquired_message.key != packet.binding.message.key)
    {
        if (threadIdx.x == 0) capturedTransferFail(packet.binding, CapturedTransferStatus::MessageMismatch);
        return;
    }
    const bool producer = (packet.binding.role == CapturedTransferEndpoint::Producer);
    auto *mapped_u32 = static_cast<std::uint32_t *>(packet.mapped_payload);
    // Ascending field order guarantees even legal same-pointer aliases (Kind::Condition pos==len)
    // are written sequentially by the exact same lane with zero data race.
    for (unsigned f = 0; f < packet.field_count; ++f)
    {
        const auto &field = packet.fields[f];
        const unsigned words = field.bytes >> 2u;
        const unsigned off_words = field.payload_offset >> 2u;
        auto *dev_u32 = static_cast<std::uint32_t *>(field.device_bytes);
        for (unsigned w = threadIdx.x; w < words; w += blockDim.x)
        {
            if (producer)
                mapped_u32[off_words + w] = dev_u32[w];
            else
                dev_u32[w] = mapped_u32[off_words + w];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) capturedTransferPublish(packet.binding);
}

/** @brief Reject incomplete/mismatched native activation receipt before model roots.
 * @param binding Immutable original geometry and participant-local native evidence.
 * This node follows the whole completed-prefix launch, never a single channel
 * or an enclosing timer. Failure stays sticky and traps through original GPU
 * fatal execution; no partial payload can advance model/KV state.
 */
__global__ void pipelineActivationFanoutValidationKernel(PipelineActivationFanoutValidation binding)
{
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    // Native system-scope loads exist only in the device compilation pass.
    // The host pass emits this kernel's launch stub, not a validation path.
    if (threadIdx.x != 0) return;
    const auto &state = *binding.state;
#if defined(__CUDA_ARCH__)
    ::cuda::atomic_ref<std::uint32_t, ::cuda::thread_scope_system> original_abort(
        *const_cast<std::uint32_t *>(binding.completion.abortAddress()));
    const auto abort = original_abort.load(::cuda::memory_order_acquire);
#elif defined(__HIP_DEVICE_COMPILE__)
    const auto abort = __hip_atomic_load(binding.completion.abortAddress(), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
    const auto error = atomicAdd(&binding.state->first_error, 0);
    const bool original_ready = !binding.original_receive.valid() ||
        binding.original_receive.status(state.header.message.bytes,
            mappedSystemAcquire64(binding.original_receive.cancellationAddress()),
            state.header.epoch, state.header.message) == CapturedTransferStatus::Ready;
    if (original_ready && pipelineActivationFanoutHeaderMatches(*binding.rows, binding.row_bytes, binding.capacity,
            binding.expected_key, state.header) &&
        binding.completion.matches(binding.allocation, binding.scope, state.header.epoch,
            state.header.message.bytes, binding.native_message, abort, error)) return;
    atomicCAS(&binding.state->first_error, 0, 1);
#if defined(__CUDA_ARCH__)
    printf("pipeline_activation_fanout_failure key=%llu epoch=%llu bytes=%llu error=%d\n",
        static_cast<unsigned long long>(state.header.message.key),
        static_cast<unsigned long long>(state.header.epoch),
        static_cast<unsigned long long>(state.header.message.bytes), error);
    asm volatile("trap;");
#elif defined(__HIP_DEVICE_COMPILE__)
    __builtin_verbose_trap("Llaminar transfer", "pipeline fanout header or completion does not match the source");
#endif
#endif
}
