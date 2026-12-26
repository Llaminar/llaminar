/**
 * @file CUDAPeerPushResources.cpp
 * @brief Exact PMA-owned CUDA P2P inbox and endpoint-table materialization.
 */
#include "CUDAPeerPushResources.h"
#include "utils/Logger.h"

#include <vector>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace llaminar2
{
    namespace
    {
        void requireCUDA(cudaError_t result, const char *operation)
        {
            if (result != cudaSuccess)
                throw std::runtime_error(std::string("CUDA peer push ") + operation + ": " + cudaGetErrorString(result));
        }

        void requireColdOwner(DeviceId device, void *stream)
        {
            if (!device.is_cuda() || reinterpret_cast<std::uintptr_t>(stream) <= 2u)
                throw std::invalid_argument("CUDA peer push requires an original CUDA device and explicit stream");
            int current = -1;
            requireCUDA(cudaGetDevice(&current), "owner query");
            if (current != device.ordinal)
                throw std::logic_error("CUDA peer push materialized on a foreign device");
            cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
            requireCUDA(cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &status), "capture query");
            if (status != cudaStreamCaptureStatusNone)
                throw std::logic_error("CUDA peer push storage cannot grow during capture");
        }
    } // namespace

    CUDAPeerPushResources::CUDAPeerPushResources(DeviceId device, PeerPushLayout layout, int rank,
        const volatile std::uint32_t *abort, void *stream)
        : device_(device), stream_(stream), binding_{nullptr, layout, abort, rank, static_cast<int>(layout.inlineChannels())}
    {}

    std::unique_ptr<CUDAPeerPushResources> CUDAPeerPushResources::create(DeviceId device,
        const PhysicalMemoryOwnerReservation &reserve, PeerPushLayout layout, int rank,
        const volatile std::uint32_t *abort, void *stream)
    {
        requireColdOwner(device, stream);
        if (!reserve.valid() || reserve.allocatorIdentity().device != device ||
            reserve.owner() != PhysicalMemoryOwner::LocalCollective ||
            rank < 0 || rank >= layout.participants || !abort)
            throw std::invalid_argument("CUDA peer push requires its original admitted collective owner");
        std::size_t residency = 0;
        if (!cudaPeerPushResidentCapacity(residency))
            throw std::runtime_error("CUDA peer push occupancy query failed");
        const auto checked = PeerPushLayout::create(layout.bank_elements, layout.participants, residency);
        if (checked.bank_elements != layout.bank_elements || checked.blocks != layout.blocks)
            throw std::invalid_argument("CUDA peer push layout changed after quotation");

        auto owner = std::unique_ptr<CUDAPeerPushResources>(
            new CUDAPeerPushResources(device, layout, rank, abort, stream));
        owner->slab_lease_ = reserve.claimAllocation(layout.inboxBytes() + layout.flagBytes());
        requireCUDA(cudaMalloc(&owner->slab_, owner->slab_lease_.bytes()), "inbox allocation");
        owner->table_lease_ = reserve.claimAllocation(layout.channelTableBytes());
        requireCUDA(cudaMalloc(&owner->table_, owner->table_lease_.bytes()), "endpoint table allocation");
        owner->endpoint_ = {
            static_cast<float *>(owner->slab_),
            reinterpret_cast<std::uint64_t *>(
                static_cast<unsigned char *>(owner->slab_) + layout.inboxBytes()),
        };
        owner->binding_.endpoints = owner->table_;
        requireCUDA(cudaMemsetAsync(owner->slab_, 0, owner->slab_lease_.bytes(),
            static_cast<cudaStream_t>(stream)), "initial inbox and flag zero");
        owner->state_ = State::Unpublished;
        return owner;
    }

    CUDAPeerPushResources::~CUDAPeerPushResources()
    {
        if (!slab_ && !table_) return;
        int previous = -1;
        const bool had_prev = (cudaGetDevice(&previous) == cudaSuccess);
        if (cudaSetDevice(device_.ordinal) != cudaSuccess)
            std::terminate();
        if (state_ != State::Ready && cudaStreamSynchronize(static_cast<cudaStream_t>(stream_)) != cudaSuccess)
            std::terminate();
        if (table_ && cudaFree(table_) != cudaSuccess)
            std::terminate();
        if (slab_ && cudaFree(slab_) != cudaSuccess)
            std::terminate();
        if (had_prev && previous >= 0 && previous != device_.ordinal)
            (void)cudaSetDevice(previous);
    }

    void CUDAPeerPushResources::publish(std::span<const PeerPushEndpoint> peers, void *stream)
    {
        requireColdOwner(device_, stream);
        if (state_ != State::Unpublished || stream != stream_ ||
            peers.size() != std::size_t(binding_.layout.participants) ||
            peers[binding_.rank].inbox != endpoint_.inbox ||
            peers[binding_.rank].flags != endpoint_.flags)
            throw std::logic_error("CUDA peer push publication changed its original lifetime or membership");
        for (std::size_t i = 0; i < peers.size(); ++i)
        {
            if (!peers[i].inbox || !peers[i].flags ||
                reinterpret_cast<std::uintptr_t>(peers[i].inbox) % 16u != 0u ||
                reinterpret_cast<std::uintptr_t>(peers[i].flags) % 64u != 0u)
                throw std::invalid_argument("CUDA peer push has an absent or unaligned original endpoint");
            for (std::size_t j = 0; j < i; ++j)
                if (peers[i].inbox == peers[j].inbox || peers[i].flags == peers[j].flags)
                    throw std::invalid_argument("CUDA peer push contains an aliased participant");
        }
        // One directory per inline channel. The first is the original one.
        std::vector<PeerPushEndpoint> tables;
        tables.reserve(peers.size() * static_cast<std::size_t>(binding_.channels));
        for (std::size_t row = 0; row < static_cast<std::size_t>(binding_.channels); ++row)
            for (const auto &peer : peers) tables.push_back(inlineChannelEndpoint(peer, row));
        state_ = State::Publishing;
        requireCUDA(cudaMemcpyAsync(table_, tables.data(), binding_.layout.channelTableBytes(),
            cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)), "peer directory publication");
        if (const auto result = cudaStreamSynchronize(static_cast<cudaStream_t>(stream)); result != cudaSuccess)
        {
            LOG_ERROR("CUDA peer push cold publication completion failed: " << cudaGetErrorString(result));
            std::terminate();
        }
        state_ = State::Ready;
    }

    void CUDAPeerPushResources::acceptBank(int writer, std::uint16_t *bank)
    {
        if (state_ != State::Ready || binding_.layout.participants != PeerPushBank::participants ||
            writer != 1 - binding_.rank || !bank || reinterpret_cast<std::uintptr_t>(bank) % 16u)
            throw std::invalid_argument("CUDA peer push accepts one aligned receive bank from its only peer");
        const std::lock_guard lock(bank_mutex_);
        if (peer_bank_ == bank) return;
        int previous = -1;
        requireCUDA(cudaGetDevice(&previous), "bank caller query");
        requireCUDA(cudaSetDevice(device_.ordinal), "bank owner selection");
        try
        {
            requireColdOwner(device_, stream_);
            const auto address = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(bank));
            requireCUDA(cudaMemcpyAsync(endpoint_.flags + PeerPushBank::line(binding_.layout, writer) + PeerPushBank::address_word,
                &address, sizeof(address), cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream_)), "bank address publication");
            requireCUDA(cudaStreamSynchronize(static_cast<cudaStream_t>(stream_)), "bank address completion");
        }
        catch (...)
        {
            (void)cudaSetDevice(previous);
            throw;
        }
        requireCUDA(cudaSetDevice(previous), "bank caller restore");
        peer_bank_ = bank;
    }

    const PeerPushBinding &CUDAPeerPushResources::binding() const
    {
        if (state_ != State::Ready)
            throw std::logic_error("Unpublished CUDA peer push storage cannot execute");
        return binding_;
    }
} // namespace llaminar2
