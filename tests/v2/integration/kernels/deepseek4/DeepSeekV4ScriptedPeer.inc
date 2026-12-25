/**
 * @file DeepSeekV4ScriptedPeer.inc
 * @brief The other card of a tensor-parallel pair, played by the test.
 *
 * Its packets lie in the inbox of the tested card before the kernel starts, and its own inbox shows afterwards what the tested card sent. Both halves of
 * CUDAInlineRankSum.cuh can be replayed on one device this way. The epoch starts just below the wrap of the 32-bit tag.
 */
class ScriptedPeer
{
public:
    static constexpr unsigned columns = 4096, laneColumns = 512;

    ScriptedPeer(int rank, cudaStream_t stream)
        : rank_(rank), stream_(stream), inbox_(layout_.inboxBytes() / 8), sent_(inbox_.count), flags_(layout_.flagBytes() / 8), peerFlags_(flags_.count),
          endpoints_(2), abort_(1)
    {
        put(inbox_, std::vector<std::uint64_t>(inbox_.count, 0u));
        put(sent_, std::vector<std::uint64_t>(sent_.count, 0u));
        put(flags_, std::vector<std::uint64_t>(flags_.count, epoch_));
        put(peerFlags_, std::vector<std::uint64_t>(flags_.count, epoch_));
        put(abort_, std::vector<std::uint32_t>{0u});
        std::vector<llaminar2::PeerPushEndpoint> ends(2);
        ends[rank_] = {reinterpret_cast<float *>(inbox_.data), flags_.data};
        ends[1 - rank_] = {reinterpret_cast<float *>(sent_.data), peerFlags_.data};
        put(endpoints_, ends);
    }
    [[nodiscard]] llaminar2::PeerPushBinding binding() const { return {endpoints_.data, layout_, abort_.data, rank_}; }

    /** @brief The other card sends its partial for the exchange that is open now. */
    void deliver(const std::vector<float> &partial)
    {
        std::vector<std::uint64_t> packets(columns);
        for (unsigned c = 0; c < columns; ++c) packets[c] = tag() << 32 | std::uint32_t(qat::bitsOf(partial[c]));
        put(inbox_, packets, slot(1 - rank_));
    }
    /** @brief The other card already sent its part of the exchange after the open one. Its slot is free: neighbouring exchanges use different ones. */
    void deliverNext(const std::vector<float> &partial)
    {
        advance();
        deliver(partial);
        epoch_ -= 1u; // Not across the wrap, where next() skips a number.
    }
    /** @return Whether the kernel closed exactly @p exchanges exchanges on the first lane and none on the others. */
    ::testing::AssertionResult closedFirstLane(unsigned exchanges)
    {
        const auto flags = get(flags_);
        auto wanted = epoch_;
        for (unsigned i = 0; i < exchanges; ++i) wanted = next(wanted);
        for (unsigned lane = 0; lane < columns / laneColumns; ++lane)
            if (flags[flag(lane)] != (lane ? epoch_ : wanted)) return ::testing::AssertionFailure() << "lane " << lane << " shows epoch " << flags[flag(lane)];
        return ::testing::AssertionSuccess();
    }
    /** @return Whether the kernel closed the exchange that it received, on every lane. */
    ::testing::AssertionResult retired()
    {
        const auto flags = get(flags_);
        advance();
        for (unsigned lane = 0; lane < columns / laneColumns; ++lane)
            if (flags[flag(lane)] != epoch_) return ::testing::AssertionFailure() << "lane " << lane << " still shows epoch " << flags[flag(lane)];
        return ::testing::AssertionSuccess();
    }
    /** @return Whether the tested card sent exactly this row under the tag of the open exchange. Closes it, as the next kernel would. */
    ::testing::AssertionResult sent(const float *row)
    {
        const auto all = get(sent_);
        const auto at = slot(rank_);
        auto result = ::testing::AssertionSuccess();
        for (unsigned c = 0; c < columns && result; ++c)
            if (all[at + c] != (tag() << 32 | std::uint32_t(qat::bitsOf(row[c]))))
                result = ::testing::AssertionFailure() << "column " << c << " arrived as " << std::hex << all[at + c] << " in exchange " << tag();
        advance();
        put(flags_, std::vector<std::uint64_t>(flags_.count, epoch_));
        return result;
    }

private:
    [[nodiscard]] static constexpr std::uint64_t next(std::uint64_t epoch) { return std::uint32_t(epoch + 1u) ? epoch + 1u : epoch + 3u; }
    [[nodiscard]] std::uint64_t tag() const { return std::uint32_t(next(epoch_)); }
    [[nodiscard]] std::size_t slot(int source) const { return (std::size_t(tag() & 1u) * 2u + source) * (layout_.bank_elements / 2u); }
    [[nodiscard]] std::size_t flag(unsigned lane) const { return (std::size_t(rank_) * layout_.blocks + lane) * llaminar2::PeerPushLayout::flag_stride; }
    void advance() { epoch_ = next(epoch_); }
    template <class T> void put(DeviceBuffer<T> &to, const std::vector<T> &from, std::size_t at = 0)
    {
        if (cudaStreamSynchronize(stream_) != cudaSuccess ||
            cudaMemcpy(to.data + at, from.data(), from.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess)
            throw std::runtime_error("scripted peer upload failed");
    }
    template <class T> std::vector<T> get(const DeviceBuffer<T> &from)
    {
        std::vector<T> to(from.count);
        if (cudaStreamSynchronize(stream_) != cudaSuccess ||
            cudaMemcpy(to.data(), from.data, to.size() * sizeof(T), cudaMemcpyDeviceToHost) != cudaSuccess)
            throw std::runtime_error("scripted peer download failed");
        return to;
    }

    int rank_;
    cudaStream_t stream_;
    std::uint64_t epoch_ = 0xfffffffdu;
    llaminar2::PeerPushLayout layout_ = llaminar2::PeerPushLayout::create(2u * columns, 2, 64);
    DeviceBuffer<std::uint64_t> inbox_, sent_, flags_, peerFlags_;
    DeviceBuffer<llaminar2::PeerPushEndpoint> endpoints_;
    DeviceBuffer<std::uint32_t> abort_;
};
