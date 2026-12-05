/**
 * @file MoEOverlayAnonymousBackingChannel.h
 * @brief Setup-only SCM_RIGHTS channel for original node-local MPI members.
 *
 * MPI carries the random abstract socket capability and expected process
 * identities; the kernel transfers the one live descriptor and verifies
 * both ends. No rank looks up another process's descriptors or faults pages
 * here. The abstract name is retired exclusively with the listener FD.
 */
#pragma once

#include <array>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <poll.h>
#include <stdexcept>
#include <system_error>
#include <sys/random.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <utility>

namespace llaminar2::detail
{
    /** @brief One exact setup socket or received descriptor. */
    class AnonymousBackingFD final
    {
    public:
        explicit AnonymousBackingFD(int fd) noexcept : fd_(fd) {}
        ~AnonymousBackingFD() { if (fd_ >= 0) ::close(fd_); }
        AnonymousBackingFD(const AnonymousBackingFD &) = delete;
        AnonymousBackingFD(AnonymousBackingFD &&other) noexcept : fd_(other.release()) {}
        int get() const noexcept { return fd_; }
        int release() noexcept { return std::exchange(fd_, -1); }
    private:
        int fd_;
    };

    /** @brief MPI-only bootstrap identity; never a pathname or backing payload. */
    struct AnonymousBackingEndpoint final
    {
        std::uint64_t publisher_pid = 0;
        std::array<unsigned char, 16> nonce{};
    };
    static_assert(sizeof(AnonymousBackingEndpoint) == 24);

    /** @brief Original session object publication, bounded by the same MPI setup deadline. */
    class AnonymousBackingListener final
    {
    public:
        using Clock = std::chrono::steady_clock;
        AnonymousBackingListener() : listener_(socket())
        {
            endpoint_.publisher_pid = static_cast<std::uint64_t>(::getpid());
            std::size_t done = 0;
            while (done != endpoint_.nonce.size())
            {
                const auto n = ::getrandom(endpoint_.nonce.data() + done, endpoint_.nonce.size() - done, GRND_NONBLOCK);
                if (n < 0 && errno == EINTR) continue;
                if (n < 0) fail("Cannot obtain node-local backing rendezvous nonce");
                if (n == 0) throw std::runtime_error("Incomplete node-local backing rendezvous nonce");
                done += static_cast<std::size_t>(n);
            }
            const auto address = addressFor(endpoint_);
            if (::bind(listener_.get(), reinterpret_cast<const sockaddr *>(&address), addressBytes()) ||
                ::listen(listener_.get(), 1))
                fail("Cannot bind original node-local backing rendezvous");
        }

        /** @return The original listener capability for the MPI-authenticated recipient only. */
        const AnonymousBackingEndpoint &endpoint() const noexcept { return endpoint_; }

        /** @brief Wait for the exact peer and pass precisely one live original backing FD. */
        void publish(int file, std::uint64_t peer, Clock::time_point deadline) const
        {
            wait(listener_.get(), POLLIN, deadline);
            AnonymousBackingFD connection(::accept4(listener_.get(), nullptr, nullptr, SOCK_CLOEXEC | SOCK_NONBLOCK));
            if (connection.get() < 0) fail("Cannot accept original node-local backing recipient");
            requirePeer(connection.get(), peer);
            char body = 'B';
            iovec payload{&body, sizeof(body)};
            alignas(cmsghdr) std::array<char, CMSG_SPACE(sizeof(int))> control{};
            msghdr message{};
            message.msg_iov = &payload; message.msg_iovlen = 1;
            message.msg_control = control.data(); message.msg_controllen = control.size();
            auto *header = CMSG_FIRSTHDR(&message);
            header->cmsg_level = SOL_SOCKET; header->cmsg_type = SCM_RIGHTS; header->cmsg_len = CMSG_LEN(sizeof(int));
            std::memcpy(CMSG_DATA(header), &file, sizeof(file));
            wait(connection.get(), POLLOUT, deadline);
            if (::sendmsg(connection.get(), &message, MSG_NOSIGNAL) != sizeof(body))
                fail("Cannot send original node-local backing descriptor");
        }

        /** @brief Authenticate the original publisher and receive one non-inheritable descriptor. */
        static AnonymousBackingFD acquire(const AnonymousBackingEndpoint &endpoint, Clock::time_point deadline)
        {
            auto connection = socket();
            const auto address = addressFor(endpoint);
            // Linux abstract AF_UNIX connect either reaches the registered
            // listener immediately or reports a precise startup failure.
            if (::connect(connection.get(), reinterpret_cast<const sockaddr *>(&address), addressBytes()))
                fail("Cannot connect to original node-local backing publisher");
            requirePeer(connection.get(), endpoint.publisher_pid);
            wait(connection.get(), POLLIN, deadline);
            char body = 0;
            iovec payload{&body, sizeof(body)};
            alignas(cmsghdr) std::array<char, CMSG_SPACE(sizeof(int))> control{};
            msghdr message{};
            message.msg_iov = &payload; message.msg_iovlen = 1;
            message.msg_control = control.data(); message.msg_controllen = control.size();
            const auto received = ::recvmsg(connection.get(), &message, MSG_CMSG_CLOEXEC);
            if (received < 0) fail("Cannot receive original node-local backing descriptor");
            int descriptor = -1;
            unsigned rights = 0;
            bool malformed = false;
            for (auto *header = CMSG_FIRSTHDR(&message); header; header = CMSG_NXTHDR(&message, header))
            {
                if (header->cmsg_level != SOL_SOCKET || header->cmsg_type != SCM_RIGHTS || header->cmsg_len < CMSG_LEN(0))
                { malformed = true; continue; }
                const auto bytes = header->cmsg_len - CMSG_LEN(0);
                malformed |= bytes % sizeof(int) != 0;
                for (std::size_t offset = 0; offset + sizeof(int) <= bytes; offset += sizeof(int))
                {
                    int fd;
                    std::memcpy(&fd, CMSG_DATA(header) + offset, sizeof(fd));
                    if (rights++ == 0) descriptor = fd;
                    else ::close(fd);
                }
            }
            AnonymousBackingFD original(descriptor);
            if (malformed || received != sizeof(body) || body != 'B' || rights != 1 ||
                (message.msg_flags & (MSG_TRUNC | MSG_CTRUNC)))
                throw std::runtime_error("Invalid node-local backing ancillary envelope");
            return original;
        }

    private:
        static constexpr socklen_t addressBytes() noexcept { return offsetof(sockaddr_un, sun_path) + 1 + 16; }
        static sockaddr_un addressFor(const AnonymousBackingEndpoint &endpoint) noexcept
        {
            sockaddr_un address{};
            address.sun_family = AF_UNIX;
            std::memcpy(address.sun_path + 1, endpoint.nonce.data(), endpoint.nonce.size());
            return address;
        }
        [[noreturn]] static void fail(const char *reason) { throw std::system_error(errno, std::generic_category(), reason); }
        static AnonymousBackingFD socket()
        {
            AnonymousBackingFD fd(::socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC | SOCK_NONBLOCK, 0));
            if (fd.get() < 0) fail("Cannot create node-local backing rendezvous socket");
            return fd;
        }
        static void requirePeer(int fd, std::uint64_t expected)
        {
            ucred peer{};
            socklen_t bytes = sizeof(peer);
            if (!expected || ::getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &peer, &bytes) || bytes != sizeof(peer) ||
                peer.pid <= 0 || static_cast<std::uint64_t>(peer.pid) != expected || peer.uid != ::geteuid())
                throw std::runtime_error("Node-local backing socket does not belong to the MPI-authenticated peer");
        }
        static void wait(int fd, short events, Clock::time_point deadline)
        {
            for (;;)
            {
                const auto remaining = std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now()).count();
                if (remaining <= 0) throw std::runtime_error("Node-local backing descriptor publication timed out");
                pollfd observer{fd, events, 0};
                const int n = ::poll(&observer, 1, remaining > INT_MAX ? INT_MAX : static_cast<int>(remaining));
                if (n < 0 && errno == EINTR) continue;
                if (n < 0) fail("Cannot poll node-local backing rendezvous");
                if (n != 0 && (observer.revents & events)) return;
                if (n != 0) throw std::runtime_error("Original node-local backing rendezvous closed before publication");
            }
        }
        AnonymousBackingFD listener_;
        AnonymousBackingEndpoint endpoint_;
    };
}
