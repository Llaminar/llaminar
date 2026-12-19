/** @file RetainProxySocket.c
 * @brief Test-only fault injection: retain the real proxy endpoint outside its lifetime.
 * The driver receives an exact duplicate over a private Unix socket, so killing
 * the launcher cannot make the guardian see EOF. No production path is replaced.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

/** Publish the first ownership socket's proxy endpoint to the test driver. */
int socketpair(int domain, int type, int protocol, int pair[2])
{
    int (*native)(int, int, int, int[2]) = dlsym(RTLD_NEXT, "socketpair");
    if (!native) _exit(98);
    int result = native(domain, type, protocol, pair);
    const char *path = getenv("LLAMINAR_TEST_RETAIN_PROXY_SOCKET");
    if (result != 0 || !path || domain != AF_UNIX || (type & ~SOCK_CLOEXEC) != SOCK_SEQPACKET)
        return result;
    struct sockaddr_un peer = {.sun_family = AF_UNIX};
    if (strlen(path) >= sizeof(peer.sun_path)) _exit(98);
    strcpy(peer.sun_path, path);
    if (unsetenv("LLAMINAR_TEST_RETAIN_PROXY_SOCKET") != 0) _exit(98);
    int sender = socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0);
    if (sender < 0) _exit(98);
    union { struct cmsghdr alignment; char bytes[CMSG_SPACE(sizeof(int))]; } control = {0};
    char byte = 'P';
    struct iovec payload = {&byte, 1};
    struct msghdr message = {.msg_name = &peer, .msg_namelen = sizeof(peer), .msg_iov = &payload,
                            .msg_iovlen = 1, .msg_control = control.bytes, .msg_controllen = sizeof(control.bytes)};
    struct cmsghdr *header = CMSG_FIRSTHDR(&message);
    header->cmsg_level = SOL_SOCKET;
    header->cmsg_type = SCM_RIGHTS;
    header->cmsg_len = CMSG_LEN(sizeof(int));
    memcpy(CMSG_DATA(header), &pair[0], sizeof(int));
    if (sendmsg(sender, &message, 0) != 1) _exit(98);
    close(sender);
    return result;
}
