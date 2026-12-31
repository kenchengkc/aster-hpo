#include "aster/multicast.hpp"

#include <cerrno>
#include <chrono>
#include <stdexcept>
#include <system_error>

#if defined(__APPLE__) || defined(__linux__)
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace aster::feed {

#if defined(__APPLE__) || defined(__linux__)
namespace {
[[noreturn]] void fail(const char* operation) {
    throw std::system_error(errno, std::generic_category(), operation);
}

in_addr ipv4(const std::string& ip) {
    in_addr address{};
    if (ip.find('\0') != std::string::npos || inet_pton(AF_INET, ip.c_str(), &address) != 1)
        throw std::invalid_argument("Expected a numeric IPv4 address");
    return address;
}

sockaddr_in endpoint(in_addr ip, std::uint16_t port) {
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr = ip;
    addr.sin_port = htons(port);
    return addr;
}

void set_option(int fd, int level, int key, const auto& value, const char* name) {
    if (setsockopt(fd, level, key, &value, sizeof(value)) < 0) fail(name);
}
} // namespace

detail::UdpSocket::UdpSocket() {
#if defined(__linux__)
    fd_ = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, IPPROTO_UDP);
#else
    fd_ = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
#endif
    if (fd_ < 0) fail("socket");
#if defined(__APPLE__)
    if (fcntl(fd_, F_SETFD, FD_CLOEXEC) < 0) {
        const int error = errno;
        close(fd_);
        throw std::system_error(error, std::generic_category(), "fcntl");
    }
#endif
}

detail::UdpSocket::~UdpSocket() { close(fd_); }

MulticastReceiver::MulticastReceiver(const std::string& group, std::uint16_t port,
                                     const std::string& interface_address) {
    ip_mreq membership{ipv4(group), ipv4(interface_address)};
    if (!IN_MULTICAST(ntohl(membership.imr_multiaddr.s_addr)))
        throw std::invalid_argument("Expected an IPv4 multicast group");
    const auto local = ntohl(membership.imr_interface.s_addr);
    if (local == INADDR_ANY || local == INADDR_BROADCAST || IN_MULTICAST(local))
        throw std::invalid_argument("Specify a local unicast interface address");

    set_option(fd_, SOL_SOCKET, SO_REUSEADDR, 1, "SO_REUSEADDR");
#if defined(__linux__)
    set_option(fd_, IPPROTO_IP, IP_MULTICAST_ALL, 0, "IP_MULTICAST_ALL");
#endif
    // Bind the group itself so an unrelated datagram on this port cannot enter the feed.
    auto address = endpoint(membership.imr_multiaddr, port);
    if (bind(fd_, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) < 0)
        fail("bind multicast group");
    set_option(fd_, IPPROTO_IP, IP_ADD_MEMBERSHIP, membership, "IP_ADD_MEMBERSHIP");
    socklen_t size = sizeof(address);
    if (getsockname(fd_, reinterpret_cast<sockaddr*>(&address), &size) < 0) fail("getsockname");
    port_ = ntohs(address.sin_port);
}

std::size_t MulticastReceiver::receive(std::span<std::uint8_t> dst, int timeout_ms) {
    if (dst.empty() || timeout_ms < 0)
        throw std::invalid_argument("Expected receive space and a nonnegative timeout");
    using namespace std::chrono;
    const auto deadline = steady_clock::now() + milliseconds(timeout_ms);
    iovec buffer{dst.data(), dst.size()};
    msghdr message{};
    message.msg_iov = &buffer;
    message.msg_iovlen = 1;
    pollfd input{fd_, POLLIN, 0};
    for (;;) {
        const auto count = recvmsg(fd_, &message, MSG_DONTWAIT);
        if (count >= 0) {
            if (message.msg_flags & MSG_TRUNC)
                throw std::runtime_error("Truncated multicast datagram");
            return static_cast<std::size_t>(count);
        }
        if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) fail("recvmsg");
        const auto left = ceil<milliseconds>(deadline - steady_clock::now()).count();
        if (left <= 0) break;
        const int ready = poll(&input, 1, static_cast<int>(left));
        if (!ready) break;
        if (ready < 0 && errno != EINTR) fail("poll");
    }
    throw std::runtime_error("Multicast receive timed out");
}

LoopbackSender::LoopbackSender(const std::string& group, std::uint16_t port) {
    const auto target = endpoint(ipv4(group), port);
    if (!port || (ntohl(target.sin_addr.s_addr) >> 16) != 0xefff)
        throw std::invalid_argument("Use a 239.255.x.x group and a nonzero port");
    const auto local = endpoint(in_addr{htonl(INADDR_LOOPBACK)}, 0);
    if (bind(fd_, reinterpret_cast<const sockaddr*>(&local), sizeof(local)) < 0)
        fail("bind loopback");
    set_option(fd_, IPPROTO_IP, IP_MULTICAST_IF, local.sin_addr, "IP_MULTICAST_IF");
    set_option(fd_, IPPROTO_IP, IP_MULTICAST_TTL, std::uint8_t{0}, "IP_MULTICAST_TTL");
    set_option(fd_, IPPROTO_IP, IP_MULTICAST_LOOP, std::uint8_t{1}, "IP_MULTICAST_LOOP");
    if (connect(fd_, reinterpret_cast<const sockaddr*>(&target), sizeof(target)) < 0)
        fail("connect multicast group");
}

void LoopbackSender::send(std::span<const std::uint8_t> payload) {
    ssize_t sent;
    do {
        sent = ::send(fd_, payload.data(), payload.size(), 0);
    } while (sent < 0 && errno == EINTR);
    if (sent < 0) fail("send");
    if (static_cast<std::size_t>(sent) != payload.size())
        throw std::runtime_error("Incomplete multicast send");
}

#else
detail::UdpSocket::UdpSocket() { throw std::runtime_error("IPv4 multicast requires Linux or macOS"); }
detail::UdpSocket::~UdpSocket() = default;
MulticastReceiver::MulticastReceiver(const std::string&, std::uint16_t, const std::string&) {}
std::size_t MulticastReceiver::receive(std::span<std::uint8_t>, int) { return 0; }
LoopbackSender::LoopbackSender(const std::string&, std::uint16_t) {}
void LoopbackSender::send(std::span<const std::uint8_t>) {}
#endif

} // namespace aster::feed
