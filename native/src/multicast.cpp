#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "aster/multicast.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <ctime>
#include <stdexcept>
#include <system_error>
#include <vector>

#if defined(__APPLE__) || defined(__linux__)
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace aster::feed {

struct MulticastReceiver::Buffers {
    std::vector<std::array<std::uint8_t, 65536>> slots;
    std::vector<Datagram> views;
#if defined(__linux__)
    std::vector<iovec> vectors;
    std::vector<mmsghdr> messages;
#endif

    explicit Buffers(std::size_t count) : slots(count), views(count) {
#if defined(__linux__)
        if (count == 1) return;
        vectors.resize(count);
        messages.resize(count);
        for (std::size_t i = 0; i < count; ++i) {
            vectors[i] = {slots[i].data(), slots[i].size()};
            messages[i].msg_hdr.msg_iov = &vectors[i];
            messages[i].msg_hdr.msg_iovlen = 1;
        }
#endif
    }
};

MulticastReceiver::~MulticastReceiver() = default;

std::int64_t MulticastReceiver::last_rx_delay_ns() const {
    if (rx_delay_ns_ < 0) throw std::logic_error("No multicast receive timestamp available");
    return rx_delay_ns_;
}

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

#if defined(__linux__)
std::int64_t rx_delay(msghdr& message, timespec now) {
    if (message.msg_flags & MSG_CTRUNC)
        throw std::runtime_error("Truncated multicast timestamp");
    const auto* header = CMSG_FIRSTHDR(&message);
    if (!header || header->cmsg_level != SOL_SOCKET || header->cmsg_type != SO_TIMESTAMPNS ||
        header->cmsg_len != CMSG_LEN(sizeof(timespec)) || header->cmsg_len > message.msg_controllen)
        throw std::runtime_error("Missing or invalid multicast timestamp");
    timespec stamp;
    std::memcpy(&stamp, CMSG_DATA(header), sizeof(stamp));
    const auto seconds = static_cast<std::int64_t>(now.tv_sec) - stamp.tv_sec;
    const auto delay = seconds * 1'000'000'000 + now.tv_nsec - stamp.tv_nsec;
    if (delay < 0) throw std::runtime_error("CLOCK_REALTIME moved behind multicast timestamp");
    return delay;
}
#endif

// A blocking recvmmsg timeout can hang on a partially filled batch. Wait for
// readability against a single deadline and drain only what is available.
std::size_t receive_ready(int fd, int timeout_ms, const char* operation, auto attempt) {
    using namespace std::chrono;
    const auto deadline = steady_clock::now() + milliseconds(timeout_ms);
    pollfd input{fd, POLLIN, 0};
    for (;;) {
        const auto count = attempt();
        if (count >= 0) return static_cast<std::size_t>(count);
        if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) fail(operation);
        const auto left = ceil<milliseconds>(deadline - steady_clock::now()).count();
        if (left <= 0) break;
        const int ready = poll(&input, 1, static_cast<int>(left));
        if (!ready) break;
        if (ready < 0 && errno != EINTR) fail("poll");
    }
    throw ReceiveTimeout();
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
                                     const std::string& interface_address, std::size_t batch_size,
                                     bool timestamps) : timestamps_(timestamps) {
    if (!batch_size || batch_size > 64)
        throw std::invalid_argument("Multicast batch size must be between 1 and 64");
    if (timestamps && batch_size != 1)
        throw std::invalid_argument("Multicast timestamps require single-datagram reads");
#if !defined(__linux__)
    if (timestamps) throw std::invalid_argument("Multicast timestamps require Linux");
    if (batch_size > 1) throw std::invalid_argument("Batched multicast requires Linux recvmmsg");
#endif
    ip_mreq membership{ipv4(group), ipv4(interface_address)};
    if (!IN_MULTICAST(ntohl(membership.imr_multiaddr.s_addr)))
        throw std::invalid_argument("Expected an IPv4 multicast group");
    const auto local = ntohl(membership.imr_interface.s_addr);
    if (local == INADDR_ANY || local == INADDR_BROADCAST || IN_MULTICAST(local))
        throw std::invalid_argument("Specify a local unicast interface address");

    buffers_ = std::make_unique<Buffers>(batch_size);
    set_option(fd_, SOL_SOCKET, SO_REUSEADDR, 1, "SO_REUSEADDR");
#if defined(__linux__)
    set_option(fd_, IPPROTO_IP, IP_MULTICAST_ALL, 0, "IP_MULTICAST_ALL");
    if (timestamps) set_option(fd_, SOL_SOCKET, SO_TIMESTAMPNS, 1, "SO_TIMESTAMPNS");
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
    iovec buffer{dst.data(), dst.size()};
    msghdr message{};
    message.msg_iov = &buffer;
    message.msg_iovlen = 1;
#if defined(__linux__)
    if (timestamps_) {
        alignas(cmsghdr) unsigned char control[CMSG_SPACE(sizeof(timespec))];
        timespec now;
        const auto count = receive_ready(fd_, timeout_ms, "recvmsg", [&] {
            message.msg_control = control;
            message.msg_controllen = sizeof(control);
            const auto size = recvmsg(fd_, &message, MSG_DONTWAIT);
            if (size >= 0 && clock_gettime(CLOCK_REALTIME, &now) < 0) fail("clock_gettime");
            return size;
        });
        if (message.msg_flags & MSG_TRUNC) throw std::runtime_error("Truncated multicast datagram");
        rx_delay_ns_ = rx_delay(message, now);
        return count;
    }
#endif
    const auto count = receive_ready(fd_, timeout_ms, "recvmsg", [&] {
        return recvmsg(fd_, &message, MSG_DONTWAIT);
    });
    if (message.msg_flags & MSG_TRUNC) throw std::runtime_error("Truncated multicast datagram");
    return count;
}

std::span<const MulticastReceiver::Datagram>
MulticastReceiver::receive_batch(std::size_t limit, int timeout_ms) {
    if (!limit || timeout_ms < 0)
        throw std::invalid_argument("Expected a positive packet limit and a nonnegative timeout");
    auto& buffers = *buffers_;
#if defined(__linux__)
    if (buffers.slots.size() > 1) {
        const auto capacity = static_cast<unsigned>(std::min(limit, buffers.slots.size()));
        const auto count = receive_ready(fd_, timeout_ms, "recvmmsg", [&] {
            return recvmmsg(fd_, buffers.messages.data(), capacity, MSG_DONTWAIT, nullptr);
        });
        for (std::size_t i = 0; i < count; ++i) {
            if (buffers.messages[i].msg_hdr.msg_flags & MSG_TRUNC)
                throw std::runtime_error("Truncated multicast datagram");
            buffers.views[i] = {buffers.slots[i].data(), buffers.messages[i].msg_len};
        }
        return {buffers.views.data(), count};
    }
#endif
    const auto size = receive(buffers.slots[0], timeout_ms);
    buffers.views[0] = {buffers.slots[0].data(), size};
    return buffers.views;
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
MulticastReceiver::MulticastReceiver(const std::string&, std::uint16_t, const std::string&,
                                     std::size_t, bool) {}
std::span<const MulticastReceiver::Datagram>
MulticastReceiver::receive_batch(std::size_t, int) { return {}; }
std::size_t MulticastReceiver::receive(std::span<std::uint8_t>, int) { return 0; }
LoopbackSender::LoopbackSender(const std::string&, std::uint16_t) {}
void LoopbackSender::send(std::span<const std::uint8_t>) {}
#endif

} // namespace aster::feed
