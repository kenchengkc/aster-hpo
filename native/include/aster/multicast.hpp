#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace aster::feed {

namespace detail {
class UdpSocket {
protected:
    UdpSocket();
    ~UdpSocket();
    UdpSocket(const UdpSocket&) = delete;
    UdpSocket& operator=(const UdpSocket&) = delete;
    int fd_ = -1;
};
} // namespace detail

class MulticastReceiver : private detail::UdpSocket {
public:
    // Port zero asks the kernel to assign a port. The interface is a local IPv4 address.
    MulticastReceiver(const std::string& group, std::uint16_t port,
                      const std::string& interface_address);
    std::uint16_t port() const { return port_; }
    // A zero timeout checks once. A truncated datagram is consumed and rejected.
    std::size_t receive(std::span<std::uint8_t> dst, int timeout_ms);

private:
    std::uint16_t port_ = 0;
};

// Historical replay only. Restrict the sender to loopback and 239.255.0.0/16.
class LoopbackSender : private detail::UdpSocket {
public:
    LoopbackSender(const std::string& group, std::uint16_t port);
    void send(std::span<const std::uint8_t> payload);
};

} // namespace aster::feed
