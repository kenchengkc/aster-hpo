#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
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

class ReceiveTimeout : public std::runtime_error {
public:
    ReceiveTimeout() : std::runtime_error("Multicast receive timed out") {}
};

class MulticastReceiver : private detail::UdpSocket {
public:
    using Datagram = std::span<const std::uint8_t>;

    // Port zero asks the kernel to assign a port. The interface is a local IPv4 address.
    // Linux supports batches of up to 64 datagrams. Timestamps require Linux and size one.
    MulticastReceiver(const std::string& group, std::uint16_t port,
                      const std::string& interface_address, std::size_t batch_size = 1,
                      bool timestamps = false);
    ~MulticastReceiver();
    std::uint16_t port() const { return port_; }
    // A zero timeout checks once. A truncated datagram is consumed and rejected.
    std::size_t receive(std::span<std::uint8_t> dst, int timeout_ms);
    // CLOCK_REALTIME interval from the last successful datagram's kernel stamp to recvmsg return.
    std::int64_t last_rx_delay_ns() const;

    // Wait for the first datagram, then take up to min(limit, batch size) queued packets.
    // Views borrow the receiver's slots and expire on the next receive_batch or destruction.
    std::span<const Datagram> receive_batch(std::size_t limit, int timeout_ms);

private:
    struct Buffers;
    std::unique_ptr<Buffers> buffers_;
    std::uint16_t port_ = 0;
    bool timestamps_ = false;
    std::int64_t rx_delay_ns_ = -1;
};

// Historical replay only. Restrict the sender to loopback and 239.255.0.0/16.
class LoopbackSender : private detail::UdpSocket {
public:
    LoopbackSender(const std::string& group, std::uint16_t port);
    void send(std::span<const std::uint8_t> payload);
};

} // namespace aster::feed
