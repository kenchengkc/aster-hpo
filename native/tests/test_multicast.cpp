#include "aster/multicast.hpp"

#include <array>
#include <cerrno>
#include <iostream>
#include <stdexcept>
#include <system_error>
#include <type_traits>

using aster::feed::LoopbackSender;
using aster::feed::MulticastReceiver;
static_assert(!std::is_copy_constructible_v<MulticastReceiver>);
static_assert(!std::is_copy_constructible_v<LoopbackSender>);

#if defined(__linux__) || defined(__APPLE__)
namespace {
constexpr auto group = "239.255.42.99";
constexpr auto loopback = "127.0.0.1";

void reject(auto attempt) {
    try {
        attempt();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Invalid multicast argument accepted");
}

void invalid_inputs() {
    reject([] { MulticastReceiver receiver(loopback, 0, loopback); });
    reject([] { MulticastReceiver receiver(group, 0, "0.0.0.0"); });
    reject([] { MulticastReceiver receiver(group, 0, "invalid"); });
    reject([] { MulticastReceiver receiver(std::string(group) + '\0' + "bad", 0, loopback); });
    reject([] { LoopbackSender sender("224.0.0.1", 5555); });
    reject([] { LoopbackSender sender(group, 0); });
}

void exchange() {
    MulticastReceiver receiver(group, 0, loopback);
    if (!receiver.port()) throw std::runtime_error("No ephemeral port assigned");
    LoopbackSender sender(group, receiver.port());
    std::array<std::uint8_t, 512> payload{}, buffer{};
    reject([&] { receiver.receive({}, 1); });
    reject([&] { receiver.receive(buffer, -1); });

    for (int i = 0; i < 64; ++i) {
        payload.fill(static_cast<std::uint8_t>(i));
        sender.send(payload);
        if (receiver.receive(buffer, 1000) != payload.size() || buffer != payload)
            throw std::runtime_error("Multicast datagram mismatch");
    }

    sender.send(payload);
    try {
        receiver.receive(std::span(buffer).first(16), 1000);
        throw std::runtime_error("Accepted a truncated datagram");
    } catch (const std::runtime_error& error) {
        if (std::string(error.what()) != "Truncated multicast datagram") throw;
    }
    for (auto timeout : {0, 5}) {
        try {
            receiver.receive(buffer, timeout);
            throw std::runtime_error("Expected a timeout on an empty socket");
        } catch (const std::runtime_error& error) {
            if (std::string(error.what()) != "Multicast receive timed out") throw;
        }
    }
    sender.send(payload);
    if (receiver.receive(buffer, 1000) != payload.size() || buffer != payload)
        throw std::runtime_error("Receiver failed after timeout");
}
} // namespace
#endif

int main() {
#if defined(__linux__) || defined(__APPLE__)
    try {
        invalid_inputs();
        exchange();
    } catch (const std::system_error& error) {
        std::cerr << error.what() << '\n';
        const int code = error.code().value();
        if (code == EACCES || code == EPERM || code == ENODEV || code == ENETUNREACH ||
            code == ENETDOWN || code == EAFNOSUPPORT)
            return 77;
        return 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
#else
    return 77;
#endif
}
