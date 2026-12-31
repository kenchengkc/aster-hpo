#include "aster/itch_loopback.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <iostream>
#include <stdexcept>
#include <system_error>
#include <thread>

#if defined(__linux__) || defined(__APPLE__)
namespace {
using namespace aster;
using Clock = std::chrono::steady_clock;

std::vector<feed::Batch> stream(std::int64_t spacing) {
    std::vector<feed::Batch> packets;
    for (std::uint16_t i = 0; i < 256; ++i) {
        const std::array<std::uint8_t, 3> block{0, 1, static_cast<std::uint8_t>(i)};
        packets.push_back({mold::encode("ITCH TEST ", i + 1, 1, block), i * spacing});
    }
    return packets;
}

void exchange(std::int64_t spacing) {
    const auto packets = stream(spacing);
    std::size_t next = 0;
    Clock::time_point epoch;
    std::int64_t last = 0;
    const auto elapsed = feed::loopback(packets, [&](mold::Bytes data, Clock::time_point start) {
        if (!next) epoch = start;
        const auto& packet = packets.at(next++);
        const auto& expected = packet.datagram;
        if (epoch != start || !std::equal(data.begin(), data.end(), expected.begin(), expected.end()))
            throw std::runtime_error("Loopback packet or epoch mismatch");
        last = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
        if (last < packet.due_ns) throw std::runtime_error("Early multicast arrival");
    });
    if (next != packets.size() || elapsed.elapsed_ns < last || elapsed.batches != packets.size())
        throw std::runtime_error("Incomplete loopback timing");
}

void cancel_sender() {
    struct CallbackError {};
    try {
        feed::loopback(stream(0), [](mold::Bytes, Clock::time_point) {
            // Let the sender fill the bounded window before rejecting packet one.
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            throw CallbackError{};
        });
    } catch (const CallbackError&) {
        return;
    }
    throw std::runtime_error("Receiver exception was lost");
}

void send_failure() {
    auto packets = stream(0);
    packets.front().datagram.resize(65536); // Larger than the maximum IPv4 UDP payload.
    try {
        feed::loopback(packets, [](mold::Bytes, Clock::time_point) {});
    } catch (const std::system_error& error) {
        if (error.code().value() == EMSGSIZE) return;
        throw;
    }
    throw std::runtime_error("Sender exception was lost");
}
} // namespace
#endif

int main() {
#if defined(__linux__) || defined(__APPLE__)
    try {
        exchange(0);
        exchange(50000);
        cancel_sender();
        send_failure();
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
