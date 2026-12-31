#include "aster/recovery.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <stdexcept>
#include <system_error>
#include <utility>

#if defined(__APPLE__) || defined(__linux__)
#include <arpa/inet.h>
#include <poll.h>
#include <sys/socket.h>
#endif

namespace aster::mold {
#if defined(__APPLE__) || defined(__linux__)
namespace {
using namespace std::chrono;
using Clock = steady_clock;

[[noreturn]] void fail(const char* operation) {
    throw std::system_error(errno, std::generic_category(), operation);
}

// Request packets are just the header, even when the requested count is nonzero.
void request(int fd, std::string_view session, std::uint64_t first, std::uint16_t count) {
    std::array<std::uint8_t, header_size> bytes;
    std::copy(session.begin(), session.end(), bytes.begin());
    for (int i = 0; i < 8; ++i) bytes[17 - i] = static_cast<std::uint8_t>(first >> (8 * i));
    bytes[18] = static_cast<std::uint8_t>(count >> 8);
    bytes[19] = static_cast<std::uint8_t>(count);
    const auto sent = send(fd, bytes.data(), bytes.size(), MSG_DONTWAIT);
    if (sent < 0) fail("send recovery request");
    if (static_cast<std::size_t>(sent) != bytes.size())
        throw std::runtime_error("Incomplete MoldUDP64 request");
}

std::optional<Bytes> response(int fd, std::span<std::uint8_t> buffer, Clock::time_point until) {
    pollfd input{fd, POLLIN, 0};
    for (;;) {
        const auto left = ceil<milliseconds>(until - Clock::now()).count();
        if (left <= 0) return std::nullopt;
        const int ready = poll(&input, 1, static_cast<int>(left));
        if (!ready) return std::nullopt;
        if (ready < 0) {
            if (errno == EINTR) continue;
            fail("poll recovery socket");
        }
        // The buffer fits any IPv4 datagram, including its entire UDP payload.
        const auto n = recv(fd, buffer.data(), buffer.size(), MSG_DONTWAIT);
        if (n >= 0) return buffer.first(static_cast<std::size_t>(n));
        if (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) fail("recv recovery reply");
    }
}
} // namespace

Recovery::Recovery(const std::string& host, std::uint16_t port, int timeout_ms)
    : timeout_ms_(timeout_ms) {
    sockaddr_in server{};
    server.sin_family = AF_INET;
    server.sin_port = htons(port);
    if (!port || timeout_ms <= 0 || host.find('\0') != std::string::npos ||
        inet_pton(AF_INET, host.c_str(), &server.sin_addr) != 1)
        throw std::invalid_argument("Expected a recovery IPv4 address, port and positive timeout");
    const auto ip = ntohl(server.sin_addr.s_addr);
    if (!ip || ip == INADDR_BROADCAST || IN_MULTICAST(ip))
        throw std::invalid_argument("Expected a unicast recovery server");
    if (connect(fd_, reinterpret_cast<const sockaddr*>(&server), sizeof(server)) < 0)
        fail("connect recovery server");
}

void Recovery::fill(Sequence& sequence, std::uint64_t first_after_gap,
                    const std::function<void(Bytes)>& apply) {
    if (!sequence.expected() || sequence.session().size() != 10 || !apply ||
        *sequence.expected() >= first_after_gap)
        throw std::invalid_argument("Expected a MoldUDP64 gap, session and callback");
    if (first_after_gap - *sequence.expected() > max_gap)
        throw std::runtime_error("MoldUDP64 recovery gap too large");
    ++gaps;
    const auto deadline = Clock::now() + milliseconds(timeout_ms_);
    int attempts = 3; // Two timeout retries shared by the entire gap.
    while (*sequence.expected() < first_after_gap) {
        const auto first = *sequence.expected();
        const auto count = static_cast<std::uint16_t>(first_after_gap - first);
        const auto now = Clock::now();
        if (now >= deadline || !attempts)
            throw std::runtime_error("MoldUDP64 recovery timed out at sequence " +
                                     std::to_string(first));
        const auto until = now + (deadline - now) / attempts;
        request(fd_, sequence.session(), first, count);
        ++requests;
        while (const auto bytes = response(fd_, reply_, until)) {
            if (Clock::now() >= deadline) break;
            // Reject a bad reply before committing any change to the live sequence.
            auto candidate = sequence;
            const auto delivery = candidate.accept(*bytes);
            if (delivery.status == Status::duplicate || delivery.status == Status::heartbeat)
                continue;
            if (delivery.status != Status::data || delivery.count > count)
                throw std::runtime_error("Unexpected MoldUDP64 recovery range");
            apply(delivery.payload);
            sequence = std::move(candidate);
            recovered += delivery.count;
            break;
        }
        // A valid partial reply only consumes a prefix. Ask again for the rest.
        if (*sequence.expected() == first) --attempts;
    }
}
#else
Recovery::Recovery(const std::string&, std::uint16_t, int) : timeout_ms_(0) {}
void Recovery::fill(Sequence&, std::uint64_t, const std::function<void(Bytes)>&) {}
#endif
} // namespace aster::mold
