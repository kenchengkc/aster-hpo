#include "aster/recovery.hpp"

#include <algorithm>
#include <cerrno>
#include <future>
#include <iostream>
#include <stdexcept>
#include <system_error>

#if defined(__linux__) || defined(__APPLE__)
#include <arpa/inet.h>
#include <poll.h>
#include <sys/socket.h>

namespace {
using namespace aster::mold;
constexpr auto host = "127.0.0.1";
constexpr auto session = "ABCDEF1234";
constexpr std::uint8_t block[] = {0, 1, 42};

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

class Server : private aster::feed::detail::UdpSocket {
    sockaddr_in peer_{};

public:
    std::uint16_t port;

    Server() {
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        socklen_t size = sizeof(address);
        if (bind(fd_, reinterpret_cast<sockaddr*>(&address), size) < 0 ||
            getsockname(fd_, reinterpret_cast<sockaddr*>(&address), &size) < 0)
            throw std::system_error(errno, std::generic_category(), "bind recovery test server");
        port = ntohs(address.sin_port);
    }

    void expect(std::uint64_t first, std::uint16_t count) {
        pollfd input{fd_, POLLIN, 0};
        check(poll(&input, 1, 2000) == 1, "No request received");
        std::array<std::uint8_t, 21> bytes;
        socklen_t size = sizeof(peer_);
        const auto received = recvfrom(fd_, bytes.data(), bytes.size(), 0,
                                       reinterpret_cast<sockaddr*>(&peer_), &size);
        check(received == 20 && std::equal(bytes.begin(), bytes.begin() + 10, session),
              "Incorrect MoldUDP64 request header");
        std::uint64_t sequence = 0;
        for (int i = 10; i < 18; ++i) sequence = (sequence << 8) | bytes[i];
        check(sequence == first && ((bytes[18] << 8) | bytes[19]) == count,
              "Incorrect request range");
    }

    void reply(Bytes packet) {
        const auto n = sendto(fd_, packet.data(), packet.size(), 0,
                              reinterpret_cast<sockaddr*>(&peer_), sizeof(peer_));
        check(n == static_cast<ssize_t>(packet.size()), "Failed to send recovery reply");
    }
};

void partial() {
    Server server;
    Recovery recovery(host, server.port, 3000);
    constexpr std::uint64_t first = 0x0102030405060708ULL;
    const auto waiting = encode(session, first + 258, 1, block);
    Sequence seq(first, session);
    check(seq.accept(waiting).status == Status::gap, "No initial gap");
    std::vector<std::uint8_t> frames(258 * 3);
    for (std::size_t i = 0; i < 258; ++i) {
        frames[3 * i + 1] = 1;
        frames[3 * i + 2] = static_cast<std::uint8_t>(i);
    }
    std::vector<std::uint8_t> applied;
    auto client = std::async(std::launch::async, [&] {
        recovery.fill(seq, first + 258, [&](Bytes data) {
            applied.insert(applied.end(), data.begin(), data.end());
        });
    });
    server.expect(first, 258);
    const auto prefix = encode(session, first, 2, Bytes(frames).first(6));
    server.reply(prefix);
    server.expect(first + 2, 256);
    server.reply(prefix);
    server.reply(encode(session, first + 2, 0));
    // A delayed retry can repeat part of the range that has already been applied.
    server.reply(encode(session, first + 1, 257, Bytes(frames).subspan(3)));
    client.get();
    check(applied == frames && seq.expected() == first + 258, "Incomplete or duplicate recovery");
    check(recovery.gaps == 1 && recovery.requests == 2 && recovery.recovered == 258,
          "Incorrect recovery counters");
    check(seq.accept(waiting).status == Status::data && seq.expected() == first + 259,
          "Recovery consumed the waiting packet");
}

void retry() {
    Server server;
    Recovery recovery(host, server.port, 600);
    Sequence seq(1, session);
    const auto end = encode(session, 2, end_count);
    check(seq.accept(end).status == Status::gap, "Missing tail not detected");
    auto client = std::async(std::launch::async, [&] {
        recovery.fill(seq, 2, [](Bytes data) {
            check(std::ranges::equal(data, block), "Bad retry payload");
        });
    });
    server.expect(1, 1); // Simulate a lost reply.
    server.expect(1, 1);
    server.reply(encode(session, 1, 1, block));
    client.get();
    check(recovery.requests == 2 && recovery.recovered == 1 && seq.accept(end).status == Status::end,
          "Retry did not close tail gap");
}

void callback_error() {
    Server server;
    Recovery recovery(host, server.port, 3000);
    Sequence seq(1, session);
    struct DecodeFailure {};
    auto client = std::async(std::launch::async, [&] {
        recovery.fill(seq, 3, [&](Bytes) {
            if (seq.expected() == 2) throw DecodeFailure{};
        });
    });
    for (int first = 1; first <= 2; ++first) {
        server.expect(first, 3 - first);
        server.reply(encode(session, first, 1, block));
    }
    try {
        client.get();
        throw std::logic_error("Decode failure was lost");
    } catch (const DecodeFailure&) {
        check(seq.expected() == 2 && recovery.recovered == 1,
              "Failed delivery advanced past the successful prefix");
    }
}

void reject_reply(Bytes packet) {
    Server server;
    Recovery recovery(host, server.port, 3000);
    Sequence seq(1, session);
    auto client = std::async(std::launch::async, [&] {
        recovery.fill(seq, 2, [](Bytes) { throw std::logic_error("Invalid reply delivered"); });
    });
    server.expect(1, 1);
    server.reply(packet);
    try {
        client.get();
        throw std::logic_error("Invalid reply accepted");
    } catch (const std::invalid_argument&) {
    } catch (const std::runtime_error&) {
    }
    check(seq.expected() == 1 && recovery.requests == 1 && !recovery.recovered &&
          seq.accept(encode(session, 1, 1, block)).status == Status::data,
          "Rejected reply changed the live sequence");
}

void limits() {
    Server server;
    Recovery recovery(host, server.port, 120);
    Sequence seq(1, session);
    for (auto end : {65536, 2}) {
        try {
            recovery.fill(seq, end, [](Bytes) { throw std::logic_error("Unexpected data"); });
            throw std::logic_error("Expected recovery failure");
        } catch (const std::runtime_error& error) {
            const auto cause = end == 2 ? "timed out" : "too large";
            check(std::string_view(error.what()).find(cause) != std::string_view::npos,
                  "Wrong recovery failure");
        }
        check(seq.expected() == 1 && recovery.requests <= 3, "Unbounded recovery attempts");
    }
    check(recovery.gaps == 1 && recovery.requests > 0, "Unexpected request counters");
    for (const auto* ip : {"0.0.0.0", "239.255.0.1", "255.255.255.255", "invalid"}) {
        try {
            Recovery invalid(ip, server.port, 100);
            throw std::logic_error("Invalid recovery server accepted");
        } catch (const std::invalid_argument&) {
        }
    }
}
} // namespace
#endif

int main() {
#if defined(__linux__) || defined(__APPLE__)
    try {
        partial();
        retry();
        callback_error();
        constexpr std::uint8_t two[] = {0, 1, 42, 0, 1, 43};
        reject_reply(encode("WRONG_SESS", 1, 1, block));
        reject_reply(encode(session, 1, end_count));
        reject_reply(encode(session, 2, 1, block));
        reject_reply(encode(session, 1, 2, two));
        reject_reply(block);
        limits();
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
