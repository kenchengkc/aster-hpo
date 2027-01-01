#include "aster/market_feed.hpp"
#include "aster/itch_loopback.hpp"
#include "aster/moldudp.hpp"
#include "aster/multicast.hpp"
#include "aster/recovery.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace aster::feed {
namespace {
using itch::Bytes;
using itch::Message;
using Clock = std::chrono::steady_clock;
using Levels = std::map<std::uint32_t, std::uint64_t>;

struct Order {
    char side;
    std::uint32_t price;
    std::uint64_t shares;
};

// ITCH describes exchange decisions. Only explicit E/C messages execute an
// order, and a C execution can print at a different price from its queue.
class Display {
    std::unordered_map<std::uint64_t, Order> orders_;
    Levels bids_, asks_;
    Stock stock_;
    Replay replay_;
    bool quoted_ = false;

    Levels& levels(char side) { return side == 'B' ? bids_ : asks_; }

    void add(std::uint64_t id, Order order) {
        if (!id || !order.shares || !order.price || !orders_.emplace(id, order).second)
            throw std::invalid_argument("Invalid or duplicate ITCH add");
        levels(order.side)[order.price] += order.shares;
    }

    void change(const Message& m) {
        const auto it = orders_.find(m.reference);
        if (it == orders_.end()) throw std::invalid_argument("Unknown live ITCH order");
        auto& order = it->second;
        const auto side = order.side;
        const auto removed = m.type == 'D' || m.type == 'U' ? order.shares : m.shares;
        if (!removed || removed > order.shares)
            throw std::invalid_argument("Invalid ITCH order reduction");
        if (m.type == 'U' && (orders_.contains(m.new_reference) || !m.new_reference ||
                              !m.shares || !m.price))
            throw std::invalid_argument("Invalid ITCH replacement");

        auto& prices = levels(side);
        const auto level = prices.find(order.price);
        level->second -= removed;
        if (!level->second) prices.erase(level);
        order.shares -= removed;
        if (!order.shares) orders_.erase(it);
        if (m.type == 'U') add(m.new_reference, {side, m.price, m.shares});
        if (m.type == 'E' || m.type == 'C') {
            ++stock_.executions;
            stock_.executed_shares += removed;
        }
    }

public:
    std::string name;

    explicit Display(const Message& directory) : name(directory.stock) {
        stock_.locate = directory.locate;
    }

    void update(const Message& m, bool capture) {
        if (m.type == 'A' || m.type == 'F') {
            if (name != m.stock) throw std::invalid_argument("ITCH symbol disagrees with directory");
            add(m.reference, {m.side, m.price, m.shares});
        } else {
            change(m);
        }
        stock_.bid = bids_.empty() ? 0 : bids_.rbegin()->first;
        stock_.ask = asks_.empty() ? 0 : asks_.begin()->first;
        if (!stock_.bid || !stock_.ask || stock_.bid > stock_.ask) return;
        const auto time = static_cast<std::int64_t>(m.timestamp_ns);
        replay_.on_quote({time, stock_.bid, stock_.ask});
        quoted_ = true;
        if (capture)
            stock_.quotes.insert(stock_.quotes.end(), {time, stock_.bid, stock_.ask});
    }

    Stock finish() {
        stock_.orders = orders_.size();
        if (!bids_.empty()) stock_.bid_shares = bids_.rbegin()->second;
        if (!asks_.empty()) stock_.ask_shares = asks_.begin()->second;
        if (quoted_) stock_.policy = replay_.finish();
        return std::move(stock_);
    }
};

class Market {
    std::unordered_map<std::uint16_t, Display> books_;
    MarketResult result_;
    bool capture_;

public:
    explicit Market(bool capture) : capture_(capture) {}

    void apply(const Message& m) {
        switch (m.type) {
        case 'R':
            if (!m.locate || !books_.try_emplace(m.locate, m).second)
                throw std::invalid_argument("Invalid or repeated ITCH directory");
            break;
        case 'A': case 'F': case 'D': case 'U': case 'E': case 'C': case 'X': {
            const auto it = books_.find(m.locate);
            if (it == books_.end()) throw std::invalid_argument("Missing ITCH directory");
            it->second.update(m, capture_);
            break;
        }
        default: break; // Trade reports and administrative messages do not change displayed orders.
        }
        ++result_.types[static_cast<unsigned char>(m.type)];
        ++result_.messages;
    }

    void apply_frames(Bytes bytes) {
        while (!bytes.empty()) apply(itch::decode(itch::next_frame(bytes)));
    }

    MarketResult finish() {
        for (auto& [locate, book] : books_) {
            if (!result_.symbols.emplace(book.name, book.finish()).second)
                throw std::invalid_argument("Duplicate ITCH stock symbol");
        }
        return std::move(result_);
    }
};

constexpr auto test_session = "ASTERTEST1";

class Session {
    mold::Sequence sequence_;
    std::optional<mold::Recovery> recovery_;

public:
    Session(std::uint64_t first, const std::string& session, const RecoveryServer& server,
            int timeout_ms) : sequence_(first, session) {
        if (server) recovery_.emplace(server->first, server->second, timeout_ms);
    }

    std::uint64_t next() const { return *sequence_.expected(); }

    mold::Status ingest(Bytes packet, const auto& apply) {
        auto delivery = sequence_.accept(packet);
        if (delivery.status == mold::Status::gap) {
            if (!recovery_)
                throw std::runtime_error("MoldUDP64 sequence gap: expected " +
                    std::to_string(delivery.expected) + ", received " + std::to_string(delivery.first));
            // The multicast slot stays borrowed while the separate unicast socket
            // supplies the missing prefix. Retry the original packet exactly once.
            recovery_->fill(sequence_, delivery.first, apply);
            delivery = sequence_.accept(packet);
        }
        if (delivery.status == mold::Status::data) apply(delivery.payload);
        return delivery.status;
    }

    void report(UdpStats& stats) const {
        if (recovery_) {
            stats.gaps = recovery_->gaps;
            stats.requests = recovery_->requests;
            stats.recovered = recovery_->recovered;
        }
    }
};

struct Schedule {
    std::uint64_t initial_messages = 0, timed_messages = 0;
    std::uint64_t first_ns = 0, last_ns = 0;
    Bytes timed;
    std::vector<Batch> packets;
    std::vector<std::int64_t> due;
};

// Prepare identical arrival times and MoldUDP64 frames for the book and loss
// tests. The loss probe only needs the scheduled datagrams.
Schedule prepare(Bytes frames, std::uint64_t start_ns, std::uint32_t speed, bool single_packets,
                 std::size_t drop_every, Market* market) {
    Schedule run;
    while (!frames.empty()) {
        const auto before = frames;
        const auto m = itch::decode(itch::next_frame(frames));
        if (m.timestamp_ns < run.last_ns)
            throw std::invalid_argument("Historical schedule requires ordered timestamps");
        run.last_ns = m.timestamp_ns;
        if (m.timestamp_ns < start_ns) {
            if (market) market->apply(m);
            ++run.initial_messages;
            continue;
        }
        if (!run.timed_messages) {
            run.timed = before;
            run.first_ns = m.timestamp_ns;
        }
        const auto offset = speed ? (m.timestamp_ns - run.first_ns) / speed : 0;
        if (speed && market) run.due.push_back(static_cast<std::int64_t>(offset));
        // Keep the final packet so every omission has a later sequence to expose it.
        if (single_packets &&
            (!drop_every || (run.timed_messages + 1) % drop_every || frames.empty())) {
            const auto frame = before.first(before.size() - frames.size());
            const auto seq = run.initial_messages + run.timed_messages + 1;
            run.packets.push_back({mold::encode(test_session, seq, 1, frame),
                                   static_cast<std::int64_t>(offset)});
        }
        ++run.timed_messages;
    }
    if (run.timed.empty()) throw std::invalid_argument("No ITCH messages at or after start_ns");
    return run;
}

void coalesce(Schedule& schedule, std::size_t max_messages, std::int64_t max_wait_ns,
              bool adaptive, Measurement& stats) {
    constexpr std::size_t payload_limit = 1472 - mold::header_size;
    auto frames = schedule.timed;
    const auto& due = schedule.due;
    for (std::size_t first = 0; first < due.size();) {
        const auto before = frames;
        itch::next_frame(frames);
        // Decide from the preceding interarrival gap, including messages inside
        // the previous packet. An idle sender never waits for a second arrival.
        const bool immediate = adaptive && (!first || due[first] - due[first - 1] > max_wait_ns);
        const auto limit = immediate ? std::size_t{1} : max_messages;
        auto release = due[first] + max_wait_ns;
        auto end = first + 1;
        while (end < due.size() && end - first < limit && due[end] <= release) {
            auto after = frames;
            itch::next_frame(after);
            if (before.size() - after.size() > payload_limit) {
                // Only this new arrival reveals that the pending packet is full.
                release = due[end];
                break;
            }
            frames = after;
            ++end;
        }
        if (end - first == limit) release = due[end - 1];
        const auto payload = before.first(before.size() - frames.size());
        const auto seq = schedule.initial_messages + first + 1;
        const auto count = static_cast<std::uint16_t>(end - first);
        schedule.packets.push_back({mold::encode(test_session, seq, count, payload), release});
        stats.max_hold_ns = std::max(stats.max_hold_ns, release - due[first]);
        for (auto i = first; i < end; ++i) stats.total_hold_ns += release - due[i];
        first = end;
    }
}

std::int64_t elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}
} // namespace

MarketResult replay_history(Bytes frames) {
    if (frames.empty()) throw std::invalid_argument("No ITCH messages");
    Market market(true);
    market.apply_frames(frames);
    return market.finish();
}

Received receive_itch(const std::string& group, std::uint16_t port,
                      const std::string& interface_address, const std::string& session,
                      std::size_t packet_limit, int timeout_ms, std::size_t batch_size,
                      const RecoveryServer& recovery) {
    if (!port || !packet_limit || timeout_ms <= 0 || session.size() != 10)
        throw std::invalid_argument("Expected port, packet limit, timeout and 10-byte session");
    Session stream(1, session, recovery, timeout_ms);
    MulticastReceiver receiver(group, port, interface_address, batch_size);
    Market market(true);
    Received run;
    while (run.packets < packet_limit && !run.ended) {
        const auto batch = receiver.receive_batch(packet_limit - run.packets, timeout_ms);
        ++run.batches;
        for (const auto packet : batch) {
            ++run.packets;
            auto status = stream.ingest(packet, [&](Bytes frames) { market.apply_frames(frames); });
            if (status == mold::Status::end) {
                run.ended = true;
                break;
            }
        }
    }
    run.next_sequence = stream.next();
    stream.report(run);
    run.result = market.finish();
    return run;
}

Measurement measure_itch(Bytes frames, std::uint64_t start_ns, std::uint32_t speed,
                         bool multicast, bool capture, std::size_t batch_size,
                         std::size_t drop_every, const RecoveryServer& recovery,
                         std::size_t max_messages, std::int64_t max_wait_ns,
                         bool adaptive, bool drain, LoopOptions options) {
    if ((options.sender_cpu != -1 || options.receiver_cpu != -1 || options.profile) &&
        (!multicast || drop_every || recovery))
        throw std::invalid_argument("CPU placement and tracing require lossless multicast");
    if (options.profile && (!speed || drain))
        throw std::invalid_argument("Diagnostics require paced replay");
    if (max_messages < 1 || max_messages > 32)
        throw std::invalid_argument("max_messages must be in 1..32");
    if (max_wait_ns < 0 || max_wait_ns > 1'000'000)
        throw std::invalid_argument("max_wait_ns must be in 0..1000000");
    if (adaptive && (max_messages < 2 || !max_wait_ns))
        throw std::invalid_argument("Adaptive grouping requires max_messages >= 2 and max_wait_ns > 0");
    if ((max_messages != 1 || max_wait_ns || drain) && (!multicast || !speed || drop_every || recovery))
        throw std::invalid_argument("Packet grouping requires paced multicast without loss or recovery");
    if (!multicast && (drop_every || recovery || batch_size != 1))
        throw std::invalid_argument("UDP options require multicast");
    if (drop_every == 1) throw std::invalid_argument("Drop interval must be at least two");
    Market market(capture);
    Measurement run;
    auto schedule = prepare(frames, start_ns, speed, multicast && max_messages == 1,
                            drop_every, &market);
    if (max_messages > 1) coalesce(schedule, max_messages, max_wait_ns, adaptive, run);
    if (drain) {
        for (auto& packet : schedule.packets) packet.due_ns = 0;
        schedule.due.clear();
    }
    run.initial_messages = schedule.initial_messages;
    run.timed_messages = schedule.timed_messages;
    run.first_ns = schedule.first_ns;
    run.last_ns = schedule.last_ns;
    const auto& due = schedule.due;
    auto timed = schedule.timed;
    run.latency_ns.resize(due.size());
    if (multicast) {
        Session stream(run.initial_messages + 1, test_session, recovery, 3000);
        std::size_t i = 0;
        const auto timing = loopback(schedule.packets, [&](Bytes packet, Clock::time_point start) {
            const auto status = stream.ingest(packet, [&](Bytes payload) {
                while (!payload.empty()) {
                    if (i >= run.timed_messages)
                        throw std::runtime_error("Unexpected extra loopback message");
                    market.apply(itch::decode(itch::next_frame(payload)));
                    if (!due.empty()) run.latency_ns[i] = elapsed(start) - due[i];
                    ++i;
                }
            });
            if (status != mold::Status::data || stream.next() != run.initial_messages + i + 1)
                throw std::runtime_error("Unexpected loopback packet");
        }, batch_size, false, options);
        if (i != run.timed_messages) throw std::runtime_error("Incomplete loopback replay");
        run.elapsed_ns = timing.elapsed_ns;
        if (options.profile) options.profile->message_due_ns = std::move(schedule.due);
        run.batches = timing.batches;
        run.packets = schedule.packets.size();
        stream.report(run);
    } else {
        const auto start = Clock::now();
        if (!speed) {
            market.apply_frames(timed);
        } else {
            for (std::size_t i = 0; i < due.size(); ++i) {
                while (elapsed(start) < due[i]) {}
                market.apply(itch::decode(itch::next_frame(timed)));
                run.latency_ns[i] = elapsed(start) - due[i];
            }
        }
        run.elapsed_ns = elapsed(start);
    }
    run.result = market.finish();
    return run;
}

LossProbe probe_itch_loss(Bytes frames, std::uint64_t start_ns,
                          std::size_t batch_size, std::uint32_t speed) {
    const auto schedule = prepare(frames, start_ns, speed, true, 0, nullptr);
    const auto first = schedule.initial_messages + 1;
    const auto& packets = schedule.packets;

    // Count missing sequences, including a lost tail, without applying an
    // incomplete stream to the book. Reordering and duplicates are not losses.
    LossProbe probe;
    probe.sent = packets.size();
    std::vector<std::uint8_t> seen(probe.sent);
    const auto timing = loopback(packets, [&](Bytes bytes, Clock::time_point) {
        const auto packet = mold::parse(bytes);
        if (packet.session != test_session || packet.count != 1 ||
            packet.first < first || packet.first - first >= probe.sent)
            throw std::runtime_error("Unexpected loss probe packet");
        auto payload = packet.payload;
        itch::decode(itch::next_frame(payload));
        auto& received = seen[packet.first - first];
        if (received) ++probe.duplicates;
        else ++probe.received;
        received = 1;
    }, batch_size, true);
    probe.batches = timing.batches;
    probe.send_ns = timing.send_ns;
    return probe;
}
} // namespace aster::feed
