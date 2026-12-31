#include "aster/market_feed.hpp"
#include "aster/itch_loopback.hpp"
#include "aster/moldudp.hpp"
#include "aster/multicast.hpp"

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

mold::Status ingest(Market& market, mold::Sequence& sequence, Bytes packet) {
    const auto delivery = sequence.accept(packet);
    if (delivery.status == mold::Status::gap)
        throw std::runtime_error("MoldUDP64 sequence gap: expected " +
            std::to_string(delivery.expected) + ", received " + std::to_string(delivery.first));
    market.apply_frames(delivery.payload);
    return delivery.status;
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
                      std::size_t packet_limit, int timeout_ms) {
    if (!port || !packet_limit || timeout_ms <= 0 || session.size() != 10)
        throw std::invalid_argument("Expected port, packet limit, timeout and 10-byte session");
    mold::Sequence sequence(1, session);
    MulticastReceiver receiver(group, port, interface_address);
    std::array<std::uint8_t, 65536> buffer{};
    Market market(true);
    Received run;
    while (run.packets < packet_limit && !run.ended) {
        const auto n = receiver.receive(buffer, timeout_ms);
        run.ended = ingest(market, sequence, {buffer.data(), n}) == mold::Status::end;
        ++run.packets;
    }
    run.next_sequence = *sequence.expected();
    run.result = market.finish();
    return run;
}

Measurement measure_itch(Bytes frames, std::uint64_t start_ns, std::uint32_t speed,
                         bool multicast, bool capture) {
    Market market(capture);
    Measurement run;
    std::vector<Batch> packets;
    std::vector<std::int64_t> due;
    constexpr auto session = "ASTERTEST1";
    Bytes timed;
    // Inspect the schedule before timing. The measured path decodes the original
    // bytes again. Both paths inherit the same displayed orders at the cutoff.
    while (!frames.empty()) {
        const auto before = frames;
        const auto m = itch::decode(itch::next_frame(frames));
        if (m.timestamp_ns < run.last_ns)
            throw std::invalid_argument("Historical schedule requires ordered timestamps");
        run.last_ns = m.timestamp_ns;
        if (m.timestamp_ns < start_ns) {
            market.apply(m);
            ++run.initial_messages;
            continue;
        }
        if (!run.timed_messages) {
            timed = before;
            run.first_ns = m.timestamp_ns;
        }
        const auto offset = speed ? (m.timestamp_ns - run.first_ns) / speed : 0;
        if (speed) due.push_back(static_cast<std::int64_t>(offset));
        if (multicast) {
            const auto frame = before.first(before.size() - frames.size());
            const auto seq = run.initial_messages + run.timed_messages + 1;
            packets.push_back({mold::encode(session, seq, 1, frame), static_cast<std::int64_t>(offset)});
        }
        ++run.timed_messages;
    }
    if (timed.empty()) throw std::invalid_argument("No ITCH messages at or after start_ns");
    run.latency_ns.resize(due.size());
    if (multicast) {
        mold::Sequence sequence(run.initial_messages + 1, session);
        std::size_t i = 0;
        run.elapsed_ns = loopback(packets, [&](Bytes packet, Clock::time_point start) {
            if (ingest(market, sequence, packet) != mold::Status::data ||
                *sequence.expected() != run.initial_messages + i + 2)
                throw std::runtime_error("Unexpected loopback packet");
            if (speed) run.latency_ns[i] = elapsed(start) - due[i];
            ++i;
        });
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
} // namespace aster::feed
