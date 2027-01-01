#pragma once

#include "aster/itch.hpp"
#include "aster/itch_loopback.hpp"
#include "aster/replay.hpp"

#include <array>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace aster::feed {

struct Stock {
    std::uint16_t locate = 0;
    std::uint64_t orders = 0;
    std::uint32_t bid = 0, ask = 0;
    std::uint64_t bid_shares = 0, ask_shares = 0;
    std::uint64_t executions = 0, executed_shares = 0;
    std::vector<std::int64_t> quotes; // Flat timestamp, best bid and best ask triples.
    std::optional<ReplayResult> policy;
};

struct MarketResult {
    std::uint64_t messages = 0;
    std::array<std::uint64_t, 256> types{};
    std::map<std::string, Stock> symbols;
};

// Input must start with the directory and contain the complete history for each stock.
MarketResult replay_history(itch::Bytes frames);

using RecoveryServer = std::optional<std::pair<std::string, std::uint16_t>>;

struct UdpStats {
    std::size_t packets = 0, batches = 0;
    std::uint64_t gaps = 0, requests = 0, recovered = 0;
};

struct Received : UdpStats {
    MarketResult result;
    std::uint64_t next_sequence = 1;
    bool ended = false;
};

// Read a bounded session from sequence 1. Gaps are fatal unless a recovery server is set.
Received receive_itch(const std::string& group, std::uint16_t port,
                      const std::string& interface_address, const std::string& session,
                      std::size_t packet_limit, int timeout_ms, std::size_t batch_size = 1,
                      const RecoveryServer& recovery = std::nullopt);

struct Measurement : UdpStats {
    MarketResult result;
    std::uint64_t initial_messages = 0, timed_messages = 0;
    std::uint64_t first_ns = 0, last_ns = 0;
    std::int64_t elapsed_ns = 0;
    // Scheduled packet release minus each message's original scaled arrival.
    std::int64_t max_hold_ns = 0, total_hold_ns = 0;
    std::vector<std::int64_t> latency_ns;
};

// Adaptive grouping sends the first message after an idle gap immediately.
// Drain mode retains the speed-dependent packet boundaries but skips pacing and latency samples.
Measurement measure_itch(itch::Bytes frames, std::uint64_t start_ns, std::uint32_t speed,
                         bool multicast, bool capture, std::size_t batch_size = 1,
                         std::size_t drop_every = 0, const RecoveryServer& recovery = std::nullopt,
                         std::size_t max_messages = 1, std::int64_t max_wait_ns = 0,
                         bool adaptive = false, bool drain = false, LoopOptions options = {});

struct LossProbe {
    std::size_t sent = 0, received = 0, duplicates = 0, batches = 0;
    std::int64_t send_ns = 0;
};

// Send without receiver feedback. A nonzero speed preserves the scaled arrival schedule.
LossProbe probe_itch_loss(itch::Bytes frames, std::uint64_t start_ns,
                          std::size_t batch_size, std::uint32_t speed = 0);

} // namespace aster::feed
