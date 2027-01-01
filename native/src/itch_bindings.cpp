#include "aster/market_feed.hpp"
#include "replay_output.hpp"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>

namespace nb = nanobind;
namespace {
using namespace aster;
using Tape = nb::ndarray<nb::numpy, const std::uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

nb::dict output(feed::MarketResult&& result, bool capture) {
    nb::dict out, types, symbols;
    for (std::size_t i = 0; i < result.types.size(); ++i) {
        if (result.types[i]) types[nb::cast(std::string(1, static_cast<char>(i)))] = result.types[i];
    }
    for (auto& [name, stock] : result.symbols) {
        nb::dict row;
        row["locate"] = stock.locate;
        row["orders"] = stock.orders;
        row["bid"] = stock.bid;
        row["ask"] = stock.ask;
        row["bid_shares"] = stock.bid_shares;
        row["ask_shares"] = stock.ask_shares;
        row["executions"] = stock.executions;
        row["executed_shares"] = stock.executed_shares;
        row["policy"] = python::policy(stock.policy);
        if (capture) row["quotes"] = python::array(std::move(stock.quotes), 3);
        symbols[nb::cast(name)] = row;
    }
    out["messages"] = result.messages;
    out["types"] = types;
    out["symbols"] = symbols;
    return out;
}

nb::dict replay(Tape data) {
    feed::MarketResult result;
    {
        nb::gil_scoped_release release;
        result = feed::replay_history({data.data(), data.size()});
    }
    return output(std::move(result), true);
}

nb::dict stats(const feed::UdpStats& run) {
    nb::dict out;
    out["packets"] = run.packets;
    out["batches"] = run.batches;
    out["gaps"] = run.gaps;
    out["requests"] = run.requests;
    out["recovered"] = run.recovered;
    return out;
}

nb::dict receive(const std::string& group, std::uint16_t port, const std::string& interface,
                 const std::string& session, std::size_t limit, int timeout_ms,
                 std::size_t batch_size, const feed::RecoveryServer& recovery) {
    feed::Received run;
    {
        nb::gil_scoped_release release;
        run = feed::receive_itch(group, port, interface, session, limit, timeout_ms,
                                 batch_size, recovery);
    }
    auto out = stats(run);
    out["result"] = output(std::move(run.result), true);
    out["next_sequence"] = run.next_sequence;
    out["ended"] = run.ended;
    return out;
}

nb::dict measure(Tape data, std::uint64_t start_ns, std::uint32_t speed, bool multicast,
                 bool capture, std::size_t batch_size, std::size_t drop_every,
                 const feed::RecoveryServer& recovery, std::size_t max_messages,
                 std::int64_t max_wait_ns, bool adaptive, bool drain) {
    feed::Measurement run;
    {
        nb::gil_scoped_release release;
        run = feed::measure_itch({data.data(), data.size()}, start_ns, speed, multicast, capture,
                                 batch_size, drop_every, recovery, max_messages, max_wait_ns,
                                 adaptive, drain);
    }
    auto out = stats(run);
    out["result"] = output(std::move(run.result), capture);
    out["initial_messages"] = run.initial_messages;
    out["timed_messages"] = run.timed_messages;
    out["first_ns"] = run.first_ns;
    out["last_ns"] = run.last_ns;
    out["elapsed_ns"] = run.elapsed_ns;
    out["max_hold_ns"] = run.max_hold_ns;
    out["total_hold_ns"] = run.total_hold_ns;
    out["latency_ns"] = python::array(std::move(run.latency_ns), 1);
    return out;
}

nb::dict probe(Tape data, std::uint64_t start_ns, std::size_t batch_size, std::uint32_t speed) {
    feed::LossProbe run;
    {
        nb::gil_scoped_release release;
        run = feed::probe_itch_loss({data.data(), data.size()}, start_ns, batch_size, speed);
    }
    nb::dict out;
    out["sent"] = run.sent;
    out["received"] = run.received;
    out["missing"] = run.sent - run.received;
    out["duplicates"] = run.duplicates;
    out["batches"] = run.batches;
    out["send_ns"] = run.send_ns;
    return out;
}
} // namespace

void bind_itch(nb::module_& module) {
    module.def("_replay_itch", &replay, nb::arg("data").noconvert());
    module.def("_receive_itch", &receive, nb::arg("group"), nb::arg("port"), nb::arg("interface"),
               nb::arg("session"), nb::arg("packet_limit"), nb::arg("timeout_ms"),
               nb::arg("batch_size") = 1, nb::arg("recovery") = nb::none());
    module.def("_probe_itch_loss", &probe, nb::arg("data").noconvert(), nb::arg("start_ns"),
               nb::arg("batch_size"), nb::arg("speed") = 0);
    module.def("_measure_itch", &measure, nb::arg("data").noconvert(), nb::arg("start_ns"),
               nb::arg("speed"), nb::arg("multicast"), nb::arg("capture"),
               nb::arg("batch_size") = 1, nb::arg("drop_every") = 0, nb::arg("recovery") = nb::none(),
               nb::arg("max_messages") = 1, nb::arg("max_wait_ns") = 0,
               nb::arg("adaptive") = false, nb::arg("drain") = false);
}
