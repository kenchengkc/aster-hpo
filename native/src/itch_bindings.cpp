#include "aster/market_feed.hpp"
#include "replay_output.hpp"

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

nb::dict receive(const std::string& group, std::uint16_t port, const std::string& interface,
                 const std::string& session, std::size_t limit, int timeout_ms) {
    feed::Received run;
    {
        nb::gil_scoped_release release;
        run = feed::receive_itch(group, port, interface, session, limit, timeout_ms);
    }
    nb::dict out;
    out["result"] = output(std::move(run.result), true);
    out["packets"] = run.packets;
    out["next_sequence"] = run.next_sequence;
    out["ended"] = run.ended;
    return out;
}

nb::dict measure(Tape data, std::uint64_t start_ns, std::uint32_t speed, bool multicast,
                 bool capture) {
    feed::Measurement run;
    {
        nb::gil_scoped_release release;
        run = feed::measure_itch({data.data(), data.size()}, start_ns, speed, multicast, capture);
    }
    nb::dict out;
    out["result"] = output(std::move(run.result), capture);
    out["initial_messages"] = run.initial_messages;
    out["timed_messages"] = run.timed_messages;
    out["first_ns"] = run.first_ns;
    out["last_ns"] = run.last_ns;
    out["elapsed_ns"] = run.elapsed_ns;
    out["latency_ns"] = python::array(std::move(run.latency_ns), 1);
    return out;
}
} // namespace

void bind_itch(nb::module_& module) {
    module.def("_replay_itch", &replay, nb::arg("data").noconvert());
    module.def("_receive_itch", &receive);
    module.def("_measure_itch", &measure, nb::arg("data").noconvert(), nb::arg("start_ns"),
               nb::arg("speed"), nb::arg("multicast"), nb::arg("capture"));
}
