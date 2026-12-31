#include "aster/accounting.hpp"
#include "aster/replay.hpp"
#include "aster/training.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <memory>

namespace nb = nanobind;
using Input = nb::ndarray<nb::numpy, const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Output = nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using VectorInput = nb::ndarray<nb::numpy, const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

void bind_itch(nb::module_& module);
void bind_order_book(nb::module_& module);

NB_MODULE(_core, module) {
    bind_order_book(module);
    bind_itch(module);
    module.attr("__version__") = ASTER_NATIVE_VERSION;
    module.def("build_info", [] {
        nb::dict result;
        result["compiler"] = __VERSION__;
        result["build_type"] = ASTER_BUILD_TYPE;
        result["flags"] = ASTER_BUILD_FLAGS;
        result["source_files"] = ASTER_SOURCE_FILES;
        result["source_sha256"] = ASTER_SOURCE_SHA256;
        result["precision"] = "float64";
        result["fp_contract"] = "off";
#ifdef ASTER_USE_ACCELERATE
        result["training_math"] = "Accelerate/vForce";
#else
        result["training_math"] = "C++ standard library";
#endif
        return result;
    });
    using Quotes = nb::ndarray<nb::numpy, const std::int64_t, nb::shape<-1, 3>,
                               nb::c_contig, nb::device::cpu>;
    module.def("_replay", [](Quotes quotes, std::int64_t threshold, std::int64_t delay,
                              std::int64_t slippage, double rate) {
        const auto* data = quotes.data();
        if (reinterpret_cast<std::uintptr_t>(data) % alignof(std::int64_t))
            throw std::invalid_argument("Unaligned quotes");
        aster::Replay engine({threshold, delay, slippage, rate});
        const auto count = quotes.shape(0);
        {
            nb::gil_scoped_release release;
            for (std::size_t i = 0; i < count; ++i, data += 3)
                engine.on_quote({data[0], data[1], data[2]});
        }
        const auto result = engine.finish();
        nb::dict output;
        output["events"] = result.events;
        output["trades"] = result.trades;
        output["pnl"] = result.accounting.pnl;
        output["costs"] = result.accounting.costs;
        output["turnover"] = result.accounting.turnover;
        return output;
    }, nb::arg("quotes").noconvert(), nb::arg("threshold_ticks"), nb::arg("delay_ns"),
       nb::arg("slippage_ticks"), nb::arg("cost_rate"));
    module.def("_hedge_pnl_into", [](Input prices, Input holdings,
               Output pnl, Output costs, Output turnover, double cost_rate) {
        const std::size_t paths = prices.shape(0);
        const std::size_t intervals = holdings.shape(1);
        if (holdings.shape(0) != paths || prices.shape(1) != intervals + 1)
            throw std::invalid_argument("Accounting shapes do not match");
        nb::gil_scoped_release release;
        aster::hedge_pnl({prices.data(), prices.size()}, {holdings.data(), holdings.size()},
                        paths, intervals, cost_rate, {pnl.data(), pnl.size()},
                        {costs.data(), costs.size()}, {turnover.data(), turnover.size()});
    }, nb::arg("prices").noconvert(), nb::arg("holdings").noconvert(),
       nb::arg("pnl").noconvert(), nb::arg("costs").noconvert(),
       nb::arg("turnover").noconvert(), nb::arg("cost_rate"));
    nb::class_<aster::Accounting>(module, "Accounting")
        .def_ro("pnl", &aster::Accounting::pnl)
        .def_ro("costs", &aster::Accounting::costs)
        .def_ro("turnover", &aster::Accounting::turnover);
    nb::class_<aster::Ledger>(module, "Ledger")
        .def(nb::init<double, double>(), nb::arg("initial_price"), nb::arg("cost_rate"))
        .def("update", &aster::Ledger::update, nb::arg("price"), nb::arg("target_holding"))
        .def("finish", &aster::Ledger::finish, nb::arg("terminal_price"))
        .def("reset", &aster::Ledger::reset, nb::arg("initial_price"), nb::arg("cost_rate"))
        .def("result", &aster::Ledger::result);
    nb::class_<aster::TrainingWorkspace>(module, "_TrainingWorkspace")
        .def(nb::init<std::size_t, std::size_t, std::size_t>())
        .def("evaluate", [](aster::TrainingWorkspace& ws, Input prices, Input w1,
                            VectorInput b1, VectorInput w2, VectorInput b2, double strike,
                            double normalization, double capital, double cost_rate, double reg) {
            if (prices.shape(0) != ws.paths() || prices.shape(1) != ws.steps() + 1 ||
                w1.shape(0) != 2 || w1.shape(1) != ws.width())
                throw std::invalid_argument("Training array shapes do not match the workspace");
            const auto n = ws.gradient_size();
            auto output = std::make_unique<double[]>(n);
            double loss;
            {
                nb::gil_scoped_release release;
                loss = ws.loss_and_gradient({prices.data(), prices.size()},
                    {{w1.data(), w1.size()}, {b1.data(), b1.size()},
                     {w2.data(), w2.size()}, {b2.data(), b2.size()}},
                    {strike, normalization, capital, cost_rate, reg}, {output.get(), n});
            }
            nb::capsule owner(output.get(), [](void* p) noexcept { delete[] static_cast<double*>(p); });
            auto* data = output.release();
            return nb::make_tuple(loss, Output(data, {n}, owner));
        }, nb::arg("prices").noconvert(), nb::arg("w1").noconvert(), nb::arg("b1").noconvert(),
           nb::arg("w2").noconvert(), nb::arg("b2").noconvert(), nb::arg("strike"),
           nb::arg("normalization"), nb::arg("capital"), nb::arg("cost_rate"), nb::arg("regularization"));
}
