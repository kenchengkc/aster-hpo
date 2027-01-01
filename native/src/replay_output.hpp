#pragma once

#include "aster/cpu_counters.hpp"
#include "aster/replay.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace aster::python {
namespace nb = nanobind;
using Buffer = std::vector<std::int64_t>;

inline nb::dict cpu_reading(const CpuReading& reading) {
    nb::dict cpu;
    cpu["source"] = reading.source;
    cpu["status"] = reading.status;
    cpu["cycles"] = reading.cycles;
    cpu["instructions"] = reading.instructions;
    cpu["cache_misses"] = reading.cache_misses;
    cpu["branch_misses"] = reading.branch_misses;
    return cpu;
}

inline nb::ndarray<nb::numpy, std::int64_t> array(Buffer&& values, std::size_t columns) {
    auto buffer = std::make_unique<Buffer>(std::move(values));
    if (buffer->empty()) buffer->reserve(1);
    nb::capsule owner(buffer.get(), [](void* p) noexcept { delete static_cast<Buffer*>(p); });
    auto* storage = buffer.release();
    return {storage->data(), {storage->size() / columns, columns}, owner};
}

inline nb::object policy(const std::optional<ReplayResult>& p) {
    if (!p) return nb::none();
    nb::dict result;
    result["events"] = p->events;
    result["trades"] = p->trades;
    result["pnl"] = p->accounting.pnl;
    result["costs"] = p->accounting.costs;
    result["turnover"] = p->accounting.turnover;
    return result;
}
} // namespace aster::python
