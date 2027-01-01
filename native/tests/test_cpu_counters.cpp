#include "aster/cpu_counters.hpp"

#include <iostream>
#include <stdexcept>
#include <string_view>

int main() {
    try {
        aster::CpuCounters counters;
        for (int pass = 0; pass < 2; ++pass) {
            volatile std::uint64_t n = 1;
            if (pass == 1) counters.prepare();
            counters.start();
            for (int i = 0; i < 100000; ++i) n = n * 5 + 1;
            const auto result = counters.stop();
            std::cout << result.source << " " << result.status << '\n';
            const std::string_view status(result.status);
            const std::string_view source(result.source);
#if defined(__APPLE__)
            if (source != "proc_pid_rusage" || result.cache_misses || result.branch_misses)
                throw std::runtime_error("Invalid Darwin counter set");
#elif defined(__linux__)
            if (source != "perf_event_open") throw std::runtime_error("Missing perf backend");
#else
            if (source != "unsupported") throw std::runtime_error("Unknown counter backend");
#endif
            const bool complete = result.cycles && result.instructions &&
                                  result.cache_misses && result.branch_misses;
            const bool any = result.cycles || result.instructions ||
                             result.cache_misses || result.branch_misses;
            if (status == "ok") {
                if (!result.cycles.value_or(0) || !result.instructions.value_or(0))
                    throw std::runtime_error("Missing CPU counters");
                if (source == "perf_event_open" && !complete)
                    throw std::runtime_error("Incomplete Linux counter group");
            } else if (status == "partial") {
                if (!any || complete) throw std::runtime_error("Inconsistent partial reading");
            } else if (any) {
                throw std::runtime_error("Unavailable counter reported as measured");
            }
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
