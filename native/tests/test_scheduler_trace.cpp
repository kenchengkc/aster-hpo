#include "aster/scheduler_trace.hpp"

#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <thread>

namespace {
void check_capture() {
    aster::SchedulerTrace trace;
    for (int i = 0; i < 2; ++i) {
        [[maybe_unused]] const auto before = std::chrono::steady_clock::now();
        trace.start();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        const auto reading = trace.stop();
        [[maybe_unused]] const auto after = std::chrono::steady_clock::now();
        const std::string_view status(reading.status);
        std::cout << status << " " << reading.intervals.size() << '\n';
#if defined(__linux__)
        if (status == "permission_denied" || status == "unavailable" || status == "mmap_failed")
            continue;
        if (status != "ok" || reading.intervals.empty())
            throw std::runtime_error("Did not capture sleeping thread");
        using namespace std::chrono;
        const auto stamp = [](auto time) {
            return static_cast<std::uint64_t>(duration_cast<nanoseconds>(time.time_since_epoch()).count());
        };
        auto previous = stamp(before);
        for (const auto& event : reading.intervals) {
            if (event.out_ns < previous || event.in_ns < event.out_ns || event.in_ns > stamp(after))
                throw std::runtime_error("Invalid scheduler timestamps");
            previous = event.in_ns;
        }
#else
        if (status != "unsupported" || !reading.intervals.empty())
            throw std::runtime_error("Unexpected scheduler trace on unsupported host");
#endif
    }
}
} // namespace

int main() {
    try {
        check_capture();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
