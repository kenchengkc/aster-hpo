#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace aster {

struct SwitchInterval {
    std::uint64_t out_ns, in_ns; // CLOCK_MONOTONIC
    bool preempted;
};

struct SchedulerReading {
    const char* status = "unsupported";
    std::vector<SwitchInterval> intervals;
};

// Capture only the calling thread. Start and stop on that same thread.
// One 8 MiB mapping holds about 262,000 switch pairs without a reader thread.
class SchedulerTrace {
public:
    explicit SchedulerTrace(std::size_t capacity_bytes = 8 * 1024 * 1024);
    ~SchedulerTrace();
    SchedulerTrace(const SchedulerTrace&) = delete;
    SchedulerTrace& operator=(const SchedulerTrace&) = delete;

    void start();
    SchedulerReading stop();

private:
    struct Capture;
    std::unique_ptr<Capture> active_;
    std::size_t capacity_;
};

} // namespace aster
