#pragma once

#include <array>
#include <cstdint>
#include <optional>

namespace aster {

struct CpuReading {
    const char* source = "unsupported";
    const char* status = "unsupported";
    std::optional<std::uint64_t> cycles, instructions, cache_misses, branch_misses;
};

// Linux counts this thread's user-mode work. macOS counts the entire process.
// Missing counters stay empty, since a measured zero is meaningful for misses.
class CpuCounters {
public:
    CpuCounters() = default;
    ~CpuCounters();
    CpuCounters(const CpuCounters&) = delete;
    CpuCounters& operator=(const CpuCounters&) = delete;

    // Open Linux event descriptors on the counting thread before a start barrier.
    void prepare();
    void start();
    CpuReading stop();

private:
    bool active_ = false;
    CpuReading reading_;
#if defined(__linux__)
    bool prepared_ = false;
    std::array<int, 4> fds_{-1, -1, -1, -1};
    int leader_ = -1;
    void close_group();
#endif
};

} // namespace aster
