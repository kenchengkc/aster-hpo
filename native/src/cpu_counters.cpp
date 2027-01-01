#include "aster/cpu_counters.hpp"

#include <cerrno>
#include <stdexcept>

#if defined(__APPLE__)
#include <libproc.h>
#include <sys/resource.h>
#include <unistd.h>
#elif defined(__linux__)
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace aster {

#if defined(__APPLE__)
namespace {
CpuReading snapshot() {
    CpuReading reading;
    reading.source = "proc_pid_rusage";
    rusage_info_v4 info{};
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, reinterpret_cast<rusage_info_t*>(&info))) {
        reading.status = (errno == EPERM || errno == EACCES) ? "permission_denied" : "read_error";
    } else if (!info.ri_cycles || !info.ri_instructions) {
        reading.status = "unavailable";
    } else {
        reading.status = "ok";
        reading.cycles = info.ri_cycles;
        reading.instructions = info.ri_instructions;
    }
    return reading;
}
} // namespace
#elif defined(__linux__)
void CpuCounters::close_group() {
    for (int& fd : fds_) {
        if (fd >= 0) close(fd);
        fd = -1;
    }
    leader_ = -1;
}
#endif

CpuCounters::~CpuCounters() {
#if defined(__linux__)
    close_group();
#endif
}

void CpuCounters::prepare() {
    if (active_) throw std::logic_error("Counter measurement already started");
#if defined(__linux__)
    if (prepared_) return;
    prepared_ = true;
    reading_ = {};
    reading_.source = "perf_event_open";
    reading_.status = "unavailable";
    constexpr std::array events{PERF_COUNT_HW_CPU_CYCLES, PERF_COUNT_HW_INSTRUCTIONS,
                                PERF_COUNT_HW_CACHE_MISSES, PERF_COUNT_HW_BRANCH_MISSES};
    perf_event_attr attr{};
    attr.type = PERF_TYPE_HARDWARE;
    attr.size = sizeof(attr);
    attr.exclude_kernel = 1;
    attr.exclude_hv = 1;
    attr.read_format = PERF_FORMAT_GROUP | PERF_FORMAT_TOTAL_TIME_ENABLED |
                       PERF_FORMAT_TOTAL_TIME_RUNNING;
    for (std::size_t i = 0; i < events.size(); ++i) {
        attr.config = events[i];
        attr.disabled = leader_ < 0;
        fds_[i] = static_cast<int>(syscall(SYS_perf_event_open, &attr, 0, -1,
                                           leader_, PERF_FLAG_FD_CLOEXEC));
        if (fds_[i] < 0) {
            if (errno == EPERM || errno == EACCES) reading_.status = "permission_denied";
        } else if (leader_ < 0) {
            leader_ = fds_[i];
        }
    }
#endif
}

void CpuCounters::start() {
    prepare();
    active_ = true;
#if defined(__APPLE__)
    reading_ = snapshot();
#elif defined(__linux__)
    prepared_ = false;
    if (leader_ >= 0 && ioctl(leader_, PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP) < 0) {
        reading_.status = "read_error";
        close_group();
    }
#endif
}

CpuReading CpuCounters::stop() {
    if (!active_) throw std::logic_error("Counter measurement has not started");
    active_ = false;
#if defined(__APPLE__)
    if (!reading_.cycles) return reading_;
    auto end = snapshot();
    if (!end.cycles) return end;
    if (*end.cycles <= *reading_.cycles || *end.instructions <= *reading_.instructions) {
        end.status = "unavailable";
        end.cycles.reset();
        end.instructions.reset();
    } else {
        *end.cycles -= *reading_.cycles;
        *end.instructions -= *reading_.instructions;
    }
    return end;
#elif defined(__linux__)
    if (leader_ < 0) return reading_;
    const int disabled = ioctl(leader_, PERF_EVENT_IOC_DISABLE, PERF_IOC_FLAG_GROUP);
    // PERF_FORMAT_GROUP packs values in creation order, skipping failed opens.
    std::array<std::uint64_t, 7> data{};
    const auto bytes = read(leader_, data.data(), sizeof(data));
    std::size_t opened = 0;
    for (int fd : fds_) opened += fd >= 0;
    if (disabled < 0 || bytes != static_cast<ssize_t>((3 + opened) * sizeof(data[0])) ||
        data[0] != opened) {
        reading_.status = "read_error";
    } else if (!data[2] || data[1] != data[2]) {
        // Never report counts from only part of the measured region.
        reading_.status = "multiplexed";
    } else {
        std::array fields{&reading_.cycles, &reading_.instructions,
                          &reading_.cache_misses, &reading_.branch_misses};
        std::size_t index = 3;
        for (std::size_t i = 0; i < fields.size(); ++i)
            if (fds_[i] >= 0) *fields[i] = data[index++];
        reading_.status = opened == fields.size() ? "ok" : "partial";
    }
    close_group();
#endif
    return reading_;
}

} // namespace aster
