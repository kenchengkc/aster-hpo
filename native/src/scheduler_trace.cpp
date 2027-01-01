#include "aster/scheduler_trace.hpp"

#include <stdexcept>
#include <utility>

#if defined(__linux__)
#include <bit>
#include <cerrno>
#include <cstring>
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#endif

namespace aster {

#if defined(__linux__)
namespace {
// With sample_id_all and PERF_SAMPLE_TIME, a per-thread switch has just
// the event header and a single timestamp. No tail updates until teardown.
struct SwitchRecord {
    perf_event_header header;
    std::uint64_t time;
};

SchedulerReading decode(const void* mapping, std::size_t size) {
    const auto& meta = *static_cast<const perf_event_mmap_page*>(mapping);
    const auto head = __atomic_load_n(&meta.data_head, __ATOMIC_ACQUIRE);
    if (!meta.data_offset || meta.data_offset > size || meta.data_size != size - meta.data_offset)
        return {"read_error", {}};
    // A full, non-overwriting ring can drop the final events without ever
    // having room for PERF_RECORD_LOST. Reject even a possibly full trace.
    if (meta.data_size < sizeof(SwitchRecord) || head >= meta.data_size - sizeof(SwitchRecord))
        return {"overflow", {}};
    if (head % (2 * sizeof(SwitchRecord))) return {"incomplete", {}};

    SchedulerReading result{"ok", {}};
    result.intervals.reserve(head / (2 * sizeof(SwitchRecord)));
    const auto* data = static_cast<const std::byte*>(mapping) + meta.data_offset;
    std::uint64_t previous = 0;
    for (std::size_t pos = 0; pos < head; pos += 2 * sizeof(SwitchRecord)) {
        SwitchRecord out, in;
        std::memcpy(&out, data + pos, sizeof(out));
        std::memcpy(&in, data + pos + sizeof(out), sizeof(in));
        if (out.header.type != PERF_RECORD_SWITCH || out.header.size != sizeof(out) ||
            in.header.type != PERF_RECORD_SWITCH || in.header.size != sizeof(in) ||
            !(out.header.misc & PERF_RECORD_MISC_SWITCH_OUT) ||
            (in.header.misc & PERF_RECORD_MISC_SWITCH_OUT) ||
            out.time < previous || in.time < out.time)
            return {"incomplete", {}};
        const bool preempted = out.header.misc & PERF_RECORD_MISC_SWITCH_OUT_PREEMPT;
        result.intervals.push_back({out.time, in.time, preempted});
        previous = in.time;
    }
    return result;
}
} // namespace

struct SchedulerTrace::Capture {
    int fd = -1;
    void* mapping = MAP_FAILED;
    std::size_t size = 0;
    const char* error = nullptr;

    explicit Capture(std::size_t capacity) {
        perf_event_attr attr{};
        attr.size = sizeof(attr);
        attr.type = PERF_TYPE_SOFTWARE;
        attr.config = PERF_COUNT_SW_DUMMY;
        attr.context_switch = 1;
        attr.sample_id_all = 1;
        attr.sample_type = PERF_SAMPLE_TIME;
        attr.use_clockid = 1;
        attr.clockid = CLOCK_MONOTONIC;
        attr.exclude_kernel = 1;
        attr.disabled = 1;
        fd = static_cast<int>(syscall(SYS_perf_event_open, &attr, 0, -1, -1, PERF_FLAG_FD_CLOEXEC));
        if (fd < 0) {
            error = errno == EACCES || errno == EPERM ? "permission_denied" : "unavailable";
            return;
        }
        const auto page = static_cast<std::size_t>(getpagesize());
        // A host's locked-memory allowance can be smaller than the requested ring.
        for (auto pages = std::bit_floor(capacity / page); pages; pages /= 2) {
            size = (pages + 1) * page;
            mapping = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            if (mapping != MAP_FAILED) break;
        }
        if (mapping == MAP_FAILED) error = "mmap_failed";
        else if (ioctl(fd, PERF_EVENT_IOC_ENABLE, 0)) error = "enable_failed";
    }

    ~Capture() {
        if (mapping != MAP_FAILED) munmap(mapping, size);
        if (fd >= 0) close(fd);
    }

    SchedulerReading finish() {
        if (error) return {error, {}};
        if (ioctl(fd, PERF_EVENT_IOC_DISABLE, 0)) return {"read_error", {}};
        return decode(mapping, size);
    }
};
#else
struct SchedulerTrace::Capture {
    explicit Capture(std::size_t) {}
    SchedulerReading finish() { return {}; }
};
#endif

SchedulerTrace::SchedulerTrace(std::size_t capacity_bytes) : capacity_(capacity_bytes) {}
SchedulerTrace::~SchedulerTrace() = default;

void SchedulerTrace::start() {
    if (active_) throw std::logic_error("Scheduler trace already started");
    active_ = std::make_unique<Capture>(capacity_);
}

SchedulerReading SchedulerTrace::stop() {
    if (!active_) throw std::logic_error("Scheduler trace has not started");
    auto capture = std::move(active_);
    return capture->finish();
}

} // namespace aster
