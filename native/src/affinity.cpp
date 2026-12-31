#include "aster/affinity.hpp"

#include <stdexcept>
#include <system_error>

#if defined(__linux__)
#include <pthread.h>
#endif

namespace aster {

#if defined(__linux__)
namespace {
cpu_set_t current_mask() {
    cpu_set_t mask{};
    if (int error = pthread_getaffinity_np(pthread_self(), sizeof(mask), &mask))
        throw std::system_error(error, std::generic_category(), "pthread_getaffinity_np");
    return mask;
}
} // namespace
#endif

std::vector<int> allowed_cpus() {
    std::vector<int> cpus;
#if defined(__linux__)
    const auto mask = current_mask();
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
        if (CPU_ISSET(cpu, &mask)) cpus.push_back(cpu);
#endif
    return cpus;
}

ScopedAffinity::ScopedAffinity(int cpu) {
    if (cpu == -1) return;
    if (cpu < 0) throw std::invalid_argument("CPU index must be nonnegative or -1");
#if defined(__linux__)
    previous_ = current_mask();
    if (cpu >= CPU_SETSIZE || !CPU_ISSET(cpu, &previous_))
        throw std::invalid_argument("CPU index outside the calling thread's allowed set");
    cpu_set_t requested;
    CPU_ZERO(&requested);
    CPU_SET(cpu, &requested);
    if (int error = pthread_setaffinity_np(pthread_self(), sizeof(requested), &requested))
        throw std::system_error(error, std::generic_category(), "pthread_setaffinity_np");
    try {
        const auto actual = current_mask();
        if (!CPU_EQUAL(&requested, &actual))
            throw std::runtime_error("CPU affinity verification failed");
    } catch (...) {
        // A constructor that throws will not run the guard's destructor.
        pthread_setaffinity_np(pthread_self(), sizeof(previous_), &previous_);
        throw;
    }
    pinned_ = true;
#else
    throw std::runtime_error("CPU pinning is only supported on Linux");
#endif
}

ScopedAffinity::~ScopedAffinity() {
#if defined(__linux__)
    if (pinned_) pthread_setaffinity_np(pthread_self(), sizeof(previous_), &previous_);
#endif
}

} // namespace aster
