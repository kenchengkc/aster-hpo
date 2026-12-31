#pragma once

#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

namespace aster {

// The calling thread's current mask, or an empty list on unsupported platforms.
std::vector<int> allowed_cpus();

// Keep the guard on the thread that created it. CPU -1 leaves affinity unchanged.
class ScopedAffinity {
public:
    explicit ScopedAffinity(int cpu);
    ~ScopedAffinity();
    ScopedAffinity(const ScopedAffinity&) = delete;
    ScopedAffinity& operator=(const ScopedAffinity&) = delete;

#if defined(__linux__)
private:
    cpu_set_t previous_;
    bool pinned_ = false;
#endif
};

} // namespace aster
