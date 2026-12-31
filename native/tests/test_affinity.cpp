#include "aster/affinity.hpp"

#include <iostream>
#include <stdexcept>
#include <type_traits>

using aster::ScopedAffinity;
using aster::allowed_cpus;
static_assert(!std::is_copy_constructible_v<ScopedAffinity>);
static_assert(!std::is_move_constructible_v<ScopedAffinity>);

namespace {
void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void reject(int cpu) {
    try {
        ScopedAffinity pin(cpu);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Accepted an invalid CPU");
}
} // namespace

int main() {
    try {
        const auto before = allowed_cpus();
        {
            ScopedAffinity unchanged(-1);
            check(allowed_cpus() == before, "Default affinity changed");
        }
        reject(-2);
#if defined(__linux__)
        check(!before.empty(), "Missing Linux CPU mask");
        reject(CPU_SETSIZE);
        {
            const int target = before.back();
            ScopedAffinity pin(target);
            check(allowed_cpus() == std::vector<int>{target}, "Failed to pin calling thread");
            if (before.size() > 1) reject(before.front());
        }
#else
        check(before.empty(), "Unexpected CPU mask on unsupported platform");
        bool rejected = false;
        try {
            ScopedAffinity pin(0);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        check(rejected, "Unsupported pin request silently ignored");
#endif
        check(allowed_cpus() == before, "Failed to restore calling thread's affinity");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
