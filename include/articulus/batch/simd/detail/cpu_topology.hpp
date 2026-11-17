#pragma once

#include <fstream>
#include <set>
#include <string>
#include <thread>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <vector>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#include <sys/types.h>
#endif

namespace articulus::simd::detail
{

    // The number of physical cores, which the automatic thread count uses: two hardware threads
    // of one core share its L1 and L2, and the batched derivatives' per-worker scratch can need
    // more than one core's caches hold, so a second thread per core can slow them down. Falls
    // back to the hardware thread count when the platform does not report its cores.
    inline int physical_core_count()
    {
        static const int count = [] {
            int cores = 0;
#if defined(__linux__)
            // One sibling list per core: the hardware threads that share it.
            std::set<std::string> cores_seen;
            for (int cpu = 0; cpu < 4096; ++cpu) {
                std::ifstream siblings("/sys/devices/system/cpu/cpu" + std::to_string(cpu)
                    + "/topology/thread_siblings_list");
                if (!siblings) {
                    if (cpu >= static_cast<int>(std::thread::hardware_concurrency())) {
                        break;
                    }
                    continue;
                }
                std::string list;
                std::getline(siblings, list);
                cores_seen.insert(list);
            }
            cores = static_cast<int>(cores_seen.size());
#elif defined(__APPLE__)
            int physical = 0;
            std::size_t size = sizeof(physical);
            if (sysctlbyname("hw.physicalcpu", &physical, &size, nullptr, 0) == 0) {
                cores = physical;
            }
#elif defined(_WIN32)
            DWORD bytes = 0;
            GetLogicalProcessorInformation(nullptr, &bytes);
            std::vector<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> info(
                bytes / sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION));
            if (!info.empty() && GetLogicalProcessorInformation(info.data(), &bytes)) {
                for (const auto& entry : info) {
                    cores += entry.Relationship == RelationProcessorCore ? 1 : 0;
                }
            }
#endif
            if (cores <= 0) {
                cores = static_cast<int>(std::thread::hardware_concurrency());
            }
            return cores > 0 ? cores : 1;
        }();
        return count;
    }

} // namespace articulus::simd::detail
