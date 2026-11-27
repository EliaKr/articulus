#pragma once

#include <cstdlib>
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
#elif defined(__linux__)
#include <sched.h>
#endif

namespace articulus::simd::detail
{

#if defined(__linux__)
    // The CPUs a cgroup v2 quota (cpu.max, e.g. Docker's --cpus) on the process's cgroup or one of
    // its ancestors lets it use, rounded up; 0 without a quota.
    inline int cgroup_cpu_quota()
    {
        std::ifstream membership("/proc/self/cgroup");
        std::string line;
        while (std::getline(membership, line)) {
            if (line.rfind("0::", 0) != 0) {
                continue; // a cgroup v1 hierarchy
            }
            int cpus = 0;
            for (std::string path = line.substr(3);;) {
                std::ifstream limit("/sys/fs/cgroup" + path + "/cpu.max");
                std::string quota;
                long long period = 0;
                if ((limit >> quota >> period) && quota != "max" && period > 0) {
                    const long long microseconds = std::strtoll(quota.c_str(), nullptr, 10);
                    const int allowed = static_cast<int>((microseconds + period - 1) / period);
                    if (allowed > 0 && (cpus == 0 || allowed < cpus)) {
                        cpus = allowed;
                    }
                }
                const std::size_t slash = path.find_last_of('/');
                if (path.empty() || path == "/" || slash == std::string::npos) {
                    break;
                }
                path.erase(slash == 0 ? 1 : slash);
            }
            return cpus;
        }
        return 0;
    }
#endif

    // The number of physical cores, which the automatic thread count uses: two hardware threads
    // of one core share its L1 and L2, and the batched derivatives' per-worker scratch can need
    // more than one core's caches hold, so a second thread per core can slow them down. Only the
    // cores the process may run on count (its affinity, a container's or a job's limits). Falls
    // back to the hardware thread count when the platform does not report its cores.
    inline int count_physical_cores()
    {
        int cores = 0;
#if defined(__linux__)
        // One sibling list per core: the hardware threads that share it. Without a readable
        // affinity mask (more CPUs than a cpu_set_t holds), every CPU.
        cpu_set_t allowed;
        CPU_ZERO(&allowed);
        const bool masked = sched_getaffinity(0, sizeof(allowed), &allowed) == 0;
        std::set<std::string> cores_seen;
        for (int cpu = 0; cpu < (masked ? CPU_SETSIZE : 4096); ++cpu) {
            if (masked && !CPU_ISSET(cpu, &allowed)) {
                continue;
            }
            std::ifstream siblings("/sys/devices/system/cpu/cpu" + std::to_string(cpu)
                + "/topology/thread_siblings_list");
            if (!siblings) {
                if (!masked && cpu >= static_cast<int>(std::thread::hardware_concurrency())) {
                    break;
                }
                continue;
            }
            std::string list;
            if (std::getline(siblings, list) && !list.empty()) {
                cores_seen.insert(list);
            }
        }
        cores = static_cast<int>(cores_seen.size());
        const int quota = cgroup_cpu_quota();
        if (quota > 0 && quota < cores) {
            cores = quota;
        }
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
    }

    // count_physical_cores(), once per process.
    inline int physical_core_count()
    {
        static const int count = count_physical_cores();
        return count;
    }

} // namespace articulus::simd::detail
