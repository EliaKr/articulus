#include <articulus/algorithm/simd/aba.hpp>
#include <articulus/algorithm/simd/aba_vjp.hpp>
#include <articulus/simd.hpp>

#include <atomic>
#include <filesystem>
#include <memory>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sched.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "../support/models.hpp"
#include "../support/simd_mimic_model.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::simd_thread_team
{

    std::atomic<int> team_calls { 0 };
    std::atomic<int> team_threads_requested { 0 };

    // A stand-in for OpenMP's GOMP_parallel: `job` on every thread, the caller included.
    void run_team(void (*job)(void*), void* data, unsigned threads, unsigned flags)
    {
        expect(flags == 0, "team flags");
        team_calls.fetch_add(1);
        team_threads_requested.store(static_cast<int>(threads));
        std::vector<std::thread> others;
        for (unsigned thread = 1; thread < threads; ++thread) {
            others.emplace_back(job, data);
        }
        job(data);
        for (std::thread& other : others) {
            other.join();
        }
    }

    template <class T> struct State
    {
        std::vector<T> q, v, tau;

        State(const articulus::Model<T>& model, int batch) :
            q(static_cast<std::size_t>(model.nq() * batch)),
            v(static_cast<std::size_t>(model.nv() * batch)),
            tau(static_cast<std::size_t>(model.nv() * batch))
        {
            std::vector<T> neutral(static_cast<std::size_t>(model.nq()));
            articulus::neutral(model, neutral.data());
            for (int coordinate = 0; coordinate < model.nq(); ++coordinate) {
                for (int robot = 0; robot < batch; ++robot) {
                    q[static_cast<std::size_t>(robot * model.nq() + coordinate)]
                        = neutral[static_cast<std::size_t>(coordinate)];
                }
            }
            for (int index = 0; index < model.nv() * batch; ++index) {
                v[static_cast<std::size_t>(index)] = T(0.01) * static_cast<T>(index % 17);
                tau[static_cast<std::size_t>(index)] = T(0.02) * static_cast<T>(index % 13);
            }
        }
    };

    // The same results as a serial workspace, starting no thread of its own.
    template <class T, int Width>
    void test_results(const articulus::Model<T>& model, int batch, int threads)
    {
        namespace simd = articulus::simd;
        const State<T> state(model, batch);
        const std::size_t size = static_cast<std::size_t>(model.nv() * batch);
        std::vector<T> expected(size), actual(size);
        std::vector<T> expected_q(size), expected_v(size), expected_tau(size), actual_q(size),
            actual_v(size), actual_tau(size);
        const std::vector<T> a_bar(size, T(1));

        simd::Workspace<T, Width> serial(model, batch, 1);
        simd::aba(model, serial, state.q.data(), state.v.data(), state.tau.data(), expected.data());
        std::vector<T> byproduct(size);
        simd::aba_vjp(model, serial, state.q.data(), state.v.data(), state.tau.data(), a_bar.data(),
            byproduct.data(), expected_tau.data(), expected_q.data(), expected_v.data());

        simd::Workspace<T, Width> workspace(
            model, batch, simd::ExternalThreadTeam { &run_team, threads });
        expect(workspace.uses_external_team(), "uses the team");
        const int calls = team_calls.load();
        simd::aba(
            model, workspace, state.q.data(), state.v.data(), state.tau.data(), actual.data());
        simd::aba_vjp(model, workspace, state.q.data(), state.v.data(), state.tau.data(),
            a_bar.data(), byproduct.data(), actual_tau.data(), actual_q.data(), actual_v.data());
        expect(expected == actual, "team ABA");
        expect(expected_tau == actual_tau, "team VJP tau");
        expect(expected_q == actual_q, "team VJP q");
        expect(expected_v == actual_v, "team VJP v");
        if (workspace.thread_count() > 1) {
            expect(team_calls.load() > calls, "the jobs ran on the team");
            expect(team_threads_requested.load() == threads, "the whole team is asked for");
        }
    }

    // A team bigger than the jobs need: its extra threads have no scratch and take no job.
    // A Batch on an external team gives a serial Batch's accelerations.
    template <class T> void test_batch_on_a_team()
    {
        namespace simd = articulus::simd;
        constexpr int width = simd::native_width_v<T>;
        const articulus::Model<T> model = models::branching_tree<T>();
        const int batch = width * 5 + 1;
        const State<T> state(model, batch);
        const auto accelerations = [&](simd::Batch<T, width>& target) {
            std::copy(state.q.begin(), state.q.end(), target.q_data());
            std::copy(state.v.begin(), state.v.end(), target.v_data());
            std::copy(state.tau.begin(), state.tau.end(), target.tau_data());
            target.invalidate_state();
            simd::aba(model, target);
            return std::vector<T>(target.a_data(), target.a_data() + model.nv() * batch);
        };
        simd::Batch<T, width> serial(model, batch, 1);
        simd::Batch<T, width> teamed(model, batch, simd::ExternalThreadTeam { &run_team, 3 });
        const int calls = team_calls.load();
        expect(accelerations(teamed) == accelerations(serial), "a Batch on a team");
        expect(team_calls.load() > calls, "a Batch on a team runs on it");
    }

    template <class T> void test_workers_stay_in_range()
    {
        const articulus::Model<T> model = models::branching_tree<T>();
        constexpr int width = articulus::simd::native_width_v<T>;
        articulus::simd::Workspace<T, width> workspace(
            model, width * 2, articulus::simd::ExternalThreadTeam { &run_team, 8 });
        expect(workspace.thread_count() == 2, "capped by the packs");
        std::atomic<int> jobs { 0 };
        std::atomic<int> worst_worker { 0 };
        workspace.parallel_for(100, [&](int, int worker) {
            jobs.fetch_add(1);
            int seen = worst_worker.load();
            while (worker > seen && !worst_worker.compare_exchange_weak(seen, worker)) {
            }
        });
        expect(jobs.load() == 100, "every job ran once");
        expect(worst_worker.load() < 2, "workers stay within the scratch");
    }

    template <class T> void test_exception_reaches_the_caller()
    {
        const articulus::Model<T> model = models::branching_tree<T>();
        constexpr int width = articulus::simd::native_width_v<T>;
        articulus::simd::Workspace<T, width> workspace(
            model, width * 4, articulus::simd::ExternalThreadTeam { &run_team, 4 });
        expect_throws_as<std::runtime_error>(
            [&] {
                workspace.parallel_for(
                    16, [](int job) { job == 3 ? throw std::runtime_error("job") : void(); });
            },
            "a job's exception");
    }

#if defined(__unix__) || defined(__APPLE__)
    // Runs `child` in a forked child, which a 20 s alarm stops if it hangs, and returns whether
    // it exited with true.
    template <class Child> bool forked(Child&& child)
    {
        const pid_t pid = ::fork();
        if (pid == 0) {
            ::alarm(20);
            bool passed = false;
            try {
                passed = child();
            } catch (...) {
            }
            ::_exit(passed ? 0 : 1);
        }
        int status = 0;
        return pid > 0 && ::waitpid(pid, &status, 0) == pid && WIFEXITED(status)
            && WEXITSTATUS(status) == 0;
    }

    // A pool whose workers ran in the parent: a forked child uses it (with workers of its own)
    // and destroys it, used or not, without waiting for the parent's workers.
    template <class T> void test_pool_survives_fork()
    {
        namespace simd = articulus::simd;
        constexpr int width = simd::native_width_v<T>;
        const articulus::Model<T> model = models::branching_tree<T>();
        const int batch = width * 8;
        const State<T> state(model, batch);
        const std::size_t size = static_cast<std::size_t>(model.nv() * batch);
        std::vector<T> expected(size);
        auto workspace = std::make_unique<simd::Workspace<T, width>>(model, batch, 4);
        simd::aba(
            model, *workspace, state.q.data(), state.v.data(), state.tau.data(), expected.data());

        expect(forked([&] {
            std::vector<T> actual(size);
            for (int call = 0; call < 3; ++call) {
                simd::aba(model, *workspace, state.q.data(), state.v.data(), state.tau.data(),
                    actual.data());
            }
            workspace.reset();
            return actual == expected;
        }),
            "a forked child runs and destroys the parent's pool");
        expect(forked([&] {
            workspace.reset();
            return true;
        }),
            "a forked child destroys the parent's pool unused");

        std::vector<T> after(size);
        simd::aba(
            model, *workspace, state.q.data(), state.v.data(), state.tau.data(), after.data());
        expect(after == expected, "the parent's pool still works");
    }
#endif

#if defined(__linux__)
    int process_threads()
    {
        int count = 0;
        for (const auto& entry : std::filesystem::directory_iterator("/proc/self/task")) {
            static_cast<void>(entry);
            ++count;
        }
        return count;
    }

    // A mimic model's tree workspace runs on its parent's pool: one pool of workers, not two.
    template <class T> void test_mimic_workspace_starts_one_pool()
    {
        constexpr int width = articulus::simd::native_width_v<T>;
        const articulus::Model<T> model = simd_mimic::make_model<T>();
        // Run in a fresh child process so /proc/self/task cannot observe still-reaping worker
        // entries from earlier tests after pthread_join returns.
        expect(forked([&] {
            const int before = process_threads();
            articulus::simd::Workspace<T, width> workspace(model, width * 8, 4);
            return before == 1 && process_threads() - before == workspace.thread_count() - 1;
        }),
            "a mimic workspace starts one pool's workers");
    }

    // The automatic thread count counts only the cores the process may run on.
    void test_core_count_follows_the_affinity()
    {
        cpu_set_t allowed;
        CPU_ZERO(&allowed);
        expect(sched_getaffinity(0, sizeof(allowed), &allowed) == 0, "sched_getaffinity");
        int first = 0;
        while (!CPU_ISSET(first, &allowed)) {
            ++first;
        }
        expect(forked([first] {
            cpu_set_t one;
            CPU_ZERO(&one);
            CPU_SET(first, &one);
            return sched_setaffinity(0, sizeof(one), &one) == 0
                && articulus::simd::detail::count_physical_cores() == 1;
        }),
            "one allowed CPU is one core");
    }
#endif

    template <class T> void test_invalid_team()
    {
        const articulus::Model<T> model = models::branching_tree<T>();
        constexpr int width = articulus::simd::native_width_v<T>;
        using Workspace = articulus::simd::Workspace<T, width>;
        expect_throws_as<std::invalid_argument>(
            [&] { Workspace(model, 4, articulus::simd::ExternalThreadTeam { nullptr, 2 }); },
            "no function");
        expect_throws_as<std::invalid_argument>(
            [&] { Workspace(model, 4, articulus::simd::ExternalThreadTeam { &run_team, 0 }); },
            "no threads");
    }

    template <class T> void test_pool_static_and_dynamic()
    {
        const articulus::Model<T> model = models::branching_tree<T>();
        constexpr int width = articulus::simd::native_width_v<T>;
        articulus::simd::Workspace<T, width> workspace(model, width * 8, 4);
        expect(workspace.thread_count() == 4, "four pool workers");
        for (const int count : { 0, 1, 2, 3, 4, 5, 17, 64 }) {
            std::vector<int> seen(static_cast<std::size_t>(count), 0);
            workspace.parallel_for(count, [&](int job, int worker) {
                expect(worker >= 0 && worker < 4, "static worker in range");
                seen[static_cast<std::size_t>(job)] += 1;
            });
            for (int job = 0; job < count; ++job) {
                expect(seen[static_cast<std::size_t>(job)] == 1, "static job ran once");
            }
            std::fill(seen.begin(), seen.end(), 0);
            workspace.parallel_for_dynamic(count, [&](int job, int worker) {
                expect(worker >= 0 && worker < 4, "dynamic worker in range");
                seen[static_cast<std::size_t>(job)] += 1;
            });
            for (int job = 0; job < count; ++job) {
                expect(seen[static_cast<std::size_t>(job)] == 1, "dynamic job ran once");
            }
        }
        expect_throws_as<std::runtime_error>(
            [&] {
                workspace.parallel_for(
                    16, [](int job) { job == 7 ? throw std::runtime_error("static") : void(); });
            },
            "static job exception");
        expect_throws_as<std::runtime_error>(
            [&] {
                workspace.parallel_for_dynamic(
                    16, [](int job) { job == 7 ? throw std::runtime_error("dynamic") : void(); });
            },
            "dynamic job exception");
    }

    TestCases cases()
    {
        constexpr int float_width = articulus::simd::native_width_v<float>;
        constexpr int double_width = articulus::simd::native_width_v<double>;
        return {
            { "results<float>",
                [] { test_results<float, float_width>(models::branching_tree<float>(), 37, 4); } },
            { "results<double>",
                [] {
                    test_results<double, double_width>(models::branching_tree<double>(), 37, 4);
                } },
            { "results_small_batch<double>",
                [] {
                    test_results<double, double_width>(
                        models::branching_tree<double>(), double_width * 2, 8);
                } },
            { "results_mimic<double>",
                [] {
                    test_results<double, double_width>(simd_mimic::make_model<double>(), 37, 4);
                } },
            { "workers_stay_in_range<double>", [] { test_workers_stay_in_range<double>(); } },
            { "exception_reaches_the_caller<double>",
                [] { test_exception_reaches_the_caller<double>(); } },
            { "invalid_team<double>", [] { test_invalid_team<double>(); } },
            { "pool_static_and_dynamic<double>", [] { test_pool_static_and_dynamic<double>(); } },
            { "batch_on_a_team<double>", [] { test_batch_on_a_team<double>(); } },
#if defined(__unix__) || defined(__APPLE__)
            { "pool_survives_fork<double>", [] { test_pool_survives_fork<double>(); } },
#endif
#if defined(__linux__)
            { "mimic_workspace_starts_one_pool<double>",
                [] { test_mimic_workspace_starts_one_pool<double>(); } },
            { "core_count_follows_the_affinity", [] { test_core_count_follows_the_affinity(); } },
#endif
        };
    }

} // namespace articulus_test::simd_thread_team
