#include <articulus/algorithm/simd/aba.hpp>
#include <articulus/algorithm/simd/aba_vjp.hpp>
#include <articulus/simd.hpp>

#include <atomic>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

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
        };
    }

} // namespace articulus_test::simd_thread_team
