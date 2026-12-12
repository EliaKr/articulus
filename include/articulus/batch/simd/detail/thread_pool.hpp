#pragma once

// clang-format off
/**
 * @file thread_pool.hpp
 * @brief Reusable worker thread pool and external thread team descriptor for CPU SIMD batches.
 */
// clang-format on

#include <articulus/batch/simd/detail/cpu_topology.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

#if defined(__unix__) || defined(__APPLE__)
#include <pthread.h>
#endif

namespace articulus::simd {

    // clang-format off
    /**
     * @brief A team of threads owned by someone else, for a workspace to run its jobs on instead of
     * starting its own, for example the OpenMP threads of a framework in the same process.
     *
     * `parallel` has the signature of OpenMP's `GOMP_parallel`: it runs `job(data)` once on each
     * of up to `threads` threads, including the calling one, and returns when all have finished.
     * It is always called with `flags == 0`.
     */
    // clang-format on
    struct ExternalThreadTeam {
        using Parallel = void (*)(void (*job)(void*), void* data, unsigned threads, unsigned flags);

        Parallel parallel{nullptr};
        int threads{0};
    };

} // namespace articulus::simd

namespace articulus::simd::detail {

    // Waits on a busy loop, at least one cycle and as cheaply for the sibling hyperthread as the
    // CPU allows.
    inline void spin_pause()
    {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        _mm_pause();
#elif defined(__aarch64__) || defined(__arm__)
        __asm__ __volatile__("yield");
#endif
    }

    // Spins on `ready` for at most `spin_time`, then returns whether it became true.
    template <class Ready>
    bool spin_until(Ready&& ready, std::chrono::nanoseconds spin_time)
    {
        if (spin_time <= std::chrono::nanoseconds::zero()) {
            return ready();
        }
        const auto deadline = std::chrono::steady_clock::now() + spin_time;
        for (;;) {
            for (int i = 0; i < 64; ++i) {
                if (ready()) {
                    return true;
                }
                spin_pause();
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                return ready();
            }
        }
    }

    // How many times this process was forked, counted in the child: workers started under another
    // count belong to a parent process, and their threads do not exist in this one.
    inline std::atomic<unsigned>& fork_count_storage()
    {
        static std::atomic<unsigned> count{0};
        return count;
    }

    inline unsigned fork_count()
    {
#if defined(__unix__) || defined(__APPLE__)
        static const bool registered = [] {
            return ::pthread_atfork(nullptr, nullptr, [] {
                fork_count_storage().fetch_add(1, std::memory_order_relaxed);
            }) == 0;
        }();
        static_cast<void>(registered);
#endif
        return fork_count_storage().load(std::memory_order_relaxed);
    }

    // A workspace owns one executor because all SIMD algorithms already share
    // the same batch-shaped scratch storage. Jobs are independent packed robot
    // groups; the body recursion remains inside one job.
    //
    // A call is a few microseconds of work at small batches and a Python loop calls one after
    // another, so going through the kernel to start and finish each one would cost as much as
    // the work. After a call the workers spin on the generation counter for `spin_time`, and the
    // caller spins on the remaining-worker count for as long, before either sleeps on its
    // condition variable; the mutex and the notifications are only taken when someone sleeps.
    //
    // fork() copies the pool but not its workers, and a lock a worker held stays held in the
    // child. A pool used in a forked child (multiprocessing, a DataLoader's workers) starts workers
    // of its own at its first parallel call, over fresh synchronization objects.
    class ThreadPool {
    public:
        // ARTICULUS_SPIN_US overrides the default, read once per process (0 never spins).
        static std::chrono::nanoseconds spin_time()
        {
            static const std::chrono::nanoseconds time = [] {
                const char* text = std::getenv("ARTICULUS_SPIN_US");
                const long microseconds = text != nullptr ? std::strtol(text, nullptr, 10) : 20;
                return std::chrono::microseconds(microseconds > 0 ? microseconds : 0);
            }();
            return time;
        }

        explicit ThreadPool(int thread_count, ExternalThreadTeam team = {}) : thread_count_(thread_count), team_(team)
        {
            if (thread_count_ < 1) {
                throw std::invalid_argument("SIMD thread pool needs at least one thread");
            }
            if (team_.parallel != nullptr) {
                if (team_.threads < 1) {
                    throw std::invalid_argument(
                        "SIMD external thread team needs at least one thread");
                }
                return;
            }
            start_workers();
        }

        ~ThreadPool()
        {
            if (fork_count_ == fork_count()) {
                shutdown();
            }
            else {
                forget_parent_workers();
            }
        }

        ThreadPool(const ThreadPool&) = delete;
        ThreadPool& operator=(const ThreadPool&) = delete;

        int thread_count() const { return thread_count_; }

        // The job is referenced, not copied: parallel_for blocks until every
        // worker has finished, so `function` outlives all calls through it and
        // dispatching a job never allocates.
        // `function` is called as function(job) or function(job, worker),
        // where worker in [0, thread_count()) identifies the executing thread
        // (no two concurrent jobs share a worker), so per-thread scratch can
        // be indexed by it.
        template <class Function>
        void parallel_for(int count, Function&& function)
        {
            parallel_for_impl<false>(count, std::forward<Function>(function));
        }

        // Dynamic 1-job work stealing for uneven per-job work (such as iterative constraint
        // solves).
        template <class Function>
        void parallel_for_dynamic(int count, Function&& function)
        {
            parallel_for_impl<true>(count, std::forward<Function>(function));
        }

        bool uses_external_team() const { return team_.parallel != nullptr; }

    private:
        template <bool Dynamic, class Function>
        void parallel_for_impl(int count, Function&& function)
        {
            using Callable = std::remove_reference_t<Function>;
            if (count <= 1 || thread_count_ <= 1) {
                for (int job = 0; job < count; ++job) {
                    call(function, job, 0);
                }
                return;
            }
            if (team_.parallel != nullptr) {
                run_on_team(count, function);
                return;
            }
            if (fork_count_ != fork_count()) {
                restart_after_fork();
            }

#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (running_.exchange(true, std::memory_order_relaxed)) {
                throw std::logic_error("SIMD workspace execution is already in progress");
            }
#endif
            // Every worker joins every call (one with no job left returns at once), so a call
            // starts only once all have left the previous one.
            task_object_ = const_cast<void*>(static_cast<const void*>(std::addressof(function)));
            task_call_ = [](void* object, int job, int worker) {
                call(*static_cast<Callable*>(object), job, worker);
            };
            job_count_ = count;
            if constexpr (Dynamic) {
                static_per_worker_ = 0;
                next_job_.store(0, std::memory_order_relaxed);
            }
            else if (count <= 2 * thread_count_) {
                static_per_worker_ = -1;
            }
            else {
                static_per_worker_ = (count * 3) / (4 * thread_count_);
                next_job_.store(static_per_worker_ * thread_count_, std::memory_order_relaxed);
            }
            cancelled_.store(false, std::memory_order_relaxed);
            failure_ = nullptr;
            remaining_workers_.store(thread_count_ - 1, std::memory_order_relaxed);
            generation_.fetch_add(1, std::memory_order_seq_cst);
            if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
                // A sleeper saw the old generation under the mutex: taking it here means it is
                // now waiting, so the notification reaches it.
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                }
                start_condition_.notify_all();
            }

            run_jobs(0);

            if (!spin_until(
                    [this] { return remaining_workers_.load(std::memory_order_acquire) == 0; },
                    spin_time())) {
                std::unique_lock<std::mutex> lock(mutex_);
                caller_sleeping_.store(true, std::memory_order_seq_cst);
                done_condition_.wait(lock,
                    [this] { return remaining_workers_.load(std::memory_order_seq_cst) == 0; });
                caller_sleeping_.store(false, std::memory_order_relaxed);
            }
            std::exception_ptr failure = failure_;
            task_object_ = nullptr;
            task_call_ = nullptr;
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            running_.store(false, std::memory_order_relaxed);
#endif
            if (failure) {
                std::rethrow_exception(failure);
            }
        }

        void start_workers()
        {
            fork_count_ = fork_count();
            try {
                workers_.reserve(static_cast<std::size_t>(thread_count_ - 1));
                for (int worker = 1; worker < thread_count_; ++worker) {
                    workers_.emplace_back([this, worker] { worker_loop(worker); });
                }
            }
            catch (...) {
                shutdown();
                throw;
            }
        }

        void restart_after_fork()
        {
            forget_parent_workers();
            start_workers();
        }

        // In a forked child the parent's workers do not exist: their threads cannot be joined or
        // destroyed (they are joinable), and the mutex or a condition variable may be held. The
        // storage is reused without running those destructors, which nothing depends on.
        void forget_parent_workers()
        {
            new (&workers_) std::vector<std::thread>();
            new (&mutex_) std::mutex();
            new (&start_condition_) std::condition_variable();
            new (&done_condition_) std::condition_variable();
            task_object_ = nullptr;
            task_call_ = nullptr;
            job_count_ = 0;
            static_per_worker_ = 0;
            failure_ = nullptr;
            generation_.store(0, std::memory_order_relaxed);
            next_job_.store(0, std::memory_order_relaxed);
            cancelled_.store(false, std::memory_order_relaxed);
            remaining_workers_.store(0, std::memory_order_relaxed);
            sleeping_workers_.store(0, std::memory_order_relaxed);
            caller_sleeping_.store(false, std::memory_order_relaxed);
            stopping_.store(false, std::memory_order_relaxed);
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            running_.store(false, std::memory_order_relaxed);
#endif
        }

        // The whole team is asked for even when fewer threads have work: OpenMP destroys the
        // threads of a team that shrinks, and the framework's next parallel region would have to
        // start them again. Threads beyond thread_count_ have no scratch, so they return at once.
        template <class Callable>
        void run_on_team(int count, Callable& function)
        {
            struct Shared {
                Callable* function;
                int job_count;
                int worker_limit;
                alignas(64) std::atomic<int> next_job{0};
                alignas(64) std::atomic<int> next_worker{0};
                alignas(64) std::atomic<bool> cancelled{false};
                alignas(64) std::mutex mutex{};
                std::exception_ptr failure{};
            } shared{std::addressof(function), count, thread_count_};

            team_.parallel(
                [](void* data) {
                    Shared& state = *static_cast<Shared*>(data);
                    const int worker = state.next_worker.fetch_add(1, std::memory_order_relaxed);
                    if (worker >= state.worker_limit) {
                        return;
                    }
                    // An exception must not leave the team's thread.
                    while (!state.cancelled.load(std::memory_order_relaxed)) {
                        const int job = state.next_job.fetch_add(1, std::memory_order_relaxed);
                        if (job >= state.job_count) {
                            return;
                        }
                        try {
                            call(*state.function, job, worker);
                        }
                        catch (...) {
                            std::lock_guard<std::mutex> lock(state.mutex);
                            if (!state.failure) {
                                state.failure = std::current_exception();
                            }
                            state.cancelled.store(true, std::memory_order_relaxed);
                        }
                    }
                },
                &shared, static_cast<unsigned>(team_.threads), 0);
            if (shared.failure) {
                std::rethrow_exception(shared.failure);
            }
        }

        template <class Callable>
        static void call(Callable& function, int job, int worker)
        {
            if constexpr (std::is_invocable_v<Callable&, int, int>) {
                function(job, worker);
            }
            else {
                (void)worker;
                function(job);
            }
        }

        void worker_loop(int worker)
        {
            std::uint64_t observed_generation = 0;
            const auto started = [this, &observed_generation] {
                return stopping_.load(std::memory_order_acquire)
                    || generation_.load(std::memory_order_acquire) != observed_generation;
            };
            for (;;) {
                if (!spin_until(started, spin_time())) {
                    std::unique_lock<std::mutex> lock(mutex_);
                    sleeping_workers_.fetch_add(1, std::memory_order_seq_cst);
                    start_condition_.wait(lock, [this, &observed_generation] {
                        return stopping_.load(std::memory_order_seq_cst)
                            || generation_.load(std::memory_order_seq_cst) != observed_generation;
                    });
                    sleeping_workers_.fetch_sub(1, std::memory_order_relaxed);
                }
                if (stopping_.load(std::memory_order_acquire)) {
                    return;
                }
                observed_generation = generation_.load(std::memory_order_acquire);

                run_jobs(worker);
                if (remaining_workers_.fetch_sub(1, std::memory_order_seq_cst) == 1
                    && caller_sleeping_.load(std::memory_order_seq_cst)) {
                    {
                        std::lock_guard<std::mutex> lock(mutex_);
                    }
                    done_condition_.notify_one();
                }
            }
        }

        void run_jobs(int worker)
        {
            const auto run_one = [&](int job) {
                try {
                    task_call_(task_object_, job, worker);
                    return true;
                }
                catch (...) {
                    std::lock_guard<std::mutex> lock(mutex_);
                    if (!failure_) {
                        failure_ = std::current_exception();
                    }
                    cancelled_.store(true, std::memory_order_relaxed);
                    return false;
                }
            };

            if (static_per_worker_ < 0) {
                const int threads = thread_count_;
                const int base = job_count_ / threads;
                const int remainder = job_count_ % threads;
                const int begin = worker * base + (worker < remainder ? worker : remainder);
                const int end = begin + base + (worker < remainder ? 1 : 0);
                for (int job = begin; job < end; ++job) {
                    if (cancelled_.load(std::memory_order_relaxed) || !run_one(job)) {
                        return;
                    }
                }
                return;
            }

            if (static_per_worker_ > 0) {
                const int begin = worker * static_per_worker_;
                const int end = begin + static_per_worker_;
                for (int job = begin; job < end; ++job) {
                    if (cancelled_.load(std::memory_order_relaxed) || !run_one(job)) {
                        return;
                    }
                }
            }

            for (;;) {
                if (cancelled_.load(std::memory_order_relaxed)) {
                    break;
                }
                const int job = next_job_.fetch_add(1, std::memory_order_relaxed);
                if (job >= job_count_) {
                    break;
                }
                if (!run_one(job)) {
                    break;
                }
            }
        }

        void shutdown()
        {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                stopping_.store(true, std::memory_order_seq_cst);
            }
            start_condition_.notify_all();
            for (std::thread& worker : workers_) {
                if (worker.joinable()) {
                    worker.join();
                }
            }
        }

        int thread_count_{1};
        ExternalThreadTeam team_;
        std::vector<std::thread> workers_;
        // fork_count() when the workers started.
        unsigned fork_count_{0};
        std::mutex mutex_;
        std::condition_variable start_condition_;
        std::condition_variable done_condition_;
        std::exception_ptr failure_;
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        std::atomic<bool> running_{false};
#endif
        // Read-mostly dispatch line: written by the caller before generation_ moves and read by
        // every worker after it sees generation_ move, kept off the contended atomic lines below.
        alignas(64) std::atomic<std::uint64_t> generation_{0};
        std::atomic<bool> stopping_{false};
        std::atomic<bool> cancelled_{false};
        // < 0: pure static partition; 0: pure dynamic stealing; > 0: static prefix + dynamic tail.
        int static_per_worker_{0};
        int job_count_{};
        void* task_object_{nullptr};
        void (*task_call_)(void*, int, int){nullptr};
        // Contended dynamic-stealing counter, on its own cache line.
        alignas(64) std::atomic<int> next_job_{0};
        // Completion counter spun on by the caller and decremented by each worker as it finishes.
        alignas(64) std::atomic<int> remaining_workers_{0};
        // Sleep indicators, written only on the slow sleep/wake path.
        alignas(64) std::atomic<int> sleeping_workers_{0};
        std::atomic<bool> caller_sleeping_{false};
    };

} // namespace articulus::simd::detail
