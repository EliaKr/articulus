#pragma once

// Result rows. Every family reports through report(), which knows the current section
// (model, pose, precision, simulation scenario) and writes either aligned text or CSV
// (`--output csv`, read by scripts/benchmarks/make_tables.py).
//
// A row's time is the median of `--samples` samples (see time_samples): each sample times as many
// calls as fill about `--sample-ms`, after `--warmup-ms` of untimed calls. Many calls per sample
// average out per-call noise (timer, interrupts); the samples guard against a disturbed one. What
// one process cannot average out is its own placement in memory (code alignment, cache sets),
// which differs between processes: scripts/benchmarks/run_benchmarks.sh runs several.
//
// The checksum of a row is computed once after timing, from the outputs the last timed
// call left behind, as the sum of (x + x^2) over every entry of robot 0's output (see
// checksum_entries). Rows of one algorithm on different backends therefore report the
// same checksum (to rounding) when they compute the same quantity; make_tables.py checks
// that. A row whose output is not comparable across backends reports no checksum.

#include "options.hpp"

#include <articulus/batch/simd/detail/cpu_topology.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace articulus::benchmarks
{

    inline constexpr double no_checksum = std::numeric_limits<double>::quiet_NaN();

    struct Section
    {
        std::string model; // a ModelSpec name
        std::string label; // human-readable model description for the text header
        std::string pose;
        std::string precision; // double or float
        std::string scenario; // simulation scenario, empty otherwise
        std::string details; // extra text-header line(s)
        bool mimic { false }; // the model enforces URDF mimic joints
        bool pinocchio { true }; // Pinocchio can load the model
    };

    class Report
    {
    public:
        void configure(const Options& options)
        {
            format_ = options.output;
            filter_ = options.filter;
            rows_ = options.rows;
            backends_ = options.backends;
            dump_samples_ = options.dump_samples;
            threads_ = options.threads == 0 ? articulus::simd::detail::physical_core_count()
                                            : options.threads;
            if (format_ == OutputFormat::Csv) {
                std::cout << "family,model,pose,precision,scenario,backend,robots,algorithm,mode,"
                             "ns_per_batch,ns_per_robot,checksum"
                          << (dump_samples_ ? ",samples\n" : "\n");
            }
        }

        void set_family(std::string_view family) { family_ = family; }

        // Host worker threads (--threads, 0 resolved to the hardware concurrency).
        int threads() const { return threads_; }
        void set_precision(std::string_view precision) { precision_ = precision; }

        void begin_section(Section section)
        {
            section_ = std::move(section);
            if (section_.precision.empty()) {
                section_.precision = precision_;
            }
            header_printed_ = false;
        }

        // Whether --filter and --rows select `algorithm`; families skip unselected rows untimed.
        bool wants(std::string_view algorithm) const
        {
            return (filter_.empty() || algorithm.find(filter_) != std::string_view::npos)
                && (rows_.empty()
                    || std::find(rows_.begin(), rows_.end(), algorithm) != rows_.end());
        }

        // Whether `backend` ("CPU", "SIMD", "Pinocchio...", "CUDA-...", or the batched loops
        // "CPU-loop" and "Pinocchio-loop") runs: --backends selects the host ones. With several
        // --threads only the batched rows run: SIMD and the loops, which need several threads.
        bool wants_backend(std::string_view backend) const
        {
            if (backend.rfind("CUDA", 0) == 0) {
                return true;
            }
            const bool loop = backend == "CPU-loop" || backend == "Pinocchio-loop";
            const std::string_view name = backend.rfind("CPU", 0) == 0 ? "cpu"
                : backend.rfind("SIMD", 0) == 0                        ? "simd"
                                                                       : "pinocchio";
            if (loop ? threads_ == 1 : (threads_ != 1 || batched_only_) && name != "simd") {
                return false;
            }
            return backends_.empty()
                || std::find(backends_.begin(), backends_.end(), name) != backends_.end();
        }

        // Whether Pinocchio can load the current model.
        bool pinocchio_loads_model() const { return section_.pinocchio; }

        // Whether Pinocchio runs `algorithm` on the current model. With mimic joints only RNEA,
        // CRBA, the centroidal momentum (CMM) and the centroidal map (AG): its other algorithms
        // do not support them (they assert in debug builds and compute wrong values otherwise).
        bool pinocchio_accepts(std::string_view algorithm) const
        {
            if (!pinocchio_loads_model()) {
                return false;
            }
            return !section_.mimic || algorithm == "RNEA" || algorithm == "CRBA"
                || algorithm == "CMM" || algorithm == "AG";
        }

        // Whether only the batched backends (SIMD, CUDA) run: the runner sets it for every
        // `--robots` count after the first.
        void set_batched_only(bool batched_only) { batched_only_ = batched_only; }

        // The samples of the next row (time_samples records them), for --dump-samples.
        void record_samples(std::vector<double> samples) { samples_ = std::move(samples); }

        void row(std::string_view backend, int robots, std::string_view mode,
            std::string_view algorithm, double ns_per_batch, double checksum)
        {
            const std::string threads = std::to_string(threads_) + "T";
            const std::string label = backend == "SIMD" && threads_ != 1 ? "SIMD-" + threads
                : backend == "CPU-loop"                                  ? "CPU-" + threads
                : backend == "Pinocchio-loop"                            ? "Pinocchio-" + threads
                                                                         : std::string(backend);
            const std::vector<double> samples = std::exchange(samples_, { });
            if (format_ == OutputFormat::Csv) {
                std::cout << family_ << ',' << section_.model << ',' << section_.pose << ','
                          << section_.precision << ',' << section_.scenario << ',' << label << ','
                          << robots << ',' << algorithm << ',' << mode << ','
                          << std::setprecision(10) << ns_per_batch << ',' << ns_per_batch / robots
                          << ',';
                if (!std::isnan(checksum)) {
                    std::cout << std::setprecision(17) << checksum;
                }
                if (dump_samples_) {
                    std::cout << ',';
                    for (std::size_t index = 0; index < samples.size(); ++index) {
                        std::cout << (index == 0 ? "" : ";") << std::setprecision(10)
                                  << samples[index];
                    }
                }
                std::cout << '\n';
                return;
            }
            print_header();
            std::cout << std::left << std::setw(13) << label << std::right << std::setw(6) << robots
                      << "  " << std::left << std::setw(26) << algorithm << std::setw(11) << mode
                      << std::right << std::fixed << std::setprecision(2) << std::setw(14)
                      << ns_per_batch << " ns/batch " << std::setw(12) << ns_per_batch / robots
                      << " ns/robot";
            if (!std::isnan(checksum)) {
                std::cout << "  checksum=" << std::defaultfloat << std::setprecision(10)
                          << checksum;
            }
            std::cout << std::defaultfloat << '\n';
        }

        // A free-form line (speed-ups, skipped rows); text output only.
        void note(std::string_view text)
        {
            if (format_ == OutputFormat::Text) {
                print_header();
                std::cout << "  " << text << '\n';
            }
        }

    private:
        void print_header()
        {
            if (header_printed_) {
                return;
            }
            header_printed_ = true;
            std::cout << '\n'
                      << '[' << family_ << "] " << section_.label << " [pose=" << section_.pose;
            if (!section_.scenario.empty()) {
                std::cout << ", scenario=" << section_.scenario;
            }
            std::cout << "] " << section_.precision << '\n';
            if (!section_.details.empty()) {
                std::cout << section_.details << '\n';
            }
        }

        OutputFormat format_ { OutputFormat::Text };
        std::string filter_;
        std::vector<std::string> rows_;
        std::vector<std::string> backends_;
        bool dump_samples_ { false };
        int threads_ { 1 };
        bool batched_only_ { false };
        std::vector<double> samples_;
        std::string family_;
        std::string precision_ { "double" };
        Section section_;
        bool header_printed_ { false };
    };

    inline Report& report()
    {
        static Report instance;
        return instance;
    }

    // Keeps the compiler from discarding a timed call whose result is otherwise unused.
    inline volatile double benchmark_sink = 0.0;

    // The memory barrier after each call keeps the compiler from hoisting a call with
    // loop-invariant inputs out of the timing loop (e.g. a void lambda that only stores
    // into a captured variable): every call's stores must happen, and its inputs are
    // reloaded on the next call.
    template <class Function> void call_and_sink(Function& function)
    {
        if constexpr (std::is_void_v<decltype(function())>) {
            function();
        } else {
            benchmark_sink = benchmark_sink + static_cast<double>(function());
        }
#if defined(_MSC_VER) && !defined(__clang__)
        _ReadWriteBarrier();
#else
        asm volatile("" ::: "memory");
#endif
    }

    // The median time of one call, in nanoseconds. `seconds(calls)` runs `calls` calls and returns
    // the seconds they took (by whatever clock suits the backend). Untimed warmup calls run for
    // `--warmup-ms`, in doubling rounds whose last one gives the time per call; that sets how many
    // calls fill a sample of `--sample-ms` (at least one). Then `--samples` samples run, and the
    // median of their per-call times is returned (every sample is recorded for --dump-samples).
    template <class Seconds> double time_samples(const Options& options, Seconds&& seconds)
    {
        const double warmup = options.warmup_ms * 1e-3;
        long long calls = 1;
        double elapsed = 0.0;
        double per_call = 0.0;
        do {
            const double round = seconds(calls);
            elapsed += round;
            per_call = round / static_cast<double>(calls);
            if (elapsed < warmup) {
                calls *= 2;
            }
        } while (elapsed < warmup);
        calls = per_call > 0.0
            ? std::max(1LL, static_cast<long long>(options.sample_ms * 1e-3 / per_call + 0.5))
            : 1;
        std::vector<double> samples;
        for (int sample = 0; sample < options.samples; ++sample) {
            samples.push_back(seconds(calls) * 1e9 / static_cast<double>(calls));
        }
        std::vector<double> sorted = samples;
        std::sort(sorted.begin(), sorted.end());
        const std::size_t middle = sorted.size() / 2;
        const double median
            = sorted.size() % 2 == 1 ? sorted[middle] : 0.5 * (sorted[middle - 1] + sorted[middle]);
        report().record_samples(std::move(samples));
        return median;
    }

    // Nanoseconds per call of `function` on the host clock (see time_samples).
    template <class Function> double time_host(const Options& options, Function&& function)
    {
        return time_samples(options, [&](long long calls) {
            const auto start = std::chrono::steady_clock::now();
            for (long long call = 0; call < calls; ++call) {
                call_and_sink(function);
            }
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        });
    }

    // time_host with an untimed `prepare()` before every call (e.g. resetting an in-out
    // argument): the clock is read around each call alone.
    template <class Prepare, class Function>
    double time_host_prepared(const Options& options, Prepare&& prepare, Function&& function)
    {
        return time_samples(options, [&](long long calls) {
            std::chrono::steady_clock::duration total { };
            for (long long call = 0; call < calls; ++call) {
                prepare();
                const auto start = std::chrono::steady_clock::now();
                call_and_sink(function);
                total += std::chrono::steady_clock::now() - start;
            }
            return std::chrono::duration<double>(total).count();
        });
    }

    // Times `compute` on the host and reports one row whose checksum is `checksum()`, read
    // after timing. Rows the --filter does not select are skipped untimed.
    // Returns the time per call, or NaN for a skipped row.
    template <class Compute, class Checksum>
    double host_row(const Options& options, std::string_view backend, int robots,
        std::string_view mode, std::string_view algorithm, Compute&& compute, Checksum&& checksum)
    {
        if (!report().wants(algorithm) || !report().wants_backend(backend)
            || (backend.rfind("Pinocchio", 0) == 0 && !report().pinocchio_accepts(algorithm))) {
            return no_checksum;
        }
        const double ns = time_host(options, compute);
        report().row(backend, robots, mode, algorithm, ns, checksum());
        return ns;
    }

    // host_row with an untimed `prepare()` before every call (see time_host_prepared).
    template <class Prepare, class Compute, class Checksum>
    double host_row_prepared(const Options& options, std::string_view backend, int robots,
        std::string_view mode, std::string_view algorithm, Prepare&& prepare, Compute&& compute,
        Checksum&& checksum)
    {
        if (!report().wants(algorithm) || !report().wants_backend(backend)) {
            return no_checksum;
        }
        const double ns = time_host_prepared(options, prepare, compute);
        report().row(backend, robots, mode, algorithm, ns, checksum());
        return ns;
    }

    inline double checksum_value(double x) { return x + x * x; }

    // Sum of (x + x^2) over the first `count` entries: robot 0's whole output of a robot-major
    // batch array. A plain sum over entries, so it does not depend on how a library orders DoFs
    // or spatial components.
    template <class T> double checksum_entries(const T* values, std::size_t count)
    {
        double sum = 0.0;
        for (std::size_t index = 0; index < count; ++index) {
            sum += checksum_value(static_cast<double>(values[index]));
        }
        return sum;
    }

    template <class Container> double checksum_all(const Container& values)
    {
        return checksum_entries(values.data(), values.size());
    }

} // namespace articulus::benchmarks
