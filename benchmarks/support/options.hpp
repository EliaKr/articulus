#pragma once

// Command-line options shared by the host (articulus_benchmarks) and CUDA
// (articulus_cuda_benchmarks) executables. One parser, so the two accept the
// same spellings; options that only make sense for one of them are rejected
// by the other instead of being silently ignored.

#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace articulus::benchmarks
{

    enum class Executable
    {
        Host,
        Cuda,
    };

    enum class Precision
    {
        Double,
        Float,
        Both,
    };

    enum class OutputFormat
    {
        Text,
        Csv,
    };

    struct Options
    {
        // The batch size of the current run; `--robots` takes a list, which the runner runs in
        // turn (the single-robot CPU and Pinocchio rows only with the first).
        int robots { 32 };
        std::vector<int> robot_counts;
        // Timing (see time_samples in report.hpp): `warmup_ms` of untimed calls, then `samples`
        // samples of about `sample_ms` each; a row reports the median sample.
        int samples { 5 };
        double sample_ms { 2.0 };
        double warmup_ms { 10.0 };
        // Add every sample to the CSV row (column `samples`), for studying the timing noise.
        bool dump_samples { false };
        // Models to run (empty = all), in model_specs order.
        std::vector<std::string> models;
        std::string pose { "nominal" };
        bool merge_fixed_joints { true };
        // Run the inertias and gravity through the per-robot read path, with the model's own
        // values so that every checksum stays the same (see apply_parameter_mode).
        bool per_robot_parameters { false };
        // Armature, damping and friction on the scalar joints (see with_benchmark_joint_dynamics).
        // Pinocchio's algorithms do not apply them, so its rows are skipped in this mode.
        bool joint_dynamics { false };
        // Host worker threads (0 = hardware concurrency). With N != 1, runs the multi-threaded
        // host rows enabled by --backends: SIMD-<N>T, CPU-<N>T, and Pinocchio-<N>T.
        int threads { 1 };
        // Host backends to run (empty = all): cpu (one robot, scalar), simd, pinocchio.
        std::vector<std::string> backends;
        // CUDA threads per block (0 = the automatic batch-aware choice).
        int threads_per_block { 0 };
        Precision precision { Precision::Double };
        std::string simulation_scenario { "all" };
        int simulation_steps { 100 };
        // Families to run (empty = all), a substring filter on the algorithm name and the exact
        // algorithm names to run (empty = all).
        std::vector<std::string> families;
        std::string filter;
        std::vector<std::string> rows;
        OutputFormat output { OutputFormat::Text };
        bool list { false };
    };

    // The seed of the "random" pose (see state.hpp). Global, because the state generator is
    // called from every family.
    struct StateMode
    {
        unsigned long long seed { 1 };
    };

    inline StateMode& state_mode()
    {
        static StateMode mode;
        return mode;
    }

    namespace detail
    {
        inline int parse_int(const char* value, const char* name, int minimum)
        {
            char* end = nullptr;
            const long result = std::strtol(value, &end, 10);
            if (end == value || *end != '\0' || result < minimum) {
                throw std::invalid_argument(
                    std::string(name) + " must be an integer >= " + std::to_string(minimum));
            }
            return static_cast<int>(result);
        }

        inline double parse_double(const char* value, const char* name, double minimum)
        {
            char* end = nullptr;
            const double result = std::strtod(value, &end);
            if (end == value || *end != '\0' || !(result >= minimum)) {
                throw std::invalid_argument(
                    std::string(name) + " must be a number >= " + std::to_string(minimum));
            }
            return result;
        }

        inline bool parse_switch(const char* value, const char* name)
        {
            const std::string_view text(value);
            if (text == "on" || text == "true" || text == "1") {
                return true;
            }
            if (text == "off" || text == "false" || text == "0") {
                return false;
            }
            throw std::invalid_argument(std::string(name) + " must be on or off");
        }

        inline void require_one_of(std::string_view value,
            std::initializer_list<std::string_view> allowed, const char* name)
        {
            for (const std::string_view candidate : allowed) {
                if (value == candidate) {
                    return;
                }
            }
            std::string message = std::string(name) + " must be one of:";
            for (const std::string_view candidate : allowed) {
                message += " " + std::string(candidate);
            }
            throw std::invalid_argument(message);
        }

        inline std::vector<std::string> split_list(std::string_view text)
        {
            std::vector<std::string> items;
            std::size_t start = 0;
            while (start <= text.size()) {
                const std::size_t comma = text.find(',', start);
                const std::size_t end = comma == std::string_view::npos ? text.size() : comma;
                if (end > start) {
                    items.emplace_back(text.substr(start, end - start));
                }
                if (comma == std::string_view::npos) {
                    break;
                }
                start = comma + 1;
            }
            return items;
        }
    } // namespace detail

    inline void print_usage(Executable executable)
    {
        std::cout
            << "Options:\n"
               "  --list                         list the benchmark families and exit\n"
               "  --family NAME[,NAME...]        run only these families (repeatable; default "
               "all)\n"
               "  --filter TEXT                  run only algorithms whose name contains TEXT\n"
               "  --rows NAME[,NAME...]          run only the algorithms with these exact names\n"
               "  --output text|csv              human-readable rows or CSV for make_tables.py\n"
               "  --model NAME[,NAME...]|all     arm, a1, g1, g1-floating, go2, go2-floating,\n"
               "                                 panda, panda-mimic, talos, talos-floating,\n"
               "                                 talos-mimic (-floating: free-flyer base;\n"
               "                                 -mimic: URDF mimic joints enforced)\n"
               "  --pose nominal|random|all      nominal: neutral (Go2: standing); random: every\n"
               "                                 robot its own random q, v, a, tau (--seed N);\n"
               "                                 also neutral, standing|crouched (Go2 only)\n"
               "  --robots N[,N...]              batch sizes, run in turn (CPU/Pinocchio rows "
               "once)\n"
               "  --samples N --sample-ms X --warmup-ms X   (median of N samples of ~X ms each)\n"
               "  --dump-samples on|off          (every sample in a CSV column `samples`)\n"
               "  --precision double|float|both\n"
               "  --seed N                       (the random pose)\n"
               "  --merge-fixed on|off\n"
               "  --parameters shared|per-robot  (the model's values through the shared or "
               "per-robot read path)\n"
               "  --joint-dynamics on|off        (armature, damping and friction on the scalar "
               "joints; on skips the Pinocchio rows)\n"
               "  --simulation-scenario all|fixed-gravity-comp|fixed-pid-sine|"
               "floating-gravity-comp\n"
               "  --simulation-steps N           (steps per timed rollout)\n";
        if (executable == Executable::Host) {
            std::cout << "  --threads N                    host worker threads (0 = automatic); "
                         "N != 1 runs the multi-threaded host rows (SIMD-<N>T, CPU-<N>T, "
                         "Pinocchio-<N>T)\n"
                         "  --backends cpu,simd,pinocchio  host backends to run (default all)\n";
        } else {
            std::cout << "  --threads-per-block N          CUDA block size (0 = automatic)\n";
        }
    }

    inline Options parse_options(int argc, char** argv, Executable executable, Options options)
    {
        for (int index = 1; index < argc; ++index) {
            const std::string_view argument(argv[index]);
            if (argument == "--help" || argument == "-h") {
                print_usage(executable);
                std::exit(EXIT_SUCCESS);
            }
            if (argument == "--list") {
                options.list = true;
                continue;
            }
            if (index + 1 >= argc) {
                throw std::invalid_argument(
                    "unknown or incomplete option: " + std::string(argument));
            }
            const char* value = argv[++index];
            if (argument == "--family") {
                for (std::string& family : detail::split_list(value)) {
                    options.families.push_back(std::move(family));
                }
            } else if (argument == "--filter") {
                options.filter = value;
            } else if (argument == "--rows") {
                options.rows = detail::split_list(value);
            } else if (argument == "--output") {
                detail::require_one_of(value, { "text", "csv" }, "--output");
                options.output
                    = std::string_view(value) == "csv" ? OutputFormat::Csv : OutputFormat::Text;
            } else if (argument == "--robots") {
                options.robot_counts.clear();
                for (const std::string& count : detail::split_list(value)) {
                    options.robot_counts.push_back(detail::parse_int(count.c_str(), "--robots", 1));
                }
                if (options.robot_counts.empty()) {
                    throw std::invalid_argument("--robots needs at least one count");
                }
                options.robots = options.robot_counts.front();
            } else if (argument == "--samples") {
                options.samples = detail::parse_int(value, "--samples", 1);
            } else if (argument == "--sample-ms") {
                options.sample_ms = detail::parse_double(value, "--sample-ms", 0.0);
            } else if (argument == "--warmup-ms") {
                options.warmup_ms = detail::parse_double(value, "--warmup-ms", 0.0);
            } else if (argument == "--dump-samples") {
                options.dump_samples = detail::parse_switch(value, "--dump-samples");
            } else if (argument == "--model") {
                options.models.clear();
                for (std::string& name : detail::split_list(value)) {
                    detail::require_one_of(name,
                        { "arm", "chain", "a1", "g1", "g1-floating", "go2", "go2-floating", "panda",
                            "panda-mimic", "talos", "talos-floating", "talos-mimic", "all" },
                        "--model");
                    if (name == "all") {
                        options.models.clear();
                        break;
                    }
                    options.models.push_back(name == "chain" ? "arm" : name);
                }
            } else if (argument == "--pose") {
                detail::require_one_of(value,
                    { "nominal", "random", "all", "neutral", "standing", "crouched" }, "--pose");
                options.pose = value;
            } else if (argument == "--precision") {
                detail::require_one_of(value, { "double", "float", "both" }, "--precision");
                const std::string_view precision(value);
                options.precision = precision == "double" ? Precision::Double
                    : precision == "float"                ? Precision::Float
                                                          : Precision::Both;
            } else if (argument == "--seed") {
                state_mode().seed = std::strtoull(value, nullptr, 10);
            } else if (argument == "--merge-fixed") {
                options.merge_fixed_joints = detail::parse_switch(value, "--merge-fixed");
            } else if (argument == "--parameters") {
                detail::require_one_of(value, { "shared", "per-robot" }, "--parameters");
                options.per_robot_parameters = std::string_view(value) == "per-robot";
            } else if (argument == "--joint-dynamics") {
                options.joint_dynamics = detail::parse_switch(value, "--joint-dynamics");
            } else if (argument == "--simulation-scenario") {
                detail::require_one_of(value,
                    { "all", "fixed-gravity-comp", "fixed-pid-sine", "floating-gravity-comp" },
                    "--simulation-scenario");
                options.simulation_scenario = value;
            } else if (argument == "--simulation-steps") {
                options.simulation_steps = detail::parse_int(value, "--simulation-steps", 1);
            } else if (argument == "--threads") {
                if (executable != Executable::Host) {
                    throw std::invalid_argument(
                        "--threads sets host worker threads; use --threads-per-block for CUDA");
                }
                options.threads = detail::parse_int(value, "--threads", 0);
            } else if (argument == "--backends") {
                if (executable != Executable::Host) {
                    throw std::invalid_argument("--backends only applies to the host benchmarks");
                }
                for (std::string& backend : detail::split_list(value)) {
                    detail::require_one_of(backend, { "cpu", "simd", "pinocchio" }, "--backends");
                    options.backends.push_back(std::move(backend));
                }
            } else if (argument == "--threads-per-block") {
                if (executable != Executable::Cuda) {
                    throw std::invalid_argument("--threads-per-block only applies to CUDA");
                }
                options.threads_per_block = detail::parse_int(value, "--threads-per-block", 0);
            } else {
                throw std::invalid_argument("unknown option: " + std::string(argument));
            }
        }
        return options;
    }

} // namespace articulus::benchmarks
