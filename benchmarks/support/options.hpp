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
        int robots { 32 };
        int warmup { 100 };
        int iterations { 2000 };
        std::string model { "all" };
        std::string pose { "standing" };
        bool merge_fixed_joints { true };
        // Non-simulation families only: every simulation scenario picks its own base.
        bool free_floating_base { false };
        // Load URDF <mimic> joints as enforced constraints. Pinocchio has no mimic
        // constraints, so its rows are skipped in this mode.
        bool constrain_mimic { false };
        // Run the inertias and gravity through the per-robot read path, with the model's own
        // values so that every checksum stays the same (see apply_parameter_mode).
        bool per_robot_parameters { false };
        // Armature, damping and friction on the scalar joints (see with_benchmark_joint_dynamics).
        // Pinocchio's algorithms do not apply them, so its rows are skipped in this mode.
        bool joint_dynamics { false };
        // Host worker threads for the CPU-parallel rows and the SIMD backend
        // (0 = hardware concurrency). The CPU-parallel rows only run when this is not 1.
        int threads { 1 };
        // CUDA threads per block (0 = the automatic batch-aware choice).
        int threads_per_block { 0 };
        Precision precision { Precision::Double };
        std::string simulation_scenario { "all" };
        int simulation_steps { 100 };
        int simulation_warmup { 3 };
        int simulation_iterations { 10 };
        // Families to run (empty = all) and a substring filter on the algorithm name.
        std::vector<std::string> families;
        std::string filter;
        OutputFormat output { OutputFormat::Text };
        bool list { false };
    };

    // Which states fill_state() generates (see state.hpp). Global, because the state
    // generator is called from every family.
    struct StateMode
    {
        bool random { false };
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
               "  --output text|csv              human-readable rows or CSV for make_tables.py\n"
               "  --model arm|a1|g1|go2|panda|talos|all\n"
               "  --pose neutral|standing|crouched|all   (standing/crouched apply to Go2)\n"
               "  --robots N --warmup N --iterations N\n"
               "  --precision double|float|both\n"
               "  --state fixed|random --seed N\n"
               "  --merge-fixed on|off\n"
               "  --free-floating-base on|off    (simulation scenarios choose their own base)\n"
               "  --mimic independent|constrain  (constrain skips the Pinocchio rows)\n"
               "  --parameters shared|per-robot  (the model's values through the shared or "
               "per-robot read path)\n"
               "  --joint-dynamics on|off        (armature, damping and friction on the scalar "
               "joints; on skips the Pinocchio rows)\n"
               "  --simulation-scenario all|fixed-gravity-comp|fixed-pid-sine|"
               "floating-gravity-comp\n"
               "  --simulation-steps N --simulation-warmup N --simulation-iterations N\n";
        if (executable == Executable::Host) {
            std::cout << "  --threads N                    host worker threads (0 = automatic); "
                         "CPU-parallel rows run when N != 1\n";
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
            } else if (argument == "--output") {
                detail::require_one_of(value, { "text", "csv" }, "--output");
                options.output
                    = std::string_view(value) == "csv" ? OutputFormat::Csv : OutputFormat::Text;
            } else if (argument == "--robots") {
                options.robots = detail::parse_int(value, "--robots", 1);
            } else if (argument == "--warmup") {
                options.warmup = detail::parse_int(value, "--warmup", 0);
            } else if (argument == "--iterations") {
                options.iterations = detail::parse_int(value, "--iterations", 1);
            } else if (argument == "--model") {
                detail::require_one_of(value,
                    { "arm", "chain", "a1", "g1", "go2", "panda", "talos", "all" }, "--model");
                options.model = std::string_view(value) == "chain" ? "arm" : value;
            } else if (argument == "--pose") {
                detail::require_one_of(
                    value, { "neutral", "standing", "crouched", "all" }, "--pose");
                options.pose = value;
            } else if (argument == "--precision") {
                detail::require_one_of(value, { "double", "float", "both" }, "--precision");
                const std::string_view precision(value);
                options.precision = precision == "double" ? Precision::Double
                    : precision == "float"                ? Precision::Float
                                                          : Precision::Both;
            } else if (argument == "--state") {
                detail::require_one_of(value, { "fixed", "random" }, "--state");
                state_mode().random = std::string_view(value) == "random";
            } else if (argument == "--seed") {
                state_mode().seed = std::strtoull(value, nullptr, 10);
            } else if (argument == "--merge-fixed") {
                options.merge_fixed_joints = detail::parse_switch(value, "--merge-fixed");
            } else if (argument == "--free-floating-base") {
                options.free_floating_base = detail::parse_switch(value, "--free-floating-base");
            } else if (argument == "--parameters") {
                detail::require_one_of(value, { "shared", "per-robot" }, "--parameters");
                options.per_robot_parameters = std::string_view(value) == "per-robot";
            } else if (argument == "--joint-dynamics") {
                options.joint_dynamics = detail::parse_switch(value, "--joint-dynamics");
            } else if (argument == "--mimic") {
                detail::require_one_of(value, { "independent", "constrain" }, "--mimic");
                options.constrain_mimic = std::string_view(value) == "constrain";
            } else if (argument == "--simulation-scenario") {
                detail::require_one_of(value,
                    { "all", "fixed-gravity-comp", "fixed-pid-sine", "floating-gravity-comp" },
                    "--simulation-scenario");
                options.simulation_scenario = value;
            } else if (argument == "--simulation-steps") {
                options.simulation_steps = detail::parse_int(value, "--simulation-steps", 1);
            } else if (argument == "--simulation-warmup") {
                options.simulation_warmup = detail::parse_int(value, "--simulation-warmup", 0);
            } else if (argument == "--simulation-iterations") {
                options.simulation_iterations
                    = detail::parse_int(value, "--simulation-iterations", 1);
            } else if (argument == "--threads") {
                if (executable != Executable::Host) {
                    throw std::invalid_argument(
                        "--threads sets host worker threads; use --threads-per-block for CUDA");
                }
                options.threads = detail::parse_int(value, "--threads", 0);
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
