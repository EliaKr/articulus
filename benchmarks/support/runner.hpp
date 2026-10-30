#pragma once

// The main() of both benchmark executables (C++17: the CUDA executable includes it too): parses the
// options, lists or selects the families, and runs them in registration order.

#include "options.hpp"
#include "report.hpp"

#include <cstdlib>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace articulus::benchmarks
{

    struct Family
    {
        std::string_view name;
        std::string_view description;
        void (*run)(const Options&);
    };

    inline int run_families(const std::vector<Family>& families, Executable executable,
        Options defaults, int argc, char** argv)
    {
        try {
            const Options options = parse_options(argc, argv, executable, std::move(defaults));
            if (options.list) {
                for (const Family& family : families) {
                    std::cout << family.name << "  " << family.description << '\n';
                }
                return EXIT_SUCCESS;
            }
            for (const std::string& requested : options.families) {
                bool known = false;
                for (const Family& family : families) {
                    known = known || family.name == requested;
                }
                if (!known) {
                    throw std::invalid_argument("unknown family: " + requested + " (see --list)");
                }
            }
            report().configure(options.output, options.filter);
            for (const Family& family : families) {
                bool selected = options.families.empty();
                for (const std::string& requested : options.families) {
                    selected = selected || family.name == requested;
                }
                if (selected) {
                    report().set_family(family.name);
                    family.run(options);
                }
            }
        } catch (const std::exception& error) {
            std::cout.flush();
            std::cerr << "error: " << error.what() << '\n';
            return EXIT_FAILURE;
        }
        return EXIT_SUCCESS;
    }

} // namespace articulus::benchmarks
