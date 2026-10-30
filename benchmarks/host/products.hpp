#pragma once

// A matrix-free row of the jvp and vjp families timed against its dense baseline.

#include "../support/report.hpp"
#include "../support/state.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <iomanip>
#include <sstream>
#include <string_view>
#include <utility>
#include <vector>

namespace articulus::benchmarks
{

    template <class T> using OutputPair = std::pair<const std::vector<T>*, const std::vector<T>*>;

    // Times `fast` and `dense` (same inputs, same result) on one backend. Both rows check
    // robot 0's `count` entries of `fast_output` / `dense_output` (robot-fastest, `robots`
    // apart). A note gives the speed-up and the largest difference over `compare`.
    template <class T, class Fast, class Dense>
    void compare_rows(const Options& options, std::string_view backend, int robots,
        std::string_view fast_name, std::string_view dense_name, std::size_t count,
        const std::vector<T>& fast_output, const std::vector<T>& dense_output, Fast&& fast,
        Dense&& dense, std::initializer_list<OutputPair<T>> compare)
    {
        const std::size_t stride = static_cast<std::size_t>(robots);
        const double fast_ns = host_row(options, backend, robots, "compute", fast_name, fast,
            [&] { return checksum_entries(fast_output.data(), count, stride); });
        const double dense_ns = host_row(options, backend, robots, "compute", dense_name, dense,
            [&] { return checksum_entries(dense_output.data(), count, stride); });
        if (std::isnan(fast_ns) || std::isnan(dense_ns)) {
            return;
        }
        double difference = 0.0;
        for (const auto& [first, second] : compare) {
            for (std::size_t i = 0; i < first->size(); ++i) {
                difference = std::max(difference,
                    std::abs(static_cast<double>((*first)[i]) - static_cast<double>((*second)[i])));
            }
        }
        std::ostringstream text;
        text << "speed-up " << dense_name << " / " << fast_name << " = " << std::fixed
             << std::setprecision(2) << dense_ns / fast_ns
             << "x, max |difference| = " << std::scientific << std::setprecision(2) << difference;
        report().note(text.str());
    }

} // namespace articulus::benchmarks
