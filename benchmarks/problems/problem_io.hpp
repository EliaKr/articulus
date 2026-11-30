#pragma once

// Shared binary I/O, timing, and small-matrix linear algebra for the C++/CUDA whole-problem
// benchmarks (benchmarks/problems/{host_problems.cpp,cuda_problems.cu,grid_problems.cu}).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace articulus::problem_bench
{

    // Canonical problem constants matching scripts/benchmarks/problems/spec.py.
    inline constexpr double kDt = 1.0e-3;
    inline constexpr int kSimSteps = 200;
    inline constexpr double kContactKd = 20.0;
    inline constexpr int kBpttSteps = 50;
    inline constexpr int kBpttIterations = 10;
    inline constexpr double kBpttLearningRate = 5.0;
    inline constexpr double kBpttEffortWeight = 1.0e-2;
    inline constexpr double kBpttControlScale = 1.0 / ((kBpttSteps * kDt) * (kBpttSteps * kDt));
    inline constexpr int kIkIterations = 20;
    inline constexpr double kIkDamping = 1.0e-2;

    struct SiteSpec
    {
        std::string name;
        std::string body;
        double placement[16]; // row-major 4x4 transform in moving body frame
    };

    using ArrayMap = std::unordered_map<std::string, std::vector<double>>;

    inline ArrayMap read_arrays(const std::string& path)
    {
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            throw std::runtime_error("Could not open input file: " + path);
        }
        std::uint32_t count = 0;
        in.read(reinterpret_cast<char*>(&count), sizeof(count));
        ArrayMap result;
        for (std::uint32_t i = 0; i < count; ++i) {
            std::uint32_t name_len = 0;
            in.read(reinterpret_cast<char*>(&name_len), sizeof(name_len));
            std::string name(name_len, '\0');
            in.read(name.data(), static_cast<std::streamsize>(name_len));
            std::uint64_t elems = 0;
            in.read(reinterpret_cast<char*>(&elems), sizeof(elems));
            std::vector<double> data(static_cast<std::size_t>(elems));
            if (elems > 0) {
                in.read(reinterpret_cast<char*>(data.data()),
                    static_cast<std::streamsize>(elems * sizeof(double)));
            }
            result.emplace(std::move(name), std::move(data));
        }
        if (!in) {
            throw std::runtime_error("Truncated input file: " + path);
        }
        return result;
    }

    inline void write_arrays(const std::string& path, const ArrayMap& arrays)
    {
        std::ofstream out(path, std::ios::binary);
        if (!out) {
            throw std::runtime_error("Could not open output file: " + path);
        }
        const std::uint32_t count = static_cast<std::uint32_t>(arrays.size());
        out.write(reinterpret_cast<const char*>(&count), sizeof(count));
        for (const auto& [name, data] : arrays) {
            const std::uint32_t name_len = static_cast<std::uint32_t>(name.size());
            out.write(reinterpret_cast<const char*>(&name_len), sizeof(name_len));
            out.write(name.data(), static_cast<std::streamsize>(name_len));
            const std::uint64_t elems = static_cast<std::uint64_t>(data.size());
            out.write(reinterpret_cast<const char*>(&elems), sizeof(elems));
            if (elems > 0) {
                out.write(reinterpret_cast<const char*>(data.data()),
                    static_cast<std::streamsize>(elems * sizeof(double)));
            }
        }
    }

    inline std::vector<SiteSpec> read_sites(const std::string& path)
    {
        std::vector<SiteSpec> sites;
        if (path.empty()) {
            return sites;
        }
        std::ifstream in(path);
        if (!in) {
            throw std::runtime_error("Could not open sites file: " + path);
        }
        int count = 0;
        in >> count;
        for (int i = 0; i < count; ++i) {
            SiteSpec s;
            in >> s.name >> s.body;
            for (int k = 0; k < 16; ++k) {
                in >> s.placement[k];
            }
            sites.push_back(std::move(s));
        }
        return sites;
    }

    // Host timing loop matching problem_benchmark.py (warmup duration + median of samples).
    template <class Fn>
    double time_host_ms(Fn&& fn, int samples, double sample_ms, double warmup_ms, double max_call_s)
    {
        using Clock = std::chrono::steady_clock;
        auto run_s = [&](int calls) -> double {
            const auto t0 = Clock::now();
            for (int i = 0; i < calls; ++i) {
                fn();
            }
            const auto t1 = Clock::now();
            return std::chrono::duration<double>(t1 - t0).count();
        };
        fn();
        double per_call = run_s(1);
        if (per_call > max_call_s) {
            return per_call * 1e3;
        }
        const double warm_target = warmup_ms * 1e-3;
        double warm_elapsed = 0.0;
        while (warm_elapsed < warm_target) {
            const double rem = warm_target - warm_elapsed;
            int step = std::max(1, static_cast<int>(std::llround(rem / std::max(per_call, 1e-9))));
            step = std::min(step, std::max(1, static_cast<int>(0.05 / std::max(per_call, 1e-9))));
            const double dt = run_s(step);
            warm_elapsed += dt;
            per_call = dt / static_cast<double>(step);
        }
        const int calls = std::max(
            1, static_cast<int>(std::llround((sample_ms * 1e-3) / std::max(per_call, 1e-9))));
        std::vector<double> vals;
        vals.reserve(static_cast<std::size_t>(samples));
        for (int s = 0; s < samples; ++s) {
            vals.push_back((run_s(calls) / static_cast<double>(calls)) * 1e3);
        }
        std::sort(vals.begin(), vals.end());
        const std::size_t n = vals.size();
        return (n % 2 == 1) ? vals[n / 2] : 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
    }

    // In-place Cholesky factorization of row-major SPD matrix A (n x n) -> lower triangle L.
    template <class T> inline void cholesky_factor(T* a, int n)
    {
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j <= i; ++j) {
                T sum = a[i * n + j];
                for (int k = 0; k < j; ++k) {
                    sum -= a[i * n + k] * a[j * n + k];
                }
                if (i == j) {
                    a[i * n + j] = std::sqrt(sum);
                } else {
                    a[i * n + j] = sum / a[j * n + j];
                }
            }
        }
    }

    // Solve (L L^T) x = b given lower-triangular L (n x n, row-major); x may alias b.
    template <class T> inline void cholesky_solve(const T* l, int n, const T* b, T* x)
    {
        for (int i = 0; i < n; ++i) {
            T sum = b[i];
            for (int k = 0; k < i; ++k) {
                sum -= l[i * n + k] * x[k];
            }
            x[i] = sum / l[i * n + i];
        }
        for (int i = n - 1; i >= 0; --i) {
            T sum = x[i];
            for (int k = i + 1; k < n; ++k) {
                sum -= l[k * n + i] * x[k];
            }
            x[i] = sum / l[i * n + i];
        }
    }

} // namespace articulus::problem_bench
