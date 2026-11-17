#pragma once

// Shared by articulus_parameter_cost and articulus_cuda_parameter_cost.

#include <articulus/articulus.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>

namespace articulus::benchmarks
{

    // Every robot differs, as in a domain randomization reset.
    template <class T>
    std::vector<SpatialInertia<T>> varied_inertias(const Model<T>& model, int robots)
    {
        std::vector<SpatialInertia<T>> inertias;
        inertias.reserve(static_cast<std::size_t>(model.num_bodies()) * robots);
        for (int robot = 0; robot < robots; ++robot) {
            for (int body = 0; body < model.num_bodies(); ++body) {
                SpatialInertia<T> inertia = model.inertia()[body];
                const T scale = T(0.9) + T(0.2) * T(robot % 101) / T(100);
                inertia.mass *= scale;
                for (T& entry : inertia.inertia_com.v) {
                    entry *= scale;
                }
                inertias.push_back(inertia);
            }
        }
        return inertias;
    }

    template <class T> std::vector<Vec3<T>> varied_gravity(const Model<T>& model, int robots)
    {
        std::vector<Vec3<T>> gravity(static_cast<std::size_t>(robots), model.gravity());
        for (int robot = 0; robot < robots; ++robot) {
            gravity[static_cast<std::size_t>(robot)].x = T(0.001) * T(robot % 101);
        }
        return gravity;
    }

    // One robot in sixteen: a typical partial reset.
    template <class T> struct PartialUpload
    {
        std::vector<int> robots;
        std::vector<SpatialInertia<T>> inertias;

        PartialUpload(const Model<T>& model, const std::vector<SpatialInertia<T>>& all, int count)
        {
            for (int robot = 0; robot < count; robot += 16) {
                robots.push_back(robot);
            }
            const std::size_t bodies = static_cast<std::size_t>(model.num_bodies());
            for (const int robot : robots) {
                for (std::size_t body = 0; body < bodies; ++body) {
                    inertias.push_back(all[static_cast<std::size_t>(robot) * bodies + body]);
                }
            }
        }
    };

    template <class Function> double time_ms(Function&& function)
    {
        const auto start = std::chrono::steady_clock::now();
        function();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
            .count();
    }

    template <class Function> double median_ms(Function&& function)
    {
        std::vector<double> samples;
        for (int repetition = 0; repetition < 15; ++repetition) {
            samples.push_back(time_ms(function));
        }
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2];
    }

    struct CostRow
    {
        const char* backend;
        std::string model;
        const char* precision;
        int nv;
        int bodies;
        int robots;
        std::size_t batch_bytes;
        std::size_t inertia_bytes { };
        std::size_t gravity_bytes { };
        double first_inertia_upload_ms { };
        double first_gravity_upload_ms { };
        double inertia_upload_ms { };
        int partial_robots { };
        double partial_upload_ms { };

        static void print_header()
        {
            std::printf("backend,precision,model,nv,bodies,robots,batch_MB,inertia_MB,gravity_MB,"
                        "overhead_percent,bytes_per_body_robot,first_inertia_upload_ms,"
                        "first_gravity_upload_ms,inertia_upload_ms,partial_robots,"
                        "partial_upload_ms\n");
        }

        void print() const
        {
            const double megabyte = 1024.0 * 1024.0;
            std::printf("%s,%s,%s,%d,%d,%d,%.2f,%.2f,%.3f,%.1f,%.1f,%.3f,%.3f,%.3f,%d,%.3f\n",
                backend, precision, model.c_str(), nv, bodies, robots, batch_bytes / megabyte,
                inertia_bytes / megabyte, gravity_bytes / megabyte,
                100.0 * (inertia_bytes + gravity_bytes) / static_cast<double>(batch_bytes),
                inertia_bytes / static_cast<double>(bodies) / robots, first_inertia_upload_ms,
                first_gravity_upload_ms, inertia_upload_ms, partial_robots, partial_upload_ms);
        }
    };

} // namespace articulus::benchmarks
