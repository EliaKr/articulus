// center_of_mass:
//
//   COM                center-of-mass position                      q
//   COM-state          position, velocity, classical acceleration   q, v, a
//   COM-Jac            3 x nv COM Jacobian                          q
//   COM-JacDot         its time derivative                          q, v
//   COM-JacDot-cached  the same with the joint Jacobian and rate caches already computed
//
// Pinocchio's COM-JacDot row is computeCentroidalMapTimeVariation (which also computes the
// angular rows); its linear rows are the total mass times the COM Jacobian's derivative.
//
// With several --threads, CPU-<N>T and Pinocchio-<N>T run COM and COM-Jac over the batch
// (rows.hpp; "compute" only), every robot's result written to its slot of a batch array.

#include "families.hpp"
#include "rows.hpp"

#include "../support/checksum.hpp"
#include "../support/models.hpp"
#include "../support/pinocchio.hpp"
#include "../support/state.hpp"

#include <articulus/simd.hpp>

#include <algorithm>
#include <cstddef>
#include <string_view>
#include <vector>

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
#include <pinocchio/algorithm/center-of-mass.hpp>
#include <pinocchio/algorithm/centroidal.hpp>
#endif

namespace articulus::benchmarks
{
    namespace
    {

        template <class T>
        void cpu_rows(const Options& options, const Model<T>& model, const BatchState<T>& state)
        {
            Workspace<T> workspace(model);
            const RobotInputs<T> in = first_robot(model, state);
            const std::size_t nv = static_cast<std::size_t>(model.nv());
            Vec3<T> com { }, vcom { }, acom { };
            std::vector<T> com_jacobian(3 * nv), com_derivative(3 * nv);
            const auto rows = [&](const char* algorithm, auto&& compute, auto&& checksum) {
                host_row(options, "CPU", 1, "compute", algorithm, compute, checksum);
            };

            rows(
                "COM", [&] { articulus::center_of_mass(model, workspace, in.q.data(), &com); },
                [&] { return vec3_checksum(com); });
            rows(
                "COM-state",
                [&] {
                    articulus::center_of_mass(model, workspace, in.q.data(), in.v.data(),
                        in.a.data(), &com, &vcom, &acom);
                },
                [&] { return vec3_checksum(com) + vec3_checksum(vcom) + vec3_checksum(acom); });
            rows(
                "COM-Jac",
                [&] {
                    articulus::center_of_mass_jacobian(
                        model, workspace, in.q.data(), com_jacobian.data());
                },
                [&] { return checksum_all(com_jacobian); });
            rows(
                "COM-JacDot",
                [&] {
                    articulus::center_of_mass_jacobian_time_derivative(
                        model, workspace, in.q.data(), in.v.data(), com_derivative.data());
                },
                [&] { return checksum_all(com_derivative); });

            articulus::compute_jacobians_time_derivative(
                model, workspace, in.q.data(), in.v.data());
            host_row(
                options, "CPU", 1, "compute", "COM-JacDot-cached",
                [&] {
                    articulus::center_of_mass_jacobian_time_derivative(
                        model, workspace, com_derivative.data());
                },
                [&] { return checksum_all(com_derivative); });
        }

        template <class T>
        void simd_rows(const Options& options, const Model<T>& model, const BatchState<T>& state)
        {
            if (!report().wants_backend("SIMD")) {
                return;
            }
            constexpr int Width = articulus::simd::native_width_v<T>;
            const int robots = options.robots;
            const std::size_t count = static_cast<std::size_t>(robots);
            const std::size_t nv = static_cast<std::size_t>(model.nv());
            articulus::simd::Workspace<T, Width> workspace(model, robots, options.threads);
            apply_parameter_mode(options, model, robots, workspace);
            std::vector<Vec3<T>> com(count), vcom(count), acom(count);
            std::vector<T> com_jacobian(3 * nv * count), com_derivative(3 * nv * count);
            const T* q = state.q.data();
            const T* v = state.v.data();
            const auto matrix_checksum = [&](const std::vector<T>& values) {
                return checksum_entries(values.data(), 3 * nv);
            };

            host_row(
                options, "SIMD", robots, "compute", "COM",
                [&] { articulus::simd::center_of_mass(model, workspace, q, com.data()); },
                [&] { return vec3_checksum(com[0]); });
            host_row(
                options, "SIMD", robots, "compute", "COM-state",
                [&] {
                    articulus::simd::center_of_mass(model, workspace, q, v, state.a.data(),
                        com.data(), vcom.data(), acom.data());
                },
                [&] {
                    return vec3_checksum(com[0]) + vec3_checksum(vcom[0]) + vec3_checksum(acom[0]);
                });
            host_row(
                options, "SIMD", robots, "compute", "COM-Jac",
                [&] {
                    articulus::simd::center_of_mass_jacobian(
                        model, workspace, q, com_jacobian.data());
                },
                [&] { return matrix_checksum(com_jacobian); });
            host_row(
                options, "SIMD", robots, "compute", "COM-JacDot",
                [&] {
                    articulus::simd::center_of_mass_jacobian_time_derivative(
                        model, workspace, q, v, com_derivative.data());
                },
                [&] { return matrix_checksum(com_derivative); });

            articulus::simd::compute_jacobians_time_derivative(model, workspace, q, v);
            host_row(
                options, "SIMD", robots, "compute", "COM-JacDot-cached",
                [&] {
                    articulus::simd::center_of_mass_jacobian_time_derivative(
                        model, workspace, com_derivative.data());
                },
                [&] { return matrix_checksum(com_derivative); });
        }

        template <class T>
        void cpu_loop_rows(
            const Options& options, const Model<T>& model, const BatchState<T>& state)
        {
            const std::size_t nv = static_cast<std::size_t>(model.nv());
            scalar_loop_rows(options, model, state, "COM", 3,
                [&](ScalarWorker<T>& worker, const T* q, const T*, const T*, const T*, T* out) {
                    Vec3<T> com { };
                    articulus::center_of_mass(model, worker.workspace, q, &com);
                    out[0] = com.x;
                    out[1] = com.y;
                    out[2] = com.z;
                });
            scalar_loop_rows(options, model, state, "COM-Jac", 3 * nv,
                [&](ScalarWorker<T>& worker, const T* q, const T*, const T*, const T*, T* out) {
                    articulus::center_of_mass_jacobian(model, worker.workspace, q, out);
                });
        }

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
        void pinocchio_loop_rows(const Options& options, const ModelSpec& spec,
            const Model<double>& model, const BatchState<double>& state)
        {
            if (!wants_loops("Pinocchio-loop")) {
                return;
            }
            const pinocchio::Model pin_model
                = make_pinocchio_model(spec, options.free_floating_base);
            check_pinocchio_dimensions(model, pin_model, spec.name);
            const std::size_t nv = static_cast<std::size_t>(pin_model.nv);
            pinocchio_loop_row(
                options, model, pin_model, state, "COM", 3,
                [&](pinocchio::Data& d, const PinocchioInputs& x) {
                    return pinocchio::centerOfMass(pin_model, d, x.q, false)[0];
                },
                [](const pinocchio::Data& d, double* o) { copy_out(d.com[0], o); },
                [](const pinocchio::Data& d) { return checksum_matrix(d.com[0]); });
            pinocchio_loop_row(
                options, model, pin_model, state, "COM-Jac", 3 * nv,
                [&](pinocchio::Data& d, const PinocchioInputs& x) {
                    return pinocchio::jacobianCenterOfMass(pin_model, d, x.q, false)(0, 0);
                },
                [](const pinocchio::Data& d, double* o) { copy_out(d.Jcom, o); },
                [](const pinocchio::Data& d) { return checksum_matrix(d.Jcom); });
        }

        void pinocchio_rows(const Options& options, const ModelSpec& spec,
            const Model<double>& model, const BatchState<double>& state)
        {
            const pinocchio::Model pin_model
                = make_pinocchio_model(spec, options.free_floating_base);
            check_pinocchio_dimensions(model, pin_model, spec.name);
            pinocchio::Data data(pin_model);
            const PinocchioInputs in = pinocchio_inputs(model, pin_model, state);
            const double mass = pinocchio::computeTotalMass(pin_model);

            pinocchio_row(
                options, "COM", [&] { pinocchio::centerOfMass(pin_model, data, in.q, false); },
                [&] { return checksum_matrix(data.com[0]); });
            pinocchio_row(
                options, "COM-state",
                [&] { pinocchio::centerOfMass(pin_model, data, in.q, in.v, in.a, false); },
                [&] {
                    return checksum_matrix(data.com[0]) + checksum_matrix(data.vcom[0])
                        + checksum_matrix(data.acom[0]);
                });
            pinocchio_row(
                options, "COM-Jac",
                [&] { pinocchio::jacobianCenterOfMass(pin_model, data, in.q, false); },
                [&] { return checksum_matrix(data.Jcom); });
            pinocchio_row(
                options, "COM-JacDot",
                [&] { pinocchio::computeCentroidalMapTimeVariation(pin_model, data, in.q, in.v); },
                [&] { return checksum_matrix(data.dAg.topRows<3>() / mass); });
        }
#endif

        template <class T>
        void run_model(const Options& options, const ModelSpec& spec,
            const Model<double>& model_double, std::string_view pose)
        {
            const Model<T> model = model_double.template cast<T>();
            const BatchState<T> state = make_state(model, options.robots, pose);
            cpu_rows(options, model, state);
            cpu_loop_rows(options, model, state);
            simd_rows(options, model, state);
#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
            if constexpr (std::is_same_v<T, double>) {
                if (want_pinocchio_rows<T>(options)) {
                    pinocchio_rows(options, spec, model, state);
                    pinocchio_loop_rows(options, spec, model, state);
                }
            }
#else
            (void)spec;
#endif
        }

    } // namespace

    void run_center_of_mass(const Options& options)
    {
        for_each_precision(options, [&](auto tag) {
            using T = typename decltype(tag)::type;
            for_each_model_pose(options,
                [&](const ModelSpec& spec, const Model<double>& model, const KinematicsTargets&,
                    std::string_view pose) { run_model<T>(options, spec, model, pose); });
        });
    }

} // namespace articulus::benchmarks
