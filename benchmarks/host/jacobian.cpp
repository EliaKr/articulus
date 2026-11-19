// jacobian: Jacobians and their time derivatives.
//
//   JacobianTree          every joint's Jacobian columns (poses cached)
//   BodyJac-L / -W        the target body's 6 x nv Jacobian (Local / LocalWorldAligned), from q
//   FrameJac-L / -W       the same for the target frame
//   *-L-cached            the same query with the poses already computed (no support-path FK)
//   JacDotTree            poses, velocities and every joint's Jacobian-rate columns
//   BodyJacDot-L / -W     the target body's Jacobian time derivative, from (q, v)
//   FrameJacDot-L / -W    the same for the target frame
//   *JacDot-L-cached      the same query with the joint caches already computed
//
// Pinocchio has no single-target time-variation call: its BodyJacDot / FrameJacDot rows are
// computeJointJacobiansTimeVariation (the whole tree) plus the getter, its JacobianTree-cached
// row reuses the poses, and its "-cached" rows are the getters alone; compare rows of the
// same kind only.
//
// With several --threads, CPU-<N>T and Pinocchio-<N>T run the scalar JacobianTree and the
// BodyJac / FrameJac rows over the batch (rows.hpp loop_row; "compute" only). The queries from
// q give each worker its own workspace and write every robot's 6 x nv Jacobian to its slot of a
// batch array; JacobianTree (Pinocchio: JacobianTree-cached) reuses the poses, so it keeps one
// workspace (one pinocchio::Data) per robot with its poses computed before timing.

#include "families.hpp"
#include "rows.hpp"

#include "../support/checksum.hpp"
#include "../support/models.hpp"
#include "../support/pinocchio.hpp"
#include "../support/state.hpp"

#include <articulus/algorithm/jacobian.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/simd.hpp>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <string_view>
#include <vector>

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#endif

namespace articulus::benchmarks
{
    namespace
    {

        // Sum of checksum_value() over every regular joint column of a joint Jacobian
        // cache, robot 0: the same entries as Pinocchio's data.J / data.dJ.
        template <class T, class Column>
        double joint_cache_checksum(const Model<T>& model, Column&& column)
        {
            double sum = 0.0;
            for (int body = 1; body < model.num_bodies(); ++body) {
                if (model.v_index()[body] < 0) {
                    continue;
                }
                for (int index = 0; index < model.joint_models()[body].nv(); ++index) {
                    sum += motion_checksum(column(body, index));
                }
            }
            return sum;
        }

        template <class T>
        void cpu_rows(const Options& options, const Model<T>& model,
            const KinematicsTargets& target, const BatchState<T>& state)
        {
            using articulus::ReferenceFrame;
            Workspace<T> workspace(model);
            const RobotInputs<T> in = first_robot(model, state);
            const std::size_t nv = static_cast<std::size_t>(model.nv());
            std::vector<T> jacobian(6 * nv);
            const auto checksum = [&] { return checksum_all(jacobian); };
            const T* q = in.q.data();
            const T* v = in.v.data();

            // JacobianTree reuses the poses.
            articulus::forward_kinematics(model, workspace, q);
            host_row(
                options, "CPU", 1, "compute", "JacobianTree",
                [&] {
                    workspace.invalidate_jacobians();
                    articulus::compute_jacobians(model, workspace);
                },
                [&] {
                    return joint_cache_checksum(model, [&](int body, int column) {
                        return workspace.joint_columns(body)[column];
                    });
                });
            const auto query_rows = [&](const char* algorithm, auto&& query) {
                host_row(options, "CPU", 1, "compute", algorithm, query, checksum);
            };
            for (const auto& [name, reference] : { std::pair { "BodyJac-L", ReferenceFrame::Local },
                     std::pair { "BodyJac-W", ReferenceFrame::LocalWorldAligned } }) {
                query_rows(name, [&, reference = reference] {
                    articulus::body_jacobian(
                        model, workspace, q, target.body, jacobian.data(), reference);
                });
            }
            for (const auto& [name, reference] :
                { std::pair { "FrameJac-L", ReferenceFrame::Local },
                    std::pair { "FrameJac-W", ReferenceFrame::LocalWorldAligned } }) {
                query_rows(name, [&, reference = reference] {
                    articulus::frame_jacobian(
                        model, workspace, q, target.frame, jacobian.data(), reference);
                });
            }
            articulus::forward_kinematics(model, workspace, q);
            host_row(
                options, "CPU", 1, "compute", "BodyJac-L-cached",
                [&] {
                    articulus::body_jacobian(
                        model, workspace, target.body, jacobian.data(), ReferenceFrame::Local);
                },
                checksum);
            host_row(
                options, "CPU", 1, "compute", "FrameJac-L-cached",
                [&] {
                    articulus::frame_jacobian(
                        model, workspace, target.frame, jacobian.data(), ReferenceFrame::Local);
                },
                checksum);

            host_row(
                options, "CPU", 1, "compute", "JacDotTree",
                [&] { articulus::compute_jacobians_time_derivative(model, workspace, q, v); },
                [&] {
                    return joint_cache_checksum(model, [&](int body, int column) {
                        return workspace.joint_jacobian_rate[static_cast<std::size_t>(body) * 6
                            + static_cast<std::size_t>(column)];
                    });
                });
            for (const auto& [name, reference] :
                { std::pair { "BodyJacDot-L", ReferenceFrame::Local },
                    std::pair { "BodyJacDot-W", ReferenceFrame::LocalWorldAligned } }) {
                query_rows(name, [&, reference = reference] {
                    articulus::body_jacobian_time_derivative(
                        model, workspace, q, v, target.body, jacobian.data(), reference);
                });
            }
            for (const auto& [name, reference] :
                { std::pair { "FrameJacDot-L", ReferenceFrame::Local },
                    std::pair { "FrameJacDot-W", ReferenceFrame::LocalWorldAligned } }) {
                query_rows(name, [&, reference = reference] {
                    articulus::frame_jacobian_time_derivative(
                        model, workspace, q, v, target.frame, jacobian.data(), reference);
                });
            }
            articulus::compute_jacobians_time_derivative(model, workspace, q, v);
            host_row(
                options, "CPU", 1, "compute", "BodyJacDot-L-cached",
                [&] {
                    articulus::body_jacobian_time_derivative(
                        model, workspace, target.body, jacobian.data(), ReferenceFrame::Local);
                },
                checksum);
            host_row(
                options, "CPU", 1, "compute", "FrameJacDot-L-cached",
                [&] {
                    articulus::frame_jacobian_time_derivative(
                        model, workspace, target.frame, jacobian.data(), ReferenceFrame::Local);
                },
                checksum);
        }

        template <class T>
        void cpu_loop_rows(const Options& options, const Model<T>& model,
            const KinematicsTargets& target, const BatchState<T>& state)
        {
            using articulus::ReferenceFrame;
            if (!wants_loops("CPU-loop")) {
                return;
            }
            const int robots = options.robots;
            const std::size_t count = static_cast<std::size_t>(robots);
            const std::size_t nq = static_cast<std::size_t>(model.nq());
            const std::size_t nv = static_cast<std::size_t>(model.nv());
            const RobotInputs<T> in = pack_robots(model, state, robots);
            const auto q = [&](int r) { return in.q.data() + static_cast<std::size_t>(r) * nq; };
            std::vector<T> jacobian(6 * nv * count);
            const auto out
                = [&](int r) { return jacobian.data() + static_cast<std::size_t>(r) * 6 * nv; };
            const auto checksum = [&] { return checksum_entries(jacobian.data(), 6 * nv); };
            const auto worker = [&] { return std::make_unique<Workspace<T>>(model); };

            for (const auto& [name, reference] : { std::pair { "BodyJac-L", ReferenceFrame::Local },
                     std::pair { "BodyJac-W", ReferenceFrame::LocalWorldAligned } }) {
                loop_row(
                    options, "CPU-loop", name, worker,
                    [&, reference = reference](Workspace<T>& ws, int r) {
                        articulus::body_jacobian(model, ws, q(r), target.body, out(r), reference);
                    },
                    checksum);
            }
            for (const auto& [name, reference] :
                { std::pair { "FrameJac-L", ReferenceFrame::Local },
                    std::pair { "FrameJac-W", ReferenceFrame::LocalWorldAligned } }) {
                loop_row(
                    options, "CPU-loop", name, worker,
                    [&, reference = reference](Workspace<T>& ws, int r) {
                        articulus::frame_jacobian(model, ws, q(r), target.frame, out(r), reference);
                    },
                    checksum);
            }

            // JacobianTree reuses each robot's poses, so every robot keeps its own workspace.
            if (!report().wants("JacobianTree")) {
                return;
            }
            std::vector<std::unique_ptr<Workspace<T>>> cache;
            cache.reserve(count);
            for (int r = 0; r < robots; ++r) {
                cache.push_back(std::make_unique<Workspace<T>>(model));
                articulus::forward_kinematics(model, *cache.back(), q(r));
            }
            loop_row(
                options, "CPU-loop", "JacobianTree", [] { return std::make_unique<int>(0); },
                [&](int&, int r) {
                    Workspace<T>& ws = *cache[static_cast<std::size_t>(r)];
                    ws.invalidate_jacobians();
                    articulus::compute_jacobians(model, ws);
                },
                [&] {
                    return joint_cache_checksum(model, [&](int body, int column) {
                        return cache[0]->joint_columns(body)[column];
                    });
                });
        }

        template <class T>
        void simd_rows(const Options& options, const Model<T>& model,
            const KinematicsTargets& target, const BatchState<T>& state)
        {
            using articulus::ReferenceFrame;
            if (!report().wants_backend("SIMD")) {
                return;
            }
            constexpr int Width = articulus::simd::native_width_v<T>;
            const int robots = options.robots;
            const std::size_t nv = static_cast<std::size_t>(model.nv());
            BatchState<T> work = state;
            articulus::simd::Workspace<T, Width> workspace(model, robots, options.threads);
            articulus::simd::BatchView<T, Width> view(model, workspace, work);
            std::vector<T> jacobian(6 * nv * static_cast<std::size_t>(robots));
            const auto checksum = [&] { return checksum_entries(jacobian.data(), 6 * nv); };
            const T* q = work.q.data();
            const T* v = work.v.data();

            articulus::simd::forward_kinematics(model, view);
            host_row(
                options, "SIMD", robots, "compute", "JacobianTree",
                [&] {
                    workspace.invalidate_jacobians();
                    articulus::simd::compute_jacobians(model, workspace);
                },
                [&] {
                    return joint_cache_checksum(model, [&](int body, int column) {
                        return workspace.joint_jacobian(body, column, 0);
                    });
                });
            const auto query_rows = [&](const char* algorithm, auto&& compute) {
                host_row(options, "SIMD", robots, "compute", algorithm, compute, checksum);
            };
            // From q, so the support-path FK is included, like the scalar and Pinocchio rows.
            for (const auto& [name, reference] : { std::pair { "BodyJac-L", ReferenceFrame::Local },
                     std::pair { "BodyJac-W", ReferenceFrame::LocalWorldAligned } }) {
                query_rows(name, [&, reference = reference] {
                    articulus::simd::body_jacobian(
                        model, workspace, q, target.body, jacobian.data(), reference);
                });
            }
            for (const auto& [name, reference] :
                { std::pair { "FrameJac-L", ReferenceFrame::Local },
                    std::pair { "FrameJac-W", ReferenceFrame::LocalWorldAligned } }) {
                query_rows(name, [&, reference = reference] {
                    articulus::simd::frame_jacobian(
                        model, workspace, q, target.frame, jacobian.data(), reference);
                });
            }
            articulus::simd::forward_kinematics(model, view);
            host_row(
                options, "SIMD", robots, "compute", "BodyJac-L-cached",
                [&] {
                    articulus::simd::body_jacobian(
                        model, view, target.body, jacobian.data(), ReferenceFrame::Local);
                },
                checksum);
            host_row(
                options, "SIMD", robots, "compute", "FrameJac-L-cached",
                [&] {
                    articulus::simd::frame_jacobian(
                        model, view, target.frame, jacobian.data(), ReferenceFrame::Local);
                },
                checksum);

            host_row(
                options, "SIMD", robots, "compute", "JacDotTree",
                [&] { articulus::simd::compute_jacobians_time_derivative(model, workspace, q, v); },
                [&] {
                    return joint_cache_checksum(model, [&](int body, int column) {
                        const auto& m
                            = workspace.joint_jacobian_rate_data()[workspace.joint_jacobian_index(
                                body, column, 0)];
                        return SpatialMotion<T> { { m.angular.x.lane(0), m.angular.y.lane(0),
                                                      m.angular.z.lane(0) },
                            { m.linear.x.lane(0), m.linear.y.lane(0), m.linear.z.lane(0) } };
                    });
                });
            for (const auto& [name, reference] :
                { std::pair { "BodyJacDot-L", ReferenceFrame::Local },
                    std::pair { "BodyJacDot-W", ReferenceFrame::LocalWorldAligned } }) {
                query_rows(name, [&, reference = reference] {
                    articulus::simd::body_jacobian_time_derivative(
                        model, workspace, q, v, target.body, jacobian.data(), reference);
                });
            }
            for (const auto& [name, reference] :
                { std::pair { "FrameJacDot-L", ReferenceFrame::Local },
                    std::pair { "FrameJacDot-W", ReferenceFrame::LocalWorldAligned } }) {
                query_rows(name, [&, reference = reference] {
                    articulus::simd::frame_jacobian_time_derivative(
                        model, workspace, q, v, target.frame, jacobian.data(), reference);
                });
            }
            articulus::simd::compute_jacobians_time_derivative(model, workspace, q, v);
            host_row(
                options, "SIMD", robots, "compute", "BodyJacDot-L-cached",
                [&] {
                    articulus::simd::body_jacobian_time_derivative(
                        model, workspace, target.body, jacobian.data(), ReferenceFrame::Local);
                },
                checksum);
            host_row(
                options, "SIMD", robots, "compute", "FrameJacDot-L-cached",
                [&] {
                    articulus::simd::frame_jacobian_time_derivative(
                        model, workspace, target.frame, jacobian.data(), ReferenceFrame::Local);
                },
                checksum);
        }

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
        void pinocchio_rows(const Options& options, const ModelSpec& spec,
            const Model<double>& model, const KinematicsTargets& targets,
            const BatchState<double>& state)
        {
            pinocchio::Model pin_model = make_pinocchio_model(spec, options.free_floating_base);
            check_pinocchio_dimensions(model, pin_model, spec.name);
            const PinocchioTargets target = add_pinocchio_targets(model, pin_model, targets);
            pinocchio::Data data(pin_model);
            const PinocchioInputs in = pinocchio_inputs(model, pin_model, state);
            Eigen::Matrix<double, 6, Eigen::Dynamic> J
                = Eigen::Matrix<double, 6, Eigen::Dynamic>::Zero(6, pin_model.nv);
            const auto checksum = [&] { return checksum_matrix(J); };

            pinocchio_row(
                options, "JacobianTree",
                [&] { pinocchio::computeJointJacobians(pin_model, data, in.q); },
                [&] { return checksum_matrix(data.J); });
            pinocchio::forwardKinematics(pin_model, data, in.q);
            pinocchio_row(
                options, "JacobianTree-cached",
                [&] { pinocchio::computeJointJacobians(pin_model, data); },
                [&] { return checksum_matrix(data.J); });
            pinocchio_row(
                options, "BodyJac-L",
                [&] {
                    J.setZero();
                    pinocchio::computeJointJacobian(pin_model, data, in.q, target.body, J);
                },
                checksum);
            pinocchio_row(
                options, "BodyJac-W",
                [&] {
                    J.setZero();
                    pinocchio::computeFrameJacobian(pin_model, data, in.q, target.body_frame,
                        pinocchio::LOCAL_WORLD_ALIGNED, J);
                },
                checksum);
            for (const auto& [name, reference] : { std::pair { "FrameJac-L", pinocchio::LOCAL },
                     std::pair { "FrameJac-W", pinocchio::LOCAL_WORLD_ALIGNED } }) {
                pinocchio_row(
                    options, name,
                    [&, reference = reference] {
                        J.setZero();
                        pinocchio::computeFrameJacobian(
                            pin_model, data, in.q, target.frame, reference, J);
                    },
                    checksum);
            }

            pinocchio_row(
                options, "JacDotTree",
                [&] { pinocchio::computeJointJacobiansTimeVariation(pin_model, data, in.q, in.v); },
                [&] { return checksum_matrix(data.dJ); });
            for (const auto& [name, reference] : { std::pair { "BodyJacDot-L", pinocchio::LOCAL },
                     std::pair { "BodyJacDot-W", pinocchio::LOCAL_WORLD_ALIGNED } }) {
                pinocchio_row(
                    options, name,
                    [&, reference = reference] {
                        pinocchio::computeJointJacobiansTimeVariation(pin_model, data, in.q, in.v);
                        J.setZero();
                        pinocchio::getJointJacobianTimeVariation(
                            pin_model, data, target.body, reference, J);
                    },
                    checksum);
            }
            for (const auto& [name, reference] : { std::pair { "FrameJacDot-L", pinocchio::LOCAL },
                     std::pair { "FrameJacDot-W", pinocchio::LOCAL_WORLD_ALIGNED } }) {
                pinocchio_row(
                    options, name,
                    [&, reference = reference] {
                        pinocchio::computeJointJacobiansTimeVariation(pin_model, data, in.q, in.v);
                        pinocchio::updateFramePlacements(pin_model, data);
                        J.setZero();
                        pinocchio::getFrameJacobianTimeVariation(
                            pin_model, data, target.frame, reference, J);
                    },
                    checksum);
            }
            pinocchio::computeJointJacobiansTimeVariation(pin_model, data, in.q, in.v);
            pinocchio::updateFramePlacements(pin_model, data);
            pinocchio_row(
                options, "BodyJacDot-L-cached",
                [&] {
                    J.setZero();
                    pinocchio::getJointJacobianTimeVariation(
                        pin_model, data, target.body, pinocchio::LOCAL, J);
                },
                checksum);
            pinocchio_row(
                options, "FrameJacDot-L-cached",
                [&] {
                    J.setZero();
                    pinocchio::getFrameJacobianTimeVariation(
                        pin_model, data, target.frame, pinocchio::LOCAL, J);
                },
                checksum);
        }

        // Pinocchio-<N>T: as cpu_loop_rows; the getters write straight into each robot's slot.
        void pinocchio_loop_rows(const Options& options, const ModelSpec& spec,
            const Model<double>& model, const KinematicsTargets& targets,
            const BatchState<double>& state)
        {
            if (!wants_loops("Pinocchio-loop")) {
                return;
            }
            pinocchio::Model pin_model = make_pinocchio_model(spec, options.free_floating_base);
            check_pinocchio_dimensions(model, pin_model, spec.name);
            const PinocchioTargets target = add_pinocchio_targets(model, pin_model, targets);
            const int robots = options.robots;
            const std::size_t count = static_cast<std::size_t>(robots);
            const std::size_t nv = static_cast<std::size_t>(pin_model.nv);
            const std::vector<PinocchioInputs> in
                = pinocchio_batch_inputs(model, pin_model, state, robots);
            std::vector<double> jacobian(6 * nv * count);
            using Jacobian = Eigen::Map<Eigen::Matrix<double, 6, Eigen::Dynamic>>;
            const auto out = [&](int r) {
                return Jacobian(
                    jacobian.data() + static_cast<std::size_t>(r) * 6 * nv, 6, pin_model.nv);
            };
            const auto checksum = [&] { return checksum_entries(jacobian.data(), 6 * nv); };
            const auto worker = [&] { return std::make_unique<pinocchio::Data>(pin_model); };
            const auto x
                = [&](int r) -> const PinocchioInputs& { return in[static_cast<std::size_t>(r)]; };

            loop_row(
                options, "Pinocchio-loop", "BodyJac-L", worker,
                [&](pinocchio::Data& d, int r) {
                    Jacobian J = out(r);
                    J.setZero();
                    pinocchio::computeJointJacobian(pin_model, d, x(r).q, target.body, J);
                },
                checksum);
            loop_row(
                options, "Pinocchio-loop", "BodyJac-W", worker,
                [&](pinocchio::Data& d, int r) {
                    Jacobian J = out(r);
                    J.setZero();
                    pinocchio::computeFrameJacobian(
                        pin_model, d, x(r).q, target.body_frame, pinocchio::LOCAL_WORLD_ALIGNED, J);
                },
                checksum);
            for (const auto& [name, reference] : { std::pair { "FrameJac-L", pinocchio::LOCAL },
                     std::pair { "FrameJac-W", pinocchio::LOCAL_WORLD_ALIGNED } }) {
                loop_row(
                    options, "Pinocchio-loop", name, worker,
                    [&, reference = reference](pinocchio::Data& d, int r) {
                        Jacobian J = out(r);
                        J.setZero();
                        pinocchio::computeFrameJacobian(
                            pin_model, d, x(r).q, target.frame, reference, J);
                    },
                    checksum);
            }

            // Every robot's poses in its own Data, as Articulus's JacobianTree loop keeps them.
            if (!report().wants("JacobianTree-cached")) {
                return;
            }
            std::vector<pinocchio::Data, Eigen::aligned_allocator<pinocchio::Data>> cache;
            cache.reserve(count);
            for (int r = 0; r < robots; ++r) {
                cache.emplace_back(pin_model);
                pinocchio::forwardKinematics(pin_model, cache.back(), x(r).q);
            }
            loop_row(
                options, "Pinocchio-loop", "JacobianTree-cached",
                [] { return std::make_unique<int>(0); },
                [&](int&, int r) {
                    pinocchio::computeJointJacobians(pin_model, cache[static_cast<std::size_t>(r)]);
                },
                [&] { return checksum_matrix(cache[0].J); });
        }
#endif

        template <class T>
        void run_model(const Options& options, const ModelSpec& spec,
            const Model<double>& model_double, const KinematicsTargets& targets,
            std::string_view pose)
        {
            const Model<T> model = model_double.template cast<T>();
            const BatchState<T> state = make_state(model, options.robots, pose);
            cpu_rows(options, model, targets, state);
            cpu_loop_rows(options, model, targets, state);
            simd_rows(options, model, targets, state);
#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
            if constexpr (std::is_same_v<T, double>) {
                if (want_pinocchio_rows<T>(options)) {
                    pinocchio_rows(options, spec, model, targets, state);
                    pinocchio_loop_rows(options, spec, model, targets, state);
                }
            }
#else
            (void)spec;
#endif
        }

    } // namespace

    void run_jacobian(const Options& options)
    {
        for_each_precision(options, [&](auto tag) {
            using T = typename decltype(tag)::type;
            for_each_model_pose(options,
                [&](const ModelSpec& spec, const Model<double>& model,
                    const KinematicsTargets& targets,
                    std::string_view pose) { run_model<T>(options, spec, model, targets, pose); });
        });
    }

} // namespace articulus::benchmarks
