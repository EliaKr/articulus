// jacobian: Jacobians and their time derivatives.
//
//   JacobianTree          every joint's Jacobian columns (poses cached; end-to-end from q)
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

#include "families.hpp"

#include "../support/checksum.hpp"
#include "../support/models.hpp"
#include "../support/pinocchio.hpp"
#include "../support/state.hpp"

#include <articulus/algorithm/jacobian.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/simd.hpp>

#include <algorithm>
#include <cstddef>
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
            const RobotInputs<T> input = first_robot(model, state);
            RobotInputs<T> in = input;
            const std::size_t nv = static_cast<std::size_t>(model.nv());
            std::vector<T> jacobian(6 * nv);
            const auto reset = [&] {
                std::copy(input.q.begin(), input.q.end(), in.q.begin());
                std::copy(input.v.begin(), input.v.end(), in.v.begin());
            };
            const auto checksum = [&] { return checksum_all(jacobian); };
            const T* q = in.q.data();
            const T* v = in.v.data();

            // JacobianTree's "compute" row reuses the poses (its end-to-end row starts from q).
            articulus::forward_kinematics(model, workspace, q);
            host_rows(
                options, "CPU", 1, "JacobianTree",
                [&] {
                    workspace.invalidate_jacobians();
                    articulus::compute_jacobians(model, workspace);
                },
                [&] {
                    reset();
                    articulus::compute_jacobians(model, workspace, q);
                },
                [&] {
                    return joint_cache_checksum(model, [&](int body, int column) {
                        return workspace.joint_columns(body)[column];
                    });
                });
            const auto query_rows = [&](const char* algorithm, auto&& query) {
                host_rows(
                    options, "CPU", 1, algorithm, query,
                    [&] {
                        reset();
                        query();
                    },
                    checksum);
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

            host_rows(
                options, "CPU", 1, "JacDotTree",
                [&] { articulus::compute_jacobians_time_derivative(model, workspace, q, v); },
                [&] {
                    reset();
                    articulus::compute_jacobians_time_derivative(model, workspace, q, v);
                },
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
        void simd_rows(const Options& options, const Model<T>& model,
            const KinematicsTargets& target, const BatchState<T>& state)
        {
            using articulus::ReferenceFrame;
            constexpr int Width = articulus::simd::native_width_v<T>;
            const int robots = options.robots;
            const std::size_t nv = static_cast<std::size_t>(model.nv());
            BatchState<T> work = state;
            articulus::simd::Workspace<T, Width> workspace(model, robots, options.threads);
            articulus::simd::BatchView<T, Width> view(model, workspace, work);
            articulus::simd::Batch<T, Width> batch(model, robots, options.threads);
            std::vector<T> jacobian(6 * nv * static_cast<std::size_t>(robots));
            const auto checksum = [&] {
                return checksum_entries(jacobian.data(), 6 * nv, static_cast<std::size_t>(robots));
            };
            const T* q = work.q.data();
            const T* v = work.v.data();

            articulus::simd::forward_kinematics(model, view);
            host_rows(
                options, "SIMD", robots, "JacobianTree",
                [&] {
                    workspace.invalidate_jacobians();
                    articulus::simd::compute_jacobians(model, workspace);
                },
                [&] {
                    batch.upload_state(state);
                    articulus::simd::compute_jacobians(model, batch);
                },
                [&] {
                    return joint_cache_checksum(model, [&](int body, int column) {
                        return workspace.joint_jacobian(body, column, 0);
                    });
                });
            const auto query_rows = [&](const char* algorithm, auto&& compute, auto&& end_to_end) {
                host_rows(
                    options, "SIMD", robots, algorithm, compute,
                    [&] {
                        batch.upload_state(state);
                        end_to_end();
                    },
                    checksum);
            };
            // From q, so the support-path FK is included, like the scalar and Pinocchio rows.
            for (const auto& [name, reference] : { std::pair { "BodyJac-L", ReferenceFrame::Local },
                     std::pair { "BodyJac-W", ReferenceFrame::LocalWorldAligned } }) {
                query_rows(
                    name,
                    [&, reference = reference] {
                        articulus::simd::body_jacobian(
                            model, workspace, q, target.body, jacobian.data(), reference);
                    },
                    [&, reference = reference] {
                        articulus::simd::body_jacobian(model, batch, target.body, reference);
                        batch.download_jacobian(jacobian);
                    });
            }
            for (const auto& [name, reference] :
                { std::pair { "FrameJac-L", ReferenceFrame::Local },
                    std::pair { "FrameJac-W", ReferenceFrame::LocalWorldAligned } }) {
                query_rows(
                    name,
                    [&, reference = reference] {
                        articulus::simd::frame_jacobian(
                            model, workspace, q, target.frame, jacobian.data(), reference);
                    },
                    [&, reference = reference] {
                        articulus::simd::frame_jacobian(model, batch, target.frame, reference);
                        batch.download_jacobian(jacobian);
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

            host_rows(
                options, "SIMD", robots, "JacDotTree",
                [&] { articulus::simd::compute_jacobians_time_derivative(model, workspace, q, v); },
                [&] {
                    batch.upload_state(state);
                    articulus::simd::compute_jacobians_time_derivative(model, batch);
                },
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
                query_rows(
                    name,
                    [&, reference = reference] {
                        articulus::simd::body_jacobian_time_derivative(
                            model, workspace, q, v, target.body, jacobian.data(), reference);
                    },
                    [&, reference = reference] {
                        articulus::simd::body_jacobian_time_derivative(
                            model, batch, target.body, jacobian.data(), reference);
                    });
            }
            for (const auto& [name, reference] :
                { std::pair { "FrameJacDot-L", ReferenceFrame::Local },
                    std::pair { "FrameJacDot-W", ReferenceFrame::LocalWorldAligned } }) {
                query_rows(
                    name,
                    [&, reference = reference] {
                        articulus::simd::frame_jacobian_time_derivative(
                            model, workspace, q, v, target.frame, jacobian.data(), reference);
                    },
                    [&, reference = reference] {
                        articulus::simd::frame_jacobian_time_derivative(
                            model, batch, target.frame, jacobian.data(), reference);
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
#endif

        template <class T>
        void run_model(const Options& options, const ModelSpec& spec,
            const Model<double>& model_double, const KinematicsTargets& targets,
            std::string_view pose)
        {
            const Model<T> model = model_double.template cast<T>();
            const BatchState<T> state = make_state(model, options.robots, pose);
            cpu_rows(options, model, targets, state);
            simd_rows(options, model, targets, state);
#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
            if constexpr (std::is_same_v<T, double>) {
                if (want_pinocchio_rows<T>(options)) {
                    pinocchio_rows(options, spec, model, targets, state);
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
