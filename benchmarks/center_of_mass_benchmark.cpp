#include "benchmark_assets.hpp"
#include "benchmark_common.hpp"

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
#include "benchmark_pinocchio.hpp"
#include <pinocchio/algorithm/center-of-mass.hpp>
#include <pinocchio/algorithm/centroidal.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#endif

#include <articulus/simd.hpp>

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

// Center of mass and the time derivatives of the Jacobians.
//
// Rows (all "compute" and, for the scalar and SIMD backends, "end-to-end"):
//   COM            center-of-mass position                      q
//   COM-state      position, velocity, classical acceleration   q, v, a
//   COM-Jac        3 x nv COM Jacobian                          q
//   COM-JacDot     3 x nv derivative of the COM Jacobian        q, v
//   BodyJacDot-L / -W   derivative of the target body's Jacobian (Local / LocalWorldAligned)
//   FrameJacDot-L / -W  the same for the target frame
//   JacDotTree     poses, velocities and the joint-column caches for every joint
// and the "-cached" compute-only rows (BodyJacDot-L-cached, FrameJacDot-L-cached,
// COM-JacDot-cached) that read the joint Jacobian and joint-rate caches that JacDotTree builds.
// Pinocchio has no single-target time-variation call, so its BodyJacDot / FrameJacDot rows are
// computeJointJacobiansTimeVariation (the whole tree) plus the getter, its COM-JacDot row is
// computeCentroidalMapTimeVariation (which also computes the angular rows), and its "-cached" rows
// are the getters alone; compare rows of the same kind only.
namespace
{

    using articulus::benchmarks::BenchmarkOptions;
    using articulus::benchmarks::KinematicsTargets;

    template <class T> struct InputState
    {
        std::vector<T> q, v, a;
    };

    template <class T>
    InputState<T> first_robot(
        const articulus::Model<T>& model, const articulus::BatchState<T>& state)
    {
        InputState<T> input { std::vector<T>(static_cast<std::size_t>(model.nq())),
            std::vector<T>(static_cast<std::size_t>(model.nv())),
            std::vector<T>(static_cast<std::size_t>(model.nv())) };
        for (int i = 0; i < model.nq(); ++i) {
            input.q[static_cast<std::size_t>(i)] = state.q_at(i)[0];
        }
        for (int i = 0; i < model.nv(); ++i) {
            input.v[static_cast<std::size_t>(i)] = state.v_at(i)[0];
            input.a[static_cast<std::size_t>(i)] = state.a_at(i)[0];
        }
        return input;
    }

    template <class T> double first_entry(const std::vector<T>& values)
    {
        return values.empty() ? 0.0 : static_cast<double>(values[0]);
    }

    template <class T> double vec_sum(const articulus::Vec3<T>& value)
    {
        return static_cast<double>(value.x + value.y + value.z);
    }

    // Sum of x + x^2 over the six components of every regular joint column of the joint-rate
    // cache (robot 0): the same set of entries as Pinocchio's data.dJ, which holds the world-frame
    // time derivative of every joint's columns.
    template <class T>
    double rate_cache_checksum(const articulus::Model<T>& model, const articulus::Workspace<T>& ws)
    {
        double sum = 0.0;
        for (int body = 1; body < model.num_bodies(); ++body) {
            if (model.v_index()[body] < 0) {
                continue;
            }
            for (int column = 0; column < model.joint_models()[body].nv(); ++column) {
                const auto& m = ws.joint_jacobian_rate[static_cast<std::size_t>(body) * 6 + column];
                for (const T x :
                    { m.angular.x, m.angular.y, m.angular.z, m.linear.x, m.linear.y, m.linear.z }) {
                    sum += static_cast<double>(x + x * x);
                }
            }
        }
        return sum;
    }

    template <class T, int Width>
    double rate_cache_checksum(
        const articulus::Model<T>& model, articulus::simd::Workspace<T, Width>& ws)
    {
        double sum = 0.0;
        for (int body = 1; body < model.num_bodies(); ++body) {
            if (model.v_index()[body] < 0) {
                continue;
            }
            for (int column = 0; column < model.joint_models()[body].nv(); ++column) {
                const auto& m
                    = ws.joint_jacobian_rate_data()[ws.joint_jacobian_index(body, column, 0)];
                for (const auto& lanes :
                    { m.angular.x, m.angular.y, m.angular.z, m.linear.x, m.linear.y, m.linear.z }) {
                    const double x = static_cast<double>(lanes.lane(0));
                    sum += x + x * x;
                }
            }
        }
        return sum;
    }

    // One host row: `compute` reads the workspace and the working state, `end_to_end` first
    // copies the state into the working buffers (scalar) or uploads it (SIMD). `checksum` reads
    // the outputs once after timing.
    template <class Compute, class EndToEnd, class Checksum>
    void host_row(const char* backend, int robots, const char* algorithm,
        const BenchmarkOptions& options, Compute compute, EndToEnd end_to_end, Checksum checksum)
    {
        double sink = 0.0;
        const double compute_ns
            = articulus::benchmarks::time_host(compute, options.warmup, options.iterations, sink);
        articulus::benchmarks::print_result(
            backend, robots, "compute", algorithm, compute_ns, checksum());
        const double end_to_end_ns = articulus::benchmarks::time_host(
            end_to_end, options.warmup, options.iterations, sink);
        articulus::benchmarks::print_result(
            backend, robots, "end-to-end", algorithm, end_to_end_ns, checksum());
    }

    template <class Compute, class Checksum>
    void compute_row(const char* backend, int robots, const char* algorithm,
        const BenchmarkOptions& options, Compute compute, Checksum checksum)
    {
        double sink = 0.0;
        const double compute_ns
            = articulus::benchmarks::time_host(compute, options.warmup, options.iterations, sink);
        articulus::benchmarks::print_result(
            backend, robots, "compute", algorithm, compute_ns, checksum());
    }

    template <class T>
    void benchmark_cpu(const BenchmarkOptions& options, const articulus::Model<T>& model,
        const KinematicsTargets& targets, std::string_view pose)
    {
        using articulus::ReferenceFrame;
        articulus::Workspace<T> workspace(model);
        // A one-robot state, like the Pinocchio rows: in the fixed state mode v and a depend on the
        // batch size, so this keeps the scalar and Pinocchio checksums comparable.
        articulus::BatchState<T> state(model, 1);
        articulus::benchmarks::fill_state(model, state, pose);
        const InputState<T> input = first_robot(model, state);
        InputState<T> work = input;
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        articulus::Vec3<T> com { }, vcom { }, acom { };
        std::vector<T> com_jacobian(3 * nv), com_derivative(3 * nv), jacobian(6 * nv);

        const auto reset = [&] { work = input; };
        const auto checksum_com = [&] { return vec_sum(com) + vec_sum(vcom) + vec_sum(acom); };

        host_row(
            "CPU", 1, "COM", options,
            [&] {
                articulus::center_of_mass(model, workspace, work.q.data(), &com);
                return vec_sum(com);
            },
            [&] {
                reset();
                articulus::center_of_mass(model, workspace, work.q.data(), &com);
                return vec_sum(com);
            },
            [&] { return vec_sum(com); });
        host_row(
            "CPU", 1, "COM-state", options,
            [&] {
                articulus::center_of_mass(model, workspace, work.q.data(), work.v.data(),
                    work.a.data(), &com, &vcom, &acom);
                return vec_sum(acom);
            },
            [&] {
                reset();
                articulus::center_of_mass(model, workspace, work.q.data(), work.v.data(),
                    work.a.data(), &com, &vcom, &acom);
                return vec_sum(acom);
            },
            checksum_com);
        host_row(
            "CPU", 1, "COM-Jac", options,
            [&] {
                articulus::center_of_mass_jacobian(
                    model, workspace, work.q.data(), com_jacobian.data());
                return first_entry(com_jacobian);
            },
            [&] {
                reset();
                articulus::center_of_mass_jacobian(
                    model, workspace, work.q.data(), com_jacobian.data());
                return first_entry(com_jacobian);
            },
            [&] { return articulus::benchmarks::checksum_entries(com_jacobian); });
        host_row(
            "CPU", 1, "COM-JacDot", options,
            [&] {
                articulus::center_of_mass_jacobian_time_derivative(
                    model, workspace, work.q.data(), work.v.data(), com_derivative.data());
                return first_entry(com_derivative);
            },
            [&] {
                reset();
                articulus::center_of_mass_jacobian_time_derivative(
                    model, workspace, work.q.data(), work.v.data(), com_derivative.data());
                return first_entry(com_derivative);
            },
            [&] { return articulus::benchmarks::checksum_entries(com_derivative); });

        const auto body_row = [&](const char* algorithm, ReferenceFrame reference) {
            host_row(
                "CPU", 1, algorithm, options,
                [&] {
                    articulus::body_jacobian_time_derivative(model, workspace, work.q.data(),
                        work.v.data(), targets.body, jacobian.data(), reference);
                    return first_entry(jacobian);
                },
                [&] {
                    reset();
                    articulus::body_jacobian_time_derivative(model, workspace, work.q.data(),
                        work.v.data(), targets.body, jacobian.data(), reference);
                    return first_entry(jacobian);
                },
                [&] { return articulus::benchmarks::checksum_entries(jacobian); });
        };
        const auto frame_row = [&](const char* algorithm, ReferenceFrame reference) {
            host_row(
                "CPU", 1, algorithm, options,
                [&] {
                    articulus::frame_jacobian_time_derivative(model, workspace, work.q.data(),
                        work.v.data(), targets.frame, jacobian.data(), reference);
                    return first_entry(jacobian);
                },
                [&] {
                    reset();
                    articulus::frame_jacobian_time_derivative(model, workspace, work.q.data(),
                        work.v.data(), targets.frame, jacobian.data(), reference);
                    return first_entry(jacobian);
                },
                [&] { return articulus::benchmarks::checksum_entries(jacobian); });
        };
        body_row("BodyJacDot-L", ReferenceFrame::Local);
        body_row("BodyJacDot-W", ReferenceFrame::LocalWorldAligned);
        frame_row("FrameJacDot-L", ReferenceFrame::Local);
        frame_row("FrameJacDot-W", ReferenceFrame::LocalWorldAligned);

        host_row(
            "CPU", 1, "JacDotTree", options,
            [&] {
                articulus::compute_jacobians_time_derivative(
                    model, workspace, work.q.data(), work.v.data());
                return static_cast<double>(workspace.joint_jacobian_rate.empty()
                        ? T(0)
                        : workspace.joint_jacobian_rate[0].angular.x);
            },
            [&] {
                reset();
                articulus::compute_jacobians_time_derivative(
                    model, workspace, work.q.data(), work.v.data());
                return static_cast<double>(workspace.joint_jacobian_rate.empty()
                        ? T(0)
                        : workspace.joint_jacobian_rate[0].angular.x);
            },
            [&] { return rate_cache_checksum(model, workspace); });

        // "-cached": poses, velocities and both joint caches are valid, so a query only applies
        // the target-dependent part (the support-path FK and velocity pass are not included).
        articulus::compute_jacobians_time_derivative(
            model, workspace, input.q.data(), input.v.data());
        compute_row(
            "CPU", 1, "BodyJacDot-L-cached", options,
            [&] {
                articulus::body_jacobian_time_derivative(
                    model, workspace, targets.body, jacobian.data(), ReferenceFrame::Local);
                return first_entry(jacobian);
            },
            [&] { return articulus::benchmarks::checksum_entries(jacobian); });
        compute_row(
            "CPU", 1, "FrameJacDot-L-cached", options,
            [&] {
                articulus::frame_jacobian_time_derivative(
                    model, workspace, targets.frame, jacobian.data(), ReferenceFrame::Local);
                return first_entry(jacobian);
            },
            [&] { return articulus::benchmarks::checksum_entries(jacobian); });
        compute_row(
            "CPU", 1, "COM-JacDot-cached", options,
            [&] {
                articulus::center_of_mass_jacobian_time_derivative(
                    model, workspace, com_derivative.data());
                return first_entry(com_derivative);
            },
            [&] { return articulus::benchmarks::checksum_entries(com_derivative); });
    }

    template <class T, int Width>
    void benchmark_simd(const BenchmarkOptions& options, const articulus::Model<T>& model,
        const KinematicsTargets& targets, std::string_view pose)
    {
        using articulus::ReferenceFrame;
        const int robots = options.robots;
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        const std::size_t batch_robots = static_cast<std::size_t>(robots);
        articulus::BatchState<T> source(model, robots);
        articulus::benchmarks::fill_state(model, source, pose);
        articulus::simd::Workspace<T, Width> workspace(model, robots, options.threads);
        articulus::simd::Batch<T, Width> batch(model, robots, options.threads);
        batch.upload_state(source);

        std::vector<articulus::Vec3<T>> com(batch_robots), vcom(batch_robots), acom(batch_robots);
        std::vector<T> com_jacobian(3 * nv * batch_robots), com_derivative(com_jacobian.size()),
            jacobian(6 * nv * batch_robots);
        const auto checksum_vectors = [&] {
            double sum = 0.0;
            for (std::size_t robot = 0; robot < batch_robots; ++robot) {
                sum += vec_sum(com[robot]) + vec_sum(vcom[robot]) + vec_sum(acom[robot]);
            }
            return sum;
        };
        const auto checksum_matrix = [&](const std::vector<T>& values, std::size_t rows) {
            return articulus::benchmarks::checksum_entries(values.data(), rows * nv, batch_robots);
        };
        const auto upload = [&] { batch.upload_state(source); };

        host_row(
            "SIMD", robots, "COM", options,
            [&] {
                articulus::simd::center_of_mass(model, workspace, source.q.data(), com.data());
                return vec_sum(com[0]);
            },
            [&] {
                upload();
                articulus::simd::center_of_mass(model, batch, com.data());
                return vec_sum(com[0]);
            },
            [&] {
                double sum = 0.0;
                for (const auto& value : com) {
                    sum += vec_sum(value);
                }
                return sum;
            });
        host_row(
            "SIMD", robots, "COM-state", options,
            [&] {
                articulus::simd::center_of_mass(model, workspace, source.q.data(), source.v.data(),
                    source.a.data(), com.data(), vcom.data(), acom.data());
                return vec_sum(acom[0]);
            },
            [&] {
                upload();
                articulus::simd::center_of_mass(model, batch, com.data(), vcom.data(), acom.data());
                return vec_sum(acom[0]);
            },
            checksum_vectors);
        host_row(
            "SIMD", robots, "COM-Jac", options,
            [&] {
                articulus::simd::center_of_mass_jacobian(
                    model, workspace, source.q.data(), com_jacobian.data());
                return first_entry(com_jacobian);
            },
            [&] {
                upload();
                articulus::simd::center_of_mass_jacobian(
                    model, batch.workspace(), batch.q_data(), com_jacobian.data());
                return first_entry(com_jacobian);
            },
            [&] { return checksum_matrix(com_jacobian, 3); });
        host_row(
            "SIMD", robots, "COM-JacDot", options,
            [&] {
                articulus::simd::center_of_mass_jacobian_time_derivative(
                    model, workspace, source.q.data(), source.v.data(), com_derivative.data());
                return first_entry(com_derivative);
            },
            [&] {
                upload();
                articulus::simd::center_of_mass_jacobian_time_derivative(model, batch.workspace(),
                    batch.q_data(), batch.v_data(), com_derivative.data());
                return first_entry(com_derivative);
            },
            [&] { return checksum_matrix(com_derivative, 3); });

        const auto body_row = [&](const char* algorithm, ReferenceFrame reference) {
            host_row(
                "SIMD", robots, algorithm, options,
                [&] {
                    articulus::simd::body_jacobian_time_derivative(model, workspace,
                        source.q.data(), source.v.data(), targets.body, jacobian.data(), reference);
                    return first_entry(jacobian);
                },
                [&] {
                    upload();
                    articulus::simd::body_jacobian_time_derivative(
                        model, batch, targets.body, jacobian.data(), reference);
                    return first_entry(jacobian);
                },
                [&] { return checksum_matrix(jacobian, 6); });
        };
        const auto frame_row = [&](const char* algorithm, ReferenceFrame reference) {
            host_row(
                "SIMD", robots, algorithm, options,
                [&] {
                    articulus::simd::frame_jacobian_time_derivative(model, workspace,
                        source.q.data(), source.v.data(), targets.frame, jacobian.data(),
                        reference);
                    return first_entry(jacobian);
                },
                [&] {
                    upload();
                    articulus::simd::frame_jacobian_time_derivative(
                        model, batch, targets.frame, jacobian.data(), reference);
                    return first_entry(jacobian);
                },
                [&] { return checksum_matrix(jacobian, 6); });
        };
        body_row("BodyJacDot-L", ReferenceFrame::Local);
        body_row("BodyJacDot-W", ReferenceFrame::LocalWorldAligned);
        frame_row("FrameJacDot-L", ReferenceFrame::Local);
        frame_row("FrameJacDot-W", ReferenceFrame::LocalWorldAligned);

        host_row(
            "SIMD", robots, "JacDotTree", options,
            [&] {
                articulus::simd::compute_jacobians_time_derivative(
                    model, workspace, source.q.data(), source.v.data());
                return static_cast<double>(
                    workspace.joint_jacobian_rate_data()[0].angular.x.lane(0));
            },
            [&] {
                upload();
                articulus::simd::compute_jacobians_time_derivative(model, batch);
                return static_cast<double>(
                    batch.workspace().joint_jacobian_rate_data()[0].angular.x.lane(0));
            },
            [&] { return rate_cache_checksum(model, workspace); });

        articulus::simd::compute_jacobians_time_derivative(
            model, workspace, source.q.data(), source.v.data());
        compute_row(
            "SIMD", robots, "BodyJacDot-L-cached", options,
            [&] {
                articulus::simd::body_jacobian_time_derivative(
                    model, workspace, targets.body, jacobian.data(), ReferenceFrame::Local);
                return first_entry(jacobian);
            },
            [&] { return checksum_matrix(jacobian, 6); });
        compute_row(
            "SIMD", robots, "FrameJacDot-L-cached", options,
            [&] {
                articulus::simd::frame_jacobian_time_derivative(
                    model, workspace, targets.frame, jacobian.data(), ReferenceFrame::Local);
                return first_entry(jacobian);
            },
            [&] { return checksum_matrix(jacobian, 6); });
        compute_row(
            "SIMD", robots, "COM-JacDot-cached", options,
            [&] {
                articulus::simd::center_of_mass_jacobian_time_derivative(
                    model, workspace, com_derivative.data());
                return first_entry(com_derivative);
            },
            [&] { return checksum_matrix(com_derivative, 3); });
    }

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
    struct PinocchioTargets
    {
        pinocchio::JointIndex body { };
        pinocchio::FrameIndex frame { };
    };

    // Same body and tool frame as add_benchmark_targets() gives the Articulus model.
    PinocchioTargets add_pinocchio_targets(const articulus::Model<double>& model,
        pinocchio::Model& pinocchio_model, const KinematicsTargets& targets)
    {
        const std::string& name = model.joint_info()[targets.body].name;
        const pinocchio::JointIndex body = pinocchio_model.getJointId(name);
        if (body == 0 || body >= static_cast<pinocchio::JointIndex>(pinocchio_model.njoints)) {
            throw std::runtime_error("Could not map benchmark body to Pinocchio: " + name);
        }
        const pinocchio::SE3 frame_pose(
            Eigen::AngleAxisd(0.18, Eigen::Vector3d::UnitZ()).toRotationMatrix(),
            Eigen::Vector3d(0.12, -0.04, 0.08));
        const pinocchio::FrameIndex frame = pinocchio_model.addFrame(
            pinocchio::Frame("articulus_benchmark_tool", body, frame_pose, pinocchio::OP_FRAME));
        return { body, frame };
    }

    // `checksum` reads the output once after timing, like the Articulus rows (the accumulated
    // return values of the timing loop are not comparable across backends).
    template <class Function, class Checksum>
    void pinocchio_row(const BenchmarkOptions& options, const char* algorithm, Function function,
        Checksum checksum)
    {
        double sink = 0.0;
        const double time = articulus::benchmarks::time_host(
            std::move(function), options.warmup, options.iterations, sink);
        articulus::benchmarks::print_result("Pinocchio", 1, "compute", algorithm, time, checksum());
    }

    void benchmark_pinocchio(const BenchmarkOptions& options, const char* label,
        const articulus::Model<double>& articulus_model, const pinocchio::Model& pinocchio_model,
        const PinocchioTargets& targets, std::string_view pose)
    {
        articulus::benchmarks::check_pinocchio_dimensions(articulus_model, pinocchio_model, label);
        pinocchio::Data data(pinocchio_model);
        articulus::BatchState<double> source(articulus_model, 1);
        articulus::benchmarks::fill_state(articulus_model, source, pose);
        Eigen::VectorXd q(pinocchio_model.nq), v(pinocchio_model.nv), a(pinocchio_model.nv),
            tau(pinocchio_model.nv);
        articulus::benchmarks::copy_state_to_pinocchio(
            articulus_model, pinocchio_model, source, q, v, a, tau);
        Eigen::Matrix<double, 6, Eigen::Dynamic> dJ
            = Eigen::Matrix<double, 6, Eigen::Dynamic>::Zero(6, pinocchio_model.nv);

        std::cout << "\n"
                  << label << " [pose=" << pose << "] (" << pinocchio_model.nv << " DoF, "
                  << pinocchio_model.njoints << " joints including universe)\n"
                  << "backend      robots    algorithm           mode       time\n";
        const double mass = pinocchio::computeTotalMass(pinocchio_model);
        const auto matrix_checksum = [](const Eigen::MatrixXd& matrix) {
            return articulus::benchmarks::checksum_entries(matrix);
        };
        pinocchio_row(
            options, "COM",
            [&] {
                pinocchio::centerOfMass(pinocchio_model, data, q, false);
                return data.com[0].sum();
            },
            [&] { return data.com[0].sum(); });
        pinocchio_row(
            options, "COM-state",
            [&] {
                pinocchio::centerOfMass(pinocchio_model, data, q, v, a, false);
                return data.com[0].sum() + data.vcom[0].sum() + data.acom[0].sum();
            },
            [&] { return data.com[0].sum() + data.vcom[0].sum() + data.acom[0].sum(); });
        pinocchio_row(
            options, "COM-Jac",
            [&] {
                pinocchio::jacobianCenterOfMass(pinocchio_model, data, q, false);
                return data.Jcom(0, 0);
            },
            [&] { return matrix_checksum(data.Jcom); });
        // The centroidal map's linear rows are M times the COM Jacobian.
        pinocchio_row(
            options, "COM-JacDot",
            [&] {
                pinocchio::computeCentroidalMapTimeVariation(pinocchio_model, data, q, v);
                return data.dAg(0, 0);
            },
            [&] { return matrix_checksum(data.dAg.topRows<3>() / mass); });
        pinocchio_row(
            options, "JacDotTree",
            [&] {
                pinocchio::computeJointJacobiansTimeVariation(pinocchio_model, data, q, v);
                return data.dJ(0, 0);
            },
            [&] { return matrix_checksum(data.dJ); });
        const auto body_row = [&](const char* algorithm, pinocchio::ReferenceFrame reference) {
            pinocchio_row(
                options, algorithm,
                [&] {
                    pinocchio::computeJointJacobiansTimeVariation(pinocchio_model, data, q, v);
                    dJ.setZero();
                    pinocchio::getJointJacobianTimeVariation(
                        pinocchio_model, data, targets.body, reference, dJ);
                    return dJ(3, 0);
                },
                [&] { return matrix_checksum(dJ); });
        };
        const auto frame_row = [&](const char* algorithm, pinocchio::ReferenceFrame reference) {
            pinocchio_row(
                options, algorithm,
                [&] {
                    pinocchio::computeJointJacobiansTimeVariation(pinocchio_model, data, q, v);
                    pinocchio::updateFramePlacements(pinocchio_model, data);
                    dJ.setZero();
                    pinocchio::getFrameJacobianTimeVariation(
                        pinocchio_model, data, targets.frame, reference, dJ);
                    return dJ(3, 0);
                },
                [&] { return matrix_checksum(dJ); });
        };
        body_row("BodyJacDot-L", pinocchio::LOCAL);
        body_row("BodyJacDot-W", pinocchio::LOCAL_WORLD_ALIGNED);
        frame_row("FrameJacDot-L", pinocchio::LOCAL);
        frame_row("FrameJacDot-W", pinocchio::LOCAL_WORLD_ALIGNED);

        // "-cached": the tree is already computed, only the getter runs.
        pinocchio::computeJointJacobiansTimeVariation(pinocchio_model, data, q, v);
        pinocchio::updateFramePlacements(pinocchio_model, data);
        pinocchio_row(
            options, "BodyJacDot-L-cached",
            [&] {
                dJ.setZero();
                pinocchio::getJointJacobianTimeVariation(
                    pinocchio_model, data, targets.body, pinocchio::LOCAL, dJ);
                return dJ(3, 0);
            },
            [&] { return matrix_checksum(dJ); });
        pinocchio_row(
            options, "FrameJacDot-L-cached",
            [&] {
                dJ.setZero();
                pinocchio::getFrameJacobianTimeVariation(
                    pinocchio_model, data, targets.frame, pinocchio::LOCAL, dJ);
                return dJ(3, 0);
            },
            [&] { return matrix_checksum(dJ); });
    }
#endif

    template <class T>
    void run_model(const BenchmarkOptions& options, const char* label,
        articulus::Model<T> model, std::string_view pose
#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
        ,
        pinocchio::Model* pinocchio_model
#endif
    )
    {
        const KinematicsTargets targets = articulus::benchmarks::add_benchmark_targets(model);
        articulus::benchmarks::print_model_header(label, model, pose);
        benchmark_cpu(options, model, targets, pose);
        benchmark_simd<T, articulus::simd::native_width_v<T>>(
            options, model, targets, pose);
#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
        // Pinocchio keeps mimic joints independent, so there is no matching row.
        if constexpr (std::is_same_v<T, double>) {
            if (pinocchio_model == nullptr || options.constrain_mimic) {
                return;
            }
            const PinocchioTargets pin_targets
                = add_pinocchio_targets(model, *pinocchio_model, targets);
            constexpr std::string_view articulus_prefix = "Articulus ";
            std::string_view model_name = label;
            if (model_name.starts_with(articulus_prefix)) {
                model_name.remove_prefix(articulus_prefix.size());
            }
            const std::string pinocchio_label = "Pinocchio " + std::string(model_name);
            benchmark_pinocchio(
                options, pinocchio_label.c_str(), model, *pinocchio_model, pin_targets, pose);
        }
#else
        (void)label;
#endif
    }

    template <class T> void run_arm_precision(const BenchmarkOptions& options)
    {
        const auto model = articulus::benchmarks::make_arm_model<T>();
        for (const std::string_view pose : articulus::benchmarks::selected_poses(options, false)) {
#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
            auto pinocchio_model = articulus::benchmarks::make_pinocchio_arm_model();
            run_model(options, "Articulus 7-DoF arm", model, pose, &pinocchio_model);
#else
            run_model(options, "Articulus 7-DoF arm", model, pose);
#endif
        }
    }

    template <class T> void run_urdf_asset_precision(
        const BenchmarkOptions& options, const articulus::benchmarks::UrdfAsset& asset)
    {
#if defined(ARTICULUS_BENCHMARK_HAS_URDF)
        const auto model = articulus::benchmarks::load_urdf_asset_as<T>(
            asset, options.merge_fixed_joints, options.free_floating_base, options.constrain_mimic);
        const std::string label = "Articulus " + std::string(asset.name);
        for (const std::string_view pose :
            articulus::benchmarks::selected_poses(options, asset.name == "go2")) {
#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
            auto pinocchio_model = articulus::benchmarks::make_pinocchio_urdf_model(
                articulus::benchmarks::urdf_asset_path(asset), options.free_floating_base);
            run_model(options, label.c_str(), model, pose, &pinocchio_model);
#else
            run_model(options, label.c_str(), model, pose);
#endif
        }
#else
        (void)options;
        (void)asset;
        throw std::runtime_error(
            "URDF benchmark is unavailable; configure with ARTICULUS_BUILD_URDF=ON");
#endif
    }

    void run_arm(const BenchmarkOptions& options)
    {
        articulus::benchmarks::dispatch_precision(options, [&](auto tag) {
            using T = typename decltype(tag)::type;
            run_arm_precision<T>(options);
        });
    }

    void run_urdf_asset(
        const BenchmarkOptions& options, const articulus::benchmarks::UrdfAsset& asset)
    {
        articulus::benchmarks::dispatch_precision(options, [&](auto tag) {
            using T = typename decltype(tag)::type;
            run_urdf_asset_precision<T>(options, asset);
        });
    }

} // namespace

int main(int argc, char** argv)
{
    try {
        const BenchmarkOptions options = articulus::benchmarks::parse_options(argc, argv);
        if (articulus::benchmarks::requests_arm(options)) {
            run_arm(options);
        }
        for (const auto& asset : articulus::benchmarks::urdf_assets) {
            if (!articulus::benchmarks::requests_model(options, asset.name)) {
                continue;
            }
#if defined(ARTICULUS_BENCHMARK_HAS_URDF)
            run_urdf_asset(options, asset);
#else
            if (options.model == asset.name) {
                throw std::runtime_error(
                    "URDF benchmark is unavailable; configure with ARTICULUS_BUILD_URDF=ON");
            }
#endif
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
