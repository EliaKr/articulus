// kinematics: poses, velocities and accelerations of the target body and frame.
//
//   FK              body poses                  FramePose       frame poses (poses cached)
//   FK+Frames       body and frame poses        BodyVel         body velocities
//   FrameVelAll     every frame's velocity      FrameVelTarget  the target frame's velocity
//   BodyAcc         body accelerations          FrameAccAll     every frame's acceleration
//   FrameAccTarget  the target frame's acceleration
//
// The *All and *Target rows reuse the body velocities/accelerations already computed. Every
// checksum covers the target body's and/or frame's result, which Pinocchio computes too.
//
// With several --threads, CPU-<N>T and Pinocchio-<N>T run the scalar algorithms over the batch
// (rows.hpp loop_row; "compute" only). The rows from the inputs give each worker its own
// workspace and copy every robot's results to its slot of a batch array, as the dense loops do.
// The rows on cached kinematics (FramePose, FrameVel*, FrameAcc*) need every robot's own cache,
// as the SIMD rows read theirs from the batch workspace: they keep one workspace (Pinocchio: one
// pinocchio::Data) per robot, filled before timing, and leave their results in it.

#include "families.hpp"
#include "rows.hpp"

#include "../support/checksum.hpp"
#include "../support/models.hpp"
#include "../support/pinocchio.hpp"
#include "../support/state.hpp"

#include <articulus/algorithm/kinematics.hpp>
#include <articulus/simd.hpp>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <string_view>
#include <vector>

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#endif

namespace articulus::benchmarks
{
    namespace
    {

        template <class T>
        void cpu_rows(const Options& options, const Model<T>& model,
            const KinematicsTargets& target, const BatchState<T>& state)
        {
            Workspace<T> workspace(model);
            const RobotInputs<T> in = first_robot(model, state);
            SpatialMotion<T> target_motion { };
            const auto body = static_cast<std::size_t>(target.body);
            const auto frame = static_cast<std::size_t>(target.frame);
            const T* q = in.q.data();
            const T* v = in.v.data();
            const T* a = in.a.data();

            host_row(
                options, "CPU", 1, "compute", "FK",
                [&] { articulus::forward_kinematics(model, workspace, q); },
                [&] { return pose_checksum(workspace.pose[body]); });

            articulus::forward_kinematics(model, workspace, q);
            host_row(
                options, "CPU", 1, "compute", "FramePose",
                [&] { articulus::update_frames(model, workspace); },
                [&] { return pose_checksum(workspace.frame_pose[frame]); });

            host_row(
                options, "CPU", 1, "compute", "FK+Frames",
                [&] { articulus::forward_frame_kinematics(model, workspace, q); },
                [&] {
                    return pose_checksum(workspace.pose[body])
                        + pose_checksum(workspace.frame_pose[frame]);
                });

            host_row(
                options, "CPU", 1, "compute", "BodyVel",
                [&] { articulus::forward_velocities(model, workspace, q, v); },
                [&] { return motion_checksum(workspace.v[body]); });

            articulus::forward_velocities(model, workspace, q, v);
            host_row(
                options, "CPU", 1, "compute", "FrameVelAll",
                [&] { articulus::update_frame_velocities(model, workspace); },
                [&] { return motion_checksum(workspace.frame_v[frame]); });

            const auto target_velocity = [&] {
                target_motion = articulus::frame_velocity(model, workspace, target.frame);
            };
            host_row(options, "CPU", 1, "compute", "FrameVelTarget", target_velocity,
                [&] { return motion_checksum(target_motion); });

            host_row(
                options, "CPU", 1, "compute", "BodyAcc",
                [&] { articulus::forward_accelerations(model, workspace, q, v, a); },
                [&] { return motion_checksum(workspace.a[body]); });

            articulus::forward_accelerations(model, workspace, q, v, a);
            host_row(
                options, "CPU", 1, "compute", "FrameAccAll",
                [&] { articulus::update_frame_accelerations(model, workspace); },
                [&] { return motion_checksum(workspace.frame_a[frame]); });

            const auto target_acceleration = [&] {
                target_motion = articulus::frame_acceleration(model, workspace, target.frame);
            };
            host_row(options, "CPU", 1, "compute", "FrameAccTarget", target_acceleration,
                [&] { return motion_checksum(target_motion); });
        }

        template <class T>
        void cpu_loop_rows(const Options& options, const Model<T>& model,
            const KinematicsTargets& target, const BatchState<T>& state)
        {
            if (!wants_loops("CPU-loop")) {
                return;
            }
            const int robots = options.robots;
            const std::size_t count = static_cast<std::size_t>(robots);
            const std::size_t nq = static_cast<std::size_t>(model.nq());
            const std::size_t nv = static_cast<std::size_t>(model.nv());
            const std::size_t bodies = static_cast<std::size_t>(model.num_bodies());
            const std::size_t frames = static_cast<std::size_t>(model.num_frames());
            const RobotInputs<T> in = pack_robots(model, state, robots);
            const auto q = [&](int r) { return in.q.data() + static_cast<std::size_t>(r) * nq; };
            const auto v = [&](int r) { return in.v.data() + static_cast<std::size_t>(r) * nv; };
            const auto a = [&](int r) { return in.a.data() + static_cast<std::size_t>(r) * nv; };
            std::vector<SE3<T>> body_poses(bodies * count), frame_poses(frames * count);
            std::vector<SpatialMotion<T>> body_motions(bodies * count);
            const auto worker = [&] { return std::make_unique<Workspace<T>>(model); };
            const auto at = [](auto& values, std::size_t per_robot, int r) {
                return values.data() + static_cast<std::size_t>(r) * per_robot;
            };
            // Robot 0's target body and frame in the batch arrays.
            const auto body = static_cast<std::size_t>(target.body);
            const auto frame = static_cast<std::size_t>(target.frame);

            loop_row(
                options, "CPU-loop", "FK", worker,
                [&](Workspace<T>& ws, int r) {
                    articulus::forward_kinematics(model, ws, q(r), at(body_poses, bodies, r));
                },
                [&] { return pose_checksum(body_poses[body]); });
            loop_row(
                options, "CPU-loop", "FK+Frames", worker,
                [&](Workspace<T>& ws, int r) {
                    articulus::forward_frame_kinematics(
                        model, ws, q(r), at(body_poses, bodies, r), at(frame_poses, frames, r));
                },
                [&] {
                    return pose_checksum(body_poses[body]) + pose_checksum(frame_poses[frame]);
                });
            loop_row(
                options, "CPU-loop", "BodyVel", worker,
                [&](Workspace<T>& ws, int r) {
                    articulus::forward_velocities(
                        model, ws, q(r), v(r), at(body_motions, bodies, r));
                },
                [&] { return motion_checksum(body_motions[body]); });
            loop_row(
                options, "CPU-loop", "BodyAcc", worker,
                [&](Workspace<T>& ws, int r) {
                    articulus::forward_accelerations(
                        model, ws, q(r), v(r), a(r), at(body_motions, bodies, r));
                },
                [&] { return motion_checksum(body_motions[body]); });

            // The queries on cached kinematics: each robot's poses, velocities and accelerations
            // in its own workspace (the workers hold nothing).
            if (!wants_any({ "FramePose", "FrameVelAll", "FrameVelTarget", "FrameAccAll",
                    "FrameAccTarget" })) {
                return;
            }
            std::vector<std::unique_ptr<Workspace<T>>> cache;
            cache.reserve(count);
            for (int r = 0; r < robots; ++r) {
                cache.push_back(std::make_unique<Workspace<T>>(model));
                articulus::forward_accelerations(model, *cache.back(), q(r), v(r), a(r));
            }
            std::vector<SpatialMotion<T>> target_motion(count);
            const auto none = [] { return std::make_unique<int>(0); };
            const auto robot
                = [&](int r) -> Workspace<T>& { return *cache[static_cast<std::size_t>(r)]; };
            loop_row(
                options, "CPU-loop", "FramePose", none,
                [&](int&, int r) { articulus::update_frames(model, robot(r)); },
                [&] { return pose_checksum(cache[0]->frame_pose[frame]); });
            loop_row(
                options, "CPU-loop", "FrameVelAll", none,
                [&](int&, int r) { articulus::update_frame_velocities(model, robot(r)); },
                [&] { return motion_checksum(cache[0]->frame_v[frame]); });
            loop_row(
                options, "CPU-loop", "FrameVelTarget", none,
                [&](int&, int r) {
                    target_motion[static_cast<std::size_t>(r)]
                        = articulus::frame_velocity(model, robot(r), target.frame);
                },
                [&] { return motion_checksum(target_motion[0]); });
            loop_row(
                options, "CPU-loop", "FrameAccAll", none,
                [&](int&, int r) { articulus::update_frame_accelerations(model, robot(r)); },
                [&] { return motion_checksum(cache[0]->frame_a[frame]); });
            loop_row(
                options, "CPU-loop", "FrameAccTarget", none,
                [&](int&, int r) {
                    target_motion[static_cast<std::size_t>(r)]
                        = articulus::frame_acceleration(model, robot(r), target.frame);
                },
                [&] { return motion_checksum(target_motion[0]); });
        }

        template <class T>
        void simd_rows(const Options& options, const Model<T>& model,
            const KinematicsTargets& target, const BatchState<T>& state)
        {
            if (!report().wants_backend("SIMD")) {
                return;
            }
            constexpr int Width = articulus::simd::native_width_v<T>;
            const int robots = options.robots;
            BatchState<T> work = state;
            articulus::simd::Workspace<T, Width> workspace(model, robots, options.threads);
            articulus::simd::BatchView<T, Width> view(model, workspace, work);
            const auto& ws = view.workspace();

            host_row(
                options, "SIMD", robots, "compute", "FK",
                [&] { articulus::simd::forward_kinematics(model, view); },
                [&] { return pose_checksum(ws.body_pose(target.body, 0)); });

            articulus::simd::forward_kinematics(model, view);
            host_row(
                options, "SIMD", robots, "compute", "FramePose",
                [&] { articulus::simd::update_frames(model, view); },
                [&] { return pose_checksum(ws.frame_pose(target.frame, 0)); });

            host_row(
                options, "SIMD", robots, "compute", "FK+Frames",
                [&] { articulus::simd::forward_frame_kinematics(model, view); },
                [&] {
                    return pose_checksum(ws.body_pose(target.body, 0))
                        + pose_checksum(ws.frame_pose(target.frame, 0));
                });

            host_row(
                options, "SIMD", robots, "compute", "BodyVel",
                [&] { articulus::simd::forward_velocities(model, view); },
                [&] { return motion_checksum(ws.body_velocity(target.body, 0)); });

            articulus::simd::forward_velocities(model, view);
            host_row(
                options, "SIMD", robots, "compute", "FrameVelAll",
                [&] { articulus::simd::update_frame_velocities(model, view); },
                [&] { return motion_checksum(ws.frame_velocity(target.frame, 0)); });

            host_row(
                options, "SIMD", robots, "compute", "FrameVelTarget",
                [&] { articulus::simd::frame_velocity(model, view, target.frame); },
                [&] { return motion_checksum(ws.frame_velocity(target.frame, 0)); });

            host_row(
                options, "SIMD", robots, "compute", "BodyAcc",
                [&] { articulus::simd::forward_accelerations(model, view); },
                [&] { return motion_checksum(ws.body_acceleration(target.body, 0)); });

            articulus::simd::forward_accelerations(model, view);
            host_row(
                options, "SIMD", robots, "compute", "FrameAccAll",
                [&] { articulus::simd::update_frame_accelerations(model, view); },
                [&] { return motion_checksum(ws.frame_acceleration(target.frame, 0)); });

            host_row(
                options, "SIMD", robots, "compute", "FrameAccTarget",
                [&] { articulus::simd::frame_acceleration(model, view, target.frame); },
                [&] { return motion_checksum(ws.frame_acceleration(target.frame, 0)); });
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
            pinocchio::Motion target_motion = pinocchio::Motion::Zero();

            pinocchio_row(
                options, "FK", [&] { pinocchio::forwardKinematics(pin_model, data, in.q); },
                [&] { return pinocchio_pose_checksum(data.oMi[target.body]); });
            pinocchio::forwardKinematics(pin_model, data, in.q);
            pinocchio_row(
                options, "FramePose", [&] { pinocchio::updateFramePlacements(pin_model, data); },
                [&] { return pinocchio_pose_checksum(data.oMf[target.frame]); });
            pinocchio_row(
                options, "FK+Frames",
                [&] { pinocchio::framesForwardKinematics(pin_model, data, in.q); },
                [&] {
                    return pinocchio_pose_checksum(data.oMi[target.body])
                        + pinocchio_pose_checksum(data.oMf[target.frame]);
                });
            pinocchio_row(
                options, "BodyVel",
                [&] { pinocchio::forwardKinematics(pin_model, data, in.q, in.v); },
                [&] { return pinocchio_motion_checksum(data.v[target.body]); });
            pinocchio::forwardKinematics(pin_model, data, in.q, in.v);
            pinocchio_row(
                options, "FrameVelTarget",
                [&] {
                    target_motion = pinocchio::getFrameVelocity(
                        pin_model, data, target.frame, pinocchio::LOCAL);
                },
                [&] { return pinocchio_motion_checksum(target_motion); });
            pinocchio_row(
                options, "BodyAcc",
                [&] { pinocchio::forwardKinematics(pin_model, data, in.q, in.v, in.a); },
                [&] { return pinocchio_motion_checksum(data.a[target.body]); });
            pinocchio::forwardKinematics(pin_model, data, in.q, in.v, in.a);
            pinocchio_row(
                options, "FrameAccTarget",
                [&] {
                    target_motion = pinocchio::getFrameAcceleration(
                        pin_model, data, target.frame, pinocchio::LOCAL);
                },
                [&] { return pinocchio_motion_checksum(target_motion); });
        }

        // Pinocchio-<N>T: as cpu_loop_rows, the results copied out of each worker's Data for the
        // rows from the inputs, and one Data per robot for the queries on cached kinematics.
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
            const std::size_t joints = static_cast<std::size_t>(pin_model.njoints);
            const std::size_t frames = static_cast<std::size_t>(pin_model.nframes);
            const std::vector<PinocchioInputs> in
                = pinocchio_batch_inputs(model, pin_model, state, robots);
            const auto x
                = [&](int r) -> const PinocchioInputs& { return in[static_cast<std::size_t>(r)]; };
            using Poses = std::vector<pinocchio::SE3, Eigen::aligned_allocator<pinocchio::SE3>>;
            using Motions
                = std::vector<pinocchio::Motion, Eigen::aligned_allocator<pinocchio::Motion>>;
            Poses joint_poses(joints * count), frame_poses(frames * count);
            Motions joint_motions(joints * count);
            const auto worker = [&] { return std::make_unique<pinocchio::Data>(pin_model); };
            const auto store = [](const auto& source, auto& destination, int r) {
                std::copy(source.begin(), source.end(),
                    destination.begin() + static_cast<std::ptrdiff_t>(r) * source.size());
            };
            const auto body = static_cast<std::size_t>(target.body);
            const auto frame = static_cast<std::size_t>(target.frame);

            loop_row(
                options, "Pinocchio-loop", "FK", worker,
                [&](pinocchio::Data& d, int r) {
                    pinocchio::forwardKinematics(pin_model, d, x(r).q);
                    store(d.oMi, joint_poses, r);
                },
                [&] { return pinocchio_pose_checksum(joint_poses[body]); });
            loop_row(
                options, "Pinocchio-loop", "FK+Frames", worker,
                [&](pinocchio::Data& d, int r) {
                    pinocchio::framesForwardKinematics(pin_model, d, x(r).q);
                    store(d.oMi, joint_poses, r);
                    store(d.oMf, frame_poses, r);
                },
                [&] {
                    return pinocchio_pose_checksum(joint_poses[body])
                        + pinocchio_pose_checksum(frame_poses[frame]);
                });
            loop_row(
                options, "Pinocchio-loop", "BodyVel", worker,
                [&](pinocchio::Data& d, int r) {
                    pinocchio::forwardKinematics(pin_model, d, x(r).q, x(r).v);
                    store(d.v, joint_motions, r);
                },
                [&] { return pinocchio_motion_checksum(joint_motions[body]); });
            loop_row(
                options, "Pinocchio-loop", "BodyAcc", worker,
                [&](pinocchio::Data& d, int r) {
                    pinocchio::forwardKinematics(pin_model, d, x(r).q, x(r).v, x(r).a);
                    store(d.a, joint_motions, r);
                },
                [&] { return pinocchio_motion_checksum(joint_motions[body]); });

            if (!wants_any({ "FramePose", "FrameVelTarget", "FrameAccTarget" })) {
                return;
            }
            std::vector<pinocchio::Data, Eigen::aligned_allocator<pinocchio::Data>> cache;
            cache.reserve(count);
            for (int r = 0; r < robots; ++r) {
                cache.emplace_back(pin_model);
                pinocchio::forwardKinematics(pin_model, cache.back(), x(r).q, x(r).v, x(r).a);
            }
            Motions target_motion(count);
            const auto none = [] { return std::make_unique<int>(0); };
            const auto robot
                = [&](int r) -> pinocchio::Data& { return cache[static_cast<std::size_t>(r)]; };
            loop_row(
                options, "Pinocchio-loop", "FramePose", none,
                [&](int&, int r) { pinocchio::updateFramePlacements(pin_model, robot(r)); },
                [&] { return pinocchio_pose_checksum(cache[0].oMf[target.frame]); });
            loop_row(
                options, "Pinocchio-loop", "FrameVelTarget", none,
                [&](int&, int r) {
                    target_motion[static_cast<std::size_t>(r)] = pinocchio::getFrameVelocity(
                        pin_model, robot(r), target.frame, pinocchio::LOCAL);
                },
                [&] { return pinocchio_motion_checksum(target_motion[0]); });
            loop_row(
                options, "Pinocchio-loop", "FrameAccTarget", none,
                [&](int&, int r) {
                    target_motion[static_cast<std::size_t>(r)] = pinocchio::getFrameAcceleration(
                        pin_model, robot(r), target.frame, pinocchio::LOCAL);
                },
                [&] { return pinocchio_motion_checksum(target_motion[0]); });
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

    void run_kinematics(const Options& options)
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
