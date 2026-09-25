#include "common.hpp"

#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/mass_matrix_inverse.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>

#include <random>

namespace articulus_py
{

    namespace
    {

        using articulus::ReferenceFrame;

        template <class T> using Model = PyModel<T>;
        template <class T> using Workspace = PyWorkspace<T>;

        template <class T> void check_q(const Model<T>& m, const In1<T>& q)
        {
            check_size(q, static_cast<std::size_t>(m.model.nq()), "q");
        }
        template <class T> void check_v(const Model<T>& m, const In1<T>& v, const char* name = "v")
        {
            check_size(v, static_cast<std::size_t>(m.model.nv()), name);
        }

        template <class T> std::size_t bodies(const Model<T>& m)
        {
            return static_cast<std::size_t>(m.model.num_bodies());
        }
        template <class T> std::size_t frames(const Model<T>& m)
        {
            return static_cast<std::size_t>(m.model.num_frames());
        }
        template <class T> std::size_t nv(const Model<T>& m)
        {
            return static_cast<std::size_t>(m.model.nv());
        }

        // One body-local wrench (moment; force) per body, or none.
        template <class T> struct ExternalForces
        {
            std::vector<articulus::SpatialForce<T>> values;
            const articulus::SpatialForce<T>* data { nullptr };

            ExternalForces(const Model<T>& m, const std::optional<In2<T>>& array)
            {
                if (!array) {
                    return;
                }
                require(array->shape(0) == bodies(m) && array->shape(1) == 6,
                    "external_forces must have shape (num_bodies, 6): moment then force per body");
                values.resize(bodies(m));
                for (std::size_t body = 0; body < values.size(); ++body) {
                    const T* row = array->data() + 6 * body;
                    values[body] = { { row[0], row[1], row[2] }, { row[3], row[4], row[5] } };
                }
                data = values.data();
            }
        };

        template <class T> void write_motion(const articulus::SpatialMotion<T>& motion, T* out)
        {
            out[0] = motion.angular.x;
            out[1] = motion.angular.y;
            out[2] = motion.angular.z;
            out[3] = motion.linear.x;
            out[4] = motion.linear.y;
            out[5] = motion.linear.z;
        }

        template <class T>
        nb::object motions_to_array(
            const std::vector<articulus::SpatialMotion<T>>& motions, const nb::object& out,
            std::size_t count)
        {
            auto output = matrix_output<T>(out, count, 6);
            for (std::size_t i = 0; i < count; ++i) {
                write_motion(motions[i], output.data + 6 * i);
            }
            return output.object;
        }

        template <class T>
        nb::object poses_to_array(
            const std::vector<articulus::SE3<T>>& poses, const nb::object& out, std::size_t count)
        {
            auto output = tensor_output<T>(out, count, 4, 4);
            for (std::size_t i = 0; i < count; ++i) {
                write_se3(poses[i], output.data + 16 * i);
            }
            return output.object;
        }

        template <class T> void bind_precision(nb::module_& m)
        {
            using Handle = Model<T>;
            using W = Workspace<T>;
            const auto none = nb::none();

            // ---- configuration -------------------------------------------------------------
            m.def(
                "neutral",
                [](Handle& h, const nb::object& out) {
                    auto q = vector_output<T>(out, static_cast<std::size_t>(h.model.nq()));
                    articulus::neutral(h.model, q.data);
                    return q.object;
                },
                "model"_a, nb::kw_only(), "out"_a = none,
                "The neutral configuration (the middle of the joint limits where they exist).");
            m.def(
                "zero",
                [](Handle& h, const nb::object& out) {
                    auto q = vector_output<T>(out, static_cast<std::size_t>(h.model.nq()));
                    articulus::zero(h.model, q.data);
                    return q.object;
                },
                "model"_a, nb::kw_only(), "out"_a = none, "The all-zero configuration.");
            m.def(
                "random_configuration",
                [](Handle& h, std::optional<std::uint64_t> seed, T unbounded_range,
                    const nb::object& out) {
                    auto q = vector_output<T>(out, static_cast<std::size_t>(h.model.nq()));
                    std::mt19937_64 generator(seed ? *seed : std::random_device {}());
                    articulus::random_configuration(h.model, generator, q.data, unbounded_range);
                    return q.object;
                },
                "model"_a, nb::kw_only(), "seed"_a = none, "unbounded_range"_a = T(1),
                "out"_a = none,
                "A random valid configuration (within joint limits; `unbounded_range` for the "
                "joints without limits).");
            m.def(
                "is_configuration_valid",
                [](Handle& h, const In1<T>& q, std::optional<T> tolerance) {
                    check_q(h, q);
                    return tolerance ? articulus::is_configuration_valid(h.model, q.data(), *tolerance)
                                     : articulus::is_configuration_valid(h.model, q.data());
                },
                "model"_a, "q"_a, nb::kw_only(), "tolerance"_a = none,
                "Whether q lies on the configuration manifold (unit quaternions, ...) and within "
                "the joint limits.");
            m.def(
                "integrate",
                [](Handle& h, const In1<T>& q, const In1<T>& v, T dt, const nb::object& out) {
                    check_q(h, q);
                    check_v(h, v);
                    auto next = vector_output<T>(out, static_cast<std::size_t>(h.model.nq()));
                    articulus::integrate(h.model, q.data(), v.data(), dt, next.data);
                    return next.object;
                },
                "model"_a, "q"_a, "v"_a, "dt"_a, nb::kw_only(), "out"_a = none,
                "q integrated along the tangent vector v for a time dt, on the manifold.");
            m.def(
                "interpolate",
                [](Handle& h, const In1<T>& q0, const In1<T>& q1, T t, const nb::object& out) {
                    check_q(h, q0);
                    check_size(q1, static_cast<std::size_t>(h.model.nq()), "q1");
                    auto result = vector_output<T>(out, static_cast<std::size_t>(h.model.nq()));
                    articulus::interpolate(h.model, q0.data(), q1.data(), t, result.data);
                    return result.object;
                },
                "model"_a, "q0"_a, "q1"_a, "t"_a, nb::kw_only(), "out"_a = none,
                "The configuration a fraction t of the way from q0 to q1 along the geodesic.");
            m.def(
                "difference",
                [](Handle& h, const In1<T>& q0, const In1<T>& q1, const nb::object& out) {
                    check_q(h, q0);
                    check_size(q1, static_cast<std::size_t>(h.model.nq()), "q1");
                    auto v = vector_output<T>(out, nv(h));
                    articulus::difference(h.model, q0.data(), q1.data(), v.data);
                    return v.object;
                },
                "model"_a, "q0"_a, "q1"_a, nb::kw_only(), "out"_a = none,
                "The tangent vector v with integrate(q0, v, 1) = q1.");
            m.def(
                "distance",
                [](Handle& h, const In1<T>& q0, const In1<T>& q1) {
                    check_q(h, q0);
                    check_size(q1, static_cast<std::size_t>(h.model.nq()), "q1");
                    return articulus::distance(h.model, q0.data(), q1.data());
                },
                "model"_a, "q0"_a, "q1"_a, "The geodesic distance between two configurations.");

            // ---- kinematics ----------------------------------------------------------------
            m.def(
                "forward_kinematics",
                [](Handle& h, const In1<T>& q, W* workspace, const nb::object& out) {
                    check_q(h, q);
                    std::vector<articulus::SE3<T>> poses(bodies(h));
                    articulus::forward_kinematics(
                        h.model, pick_workspace(h, workspace), q.data(), poses.data());
                    return poses_to_array<T>(poses, out, bodies(h));
                },
                "model"_a, "q"_a, nb::kw_only(), "workspace"_a = none, "out"_a = none,
                "World poses of every body as a (num_bodies, 4, 4) array of homogeneous matrices.");
            m.def(
                "forward_frame_kinematics",
                [](Handle& h, const In1<T>& q, W* workspace) {
                    check_q(h, q);
                    std::vector<articulus::SE3<T>> body_poses(bodies(h)), frame_poses(frames(h));
                    articulus::forward_frame_kinematics(h.model, pick_workspace(h, workspace),
                        q.data(), body_poses.data(), frame_poses.data());
                    return nb::make_tuple(poses_to_array<T>(body_poses, nb::none(), bodies(h)),
                        poses_to_array<T>(frame_poses, nb::none(), frames(h)));
                },
                "model"_a, "q"_a, nb::kw_only(), "workspace"_a = none,
                "(body poses, frame poses) as (n, 4, 4) arrays.");
            m.def(
                "forward_velocities",
                [](Handle& h, const In1<T>& q, const In1<T>& v, ReferenceFrame reference,
                    W* workspace, const nb::object& out) {
                    check_q(h, q);
                    check_v(h, v);
                    std::vector<articulus::SpatialMotion<T>> motions(bodies(h));
                    articulus::forward_velocities(h.model, pick_workspace(h, workspace), q.data(),
                        v.data(), motions.data(), reference);
                    return motions_to_array<T>(motions, out, bodies(h));
                },
                "model"_a, "q"_a, "v"_a, "reference"_a = ReferenceFrame::Local, nb::kw_only(),
                "workspace"_a = none, "out"_a = none,
                "Spatial velocity (angular, linear) of every body as a (num_bodies, 6) array.");
            m.def(
                "forward_accelerations",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& a,
                    ReferenceFrame reference, W* workspace, const nb::object& out) {
                    check_q(h, q);
                    check_v(h, v);
                    check_v(h, a, "a");
                    std::vector<articulus::SpatialMotion<T>> motions(bodies(h));
                    articulus::forward_accelerations(h.model, pick_workspace(h, workspace),
                        q.data(), v.data(), a.data(), motions.data(), reference);
                    return motions_to_array<T>(motions, out, bodies(h));
                },
                "model"_a, "q"_a, "v"_a, "a"_a, "reference"_a = ReferenceFrame::Local,
                nb::kw_only(), "workspace"_a = none, "out"_a = none,
                "Spatial acceleration (angular, linear) of every body as a (num_bodies, 6) array "
                "(the derivative of the spatial velocity, not the classical acceleration).");
            m.def(
                "forward_frame_velocities",
                [](Handle& h, const In1<T>& q, const In1<T>& v, ReferenceFrame reference,
                    W* workspace) {
                    check_q(h, q);
                    check_v(h, v);
                    std::vector<articulus::SpatialMotion<T>> body_motions(bodies(h)),
                        frame_motions(frames(h));
                    articulus::forward_frame_velocities(h.model, pick_workspace(h, workspace),
                        q.data(), v.data(), body_motions.data(), frame_motions.data(), reference);
                    return nb::make_tuple(
                        motions_to_array<T>(body_motions, nb::none(), bodies(h)),
                        motions_to_array<T>(frame_motions, nb::none(), frames(h)));
                },
                "model"_a, "q"_a, "v"_a, "reference"_a = ReferenceFrame::Local, nb::kw_only(),
                "workspace"_a = none, "(body velocities, frame velocities), each (n, 6).");
            m.def(
                "forward_frame_accelerations",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& a,
                    ReferenceFrame reference, W* workspace) {
                    check_q(h, q);
                    check_v(h, v);
                    check_v(h, a, "a");
                    std::vector<articulus::SpatialMotion<T>> body_motions(bodies(h)),
                        frame_motions(frames(h));
                    articulus::forward_frame_accelerations(h.model, pick_workspace(h, workspace),
                        q.data(), v.data(), a.data(), body_motions.data(), frame_motions.data(),
                        reference);
                    return nb::make_tuple(
                        motions_to_array<T>(body_motions, nb::none(), bodies(h)),
                        motions_to_array<T>(frame_motions, nb::none(), frames(h)));
                },
                "model"_a, "q"_a, "v"_a, "a"_a, "reference"_a = ReferenceFrame::Local,
                nb::kw_only(), "workspace"_a = none,
                "(body accelerations, frame accelerations), each (n, 6).");

            // ---- Jacobians and center of mass ---------------------------------------------
            m.def(
                "body_jacobian",
                [](Handle& h, const In1<T>& q, int body, ReferenceFrame reference, W* workspace,
                    const nb::object& out) {
                    check_q(h, q);
                    auto jacobian = jacobian_output<T>(out, 6, nv(h));
                    articulus::body_jacobian(h.model, pick_workspace(h, workspace), q.data(), body,
                        jacobian.data, reference);
                    return jacobian.object;
                },
                "model"_a, "q"_a, "body"_a, "reference"_a = ReferenceFrame::Local, nb::kw_only(),
                "workspace"_a = none, "out"_a = none,
                "The (6, nv) geometric Jacobian of a body (angular rows first): V = J v.");
            m.def(
                "frame_jacobian",
                [](Handle& h, const In1<T>& q, int frame, ReferenceFrame reference, W* workspace,
                    const nb::object& out) {
                    check_q(h, q);
                    auto jacobian = jacobian_output<T>(out, 6, nv(h));
                    articulus::frame_jacobian(h.model, pick_workspace(h, workspace), q.data(), frame,
                        jacobian.data, reference);
                    return jacobian.object;
                },
                "model"_a, "q"_a, "frame"_a, "reference"_a = ReferenceFrame::Local, nb::kw_only(),
                "workspace"_a = none, "out"_a = none, "The (6, nv) Jacobian of a registered frame.");
            m.def(
                "body_jacobian_time_derivative",
                [](Handle& h, const In1<T>& q, const In1<T>& v, int body, ReferenceFrame reference,
                    W* workspace, const nb::object& out) {
                    check_q(h, q);
                    check_v(h, v);
                    auto jacobian = jacobian_output<T>(out, 6, nv(h));
                    articulus::body_jacobian_time_derivative(h.model, pick_workspace(h, workspace),
                        q.data(), v.data(), body, jacobian.data, reference);
                    return jacobian.object;
                },
                "model"_a, "q"_a, "v"_a, "body"_a, "reference"_a = ReferenceFrame::Local,
                nb::kw_only(), "workspace"_a = none, "out"_a = none,
                "Time derivative of the body Jacobian: d(J v)/dt = J a + dJ v.");
            m.def(
                "frame_jacobian_time_derivative",
                [](Handle& h, const In1<T>& q, const In1<T>& v, int frame,
                    ReferenceFrame reference, W* workspace, const nb::object& out) {
                    check_q(h, q);
                    check_v(h, v);
                    auto jacobian = jacobian_output<T>(out, 6, nv(h));
                    articulus::frame_jacobian_time_derivative(h.model,
                        pick_workspace(h, workspace), q.data(), v.data(), frame, jacobian.data,
                        reference);
                    return jacobian.object;
                },
                "model"_a, "q"_a, "v"_a, "frame"_a, "reference"_a = ReferenceFrame::Local,
                nb::kw_only(), "workspace"_a = none, "out"_a = none,
                "Time derivative of the frame Jacobian.");
            m.def(
                "total_mass",
                [](Handle& h) { return articulus::total_mass(h.model); }, "model"_a,
                "Total mass of the moving bodies (the fixed universe is excluded).");
            m.def(
                "center_of_mass",
                [](Handle& h, const In1<T>& q, const std::optional<In1<T>>& v,
                    const std::optional<In1<T>>& a, W* workspace) -> nb::object {
                    check_q(h, q);
                    require(!a || v, "center_of_mass needs v when a is given");
                    articulus::Workspace<T>& ws = pick_workspace(h, workspace);
                    articulus::Vec3<T> com, vcom, acom;
                    Owned<T> position(3);
                    const auto vec = [](const articulus::Vec3<T>& x) {
                        Owned<T> buffer(3);
                        buffer.data()[0] = x.x;
                        buffer.data()[1] = x.y;
                        buffer.data()[2] = x.z;
                        return make_vector(buffer, 3);
                    };
                    if (!v) {
                        articulus::center_of_mass(h.model, ws, q.data(), &com);
                        return vec(com);
                    }
                    check_v(h, *v);
                    if (!a) {
                        articulus::center_of_mass(h.model, ws, q.data(), v->data(), &com, &vcom);
                        return nb::make_tuple(vec(com), vec(vcom));
                    }
                    check_v(h, *a, "a");
                    articulus::center_of_mass(
                        h.model, ws, q.data(), v->data(), a->data(), &com, &vcom, &acom);
                    return nb::make_tuple(vec(com), vec(vcom), vec(acom));
                },
                "model"_a, "q"_a, "v"_a = none, "a"_a = none, nb::kw_only(), "workspace"_a = none,
                "World center of mass: com, or (com, velocity) with v, or (com, velocity, "
                "classical acceleration) with v and a.");
            m.def(
                "center_of_mass_jacobian",
                [](Handle& h, const In1<T>& q, W* workspace, const nb::object& out) {
                    check_q(h, q);
                    auto jacobian = jacobian_output<T>(out, 3, nv(h));
                    articulus::center_of_mass_jacobian(
                        h.model, pick_workspace(h, workspace), q.data(), jacobian.data);
                    return jacobian.object;
                },
                "model"_a, "q"_a, nb::kw_only(), "workspace"_a = none, "out"_a = none,
                "The (3, nv) center-of-mass Jacobian: com velocity = J v.");
            m.def(
                "center_of_mass_jacobian_time_derivative",
                [](Handle& h, const In1<T>& q, const In1<T>& v, W* workspace,
                    const nb::object& out) {
                    check_q(h, q);
                    check_v(h, v);
                    auto jacobian = jacobian_output<T>(out, 3, nv(h));
                    articulus::center_of_mass_jacobian_time_derivative(h.model,
                        pick_workspace(h, workspace), q.data(), v.data(), jacobian.data);
                    return jacobian.object;
                },
                "model"_a, "q"_a, "v"_a, nb::kw_only(), "workspace"_a = none, "out"_a = none,
                "Time derivative of the center-of-mass Jacobian: com acceleration = J a + dJ v.");


            // ---- cached state: Jacobian caches and cached-state queries --------------------
            // These mirror the C++ overloads that read the workspace instead of recomputing from q:
            // fill it with forward_kinematics / forward_velocities / compute_jacobians* (all take
            // `workspace=`; the model's default workspace is used when it is omitted), then query.
            // A query on a workspace that lacks the state it needs raises RuntimeError.
            m.def(
                "compute_jacobians",
                [](Handle& h, const In1<T>& q, W* workspace) {
                    check_q(h, q);
                    articulus::compute_jacobians(h.model, pick_workspace(h, workspace), q.data());
                },
                "model"_a, "q"_a, nb::kw_only(), "workspace"_a = none,
                "Compute the body poses for q and cache the world-frame column of every joint, so later "
                "cached-state Jacobian queries only transform the requested support path.");
            m.def(
                "compute_jacobians",
                [](Handle& h, W* workspace) {
                    articulus::compute_jacobians(h.model, pick_workspace(h, workspace));
                },
                "model"_a, nb::kw_only(), "workspace"_a = none,
                "Cache the joint columns from the poses already in the workspace (forward_kinematics).");
            m.def(
                "body_jacobian",
                [](Handle& h, int body, ReferenceFrame reference, W* workspace, const nb::object& out) {
                    auto jacobian = jacobian_output<T>(out, 6, nv(h));
                    articulus::body_jacobian(
                        h.model, pick_workspace(h, workspace), body, jacobian.data, reference);
                    return jacobian.object;
                },
                "model"_a, "body"_a, "reference"_a = ReferenceFrame::Local, nb::kw_only(),
                "workspace"_a = none, "out"_a = none,
                "Body Jacobian from the cached state: needs the poses (forward_kinematics) and uses the "
                "joint cache when compute_jacobians was called.");
            m.def(
                "frame_jacobian",
                [](Handle& h, int frame, ReferenceFrame reference, W* workspace, const nb::object& out) {
                    auto jacobian = jacobian_output<T>(out, 6, nv(h));
                    articulus::frame_jacobian(
                        h.model, pick_workspace(h, workspace), frame, jacobian.data, reference);
                    return jacobian.object;
                },
                "model"_a, "frame"_a, "reference"_a = ReferenceFrame::Local, nb::kw_only(),
                "workspace"_a = none, "out"_a = none, "Frame Jacobian from the cached state.");
            m.def(
                "center_of_mass_jacobian",
                [](Handle& h, W* workspace, const nb::object& out) {
                    auto jacobian = jacobian_output<T>(out, 3, nv(h));
                    articulus::center_of_mass_jacobian(
                        h.model, pick_workspace(h, workspace), jacobian.data);
                    return jacobian.object;
                },
                "model"_a, nb::kw_only(), "workspace"_a = none, "out"_a = none,
                "Center-of-mass Jacobian from the cached state (needs the poses).");
            m.def(
                "compute_jacobians_time_derivative",
                [](Handle& h, const In1<T>& q, const In1<T>& v, W* workspace) {
                    check_q(h, q);
                    check_v(h, v);
                    articulus::compute_jacobians_time_derivative(
                        h.model, pick_workspace(h, workspace), q.data(), v.data());
                },
                "model"_a, "q"_a, "v"_a, nb::kw_only(), "workspace"_a = none,
                "Compute the poses and velocities for (q, v), then cache every joint column and its time "
                "derivative: later cached-state derivative queries (any target, and the center of mass) "
                "only apply the target-dependent part. Worth it when several targets are queried.");
            m.def(
                "compute_jacobians_time_derivative",
                [](Handle& h, W* workspace) {
                    articulus::compute_jacobians_time_derivative(h.model, pick_workspace(h, workspace));
                },
                "model"_a, nb::kw_only(), "workspace"_a = none,
                "The same from the poses and velocities already in the workspace (forward_velocities). "
                "Recomputing poses, velocities or accelerations invalidates the caches.");
            m.def(
                "body_jacobian_time_derivative",
                [](Handle& h, int body, ReferenceFrame reference, W* workspace, const nb::object& out) {
                    auto jacobian = jacobian_output<T>(out, 6, nv(h));
                    articulus::body_jacobian_time_derivative(
                        h.model, pick_workspace(h, workspace), body, jacobian.data, reference);
                    return jacobian.object;
                },
                "model"_a, "body"_a, "reference"_a = ReferenceFrame::Local, nb::kw_only(),
                "workspace"_a = none, "out"_a = none,
                "From the cached state: needs poses and velocities; uses the joint-rate cache when "
                "compute_jacobians_time_derivative was called.");
            m.def(
                "frame_jacobian_time_derivative",
                [](Handle& h, int frame, ReferenceFrame reference, W* workspace, const nb::object& out) {
                    auto jacobian = jacobian_output<T>(out, 6, nv(h));
                    articulus::frame_jacobian_time_derivative(
                        h.model, pick_workspace(h, workspace), frame, jacobian.data, reference);
                    return jacobian.object;
                },
                "model"_a, "frame"_a, "reference"_a = ReferenceFrame::Local, nb::kw_only(),
                "workspace"_a = none, "out"_a = none, "From the cached state (see body_jacobian_time_derivative).");
            m.def(
                "center_of_mass_jacobian_time_derivative",
                [](Handle& h, W* workspace, const nb::object& out) {
                    auto jacobian = jacobian_output<T>(out, 3, nv(h));
                    articulus::center_of_mass_jacobian_time_derivative(
                        h.model, pick_workspace(h, workspace), jacobian.data);
                    return jacobian.object;
                },
                "model"_a, nb::kw_only(), "workspace"_a = none, "out"_a = none,
                "From the cached state (needs poses and velocities).");

            // ---- dynamics ------------------------------------------------------------------
            m.def(
                "rnea",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& a,
                    const std::optional<In2<T>>& external_forces, W* workspace,
                    const nb::object& out) {
                    check_q(h, q);
                    check_v(h, v);
                    check_v(h, a, "a");
                    ExternalForces<T> external(h, external_forces);
                    auto tau = vector_output<T>(out, nv(h));
                    articulus::rnea(h.model, pick_workspace(h, workspace), q.data(), v.data(),
                        a.data(), external.data, tau.data);
                    return tau.object;
                },
                "model"_a, "q"_a, "v"_a, "a"_a, nb::kw_only(), "external_forces"_a = none,
                "workspace"_a = none, "out"_a = none,
                "Inverse dynamics: the joint torques tau for the motion (q, v, a), with gravity "
                "and optional body-local external wrenches (num_bodies, 6).");
            m.def(
                "aba",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& tau,
                    const std::optional<In2<T>>& external_forces, W* workspace,
                    const nb::object& out) {
                    check_q(h, q);
                    check_v(h, v);
                    check_v(h, tau, "tau");
                    ExternalForces<T> external(h, external_forces);
                    auto a = vector_output<T>(out, nv(h));
                    articulus::aba(h.model, pick_workspace(h, workspace), q.data(), v.data(),
                        tau.data(), external.data, a.data);
                    return a.object;
                },
                "model"_a, "q"_a, "v"_a, "tau"_a, nb::kw_only(), "external_forces"_a = none,
                "workspace"_a = none, "out"_a = none,
                "Forward dynamics: the joint accelerations for the torques tau (articulated-body "
                "algorithm). Raises if a joint-space inertia is not positive.");
            m.def(
                "crba",
                [](Handle& h, const In1<T>& q, W* workspace, const nb::object& out) {
                    check_q(h, q);
                    auto mass = matrix_output<T>(out, nv(h), nv(h));
                    articulus::crba(h.model, pick_workspace(h, workspace), q.data(), mass.data);
                    return mass.object;
                },
                "model"_a, "q"_a, nb::kw_only(), "workspace"_a = none, "out"_a = none,
                "The (nv, nv) joint-space mass matrix M(q).");
            m.def(
                "mass_matrix_inverse",
                [](Handle& h, const In1<T>& q, W* workspace, const nb::object& out) {
                    check_q(h, q);
                    auto inverse = matrix_output<T>(out, nv(h), nv(h));
                    articulus::mass_matrix_inverse(
                        h.model, pick_workspace(h, workspace), q.data(), inverse.data);
                    return inverse.object;
                },
                "model"_a, "q"_a, nb::kw_only(), "workspace"_a = none, "out"_a = none,
                "The inverse of the mass matrix, computed without a dense solve.");
            m.def(
                "rnea_derivatives",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& a,
                    const std::optional<In2<T>>& external_forces, W* workspace) {
                    check_q(h, q);
                    check_v(h, v);
                    check_v(h, a, "a");
                    ExternalForces<T> external(h, external_forces);
                    auto dq = matrix_output<T>(nb::none(), nv(h), nv(h));
                    auto dv = matrix_output<T>(nb::none(), nv(h), nv(h));
                    articulus::rnea_derivatives(h.model, pick_workspace(h, workspace),
                        pick_derivatives(h, workspace), q.data(), v.data(), a.data(), external.data,
                        dq.data, dv.data);
                    return nb::make_tuple(dq.object, dv.object);
                },
                "model"_a, "q"_a, "v"_a, "a"_a, nb::kw_only(), "external_forces"_a = none,
                "workspace"_a = none,
                "(dtau/dq, dtau/dv), each (nv, nv); dtau/da is the mass matrix. The derivative "
                "with respect to q is with respect to the tangent (right-trivialized).");
            m.def(
                "aba_derivatives",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& tau,
                    const std::optional<In2<T>>& external_forces, W* workspace) {
                    check_q(h, q);
                    check_v(h, v);
                    check_v(h, tau, "tau");
                    ExternalForces<T> external(h, external_forces);
                    auto dq = matrix_output<T>(nb::none(), nv(h), nv(h));
                    auto dv = matrix_output<T>(nb::none(), nv(h), nv(h));
                    auto dtau = matrix_output<T>(nb::none(), nv(h), nv(h));
                    auto a = vector_output<T>(nb::none(), nv(h));
                    articulus::aba_derivatives(h.model, pick_workspace(h, workspace),
                        pick_derivatives(h, workspace), q.data(), v.data(), tau.data(),
                        external.data, dq.data, dv.data, dtau.data, a.data);
                    return nb::make_tuple(dq.object, dv.object, dtau.object, a.object);
                },
                "model"_a, "q"_a, "v"_a, "tau"_a, nb::kw_only(), "external_forces"_a = none,
                "workspace"_a = none,
                "(da/dq, da/dv, da/dtau, a): the derivatives of the forward dynamics (da/dtau is "
                "the inverse mass matrix) and the acceleration itself.");
        }

    } // namespace

    void bind_scalar(nb::module_& m)
    {
        bind_precision<double>(m);
        bind_precision<float>(m);
    }

} // namespace articulus_py
