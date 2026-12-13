#include "common.hpp"

#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/center_of_mass_jvp.hpp>
#include <articulus/algorithm/center_of_mass_vjp.hpp>
#include <articulus/algorithm/centroidal_derivatives.hpp>
#include <articulus/algorithm/centroidal_jvp.hpp>
#include <articulus/algorithm/centroidal_vjp.hpp>
#include <articulus/algorithm/configuration_derivatives.hpp>
#include <articulus/algorithm/configuration_jvp.hpp>
#include <articulus/algorithm/configuration_vjp.hpp>
#include <articulus/algorithm/constrained_dynamics_derivatives.hpp>
#include <articulus/algorithm/constrained_dynamics_jvp.hpp>
#include <articulus/algorithm/constrained_dynamics_vjp.hpp>
#include <articulus/algorithm/contacts_jvp.hpp>
#include <articulus/algorithm/contacts_vjp.hpp>
#include <articulus/algorithm/coriolis_jvp.hpp>
#include <articulus/algorithm/coriolis_vjp.hpp>
#include <articulus/algorithm/detail/mass_matvec_jvp.hpp>
#include <articulus/algorithm/energy_jvp.hpp>
#include <articulus/algorithm/energy_vjp.hpp>
#include <articulus/algorithm/frame_kinematics_derivatives.hpp>
#include <articulus/algorithm/frame_kinematics_jvp.hpp>
#include <articulus/algorithm/frame_kinematics_vjp.hpp>
#include <articulus/algorithm/inverse_mass_matrix.hpp>
#include <articulus/algorithm/inverse_mass_matvec.hpp>
#include <articulus/algorithm/mass_matvec.hpp>
#include <articulus/algorithm/mass_matvec_vjp.hpp>
#include <articulus/algorithm/nonlinear_effects_jvp.hpp>
#include <articulus/algorithm/nonlinear_effects_vjp.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>
#include <articulus/algorithm/step.hpp>
#include <articulus/algorithm/step_derivatives.hpp>
#include <articulus/algorithm/step_jvp.hpp>
#include <articulus/algorithm/step_vjp.hpp>

#include <random>

namespace articulus_py
{

    namespace
    {

        using articulus::ReferenceFrame;

        template <class T> using Model = PyModel<T>;
        template <class T> using Workspace = PyWorkspace<T>;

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

        template <class T> std::size_t nq(const Model<T>& m)
        {
            return static_cast<std::size_t>(m.model.nq());
        }

        // One body-local wrench (moment; force) per body, or none. The array's rows are laid out
        // exactly as SpatialForce<T> (torque then force, 6 contiguous scalars), so it is used in
        // place.
        template <class T> struct ExternalForces
        {
            static_assert(sizeof(articulus::SpatialForce<T>) == 6 * sizeof(T),
                "SpatialForce must be six contiguous scalars");
            const articulus::SpatialForce<T>* data { nullptr };

            ExternalForces(const Model<T>&, const std::optional<In2<T>>& array)
            {
                if (array) {
                    data = reinterpret_cast<const articulus::SpatialForce<T>*>(array->data());
                }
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
        void write_motions(const std::vector<articulus::SpatialMotion<T>>& motions,
            const std::vector<articulus::SE3<T>>& poses, ReferenceFrame reference, T* out,
            std::size_t count)
        {
            for (std::size_t i = 0; i < count; ++i) {
                write_motion(
                    articulus::express_motion(motions[i], poses[i], reference), out + 6 * i);
            }
        }

        template <class T>
        void write_frame_motions(const articulus::Model<T>& model,
            const articulus::Workspace<T>& workspace,
            const std::vector<articulus::SpatialMotion<T>>& motions, ReferenceFrame reference,
            T* out, std::size_t count)
        {
            const auto view = model.view();
            for (std::size_t i = 0; i < count; ++i) {
                write_motion(articulus::express_motion(motions[i],
                                 articulus::detail::frame_pose_in_world(
                                     view, workspace, static_cast<int>(i)),
                                 reference),
                    out + 6 * i);
            }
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
                    std::mt19937_64 generator(seed ? *seed : std::random_device { }());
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
                    require_size(q, nq(h), "q");
                    return tolerance
                        ? articulus::is_configuration_valid(h.model, q.data(), *tolerance)
                        : articulus::is_configuration_valid(h.model, q.data());
                },
                "model"_a, "q"_a, nb::kw_only(), "tolerance"_a = none,
                "Whether q lies on the configuration manifold (unit quaternions, ...) and within "
                "the joint limits.");
            m.def(
                "integrate",
                [](Handle& h, const In1<T>& q, const In1<T>& v, T dt, const nb::object& out) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    auto next = vector_output<T>(out, static_cast<std::size_t>(h.model.nq()));
                    articulus::integrate(h.model, q.data(), v.data(), dt, next.data);
                    return next.object;
                },
                "model"_a, "q"_a, "v"_a, "dt"_a, nb::kw_only(), "out"_a = none,
                "q integrated along the tangent vector v for a time dt, on the manifold.");
            m.def(
                "interpolate",
                [](Handle& h, const In1<T>& q0, const In1<T>& q1, T alpha, const nb::object& out) {
                    require_size(q0, nq(h), "q0");
                    require_size(q1, nq(h), "q1");
                    auto result = vector_output<T>(out, static_cast<std::size_t>(h.model.nq()));
                    articulus::interpolate(h.model, q0.data(), q1.data(), alpha, result.data);
                    return result.object;
                },
                "model"_a, "q0"_a, "q1"_a, "alpha"_a, nb::kw_only(), "out"_a = none,
                "The configuration a fraction alpha of the way from q0 to q1 along the geodesic.");
            m.def(
                "difference",
                [](Handle& h, const In1<T>& q0, const In1<T>& q1, const nb::object& out) {
                    require_size(q0, nq(h), "q0");
                    require_size(q1, nq(h), "q1");
                    auto v = vector_output<T>(out, nv(h));
                    articulus::difference(h.model, q0.data(), q1.data(), v.data);
                    return v.object;
                },
                "model"_a, "q0"_a, "q1"_a, nb::kw_only(), "out"_a = none,
                "The tangent vector v with integrate(q0, v, 1) = q1.");
            m.def(
                "distance",
                [](Handle& h, const In1<T>& q0, const In1<T>& q1) {
                    require_size(q0, nq(h), "q0");
                    require_size(q1, nq(h), "q1");
                    return articulus::distance(h.model, q0.data(), q1.data());
                },
                "model"_a, "q0"_a, "q1"_a, "The geodesic distance between two configurations.");
            m.def(
                "integrate_jvp",
                [](Handle& h, const In1<T>& q, const In1<T>& v, T dt, const In1<T>& dq,
                    const In1<T>& dv) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(dq, nv(h), "dq");
                    require_size(dv, nv(h), "dv");
                    auto next
                        = vector_output<T>(nb::none(), static_cast<std::size_t>(h.model.nq()));
                    auto dnext = vector_output<T>(nb::none(), nv(h));
                    articulus::integrate_jvp(h.model, q.data(), v.data(), dt, dq.data(), dv.data(),
                        next.data, dnext.data);
                    return nb::make_tuple(next.object, dnext.object);
                },
                "model"_a, "q"_a, "v"_a, "dt"_a, "dq"_a, "dv"_a,
                "Forward-mode (JVP) companion to integrate: (q_next, dq_next) for the tangent "
                "direction (dq, dv); dq and dq_next in the tangent layout of v.");
            m.def(
                "integrate_vjp",
                [](Handle& h, const In1<T>& q, const In1<T>& v, T dt, const In1<T>& q_next_bar) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(q_next_bar, nv(h), "q_next_bar");
                    auto q_bar = vector_output<T>(nb::none(), nv(h));
                    auto v_bar = vector_output<T>(nb::none(), nv(h));
                    articulus::integrate_vjp(
                        h.model, q.data(), v.data(), dt, q_next_bar.data(), q_bar.data, v_bar.data);
                    return nb::make_tuple(q_bar.object, v_bar.object);
                },
                "model"_a, "q"_a, "v"_a, "dt"_a, "q_next_bar"_a,
                "Reverse-mode (VJP) companion to integrate: (q_bar, v_bar) for the cotangent "
                "q_next_bar, all in the tangent layout of v.");
            m.def(
                "integrate_derivatives",
                [](Handle& h, const In1<T>& q, const In1<T>& v, T dt) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    auto dq = matrix_output<T>(nb::none(), nv(h), nv(h));
                    auto dv = matrix_output<T>(nb::none(), nv(h), nv(h));
                    articulus::integrate_derivatives(
                        h.model, q.data(), v.data(), dt, dq.data, dv.data);
                    return nb::make_tuple(dq.object, dv.object);
                },
                "model"_a, "q"_a, "v"_a, "dt"_a,
                "(dq_next/dq, dq_next/dv), each (nv, nv) and block-diagonal over the joints, with "
                "respect to the tangents of q and q_next (right-trivialized).");
            m.def(
                "difference_jvp",
                [](Handle& h, const In1<T>& q0, const In1<T>& q1, const In1<T>& dq0,
                    const In1<T>& dq1) {
                    require_size(q0, nq(h), "q0");
                    require_size(q1, nq(h), "q1");
                    require_size(dq0, nv(h), "dq0");
                    require_size(dq1, nv(h), "dq1");
                    auto v = vector_output<T>(nb::none(), nv(h));
                    auto dv = vector_output<T>(nb::none(), nv(h));
                    articulus::difference_jvp(
                        h.model, q0.data(), q1.data(), dq0.data(), dq1.data(), v.data, dv.data);
                    return nb::make_tuple(v.object, dv.object);
                },
                "model"_a, "q0"_a, "q1"_a, "dq0"_a, "dq1"_a,
                "Forward-mode (JVP) companion to difference: (v, dv) for the tangent directions "
                "dq0, dq1 of the configurations (tangent layout of v).");
            m.def(
                "difference_vjp",
                [](Handle& h, const In1<T>& q0, const In1<T>& q1, const In1<T>& v_bar) {
                    require_size(q0, nq(h), "q0");
                    require_size(q1, nq(h), "q1");
                    require_size(v_bar, nv(h), "v_bar");
                    auto q0_bar = vector_output<T>(nb::none(), nv(h));
                    auto q1_bar = vector_output<T>(nb::none(), nv(h));
                    articulus::difference_vjp(
                        h.model, q0.data(), q1.data(), v_bar.data(), q0_bar.data, q1_bar.data);
                    return nb::make_tuple(q0_bar.object, q1_bar.object);
                },
                "model"_a, "q0"_a, "q1"_a, "v_bar"_a,
                "Reverse-mode (VJP) companion to difference: (q0_bar, q1_bar) for the cotangent "
                "v_bar, in the tangent layout of v.");
            m.def(
                "difference_derivatives",
                [](Handle& h, const In1<T>& q0, const In1<T>& q1) {
                    require_size(q0, nq(h), "q0");
                    require_size(q1, nq(h), "q1");
                    auto dq0 = matrix_output<T>(nb::none(), nv(h), nv(h));
                    auto dq1 = matrix_output<T>(nb::none(), nv(h), nv(h));
                    articulus::difference_derivatives(
                        h.model, q0.data(), q1.data(), dq0.data, dq1.data);
                    return nb::make_tuple(dq0.object, dq1.object);
                },
                "model"_a, "q0"_a, "q1"_a,
                "(dv/dq0, dv/dq1), each (nv, nv) and block-diagonal: -J_l(v)^-1 and J_r(v)^-1 per "
                "joint, with respect to the tangents of the configurations.");
            m.def(
                "interpolate_jvp",
                [](Handle& h, const In1<T>& q0, const In1<T>& q1, T alpha, const In1<T>& dq0,
                    const In1<T>& dq1, T dalpha) {
                    require_size(q0, nq(h), "q0");
                    require_size(q1, nq(h), "q1");
                    require_size(dq0, nv(h), "dq0");
                    require_size(dq1, nv(h), "dq1");
                    auto q = vector_output<T>(nb::none(), static_cast<std::size_t>(h.model.nq()));
                    auto dq = vector_output<T>(nb::none(), nv(h));
                    articulus::interpolate_jvp(h.model, q0.data(), q1.data(), alpha, dq0.data(),
                        dq1.data(), dalpha, q.data, dq.data);
                    return nb::make_tuple(q.object, dq.object);
                },
                "model"_a, "q0"_a, "q1"_a, "alpha"_a, "dq0"_a, "dq1"_a, "dalpha"_a = T(0),
                "Forward-mode (JVP) companion to interpolate: (q, dq) for the tangent directions "
                "(dq0, dq1, dalpha); dq in the tangent layout of v.");
            m.def(
                "interpolate_vjp",
                [](Handle& h, const In1<T>& q0, const In1<T>& q1, T alpha, const In1<T>& q_bar) {
                    require_size(q0, nq(h), "q0");
                    require_size(q1, nq(h), "q1");
                    require_size(q_bar, nv(h), "q_bar");
                    auto q0_bar = vector_output<T>(nb::none(), nv(h));
                    auto q1_bar = vector_output<T>(nb::none(), nv(h));
                    T alpha_bar { };
                    articulus::interpolate_vjp(h.model, q0.data(), q1.data(), alpha, q_bar.data(),
                        q0_bar.data, q1_bar.data, alpha_bar);
                    return nb::make_tuple(q0_bar.object, q1_bar.object, alpha_bar);
                },
                "model"_a, "q0"_a, "q1"_a, "alpha"_a, "q_bar"_a,
                "Reverse-mode (VJP) companion to interpolate: (q0_bar, q1_bar, alpha_bar) for the "
                "cotangent q_bar (tangent layout of v).");
            m.def(
                "interpolate_derivatives",
                [](Handle& h, const In1<T>& q0, const In1<T>& q1, T alpha) {
                    require_size(q0, nq(h), "q0");
                    require_size(q1, nq(h), "q1");
                    auto dq0 = matrix_output<T>(nb::none(), nv(h), nv(h));
                    auto dq1 = matrix_output<T>(nb::none(), nv(h), nv(h));
                    auto dalpha = vector_output<T>(nb::none(), nv(h));
                    articulus::interpolate_derivatives(
                        h.model, q0.data(), q1.data(), alpha, dq0.data, dq1.data, dalpha.data);
                    return nb::make_tuple(dq0.object, dq1.object, dalpha.object);
                },
                "model"_a, "q0"_a, "q1"_a, "alpha"_a,
                "(dq/dq0, dq/dq1, dq/dalpha): two (nv, nv) block-diagonal matrices and the (nv,) "
                "tangent difference(q0, q1).");

            // ---- kinematics ----------------------------------------------------------------
            m.def(
                "forward_kinematics",
                [](Handle& h, const In1<T>& q, W* workspace, const nb::object& out) {
                    require_size(q, nq(h), "q");
                    const std::size_t count = bodies(h);
                    auto output = tensor_output<T>(out, count, 4, 4);
                    auto& ws = pick_workspace(h, workspace);
                    articulus::forward_kinematics(h.model, ws, q.data());
                    for (std::size_t i = 0; i < count; ++i) {
                        write_se3(ws.pose[i], output.data + 16 * i);
                    }
                    return output.object;
                },
                "model"_a, "q"_a, nb::kw_only(), "workspace"_a = none, "out"_a = none,
                "World poses of every body as a (num_bodies, 4, 4) array of homogeneous matrices.");
            m.def(
                "forward_frame_kinematics",
                [](Handle& h, const In1<T>& q, W* workspace) {
                    require_size(q, nq(h), "q");
                    const std::size_t body_count = bodies(h);
                    const std::size_t frame_count = frames(h);
                    auto body_output = tensor_output<T>(nb::none(), body_count, 4, 4);
                    auto frame_output = tensor_output<T>(nb::none(), frame_count, 4, 4);
                    auto& ws = pick_workspace(h, workspace);
                    articulus::forward_frame_kinematics(h.model, ws, q.data());
                    for (std::size_t i = 0; i < body_count; ++i) {
                        write_se3(ws.pose[i], body_output.data + 16 * i);
                    }
                    for (std::size_t i = 0; i < frame_count; ++i) {
                        write_se3(ws.frame_pose[i], frame_output.data + 16 * i);
                    }
                    return nb::make_tuple(body_output.object, frame_output.object);
                },
                "model"_a, "q"_a, nb::kw_only(), "workspace"_a = none,
                "(body poses, frame poses) as (n, 4, 4) arrays.");
            m.def(
                "forward_velocities",
                [](Handle& h, const In1<T>& q, const In1<T>& v, ReferenceFrame reference,
                    W* workspace, const nb::object& out) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    const std::size_t count = bodies(h);
                    auto output = matrix_output<T>(out, count, 6);
                    auto& ws = pick_workspace(h, workspace);
                    articulus::forward_velocities(h.model, ws, q.data(), v.data(),
                        static_cast<articulus::SpatialMotion<T>*>(nullptr), reference);
                    write_motions(ws.v, ws.pose, reference, output.data, count);
                    return output.object;
                },
                "model"_a, "q"_a, "v"_a, "reference"_a = ReferenceFrame::Local, nb::kw_only(),
                "workspace"_a = none, "out"_a = none,
                "Spatial velocity (angular, linear) of every body as a (num_bodies, 6) array.");
            m.def(
                "forward_accelerations",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& a,
                    ReferenceFrame reference, W* workspace, const nb::object& out) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(a, nv(h), "a");
                    const std::size_t count = bodies(h);
                    auto output = matrix_output<T>(out, count, 6);
                    auto& ws = pick_workspace(h, workspace);
                    articulus::forward_accelerations(h.model, ws, q.data(), v.data(), a.data(),
                        static_cast<articulus::SpatialMotion<T>*>(nullptr), reference);
                    write_motions(ws.a, ws.pose, reference, output.data, count);
                    return output.object;
                },
                "model"_a, "q"_a, "v"_a, "a"_a, "reference"_a = ReferenceFrame::Local,
                nb::kw_only(), "workspace"_a = none, "out"_a = none,
                "Spatial acceleration (angular, linear) of every body as a (num_bodies, 6) array "
                "(the derivative of the spatial velocity, not the classical acceleration).");
            m.def(
                "forward_frame_velocities",
                [](Handle& h, const In1<T>& q, const In1<T>& v, ReferenceFrame reference,
                    W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    const std::size_t body_count = bodies(h);
                    const std::size_t frame_count = frames(h);
                    auto body_output = matrix_output<T>(nb::none(), body_count, 6);
                    auto frame_output = matrix_output<T>(nb::none(), frame_count, 6);
                    auto& ws = pick_workspace(h, workspace);
                    articulus::forward_frame_velocities(h.model, ws, q.data(), v.data(),
                        static_cast<articulus::SpatialMotion<T>*>(nullptr),
                        static_cast<articulus::SpatialMotion<T>*>(nullptr), reference);
                    write_motions(ws.v, ws.pose, reference, body_output.data, body_count);
                    write_frame_motions(
                        h.model, ws, ws.frame_v, reference, frame_output.data, frame_count);
                    return nb::make_tuple(body_output.object, frame_output.object);
                },
                "model"_a, "q"_a, "v"_a, "reference"_a = ReferenceFrame::Local, nb::kw_only(),
                "workspace"_a = none, "(body velocities, frame velocities), each (n, 6).");
            m.def(
                "forward_frame_accelerations",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& a,
                    ReferenceFrame reference, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(a, nv(h), "a");
                    const std::size_t body_count = bodies(h);
                    const std::size_t frame_count = frames(h);
                    auto body_output = matrix_output<T>(nb::none(), body_count, 6);
                    auto frame_output = matrix_output<T>(nb::none(), frame_count, 6);
                    auto& ws = pick_workspace(h, workspace);
                    articulus::forward_frame_accelerations(h.model, ws, q.data(), v.data(),
                        a.data(), static_cast<articulus::SpatialMotion<T>*>(nullptr),
                        static_cast<articulus::SpatialMotion<T>*>(nullptr), reference);
                    write_motions(ws.a, ws.pose, reference, body_output.data, body_count);
                    write_frame_motions(
                        h.model, ws, ws.frame_a, reference, frame_output.data, frame_count);
                    return nb::make_tuple(body_output.object, frame_output.object);
                },
                "model"_a, "q"_a, "v"_a, "a"_a, "reference"_a = ReferenceFrame::Local,
                nb::kw_only(), "workspace"_a = none,
                "(body accelerations, frame accelerations), each (n, 6).");

            // ---- Jacobians and center of mass ---------------------------------------------
            m.def(
                "body_jacobian",
                [](Handle& h, const In1<T>& q, int body, ReferenceFrame reference, W* workspace,
                    const nb::object& out) {
                    require_size(q, nq(h), "q");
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
                    require_size(q, nq(h), "q");
                    auto jacobian = jacobian_output<T>(out, 6, nv(h));
                    articulus::frame_jacobian(h.model, pick_workspace(h, workspace), q.data(),
                        frame, jacobian.data, reference);
                    return jacobian.object;
                },
                "model"_a, "q"_a, "frame"_a, "reference"_a = ReferenceFrame::Local, nb::kw_only(),
                "workspace"_a = none, "out"_a = none,
                "The (6, nv) Jacobian of a registered frame.");
            m.def(
                "body_jacobian_time_derivative",
                [](Handle& h, const In1<T>& q, const In1<T>& v, int body, ReferenceFrame reference,
                    W* workspace, const nb::object& out) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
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
                [](Handle& h, const In1<T>& q, const In1<T>& v, int frame, ReferenceFrame reference,
                    W* workspace, const nb::object& out) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    auto jacobian = jacobian_output<T>(out, 6, nv(h));
                    articulus::frame_jacobian_time_derivative(h.model, pick_workspace(h, workspace),
                        q.data(), v.data(), frame, jacobian.data, reference);
                    return jacobian.object;
                },
                "model"_a, "q"_a, "v"_a, "frame"_a, "reference"_a = ReferenceFrame::Local,
                nb::kw_only(), "workspace"_a = none, "out"_a = none,
                "Time derivative of the frame Jacobian.");
            m.def(
                "body_jacobian_time_derivative",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const std::vector<int>& bodies,
                    ReferenceFrame reference, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    const std::size_t count = bodies.size();
                    const std::size_t cols = nv(h);
                    Owned<T> dJ(count * cols * 6);
                    articulus::body_jacobian_time_derivative(h.model, pick_workspace(h, workspace),
                        q.data(), v.data(), bodies.data(), static_cast<int>(count), dJ.data(),
                        reference);
                    return make_strided3(
                        dJ, count, 6, cols, static_cast<std::int64_t>(cols * 6), 1, 6);
                },
                "model"_a, "q"_a, "v"_a, "bodies"_a, "reference"_a = ReferenceFrame::Local,
                nb::kw_only(), "workspace"_a = none,
                "Time derivatives of several bodies' Jacobians in one pass, shape (bodies, 6, "
                "nv).");
            m.def(
                "frame_jacobian_time_derivative",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const std::vector<int>& frames,
                    ReferenceFrame reference, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    const std::size_t count = frames.size();
                    const std::size_t cols = nv(h);
                    Owned<T> dJ(count * cols * 6);
                    articulus::frame_jacobian_time_derivative(h.model, pick_workspace(h, workspace),
                        q.data(), v.data(), frames.data(), static_cast<int>(count), dJ.data(),
                        reference);
                    return make_strided3(
                        dJ, count, 6, cols, static_cast<std::int64_t>(cols * 6), 1, 6);
                },
                "model"_a, "q"_a, "v"_a, "frames"_a, "reference"_a = ReferenceFrame::Local,
                nb::kw_only(), "workspace"_a = none,
                "Time derivatives of several frames' Jacobians in one pass, shape (frames, 6, "
                "nv).");
            m.def(
                "body_velocity_derivatives",
                [](Handle& h, const In1<T>& q, const In1<T>& v, int body, ReferenceFrame reference,
                    W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    auto dv_dq = jacobian_output<T>(nb::none(), 6, nv(h));
                    auto dv_dv = jacobian_output<T>(nb::none(), 6, nv(h));
                    articulus::body_velocity_derivatives(h.model, pick_workspace(h, workspace),
                        q.data(), v.data(), body, dv_dq.data, dv_dv.data, reference);
                    return nb::make_tuple(dv_dq.object, dv_dv.object);
                },
                "model"_a, "q"_a, "v"_a, "body"_a, "reference"_a = ReferenceFrame::Local,
                nb::kw_only(), "workspace"_a = none,
                "Dense velocity derivatives (dV/dq, dV/dv) of a body, each (6, nv).");
            m.def(
                "frame_velocity_derivatives",
                [](Handle& h, const In1<T>& q, const In1<T>& v, int frame, ReferenceFrame reference,
                    W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    auto dv_dq = jacobian_output<T>(nb::none(), 6, nv(h));
                    auto dv_dv = jacobian_output<T>(nb::none(), 6, nv(h));
                    articulus::frame_velocity_derivatives(h.model, pick_workspace(h, workspace),
                        q.data(), v.data(), frame, dv_dq.data, dv_dv.data, reference);
                    return nb::make_tuple(dv_dq.object, dv_dv.object);
                },
                "model"_a, "q"_a, "v"_a, "frame"_a, "reference"_a = ReferenceFrame::Local,
                nb::kw_only(), "workspace"_a = none,
                "Dense velocity derivatives (dV/dq, dV/dv) of a registered frame, each (6, nv).");
            m.def(
                "total_mass", [](Handle& h) { return articulus::total_mass(h.model); }, "model"_a,
                "Total mass of the moving bodies (the fixed universe is excluded).");
            m.def(
                "center_of_mass",
                [](Handle& h, const In1<T>& q, const std::optional<In1<T>>& v,
                    const std::optional<In1<T>>& a, W* workspace) -> nb::object {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(a, nv(h), "a");
                    require(!a || v, "center_of_mass needs v when a is given");
                    articulus::Workspace<T>& ws = pick_workspace(h, workspace);
                    articulus::Vec3<T> com, vcom, acom;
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
                    if (!a) {
                        articulus::center_of_mass(h.model, ws, q.data(), v->data(), &com, &vcom);
                        return nb::make_tuple(vec(com), vec(vcom));
                    }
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
                    require_size(q, nq(h), "q");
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
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    auto jacobian = jacobian_output<T>(out, 3, nv(h));
                    articulus::center_of_mass_jacobian_time_derivative(
                        h.model, pick_workspace(h, workspace), q.data(), v.data(), jacobian.data);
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
                    require_size(q, nq(h), "q");
                    articulus::compute_jacobians(h.model, pick_workspace(h, workspace), q.data());
                },
                "model"_a, "q"_a, nb::kw_only(), "workspace"_a = none,
                "Compute the body poses for q and cache the world-frame column of every joint, so "
                "later "
                "cached-state Jacobian queries only transform the requested support path.");
            m.def(
                "compute_jacobians",
                [](Handle& h, W* workspace) {
                    articulus::compute_jacobians(h.model, pick_workspace(h, workspace));
                },
                "model"_a, nb::kw_only(), "workspace"_a = none,
                "Cache the joint columns from the poses already in the workspace "
                "(forward_kinematics).");
            m.def(
                "body_jacobian",
                [](Handle& h, int body, ReferenceFrame reference, W* workspace,
                    const nb::object& out) {
                    auto jacobian = jacobian_output<T>(out, 6, nv(h));
                    articulus::body_jacobian(
                        h.model, pick_workspace(h, workspace), body, jacobian.data, reference);
                    return jacobian.object;
                },
                "model"_a, "body"_a, "reference"_a = ReferenceFrame::Local, nb::kw_only(),
                "workspace"_a = none, "out"_a = none,
                "Body Jacobian from the cached state: needs the poses (forward_kinematics) and "
                "uses the "
                "joint cache when compute_jacobians was called.");
            m.def(
                "frame_jacobian",
                [](Handle& h, int frame, ReferenceFrame reference, W* workspace,
                    const nb::object& out) {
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
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    articulus::compute_jacobians_time_derivative(
                        h.model, pick_workspace(h, workspace), q.data(), v.data());
                },
                "model"_a, "q"_a, "v"_a, nb::kw_only(), "workspace"_a = none,
                "Compute the poses and velocities for (q, v), then cache every joint column and "
                "its time "
                "derivative: later cached-state derivative queries (any target, and the center of "
                "mass) "
                "only apply the target-dependent part. Worth it when several targets are queried.");
            m.def(
                "compute_jacobians_time_derivative",
                [](Handle& h, W* workspace) {
                    articulus::compute_jacobians_time_derivative(
                        h.model, pick_workspace(h, workspace));
                },
                "model"_a, nb::kw_only(), "workspace"_a = none,
                "The same from the poses and velocities already in the workspace "
                "(forward_velocities). "
                "Recomputing poses, velocities or accelerations invalidates the caches.");
            m.def(
                "body_jacobian_time_derivative",
                [](Handle& h, int body, ReferenceFrame reference, W* workspace,
                    const nb::object& out) {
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
                [](Handle& h, int frame, ReferenceFrame reference, W* workspace,
                    const nb::object& out) {
                    auto jacobian = jacobian_output<T>(out, 6, nv(h));
                    articulus::frame_jacobian_time_derivative(
                        h.model, pick_workspace(h, workspace), frame, jacobian.data, reference);
                    return jacobian.object;
                },
                "model"_a, "frame"_a, "reference"_a = ReferenceFrame::Local, nb::kw_only(),
                "workspace"_a = none, "out"_a = none,
                "From the cached state (see body_jacobian_time_derivative).");
            m.def(
                "body_jacobian_time_derivative",
                [](Handle& h, const std::vector<int>& bodies, ReferenceFrame reference,
                    W* workspace) {
                    const std::size_t count = bodies.size();
                    const std::size_t cols = nv(h);
                    Owned<T> dJ(count * cols * 6);
                    articulus::body_jacobian_time_derivative(h.model, pick_workspace(h, workspace),
                        bodies.data(), static_cast<int>(count), dJ.data(), reference);
                    return make_strided3(
                        dJ, count, 6, cols, static_cast<std::int64_t>(cols * 6), 1, 6);
                },
                "model"_a, "bodies"_a, "reference"_a = ReferenceFrame::Local, nb::kw_only(),
                "workspace"_a = none,
                "Multi-body Jacobian time derivatives from the cached state, shape (bodies, 6, "
                "nv).");
            m.def(
                "frame_jacobian_time_derivative",
                [](Handle& h, const std::vector<int>& frames, ReferenceFrame reference,
                    W* workspace) {
                    const std::size_t count = frames.size();
                    const std::size_t cols = nv(h);
                    Owned<T> dJ(count * cols * 6);
                    articulus::frame_jacobian_time_derivative(h.model, pick_workspace(h, workspace),
                        frames.data(), static_cast<int>(count), dJ.data(), reference);
                    return make_strided3(
                        dJ, count, 6, cols, static_cast<std::int64_t>(cols * 6), 1, 6);
                },
                "model"_a, "frames"_a, "reference"_a = ReferenceFrame::Local, nb::kw_only(),
                "workspace"_a = none,
                "Multi-frame Jacobian time derivatives from the cached state, shape (frames, 6, "
                "nv).");
            m.def(
                "body_velocity_derivatives",
                [](Handle& h, int body, ReferenceFrame reference, W* workspace) {
                    auto dv_dq = jacobian_output<T>(nb::none(), 6, nv(h));
                    auto dv_dv = jacobian_output<T>(nb::none(), 6, nv(h));
                    articulus::body_velocity_derivatives(h.model, pick_workspace(h, workspace),
                        body, dv_dq.data, dv_dv.data, reference);
                    return nb::make_tuple(dv_dq.object, dv_dv.object);
                },
                "model"_a, "body"_a, "reference"_a = ReferenceFrame::Local, nb::kw_only(),
                "workspace"_a = none,
                "From the cached state (needs poses and velocities; reuses cached Jacobians).");
            m.def(
                "frame_velocity_derivatives",
                [](Handle& h, int frame, ReferenceFrame reference, W* workspace) {
                    auto dv_dq = jacobian_output<T>(nb::none(), 6, nv(h));
                    auto dv_dv = jacobian_output<T>(nb::none(), 6, nv(h));
                    articulus::frame_velocity_derivatives(h.model, pick_workspace(h, workspace),
                        frame, dv_dq.data, dv_dv.data, reference);
                    return nb::make_tuple(dv_dq.object, dv_dv.object);
                },
                "model"_a, "frame"_a, "reference"_a = ReferenceFrame::Local, nb::kw_only(),
                "workspace"_a = none, "From the cached state (see body_velocity_derivatives).");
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
                "check_joint_space_inertia",
                [](const Handle& h) { articulus::check_joint_space_inertia(h.model); }, "model"_a,
                "Raise ValueError when the joint-space inertia is singular: a joint whose subtree "
                "has no inertia about its motion, for which aba returns NaN. load_urdf runs it "
                "(check_inertia=True); call it after building or editing a model in code.");
            m.def(
                "rnea",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& a,
                    const std::optional<In2<T>>& external_forces,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In1<T>>& contact_forces, W* workspace,
                    const nb::object& out) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(a, nv(h), "a");
                    require_shape(external_forces, bodies(h), 6, "external_forces");
                    ExternalForces<T> external(h, external_forces);
                    auto tau = vector_output<T>(out, nv(h));
                    ContactArguments<T> contact(
                        contacts, contact_forces, std::optional<In1<T>> { }, 1);
                    contact.call([&](const auto&... forces) {
                        articulus::rnea(h.model, pick_workspace(h, workspace), q.data(), v.data(),
                            a.data(), external.data, forces..., tau.data);
                    });
                    return tau.object;
                },
                "model"_a, "q"_a, "v"_a, "a"_a, nb::kw_only(), "external_forces"_a = none,
                "contacts"_a = none, "contact_forces"_a = none, "workspace"_a = none,
                "out"_a = none,
                "Inverse dynamics: the joint torques tau for the motion (q, v, a), with gravity "
                "and optional body-local external wrenches (num_bodies, 6).");
            m.def(
                "aba",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& tau,
                    const std::optional<In2<T>>& external_forces,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In1<T>>& contact_forces, W* workspace,
                    const nb::object& out) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(tau, nv(h), "tau");
                    require_shape(external_forces, bodies(h), 6, "external_forces");
                    ExternalForces<T> external(h, external_forces);
                    auto a = vector_output<T>(out, nv(h));
                    ContactArguments<T> contact(
                        contacts, contact_forces, std::optional<In1<T>> { }, 1);
                    contact.call([&](const auto&... forces) {
                        articulus::aba(h.model, pick_workspace(h, workspace), q.data(), v.data(),
                            tau.data(), external.data, forces..., a.data);
                    });
                    return a.object;
                },
                "model"_a, "q"_a, "v"_a, "tau"_a, nb::kw_only(), "external_forces"_a = none,
                "contacts"_a = none, "contact_forces"_a = none, "workspace"_a = none,
                "out"_a = none,
                "Forward dynamics: the joint accelerations for the torques tau (articulated-body "
                "algorithm). Raises if a joint-space inertia is not positive.");
            m.def(
                "crba",
                [](Handle& h, const In1<T>& q, W* workspace, const nb::object& out) {
                    require_size(q, nq(h), "q");
                    auto mass = matrix_output<T>(out, nv(h), nv(h));
                    articulus::crba(h.model, pick_workspace(h, workspace), q.data(), mass.data);
                    return mass.object;
                },
                "model"_a, "q"_a, nb::kw_only(), "workspace"_a = none, "out"_a = none,
                "The (nv, nv) joint-space mass matrix M(q).");
            m.def(
                "inverse_mass_matrix",
                [](Handle& h, const In1<T>& q, W* workspace, const nb::object& out) {
                    require_size(q, nq(h), "q");
                    auto inverse = matrix_output<T>(out, nv(h), nv(h));
                    articulus::inverse_mass_matrix(
                        h.model, pick_workspace(h, workspace), q.data(), inverse.data);
                    return inverse.object;
                },
                "model"_a, "q"_a, nb::kw_only(), "workspace"_a = none, "out"_a = none,
                "The inverse of the mass matrix, computed without a dense solve.");
            m.def(
                "rnea_derivatives",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& a,
                    const std::optional<In2<T>>& external_forces,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In1<T>>& contact_forces, W* workspace,
                    bool mass_matrix) -> nb::object {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(a, nv(h), "a");
                    require_shape(external_forces, bodies(h), 6, "external_forces");
                    ExternalForces<T> external(h, external_forces);
                    auto dq = matrix_output<T>(nb::none(), nv(h), nv(h));
                    auto dv = matrix_output<T>(nb::none(), nv(h), nv(h));
                    ContactArguments<T> contact(
                        contacts, contact_forces, std::optional<In1<T>> { }, 1);
                    if (!mass_matrix) {
                        contact.call([&](const auto&... forces) {
                            articulus::rnea_derivatives(h.model, pick_workspace(h, workspace),
                                pick_derivatives(h, workspace), q.data(), v.data(), a.data(),
                                external.data, forces..., dq.data, dv.data);
                        });
                        return nb::make_tuple(dq.object, dv.object);
                    }
                    auto mass = matrix_output<T>(nb::none(), nv(h), nv(h));
                    contact.call([&](const auto&... forces) {
                        articulus::rnea_derivatives(h.model, pick_workspace(h, workspace),
                            pick_derivatives(h, workspace), q.data(), v.data(), a.data(),
                            external.data, forces..., dq.data, dv.data, mass.data);
                    });
                    return nb::make_tuple(dq.object, dv.object, mass.object);
                },
                "model"_a, "q"_a, "v"_a, "a"_a, nb::kw_only(), "external_forces"_a = none,
                "contacts"_a = none, "contact_forces"_a = none, "workspace"_a = none,
                "mass_matrix"_a = false,
                "(dtau/dq, dtau/dv), each (nv, nv), or (dtau/dq, dtau/dv, M) when "
                "mass_matrix=True. The derivative with respect to q is with respect to the "
                "tangent (right-trivialized).");
            m.def(
                "aba_derivatives",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& tau,
                    const std::optional<In2<T>>& external_forces,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In1<T>>& contact_forces, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(tau, nv(h), "tau");
                    require_shape(external_forces, bodies(h), 6, "external_forces");
                    ExternalForces<T> external(h, external_forces);
                    auto dq = matrix_output<T>(nb::none(), nv(h), nv(h));
                    auto dv = matrix_output<T>(nb::none(), nv(h), nv(h));
                    auto dtau = matrix_output<T>(nb::none(), nv(h), nv(h));
                    auto a = vector_output<T>(nb::none(), nv(h));
                    ContactArguments<T> contact(
                        contacts, contact_forces, std::optional<In1<T>> { }, 1);
                    contact.call([&](const auto&... forces) {
                        articulus::aba_derivatives(h.model, pick_workspace(h, workspace),
                            pick_derivatives(h, workspace), q.data(), v.data(), tau.data(),
                            external.data, forces..., dq.data, dv.data, dtau.data, a.data);
                    });
                    return nb::make_tuple(dq.object, dv.object, dtau.object, a.object);
                },
                "model"_a, "q"_a, "v"_a, "tau"_a, nb::kw_only(), "external_forces"_a = none,
                "contacts"_a = none, "contact_forces"_a = none, "workspace"_a = none,
                "(da/dq, da/dv, da/dtau, a): the derivatives of the forward dynamics (da/dtau is "
                "the inverse mass matrix) and the acceleration itself.");

            // ---- forward-mode (JVP) and reverse-mode (VJP) companions ----------------------
            m.def(
                "rnea_jvp",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& a, const In1<T>& dq,
                    const In1<T>& dv, const In1<T>& da,
                    const std::optional<In2<T>>& external_forces,
                    const std::optional<In2<T>>& external_force_tangents,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In1<T>>& contact_forces,
                    const std::optional<In1<T>>& contact_force_tangents,
                    const nb::object& param_tangents, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(a, nv(h), "a");
                    require_size(dq, nv(h), "dq");
                    require_size(dv, nv(h), "dv");
                    require_size(da, nv(h), "da");
                    require_shape(external_forces, bodies(h), 6, "external_forces");
                    require_shape(external_force_tangents, bodies(h), 6, "external_force_tangents");
                    ExternalForces<T> external(h, external_forces);
                    ExternalForces<T> external_tangent(h, external_force_tangents);
                    auto tau = vector_output<T>(nb::none(), nv(h));
                    auto dtau = vector_output<T>(nb::none(), nv(h));
                    ContactArguments<T> contact(
                        contacts, contact_forces, contact_force_tangents, 1);
                    HostParameterTangents<T> params(param_tangents, 1, bodies(h), nv(h), false);
                    if (params.active()) {
                        articulus::rnea_jvp(h.model, pick_workspace(h, workspace),
                            pick_jvp(h, workspace), q.data(), v.data(), a.data(), dq.data(),
                            dv.data(), da.data(), params.get(), tau.data, dtau.data, external.data,
                            external_tangent.data, contact ? &contact.forces : nullptr);
                    } else {
                        contact.call([&](const auto&... forces) {
                            articulus::rnea_jvp(h.model, pick_workspace(h, workspace),
                                pick_jvp(h, workspace), q.data(), v.data(), a.data(), dq.data(),
                                dv.data(), da.data(), external.data, external_tangent.data,
                                forces..., tau.data, dtau.data);
                        });
                    }
                    return nb::make_tuple(tau.object, dtau.object);
                },
                "model"_a, "q"_a, "v"_a, "a"_a, "dq"_a, "dv"_a, "da"_a, nb::kw_only(),
                "external_forces"_a = none, "external_force_tangents"_a = none, "contacts"_a = none,
                "contact_forces"_a = none, "contact_force_tangents"_a = none,
                "param_tangents"_a = none, "workspace"_a = none,
                "Forward-mode (JVP) companion to rnea: (tau, dtau) for the tangent direction "
                "(dq, dv, da) and optional param_tangents.");
            m.def(
                "rnea_jvp",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& a, const In2<T>& dq,
                    const In2<T>& dv, const In2<T>& da,
                    const std::optional<In2<T>>& external_forces,
                    const std::optional<In3<T>>& external_force_tangents,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In1<T>>& contact_forces,
                    const std::optional<In2<T>>& contact_force_tangents,
                    const nb::object& param_tangents, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(a, nv(h), "a");
                    const std::size_t count = dq.shape(0);
                    require(count >= 1, "tangent count must be >= 1");
                    require_shape(dq, count, nv(h), "dq");
                    require_shape(dv, count, nv(h), "dv");
                    require_shape(da, count, nv(h), "da");
                    require_shape(external_forces, bodies(h), 6, "external_forces");
                    require(!external_force_tangents
                            || (external_force_tangents->shape(0) == count
                                && external_force_tangents->shape(1) == bodies(h)
                                && external_force_tangents->shape(2) == 6),
                        "external_force_tangents must have shape (count, num_bodies, 6)");
                    ExternalForces<T> external(h, external_forces);
                    auto tau = vector_output<T>(nb::none(), nv(h));
                    Owned<T> dtau(count * nv(h));
                    ContactArguments<T> contact(
                        contacts, contact_forces, contact_force_tangents, 1, count);
                    HostParameterTangents<T> params(param_tangents, count, bodies(h), nv(h), true);
                    auto group
                        = articulus::TangentGroup<T>(static_cast<int>(count))
                              .with_dq(dq.data())
                              .with_dv(dv.data())
                              .with_da(da.data())
                              .with_external_forces(external_force_tangents
                                      ? external_force_tangents->data()
                                      : nullptr)
                              .with_contact_forces(contact ? contact.forces.tangents : nullptr)
                              .with_parameters(params.get());
                    const auto* c_ptr = contact ? &contact.forces : nullptr;
                    articulus::rnea_jvp(h.model, pick_workspace(h, workspace),
                        pick_jvp(h, workspace), q.data(), v.data(), a.data(), group, external.data,
                        tau.data, dtau.data(), c_ptr);
                    return nb::make_tuple(tau.object, make_matrix(dtau, count, nv(h), false));
                },
                "model"_a, "q"_a, "v"_a, "a"_a, "dq"_a, "dv"_a, "da"_a, nb::kw_only(),
                "external_forces"_a = none, "external_force_tangents"_a = none, "contacts"_a = none,
                "contact_forces"_a = none, "contact_force_tangents"_a = none,
                "param_tangents"_a = none, "workspace"_a = none,
                "Multi-tangent JVP companion to rnea: (tau (nv,), dtau (count, nv)).");
            m.def(
                "mass_matvec",
                [](Handle& h, const In1<T>& q, const In1<T>& x, W* workspace,
                    const nb::object& out) {
                    require_size(q, nq(h), "q");
                    require_size(x, nv(h), "x");
                    auto Mx = vector_output<T>(out, nv(h));
                    articulus::mass_matvec(h.model, pick_workspace(h, workspace),
                        pick_jvp(h, workspace), q.data(), x.data(), Mx.data);
                    return Mx.object;
                },
                "model"_a, "q"_a, "x"_a, nb::kw_only(), "workspace"_a = none, "out"_a = none,
                "M(q) @ x directly, without assembling M.");
            m.def(
                "aba_jvp",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& tau, const In1<T>& dq,
                    const In1<T>& dv, const In1<T>& dtau,
                    const std::optional<In2<T>>& external_forces,
                    const std::optional<In2<T>>& external_force_tangents,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In1<T>>& contact_forces,
                    const std::optional<In1<T>>& contact_force_tangents,
                    const nb::object& param_tangents, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(tau, nv(h), "tau");
                    require_size(dq, nv(h), "dq");
                    require_size(dv, nv(h), "dv");
                    require_size(dtau, nv(h), "dtau");
                    require_shape(external_forces, bodies(h), 6, "external_forces");
                    require_shape(external_force_tangents, bodies(h), 6, "external_force_tangents");
                    ExternalForces<T> external(h, external_forces);
                    ExternalForces<T> external_tangent(h, external_force_tangents);
                    auto a = vector_output<T>(nb::none(), nv(h));
                    auto da = vector_output<T>(nb::none(), nv(h));
                    ContactArguments<T> contact(
                        contacts, contact_forces, contact_force_tangents, 1);
                    HostParameterTangents<T> params(param_tangents, 1, bodies(h), nv(h), false);
                    if (params.active()) {
                        articulus::aba_jvp(h.model, pick_workspace(h, workspace),
                            pick_jvp(h, workspace), q.data(), v.data(), tau.data(), dq.data(),
                            dv.data(), dtau.data(), params.get(), a.data, da.data, external.data,
                            external_tangent.data, contact ? &contact.forces : nullptr);
                    } else {
                        contact.call([&](const auto&... forces) {
                            articulus::aba_jvp(h.model, pick_workspace(h, workspace),
                                pick_jvp(h, workspace), q.data(), v.data(), tau.data(), dq.data(),
                                dv.data(), dtau.data(), external.data, external_tangent.data,
                                forces..., a.data, da.data);
                        });
                    }
                    return nb::make_tuple(a.object, da.object);
                },
                "model"_a, "q"_a, "v"_a, "tau"_a, "dq"_a, "dv"_a, "dtau"_a, nb::kw_only(),
                "external_forces"_a = none, "external_force_tangents"_a = none, "contacts"_a = none,
                "contact_forces"_a = none, "contact_force_tangents"_a = none,
                "param_tangents"_a = none, "workspace"_a = none,
                "Forward-mode (JVP) companion to aba: (a, da) for the tangent direction "
                "(dq, dv, dtau) and optional param_tangents.");
            m.def(
                "aba_jvp",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& tau, const In2<T>& dq,
                    const In2<T>& dv, const In2<T>& dtau,
                    const std::optional<In2<T>>& external_forces,
                    const std::optional<In3<T>>& external_force_tangents,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In1<T>>& contact_forces,
                    const std::optional<In2<T>>& contact_force_tangents,
                    const nb::object& param_tangents, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(tau, nv(h), "tau");
                    const std::size_t count = dq.shape(0);
                    require(count >= 1, "tangent count must be >= 1");
                    require_shape(dq, count, nv(h), "dq");
                    require_shape(dv, count, nv(h), "dv");
                    require_shape(dtau, count, nv(h), "dtau");
                    require_shape(external_forces, bodies(h), 6, "external_forces");
                    require(!external_force_tangents
                            || (external_force_tangents->shape(0) == count
                                && external_force_tangents->shape(1) == bodies(h)
                                && external_force_tangents->shape(2) == 6),
                        "external_force_tangents must have shape (count, num_bodies, 6)");
                    ExternalForces<T> external(h, external_forces);
                    auto a = vector_output<T>(nb::none(), nv(h));
                    Owned<T> da(count * nv(h));
                    ContactArguments<T> contact(
                        contacts, contact_forces, contact_force_tangents, 1, count);
                    HostParameterTangents<T> params(param_tangents, count, bodies(h), nv(h), true);
                    auto group
                        = articulus::TangentGroup<T>(static_cast<int>(count))
                              .with_dq(dq.data())
                              .with_dv(dv.data())
                              .with_dtau(dtau.data())
                              .with_external_forces(external_force_tangents
                                      ? external_force_tangents->data()
                                      : nullptr)
                              .with_contact_forces(contact ? contact.forces.tangents : nullptr)
                              .with_parameters(params.get());
                    const auto* c_ptr = contact ? &contact.forces : nullptr;
                    articulus::aba_jvp(h.model, pick_workspace(h, workspace),
                        pick_jvp(h, workspace), q.data(), v.data(), tau.data(), group,
                        external.data, a.data, da.data(), c_ptr);
                    return nb::make_tuple(a.object, make_matrix(da, count, nv(h), false));
                },
                "model"_a, "q"_a, "v"_a, "tau"_a, "dq"_a, "dv"_a, "dtau"_a, nb::kw_only(),
                "external_forces"_a = none, "external_force_tangents"_a = none, "contacts"_a = none,
                "contact_forces"_a = none, "contact_force_tangents"_a = none,
                "param_tangents"_a = none, "workspace"_a = none,
                "Multi-tangent JVP companion to aba: (a (nv,), da (count, nv)).");
            m.def(
                "inverse_mass_matvec",
                [](Handle& h, const In1<T>& q, const In1<T>& x, W* workspace,
                    const nb::object& out) {
                    require_size(q, nq(h), "q");
                    require_size(x, nv(h), "x");
                    auto z = vector_output<T>(out, nv(h));
                    articulus::inverse_mass_matvec(h.model, pick_workspace(h, workspace),
                        pick_jvp(h, workspace), q.data(), x.data(), z.data);
                    return z.object;
                },
                "model"_a, "q"_a, "x"_a, nb::kw_only(), "workspace"_a = none, "out"_a = none,
                "M(q)^-1 @ x directly, without assembling the inverse mass matrix.");
            m.def(
                "frame_kinematics",
                [](Handle& h, const In1<T>& q, const std::vector<int>& frames,
                    const std::optional<In1<T>>& v, const std::optional<In1<T>>& a, W* workspace,
                    ReferenceFrame reference) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(a, nv(h), "a");
                    require(!a || v, "frame_kinematics needs v when a is given");
                    const std::size_t count = frames.size();
                    Owned<T> pose(count * 12), velocity(count * 6), acceleration(count * 6);
                    articulus::frame_kinematics(h.model, pick_workspace(h, workspace), q.data(),
                        v ? v->data() : nullptr, a ? a->data() : nullptr, frames.data(),
                        static_cast<int>(count), pose.data(), v ? velocity.data() : nullptr,
                        a ? acceleration.data() : nullptr, reference);
                    return nb::make_tuple(make_matrix(pose, count, 12, false),
                        v ? make_matrix(velocity, count, 6, false) : nb::none(),
                        a ? make_matrix(acceleration, count, 6, false) : nb::none());
                },
                "model"_a, "q"_a, "frames"_a, "v"_a = none, "a"_a = none, nb::kw_only(),
                "workspace"_a = none, "reference"_a = ReferenceFrame::Local,
                "World poses and velocities and accelerations of some frames in `reference` "
                "(local by default): (pose, velocity, acceleration). pose is (frames, 12), the "
                "rotation row-major and then the translation; the others are (frames, 6), angular "
                "first, or None without v or a. Accelerations exclude gravity.");
            m.def(
                "frame_kinematics_jvp",
                [](Handle& h, const In1<T>& q, const std::vector<int>& frames, const In1<T>& dq,
                    const std::optional<In1<T>>& v, const std::optional<In1<T>>& dv,
                    const std::optional<In1<T>>& a, const std::optional<In1<T>>& da, W* workspace,
                    ReferenceFrame reference) {
                    require_size(q, nq(h), "q");
                    require_size(dq, nv(h), "dq");
                    require_size(v, nv(h), "v");
                    require_size(dv, nv(h), "dv");
                    require_size(a, nv(h), "a");
                    require_size(da, nv(h), "da");
                    require(!dv || v, "frame_kinematics_jvp needs v when dv is given");
                    require(!a || (v && dv), "frame_kinematics_jvp needs v and dv when a is given");
                    const std::size_t count = frames.size();
                    Owned<T> pose(count * 6), velocity(count * 6), acceleration(count * 6);
                    articulus::frame_kinematics_jvp(h.model, pick_workspace(h, workspace),
                        pick_jvp(h, workspace), q.data(), v ? v->data() : nullptr,
                        a ? a->data() : nullptr, dq.data(), dv ? dv->data() : nullptr,
                        da ? da->data() : nullptr, frames.data(), static_cast<int>(count),
                        pose.data(), dv ? velocity.data() : nullptr,
                        a ? acceleration.data() : nullptr, static_cast<T*>(nullptr),
                        static_cast<T*>(nullptr), static_cast<T*>(nullptr), reference);
                    return nb::make_tuple(make_matrix(pose, count, 6, false),
                        dv ? make_matrix(velocity, count, 6, false) : nb::none(),
                        a ? make_matrix(acceleration, count, 6, false) : nb::none());
                },
                "model"_a, "q"_a, "frames"_a, "dq"_a, "v"_a = none, "dv"_a = none, "a"_a = none,
                "da"_a = none, nb::kw_only(), "workspace"_a = none,
                "reference"_a = ReferenceFrame::Local,
                "Analytical tangents of frame_kinematics in `reference`: (pose_tangent, "
                "velocity_tangent, acceleration_tangent), each (frames, 6) or None. A pose's "
                "tangent is the frame's local twist.");
            m.def(
                "frame_kinematics_vjp",
                [](Handle& h, const In1<T>& q, const std::vector<int>& frames,
                    const std::optional<In2<T>>& pose_bar,
                    const std::optional<In2<T>>& velocity_bar,
                    const std::optional<In2<T>>& acceleration_bar, const std::optional<In1<T>>& v,
                    const std::optional<In1<T>>& a, W* workspace, ReferenceFrame reference) {
                    require_size(q, nq(h), "q");
                    require_shape(pose_bar, frames.size(), 6, "pose_bar");
                    require_shape(velocity_bar, frames.size(), 6, "velocity_bar");
                    require_shape(acceleration_bar, frames.size(), 6, "acceleration_bar");
                    require_size(v, nv(h), "v");
                    require_size(a, nv(h), "a");
                    require(!velocity_bar || v, "frame_kinematics_vjp needs v with velocity_bar");
                    require(!acceleration_bar || (v && a),
                        "frame_kinematics_vjp needs v and a with acceleration_bar");
                    auto q_bar = vector_output<T>(nb::none(), nv(h));
                    auto v_bar = vector_output<T>(nb::none(), nv(h));
                    auto a_bar = vector_output<T>(nb::none(), nv(h));
                    articulus::frame_kinematics_vjp(h.model, pick_workspace(h, workspace),
                        pick_vjp(h, workspace), q.data(), v ? v->data() : nullptr,
                        a ? a->data() : nullptr, frames.data(), static_cast<int>(frames.size()),
                        pose_bar ? pose_bar->data() : nullptr,
                        velocity_bar ? velocity_bar->data() : nullptr,
                        acceleration_bar ? acceleration_bar->data() : nullptr, q_bar.data,
                        v_bar.data, a_bar.data, reference);
                    return nb::make_tuple(q_bar.object, v_bar.object, a_bar.object);
                },
                "model"_a, "q"_a, "frames"_a, "pose_bar"_a = none, "velocity_bar"_a = none,
                "acceleration_bar"_a = none, "v"_a = none, "a"_a = none, nb::kw_only(),
                "workspace"_a = none, "reference"_a = ReferenceFrame::Local,
                "Analytical cotangents of frame_kinematics in `reference`, each given bar "
                "(frames, 6): (q_bar, v_bar, a_bar).");
            m.def(
                "frame_jacobian",
                [](Handle& h, const In1<T>& q, const std::vector<int>& frames,
                    ReferenceFrame reference, W* workspace) {
                    require_size(q, nq(h), "q");
                    const std::size_t count = frames.size();
                    const std::size_t cols = nv(h);
                    Owned<T> J(count * cols * 6);
                    articulus::frame_jacobian_jvp(h.model, pick_workspace(h, workspace), q.data(),
                        static_cast<const T*>(nullptr), frames.data(), static_cast<int>(count),
                        J.data(), static_cast<T*>(nullptr), reference);
                    return make_strided3(
                        J, count, 6, cols, static_cast<std::int64_t>(cols * 6), 1, 6);
                },
                "model"_a, "q"_a, "frames"_a, "reference"_a = ReferenceFrame::Local, nb::kw_only(),
                "workspace"_a = none,
                "Several frames' (frames, 6, nv) Jacobians in `reference` in one support pass.");
            m.def(
                "frame_velocity_derivatives",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const std::vector<int>& frames,
                    ReferenceFrame reference, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    const std::size_t count = frames.size(), cols = nv(h);
                    Owned<T> dv_dq(count * cols * 6), dv_dv(count * cols * 6);
                    articulus::frame_velocity_derivatives(h.model, pick_workspace(h, workspace),
                        q.data(), v.data(), frames.data(), static_cast<int>(count), dv_dq.data(),
                        dv_dv.data(), static_cast<T*>(nullptr), reference);
                    return nb::make_tuple(make_strided3(dv_dq, count, 6, cols,
                                              static_cast<std::int64_t>(cols * 6), 1, 6),
                        make_strided3(
                            dv_dv, count, 6, cols, static_cast<std::int64_t>(cols * 6), 1, 6));
                },
                "model"_a, "q"_a, "v"_a, "frames"_a, "reference"_a = ReferenceFrame::Local,
                nb::kw_only(), "workspace"_a = none,
                "Dense velocity derivatives (dV/dq, dV/dv) of several frames, each (frames, 6, "
                "nv).");
            m.def(
                "frame_acceleration_derivatives",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& a, int frame,
                    ReferenceFrame reference, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(a, nv(h), "a");
                    const std::size_t cols = nv(h);
                    Owned<T> da_dq(cols * 6), da_dv(cols * 6), da_da(cols * 6);
                    articulus::frame_acceleration_derivatives(h.model, pick_workspace(h, workspace),
                        q.data(), v.data(), a.data(), frame, da_dq.data(), da_dv.data(),
                        da_da.data(), static_cast<T*>(nullptr), reference);
                    return nb::make_tuple(make_matrix(da_dq, 6, cols, true),
                        make_matrix(da_dv, 6, cols, true), make_matrix(da_da, 6, cols, true));
                },
                "model"_a, "q"_a, "v"_a, "a"_a, "frame"_a, "reference"_a = ReferenceFrame::Local,
                nb::kw_only(), "workspace"_a = none,
                "Dense acceleration derivatives (dA/dq, dA/dv, dA/da) of a frame, each (6, nv).");
            m.def(
                "frame_acceleration_derivatives",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& a,
                    const std::vector<int>& frames, ReferenceFrame reference, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(a, nv(h), "a");
                    const std::size_t count = frames.size(), cols = nv(h);
                    Owned<T> da_dq(count * cols * 6), da_dv(count * cols * 6),
                        da_da(count * cols * 6);
                    articulus::frame_acceleration_derivatives(h.model, pick_workspace(h, workspace),
                        q.data(), v.data(), a.data(), frames.data(), static_cast<int>(count),
                        da_dq.data(), da_dv.data(), da_da.data(), static_cast<T*>(nullptr),
                        reference);
                    return nb::make_tuple(make_strided3(da_dq, count, 6, cols,
                                              static_cast<std::int64_t>(cols * 6), 1, 6),
                        make_strided3(
                            da_dv, count, 6, cols, static_cast<std::int64_t>(cols * 6), 1, 6),
                        make_strided3(
                            da_da, count, 6, cols, static_cast<std::int64_t>(cols * 6), 1, 6));
                },
                "model"_a, "q"_a, "v"_a, "a"_a, "frames"_a, "reference"_a = ReferenceFrame::Local,
                nb::kw_only(), "workspace"_a = none,
                "Dense acceleration derivatives (dA/dq, dA/dv, dA/da) of several frames, each "
                "(frames, 6, nv).");
            m.def(
                "frame_jacobian_jvp",
                [](Handle& h, const In1<T>& q, const In1<T>& dq, int frame, W* workspace,
                    ReferenceFrame reference) {
                    require_size(q, nq(h), "q");
                    require_size(dq, nv(h), "dq");
                    Owned<T> J(nv(h) * 6), dJ(nv(h) * 6);
                    articulus::frame_jacobian_jvp(h.model, pick_workspace(h, workspace), q.data(),
                        dq.data(), frame, J.data(), dJ.data(), reference);
                    return nb::make_tuple(
                        make_matrix(J, 6, nv(h), true), make_matrix(dJ, 6, nv(h), true));
                },
                "model"_a, "q"_a, "dq"_a, "frame"_a, nb::kw_only(), "workspace"_a = none,
                "reference"_a = ReferenceFrame::Local,
                "A frame's (6, nv) Jacobian in `reference` and its analytical tangent along dq.");
            m.def(
                "frame_jacobian_jvp",
                [](Handle& h, const In1<T>& q, const In1<T>& dq, const std::vector<int>& frames,
                    W* workspace, ReferenceFrame reference) {
                    require_size(q, nq(h), "q");
                    require_size(dq, nv(h), "dq");
                    const std::size_t count = frames.size();
                    const std::size_t cols = nv(h);
                    Owned<T> J(count * cols * 6), dJ(count * cols * 6);
                    articulus::frame_jacobian_jvp(h.model, pick_workspace(h, workspace), q.data(),
                        dq.data(), frames.data(), static_cast<int>(count), J.data(), dJ.data(),
                        reference);
                    const auto stride_f = static_cast<std::int64_t>(cols * 6);
                    return nb::make_tuple(make_strided3(J, count, 6, cols, stride_f, 1, 6),
                        make_strided3(dJ, count, 6, cols, stride_f, 1, 6));
                },
                "model"_a, "q"_a, "dq"_a, "frames"_a, nb::kw_only(), "workspace"_a = none,
                "reference"_a = ReferenceFrame::Local,
                "Several frames' (frames, 6, nv) Jacobians in `reference` and tangents along dq.");
            m.def(
                "frame_jacobian_vjp",
                [](Handle& h, const In1<T>& q, int frame, const In2<T>& jacobian_bar, W* workspace,
                    ReferenceFrame reference) {
                    require_size(q, nq(h), "q");
                    require(jacobian_bar.shape(0) == nv(h) && jacobian_bar.shape(1) == 6,
                        "jacobian_bar must have shape (nv, 6)");
                    auto q_bar = vector_output<T>(nb::none(), nv(h));
                    articulus::frame_jacobian_vjp(h.model, pick_workspace(h, workspace), q.data(),
                        frame, jacobian_bar.data(), q_bar.data, reference);
                    return q_bar.object;
                },
                "model"_a, "q"_a, "frame"_a, "jacobian_bar"_a, nb::kw_only(), "workspace"_a = none,
                "reference"_a = ReferenceFrame::Local,
                "The q cotangent of a frame's Jacobian in `reference`, for a cotangent (nv, 6) on "
                "its columns, without any second-order tensor.");
            m.def(
                "frame_jacobian_vjp",
                [](Handle& h, const In1<T>& q, const std::vector<int>& frames,
                    const In3<T>& jacobian_bar, W* workspace, ReferenceFrame reference) {
                    require_size(q, nq(h), "q");
                    require(jacobian_bar.shape(0) == frames.size() && jacobian_bar.shape(1) == nv(h)
                            && jacobian_bar.shape(2) == 6,
                        "jacobian_bar must have shape (frames, nv, 6)");
                    auto q_bar = vector_output<T>(nb::none(), nv(h));
                    articulus::frame_jacobian_vjp(h.model, pick_workspace(h, workspace), q.data(),
                        frames.data(), static_cast<int>(frames.size()), jacobian_bar.data(),
                        q_bar.data, reference);
                    return q_bar.object;
                },
                "model"_a, "q"_a, "frames"_a, "jacobian_bar"_a, nb::kw_only(), "workspace"_a = none,
                "reference"_a = ReferenceFrame::Local,
                "The q cotangent of several frames' Jacobians in `reference`, for a cotangent "
                "(frames, nv, 6) on their columns.");
            m.def(
                "body_jacobian",
                [](Handle& h, const In1<T>& q, const std::vector<int>& bodies,
                    ReferenceFrame reference, W* workspace) {
                    require_size(q, nq(h), "q");
                    const std::size_t count = bodies.size();
                    const std::size_t cols = nv(h);
                    Owned<T> J(count * cols * 6);
                    articulus::body_jacobian_jvp(h.model, pick_workspace(h, workspace), q.data(),
                        static_cast<const T*>(nullptr), bodies.data(), static_cast<int>(count),
                        J.data(), static_cast<T*>(nullptr), reference);
                    return make_strided3(
                        J, count, 6, cols, static_cast<std::int64_t>(cols * 6), 1, 6);
                },
                "model"_a, "q"_a, "bodies"_a, "reference"_a = ReferenceFrame::Local, nb::kw_only(),
                "workspace"_a = none,
                "Several bodies' (bodies, 6, nv) Jacobians in `reference` in one support pass.");
            m.def(
                "body_jacobian_jvp",
                [](Handle& h, const In1<T>& q, const In1<T>& dq, int body, W* workspace,
                    ReferenceFrame reference) {
                    require_size(q, nq(h), "q");
                    require_size(dq, nv(h), "dq");
                    Owned<T> J(nv(h) * 6), dJ(nv(h) * 6);
                    articulus::body_jacobian_jvp(h.model, pick_workspace(h, workspace), q.data(),
                        dq.data(), body, J.data(), dJ.data(), reference);
                    return nb::make_tuple(
                        make_matrix(J, 6, nv(h), true), make_matrix(dJ, 6, nv(h), true));
                },
                "model"_a, "q"_a, "dq"_a, "body"_a, nb::kw_only(), "workspace"_a = none,
                "reference"_a = ReferenceFrame::Local,
                "A body's (6, nv) Jacobian in `reference` and its analytical tangent along dq.");
            m.def(
                "body_jacobian_jvp",
                [](Handle& h, const In1<T>& q, const In1<T>& dq, const std::vector<int>& bodies,
                    W* workspace, ReferenceFrame reference) {
                    require_size(q, nq(h), "q");
                    require_size(dq, nv(h), "dq");
                    const std::size_t count = bodies.size();
                    const std::size_t cols = nv(h);
                    Owned<T> J(count * cols * 6), dJ(count * cols * 6);
                    articulus::body_jacobian_jvp(h.model, pick_workspace(h, workspace), q.data(),
                        dq.data(), bodies.data(), static_cast<int>(count), J.data(), dJ.data(),
                        reference);
                    const auto stride_b = static_cast<std::int64_t>(cols * 6);
                    return nb::make_tuple(make_strided3(J, count, 6, cols, stride_b, 1, 6),
                        make_strided3(dJ, count, 6, cols, stride_b, 1, 6));
                },
                "model"_a, "q"_a, "dq"_a, "bodies"_a, nb::kw_only(), "workspace"_a = none,
                "reference"_a = ReferenceFrame::Local,
                "Several bodies' (bodies, 6, nv) Jacobians in `reference` and tangents along dq.");
            m.def(
                "body_jacobian_vjp",
                [](Handle& h, const In1<T>& q, int body, const In2<T>& jacobian_bar, W* workspace,
                    ReferenceFrame reference) {
                    require_size(q, nq(h), "q");
                    require(jacobian_bar.shape(0) == nv(h) && jacobian_bar.shape(1) == 6,
                        "jacobian_bar must have shape (nv, 6)");
                    auto q_bar = vector_output<T>(nb::none(), nv(h));
                    articulus::body_jacobian_vjp(h.model, pick_workspace(h, workspace), q.data(),
                        body, jacobian_bar.data(), q_bar.data, reference);
                    return q_bar.object;
                },
                "model"_a, "q"_a, "body"_a, "jacobian_bar"_a, nb::kw_only(), "workspace"_a = none,
                "reference"_a = ReferenceFrame::Local,
                "The q cotangent of a body's Jacobian in `reference`, for a cotangent (nv, 6) on "
                "its columns, without any second-order tensor.");
            m.def(
                "body_jacobian_vjp",
                [](Handle& h, const In1<T>& q, const std::vector<int>& bodies,
                    const In3<T>& jacobian_bar, W* workspace, ReferenceFrame reference) {
                    require_size(q, nq(h), "q");
                    require(jacobian_bar.shape(0) == bodies.size() && jacobian_bar.shape(1) == nv(h)
                            && jacobian_bar.shape(2) == 6,
                        "jacobian_bar must have shape (bodies, nv, 6)");
                    auto q_bar = vector_output<T>(nb::none(), nv(h));
                    articulus::body_jacobian_vjp(h.model, pick_workspace(h, workspace), q.data(),
                        bodies.data(), static_cast<int>(bodies.size()), jacobian_bar.data(),
                        q_bar.data, reference);
                    return q_bar.object;
                },
                "model"_a, "q"_a, "bodies"_a, "jacobian_bar"_a, nb::kw_only(), "workspace"_a = none,
                "reference"_a = ReferenceFrame::Local,
                "The q cotangent of several bodies' Jacobians in `reference`, for a cotangent "
                "(bodies, nv, 6) on their columns.");
            m.def(
                "nonlinear_effects",
                [](Handle& h, const In1<T>& q, const In1<T>& v,
                    const std::optional<In2<T>>& external_forces,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In1<T>>& contact_forces, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_shape(external_forces, bodies(h), 6, "external_forces");
                    ExternalForces<T> external(h, external_forces);
                    Owned<T> y_out(nv(h));
                    ContactArguments<T> contact(
                        contacts, contact_forces, std::optional<In1<T>> { }, 1);
                    contact.call([&](const auto&... forces) {
                        articulus::nonlinear_effects(h.model, pick_workspace(h, workspace),
                            q.data(), v.data(), external.data, forces..., y_out.data());
                    });
                    return make_vector(y_out, nv(h));
                },
                "model"_a, "q"_a, "v"_a, nb::kw_only(), "external_forces"_a = none,
                "contacts"_a = none, "contact_forces"_a = none, "workspace"_a = none,
                "articulus::nonlinear_effects: RNEA at a=0.");
            m.def(
                "nonlinear_effects_jvp",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& dq, const In1<T>& dv,
                    const std::optional<In2<T>>& external_forces,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In1<T>>& contact_forces,
                    const std::optional<In1<T>>& contact_force_tangents, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(dq, nv(h), "dq");
                    require_size(dv, nv(h), "dv");
                    require_shape(external_forces, bodies(h), 6, "external_forces");
                    ExternalForces<T> external(h, external_forces);
                    Owned<T> y_out(nv(h));
                    Owned<T> dy_out(nv(h));
                    ContactArguments<T> contact(
                        contacts, contact_forces, contact_force_tangents, 1);
                    contact.call([&](const auto&... forces) {
                        articulus::nonlinear_effects_jvp(h.model, pick_workspace(h, workspace),
                            pick_jvp(h, workspace), q.data(), v.data(), dq.data(), dv.data(),
                            external.data, forces..., y_out.data(), dy_out.data());
                    });
                    return nb::make_tuple(make_vector(y_out, nv(h)), make_vector(dy_out, nv(h)));
                },
                "model"_a, "q"_a, "v"_a, "dq"_a, "dv"_a, nb::kw_only(), "external_forces"_a = none,
                "contacts"_a = none, "contact_forces"_a = none, "contact_force_tangents"_a = none,
                "workspace"_a = none, "h and its tangent along (delta q,delta v).");
            m.def(
                "nonlinear_effects_jvp",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In2<T>& dq, const In2<T>& dv,
                    const std::optional<In2<T>>& external_forces,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In1<T>>& contact_forces,
                    const std::optional<In2<T>>& contact_force_tangents, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    const std::size_t count = dq.shape(0);
                    require(count >= 1, "tangent count must be >= 1");
                    require_shape(dq, count, nv(h), "dq");
                    require_shape(dv, count, nv(h), "dv");
                    require_shape(external_forces, bodies(h), 6, "external_forces");
                    ExternalForces<T> external(h, external_forces);
                    Owned<T> y_out(nv(h));
                    Owned<T> dy_out(count * nv(h));
                    ContactArguments<T> contact(
                        contacts, contact_forces, contact_force_tangents, 1, count);
                    auto group
                        = articulus::TangentGroup<T>(static_cast<int>(count))
                              .with_dq(dq.data())
                              .with_dv(dv.data())
                              .with_contact_forces(contact ? contact.forces.tangents : nullptr);
                    const auto* c_ptr = contact ? &contact.forces : nullptr;
                    articulus::nonlinear_effects_jvp(h.model, pick_workspace(h, workspace),
                        pick_jvp(h, workspace), q.data(), v.data(), group, external.data,
                        y_out.data(), dy_out.data(), c_ptr);
                    return nb::make_tuple(
                        make_vector(y_out, nv(h)), make_matrix(dy_out, count, nv(h), false));
                },
                "model"_a, "q"_a, "v"_a, "dq"_a, "dv"_a, nb::kw_only(), "external_forces"_a = none,
                "contacts"_a = none, "contact_forces"_a = none, "contact_force_tangents"_a = none,
                "workspace"_a = none, "Multi-tangent JVP for nonlinear_effects.");
            m.def(
                "nonlinear_effects_vjp",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& y_bar,
                    const std::optional<In2<T>>& external_forces,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In1<T>>& contact_forces, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(y_bar, nv(h), "y_bar");
                    require_shape(external_forces, bodies(h), 6, "external_forces");
                    ExternalForces<T> external(h, external_forces);
                    Owned<T> y_out(nv(h));
                    Owned<T> q_bar_out(nv(h));
                    Owned<T> v_bar_out(nv(h));
                    ContactArguments<T> contact(
                        contacts, contact_forces, std::optional<In1<T>> { }, 1);
                    std::optional<Owned<T>> lambda_bar;
                    if (contact) {
                        lambda_bar.emplace(contact.count);
                        contact.forces.cotangents = lambda_bar->data();
                    }
                    contact.call([&](const auto&... forces) {
                        articulus::nonlinear_effects_vjp(h.model, pick_workspace(h, workspace),
                            pick_vjp(h, workspace), q.data(), v.data(), y_bar.data(), external.data,
                            forces..., y_out.data(), q_bar_out.data(), v_bar_out.data());
                    });
                    return contact
                        ? nb::make_tuple(make_vector(y_out, nv(h)), make_vector(q_bar_out, nv(h)),
                              make_vector(v_bar_out, nv(h)),
                              make_vector(*lambda_bar, contact.count))
                        : nb::make_tuple(make_vector(y_out, nv(h)), make_vector(q_bar_out, nv(h)),
                              make_vector(v_bar_out, nv(h)));
                },
                "model"_a, "q"_a, "v"_a, "y_bar"_a, nb::kw_only(), "external_forces"_a = none,
                "contacts"_a = none, "contact_forces"_a = none, "workspace"_a = none,
                "h and the cotangents of y_bar in (q, v), and lambda_bar last with contacts=.");
            m.def(
                "coriolis_matvec",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& x, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(x, nv(h), "x");
                    Owned<T> y_out(nv(h));
                    articulus::coriolis_matvec(h.model, pick_workspace(h, workspace), q.data(),
                        v.data(), x.data(), y_out.data());
                    return make_vector(y_out, nv(h));
                },
                "model"_a, "q"_a, "v"_a, "x"_a, nb::kw_only(), "workspace"_a = none,
                "y=C(q,v)x without forming C.");
            m.def(
                "coriolis_transpose_matvec",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& x, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(x, nv(h), "x");
                    Owned<T> y_out(nv(h));
                    articulus::coriolis_transpose_matvec(h.model, pick_workspace(h, workspace),
                        q.data(), v.data(), x.data(), y_out.data());
                    return make_vector(y_out, nv(h));
                },
                "model"_a, "q"_a, "v"_a, "x"_a, nb::kw_only(), "workspace"_a = none,
                "y=C(q,v)^{T}x without forming C.");
            m.def(
                "coriolis_matvec_jvp",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& x, const In1<T>& dq,
                    const In1<T>& dv, const In1<T>& dx, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(x, nv(h), "x");
                    require_size(dq, nv(h), "dq");
                    require_size(dv, nv(h), "dv");
                    require_size(dx, nv(h), "dx");
                    Owned<T> y_out(nv(h));
                    Owned<T> dy_out(nv(h));
                    articulus::coriolis_matvec_jvp(h.model, pick_workspace(h, workspace),
                        pick_jvp(h, workspace), q.data(), v.data(), x.data(), dq.data(), dv.data(),
                        dx.data(), y_out.data(), dy_out.data());
                    return nb::make_tuple(make_vector(y_out, nv(h)), make_vector(dy_out, nv(h)));
                },
                "model"_a, "q"_a, "v"_a, "x"_a, "dq"_a, "dv"_a, "dx"_a, nb::kw_only(),
                "workspace"_a = none, "y=Cx and its tangent along (delta q,delta v,delta x).");
            m.def(
                "coriolis_transpose_matvec_jvp",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& x, const In1<T>& dq,
                    const In1<T>& dv, const In1<T>& dx, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(x, nv(h), "x");
                    require_size(dq, nv(h), "dq");
                    require_size(dv, nv(h), "dv");
                    require_size(dx, nv(h), "dx");
                    Owned<T> y_out(nv(h));
                    Owned<T> dy_out(nv(h));
                    articulus::coriolis_transpose_matvec_jvp(h.model, pick_workspace(h, workspace),
                        pick_jvp(h, workspace), q.data(), v.data(), x.data(), dq.data(), dv.data(),
                        dx.data(), y_out.data(), dy_out.data());
                    return nb::make_tuple(make_vector(y_out, nv(h)), make_vector(dy_out, nv(h)));
                },
                "model"_a, "q"_a, "v"_a, "x"_a, "dq"_a, "dv"_a, "dx"_a, nb::kw_only(),
                "workspace"_a = none, "y=C^{T}x and its tangent along (delta q,delta v,delta x).");
            m.def(
                "coriolis_matvec_vjp",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& x,
                    const In1<T>& y_bar, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(x, nv(h), "x");
                    require_size(y_bar, nv(h), "y_bar");
                    Owned<T> y_out(nv(h));
                    Owned<T> q_bar_out(nv(h));
                    Owned<T> v_bar_out(nv(h));
                    Owned<T> x_bar_out(nv(h));
                    articulus::coriolis_matvec_vjp(h.model, pick_workspace(h, workspace),
                        pick_vjp(h, workspace), q.data(), v.data(), x.data(), y_bar.data(),
                        y_out.data(), q_bar_out.data(), v_bar_out.data(), x_bar_out.data());
                    return nb::make_tuple(make_vector(y_out, nv(h)), make_vector(q_bar_out, nv(h)),
                        make_vector(v_bar_out, nv(h)), make_vector(x_bar_out, nv(h)));
                },
                "model"_a, "q"_a, "v"_a, "x"_a, "y_bar"_a, nb::kw_only(), "workspace"_a = none,
                "y = C x and the cotangents of y_bar in (q, v, x); x_bar = C^T y_bar.");
            m.def(
                "coriolis_transpose_matvec_vjp",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& x,
                    const In1<T>& y_bar, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(x, nv(h), "x");
                    require_size(y_bar, nv(h), "y_bar");
                    Owned<T> y_out(nv(h));
                    Owned<T> q_bar_out(nv(h));
                    Owned<T> v_bar_out(nv(h));
                    Owned<T> x_bar_out(nv(h));
                    articulus::coriolis_transpose_matvec_vjp(h.model, pick_workspace(h, workspace),
                        pick_vjp(h, workspace), q.data(), v.data(), x.data(), y_bar.data(),
                        y_out.data(), q_bar_out.data(), v_bar_out.data(), x_bar_out.data());
                    return nb::make_tuple(make_vector(y_out, nv(h)), make_vector(q_bar_out, nv(h)),
                        make_vector(v_bar_out, nv(h)), make_vector(x_bar_out, nv(h)));
                },
                "model"_a, "q"_a, "v"_a, "x"_a, "y_bar"_a, nb::kw_only(), "workspace"_a = none,
                "y = C^T x and the cotangents of y_bar: since y_bar . (C^T x) = x . (C y_bar), "
                "this is coriolis_matvec_vjp with x and y_bar swapped, and x_bar = C y_bar.");
            m.def(
                "centroidal_momentum",
                [](Handle& h, const In1<T>& q, const In1<T>& v, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    Owned<T> h_out(6);
                    articulus::centroidal_momentum(
                        h.model, pick_workspace(h, workspace), q.data(), v.data(), h_out.data());
                    return make_vector(h_out, 6);
                },
                "model"_a, "q"_a, "v"_a, nb::kw_only(), "workspace"_a = none,
                "The centroidal momentum h=A_G(q)v, 6 values, angular first.");
            m.def(
                "centroidal_map_matvec",
                [](Handle& h, const In1<T>& q, const In1<T>& x, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(x, nv(h), "x");
                    Owned<T> h_out(6);
                    articulus::centroidal_map_matvec(
                        h.model, pick_workspace(h, workspace), q.data(), x.data(), h_out.data());
                    return make_vector(h_out, 6);
                },
                "model"_a, "q"_a, "x"_a, nb::kw_only(), "workspace"_a = none,
                "h=A_G(q)x without forming A_G: the momentum of x.");
            m.def(
                "centroidal_map_transpose_matvec",
                [](Handle& h, const In1<T>& q, const In1<T>& f, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(f, 6, "f");
                    Owned<T> y_out(nv(h));
                    articulus::centroidal_map_transpose_matvec(
                        h.model, pick_workspace(h, workspace), q.data(), f.data(), y_out.data());
                    return make_vector(y_out, nv(h));
                },
                "model"_a, "q"_a, "f"_a, nb::kw_only(), "workspace"_a = none,
                "y=A_G(q)^{T}f for a 6-value f, without forming A_G.");
            m.def(
                "centroidal_momentum_jvp",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& dq, const In1<T>& dv,
                    W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(dq, nv(h), "dq");
                    require_size(dv, nv(h), "dv");
                    Owned<T> h_out(6);
                    Owned<T> dh_out(6);
                    articulus::centroidal_momentum_jvp(h.model, pick_workspace(h, workspace),
                        pick_jvp(h, workspace), q.data(), v.data(), dq.data(), dv.data(),
                        h_out.data(), dh_out.data());
                    return nb::make_tuple(make_vector(h_out, 6), make_vector(dh_out, 6));
                },
                "model"_a, "q"_a, "v"_a, "dq"_a, "dv"_a, nb::kw_only(), "workspace"_a = none,
                "h=A_Gv and its tangent along (delta q,delta v), closed form.");
            m.def(
                "centroidal_map_matvec_jvp",
                [](Handle& h, const In1<T>& q, const In1<T>& x, const In1<T>& dq, const In1<T>& dx,
                    W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(x, nv(h), "x");
                    require_size(dq, nv(h), "dq");
                    require_size(dx, nv(h), "dx");
                    Owned<T> h_out(6);
                    Owned<T> dh_out(6);
                    articulus::centroidal_map_matvec_jvp(h.model, pick_workspace(h, workspace),
                        pick_jvp(h, workspace), q.data(), x.data(), dq.data(), dx.data(),
                        h_out.data(), dh_out.data());
                    return nb::make_tuple(make_vector(h_out, 6), make_vector(dh_out, 6));
                },
                "model"_a, "q"_a, "x"_a, "dq"_a, "dx"_a, nb::kw_only(), "workspace"_a = none,
                "h = A_G x and its tangent along (dq, dx): dA_G(q, dq) x + A_G dx.");
            m.def(
                "centroidal_momentum_vjp",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& h_bar, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(h_bar, 6, "h_bar");
                    Owned<T> q_bar_out(nv(h));
                    Owned<T> v_bar_out(nv(h));
                    Owned<T> h_out(6);
                    articulus::centroidal_momentum_vjp(h.model, pick_workspace(h, workspace),
                        pick_vjp(h, workspace), q.data(), v.data(), h_bar.data(), q_bar_out.data(),
                        v_bar_out.data(), h_out.data());
                    return nb::make_tuple(make_vector(q_bar_out, nv(h)),
                        make_vector(v_bar_out, nv(h)), make_vector(h_out, 6));
                },
                "model"_a, "q"_a, "v"_a, "h_bar"_a, nb::kw_only(), "workspace"_a = none,
                "h = A_G v and the cotangents of h_bar (6 values): q_bar and v_bar = A_G^T h_bar.");
            m.def(
                "centroidal_map_matvec_vjp",
                [](Handle& h, const In1<T>& q, const In1<T>& x, const In1<T>& h_bar, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(x, nv(h), "x");
                    require_size(h_bar, 6, "h_bar");
                    Owned<T> q_bar_out(nv(h));
                    Owned<T> x_bar_out(nv(h));
                    Owned<T> h_out(6);
                    articulus::centroidal_map_matvec_vjp(h.model, pick_workspace(h, workspace),
                        pick_vjp(h, workspace), q.data(), x.data(), h_bar.data(), q_bar_out.data(),
                        x_bar_out.data(), h_out.data());
                    return nb::make_tuple(make_vector(q_bar_out, nv(h)),
                        make_vector(x_bar_out, nv(h)), make_vector(h_out, 6));
                },
                "model"_a, "q"_a, "x"_a, "h_bar"_a, nb::kw_only(), "workspace"_a = none,
                "h = A_G x and the cotangents of h_bar: q_bar and x_bar = A_G^T h_bar.");
            m.def(
                "centroidal_map_transpose_matvec_jvp",
                [](Handle& h, const In1<T>& q, const In1<T>& dq, const In1<T>& f, const In1<T>& df,
                    W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(dq, nv(h), "dq");
                    require_size(f, 6, "f");
                    require_size(df, 6, "df");
                    Owned<T> y_out(nv(h));
                    Owned<T> dy_out(nv(h));
                    articulus::centroidal_map_transpose_matvec_jvp(h.model,
                        pick_workspace(h, workspace), pick_jvp(h, workspace), q.data(), dq.data(),
                        f.data(), df.data(), y_out.data(), dy_out.data());
                    return nb::make_tuple(make_vector(y_out, nv(h)), make_vector(dy_out, nv(h)));
                },
                "model"_a, "q"_a, "dq"_a, "f"_a, "df"_a, nb::kw_only(), "workspace"_a = none,
                "y = A_G^T f and its tangent along (dq, df): dA_G(q, dq)^T f + A_G^T df.");
            m.def(
                "centroidal_map_transpose_matvec_vjp",
                [](Handle& h, const In1<T>& q, const In1<T>& y_bar, const In1<T>& f, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(y_bar, nv(h), "y_bar");
                    require_size(f, 6, "f");
                    Owned<T> y_out(nv(h));
                    Owned<T> q_bar_out(nv(h));
                    Owned<T> f_bar_out(6);
                    articulus::centroidal_map_transpose_matvec_vjp(h.model,
                        pick_workspace(h, workspace), pick_vjp(h, workspace), q.data(),
                        y_bar.data(), f.data(), y_out.data(), q_bar_out.data(), f_bar_out.data());
                    return nb::make_tuple(make_vector(y_out, nv(h)), make_vector(q_bar_out, nv(h)),
                        make_vector(f_bar_out, 6));
                },
                "model"_a, "q"_a, "y_bar"_a, "f"_a, nb::kw_only(), "workspace"_a = none,
                "y = A_G^T f and the cotangents of y_bar: q_bar and f_bar = A_G y_bar (6 values).");
            m.def(
                "centroidal_momentum_time_variation",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& a, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(a, nv(h), "a");
                    Owned<T> h_out(6);
                    Owned<T> dh_out(6);
                    articulus::centroidal_momentum_time_variation(h.model,
                        pick_workspace(h, workspace), q.data(), v.data(), a.data(), h_out.data(),
                        dh_out.data());
                    return nb::make_tuple(make_vector(h_out, 6), make_vector(dh_out, 6));
                },
                "model"_a, "q"_a, "v"_a, "a"_a, nb::kw_only(), "workspace"_a = none,
                "The momentum h and its time variation dot h=A_Ga+dot A_Gv, 6 values "
                "each, with no gravity.");
            m.def(
                "centroidal_momentum_time_variation_jvp",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& a, const In1<T>& dq,
                    const In1<T>& dv, const In1<T>& da, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(a, nv(h), "a");
                    require_size(dq, nv(h), "dq");
                    require_size(dv, nv(h), "dv");
                    require_size(da, nv(h), "da");
                    Owned<T> dh_out(6);
                    Owned<T> ddh_out(6);
                    articulus::centroidal_momentum_time_variation_jvp(h.model,
                        pick_workspace(h, workspace), pick_jvp(h, workspace), q.data(), v.data(),
                        a.data(), dq.data(), dv.data(), da.data(), dh_out.data(), ddh_out.data());
                    return nb::make_tuple(make_vector(dh_out, 6), make_vector(ddh_out, 6));
                },
                "model"_a, "q"_a, "v"_a, "a"_a, "dq"_a, "dv"_a, "da"_a, nb::kw_only(),
                "workspace"_a = none,
                "dot h and its tangent along (delta q,delta v,delta a), closed form "
                "through RNEA's tangents.");
            m.def(
                "centroidal_momentum_time_variation_vjp",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& a,
                    const In1<T>& dh_bar, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(a, nv(h), "a");
                    require_size(dh_bar, 6, "dh_bar");
                    Owned<T> q_bar_out(nv(h));
                    Owned<T> v_bar_out(nv(h));
                    Owned<T> a_bar_out(nv(h));
                    Owned<T> dh_out(6);
                    articulus::centroidal_momentum_time_variation_vjp(h.model,
                        pick_workspace(h, workspace), pick_vjp(h, workspace), q.data(), v.data(),
                        a.data(), dh_bar.data(), q_bar_out.data(), v_bar_out.data(),
                        a_bar_out.data(), dh_out.data());
                    return nb::make_tuple(make_vector(q_bar_out, nv(h)),
                        make_vector(v_bar_out, nv(h)), make_vector(a_bar_out, nv(h)),
                        make_vector(dh_out, 6));
                },
                "model"_a, "q"_a, "v"_a, "a"_a, "dh_bar"_a, nb::kw_only(), "workspace"_a = none,
                "dh and the cotangents of dh_bar (6 values) in (q, v, a).");
            m.def(
                "centroidal_map_time_variation_matvec",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& x, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(x, nv(h), "x");
                    Owned<T> h_out(6);
                    articulus::centroidal_map_time_variation_matvec(h.model,
                        pick_workspace(h, workspace), pick_jvp(h, workspace), q.data(), v.data(),
                        x.data(), h_out.data());
                    return make_vector(h_out, 6);
                },
                "model"_a, "q"_a, "v"_a, "x"_a, nb::kw_only(), "workspace"_a = none,
                "h=dot A_G(q,v)x without forming dot A_G: the tangent in q of the "
                "momentum of x along v.");
            m.def(
                "centroidal_map_time_variation_transpose_matvec",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& f, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(f, 6, "f");
                    Owned<T> y_out(nv(h));
                    articulus::centroidal_map_time_variation_transpose_matvec(h.model,
                        pick_workspace(h, workspace), q.data(), v.data(), f.data(), y_out.data());
                    return make_vector(y_out, nv(h));
                },
                "model"_a, "q"_a, "v"_a, "f"_a, nb::kw_only(), "workspace"_a = none,
                "y=dot A_G(q,v)^{T}f without forming dot A_G.");
            m.def(
                "centroidal_map_time_variation_matvec_jvp",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& x, const In1<T>& dq,
                    const In1<T>& dv, const In1<T>& dx, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(x, nv(h), "x");
                    require_size(dq, nv(h), "dq");
                    require_size(dv, nv(h), "dv");
                    require_size(dx, nv(h), "dx");
                    Owned<T> h_out(6);
                    Owned<T> dh_out(6);
                    articulus::centroidal_map_time_variation_matvec_jvp(h.model,
                        pick_workspace(h, workspace), pick_jvp(h, workspace), q.data(), v.data(),
                        x.data(), dq.data(), dv.data(), dx.data(), h_out.data(), dh_out.data());
                    return nb::make_tuple(make_vector(h_out, 6), make_vector(dh_out, 6));
                },
                "model"_a, "q"_a, "v"_a, "x"_a, "dq"_a, "dv"_a, "dx"_a, nb::kw_only(),
                "workspace"_a = none,
                "h=dot A_G(q,v)x and its tangent along (delta q,delta v,delta x), "
                "second order in q with no second-order tensor.");
            m.def(
                "centroidal_map_time_variation_matvec_vjp",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& x,
                    const In1<T>& h_bar, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(x, nv(h), "x");
                    require_size(h_bar, 6, "h_bar");
                    Owned<T> q_bar_out(nv(h));
                    Owned<T> v_bar_out(nv(h));
                    Owned<T> x_bar_out(nv(h));
                    Owned<T> h_out(6);
                    articulus::centroidal_map_time_variation_matvec_vjp(h.model,
                        pick_workspace(h, workspace), pick_vjp(h, workspace), q.data(), v.data(),
                        x.data(), h_bar.data(), q_bar_out.data(), v_bar_out.data(),
                        x_bar_out.data(), h_out.data());
                    return nb::make_tuple(make_vector(q_bar_out, nv(h)),
                        make_vector(v_bar_out, nv(h)), make_vector(x_bar_out, nv(h)),
                        make_vector(h_out, 6));
                },
                "model"_a, "q"_a, "v"_a, "x"_a, "h_bar"_a, nb::kw_only(), "workspace"_a = none,
                "h = dA_G(q, v) x and the cotangents of h_bar (6 values) in (q, v, x); "
                "x_bar = dA_G^T h_bar.");
            m.def(
                "centroidal_map_time_variation_transpose_matvec_jvp",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& dq, const In1<T>& dv,
                    const In1<T>& f, const In1<T>& df, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(dq, nv(h), "dq");
                    require_size(dv, nv(h), "dv");
                    require_size(f, 6, "f");
                    require_size(df, 6, "df");
                    Owned<T> y_out(nv(h));
                    Owned<T> dy_out(nv(h));
                    articulus::centroidal_map_time_variation_transpose_matvec_jvp(h.model,
                        pick_workspace(h, workspace), pick_jvp(h, workspace), q.data(), v.data(),
                        dq.data(), dv.data(), f.data(), df.data(), y_out.data(), dy_out.data());
                    return nb::make_tuple(make_vector(y_out, nv(h)), make_vector(dy_out, nv(h)));
                },
                "model"_a, "q"_a, "v"_a, "dq"_a, "dv"_a, "f"_a, "df"_a, nb::kw_only(),
                "workspace"_a = none,
                "y=dot A_G(q,v)^{T}f and its tangent along (delta q,delta v,delta f).");
            m.def(
                "centroidal_map_time_variation_transpose_matvec_vjp",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& y_bar,
                    const In1<T>& f, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(y_bar, nv(h), "y_bar");
                    require_size(f, 6, "f");
                    Owned<T> y_out(nv(h));
                    Owned<T> q_bar_out(nv(h));
                    Owned<T> v_bar_out(nv(h));
                    Owned<T> f_bar_out(6);
                    articulus::centroidal_map_time_variation_transpose_matvec_vjp(h.model,
                        pick_workspace(h, workspace), pick_vjp(h, workspace), q.data(), v.data(),
                        y_bar.data(), f.data(), y_out.data(), q_bar_out.data(), v_bar_out.data(),
                        f_bar_out.data());
                    return nb::make_tuple(make_vector(y_out, nv(h)), make_vector(q_bar_out, nv(h)),
                        make_vector(v_bar_out, nv(h)), make_vector(f_bar_out, 6));
                },
                "model"_a, "q"_a, "v"_a, "y_bar"_a, "f"_a, nb::kw_only(), "workspace"_a = none,
                "y = dA_G^T f and the cotangents of y_bar: "
                "centroidal_map_time_variation_matvec_vjp with f and y_bar swapped, and "
                "f_bar = dA_G y_bar (6 values).");
            m.def(
                "coriolis_matrix",
                [](Handle& h, const In1<T>& q, const In1<T>& v, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    Owned<T> C(nv(h) * nv(h));
                    articulus::coriolis_matrix(h.model, pick_workspace(h, workspace),
                        pick_derivatives(h, workspace), q.data(), v.data(), C.data());
                    return make_matrix(C, nv(h), nv(h), false);
                },
                "model"_a, "q"_a, "v"_a, nb::kw_only(), "workspace"_a = none,
                "The (nv, nv) Coriolis matrix: dM/dt - 2C is skew-symmetric.");
            m.def(
                "centroidal_map",
                [](Handle& h, const In1<T>& q, const std::optional<In1<T>>& v,
                    W* workspace) -> nb::object {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    Owned<T> map(nv(h) * 6);
                    if (!v) {
                        articulus::centroidal_map(
                            h.model, pick_workspace(h, workspace), q.data(), map.data());
                        return make_matrix(map, 6, nv(h), true);
                    }
                    Owned<T> inertia(36), momentum(6);
                    articulus::centroidal_map(h.model, pick_workspace(h, workspace), q.data(),
                        v->data(), map.data(), inertia.data(), momentum.data());
                    return nb::make_tuple(make_matrix(map, 6, nv(h), true),
                        make_matrix(inertia, 6, 6, false), make_vector(momentum, 6));
                },
                "model"_a, "q"_a, "v"_a = none, nb::kw_only(), "workspace"_a = none,
                "The (6, nv) centroidal map, angular rows first; with v, (map, the (6, 6) inertia "
                "at the center of mass, momentum).");
            m.def(
                "centroidal_map_time_variation",
                [](Handle& h, const In1<T>& q, const In1<T>& v, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    Owned<T> rate(nv(h) * 6);
                    articulus::centroidal_map_time_variation(
                        h.model, pick_workspace(h, workspace), q.data(), v.data(), rate.data());
                    return make_matrix(rate, 6, nv(h), true);
                },
                "model"_a, "q"_a, "v"_a, nb::kw_only(), "workspace"_a = none,
                "The (6, nv) time variation of the centroidal map: dh = A a + dA v.");
            m.def(
                "centroidal_dynamics_derivatives",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& a, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(a, nv(h), "a");
                    Owned<T> dh_dq(nv(h) * 6), dhdot_dq(nv(h) * 6), dhdot_dv(nv(h) * 6),
                        dhdot_da(nv(h) * 6);
                    articulus::centroidal_dynamics_derivatives(h.model,
                        pick_workspace(h, workspace), q.data(), v.data(), a.data(), dh_dq.data(),
                        dhdot_dq.data(), dhdot_dv.data(), dhdot_da.data());
                    return nb::make_tuple(make_matrix(dh_dq, 6, nv(h), true),
                        make_matrix(dhdot_dq, 6, nv(h), true),
                        make_matrix(dhdot_dv, 6, nv(h), true),
                        make_matrix(dhdot_da, 6, nv(h), true));
                },
                "model"_a, "q"_a, "v"_a, "a"_a, nb::kw_only(), "workspace"_a = none,
                "(dh_dq, dhdot_dq, dhdot_dv, dhdot_da), each (6, nv), angular rows first.");
            m.def(
                "generalized_gravity",
                [](Handle& h, const In1<T>& q, W* workspace) {
                    require_size(q, nq(h), "q");
                    auto g = vector_output<T>(nb::none(), nv(h));
                    articulus::generalized_gravity(
                        h.model, pick_workspace(h, workspace), q.data(), g.data);
                    return g.object;
                },
                "model"_a, "q"_a, nb::kw_only(), "workspace"_a = none,
                "g(q), the torque that balances gravity: rnea(q, 0, 0) without external forces.");
            m.def(
                "generalized_gravity_jvp",
                [](Handle& h, const In1<T>& q, const In1<T>& dq, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(dq, nv(h), "dq");
                    auto g = vector_output<T>(nb::none(), nv(h));
                    auto dg = vector_output<T>(nb::none(), nv(h));
                    articulus::generalized_gravity_jvp(h.model, pick_workspace(h, workspace),
                        q.data(), dq.data(), g.data, dg.data);
                    return nb::make_tuple(g.object, dg.object);
                },
                "model"_a, "q"_a, "dq"_a, nb::kw_only(), "workspace"_a = none,
                "(g, dg): g(q) and its tangent along dq.");
            m.def(
                "generalized_gravity_jvp",
                [](Handle& h, const In1<T>& q, const In2<T>& dq, W* workspace) {
                    require_size(q, nq(h), "q");
                    const std::size_t count = dq.shape(0);
                    require(count >= 1, "tangent count must be >= 1");
                    require_shape(dq, count, nv(h), "dq");
                    auto g = vector_output<T>(nb::none(), nv(h));
                    Owned<T> dg(count * nv(h));
                    auto group
                        = articulus::TangentGroup<T>(static_cast<int>(count)).with_dq(dq.data());
                    articulus::generalized_gravity_jvp(
                        h.model, pick_workspace(h, workspace), q.data(), group, g.data, dg.data());
                    return nb::make_tuple(g.object, make_matrix(dg, count, nv(h), false));
                },
                "model"_a, "q"_a, "dq"_a, nb::kw_only(), "workspace"_a = none,
                "Multi-tangent JVP for generalized_gravity: (g (nv,), dg (count, nv)).");
            m.def(
                "generalized_gravity_vjp",
                [](Handle& h, const In1<T>& q, const In1<T>& g_bar, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(g_bar, nv(h), "g_bar");
                    auto g = vector_output<T>(nb::none(), nv(h));
                    auto q_bar = vector_output<T>(nb::none(), nv(h));
                    articulus::generalized_gravity_vjp(h.model, pick_workspace(h, workspace),
                        q.data(), g_bar.data(), g.data, q_bar.data);
                    return nb::make_tuple(g.object, q_bar.object);
                },
                "model"_a, "q"_a, "g_bar"_a, nb::kw_only(), "workspace"_a = none,
                "(g, q_bar): g(q) and the gradient of g_bar . g(q).");
            m.def(
                "potential_energy",
                [](Handle& h, const In1<T>& q, W* workspace) {
                    require_size(q, nq(h), "q");
                    return articulus::potential_energy(
                        h.model, pick_workspace(h, workspace), q.data());
                },
                "model"_a, "q"_a, nb::kw_only(), "workspace"_a = none, "V(q) = -M g . c(q).");
            m.def(
                "potential_energy_vjp",
                [](Handle& h, const In1<T>& q, T energy_bar, W* workspace) {
                    require_size(q, nq(h), "q");
                    auto q_bar = vector_output<T>(nb::none(), nv(h));
                    const T energy = articulus::potential_energy(
                        h.model, pick_workspace(h, workspace), q.data(), q_bar.data);
                    scale(q_bar.data, nv(h), energy_bar);
                    return nb::make_tuple(energy, q_bar.object);
                },
                "model"_a, "q"_a, "energy_bar"_a = T(1), nb::kw_only(), "workspace"_a = none,
                "(V, q_bar): V(q) and energy_bar dV/dq, dV/dq being g(q).");
            m.def(
                "kinetic_energy",
                [](Handle& h, const In1<T>& q, const In1<T>& v, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    return articulus::kinetic_energy(
                        h.model, pick_workspace(h, workspace), q.data(), v.data());
                },
                "model"_a, "q"_a, "v"_a, nb::kw_only(), "workspace"_a = none,
                "T(q, v) = 1/2 v^T M v, armature included.");
            m.def(
                "kinetic_energy_vjp",
                [](Handle& h, const In1<T>& q, const In1<T>& v, T energy_bar, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    auto q_bar = vector_output<T>(nb::none(), nv(h));
                    auto v_bar = vector_output<T>(nb::none(), nv(h));
                    const T energy = articulus::kinetic_energy(h.model,
                        pick_workspace(h, workspace), q.data(), v.data(), q_bar.data, v_bar.data);
                    scale(q_bar.data, nv(h), energy_bar);
                    scale(v_bar.data, nv(h), energy_bar);
                    return nb::make_tuple(energy, q_bar.object, v_bar.object);
                },
                "model"_a, "q"_a, "v"_a, "energy_bar"_a = T(1), nb::kw_only(), "workspace"_a = none,
                "(T, q_bar, v_bar): T(q, v) and energy_bar times (dT/dq, dT/dv), dT/dv being M v.");
            m.def(
                "coriolis_matrix_jvp",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& dq, const In1<T>& dv,
                    W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(dq, nv(h), "dq");
                    require_size(dv, nv(h), "dv");
                    Owned<T> C(nv(h) * nv(h)), dC(nv(h) * nv(h));
                    articulus::coriolis_matrix_jvp(h.model, pick_workspace(h, workspace),
                        pick_derivatives(h, workspace), q.data(), v.data(), dq.data(), dv.data(),
                        C.data(), dC.data());
                    return nb::make_tuple(
                        make_matrix(C, nv(h), nv(h), false), make_matrix(dC, nv(h), nv(h), false));
                },
                "model"_a, "q"_a, "v"_a, "dq"_a, "dv"_a, nb::kw_only(), "workspace"_a = none,
                "(C, dC), each (nv, nv): the Coriolis matrix and its tangent along (dq, dv), in "
                "one pass.");
            m.def(
                "coriolis_matrix_vjp",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In2<T>& C_bar, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require(C_bar.shape(0) == nv(h) && C_bar.shape(1) == nv(h),
                        "C_bar must have shape (nv, nv)");
                    auto q_bar = vector_output<T>(nb::none(), nv(h));
                    auto v_bar = vector_output<T>(nb::none(), nv(h));
                    articulus::coriolis_matrix_vjp(h.model, pick_workspace(h, workspace),
                        pick_derivatives(h, workspace), q.data(), v.data(), C_bar.data(),
                        q_bar.data, v_bar.data);
                    return nb::make_tuple(q_bar.object, v_bar.object);
                },
                "model"_a, "q"_a, "v"_a, "C_bar"_a, nb::kw_only(), "workspace"_a = none,
                "(q_bar, v_bar), the gradients of sum(C_bar * C(q, v)), in one pass.");
            m.def(
                "centroidal_map_vjp",
                [](Handle& h, const In1<T>& q, const std::optional<In2<T>>& map_bar,
                    const std::optional<In1<T>>& v, const std::optional<In2<T>>& inertia_bar,
                    const std::optional<In1<T>>& momentum_bar, W* workspace) -> nb::object {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require(!map_bar || (map_bar->shape(0) == nv(h) && map_bar->shape(1) == 6),
                        "map_bar must have shape (nv, 6)");
                    require(
                        !inertia_bar || (inertia_bar->shape(0) == 6 && inertia_bar->shape(1) == 6),
                        "inertia_bar must have shape (6, 6)");
                    require(!momentum_bar || v, "momentum_bar needs v");
                    require(!momentum_bar || momentum_bar->shape(0) == 6,
                        "momentum_bar must have 6 values");
                    articulus::Workspace<T>& ws = pick_workspace(h, workspace);
                    auto q_bar = vector_output<T>(nb::none(), nv(h));
                    articulus::centroidal_map_vjp(h.model, ws, pick_derivatives(h, workspace),
                        q.data(), map_bar ? map_bar->data() : nullptr,
                        inertia_bar ? inertia_bar->data() : nullptr, q_bar.data);
                    if (!v) {
                        return q_bar.object;
                    }
                    auto v_bar = vector_output<T>(nb::none(), nv(h));
                    std::fill_n(v_bar.data, nv(h), T(0));
                    if (momentum_bar) {
                        Owned<T> momentum_q_bar(nv(h)), momentum(6);
                        articulus::centroidal_momentum_vjp(h.model, ws, pick_vjp(h, workspace),
                            q.data(), v->data(), momentum_bar->data(), momentum_q_bar.data(),
                            v_bar.data, momentum.data());
                        for (std::size_t i = 0; i < nv(h); ++i) {
                            q_bar.data[i] += momentum_q_bar.data()[i];
                        }
                    }
                    return nb::make_tuple(q_bar.object, v_bar.object);
                },
                "model"_a, "q"_a, "map_bar"_a.none(), "v"_a = none, nb::kw_only(),
                "inertia_bar"_a = none, "momentum_bar"_a = none, "workspace"_a = none,
                "The q gradient of the centroidal map for a cotangent (nv, 6) on its columns, in "
                "one pass; with v, (q_bar, v_bar) of centroidal_map(q, v) for cotangents on its "
                "(map, inertia, momentum), inertia_bar (6, 6) and momentum_bar 6 values. Any "
                "cotangent may be None. inertia_bar needs no v.");
            m.def(
                "centroidal_map_jvp",
                [](Handle& h, const In1<T>& q, const In1<T>& dq, const std::optional<In1<T>>& v,
                    const std::optional<In1<T>>& dv, W* workspace) -> nb::object {
                    require_size(q, nq(h), "q");
                    require_size(dq, nv(h), "dq");
                    require_size(v, nv(h), "v");
                    require_size(dv, nv(h), "dv");
                    require(!dv || v, "centroidal_map_jvp needs v when dv is given");
                    articulus::Workspace<T>& ws = pick_workspace(h, workspace);
                    Owned<T> map(nv(h) * 6), dmap(nv(h) * 6);
                    if (!v) {
                        articulus::centroidal_map_jvp(h.model, ws, q.data(), dq.data(), map.data(),
                            dmap.data(), static_cast<T*>(nullptr), static_cast<T*>(nullptr));
                        return nb::make_tuple(
                            make_matrix(map, 6, nv(h), true), make_matrix(dmap, 6, nv(h), true));
                    }
                    Owned<T> inertia(36), dinertia(36), momentum(6), dmomentum(6);
                    articulus::centroidal_map_jvp(h.model, ws, q.data(), dq.data(), map.data(),
                        dmap.data(), inertia.data(), dinertia.data());
                    const std::vector<T> zero(nv(h), T(0));
                    articulus::centroidal_momentum_jvp(h.model, ws, pick_jvp(h, workspace),
                        q.data(), v->data(), dq.data(), dv ? dv->data() : zero.data(),
                        momentum.data(), dmomentum.data());
                    return nb::make_tuple(
                        nb::make_tuple(make_matrix(map, 6, nv(h), true),
                            make_matrix(inertia, 6, 6, false), make_vector(momentum, 6)),
                        nb::make_tuple(make_matrix(dmap, 6, nv(h), true),
                            make_matrix(dinertia, 6, 6, false), make_vector(dmomentum, 6)));
                },
                "model"_a, "q"_a, "dq"_a, "v"_a = none, "dv"_a = none, nb::kw_only(),
                "workspace"_a = none,
                "(A, dA) of the centroidal map, each (6, nv), dA its tangent along dq; with v, "
                "((A, inertia, momentum), their tangents) of centroidal_map(q, v) along (dq, dv), "
                "dv "
                "zero when None.");
            m.def(
                "centroidal_map_time_variation_jvp",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& dq, const In1<T>& dv,
                    W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(dq, nv(h), "dq");
                    require_size(dv, nv(h), "dv");
                    Owned<T> rate(nv(h) * 6), drate(nv(h) * 6);
                    articulus::centroidal_map_time_variation_jvp(h.model,
                        pick_workspace(h, workspace), pick_derivatives(h, workspace), q.data(),
                        v.data(), dq.data(), dv.data(), rate.data(), drate.data());
                    return nb::make_tuple(
                        make_matrix(rate, 6, nv(h), true), make_matrix(drate, 6, nv(h), true));
                },
                "model"_a, "q"_a, "v"_a, "dq"_a, "dv"_a, nb::kw_only(), "workspace"_a = none,
                "(dA, its tangent along (dq, dv)), each (6, nv), in one pass.");
            m.def(
                "centroidal_map_time_variation_vjp",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In2<T>& map_rate_bar,
                    W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require(map_rate_bar.shape(0) == nv(h) && map_rate_bar.shape(1) == 6,
                        "map_rate_bar must have shape (nv, 6)");
                    auto q_bar = vector_output<T>(nb::none(), nv(h));
                    auto v_bar = vector_output<T>(nb::none(), nv(h));
                    articulus::centroidal_map_time_variation_vjp(h.model,
                        pick_workspace(h, workspace), pick_derivatives(h, workspace), q.data(),
                        v.data(), map_rate_bar.data(), q_bar.data, v_bar.data);
                    return nb::make_tuple(q_bar.object, v_bar.object);
                },
                "model"_a, "q"_a, "v"_a, "map_rate_bar"_a, nb::kw_only(), "workspace"_a = none,
                "(q_bar, v_bar) for a cotangent (nv, 6) on the columns of dA, in one pass.");
            m.def(
                "center_of_mass_jacobian_jvp",
                [](Handle& h, const In1<T>& q, const In1<T>& dq, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(dq, nv(h), "dq");
                    Owned<T> J(nv(h) * 3), dJ(nv(h) * 3);
                    articulus::center_of_mass_jacobian_jvp(h.model, pick_workspace(h, workspace),
                        q.data(), dq.data(), J.data(), dJ.data());
                    return nb::make_tuple(
                        make_matrix(J, 3, nv(h), true), make_matrix(dJ, 3, nv(h), true));
                },
                "model"_a, "q"_a, "dq"_a, nb::kw_only(), "workspace"_a = none,
                "The (3, nv) center-of-mass Jacobian and its analytical tangent along dq.");
            m.def(
                "center_of_mass_jacobian_vjp",
                [](Handle& h, const In1<T>& q, const In2<T>& jacobian_bar, W* workspace) {
                    require_size(q, nq(h), "q");
                    require(jacobian_bar.shape(0) == nv(h) && jacobian_bar.shape(1) == 3,
                        "jacobian_bar must have shape (nv, 3)");
                    auto q_bar = vector_output<T>(nb::none(), nv(h));
                    articulus::center_of_mass_jacobian_vjp(h.model, pick_workspace(h, workspace),
                        q.data(), jacobian_bar.data(), q_bar.data);
                    return q_bar.object;
                },
                "model"_a, "q"_a, "jacobian_bar"_a, nb::kw_only(), "workspace"_a = none,
                "The q cotangent of the center-of-mass Jacobian, for a cotangent (nv, 3) on its "
                "columns, without any second-order tensor.");
            m.def(
                "center_of_mass_jvp",
                [](Handle& h, const In1<T>& q, const In1<T>& dq, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(dq, nv(h), "dq");
                    articulus::Vec3<T> com, dcom;
                    articulus::center_of_mass(
                        h.model, pick_workspace(h, workspace), q.data(), dq.data(), &com, &dcom);
                    Owned<T> position(3), tangent(3);
                    for (int i = 0; i < 3; ++i) {
                        position.data()[i] = com[i];
                        tangent.data()[i] = dcom[i];
                    }
                    return nb::make_tuple(make_vector(position, 3), make_vector(tangent, 3));
                },
                "model"_a, "q"_a, "dq"_a, nb::kw_only(), "workspace"_a = none,
                "(com, dcom): the world center of mass and its tangent J_com(q) dq along dq.");
            m.def(
                "center_of_mass_jvp",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& dq, const In1<T>& dv,
                    W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(dq, nv(h), "dq");
                    require_size(dv, nv(h), "dv");
                    articulus::Vec3<T> com, vel, dcom, dvel;
                    articulus::center_of_mass_jvp(h.model, pick_workspace(h, workspace),
                        pick_jvp(h, workspace), q.data(), v.data(), dq.data(), dv.data(), com, vel,
                        dcom, dvel);
                    Owned<T> p(3), pv(3), dp(3), dpv(3);
                    for (int i = 0; i < 3; ++i) {
                        p.data()[i] = com[i];
                        pv.data()[i] = vel[i];
                        dp.data()[i] = dcom[i];
                        dpv.data()[i] = dvel[i];
                    }
                    return nb::make_tuple(nb::make_tuple(make_vector(p, 3), make_vector(pv, 3)),
                        nb::make_tuple(make_vector(dp, 3), make_vector(dpv, 3)));
                },
                "model"_a, "q"_a, "v"_a, "dq"_a, "dv"_a, nb::kw_only(), "workspace"_a = none,
                "((com, vel), (dcom, dvel)): fused JVP of center_of_mass(q, v).");
            m.def(
                "center_of_mass_jvp",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& a, const In1<T>& dq,
                    const In1<T>& dv, const In1<T>& da, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(a, nv(h), "a");
                    require_size(dq, nv(h), "dq");
                    require_size(dv, nv(h), "dv");
                    require_size(da, nv(h), "da");
                    articulus::Vec3<T> com, vel, acc, dcom, dvel, dacc;
                    articulus::center_of_mass_jvp(h.model, pick_workspace(h, workspace),
                        pick_jvp(h, workspace), q.data(), v.data(), a.data(), dq.data(), dv.data(),
                        da.data(), com, vel, acc, dcom, dvel, dacc);
                    Owned<T> p(3), pv(3), pa(3), dp(3), dpv(3), dpa(3);
                    for (int i = 0; i < 3; ++i) {
                        p.data()[i] = com[i];
                        pv.data()[i] = vel[i];
                        pa.data()[i] = acc[i];
                        dp.data()[i] = dcom[i];
                        dpv.data()[i] = dvel[i];
                        dpa.data()[i] = dacc[i];
                    }
                    return nb::make_tuple(
                        nb::make_tuple(make_vector(p, 3), make_vector(pv, 3), make_vector(pa, 3)),
                        nb::make_tuple(
                            make_vector(dp, 3), make_vector(dpv, 3), make_vector(dpa, 3)));
                },
                "model"_a, "q"_a, "v"_a, "a"_a, "dq"_a, "dv"_a, "da"_a, nb::kw_only(),
                "workspace"_a = none,
                "((com, vel, acc), (dcom, dvel, dacc)): fused JVP of center_of_mass(q, v, a).");
            m.def(
                "mass_matvec_jvp",
                [](Handle& h, const In1<T>& q, const In1<T>& x, const In1<T>& dq, const In1<T>& dx,
                    W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(x, nv(h), "x");
                    require_size(dq, nv(h), "dq");
                    require_size(dx, nv(h), "dx");
                    auto y = vector_output<T>(nb::none(), nv(h));
                    auto dy = vector_output<T>(nb::none(), nv(h));
                    articulus::detail::mass_matvec_jvp(h.model.view(), pick_workspace(h, workspace),
                        pick_jvp(h, workspace), q.data(), x.data(), dq.data(), dx.data(), y.data,
                        dy.data);
                    return nb::make_tuple(y.object, dy.object);
                },
                "model"_a, "q"_a, "x"_a, "dq"_a, "dx"_a, nb::kw_only(), "workspace"_a = none,
                "(y, dy) for y = M(q) x along (dq, dx).");
            m.def(
                "inverse_mass_matvec_jvp",
                [](Handle& h, const In1<T>& q, const In1<T>& x, const In1<T>& dq, const In1<T>& dx,
                    W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(x, nv(h), "x");
                    require_size(dq, nv(h), "dq");
                    require_size(dx, nv(h), "dx");
                    auto z = vector_output<T>(nb::none(), nv(h));
                    auto dz = vector_output<T>(nb::none(), nv(h));
                    articulus::detail::inverse_mass_matvec_jvp(h.model.view(),
                        pick_workspace(h, workspace), pick_jvp(h, workspace), q.data(), x.data(),
                        dq.data(), dx.data(), z.data, dz.data);
                    return nb::make_tuple(z.object, dz.object);
                },
                "model"_a, "q"_a, "x"_a, "dq"_a, "dx"_a, nb::kw_only(), "workspace"_a = none,
                "(z, dz) for z = M(q)^-1 x along (dq, dx).");
            m.def(
                "potential_energy_jvp",
                [](Handle& h, const In1<T>& q, const In1<T>& dq, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(dq, nv(h), "dq");
                    std::vector<T> q_bar(nv(h));
                    const T V = articulus::potential_energy(
                        h.model, pick_workspace(h, workspace), q.data(), q_bar.data());
                    T dV = T(0);
                    for (std::size_t i = 0; i < nv(h); ++i) {
                        dV += q_bar[i] * dq.data()[i];
                    }
                    return nb::make_tuple(V, dV);
                },
                "model"_a, "q"_a, "dq"_a, nb::kw_only(), "workspace"_a = none,
                "(V, dV): potential energy and its directional derivative along dq.");
            m.def(
                "kinetic_energy_jvp",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& dq, const In1<T>& dv,
                    W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(dq, nv(h), "dq");
                    require_size(dv, nv(h), "dv");
                    std::vector<T> q_bar(nv(h)), v_bar(nv(h));
                    const T E = articulus::kinetic_energy(h.model, pick_workspace(h, workspace),
                        q.data(), v.data(), q_bar.data(), v_bar.data());
                    T dE = T(0);
                    for (std::size_t i = 0; i < nv(h); ++i) {
                        dE += q_bar[i] * dq.data()[i] + v_bar[i] * dv.data()[i];
                    }
                    return nb::make_tuple(E, dE);
                },
                "model"_a, "q"_a, "v"_a, "dq"_a, "dv"_a, nb::kw_only(), "workspace"_a = none,
                "(T, dT): kinetic energy and its directional derivative along (dq, dv).");
            m.def(
                "center_of_mass_vjp",
                [](Handle& h, const In1<T>& q, const In1<T>& com_bar, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(com_bar, 3, "com_bar");
                    auto q_bar = vector_output<T>(nb::none(), nv(h));
                    articulus::center_of_mass_vjp(h.model, pick_workspace(h, workspace), q.data(),
                        com_bar.data(), q_bar.data);
                    return q_bar.object;
                },
                "model"_a, "q"_a, "com_bar"_a, nb::kw_only(), "workspace"_a = none,
                "J_com(q)^T com_bar, without assembling the Jacobian.");
            m.def(
                "center_of_mass_vjp",
                [](Handle& h, const In1<T>& q, const In1<T>& v,
                    const std::optional<In1<T>>& com_bar, const std::optional<In1<T>>& velocity_bar,
                    W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    if (com_bar) {
                        require_size(*com_bar, 3, "com_bar");
                    }
                    if (velocity_bar) {
                        require_size(*velocity_bar, 3, "velocity_bar");
                    }
                    auto q_bar = vector_output<T>(nb::none(), nv(h));
                    auto v_bar = vector_output<T>(nb::none(), nv(h));
                    articulus::center_of_mass_vjp(h.model, pick_workspace(h, workspace), q.data(),
                        v.data(), com_bar ? com_bar->data() : nullptr,
                        velocity_bar ? velocity_bar->data() : nullptr, q_bar.data, v_bar.data);
                    return nb::make_tuple(q_bar.object, v_bar.object);
                },
                "model"_a, "q"_a, "v"_a, "com_bar"_a = nb::none(), "velocity_bar"_a = nb::none(),
                nb::kw_only(), "workspace"_a = none,
                "(q_bar, v_bar) cotangents of (com, com_velocity) in (q, v).");
            m.def(
                "center_of_mass_vjp",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& a,
                    const std::optional<In1<T>>& com_bar, const std::optional<In1<T>>& velocity_bar,
                    const std::optional<In1<T>>& acceleration_bar, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(a, nv(h), "a");
                    if (com_bar) {
                        require_size(*com_bar, 3, "com_bar");
                    }
                    if (velocity_bar) {
                        require_size(*velocity_bar, 3, "velocity_bar");
                    }
                    if (acceleration_bar) {
                        require_size(*acceleration_bar, 3, "acceleration_bar");
                    }
                    auto q_bar = vector_output<T>(nb::none(), nv(h));
                    auto v_bar = vector_output<T>(nb::none(), nv(h));
                    auto a_bar = vector_output<T>(nb::none(), nv(h));
                    articulus::center_of_mass_vjp(h.model, pick_workspace(h, workspace),
                        pick_vjp(h, workspace), q.data(), v.data(), a.data(),
                        com_bar ? com_bar->data() : nullptr,
                        velocity_bar ? velocity_bar->data() : nullptr,
                        acceleration_bar ? acceleration_bar->data() : nullptr, q_bar.data,
                        v_bar.data, a_bar.data);
                    return nb::make_tuple(q_bar.object, v_bar.object, a_bar.object);
                },
                "model"_a, "q"_a, "v"_a, "a"_a, "com_bar"_a = nb::none(),
                "velocity_bar"_a = nb::none(), "acceleration_bar"_a = nb::none(), nb::kw_only(),
                "workspace"_a = none,
                "(q_bar, v_bar, a_bar) cotangents of (com, com_velocity, com_acceleration) in "
                "(q, v, a).");
            m.def(
                "rnea_vjp",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& a,
                    const In1<T>& tau_bar, const std::optional<In2<T>>& external_forces,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In1<T>>& contact_forces, const nb::object& param_grads,
                    W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(a, nv(h), "a");
                    require_size(tau_bar, nv(h), "tau_bar");
                    require_shape(external_forces, bodies(h), 6, "external_forces");
                    ExternalForces<T> external(h, external_forces);
                    auto tau = vector_output<T>(nb::none(), nv(h));
                    auto q_bar = vector_output<T>(nb::none(), nv(h));
                    auto v_bar = vector_output<T>(nb::none(), nv(h));
                    auto a_bar = vector_output<T>(nb::none(), nv(h));
                    ContactArguments<T> contact(
                        contacts, contact_forces, std::optional<In1<T>> { }, 1);
                    std::optional<Owned<T>> lambda_bar;
                    if (contact) {
                        lambda_bar.emplace(contact.count);
                        contact.forces.cotangents = lambda_bar->data();
                    }
                    HostParameterCotangents<T> pgrads(param_grads, 1, bodies(h), nv(h), false);
                    if (pgrads.active()) {
                        articulus::rnea_vjp(h.model, pick_workspace(h, workspace),
                            pick_vjp(h, workspace), q.data(), v.data(), a.data(), tau_bar.data(),
                            tau.data, q_bar.data, v_bar.data, a_bar.data, pgrads.get(),
                            external.data, contact ? &contact.forces : nullptr);
                    } else {
                        contact.call([&](const auto&... forces) {
                            articulus::rnea_vjp(h.model, pick_workspace(h, workspace),
                                pick_vjp(h, workspace), q.data(), v.data(), a.data(),
                                tau_bar.data(), external.data, forces..., tau.data, q_bar.data,
                                v_bar.data, a_bar.data);
                        });
                    }
                    nb::object out = contact
                        ? nb::make_tuple(tau.object, q_bar.object, v_bar.object, a_bar.object,
                              make_vector(*lambda_bar, contact.count))
                        : nb::make_tuple(tau.object, q_bar.object, v_bar.object, a_bar.object);
                    return pgrads.active() ? append_to_tuple(out, pgrads.result) : out;
                },
                "model"_a, "q"_a, "v"_a, "a"_a, "tau_bar"_a, nb::kw_only(),
                "external_forces"_a = none, "contacts"_a = none, "contact_forces"_a = none,
                "param_grads"_a = none, "workspace"_a = none,
                "Reverse-mode (VJP) companion to rnea: (tau, q_bar, v_bar, a_bar) for the "
                "cotangent tau_bar, lambda_bar with contacts=, and param_grads dict last when "
                "requested.");
            m.def(
                "aba_vjp",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& tau,
                    const In1<T>& a_bar, const std::optional<In2<T>>& external_forces,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In1<T>>& contact_forces, const nb::object& param_grads,
                    W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(tau, nv(h), "tau");
                    require_size(a_bar, nv(h), "a_bar");
                    require_shape(external_forces, bodies(h), 6, "external_forces");
                    ExternalForces<T> external(h, external_forces);
                    auto a = vector_output<T>(nb::none(), nv(h));
                    auto tau_bar = vector_output<T>(nb::none(), nv(h));
                    auto q_bar = vector_output<T>(nb::none(), nv(h));
                    auto v_bar = vector_output<T>(nb::none(), nv(h));
                    ContactArguments<T> contact(
                        contacts, contact_forces, std::optional<In1<T>> { }, 1);
                    std::optional<Owned<T>> lambda_bar;
                    if (contact) {
                        lambda_bar.emplace(contact.count);
                        contact.forces.cotangents = lambda_bar->data();
                    }
                    HostParameterCotangents<T> pgrads(param_grads, 1, bodies(h), nv(h), false);
                    if (pgrads.active()) {
                        articulus::aba_vjp(h.model, pick_workspace(h, workspace),
                            pick_vjp(h, workspace), q.data(), v.data(), tau.data(), a_bar.data(),
                            a.data, tau_bar.data, q_bar.data, v_bar.data, pgrads.get(),
                            external.data, contact ? &contact.forces : nullptr);
                    } else {
                        contact.call([&](const auto&... forces) {
                            articulus::aba_vjp(h.model, pick_workspace(h, workspace),
                                pick_vjp(h, workspace), q.data(), v.data(), tau.data(),
                                a_bar.data(), external.data, forces..., a.data, tau_bar.data,
                                q_bar.data, v_bar.data);
                        });
                    }
                    nb::object out = contact
                        ? nb::make_tuple(a.object, tau_bar.object, q_bar.object, v_bar.object,
                              make_vector(*lambda_bar, contact.count))
                        : nb::make_tuple(a.object, tau_bar.object, q_bar.object, v_bar.object);
                    return pgrads.active() ? append_to_tuple(out, pgrads.result) : out;
                },
                "model"_a, "q"_a, "v"_a, "tau"_a, "a_bar"_a, nb::kw_only(),
                "external_forces"_a = none, "contacts"_a = none, "contact_forces"_a = none,
                "param_grads"_a = none, "workspace"_a = none,
                "Reverse-mode (VJP) companion to aba: (a, tau_bar, q_bar, v_bar) for the "
                "cotangent a_bar, lambda_bar with contacts=, and param_grads dict last when "
                "requested.");
            // ---- contacts ------------------------------------------------------------------
            m.def(
                "contact_jacobian",
                [](Handle& h, const articulus::ContactSet<T>& contacts, const In1<T>& q,
                    W* workspace) {
                    require_size(q, nq(h), "q");
                    const std::size_t rows = static_cast<std::size_t>(contacts.force_dimension());
                    Owned<T> Jc(rows * nv(h));
                    articulus::contact_jacobian(
                        h.model, pick_workspace(h, workspace), contacts, q.data(), Jc.data());
                    return make_matrix(Jc, rows, nv(h), true);
                },
                "model"_a, "contacts"_a, "q"_a, nb::kw_only(), "workspace"_a = none,
                "The stacked contact Jacobian, (force_dimension, nv): each contact's rows of its "
                "frame Jacobian in its coordinates, the linear rows alone for a point contact.");
            m.def(
                "contact_jacobian_transpose_matvec",
                [](Handle& h, const articulus::ContactSet<T>& contacts, const In1<T>& q,
                    const In1<T>& contact_forces, W* workspace) {
                    require_size(q, nq(h), "q");
                    const ContactArguments<T> contact(&contacts,
                        std::optional<In1<T>>(contact_forces), std::optional<In1<T>> { });
                    Owned<T> y(nv(h));
                    articulus::contact_jacobian_transpose_matvec(
                        h.model, pick_workspace(h, workspace), contact.forces, q.data(), y.data());
                    return make_vector(y, nv(h));
                },
                "model"_a, "contacts"_a, "q"_a, "contact_forces"_a, nb::kw_only(),
                "workspace"_a = none, "Jc^T lambda, the generalized force of the contact forces.");
            m.def(
                "contact_jacobian_transpose_matvec_jvp",
                [](Handle& h, const articulus::ContactSet<T>& contacts, const In1<T>& q,
                    const In1<T>& dq, const In1<T>& contact_forces,
                    const std::optional<In1<T>>& contact_force_tangents,
                    const nb::object& param_tangents, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(dq, nv(h), "dq");
                    const ContactArguments<T> contact(
                        &contacts, std::optional<In1<T>>(contact_forces), contact_force_tangents);
                    Owned<T> y(nv(h)), dy(nv(h));
                    HostParameterTangents<T> params(param_tangents, 1, bodies(h), nv(h), false);
                    if (params.active()) {
                        articulus::contact_jacobian_transpose_matvec_jvp(h.model,
                            pick_workspace(h, workspace), contact.forces, q.data(), dq.data(),
                            params.get(), y.data(), dy.data());
                    } else {
                        articulus::contact_jacobian_transpose_matvec_jvp(h.model,
                            pick_workspace(h, workspace), contact.forces, q.data(), dq.data(),
                            y.data(), dy.data());
                    }
                    return nb::make_tuple(make_vector(y, nv(h)), make_vector(dy, nv(h)));
                },
                "model"_a, "contacts"_a, "q"_a, "dq"_a, "contact_forces"_a, nb::kw_only(),
                "contact_force_tangents"_a = none, "param_tangents"_a = none, "workspace"_a = none,
                "(y, dy): Jc^T lambda and its tangent along dq, contact_force_tangents and "
                "optional param_tangents.");
            m.def(
                "contact_jacobian_transpose_matvec_vjp",
                [](Handle& h, const articulus::ContactSet<T>& contacts, const In1<T>& q,
                    const In1<T>& y_bar, const In1<T>& contact_forces,
                    const nb::object& param_grads, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(y_bar, nv(h), "y_bar");
                    ContactArguments<T> contact(&contacts, std::optional<In1<T>>(contact_forces),
                        std::optional<In1<T>> { });
                    Owned<T> y(nv(h)), q_bar(nv(h)), lambda_bar(contact.count);
                    contact.forces.cotangents = lambda_bar.data();
                    HostParameterCotangents<T> pgrads(param_grads, 1, bodies(h), nv(h), false);
                    if (pgrads.active()) {
                        articulus::contact_jacobian_transpose_matvec_vjp(h.model,
                            pick_workspace(h, workspace), contact.forces, q.data(), y_bar.data(),
                            y.data(), q_bar.data(), pgrads.get());
                    } else {
                        articulus::contact_jacobian_transpose_matvec_vjp(h.model,
                            pick_workspace(h, workspace), contact.forces, q.data(), y_bar.data(),
                            y.data(), q_bar.data());
                    }
                    nb::object out = nb::make_tuple(make_vector(y, nv(h)),
                        make_vector(q_bar, nv(h)), make_vector(lambda_bar, contact.count));
                    return pgrads.active() ? append_to_tuple(out, pgrads.result) : out;
                },
                "model"_a, "contacts"_a, "q"_a, "y_bar"_a, "contact_forces"_a, nb::kw_only(),
                "param_grads"_a = none, "workspace"_a = none,
                "(y, q_bar, lambda_bar[, param_grads]) for the cotangent y_bar of Jc^T lambda.");
            m.def(
                "contact_acceleration",
                [](Handle& h, const articulus::ContactSet<T>& contacts, const In1<T>& q,
                    const In1<T>& v, const In1<T>& a, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(a, nv(h), "a");
                    const std::size_t rows = static_cast<std::size_t>(contacts.force_dimension());
                    Owned<T> r(rows);
                    articulus::contact_acceleration(h.model, pick_workspace(h, workspace), contacts,
                        q.data(), v.data(), a.data(), r.data());
                    return make_vector(r, rows);
                },
                "model"_a, "contacts"_a, "q"_a, "v"_a, "a"_a, nb::kw_only(), "workspace"_a = none,
                "The contact accelerations, (force_dimension,): the gravity-free classical "
                "acceleration "
                "of each point contact and the time derivative of each wrench contact's twist, in "
                "their coordinates. This is Jc a + dJc v, except for a point contact in LOCAL "
                "axes, "
                "where the classical acceleration adds w x (Jc v), zero at a contact at rest.");
            m.def(
                "contact_acceleration_jvp",
                [](Handle& h, const articulus::ContactSet<T>& contacts, const In1<T>& q,
                    const In1<T>& v, const In1<T>& a, const In1<T>& dq, const In1<T>& dv,
                    const In1<T>& da, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(a, nv(h), "a");
                    require_size(dq, nv(h), "dq");
                    require_size(dv, nv(h), "dv");
                    require_size(da, nv(h), "da");
                    const std::size_t rows = static_cast<std::size_t>(contacts.force_dimension());
                    Owned<T> r(rows), dr(rows);
                    articulus::contact_acceleration_jvp(h.model, pick_workspace(h, workspace),
                        pick_jvp(h, workspace), contacts, q.data(), v.data(), a.data(), dq.data(),
                        dv.data(), da.data(), r.data(), dr.data());
                    return nb::make_tuple(make_vector(r, rows), make_vector(dr, rows));
                },
                "model"_a, "contacts"_a, "q"_a, "v"_a, "a"_a, "dq"_a, "dv"_a, "da"_a, nb::kw_only(),
                "workspace"_a = none,
                "(r, dr): the contact accelerations and their tangent along (dq, dv, da).");
            m.def(
                "contact_acceleration_vjp",
                [](Handle& h, const articulus::ContactSet<T>& contacts, const In1<T>& q,
                    const In1<T>& v, const In1<T>& a, const In1<T>& r_bar, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(a, nv(h), "a");
                    const std::size_t rows = static_cast<std::size_t>(contacts.force_dimension());
                    require_size(r_bar, rows, "r_bar");
                    Owned<T> r(rows), q_bar(nv(h)), v_bar(nv(h)), a_bar(nv(h));
                    articulus::contact_acceleration_vjp(h.model, pick_workspace(h, workspace),
                        pick_vjp(h, workspace), contacts, q.data(), v.data(), a.data(),
                        r_bar.data(), r.data(), q_bar.data(), v_bar.data(), a_bar.data());
                    return nb::make_tuple(make_vector(r, rows), make_vector(q_bar, nv(h)),
                        make_vector(v_bar, nv(h)), make_vector(a_bar, nv(h)));
                },
                "model"_a, "contacts"_a, "q"_a, "v"_a, "a"_a, "r_bar"_a, nb::kw_only(),
                "workspace"_a = none, "(r, q_bar, v_bar, a_bar) for the cotangent r_bar.");
            m.def(
                "mass_matvec_vjp",
                [](Handle& h, const In1<T>& q, const In1<T>& x, const In1<T>& y_bar, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(x, nv(h), "x");
                    require_size(y_bar, nv(h), "y_bar");
                    auto y = vector_output<T>(nb::none(), nv(h));
                    auto q_bar = vector_output<T>(nb::none(), nv(h));
                    auto x_bar = vector_output<T>(nb::none(), nv(h));
                    articulus::mass_matvec_vjp(h.model, pick_workspace(h, workspace),
                        pick_vjp(h, workspace), q.data(), x.data(), y_bar.data(), y.data,
                        q_bar.data, x_bar.data);
                    return nb::make_tuple(y.object, q_bar.object, x_bar.object);
                },
                "model"_a, "q"_a, "x"_a, "y_bar"_a, nb::kw_only(), "workspace"_a = none,
                "Reverse-mode (VJP) companion to mass_matvec: (y, q_bar, x_bar) for y = M(q) @ x "
                "and the cotangent y_bar.");
            m.def(
                "inverse_mass_matvec_vjp",
                [](Handle& h, const In1<T>& q, const In1<T>& x, const In1<T>& z_bar, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(x, nv(h), "x");
                    require_size(z_bar, nv(h), "z_bar");
                    auto z = vector_output<T>(nb::none(), nv(h));
                    auto q_bar = vector_output<T>(nb::none(), nv(h));
                    auto x_bar = vector_output<T>(nb::none(), nv(h));
                    articulus::inverse_mass_matvec_vjp(h.model, pick_workspace(h, workspace),
                        pick_vjp(h, workspace), q.data(), x.data(), z_bar.data(), z.data,
                        q_bar.data, x_bar.data);
                    return nb::make_tuple(z.object, q_bar.object, x_bar.object);
                },
                "model"_a, "q"_a, "x"_a, "z_bar"_a, nb::kw_only(), "workspace"_a = none,
                "Reverse-mode (VJP) companion to inverse_mass_matvec: (z, q_bar, x_bar) for "
                "z = M(q)^-1 @ x and the cotangent z_bar.");

            // ---- constrained dynamics ------------------------------------------------------
            const auto refs = [](const articulus::ContactSet<T>& contacts,
                                  const std::optional<In1<T>>& references) -> const T* {
                require(!references
                        || references->size() == static_cast<std::size_t>(contacts.size()) * 7,
                    "references must hold 7 values (quaternion w, x, y, z, then position) per "
                    "contact");
                return references ? references->data() : nullptr;
            };
            const auto rows_of = [](const articulus::ContactSet<T>& contacts) {
                return static_cast<std::size_t>(contacts.force_dimension());
            };
            // The settings, warm-started from `guess` copied into the forces' output when given.
            const auto with_guess = [](const articulus::ContactSet<T>& contacts,
                                        const PyConstraintSettings* settings,
                                        const std::optional<In1<T>>& guess, T* output,
                                        const char* message) {
                auto s = constraint_settings<T>(settings);
                if (guess) {
                    require(guess->size() == static_cast<std::size_t>(contacts.force_dimension()),
                        message);
                    std::copy(guess->data(), guess->data() + guess->size(), output);
                    s.warm_start = true;
                }
                return s;
            };
            m.def(
                "constrained_aba",
                [=](Handle& h, const articulus::ContactSet<T>& contacts, const In1<T>& q,
                    const In1<T>& v, const In1<T>& tau, const PyConstraintSettings* settings,
                    const std::optional<In1<T>>& references,
                    const std::optional<In1<T>>& lambda_guess,
                    const std::optional<In2<T>>& external_forces, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(tau, nv(h), "tau");
                    require_shape(external_forces, bodies(h), 6, "external_forces");
                    const ExternalForces<T> wrenches(h, external_forces);
                    auto a = vector_output<T>(nb::none(), nv(h));
                    auto lambda = vector_output<T>(nb::none(), rows_of(contacts));
                    const auto s = with_guess(contacts, settings, lambda_guess, lambda.data,
                        "lambda_guess must have shape (force_dimension,)");
                    const auto result = articulus::constrained_aba(h.model,
                        pick_workspace(h, workspace), contacts, q.data(), v.data(), tau.data(), s,
                        a.data, lambda.data, refs(contacts, references), wrenches.data);
                    return nb::make_tuple(a.object, lambda.object, PyConstraintResult(result));
                },
                "model"_a, "contacts"_a, "q"_a, "v"_a, "tau"_a, nb::kw_only(), "settings"_a = none,
                "references"_a = none, "lambda_guess"_a = none, "external_forces"_a = none,
                "workspace"_a = none,
                "(a, lambda, result): the forward dynamics under the contacts, M a + h - Jc^T "
                "lambda = tau with contact_acceleration(a) (plus the Baumgarte terms) zero, and "
                "the ConstraintResult. lambda (force_dimension,) is in the contacts' coordinates; "
                "redundant contacts give the forces of least norm in the contacts' frames. "
                "references (7 per contact: unit quaternion w, x, y, z, then position, as a "
                "free-flyer "
                "configuration) are the placements of the "
                "Kp term. lambda_guess (force_dimension,) warm-starts the recursive solver, for "
                "example with the previous step's lambda; with redundant contacts the forces are "
                "then those nearest the guess instead of those of least norm.");
            m.def(
                "constrained_aba_jvp",
                [=](Handle& h, const articulus::ContactSet<T>& contacts, const In1<T>& q,
                    const In1<T>& v, const In1<T>& tau, const In1<T>& dq, const In1<T>& dv,
                    const In1<T>& dtau, const PyConstraintSettings* settings,
                    const std::optional<In1<T>>& references,
                    const std::optional<In1<T>>& lambda_guess,
                    const std::optional<In2<T>>& external_forces,
                    const std::optional<In2<T>>& external_force_tangents,
                    const nb::object& param_tangents, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(tau, nv(h), "tau");
                    require_size(dq, nv(h), "dq");
                    require_size(dv, nv(h), "dv");
                    require_size(dtau, nv(h), "dtau");
                    require_shape(external_forces, bodies(h), 6, "external_forces");
                    require_shape(external_force_tangents, bodies(h), 6, "external_force_tangents");
                    const ExternalForces<T> wrenches(h, external_forces);
                    const ExternalForces<T> wrench_tangents(h, external_force_tangents);
                    auto a = vector_output<T>(nb::none(), nv(h));
                    auto da = vector_output<T>(nb::none(), nv(h));
                    auto lambda = vector_output<T>(nb::none(), rows_of(contacts));
                    auto dlambda = vector_output<T>(nb::none(), rows_of(contacts));
                    const auto s = with_guess(contacts, settings, lambda_guess, lambda.data,
                        "lambda_guess must have shape (force_dimension,)");
                    HostParameterTangents<T> params(param_tangents, 1, bodies(h), nv(h), false);
                    const auto result = params.active()
                        ? articulus::constrained_aba_jvp(h.model, pick_workspace(h, workspace),
                              pick_jvp(h, workspace), contacts, q.data(), v.data(), tau.data(),
                              dq.data(), dv.data(), dtau.data(), params.get(), s, a.data,
                              lambda.data, da.data, dlambda.data, refs(contacts, references),
                              wrenches.data, wrench_tangents.data)
                        : articulus::constrained_aba_jvp(h.model, pick_workspace(h, workspace),
                              pick_jvp(h, workspace), contacts, q.data(), v.data(), tau.data(),
                              dq.data(), dv.data(), dtau.data(), s, a.data, lambda.data, da.data,
                              dlambda.data, refs(contacts, references), wrenches.data,
                              wrench_tangents.data);
                    return nb::make_tuple(a.object, lambda.object, da.object, dlambda.object,
                        PyConstraintResult(result));
                },
                "model"_a, "contacts"_a, "q"_a, "v"_a, "tau"_a, "dq"_a, "dv"_a, "dtau"_a,
                nb::kw_only(), "settings"_a = none, "references"_a = none, "lambda_guess"_a = none,
                "external_forces"_a = none, "external_force_tangents"_a = none,
                "param_tangents"_a = none, "workspace"_a = none,
                "(a, lambda, da, dlambda, result): constrained_aba and its tangent along (dq, dv, "
                "dtau) and optional param_tangents; the references are constants.");
            m.def(
                "constrained_aba_jvp",
                [=](Handle& h, const articulus::ContactSet<T>& contacts, const In1<T>& q,
                    const In1<T>& v, const In1<T>& tau, const In2<T>& dq, const In2<T>& dv,
                    const In2<T>& dtau, const PyConstraintSettings* settings,
                    const std::optional<In1<T>>& references,
                    const std::optional<In1<T>>& lambda_guess,
                    const std::optional<In2<T>>& external_forces,
                    const std::optional<In3<T>>& external_force_tangents,
                    const nb::object& param_tangents, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(tau, nv(h), "tau");
                    const std::size_t count = dq.shape(0);
                    require(count >= 1, "tangent count must be >= 1");
                    require_shape(dq, count, nv(h), "dq");
                    require_shape(dv, count, nv(h), "dv");
                    require_shape(dtau, count, nv(h), "dtau");
                    require_shape(external_forces, bodies(h), 6, "external_forces");
                    require(!external_force_tangents
                            || (external_force_tangents->shape(0) == count
                                && external_force_tangents->shape(1) == bodies(h)
                                && external_force_tangents->shape(2) == 6),
                        "external_force_tangents must have shape (count, num_bodies, 6)");
                    const ExternalForces<T> wrenches(h, external_forces);
                    auto a = vector_output<T>(nb::none(), nv(h));
                    auto lambda = vector_output<T>(nb::none(), rows_of(contacts));
                    Owned<T> da(count * nv(h));
                    Owned<T> dlambda(count * rows_of(contacts));
                    const auto s = with_guess(contacts, settings, lambda_guess, lambda.data,
                        "lambda_guess must have shape (force_dimension,)");
                    HostParameterTangents<T> params(param_tangents, count, bodies(h), nv(h), true);
                    auto group = articulus::TangentGroup<T>(static_cast<int>(count))
                                     .with_dq(dq.data())
                                     .with_dv(dv.data())
                                     .with_dtau(dtau.data())
                                     .with_external_forces(external_force_tangents
                                             ? external_force_tangents->data()
                                             : nullptr)
                                     .with_parameters(params.get());
                    const auto result = articulus::constrained_aba_jvp(h.model,
                        pick_workspace(h, workspace), pick_jvp(h, workspace), contacts, q.data(),
                        v.data(), tau.data(), group, s, a.data, lambda.data, da.data(),
                        dlambda.data(), refs(contacts, references), wrenches.data);
                    return nb::make_tuple(a.object, lambda.object,
                        make_matrix(da, count, nv(h), false),
                        make_matrix(dlambda, count, rows_of(contacts), false),
                        PyConstraintResult(result));
                },
                "model"_a, "contacts"_a, "q"_a, "v"_a, "tau"_a, "dq"_a, "dv"_a, "dtau"_a,
                nb::kw_only(), "settings"_a = none, "references"_a = none, "lambda_guess"_a = none,
                "external_forces"_a = none, "external_force_tangents"_a = none,
                "param_tangents"_a = none, "workspace"_a = none,
                "Multi-tangent constrained_aba_jvp.");
            m.def(
                "constrained_aba_vjp",
                [=](Handle& h, const articulus::ContactSet<T>& contacts, const In1<T>& q,
                    const In1<T>& v, const In1<T>& tau, const In1<T>& a_bar,
                    const std::optional<In1<T>>& lambda_bar, const PyConstraintSettings* settings,
                    const std::optional<In1<T>>& references,
                    const std::optional<In1<T>>& lambda_guess,
                    const std::optional<In2<T>>& external_forces, const nb::object& param_grads,
                    W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(tau, nv(h), "tau");
                    require_size(a_bar, nv(h), "a_bar");
                    require_shape(external_forces, bodies(h), 6, "external_forces");
                    const ExternalForces<T> wrenches(h, external_forces);
                    require(!lambda_bar || lambda_bar->size() == rows_of(contacts),
                        "lambda_bar must have force_dimension values");
                    auto a = vector_output<T>(nb::none(), nv(h));
                    auto lambda = vector_output<T>(nb::none(), rows_of(contacts));
                    const auto s = with_guess(contacts, settings, lambda_guess, lambda.data,
                        "lambda_guess must have shape (force_dimension,)");
                    auto q_bar = vector_output<T>(nb::none(), nv(h));
                    auto v_bar = vector_output<T>(nb::none(), nv(h));
                    auto tau_bar = vector_output<T>(nb::none(), nv(h));
                    HostParameterCotangents<T> pgrads(param_grads, 1, bodies(h), nv(h), false);
                    const auto result = pgrads.active()
                        ? articulus::constrained_aba_vjp(h.model, pick_workspace(h, workspace),
                              pick_vjp(h, workspace), contacts, q.data(), v.data(), tau.data(),
                              a_bar.data(), lambda_bar ? lambda_bar->data() : nullptr, s, a.data,
                              lambda.data, q_bar.data, v_bar.data, tau_bar.data, pgrads.get(),
                              refs(contacts, references), wrenches.data)
                        : articulus::constrained_aba_vjp(h.model, pick_workspace(h, workspace),
                              pick_vjp(h, workspace), contacts, q.data(), v.data(), tau.data(),
                              a_bar.data(), lambda_bar ? lambda_bar->data() : nullptr, s, a.data,
                              lambda.data, q_bar.data, v_bar.data, tau_bar.data,
                              refs(contacts, references), wrenches.data);
                    nb::object out = nb::make_tuple(a.object, lambda.object, q_bar.object,
                        v_bar.object, tau_bar.object, PyConstraintResult(result));
                    return pgrads.active() ? append_to_tuple(out, pgrads.result) : out;
                },
                "model"_a, "contacts"_a, "q"_a, "v"_a, "tau"_a, "a_bar"_a, nb::kw_only(),
                "lambda_bar"_a = none, "settings"_a = none, "references"_a = none,
                "lambda_guess"_a = none, "external_forces"_a = none, "param_grads"_a = none,
                "workspace"_a = none,
                "(a, lambda, q_bar, v_bar, tau_bar, result[, param_grads]) for the cotangents "
                "a_bar and lambda_bar (zero when omitted).");
            m.def(
                "constrained_aba_derivatives",
                [=](Handle& h, const articulus::ContactSet<T>& contacts, const In1<T>& q,
                    const In1<T>& v, const In1<T>& tau, const PyConstraintSettings* settings,
                    const std::optional<In1<T>>& references,
                    const std::optional<In2<T>>& external_forces, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(tau, nv(h), "tau");
                    require_shape(external_forces, bodies(h), 6, "external_forces");
                    const ExternalForces<T> wrenches(h, external_forces);
                    const std::size_t n = nv(h), rows = rows_of(contacts);
                    auto da_dq = matrix_output<T>(nb::none(), n, n);
                    auto da_dv = matrix_output<T>(nb::none(), n, n);
                    auto da_dtau = matrix_output<T>(nb::none(), n, n);
                    auto dl_dq = matrix_output<T>(nb::none(), rows, n);
                    auto dl_dv = matrix_output<T>(nb::none(), rows, n);
                    auto dl_dtau = matrix_output<T>(nb::none(), rows, n);
                    auto a = vector_output<T>(nb::none(), n);
                    auto lambda = vector_output<T>(nb::none(), rows);
                    const auto result = articulus::constrained_aba_derivatives(h.model,
                        pick_workspace(h, workspace), pick_derivatives(h, workspace),
                        pick_jvp(h, workspace), contacts, q.data(), v.data(), tau.data(),
                        constraint_settings<T>(settings), a.data, lambda.data, da_dq.data,
                        da_dv.data, da_dtau.data, dl_dq.data, dl_dv.data, dl_dtau.data,
                        refs(contacts, references), wrenches.data);
                    return nb::make_tuple(da_dq.object, da_dv.object, da_dtau.object, dl_dq.object,
                        dl_dv.object, dl_dtau.object, a.object, lambda.object,
                        PyConstraintResult(result));
                },
                "model"_a, "contacts"_a, "q"_a, "v"_a, "tau"_a, nb::kw_only(), "settings"_a = none,
                "references"_a = none, "external_forces"_a = none, "workspace"_a = none,
                "(da/dq, da/dv, da/dtau, dlambda/dq, dlambda/dv, dlambda/dtau, a, lambda, "
                "result): the dense derivatives of constrained_aba, (nv, nv) and "
                "(force_dimension, nv); the derivative with respect to q is with respect to the "
                "tangent.");
            m.def(
                "impulse_dynamics",
                [=](Handle& h, const articulus::ContactSet<T>& contacts, const In1<T>& q,
                    const In1<T>& v, T restitution, const PyConstraintSettings* settings,
                    const std::optional<In1<T>>& impulse_guess, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    auto v_plus = vector_output<T>(nb::none(), nv(h));
                    auto impulse = vector_output<T>(nb::none(), rows_of(contacts));
                    const auto s = with_guess(contacts, settings, impulse_guess, impulse.data,
                        "impulse_guess must have shape (force_dimension,)");
                    const auto result = articulus::impulse_dynamics(h.model,
                        pick_workspace(h, workspace), contacts, q.data(), v.data(), restitution, s,
                        v_plus.data, impulse.data);
                    return nb::make_tuple(
                        v_plus.object, impulse.object, PyConstraintResult(result));
                },
                "model"_a, "contacts"_a, "q"_a, "v"_a, nb::kw_only(), "restitution"_a = T(0),
                "settings"_a = none, "impulse_guess"_a = none, "workspace"_a = none,
                "(v_plus, impulse, result): the velocity after an impact, M (v_plus - v) = Jc^T "
                "impulse with Jc v_plus = -restitution Jc v. impulse_guess warm-starts the "
                "recursive solver as lambda_guess does for constrained_aba.");
            m.def(
                "impulse_dynamics_jvp",
                [=](Handle& h, const articulus::ContactSet<T>& contacts, const In1<T>& q,
                    const In1<T>& v, const In1<T>& dq, const In1<T>& dv, T restitution,
                    const PyConstraintSettings* settings,
                    const std::optional<In1<T>>& impulse_guess, const nb::object& param_tangents,
                    W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(dq, nv(h), "dq");
                    require_size(dv, nv(h), "dv");
                    auto v_plus = vector_output<T>(nb::none(), nv(h));
                    auto dv_plus = vector_output<T>(nb::none(), nv(h));
                    auto impulse = vector_output<T>(nb::none(), rows_of(contacts));
                    auto dimpulse = vector_output<T>(nb::none(), rows_of(contacts));
                    const auto s = with_guess(contacts, settings, impulse_guess, impulse.data,
                        "impulse_guess must have shape (force_dimension,)");
                    HostParameterTangents<T> params(param_tangents, 1, bodies(h), nv(h), false);
                    const auto result = params.active()
                        ? articulus::impulse_dynamics_jvp(h.model, pick_workspace(h, workspace),
                              pick_jvp(h, workspace), contacts, q.data(), v.data(), restitution,
                              dq.data(), dv.data(), params.get(), s, v_plus.data, impulse.data,
                              dv_plus.data, dimpulse.data)
                        : articulus::impulse_dynamics_jvp(h.model, pick_workspace(h, workspace),
                              pick_jvp(h, workspace), contacts, q.data(), v.data(), restitution,
                              dq.data(), dv.data(), s, v_plus.data, impulse.data, dv_plus.data,
                              dimpulse.data);
                    return nb::make_tuple(v_plus.object, impulse.object, dv_plus.object,
                        dimpulse.object, PyConstraintResult(result));
                },
                "model"_a, "contacts"_a, "q"_a, "v"_a, "dq"_a, "dv"_a, nb::kw_only(),
                "restitution"_a = T(0), "settings"_a = none, "impulse_guess"_a = none,
                "param_tangents"_a = none, "workspace"_a = none,
                "(v_plus, impulse, dv_plus, dimpulse, result): impulse_dynamics and its tangent.");
            m.def(
                "impulse_dynamics_jvp",
                [=](Handle& h, const articulus::ContactSet<T>& contacts, const In1<T>& q,
                    const In1<T>& v, const In2<T>& dq, const In2<T>& dv, T restitution,
                    const PyConstraintSettings* settings,
                    const std::optional<In1<T>>& impulse_guess, const nb::object& param_tangents,
                    W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    const std::size_t count = dq.shape(0);
                    require(count >= 1, "tangent count must be >= 1");
                    require_shape(dq, count, nv(h), "dq");
                    require_shape(dv, count, nv(h), "dv");
                    auto v_plus = vector_output<T>(nb::none(), nv(h));
                    auto impulse = vector_output<T>(nb::none(), rows_of(contacts));
                    Owned<T> dv_plus(count * nv(h));
                    Owned<T> dimpulse(count * rows_of(contacts));
                    const auto s = with_guess(contacts, settings, impulse_guess, impulse.data,
                        "impulse_guess must have shape (force_dimension,)");
                    HostParameterTangents<T> params(param_tangents, count, bodies(h), nv(h), true);
                    auto group = articulus::TangentGroup<T>(static_cast<int>(count))
                                     .with_dq(dq.data())
                                     .with_dv(dv.data())
                                     .with_parameters(params.get());
                    const auto result
                        = articulus::impulse_dynamics_jvp(h.model, pick_workspace(h, workspace),
                            pick_jvp(h, workspace), contacts, q.data(), v.data(), restitution,
                            group, s, v_plus.data, impulse.data, dv_plus.data(), dimpulse.data());
                    return nb::make_tuple(v_plus.object, impulse.object,
                        make_matrix(dv_plus, count, nv(h), false),
                        make_matrix(dimpulse, count, rows_of(contacts), false),
                        PyConstraintResult(result));
                },
                "model"_a, "contacts"_a, "q"_a, "v"_a, "dq"_a, "dv"_a, nb::kw_only(),
                "restitution"_a = T(0), "settings"_a = none, "impulse_guess"_a = none,
                "param_tangents"_a = none, "workspace"_a = none,
                "Multi-tangent impulse_dynamics_jvp.");
            m.def(
                "impulse_dynamics_vjp",
                [=](Handle& h, const articulus::ContactSet<T>& contacts, const In1<T>& q,
                    const In1<T>& v, const In1<T>& v_plus_bar,
                    const std::optional<In1<T>>& impulse_bar, T restitution,
                    const PyConstraintSettings* settings,
                    const std::optional<In1<T>>& impulse_guess, const nb::object& param_grads,
                    W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(v_plus_bar, nv(h), "v_plus_bar");
                    require(!impulse_bar || impulse_bar->size() == rows_of(contacts),
                        "impulse_bar must have force_dimension values");
                    auto v_plus = vector_output<T>(nb::none(), nv(h));
                    auto impulse = vector_output<T>(nb::none(), rows_of(contacts));
                    const auto s = with_guess(contacts, settings, impulse_guess, impulse.data,
                        "impulse_guess must have shape (force_dimension,)");
                    auto q_bar = vector_output<T>(nb::none(), nv(h));
                    auto v_bar = vector_output<T>(nb::none(), nv(h));
                    HostParameterCotangents<T> pgrads(param_grads, 1, bodies(h), nv(h), false);
                    const auto result = pgrads.active()
                        ? articulus::impulse_dynamics_vjp(h.model, pick_workspace(h, workspace),
                              pick_vjp(h, workspace), contacts, q.data(), v.data(), restitution,
                              v_plus_bar.data(), impulse_bar ? impulse_bar->data() : nullptr, s,
                              v_plus.data, impulse.data, q_bar.data, v_bar.data, pgrads.get())
                        : articulus::impulse_dynamics_vjp(h.model, pick_workspace(h, workspace),
                              pick_vjp(h, workspace), contacts, q.data(), v.data(), restitution,
                              v_plus_bar.data(), impulse_bar ? impulse_bar->data() : nullptr, s,
                              v_plus.data, impulse.data, q_bar.data, v_bar.data);
                    nb::object out = nb::make_tuple(v_plus.object, impulse.object, q_bar.object,
                        v_bar.object, PyConstraintResult(result));
                    return pgrads.active() ? append_to_tuple(out, pgrads.result) : out;
                },
                "model"_a, "contacts"_a, "q"_a, "v"_a, "v_plus_bar"_a, nb::kw_only(),
                "impulse_bar"_a = none, "restitution"_a = T(0), "settings"_a = none,
                "impulse_guess"_a = none, "param_grads"_a = none, "workspace"_a = none,
                "(v_plus, impulse, q_bar, v_bar, result[, param_grads]) for the cotangents "
                "v_plus_bar and impulse_bar (zero when omitted).");
            m.def(
                "impulse_dynamics_derivatives",
                [=](Handle& h, const articulus::ContactSet<T>& contacts, const In1<T>& q,
                    const In1<T>& v, T restitution, const PyConstraintSettings* settings,
                    W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    const std::size_t n = nv(h), rows = rows_of(contacts);
                    auto dv_dq = matrix_output<T>(nb::none(), n, n);
                    auto dv_dv = matrix_output<T>(nb::none(), n, n);
                    auto di_dq = matrix_output<T>(nb::none(), rows, n);
                    auto di_dv = matrix_output<T>(nb::none(), rows, n);
                    auto v_plus = vector_output<T>(nb::none(), n);
                    auto impulse = vector_output<T>(nb::none(), rows);
                    const auto result = articulus::impulse_dynamics_derivatives(h.model,
                        pick_workspace(h, workspace), pick_derivatives(h, workspace),
                        pick_jvp(h, workspace), contacts, q.data(), v.data(), restitution,
                        constraint_settings<T>(settings), v_plus.data, impulse.data, dv_dq.data,
                        dv_dv.data, di_dq.data, di_dv.data);
                    return nb::make_tuple(dv_dq.object, dv_dv.object, di_dq.object, di_dv.object,
                        v_plus.object, impulse.object, PyConstraintResult(result));
                },
                "model"_a, "contacts"_a, "q"_a, "v"_a, nb::kw_only(), "restitution"_a = T(0),
                "settings"_a = none, "workspace"_a = none,
                "(dv_plus/dq, dv_plus/dv, dimpulse/dq, dimpulse/dv, v_plus, impulse, result): the "
                "dense derivatives of impulse_dynamics.");
            m.def(
                "delassus",
                [=](Handle& h, const articulus::ContactSet<T>& contacts, const In1<T>& q, T damping,
                    W* workspace) {
                    require_size(q, nq(h), "q");
                    const std::size_t rows = rows_of(contacts);
                    auto G = matrix_output<T>(nb::none(), rows, rows);
                    articulus::delassus(
                        h.model, pick_workspace(h, workspace), contacts, q.data(), G.data, damping);
                    return G.object;
                },
                "model"_a, "contacts"_a, "q"_a, nb::kw_only(), "damping"_a = T(0),
                "workspace"_a = none,
                "The Delassus matrix Jc M^-1 Jc^T + damping I, (force_dimension, "
                "force_dimension), in the contacts' coordinates.");
            m.def(
                "step",
                [=](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& tau, T dt,
                    const std::optional<In2<T>>& external_forces,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In1<T>>& contact_forces, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(tau, nv(h), "tau");
                    require_shape(external_forces, bodies(h), 6, "external_forces");
                    const ExternalForces<T> wrenches(h, external_forces);
                    ContactArguments<T> contact(
                        contacts, contact_forces, std::optional<In1<T>> { }, 1);
                    auto q_next = vector_output<T>(nb::none(), nq(h));
                    auto v_next = vector_output<T>(nb::none(), nv(h));
                    articulus::step(h.model, pick_workspace(h, workspace), q.data(), v.data(),
                        tau.data(), dt, wrenches.data, contact ? &contact.forces : nullptr,
                        q_next.data, v_next.data);
                    return nb::make_tuple(q_next.object, v_next.object);
                },
                "model"_a, "q"_a, "v"_a, "tau"_a, "dt"_a, nb::kw_only(), "external_forces"_a = none,
                "contacts"_a = none, "contact_forces"_a = none, "workspace"_a = none,
                "(q_next, v_next): one semi-implicit Euler step, v_next = v + dt * aba(q, v, tau), "
                "q_next = integrate(q, v_next, dt).");
            m.def(
                "step_jvp",
                [=](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& tau,
                    const In1<T>& dq, const In1<T>& dv, const In1<T>& dtau, T dt,
                    const std::optional<In2<T>>& external_forces,
                    const std::optional<In2<T>>& external_force_tangents,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In1<T>>& contact_forces,
                    const std::optional<In1<T>>& contact_force_tangents,
                    const nb::object& param_tangents, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(tau, nv(h), "tau");
                    require_size(dq, nv(h), "dq");
                    require_size(dv, nv(h), "dv");
                    require_size(dtau, nv(h), "dtau");
                    require_shape(external_forces, bodies(h), 6, "external_forces");
                    require_shape(external_force_tangents, bodies(h), 6, "external_force_tangents");
                    const ExternalForces<T> wrenches(h, external_forces);
                    const ExternalForces<T> wrench_tangents(h, external_force_tangents);
                    ContactArguments<T> contact(
                        contacts, contact_forces, contact_force_tangents, 1);
                    auto q_next = vector_output<T>(nb::none(), nq(h));
                    auto v_next = vector_output<T>(nb::none(), nv(h));
                    auto dq_next = vector_output<T>(nb::none(), nv(h));
                    auto dv_next = vector_output<T>(nb::none(), nv(h));
                    HostParameterTangents<T> params(param_tangents, 1, bodies(h), nv(h), false);
                    if (params.active()) {
                        articulus::step_jvp(h.model, pick_workspace(h, workspace),
                            pick_jvp(h, workspace), q.data(), v.data(), tau.data(), dq.data(),
                            dv.data(), dtau.data(), params.get(), dt, q_next.data, v_next.data,
                            dq_next.data, dv_next.data, wrenches.data, wrench_tangents.data,
                            contact ? &contact.forces : nullptr);
                    } else {
                        articulus::step_jvp(h.model, pick_workspace(h, workspace),
                            pick_jvp(h, workspace), q.data(), v.data(), tau.data(), dq.data(),
                            dv.data(), dtau.data(), dt, wrenches.data, wrench_tangents.data,
                            contact ? &contact.forces : nullptr, q_next.data, v_next.data,
                            dq_next.data, dv_next.data);
                    }
                    return nb::make_tuple(
                        q_next.object, v_next.object, dq_next.object, dv_next.object);
                },
                "model"_a, "q"_a, "v"_a, "tau"_a, "dq"_a, "dv"_a, "dtau"_a, "dt"_a, nb::kw_only(),
                "external_forces"_a = none, "external_force_tangents"_a = none, "contacts"_a = none,
                "contact_forces"_a = none, "contact_force_tangents"_a = none,
                "param_tangents"_a = none, "workspace"_a = none,
                "(q_next, v_next, dq_next, dv_next): step and its tangent along (dq, dv, dtau) "
                "and optional param_tangents.");
            m.def(
                "step_jvp",
                [=](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& tau,
                    const In2<T>& dq, const In2<T>& dv, const In2<T>& dtau, T dt,
                    const std::optional<In2<T>>& external_forces,
                    const std::optional<In3<T>>& external_force_tangents,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In1<T>>& contact_forces,
                    const std::optional<In2<T>>& contact_force_tangents,
                    const nb::object& param_tangents, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(tau, nv(h), "tau");
                    const std::size_t count = dq.shape(0);
                    require(count >= 1, "step_jvp tangent group must have at least 1 direction");
                    require_shape(dq, count, nv(h), "dq");
                    require_shape(dv, count, nv(h), "dv");
                    require_shape(dtau, count, nv(h), "dtau");
                    require_shape(external_forces, bodies(h), 6, "external_forces");
                    if (external_force_tangents) {
                        require(external_force_tangents->shape(0) == count
                                && external_force_tangents->shape(1) == bodies(h)
                                && external_force_tangents->shape(2) == 6,
                            "external_force_tangents must have shape (count, num_bodies, 6)");
                    }
                    const ExternalForces<T> wrenches(h, external_forces);
                    ContactArguments<T> contact(
                        contacts, contact_forces, contact_force_tangents, 1, count);
                    HostParameterTangents<T> params(param_tangents, count, bodies(h), nv(h), true);
                    const auto group
                        = articulus::TangentGroup<T>(static_cast<int>(count))
                              .with_dq(dq.data())
                              .with_dv(dv.data())
                              .with_dtau(dtau.data())
                              .with_external_forces(external_force_tangents
                                      ? external_force_tangents->data()
                                      : nullptr)
                              .with_contact_forces(contact ? contact.forces.tangents : nullptr)
                              .with_parameters(params.get());
                    auto q_next = vector_output<T>(nb::none(), nq(h));
                    auto v_next = vector_output<T>(nb::none(), nv(h));
                    auto dq_next = matrix_output<T>(nb::none(), count, nv(h));
                    auto dv_next = matrix_output<T>(nb::none(), count, nv(h));
                    articulus::step_jvp(h.model, pick_workspace(h, workspace),
                        pick_jvp(h, workspace), q.data(), v.data(), tau.data(), group, dt,
                        wrenches.data, contact ? &contact.forces : nullptr, q_next.data,
                        v_next.data, dq_next.data, dv_next.data);
                    return nb::make_tuple(
                        q_next.object, v_next.object, dq_next.object, dv_next.object);
                },
                "model"_a, "q"_a, "v"_a, "tau"_a, "dq"_a, "dv"_a, "dtau"_a, "dt"_a, nb::kw_only(),
                "external_forces"_a = none, "external_force_tangents"_a = none, "contacts"_a = none,
                "contact_forces"_a = none, "contact_force_tangents"_a = none,
                "param_tangents"_a = none, "workspace"_a = none,
                "Multi-tangent step_jvp for (count, nv) tangent arrays.");
            m.def(
                "step_vjp",
                [=](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& tau, T dt,
                    const In1<T>& v_next, const std::optional<In1<T>>& q_next_bar,
                    const std::optional<In1<T>>& v_next_bar,
                    const std::optional<In2<T>>& external_forces,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In1<T>>& contact_forces, const nb::object& param_grads,
                    W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(tau, nv(h), "tau");
                    require_size(v_next, nv(h), "v_next");
                    require_size(q_next_bar, nv(h), "q_next_bar");
                    require_size(v_next_bar, nv(h), "v_next_bar");
                    require_shape(external_forces, bodies(h), 6, "external_forces");
                    const ExternalForces<T> wrenches(h, external_forces);
                    ContactArguments<T> contact(
                        contacts, contact_forces, std::optional<In1<T>> { }, 1);
                    auto q_bar = vector_output<T>(nb::none(), nv(h));
                    auto v_bar = vector_output<T>(nb::none(), nv(h));
                    auto tau_bar = vector_output<T>(nb::none(), nv(h));
                    nb::object force_bar = nb::none();
                    if (contact) {
                        auto fb = vector_output<T>(
                            nb::none(), static_cast<std::size_t>(contacts->force_dimension()));
                        contact.forces.cotangents = fb.data;
                        force_bar = fb.object;
                    }
                    HostParameterCotangents<T> pgrads(param_grads, 1, bodies(h), nv(h), false);
                    if (pgrads.active()) {
                        articulus::step_vjp(h.model, pick_workspace(h, workspace),
                            pick_vjp(h, workspace), q.data(), v.data(), tau.data(), dt,
                            v_next.data(), q_next_bar ? q_next_bar->data() : nullptr,
                            v_next_bar ? v_next_bar->data() : nullptr, q_bar.data, v_bar.data,
                            tau_bar.data, pgrads.get(), wrenches.data,
                            contact ? &contact.forces : nullptr);
                    } else {
                        articulus::step_vjp(h.model, pick_workspace(h, workspace),
                            pick_vjp(h, workspace), q.data(), v.data(), tau.data(), dt,
                            v_next.data(), q_next_bar ? q_next_bar->data() : nullptr,
                            v_next_bar ? v_next_bar->data() : nullptr, wrenches.data,
                            contact ? &contact.forces : nullptr, q_bar.data, v_bar.data,
                            tau_bar.data);
                    }
                    nb::object out = contact
                        ? nb::make_tuple(q_bar.object, v_bar.object, tau_bar.object, force_bar)
                        : nb::make_tuple(q_bar.object, v_bar.object, tau_bar.object);
                    return pgrads.active() ? append_to_tuple(out, pgrads.result) : out;
                },
                "model"_a, "q"_a, "v"_a, "tau"_a, "dt"_a, "v_next"_a, nb::kw_only(),
                "q_next_bar"_a = none, "v_next_bar"_a = none, "external_forces"_a = none,
                "contacts"_a = none, "contact_forces"_a = none, "param_grads"_a = none,
                "workspace"_a = none,
                "`(q_bar, v_bar, tau_bar[, contact_force_bar][, param_grads])`: cotangents of "
                "step's inputs.");
            m.def(
                "step_derivatives",
                [=](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& tau, T dt,
                    const std::optional<In2<T>>& external_forces,
                    const articulus::ContactSet<T>* contacts,
                    const std::optional<In1<T>>& contact_forces, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(tau, nv(h), "tau");
                    require_shape(external_forces, bodies(h), 6, "external_forces");
                    const ExternalForces<T> wrenches(h, external_forces);
                    ContactArguments<T> contact(
                        contacts, contact_forces, std::optional<In1<T>> { }, 1);
                    const std::size_t n = nv(h);
                    auto dq_dq = matrix_output<T>(nb::none(), n, n);
                    auto dq_dv = matrix_output<T>(nb::none(), n, n);
                    auto dq_dtau = matrix_output<T>(nb::none(), n, n);
                    auto dv_dq = matrix_output<T>(nb::none(), n, n);
                    auto dv_dv = matrix_output<T>(nb::none(), n, n);
                    auto dv_dtau = matrix_output<T>(nb::none(), n, n);
                    auto q_next = vector_output<T>(nb::none(), nq(h));
                    auto v_next = vector_output<T>(nb::none(), n);
                    articulus::step_derivatives(h.model, pick_workspace(h, workspace),
                        pick_derivatives(h, workspace), q.data(), v.data(), tau.data(), dt,
                        wrenches.data, contact ? &contact.forces : nullptr, q_next.data,
                        v_next.data, dq_dq.data, dq_dv.data, dq_dtau.data, dv_dq.data, dv_dv.data,
                        dv_dtau.data);
                    return nb::make_tuple(dq_dq.object, dq_dv.object, dq_dtau.object, dv_dq.object,
                        dv_dv.object, dv_dtau.object, q_next.object, v_next.object);
                },
                "model"_a, "q"_a, "v"_a, "tau"_a, "dt"_a, nb::kw_only(), "external_forces"_a = none,
                "contacts"_a = none, "contact_forces"_a = none, "workspace"_a = none,
                "(dq_next/dq, dq_next/dv, dq_next/dtau, dv_next/dq, dv_next/dv, dv_next/dtau, "
                "q_next, v_next): dense (nv, nv) Jacobians of step.");
            m.def(
                "constrained_step",
                [=](Handle& h, const articulus::ContactSet<T>& contacts, const In1<T>& q,
                    const In1<T>& v, const In1<T>& tau, T dt, const PyConstraintSettings* settings,
                    const std::optional<In1<T>>& references,
                    const std::optional<In1<T>>& lambda_guess,
                    const std::optional<In2<T>>& external_forces,
                    const articulus::ContactSet<T>* applied,
                    const std::optional<In1<T>>& applied_forces, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(tau, nv(h), "tau");
                    require_shape(external_forces, bodies(h), 6, "external_forces");
                    const ExternalForces<T> wrenches(h, external_forces);
                    ContactArguments<T> app(applied, applied_forces, std::optional<In1<T>> { }, 1);
                    auto q_next = vector_output<T>(nb::none(), nq(h));
                    auto v_next = vector_output<T>(nb::none(), nv(h));
                    auto lambda = vector_output<T>(nb::none(), rows_of(contacts));
                    const auto s = with_guess(contacts, settings, lambda_guess, lambda.data,
                        "lambda_guess must have shape (force_dimension,)");
                    const auto result = articulus::constrained_step(h.model,
                        pick_workspace(h, workspace), contacts, q.data(), v.data(), tau.data(), dt,
                        s, q_next.data, v_next.data, lambda.data, refs(contacts, references),
                        app ? &app.forces : nullptr, wrenches.data);
                    return nb::make_tuple(
                        q_next.object, v_next.object, lambda.object, PyConstraintResult(result));
                },
                "model"_a, "contacts"_a, "q"_a, "v"_a, "tau"_a, "dt"_a, nb::kw_only(),
                "settings"_a = none, "references"_a = none, "lambda_guess"_a = none,
                "external_forces"_a = none, "applied"_a = none, "applied_forces"_a = none,
                "workspace"_a = none,
                "(q_next, v_next, lambda, result): one semi-implicit Euler step of "
                "constrained_aba.");
            m.def(
                "constrained_step_jvp",
                [=](Handle& h, const articulus::ContactSet<T>& contacts, const In1<T>& q,
                    const In1<T>& v, const In1<T>& tau, const In1<T>& dq, const In1<T>& dv,
                    const In1<T>& dtau, T dt, const PyConstraintSettings* settings,
                    const std::optional<In1<T>>& references,
                    const std::optional<In1<T>>& lambda_guess,
                    const std::optional<In2<T>>& external_forces,
                    const std::optional<In2<T>>& external_force_tangents,
                    const articulus::ContactSet<T>* applied,
                    const std::optional<In1<T>>& applied_forces,
                    const std::optional<In1<T>>& applied_force_tangents,
                    const nb::object& param_tangents, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(tau, nv(h), "tau");
                    require_size(dq, nv(h), "dq");
                    require_size(dv, nv(h), "dv");
                    require_size(dtau, nv(h), "dtau");
                    require_shape(external_forces, bodies(h), 6, "external_forces");
                    require_shape(external_force_tangents, bodies(h), 6, "external_force_tangents");
                    const ExternalForces<T> wrenches(h, external_forces);
                    const ExternalForces<T> wrench_tangents(h, external_force_tangents);
                    ContactArguments<T> app(applied, applied_forces, applied_force_tangents, 1);
                    auto q_next = vector_output<T>(nb::none(), nq(h));
                    auto v_next = vector_output<T>(nb::none(), nv(h));
                    auto lambda = vector_output<T>(nb::none(), rows_of(contacts));
                    auto dq_next = vector_output<T>(nb::none(), nv(h));
                    auto dv_next = vector_output<T>(nb::none(), nv(h));
                    auto dlambda = vector_output<T>(nb::none(), rows_of(contacts));
                    const auto s = with_guess(contacts, settings, lambda_guess, lambda.data,
                        "lambda_guess must have shape (force_dimension,)");
                    HostParameterTangents<T> params(param_tangents, 1, bodies(h), nv(h), false);
                    const auto result = params.active()
                        ? articulus::constrained_step_jvp(h.model, pick_workspace(h, workspace),
                              pick_jvp(h, workspace), contacts, q.data(), v.data(), tau.data(),
                              dq.data(), dv.data(), dtau.data(), params.get(), dt, s, q_next.data,
                              v_next.data, lambda.data, dq_next.data, dv_next.data, dlambda.data,
                              refs(contacts, references), app ? &app.forces : nullptr,
                              wrenches.data, wrench_tangents.data)
                        : articulus::constrained_step_jvp(h.model, pick_workspace(h, workspace),
                              pick_jvp(h, workspace), contacts, q.data(), v.data(), tau.data(),
                              dq.data(), dv.data(), dtau.data(), dt, s, q_next.data, v_next.data,
                              lambda.data, dq_next.data, dv_next.data, dlambda.data,
                              refs(contacts, references), app ? &app.forces : nullptr,
                              wrenches.data, wrench_tangents.data);
                    return nb::make_tuple(q_next.object, v_next.object, lambda.object,
                        dq_next.object, dv_next.object, dlambda.object, PyConstraintResult(result));
                },
                "model"_a, "contacts"_a, "q"_a, "v"_a, "tau"_a, "dq"_a, "dv"_a, "dtau"_a, "dt"_a,
                nb::kw_only(), "settings"_a = none, "references"_a = none, "lambda_guess"_a = none,
                "external_forces"_a = none, "external_force_tangents"_a = none, "applied"_a = none,
                "applied_forces"_a = none, "applied_force_tangents"_a = none,
                "param_tangents"_a = none, "workspace"_a = none,
                "(q_next, v_next, lambda, dq_next, dv_next, dlambda, result): constrained_step "
                "and its tangent.");
            m.def(
                "constrained_step_jvp",
                [=](Handle& h, const articulus::ContactSet<T>& contacts, const In1<T>& q,
                    const In1<T>& v, const In1<T>& tau, const In2<T>& dq, const In2<T>& dv,
                    const In2<T>& dtau, T dt, const PyConstraintSettings* settings,
                    const std::optional<In1<T>>& references,
                    const std::optional<In1<T>>& lambda_guess,
                    const std::optional<In2<T>>& external_forces,
                    const std::optional<In3<T>>& external_force_tangents,
                    const articulus::ContactSet<T>* applied,
                    const std::optional<In1<T>>& applied_forces,
                    const std::optional<In2<T>>& applied_force_tangents,
                    const nb::object& param_tangents, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(tau, nv(h), "tau");
                    const std::size_t count = dq.shape(0);
                    require(count >= 1, "tangent count must be >= 1");
                    require_shape(dq, count, nv(h), "dq");
                    require_shape(dv, count, nv(h), "dv");
                    require_shape(dtau, count, nv(h), "dtau");
                    require_shape(external_forces, bodies(h), 6, "external_forces");
                    if (external_force_tangents) {
                        require(external_force_tangents->shape(0) == count
                                && external_force_tangents->shape(1) == bodies(h)
                                && external_force_tangents->shape(2) == 6,
                            "external_force_tangents must have shape (count, num_bodies, 6)");
                    }
                    const ExternalForces<T> wrenches(h, external_forces);
                    ContactArguments<T> app(
                        applied, applied_forces, applied_force_tangents, 1, count);
                    HostParameterTangents<T> params(param_tangents, count, bodies(h), nv(h), true);
                    auto q_next = vector_output<T>(nb::none(), nq(h));
                    auto v_next = vector_output<T>(nb::none(), nv(h));
                    auto lambda = vector_output<T>(nb::none(), rows_of(contacts));
                    auto dq_next = matrix_output<T>(nb::none(), count, nv(h));
                    auto dv_next = matrix_output<T>(nb::none(), count, nv(h));
                    auto dlambda = matrix_output<T>(nb::none(), count, rows_of(contacts));
                    const auto s = with_guess(contacts, settings, lambda_guess, lambda.data,
                        "lambda_guess must have shape (force_dimension,)");
                    auto group = articulus::TangentGroup<T>(static_cast<int>(count))
                                     .with_dq(dq.data())
                                     .with_dv(dv.data())
                                     .with_dtau(dtau.data())
                                     .with_external_forces(external_force_tangents
                                             ? external_force_tangents->data()
                                             : nullptr)
                                     .with_contact_forces(app ? app.forces.tangents : nullptr)
                                     .with_parameters(params.get());
                    const auto result = articulus::constrained_step_jvp(h.model,
                        pick_workspace(h, workspace), pick_jvp(h, workspace), contacts, q.data(),
                        v.data(), tau.data(), group, dt, s, q_next.data, v_next.data, lambda.data,
                        dq_next.data, dv_next.data, dlambda.data, refs(contacts, references),
                        app ? &app.forces : nullptr, wrenches.data);
                    return nb::make_tuple(q_next.object, v_next.object, lambda.object,
                        dq_next.object, dv_next.object, dlambda.object, PyConstraintResult(result));
                },
                "model"_a, "contacts"_a, "q"_a, "v"_a, "tau"_a, "dq"_a, "dv"_a, "dtau"_a, "dt"_a,
                nb::kw_only(), "settings"_a = none, "references"_a = none, "lambda_guess"_a = none,
                "external_forces"_a = none, "external_force_tangents"_a = none, "applied"_a = none,
                "applied_forces"_a = none, "applied_force_tangents"_a = none,
                "param_tangents"_a = none, "workspace"_a = none,
                "Multi-tangent constrained_step_jvp for (count, nv) tangent arrays.");
            m.def(
                "constrained_step_vjp",
                [=](Handle& h, const articulus::ContactSet<T>& contacts, const In1<T>& q,
                    const In1<T>& v, const In1<T>& tau, T dt, const In1<T>& v_next,
                    const std::optional<In1<T>>& q_next_bar,
                    const std::optional<In1<T>>& v_next_bar,
                    const std::optional<In1<T>>& lambda_bar, const PyConstraintSettings* settings,
                    const std::optional<In1<T>>& references,
                    const std::optional<In1<T>>& lambda_guess,
                    const std::optional<In2<T>>& external_forces,
                    const articulus::ContactSet<T>* applied,
                    const std::optional<In1<T>>& applied_forces, const nb::object& param_grads,
                    W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(tau, nv(h), "tau");
                    require_size(v_next, nv(h), "v_next");
                    require_size(q_next_bar, nv(h), "q_next_bar");
                    require_size(v_next_bar, nv(h), "v_next_bar");
                    require_size(lambda_bar, rows_of(contacts), "lambda_bar");
                    require_shape(external_forces, bodies(h), 6, "external_forces");
                    const ExternalForces<T> wrenches(h, external_forces);
                    ContactArguments<T> app(applied, applied_forces, std::optional<In1<T>> { }, 1);
                    auto q_bar = vector_output<T>(nb::none(), nv(h));
                    auto v_bar = vector_output<T>(nb::none(), nv(h));
                    auto tau_bar = vector_output<T>(nb::none(), nv(h));
                    auto lambda = vector_output<T>(nb::none(), rows_of(contacts));
                    nb::object app_bar = nb::none();
                    if (app) {
                        auto ab = vector_output<T>(
                            nb::none(), static_cast<std::size_t>(applied->force_dimension()));
                        app.forces.cotangents = ab.data;
                        app_bar = ab.object;
                    }
                    const auto s = with_guess(contacts, settings, lambda_guess, lambda.data,
                        "lambda_guess must have shape (force_dimension,)");
                    HostParameterCotangents<T> pgrads(param_grads, 1, bodies(h), nv(h), false);
                    const auto result = pgrads.active()
                        ? articulus::constrained_step_vjp(h.model, pick_workspace(h, workspace),
                              pick_vjp(h, workspace), contacts, q.data(), v.data(), tau.data(), dt,
                              v_next.data(), q_next_bar ? q_next_bar->data() : nullptr,
                              v_next_bar ? v_next_bar->data() : nullptr,
                              lambda_bar ? lambda_bar->data() : nullptr, s, lambda.data, q_bar.data,
                              v_bar.data, tau_bar.data, pgrads.get(), refs(contacts, references),
                              app ? &app.forces : nullptr, wrenches.data)
                        : articulus::constrained_step_vjp(h.model, pick_workspace(h, workspace),
                              pick_vjp(h, workspace), contacts, q.data(), v.data(), tau.data(), dt,
                              v_next.data(), q_next_bar ? q_next_bar->data() : nullptr,
                              v_next_bar ? v_next_bar->data() : nullptr,
                              lambda_bar ? lambda_bar->data() : nullptr, s, lambda.data, q_bar.data,
                              v_bar.data, tau_bar.data, refs(contacts, references),
                              app ? &app.forces : nullptr, wrenches.data);
                    nb::object out = app ? nb::make_tuple(lambda.object, q_bar.object, v_bar.object,
                                               tau_bar.object, app_bar, PyConstraintResult(result))
                                         : nb::make_tuple(lambda.object, q_bar.object, v_bar.object,
                                               tau_bar.object, PyConstraintResult(result));
                    return pgrads.active() ? append_to_tuple(out, pgrads.result) : out;
                },
                "model"_a, "contacts"_a, "q"_a, "v"_a, "tau"_a, "dt"_a, "v_next"_a, nb::kw_only(),
                "q_next_bar"_a = none, "v_next_bar"_a = none, "lambda_bar"_a = none,
                "settings"_a = none, "references"_a = none, "lambda_guess"_a = none,
                "external_forces"_a = none, "applied"_a = none, "applied_forces"_a = none,
                "param_grads"_a = none, "workspace"_a = none,
                "(lambda, q_bar, v_bar, tau_bar[, applied_force_bar], result[, param_grads]): "
                "cotangents of constrained_step.");
            m.def(
                "constrained_step_derivatives",
                [=](Handle& h, const articulus::ContactSet<T>& contacts, const In1<T>& q,
                    const In1<T>& v, const In1<T>& tau, T dt, const PyConstraintSettings* settings,
                    const std::optional<In1<T>>& references,
                    const std::optional<In2<T>>& external_forces, W* workspace) {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(tau, nv(h), "tau");
                    require_shape(external_forces, bodies(h), 6, "external_forces");
                    const ExternalForces<T> wrenches(h, external_forces);
                    const std::size_t n = nv(h), rows = rows_of(contacts);
                    auto dq_dq = matrix_output<T>(nb::none(), n, n);
                    auto dq_dv = matrix_output<T>(nb::none(), n, n);
                    auto dq_dtau = matrix_output<T>(nb::none(), n, n);
                    auto dv_dq = matrix_output<T>(nb::none(), n, n);
                    auto dv_dv = matrix_output<T>(nb::none(), n, n);
                    auto dv_dtau = matrix_output<T>(nb::none(), n, n);
                    auto dl_dq = matrix_output<T>(nb::none(), rows, n);
                    auto dl_dv = matrix_output<T>(nb::none(), rows, n);
                    auto dl_dtau = matrix_output<T>(nb::none(), rows, n);
                    auto q_next = vector_output<T>(nb::none(), nq(h));
                    auto v_next = vector_output<T>(nb::none(), n);
                    auto lambda = vector_output<T>(nb::none(), rows);
                    const auto result = articulus::constrained_step_derivatives(h.model,
                        pick_workspace(h, workspace), pick_derivatives(h, workspace),
                        pick_jvp(h, workspace), contacts, q.data(), v.data(), tau.data(), dt,
                        constraint_settings<T>(settings), q_next.data, v_next.data, lambda.data,
                        dq_dq.data, dq_dv.data, dq_dtau.data, dv_dq.data, dv_dv.data, dv_dtau.data,
                        dl_dq.data, dl_dv.data, dl_dtau.data, refs(contacts, references),
                        wrenches.data);
                    return nb::make_tuple(dq_dq.object, dq_dv.object, dq_dtau.object, dv_dq.object,
                        dv_dv.object, dv_dtau.object, dl_dq.object, dl_dv.object, dl_dtau.object,
                        q_next.object, v_next.object, lambda.object, PyConstraintResult(result));
                },
                "model"_a, "contacts"_a, "q"_a, "v"_a, "tau"_a, "dt"_a, nb::kw_only(),
                "settings"_a = none, "references"_a = none, "external_forces"_a = none,
                "workspace"_a = none,
                "(dq_next/dq, dq_next/dv, dq_next/dtau, dv_next/dq, dv_next/dv, dv_next/dtau, "
                "dlambda/dq, dlambda/dv, dlambda/dtau, q_next, v_next, lambda, result): dense "
                "Jacobians of constrained_step.");
            // ---- dense RNEA parameter regressors & Jacobians -------------------------------
            m.def(
                "joint_torque_regressor",
                [](Handle& h, const In1<T>& q, const In1<T>& v, const In1<T>& a, bool placements,
                    bool gravity, bool armature, bool damping, bool friction, bool joint_dynamics,
                    const std::optional<In2<T>>& external_forces, W* workspace,
                    const nb::object& out) -> nb::object {
                    require_size(q, nq(h), "q");
                    require_size(v, nv(h), "v");
                    require_size(a, nv(h), "a");
                    require_shape(external_forces, bodies(h), 6, "external_forces");
                    const ExternalForces<T> wrenches(h, external_forces);
                    if (joint_dynamics) {
                        armature = true;
                        damping = true;
                        friction = true;
                    }
                    const bool multi = placements || gravity || armature || damping || friction;
                    if (!multi) {
                        auto Y = matrix_output<T>(out, nv(h), bodies(h) * 10);
                        articulus::ParameterRegressorOutputs<T> outs { };
                        outs.inertial_params = Y.data;
                        articulus::joint_torque_regressor(h.model, pick_workspace(h, workspace),
                            q.data(), v.data(), a.data(), outs, wrenches.data);
                        return Y.object;
                    }
                    require(out.is_none(),
                        "out= is only supported when returning the inertial regressor alone");
                    auto Y = matrix_output<T>(nb::none(), nv(h), bodies(h) * 10);
                    articulus::ParameterRegressorOutputs<T> outs { };
                    outs.inertial_params = Y.data;
                    nb::dict dict;
                    dict["inertial_params"] = Y.object;
                    std::optional<Output<T, Out2C<T>>> p_out, g_out;
                    std::optional<Output<T, Out1<T>>> arm_out, damp_out, fric_out;
                    if (placements) {
                        p_out.emplace(nb::none(), std::vector<std::size_t> { nv(h), bodies(h) * 6 },
                            "placements");
                        outs.placements = p_out->data;
                        dict["placements"] = p_out->object;
                    }
                    if (gravity) {
                        g_out.emplace(nb::none(), std::vector<std::size_t> { nv(h), 3 }, "gravity");
                        outs.gravity = g_out->data;
                        dict["gravity"] = g_out->object;
                    }
                    if (armature) {
                        arm_out.emplace(nb::none(), std::vector<std::size_t> { nv(h) }, "armature");
                        outs.armature = arm_out->data;
                        dict["armature"] = arm_out->object;
                    }
                    if (damping) {
                        damp_out.emplace(nb::none(), std::vector<std::size_t> { nv(h) }, "damping");
                        outs.damping = damp_out->data;
                        dict["damping"] = damp_out->object;
                    }
                    if (friction) {
                        fric_out.emplace(
                            nb::none(), std::vector<std::size_t> { nv(h) }, "friction");
                        outs.friction = fric_out->data;
                        dict["friction"] = fric_out->object;
                    }
                    if (placements) {
                        articulus::joint_torque_regressor(h.model, pick_workspace(h, workspace),
                            pick_derivatives(h, workspace), q.data(), v.data(), a.data(), outs,
                            wrenches.data);
                    } else {
                        articulus::joint_torque_regressor(h.model, pick_workspace(h, workspace),
                            q.data(), v.data(), a.data(), outs, wrenches.data);
                    }
                    return dict;
                },
                "model"_a, "q"_a, "v"_a, "a"_a, nb::kw_only(), "placements"_a = false,
                "gravity"_a = false, "armature"_a = false, "damping"_a = false,
                "friction"_a = false, "joint_dynamics"_a = false, "external_forces"_a = none,
                "workspace"_a = none, "out"_a = none,
                "Dense RNEA inertial torque regressor Y(q, v, a) of shape (nv, 10 * num_bodies). "
                "When any optional Jacobian flag is True, returns a dict containing "
                "'inertial_params' plus each requested Jacobian.");
            m.def(
                "rnea_gravity_jacobian",
                [](Handle& h, const In1<T>& q, W* workspace, const nb::object& out) {
                    require_size(q, nq(h), "q");
                    auto Jg = matrix_output<T>(out, nv(h), 3);
                    articulus::rnea_gravity_jacobian(
                        h.model, pick_workspace(h, workspace), q.data(), Jg.data);
                    return Jg.object;
                },
                "model"_a, "q"_a, nb::kw_only(), "workspace"_a = none, "out"_a = none,
                "Lightweight O(N_b) dense gravity Jacobian d(tau)/d(g) of shape (nv, 3).");
            m.def(
                "rnea_joint_dynamics_jacobian",
                [](Handle& h, const In1<T>& v, const In1<T>& a, bool armature, bool damping,
                    bool friction) {
                    require_size(v, nv(h), "v");
                    require_size(a, nv(h), "a");
                    std::optional<Output<T, Out1<T>>> arm_out, damp_out, fric_out;
                    if (armature) {
                        arm_out.emplace(nb::none(), std::vector<std::size_t> { nv(h) }, "armature");
                    }
                    if (damping) {
                        damp_out.emplace(nb::none(), std::vector<std::size_t> { nv(h) }, "damping");
                    }
                    if (friction) {
                        fric_out.emplace(
                            nb::none(), std::vector<std::size_t> { nv(h) }, "friction");
                    }
                    articulus::rnea_joint_dynamics_jacobian(h.model, v.data(), a.data(),
                        arm_out ? arm_out->data : nullptr, damp_out ? damp_out->data : nullptr,
                        fric_out ? fric_out->data : nullptr);
                    return nb::make_tuple(arm_out ? arm_out->object : nb::none(),
                        damp_out ? damp_out->object : nb::none(),
                        fric_out ? fric_out->object : nb::none());
                },
                "model"_a, "v"_a, "a"_a, nb::kw_only(), "armature"_a = true, "damping"_a = true,
                "friction"_a = true,
                "Standalone O(nv) joint-dynamics Jacobian diagonals: "
                "(d_armature, d_damping, d_friction), each (nv,) or None when disabled.");

            using InAny = nb::ndarray<const T, nb::c_contig, nb::device::cpu>;
            auto check_last10 = [](const InAny& arr, const char* name) {
                if (arr.ndim() < 1 || arr.shape(arr.ndim() - 1) != 10) {
                    throw std::invalid_argument(
                        std::string(name) + " must have trailing dimension 10");
                }
                std::vector<std::size_t> shape(arr.ndim());
                std::size_t count = 1;
                for (std::size_t d = 0; d < arr.ndim(); ++d) {
                    shape[d] = arr.shape(d);
                    if (d + 1 < arr.ndim()) {
                        count *= shape[d];
                    }
                }
                return std::pair<std::vector<std::size_t>, std::size_t>(std::move(shape), count);
            };
            auto make_nd = [](Owned<T>& data, const std::vector<std::size_t>& shape) {
                return nb::cast(
                    nb::ndarray<nb::numpy, T>(data.data(), shape.size(), shape.data(), data.owner));
            };

            m.def(
                "log_cholesky_to_inertial_params",
                [check_last10, make_nd](const InAny& theta) {
                    auto [shape, count] = check_last10(theta, "theta");
                    Owned<T> out(count * 10);
                    const T* src = theta.data();
                    T* dst = out.data();
                    for (std::size_t i = 0; i < count; ++i) {
                        articulus::log_cholesky_to_inertial_params(src + i * 10, dst + i * 10);
                    }
                    return make_nd(out, shape);
                },
                "theta"_a,
                "Map unconstrained Log-Cholesky parameters (..., 10) onto physically consistent "
                "standard barycentric inertial parameters pi (..., 10) = "
                "[m, hx, hy, hz, Ixx, Ixy, Iyy, Ixz, Iyz, Izz].");
            m.def(
                "inertial_params_to_log_cholesky",
                [check_last10, make_nd](const InAny& pi) {
                    auto [shape, count] = check_last10(pi, "pi");
                    Owned<T> out(count * 10);
                    const T* src = pi.data();
                    T* dst = out.data();
                    for (std::size_t i = 0; i < count; ++i) {
                        if (!articulus::inertial_params_to_log_cholesky(
                                src + i * 10, dst + i * 10)) {
                            throw std::invalid_argument(
                                "inertial_params_to_log_cholesky: 4x4 pseudo-inertia is not "
                                "strictly positive definite at entry "
                                + std::to_string(i));
                        }
                    }
                    return make_nd(out, shape);
                },
                "pi"_a,
                "Inverse map from standard barycentric inertial parameters pi (..., 10) to "
                "unconstrained Log-Cholesky parameters theta (..., 10). Raises ValueError if any "
                "4x4 pseudo-inertia is not strictly positive definite.");
            m.def(
                "log_cholesky_to_inertial_params_jvp",
                [check_last10, make_nd](const InAny& theta, const InAny& d_theta) {
                    auto [shape, count] = check_last10(theta, "theta");
                    auto [dshape, dcount] = check_last10(d_theta, "d_theta");
                    if (shape != dshape || count != dcount) {
                        throw std::invalid_argument(
                            "log_cholesky_to_inertial_params_jvp: theta and d_theta shapes must "
                            "match");
                    }
                    Owned<T> pi_out(count * 10);
                    Owned<T> dpi_out(count * 10);
                    const T* t_src = theta.data();
                    const T* dt_src = d_theta.data();
                    for (std::size_t i = 0; i < count; ++i) {
                        articulus::log_cholesky_to_inertial_params_jvp(t_src + i * 10,
                            dt_src + i * 10, pi_out.data() + i * 10, dpi_out.data() + i * 10);
                    }
                    return nb::make_tuple(make_nd(pi_out, shape), make_nd(dpi_out, shape));
                },
                "theta"_a, "d_theta"_a,
                "Forward-mode JVP of log_cholesky_to_inertial_params: returns (pi, d_pi).");
            m.def(
                "log_cholesky_to_inertial_params_vjp",
                [check_last10, make_nd](const InAny& theta, const InAny& pi_bar) {
                    auto [shape, count] = check_last10(theta, "theta");
                    auto [bshape, bcount] = check_last10(pi_bar, "pi_bar");
                    if (shape != bshape || count != bcount) {
                        throw std::invalid_argument(
                            "log_cholesky_to_inertial_params_vjp: theta and pi_bar shapes must "
                            "match");
                    }
                    Owned<T> tb_out(count * 10);
                    const T* t_src = theta.data();
                    const T* pb_src = pi_bar.data();
                    for (std::size_t i = 0; i < count; ++i) {
                        articulus::log_cholesky_to_inertial_params_vjp(
                            t_src + i * 10, pb_src + i * 10, tb_out.data() + i * 10);
                    }
                    return make_nd(tb_out, shape);
                },
                "theta"_a, "pi_bar"_a,
                "Reverse-mode VJP of log_cholesky_to_inertial_params: returns theta_bar.");
            m.def(
                "inertial_params_from_inertia",
                [](const articulus::SpatialInertia<T>& inertia) {
                    Owned<T> out(10);
                    articulus::inertial_parameters_from_spatial(inertia, out.data());
                    return make_vector(out, 10);
                },
                "inertia"_a,
                "Convert a SpatialInertia to its 10-element standard barycentric vector pi.");
            m.def(
                "inertia_from_inertial_params",
                [](const In1<T>& pi) {
                    require_size(pi, 10, "pi");
                    return articulus::spatial_from_inertial_parameters(pi.data());
                },
                "pi"_a, "Convert a 10-element standard barycentric vector pi to a SpatialInertia.");
        }

    } // namespace

    void bind_scalar(nb::module_& m)
    {
        bind_precision<double>(m);
        bind_precision<float>(m);
    }

} // namespace articulus_py
