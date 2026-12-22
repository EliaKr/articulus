#include <articulus/algorithm/frame_kinematics.hpp>
#include <articulus/algorithm/frame_kinematics_derivatives.hpp>
#include <articulus/algorithm/frame_kinematics_jvp.hpp>
#include <articulus/algorithm/frame_kinematics_vjp.hpp>
#include <articulus/articulus.hpp>
#include <articulus/manifold/se3.hpp>

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "../support/models.hpp"
#include "../support/simd_mimic_model.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::frame_kinematics
{

    template <class T> constexpr T tight_tol()
    {
        return std::is_same_v<T, float> ? T(5e-4) : T(1e-9);
    }

    template <class T> constexpr T fd_tol() { return std::is_same_v<T, float> ? T(5e-2) : T(2e-6); }

    template <class T> constexpr T fd_step()
    {
        return std::is_same_v<T, float> ? T(2e-3) : T(1e-6);
    }

    template <class T> T scaled_tol(T expected, T base = tight_tol<T>())
    {
        return std::is_same_v<T, float> ? base * std::max(T(1), std::abs(expected)) : base;
    }

    template <class T> articulus::Model<T> with_frames(articulus::Model<T> model)
    {
        const int last = model.num_bodies() - 1;
        model.add_frame("near_tip", last,
            { articulus::SO3<T>::exp({ T(0.3), T(-0.2), T(0.5) }), { T(0.1), T(0.05), T(-0.2) } });
        model.add_frame("middle", last / 2,
            { articulus::SO3<T>::exp({ T(-0.4), T(0.1), T(0.2) }), { T(-0.15), T(0.02), T(0.3) } });
        return model;
    }

    template <class T> struct Point
    {
        std::vector<T> q, v, a;
    };

    template <class T> Point<T> make_point(const articulus::Model<T>& model, unsigned seed)
    {
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<double> uniform(-0.7, 0.7);
        Point<T> point { std::vector<T>(static_cast<std::size_t>(model.nq())),
            std::vector<T>(static_cast<std::size_t>(model.nv())),
            std::vector<T>(static_cast<std::size_t>(model.nv())) };
        articulus::random_configuration(model, rng, point.q.data());
        for (T& value : point.v) {
            value = static_cast<T>(uniform(rng));
        }
        for (T& value : point.a) {
            value = static_cast<T>(uniform(rng));
        }
        return point;
    }

    template <class T> std::vector<T> random_vector(std::size_t size, unsigned seed)
    {
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<double> uniform(-1.0, 1.0);
        std::vector<T> values(size);
        for (T& value : values) {
            value = static_cast<T>(uniform(rng));
        }
        return values;
    }

    template <class T> T dot(const std::vector<T>& a, const std::vector<T>& b)
    {
        T sum = T(0);
        for (std::size_t i = 0; i < a.size(); ++i) {
            sum += a[i] * b[i];
        }
        return sum;
    }

    template <class T> articulus::SE3<T> pose_of(const std::vector<T>& poses, int index)
    {
        const T* values = poses.data() + index * 12;
        articulus::Mat3<T> rotation;
        for (int entry = 0; entry < 9; ++entry) {
            rotation.v[entry] = values[entry];
        }
        return { articulus::SO3<T>(rotation), { values[9], values[10], values[11] } };
    }

    // The local twist that takes pose `minus` to pose `plus` over 2 * step.
    template <class T>
    std::vector<T> pose_difference(
        const std::vector<T>& plus, const std::vector<T>& minus, int frame_count, T step)
    {
        std::vector<T> result;
        for (int index = 0; index < frame_count; ++index) {
            const auto twist = (pose_of(minus, index).inverse() * pose_of(plus, index)).log();
            for (const T value : { twist.angular.x, twist.angular.y, twist.angular.z,
                     twist.linear.x, twist.linear.y, twist.linear.z }) {
                result.push_back(value / (T(2) * step));
            }
        }
        return result;
    }

    template <class T> void test_against_differences(const articulus::Model<T>& original)
    {
        const T tol = tight_tol<T>();
        const T fd_tolerance = fd_tol<T>();
        const T step = fd_step<T>();
        const articulus::Model<T> model = with_frames(original);
        const int nv = model.nv();
        const std::size_t n = static_cast<std::size_t>(nv);
        const std::vector<int> frames { model.num_frames() - 2, model.num_frames() - 1 };
        const int count = static_cast<int>(frames.size());
        const std::size_t motions = frames.size() * 6;
        articulus::Workspace<T> workspace(model);
        articulus::JvpWorkspace<T> jvp(model);
        articulus::VjpWorkspace<T> vjp(model);
        const Point<T> point = make_point(model, 7);
        const std::vector<T> dq = random_vector<T>(n, 1), dv = random_vector<T>(n, 2),
                             da = random_vector<T>(n, 3);

        // Primal results agree with the existing kinematics.
        std::vector<T> pose(frames.size() * 12), velocity(motions), acceleration(motions);
        articulus::frame_kinematics(model, workspace, point.q.data(), point.v.data(),
            point.a.data(), frames.data(), count, pose.data(), velocity.data(),
            acceleration.data());
        articulus::forward_frame_kinematics(model, workspace, point.q.data());
        for (int index = 0; index < count; ++index) {
            const auto expected = workspace.frame_pose[static_cast<std::size_t>(frames[index])];
            const auto actual = pose_of(pose, index);
            for (int entry = 0; entry < 9; ++entry) {
                expect_near(actual.rotation.matrix().v[entry], expected.rotation.matrix().v[entry],
                    tol, "pose rotation");
            }
            expect_near(actual.translation.x, expected.translation.x,
                scaled_tol(expected.translation.x), "translation");
            expect_near(actual.translation.y, expected.translation.y,
                scaled_tol(expected.translation.y), "translation");
            expect_near(actual.translation.z, expected.translation.z,
                scaled_tol(expected.translation.z), "translation");
        }

        // JVPs against central differences along (dq, dv, da).
        std::vector<T> pose_tangent(motions), velocity_tangent(motions),
            acceleration_tangent(motions);
        articulus::frame_kinematics_jvp(model, workspace, jvp, point.q.data(), point.v.data(),
            point.a.data(), dq.data(), dv.data(), da.data(), frames.data(), count,
            pose_tangent.data(), velocity_tangent.data(), acceleration_tangent.data());

        const auto evaluate = [&](T h, std::vector<T>& out_pose, std::vector<T>& out_velocity,
                                  std::vector<T>& out_acceleration) {
            std::vector<T> direction(n), q(point.q.size()), v(n), a(n);
            for (std::size_t i = 0; i < n; ++i) {
                direction[i] = h * dq[i];
                v[i] = point.v[i] + h * dv[i];
                a[i] = point.a[i] + h * da[i];
            }
            articulus::integrate(model, point.q.data(), direction.data(), T(1), q.data());
            articulus::frame_kinematics(model, workspace, q.data(), v.data(), a.data(),
                frames.data(), count, out_pose.data(), out_velocity.data(),
                out_acceleration.data());
        };
        std::vector<T> pose_plus(pose.size()), pose_minus(pose.size()), velocity_plus(motions),
            velocity_minus(motions), acceleration_plus(motions), acceleration_minus(motions);
        evaluate(step, pose_plus, velocity_plus, acceleration_plus);
        evaluate(-step, pose_minus, velocity_minus, acceleration_minus);
        const std::vector<T> pose_fd = pose_difference(pose_plus, pose_minus, count, step);
        for (std::size_t i = 0; i < motions; ++i) {
            expect_near(
                pose_tangent[i], pose_fd[i], scaled_tol(pose_fd[i], fd_tolerance), "pose JVP");
            const T vel_fd = (velocity_plus[i] - velocity_minus[i]) / (T(2) * step);
            expect_near(
                velocity_tangent[i], vel_fd, scaled_tol(vel_fd, fd_tolerance), "velocity JVP");
            const T acc_fd = (acceleration_plus[i] - acceleration_minus[i]) / (T(2) * step);
            expect_near(acceleration_tangent[i], acc_fd, scaled_tol(acc_fd, fd_tolerance),
                "acceleration JVP");
        }

        // Fused primal+tangent JVP across all reference frames matches frame_kinematics and
        // central differences.
        for (const auto reference : { articulus::ReferenceFrame::Local,
                 articulus::ReferenceFrame::LocalWorldAligned, articulus::ReferenceFrame::World }) {
            std::vector<T> fused_pose(pose.size()), fused_vel(motions), fused_acc(motions),
                fused_dpose(motions), fused_dvel(motions), fused_dacc(motions),
                ref_pose(pose.size()), ref_vel(motions), ref_acc(motions);
            articulus::frame_kinematics(model, workspace, point.q.data(), point.v.data(),
                point.a.data(), frames.data(), count, ref_pose.data(), ref_vel.data(),
                ref_acc.data(), reference);
            articulus::frame_kinematics_jvp(model, workspace, jvp, point.q.data(), point.v.data(),
                point.a.data(), dq.data(), dv.data(), da.data(), frames.data(), count,
                fused_dpose.data(), fused_dvel.data(), fused_dacc.data(), fused_pose.data(),
                fused_vel.data(), fused_acc.data(), reference);
            for (std::size_t i = 0; i < pose.size(); ++i) {
                expect_near(fused_pose[i], ref_pose[i], scaled_tol(ref_pose[i]), "fused pose");
            }
            for (std::size_t i = 0; i < motions; ++i) {
                expect_near(fused_vel[i], ref_vel[i], scaled_tol(ref_vel[i]), "fused velocity");
                expect_near(fused_acc[i], ref_acc[i], scaled_tol(ref_acc[i]), "fused acceleration");
                expect_near(fused_dpose[i], pose_tangent[i], scaled_tol(pose_tangent[i]),
                    "fused pose tangent");
            }
            const auto eval_ref = [&](T h, std::vector<T>& out_v, std::vector<T>& out_a) {
                std::vector<T> direction(n), q(point.q.size()), v(n), a(n);
                for (std::size_t i = 0; i < n; ++i) {
                    direction[i] = h * dq[i];
                    v[i] = point.v[i] + h * dv[i];
                    a[i] = point.a[i] + h * da[i];
                }
                articulus::integrate(model, point.q.data(), direction.data(), T(1), q.data());
                articulus::frame_kinematics(model, workspace, q.data(), v.data(), a.data(),
                    frames.data(), count, static_cast<T*>(nullptr), out_v.data(), out_a.data(),
                    reference);
            };
            std::vector<T> vp(motions), vm(motions), ap(motions), am(motions);
            eval_ref(step, vp, ap);
            eval_ref(-step, vm, am);
            for (std::size_t i = 0; i < motions; ++i) {
                const T vel_fd = (vp[i] - vm[i]) / (T(2) * step);
                const T acc_fd = (ap[i] - am[i]) / (T(2) * step);
                expect_near(fused_dvel[i], vel_fd, scaled_tol(vel_fd, fd_tolerance),
                    "fused expressed velocity JVP");
                expect_near(fused_dacc[i], acc_fd, scaled_tol(acc_fd, fd_tolerance),
                    "fused expressed acceleration JVP");
            }
            const std::vector<T> ref_pose_bar = random_vector<T>(motions, 4),
                                 ref_vel_bar = random_vector<T>(motions, 5),
                                 ref_acc_bar = random_vector<T>(motions, 6);
            std::vector<T> ref_qb(n), ref_vb(n), ref_ab(n);
            articulus::frame_kinematics_vjp(model, workspace, vjp, point.q.data(), point.v.data(),
                point.a.data(), frames.data(), count, ref_pose_bar.data(), ref_vel_bar.data(),
                ref_acc_bar.data(), ref_qb.data(), ref_vb.data(), ref_ab.data(), reference);
            const T adj = dot(ref_pose_bar, fused_dpose) + dot(ref_vel_bar, fused_dvel)
                + dot(ref_acc_bar, fused_dacc);
            expect_near(dot(ref_qb, dq) + dot(ref_vb, dv) + dot(ref_ab, da), adj, scaled_tol(adj),
                "expressed frame_kinematics VJP is the adjoint of JVP");
            std::vector<T> ref_vq(n), ref_vv(n);
            articulus::frame_kinematics_vjp(model, workspace, vjp, point.q.data(), point.v.data(),
                static_cast<const T*>(nullptr), frames.data(), count,
                static_cast<const T*>(nullptr), ref_vel_bar.data(), static_cast<const T*>(nullptr),
                ref_vq.data(), ref_vv.data(), static_cast<T*>(nullptr), reference);
            const T vadj = dot(ref_vel_bar, fused_dvel);
            expect_near(dot(ref_vq, dq) + dot(ref_vv, dv), vadj, scaled_tol(vadj),
                "expressed velocity VJP alone");
        }

        // A JVP of the pose is the velocity at v = dq.
        std::vector<T> twist(motions);
        articulus::frame_kinematics(model, workspace, point.q.data(), dq.data(),
            static_cast<const T*>(nullptr), frames.data(), count, static_cast<T*>(nullptr),
            twist.data(), static_cast<T*>(nullptr));
        for (std::size_t i = 0; i < motions; ++i) {
            expect_near(
                pose_tangent[i], twist[i], scaled_tol(twist[i]), "pose JVP is the velocity at dq");
        }

        // VJPs are the adjoints of the JVPs, one output at a time and all together.
        const std::vector<T> pose_bar = random_vector<T>(motions, 4),
                             velocity_bar = random_vector<T>(motions, 5),
                             acceleration_bar = random_vector<T>(motions, 6);
        std::vector<T> q_bar(n), v_bar(n), a_bar(n);
        articulus::frame_kinematics_vjp(model, workspace, vjp, point.q.data(), point.v.data(),
            point.a.data(), frames.data(), count, pose_bar.data(), velocity_bar.data(),
            acceleration_bar.data(), q_bar.data(), v_bar.data(), a_bar.data());
        {
            const T adj = dot(pose_bar, pose_tangent) + dot(velocity_bar, velocity_tangent)
                + dot(acceleration_bar, acceleration_tangent);
            expect_near(dot(q_bar, dq) + dot(v_bar, dv) + dot(a_bar, da), adj, scaled_tol(adj),
                "all cotangents are the adjoint of the JVP");
        }

        std::vector<T> only_q(n);
        articulus::frame_kinematics_vjp(model, workspace, vjp, point.q.data(),
            static_cast<const T*>(nullptr), static_cast<const T*>(nullptr), frames.data(), count,
            pose_bar.data(), static_cast<const T*>(nullptr), static_cast<const T*>(nullptr),
            only_q.data(), static_cast<T*>(nullptr), static_cast<T*>(nullptr));
        {
            const T adj = dot(pose_bar, pose_tangent);
            expect_near(dot(only_q, dq), adj, scaled_tol(adj), "pose VJP alone");
        }

        std::vector<T> velocity_q(n), velocity_v(n);
        articulus::frame_kinematics_vjp(model, workspace, vjp, point.q.data(), point.v.data(),
            static_cast<const T*>(nullptr), frames.data(), count, static_cast<const T*>(nullptr),
            velocity_bar.data(), static_cast<const T*>(nullptr), velocity_q.data(),
            velocity_v.data(), static_cast<T*>(nullptr));
        {
            const T adj = dot(velocity_bar, velocity_tangent);
            expect_near(dot(velocity_q, dq) + dot(velocity_v, dv), adj, scaled_tol(adj),
                "velocity VJP alone");
        }
    }

    // The tangent of J against differences, and the VJP as its adjoint, with the primal matching
    // the existing frame_jacobian.
    template <class T> void test_frame_jacobian(const articulus::Model<T>& original)
    {
        const T fd_tolerance = fd_tol<T>();
        const T step = fd_step<T>();
        const articulus::Model<T> model = with_frames(original);
        const std::size_t n = static_cast<std::size_t>(model.nv());
        articulus::Workspace<T> workspace(model);
        const Point<T> point = make_point(model, 13);
        const std::vector<T> dq = random_vector<T>(n, 1);
        for (const int frame : { model.num_frames() - 1, model.num_frames() - 2 }) {
            for (const auto reference :
                { articulus::ReferenceFrame::Local, articulus::ReferenceFrame::LocalWorldAligned,
                    articulus::ReferenceFrame::World }) {
                std::vector<T> J(n * 6), dJ(n * 6), expected(n * 6);
                articulus::frame_jacobian_jvp(model, workspace, point.q.data(), dq.data(), frame,
                    J.data(), dJ.data(), reference);
                articulus::frame_jacobian(
                    model, workspace, point.q.data(), frame, expected.data(), reference);
                for (std::size_t column = 0; column < n; ++column) {
                    for (std::size_t row = 0; row < 6; ++row) {
                        const T exp = expected[column * 6 + row];
                        expect_near(J[column * 6 + row], exp, scaled_tol(exp),
                            "the columns match frame_jacobian");
                    }
                }
                std::vector<T> direction(n), q(point.q.size()), plus(n * 6), minus(n * 6);
                for (std::size_t i = 0; i < n; ++i) {
                    direction[i] = step * dq[i];
                }
                articulus::integrate(model, point.q.data(), direction.data(), T(1), q.data());
                articulus::frame_jacobian_jvp(model, workspace, q.data(),
                    static_cast<const T*>(nullptr), frame, plus.data(), static_cast<T*>(nullptr),
                    reference);
                for (std::size_t i = 0; i < n; ++i) {
                    direction[i] = -step * dq[i];
                }
                articulus::integrate(model, point.q.data(), direction.data(), T(1), q.data());
                articulus::frame_jacobian_jvp(model, workspace, q.data(),
                    static_cast<const T*>(nullptr), frame, minus.data(), static_cast<T*>(nullptr),
                    reference);
                for (std::size_t i = 0; i < n * 6; ++i) {
                    const T fd = (plus[i] - minus[i]) / (T(2) * step);
                    expect_near(dJ[i], fd, scaled_tol(fd, fd_tolerance), "J tangent");
                }
                const std::vector<T> bar = random_vector<T>(n * 6, 2);
                std::vector<T> q_bar(n);
                articulus::frame_jacobian_vjp(
                    model, workspace, point.q.data(), frame, bar.data(), q_bar.data(), reference);
                const T adj = dot(bar, dJ);
                expect_near(dot(q_bar, dq), adj, scaled_tol(adj), "J VJP is the adjoint");
            }
        }
    }

    // The primal against body_jacobian, the tangent against differences and against the time
    // derivative at v = dq, and the VJP as its adjoint.
    template <class T> void test_body_jacobian(const articulus::Model<T>& model)
    {
        const T fd_tolerance = fd_tol<T>();
        const T step = fd_step<T>();
        const std::size_t n = static_cast<std::size_t>(model.nv());
        articulus::Workspace<T> workspace(model);
        const Point<T> point = make_point(model, 19);
        const std::vector<T> dq = random_vector<T>(n, 1);
        for (const int body : { model.num_bodies() - 1, model.num_bodies() / 2, 0 }) {
            for (const auto reference :
                { articulus::ReferenceFrame::Local, articulus::ReferenceFrame::LocalWorldAligned,
                    articulus::ReferenceFrame::World }) {
                std::vector<T> J(n * 6), dJ(n * 6), expected(n * 6), rate(n * 6);
                articulus::body_jacobian_jvp(model, workspace, point.q.data(), dq.data(), body,
                    J.data(), dJ.data(), reference);
                articulus::body_jacobian(
                    model, workspace, point.q.data(), body, expected.data(), reference);
                articulus::body_jacobian_time_derivative(
                    model, workspace, point.q.data(), dq.data(), body, rate.data(), reference);
                std::vector<T> direction(n), q(point.q.size()), plus(n * 6), minus(n * 6);
                for (std::size_t i = 0; i < n; ++i) {
                    direction[i] = step * dq[i];
                }
                articulus::integrate(model, point.q.data(), direction.data(), T(1), q.data());
                articulus::body_jacobian_jvp(model, workspace, q.data(),
                    static_cast<const T*>(nullptr), body, plus.data(), static_cast<T*>(nullptr),
                    reference);
                for (std::size_t i = 0; i < n; ++i) {
                    direction[i] = -step * dq[i];
                }
                articulus::integrate(model, point.q.data(), direction.data(), T(1), q.data());
                articulus::body_jacobian_jvp(model, workspace, q.data(),
                    static_cast<const T*>(nullptr), body, minus.data(), static_cast<T*>(nullptr),
                    reference);
                for (std::size_t i = 0; i < n * 6; ++i) {
                    expect_near(J[i], expected[i], scaled_tol(expected[i]),
                        "the columns match body_jacobian");
                    expect_near(
                        dJ[i], rate[i], scaled_tol(rate[i]), "J tangent is the rate at v = dq");
                    const T fd = (plus[i] - minus[i]) / (T(2) * step);
                    expect_near(dJ[i], fd, scaled_tol(fd, fd_tolerance), "J tangent");
                }
                const std::vector<T> bar = random_vector<T>(n * 6, 2);
                std::vector<T> q_bar(n);
                articulus::body_jacobian_vjp(
                    model, workspace, point.q.data(), body, bar.data(), q_bar.data(), reference);
                const T adj = dot(bar, dJ);
                expect_near(dot(q_bar, dq), adj, scaled_tol(adj), "J VJP is the adjoint");
            }
        }
    }

    template <class T> void test_multi_body_jacobian(const articulus::Model<T>& model)
    {
        const T tol = tight_tol<T>();
        const std::size_t n = static_cast<std::size_t>(model.nv());
        articulus::Workspace<T> workspace(model);
        const Point<T> point = make_point(model, 23);
        const std::vector<T> dq = random_vector<T>(n, 3);
        const std::vector<int> bodies { model.num_bodies() - 1, model.num_bodies() / 2, 0 };
        const std::size_t count = bodies.size();
        const std::size_t stride = n * 6;
        for (const auto reference : { articulus::ReferenceFrame::Local,
                 articulus::ReferenceFrame::LocalWorldAligned, articulus::ReferenceFrame::World }) {
            std::vector<T> J(count * stride), dJ(count * stride);
            articulus::body_jacobian_jvp(model, workspace, point.q.data(), dq.data(), bodies.data(),
                static_cast<int>(count), J.data(), dJ.data(), reference);
            for (std::size_t b = 0; b < count; ++b) {
                std::vector<T> single_J(stride), single_dJ(stride);
                articulus::body_jacobian_jvp(model, workspace, point.q.data(), dq.data(), bodies[b],
                    single_J.data(), single_dJ.data(), reference);
                for (std::size_t i = 0; i < stride; ++i) {
                    expect_near(J[b * stride + i], single_J[i], scaled_tol(single_J[i]),
                        "multi-body J matches single");
                    expect_near(dJ[b * stride + i], single_dJ[i], scaled_tol(single_dJ[i]),
                        "multi-body dJ matches single");
                }
            }
            const std::vector<T> bar = random_vector<T>(count * stride, 4);
            std::vector<T> q_bar(n);
            articulus::body_jacobian_vjp(model, workspace, point.q.data(), bodies.data(),
                static_cast<int>(count), bar.data(), q_bar.data(), reference);
            const T adj = dot(bar, dJ);
            expect_near(dot(q_bar, dq), adj, scaled_tol(adj), "multi-body J VJP is adjoint");

            // Empty body list.
            std::vector<T> empty_q_bar(n, T(1));
            articulus::body_jacobian_jvp(model, workspace, point.q.data(), dq.data(),
                static_cast<const int*>(nullptr), 0, static_cast<T*>(nullptr),
                static_cast<T*>(nullptr), reference);
            articulus::body_jacobian_vjp(model, workspace, point.q.data(),
                static_cast<const int*>(nullptr), 0, static_cast<const T*>(nullptr),
                empty_q_bar.data(), reference);
            for (std::size_t i = 0; i < n; ++i) {
                expect_near(empty_q_bar[i], T(0), tol, "empty multi-body VJP zeros q_bar");
            }
        }
    }

    void test_invalid_body()
    {
        const articulus::Model<double> model = models::branching_tree<double>();
        articulus::Workspace<double> workspace(model);
        const Point<double> point = make_point(model, 7);
        std::vector<double> J(static_cast<std::size_t>(model.nv()) * 6);
        expect_throws_as<std::out_of_range>(
            [&] {
                articulus::body_jacobian_jvp(model, workspace, point.q.data(),
                    static_cast<const double*>(nullptr), model.num_bodies(), J.data(),
                    static_cast<double*>(nullptr));
            },
            "body out of range");
    }

    void test_invalid_frame()
    {
        const articulus::Model<double> model = with_frames(models::branching_tree<double>());
        articulus::Workspace<double> workspace(model);
        const Point<double> point = make_point(model, 7);
        std::vector<double> pose(12);
        const int bad = model.num_frames();
        expect_throws_as<std::out_of_range>(
            [&] {
                articulus::frame_kinematics(model, workspace, point.q.data(),
                    static_cast<const double*>(nullptr), static_cast<const double*>(nullptr), &bad,
                    1, pose.data(), static_cast<double*>(nullptr), static_cast<double*>(nullptr));
            },
            "frame out of range");
    }

    // frame_acceleration_derivatives matches frame_kinematics_jvp column-by-column across all
    // three reference frames.
    template <class T> void test_frame_acceleration_derivatives(const articulus::Model<T>& original)
    {
        const T rel_tol = std::is_same_v<T, float> ? T(5e-4) : T(1e-10);
        const articulus::Model<T> model = with_frames(original);
        const int nv = model.nv();
        const std::vector<int> frames { model.num_frames() - 1, model.num_frames() - 2 };
        const int fc = static_cast<int>(frames.size());
        const Point<T> pt = make_point(model, 411);
        articulus::Workspace<T> ws(model);
        articulus::JvpWorkspace<T> jws(model);
        const std::size_t mat_size = static_cast<std::size_t>(fc) * nv * 6;

        for (const auto ref : { articulus::ReferenceFrame::Local,
                 articulus::ReferenceFrame::LocalWorldAligned, articulus::ReferenceFrame::World }) {
            std::vector<T> acc(static_cast<std::size_t>(fc) * 6);
            std::vector<T> da_dq(mat_size), da_dv(mat_size), da_da(mat_size);
            articulus::frame_acceleration_derivatives(model, ws, pt.q.data(), pt.v.data(),
                pt.a.data(), frames.data(), fc, da_dq.data(), da_dv.data(), da_da.data(),
                acc.data(), ref);

            std::vector<T> zeros(static_cast<std::size_t>(nv), T(0));
            std::vector<T> e(static_cast<std::size_t>(nv), T(0));
            std::vector<T> jvp_acc(static_cast<std::size_t>(fc) * 6);
            for (int col = 0; col < nv; ++col) {
                std::fill(e.begin(), e.end(), T(0));
                e[static_cast<std::size_t>(col)] = T(1);

                auto check_col = [&](const std::vector<T>& dq, const std::vector<T>& dv,
                                     const std::vector<T>& da, const std::vector<T>& mat,
                                     const char* what) {
                    articulus::frame_kinematics_jvp(model, ws, jws, pt.q.data(), pt.v.data(),
                        pt.a.data(), dq.data(), dv.data(), da.data(), frames.data(), fc,
                        static_cast<T*>(nullptr), static_cast<T*>(nullptr), jvp_acc.data(),
                        static_cast<T*>(nullptr), static_cast<T*>(nullptr),
                        static_cast<T*>(nullptr), ref);
                    for (int f = 0; f < fc; ++f) {
                        for (int k = 0; k < 6; ++k) {
                            const T got = mat[(static_cast<std::size_t>(f) * nv + col) * 6 + k];
                            const T want = jvp_acc[static_cast<std::size_t>(f) * 6 + k];
                            expect_near(got, want, rel_tol * std::max(T(1), std::abs(want)), what);
                        }
                    }
                };
                check_col(e, zeros, zeros, da_dq, "frame_acceleration_derivatives da_dq");
                check_col(zeros, e, zeros, da_dv, "frame_acceleration_derivatives da_dv");
                check_col(zeros, zeros, e, da_da, "frame_acceleration_derivatives da_da");
            }
        }
    }

    template <class T> void append_cases(TestCases& result, const std::string& suffix)
    {
        result.push_back({ "against_differences" + suffix,
            [] { test_against_differences(models::branching_tree<T>()); } });
        result.push_back({ "against_differences_mimic" + suffix,
            [] { test_against_differences(simd_mimic::make_model<T>()); } });
        result.push_back({ "against_differences_mimic_floating" + suffix,
            [] { test_against_differences(simd_mimic::make_model<T>(true)); } });
        result.push_back({ "frame_acceleration_derivatives" + suffix,
            [] { test_frame_acceleration_derivatives(models::branching_tree<T>()); } });
        result.push_back({ "frame_acceleration_derivatives_mimic_floating" + suffix,
            [] { test_frame_acceleration_derivatives(simd_mimic::make_model<T>(true)); } });
        result.push_back({ "frame_jacobian" + suffix,
            [] { test_frame_jacobian(models::branching_tree<T>()); } });
        result.push_back({ "frame_jacobian_mimic" + suffix,
            [] { test_frame_jacobian(simd_mimic::make_model<T>()); } });
        result.push_back({ "frame_jacobian_mimic_floating" + suffix,
            [] { test_frame_jacobian(simd_mimic::make_model<T>(true)); } });
        result.push_back(
            { "body_jacobian" + suffix, [] { test_body_jacobian(models::branching_tree<T>()); } });
        result.push_back({ "body_jacobian_mimic" + suffix,
            [] { test_body_jacobian(simd_mimic::make_model<T>()); } });
        result.push_back({ "body_jacobian_mimic_floating" + suffix,
            [] { test_body_jacobian(simd_mimic::make_model<T>(true)); } });
        result.push_back({ "multi_body_jacobian" + suffix,
            [] { test_multi_body_jacobian(models::branching_tree<T>()); } });
        result.push_back({ "multi_body_jacobian_mimic" + suffix,
            [] { test_multi_body_jacobian(simd_mimic::make_model<T>()); } });
        result.push_back({ "multi_body_jacobian_mimic_floating" + suffix,
            [] { test_multi_body_jacobian(simd_mimic::make_model<T>(true)); } });
    }

    TestCases cases()
    {
        TestCases result;
        append_cases<double>(result, "");
        append_cases<float>(result, "<float>");
        result.push_back({ "invalid_frame", test_invalid_frame });
        result.push_back({ "invalid_body", test_invalid_body });
        return result;
    }

} // namespace articulus_test::frame_kinematics
