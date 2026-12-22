#include <articulus/algorithm/frame_kinematics.hpp>
#include <articulus/algorithm/frame_kinematics_derivatives.hpp>
#include <articulus/algorithm/frame_kinematics_jvp.hpp>
#include <articulus/algorithm/frame_kinematics_vjp.hpp>
#include <articulus/articulus.hpp>
#include <articulus/manifold/se3.hpp>

#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

#include "../support/models.hpp"
#include "../support/simd_mimic_model.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::frame_kinematics
{

    constexpr double tolerance = 1e-9;
    constexpr double fd_tolerance = 2e-6;
    constexpr double step = 1e-6;

    articulus::Model<double> with_frames(articulus::Model<double> model)
    {
        const int last = model.num_bodies() - 1;
        model.add_frame("near_tip", last,
            { articulus::SO3<double>::exp({ 0.3, -0.2, 0.5 }), { 0.1, 0.05, -0.2 } });
        model.add_frame("middle", last / 2,
            { articulus::SO3<double>::exp({ -0.4, 0.1, 0.2 }), { -0.15, 0.02, 0.3 } });
        return model;
    }

    struct Point
    {
        std::vector<double> q, v, a;
    };

    Point make_point(const articulus::Model<double>& model, unsigned seed)
    {
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<double> uniform(-0.7, 0.7);
        Point point { std::vector<double>(static_cast<std::size_t>(model.nq())),
            std::vector<double>(static_cast<std::size_t>(model.nv())),
            std::vector<double>(static_cast<std::size_t>(model.nv())) };
        articulus::random_configuration(model, rng, point.q.data());
        for (double& value : point.v) {
            value = uniform(rng);
        }
        for (double& value : point.a) {
            value = uniform(rng);
        }
        return point;
    }

    std::vector<double> random_vector(std::size_t size, unsigned seed)
    {
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<double> uniform(-1.0, 1.0);
        std::vector<double> values(size);
        for (double& value : values) {
            value = uniform(rng);
        }
        return values;
    }

    double dot(const std::vector<double>& a, const std::vector<double>& b)
    {
        double sum = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            sum += a[i] * b[i];
        }
        return sum;
    }

    articulus::SE3<double> pose_of(const std::vector<double>& poses, int index)
    {
        const double* values = poses.data() + index * 12;
        articulus::Mat3<double> rotation;
        for (int entry = 0; entry < 9; ++entry) {
            rotation.v[entry] = values[entry];
        }
        return { articulus::SO3<double>(rotation), { values[9], values[10], values[11] } };
    }

    // The local twist that takes pose `minus` to pose `plus` over 2 * step.
    std::vector<double> pose_difference(
        const std::vector<double>& plus, const std::vector<double>& minus, int frame_count)
    {
        std::vector<double> result;
        for (int index = 0; index < frame_count; ++index) {
            const auto twist = (pose_of(minus, index).inverse() * pose_of(plus, index)).log();
            for (const double value : { twist.angular.x, twist.angular.y, twist.angular.z,
                     twist.linear.x, twist.linear.y, twist.linear.z }) {
                result.push_back(value / (2 * step));
            }
        }
        return result;
    }

    void test_against_differences(const articulus::Model<double>& original)
    {
        const articulus::Model<double> model = with_frames(original);
        const int nv = model.nv();
        const std::size_t n = static_cast<std::size_t>(nv);
        const std::vector<int> frames { model.num_frames() - 2, model.num_frames() - 1 };
        const int count = static_cast<int>(frames.size());
        const std::size_t motions = frames.size() * 6;
        articulus::Workspace<double> workspace(model);
        articulus::JvpWorkspace<double> jvp(model);
        articulus::VjpWorkspace<double> vjp(model);
        const Point point = make_point(model, 7);
        const std::vector<double> dq = random_vector(n, 1), dv = random_vector(n, 2),
                                  da = random_vector(n, 3);

        // Primal results agree with the existing kinematics.
        std::vector<double> pose(frames.size() * 12), velocity(motions), acceleration(motions);
        articulus::frame_kinematics(model, workspace, point.q.data(), point.v.data(),
            point.a.data(), frames.data(), count, pose.data(), velocity.data(),
            acceleration.data());
        articulus::forward_frame_kinematics(model, workspace, point.q.data());
        for (int index = 0; index < count; ++index) {
            const auto expected = workspace.frame_pose[static_cast<std::size_t>(frames[index])];
            const auto actual = pose_of(pose, index);
            for (int entry = 0; entry < 9; ++entry) {
                expect_near(actual.rotation.matrix().v[entry], expected.rotation.matrix().v[entry],
                    tolerance, "pose rotation");
            }
            expect_near(actual.translation.x, expected.translation.x, tolerance, "translation");
            expect_near(actual.translation.y, expected.translation.y, tolerance, "translation");
            expect_near(actual.translation.z, expected.translation.z, tolerance, "translation");
        }

        // JVPs against central differences along (dq, dv, da).
        std::vector<double> pose_tangent(motions), velocity_tangent(motions),
            acceleration_tangent(motions);
        articulus::frame_kinematics_jvp(model, workspace, jvp, point.q.data(), point.v.data(),
            point.a.data(), dq.data(), dv.data(), da.data(), frames.data(), count,
            pose_tangent.data(), velocity_tangent.data(), acceleration_tangent.data());

        const auto evaluate
            = [&](double h, std::vector<double>& out_pose, std::vector<double>& out_velocity,
                  std::vector<double>& out_acceleration) {
                  std::vector<double> direction(n), q(point.q.size()), v(n), a(n);
                  for (std::size_t i = 0; i < n; ++i) {
                      direction[i] = h * dq[i];
                      v[i] = point.v[i] + h * dv[i];
                      a[i] = point.a[i] + h * da[i];
                  }
                  articulus::integrate(model, point.q.data(), direction.data(), 1.0, q.data());
                  articulus::frame_kinematics(model, workspace, q.data(), v.data(), a.data(),
                      frames.data(), count, out_pose.data(), out_velocity.data(),
                      out_acceleration.data());
              };
        std::vector<double> pose_plus(pose.size()), pose_minus(pose.size()), velocity_plus(motions),
            velocity_minus(motions), acceleration_plus(motions), acceleration_minus(motions);
        evaluate(step, pose_plus, velocity_plus, acceleration_plus);
        evaluate(-step, pose_minus, velocity_minus, acceleration_minus);
        const std::vector<double> pose_fd = pose_difference(pose_plus, pose_minus, count);
        for (std::size_t i = 0; i < motions; ++i) {
            expect_near(pose_tangent[i], pose_fd[i], fd_tolerance, "pose JVP");
            expect_near(velocity_tangent[i], (velocity_plus[i] - velocity_minus[i]) / (2 * step),
                fd_tolerance, "velocity JVP");
            expect_near(acceleration_tangent[i],
                (acceleration_plus[i] - acceleration_minus[i]) / (2 * step), fd_tolerance,
                "acceleration JVP");
        }

        // Fused primal+tangent JVP across all reference frames matches frame_kinematics and
        // central differences.
        for (const auto reference : { articulus::ReferenceFrame::Local,
                 articulus::ReferenceFrame::LocalWorldAligned, articulus::ReferenceFrame::World }) {
            std::vector<double> fused_pose(pose.size()), fused_vel(motions), fused_acc(motions),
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
                expect_near(fused_pose[i], ref_pose[i], tolerance, "fused pose");
            }
            for (std::size_t i = 0; i < motions; ++i) {
                expect_near(fused_vel[i], ref_vel[i], tolerance, "fused velocity");
                expect_near(fused_acc[i], ref_acc[i], tolerance, "fused acceleration");
                expect_near(fused_dpose[i], pose_tangent[i], tolerance, "fused pose tangent");
            }
            const auto eval_ref
                = [&](double h, std::vector<double>& out_v, std::vector<double>& out_a) {
                      std::vector<double> direction(n), q(point.q.size()), v(n), a(n);
                      for (std::size_t i = 0; i < n; ++i) {
                          direction[i] = h * dq[i];
                          v[i] = point.v[i] + h * dv[i];
                          a[i] = point.a[i] + h * da[i];
                      }
                      articulus::integrate(model, point.q.data(), direction.data(), 1.0, q.data());
                      articulus::frame_kinematics(model, workspace, q.data(), v.data(), a.data(),
                          frames.data(), count, static_cast<double*>(nullptr), out_v.data(),
                          out_a.data(), reference);
                  };
            std::vector<double> vp(motions), vm(motions), ap(motions), am(motions);
            eval_ref(step, vp, ap);
            eval_ref(-step, vm, am);
            for (std::size_t i = 0; i < motions; ++i) {
                expect_near(fused_dvel[i], (vp[i] - vm[i]) / (2 * step), fd_tolerance,
                    "fused expressed velocity JVP");
                expect_near(fused_dacc[i], (ap[i] - am[i]) / (2 * step), fd_tolerance,
                    "fused expressed acceleration JVP");
            }
            const std::vector<double> ref_pose_bar = random_vector(motions, 4),
                                      ref_vel_bar = random_vector(motions, 5),
                                      ref_acc_bar = random_vector(motions, 6);
            std::vector<double> ref_qb(n), ref_vb(n), ref_ab(n);
            articulus::frame_kinematics_vjp(model, workspace, vjp, point.q.data(), point.v.data(),
                point.a.data(), frames.data(), count, ref_pose_bar.data(), ref_vel_bar.data(),
                ref_acc_bar.data(), ref_qb.data(), ref_vb.data(), ref_ab.data(), reference);
            expect_near(dot(ref_qb, dq) + dot(ref_vb, dv) + dot(ref_ab, da),
                dot(ref_pose_bar, fused_dpose) + dot(ref_vel_bar, fused_dvel)
                    + dot(ref_acc_bar, fused_dacc),
                tolerance, "expressed frame_kinematics VJP is the adjoint of JVP");
            std::vector<double> ref_vq(n), ref_vv(n);
            articulus::frame_kinematics_vjp(model, workspace, vjp, point.q.data(), point.v.data(),
                static_cast<const double*>(nullptr), frames.data(), count,
                static_cast<const double*>(nullptr), ref_vel_bar.data(),
                static_cast<const double*>(nullptr), ref_vq.data(), ref_vv.data(),
                static_cast<double*>(nullptr), reference);
            expect_near(dot(ref_vq, dq) + dot(ref_vv, dv), dot(ref_vel_bar, fused_dvel), tolerance,
                "expressed velocity VJP alone");
        }

        // A JVP of the pose is the velocity at v = dq.
        std::vector<double> twist(motions);
        articulus::frame_kinematics(model, workspace, point.q.data(), dq.data(),
            static_cast<const double*>(nullptr), frames.data(), count,
            static_cast<double*>(nullptr), twist.data(), static_cast<double*>(nullptr));
        for (std::size_t i = 0; i < motions; ++i) {
            expect_near(pose_tangent[i], twist[i], tolerance, "pose JVP is the velocity at dq");
        }

        // VJPs are the adjoints of the JVPs, one output at a time and all together.
        const std::vector<double> pose_bar = random_vector(motions, 4),
                                  velocity_bar = random_vector(motions, 5),
                                  acceleration_bar = random_vector(motions, 6);
        std::vector<double> q_bar(n), v_bar(n), a_bar(n);
        articulus::frame_kinematics_vjp(model, workspace, vjp, point.q.data(), point.v.data(),
            point.a.data(), frames.data(), count, pose_bar.data(), velocity_bar.data(),
            acceleration_bar.data(), q_bar.data(), v_bar.data(), a_bar.data());
        expect_near(dot(q_bar, dq) + dot(v_bar, dv) + dot(a_bar, da),
            dot(pose_bar, pose_tangent) + dot(velocity_bar, velocity_tangent)
                + dot(acceleration_bar, acceleration_tangent),
            tolerance, "all cotangents are the adjoint of the JVP");

        std::vector<double> only_q(n);
        articulus::frame_kinematics_vjp(model, workspace, vjp, point.q.data(),
            static_cast<const double*>(nullptr), static_cast<const double*>(nullptr), frames.data(),
            count, pose_bar.data(), static_cast<const double*>(nullptr),
            static_cast<const double*>(nullptr), only_q.data(), static_cast<double*>(nullptr),
            static_cast<double*>(nullptr));
        expect_near(dot(only_q, dq), dot(pose_bar, pose_tangent), tolerance, "pose VJP alone");

        std::vector<double> velocity_q(n), velocity_v(n);
        articulus::frame_kinematics_vjp(model, workspace, vjp, point.q.data(), point.v.data(),
            static_cast<const double*>(nullptr), frames.data(), count,
            static_cast<const double*>(nullptr), velocity_bar.data(),
            static_cast<const double*>(nullptr), velocity_q.data(), velocity_v.data(),
            static_cast<double*>(nullptr));
        expect_near(dot(velocity_q, dq) + dot(velocity_v, dv), dot(velocity_bar, velocity_tangent),
            tolerance, "velocity VJP alone");
    }

    // The tangent of J against differences, and the VJP as its adjoint, with the primal matching
    // the existing frame_jacobian.
    void test_frame_jacobian(const articulus::Model<double>& original)
    {
        const articulus::Model<double> model = with_frames(original);
        const std::size_t n = static_cast<std::size_t>(model.nv());
        articulus::Workspace<double> workspace(model);
        const Point point = make_point(model, 13);
        const std::vector<double> dq = random_vector(n, 1);
        for (const int frame : { model.num_frames() - 1, model.num_frames() - 2 }) {
            for (const auto reference :
                { articulus::ReferenceFrame::Local, articulus::ReferenceFrame::LocalWorldAligned,
                    articulus::ReferenceFrame::World }) {
                std::vector<double> J(n * 6), dJ(n * 6), expected(n * 6);
                articulus::frame_jacobian_jvp(model, workspace, point.q.data(), dq.data(), frame,
                    J.data(), dJ.data(), reference);
                articulus::frame_jacobian(
                    model, workspace, point.q.data(), frame, expected.data(), reference);
                for (std::size_t column = 0; column < n; ++column) {
                    for (std::size_t row = 0; row < 6; ++row) {
                        expect_near(J[column * 6 + row], expected[column * 6 + row], tolerance,
                            "the columns match frame_jacobian");
                    }
                }
                std::vector<double> direction(n), q(point.q.size()), plus(n * 6), minus(n * 6);
                for (std::size_t i = 0; i < n; ++i) {
                    direction[i] = step * dq[i];
                }
                articulus::integrate(model, point.q.data(), direction.data(), 1.0, q.data());
                articulus::frame_jacobian_jvp(model, workspace, q.data(),
                    static_cast<const double*>(nullptr), frame, plus.data(),
                    static_cast<double*>(nullptr), reference);
                for (std::size_t i = 0; i < n; ++i) {
                    direction[i] = -step * dq[i];
                }
                articulus::integrate(model, point.q.data(), direction.data(), 1.0, q.data());
                articulus::frame_jacobian_jvp(model, workspace, q.data(),
                    static_cast<const double*>(nullptr), frame, minus.data(),
                    static_cast<double*>(nullptr), reference);
                for (std::size_t i = 0; i < n * 6; ++i) {
                    expect_near(
                        dJ[i], (plus[i] - minus[i]) / (2 * step), fd_tolerance, "J tangent");
                }
                const std::vector<double> bar = random_vector(n * 6, 2);
                std::vector<double> q_bar(n);
                articulus::frame_jacobian_vjp(
                    model, workspace, point.q.data(), frame, bar.data(), q_bar.data(), reference);
                expect_near(dot(q_bar, dq), dot(bar, dJ), tolerance, "J VJP is the adjoint");
            }
        }
    }

    // The primal against body_jacobian, the tangent against differences and against the time
    // derivative at v = dq, and the VJP as its adjoint.
    void test_body_jacobian(const articulus::Model<double>& model)
    {
        const std::size_t n = static_cast<std::size_t>(model.nv());
        articulus::Workspace<double> workspace(model);
        const Point point = make_point(model, 19);
        const std::vector<double> dq = random_vector(n, 1);
        for (const int body : { model.num_bodies() - 1, model.num_bodies() / 2, 0 }) {
            for (const auto reference :
                { articulus::ReferenceFrame::Local, articulus::ReferenceFrame::LocalWorldAligned,
                    articulus::ReferenceFrame::World }) {
                std::vector<double> J(n * 6), dJ(n * 6), expected(n * 6), rate(n * 6);
                articulus::body_jacobian_jvp(model, workspace, point.q.data(), dq.data(), body,
                    J.data(), dJ.data(), reference);
                articulus::body_jacobian(
                    model, workspace, point.q.data(), body, expected.data(), reference);
                articulus::body_jacobian_time_derivative(
                    model, workspace, point.q.data(), dq.data(), body, rate.data(), reference);
                std::vector<double> direction(n), q(point.q.size()), plus(n * 6), minus(n * 6);
                for (std::size_t i = 0; i < n; ++i) {
                    direction[i] = step * dq[i];
                }
                articulus::integrate(model, point.q.data(), direction.data(), 1.0, q.data());
                articulus::body_jacobian_jvp(model, workspace, q.data(),
                    static_cast<const double*>(nullptr), body, plus.data(),
                    static_cast<double*>(nullptr), reference);
                for (std::size_t i = 0; i < n; ++i) {
                    direction[i] = -step * dq[i];
                }
                articulus::integrate(model, point.q.data(), direction.data(), 1.0, q.data());
                articulus::body_jacobian_jvp(model, workspace, q.data(),
                    static_cast<const double*>(nullptr), body, minus.data(),
                    static_cast<double*>(nullptr), reference);
                for (std::size_t i = 0; i < n * 6; ++i) {
                    expect_near(J[i], expected[i], tolerance, "the columns match body_jacobian");
                    expect_near(dJ[i], rate[i], tolerance, "J tangent is the rate at v = dq");
                    expect_near(
                        dJ[i], (plus[i] - minus[i]) / (2 * step), fd_tolerance, "J tangent");
                }
                const std::vector<double> bar = random_vector(n * 6, 2);
                std::vector<double> q_bar(n);
                articulus::body_jacobian_vjp(
                    model, workspace, point.q.data(), body, bar.data(), q_bar.data(), reference);
                expect_near(dot(q_bar, dq), dot(bar, dJ), tolerance, "J VJP is the adjoint");
            }
        }
    }

    void test_multi_body_jacobian(const articulus::Model<double>& model)
    {
        const std::size_t n = static_cast<std::size_t>(model.nv());
        articulus::Workspace<double> workspace(model);
        const Point point = make_point(model, 23);
        const std::vector<double> dq = random_vector(n, 3);
        const std::vector<int> bodies { model.num_bodies() - 1, model.num_bodies() / 2, 0 };
        const std::size_t count = bodies.size();
        const std::size_t stride = n * 6;
        for (const auto reference : { articulus::ReferenceFrame::Local,
                 articulus::ReferenceFrame::LocalWorldAligned, articulus::ReferenceFrame::World }) {
            std::vector<double> J(count * stride), dJ(count * stride);
            articulus::body_jacobian_jvp(model, workspace, point.q.data(), dq.data(), bodies.data(),
                static_cast<int>(count), J.data(), dJ.data(), reference);
            for (std::size_t b = 0; b < count; ++b) {
                std::vector<double> single_J(stride), single_dJ(stride);
                articulus::body_jacobian_jvp(model, workspace, point.q.data(), dq.data(), bodies[b],
                    single_J.data(), single_dJ.data(), reference);
                for (std::size_t i = 0; i < stride; ++i) {
                    expect_near(
                        J[b * stride + i], single_J[i], tolerance, "multi-body J matches single");
                    expect_near(dJ[b * stride + i], single_dJ[i], tolerance,
                        "multi-body dJ matches single");
                }
            }
            const std::vector<double> bar = random_vector(count * stride, 4);
            std::vector<double> q_bar(n);
            articulus::body_jacobian_vjp(model, workspace, point.q.data(), bodies.data(),
                static_cast<int>(count), bar.data(), q_bar.data(), reference);
            expect_near(dot(q_bar, dq), dot(bar, dJ), tolerance, "multi-body J VJP is adjoint");

            // Empty body list.
            std::vector<double> empty_q_bar(n, 1.0);
            articulus::body_jacobian_jvp(model, workspace, point.q.data(), dq.data(),
                static_cast<const int*>(nullptr), 0, static_cast<double*>(nullptr),
                static_cast<double*>(nullptr), reference);
            articulus::body_jacobian_vjp(model, workspace, point.q.data(),
                static_cast<const int*>(nullptr), 0, static_cast<const double*>(nullptr),
                empty_q_bar.data(), reference);
            for (std::size_t i = 0; i < n; ++i) {
                expect_near(empty_q_bar[i], 0.0, tolerance, "empty multi-body VJP zeros q_bar");
            }
        }
    }

    void test_invalid_body()
    {
        const articulus::Model<double> model = models::branching_tree<double>();
        articulus::Workspace<double> workspace(model);
        const Point point = make_point(model, 7);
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
        const Point point = make_point(model, 7);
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
    void test_frame_acceleration_derivatives(const articulus::Model<double>& original)
    {
        const articulus::Model<double> model = with_frames(original);
        const int nv = model.nv();
        const std::vector<int> frames { model.num_frames() - 1, model.num_frames() - 2 };
        const int fc = static_cast<int>(frames.size());
        const Point pt = make_point(model, 411);
        articulus::Workspace<double> ws(model);
        articulus::JvpWorkspace<double> jws(model);
        const std::size_t mat_size = static_cast<std::size_t>(fc) * nv * 6;

        for (const auto ref : { articulus::ReferenceFrame::Local,
                 articulus::ReferenceFrame::LocalWorldAligned,
                 articulus::ReferenceFrame::World }) {
            std::vector<double> acc(static_cast<std::size_t>(fc) * 6);
            std::vector<double> da_dq(mat_size), da_dv(mat_size), da_da(mat_size);
            articulus::frame_acceleration_derivatives(model, ws, pt.q.data(), pt.v.data(),
                pt.a.data(), frames.data(), fc, da_dq.data(), da_dv.data(), da_da.data(),
                acc.data(), ref);

            std::vector<double> zeros(static_cast<std::size_t>(nv), 0.0);
            std::vector<double> e(static_cast<std::size_t>(nv), 0.0);
            std::vector<double> jvp_acc(static_cast<std::size_t>(fc) * 6);
            for (int col = 0; col < nv; ++col) {
                std::fill(e.begin(), e.end(), 0.0);
                e[static_cast<std::size_t>(col)] = 1.0;

                auto check_col = [&](const std::vector<double>& dq, const std::vector<double>& dv,
                                     const std::vector<double>& da,
                                     const std::vector<double>& mat, const char* what) {
                    articulus::frame_kinematics_jvp(model, ws, jws, pt.q.data(), pt.v.data(),
                        pt.a.data(), dq.data(), dv.data(), da.data(), frames.data(), fc,
                        static_cast<double*>(nullptr), static_cast<double*>(nullptr),
                        jvp_acc.data(), static_cast<double*>(nullptr),
                        static_cast<double*>(nullptr), static_cast<double*>(nullptr), ref);
                    for (int f = 0; f < fc; ++f) {
                        for (int k = 0; k < 6; ++k) {
                            const double got
                                = mat[(static_cast<std::size_t>(f) * nv + col) * 6 + k];
                            const double want = jvp_acc[static_cast<std::size_t>(f) * 6 + k];
                            expect_near(got, want, 1e-10 * std::max(1.0, std::abs(want)), what);
                        }
                    }
                };
                check_col(e, zeros, zeros, da_dq, "frame_acceleration_derivatives da_dq");
                check_col(zeros, e, zeros, da_dv, "frame_acceleration_derivatives da_dv");
                check_col(zeros, zeros, e, da_da, "frame_acceleration_derivatives da_da");
            }
        }
    }

    TestCases cases()
    {
        return {
            { "against_differences",
                [] { test_against_differences(models::branching_tree<double>()); } },
            { "against_differences_mimic",
                [] { test_against_differences(simd_mimic::make_model<double>()); } },
            { "against_differences_mimic_floating",
                [] { test_against_differences(simd_mimic::make_model<double>(true)); } },
            { "frame_acceleration_derivatives",
                [] { test_frame_acceleration_derivatives(models::branching_tree<double>()); } },
            { "frame_acceleration_derivatives_mimic_floating",
                [] { test_frame_acceleration_derivatives(simd_mimic::make_model<double>(true)); } },
            { "frame_jacobian", [] { test_frame_jacobian(models::branching_tree<double>()); } },
            { "frame_jacobian_mimic",
                [] { test_frame_jacobian(simd_mimic::make_model<double>()); } },
            { "frame_jacobian_mimic_floating",
                [] { test_frame_jacobian(simd_mimic::make_model<double>(true)); } },
            { "body_jacobian", [] { test_body_jacobian(models::branching_tree<double>()); } },
            { "body_jacobian_mimic", [] { test_body_jacobian(simd_mimic::make_model<double>()); } },
            { "body_jacobian_mimic_floating",
                [] { test_body_jacobian(simd_mimic::make_model<double>(true)); } },
            { "multi_body_jacobian",
                [] { test_multi_body_jacobian(models::branching_tree<double>()); } },
            { "multi_body_jacobian_mimic",
                [] { test_multi_body_jacobian(simd_mimic::make_model<double>()); } },
            { "multi_body_jacobian_mimic_floating",
                [] { test_multi_body_jacobian(simd_mimic::make_model<double>(true)); } },
            { "invalid_frame", test_invalid_frame },
            { "invalid_body", test_invalid_body },
        };
    }

} // namespace articulus_test::frame_kinematics
