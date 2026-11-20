// jvp: the matrix-free forward-mode products, each against its dense baseline (assemble the
// Jacobian, then multiply) on the same backend:
//
//   RNEA-jvp   dtau = dtau/dq dq + dtau/dv dv + M da   vs RNEA-deriv+CRBA+matvec
//   M-matvec   M(q) x                                  vs CRBA+matvec
//   ABA-jvp    da = da/dq dq + da/dv dv + M^-1 dtau    vs ABA-deriv+matvec
//   Minv-matvec   M(q)^-1 x                               vs Minv+matvec
//   Integrate-jvp, Difference-jvp, Interpolate-jvp: the configuration maps' tangents along
//   (dq, dv), (dq, dv) and (dq, dv, 1)   vs their dense Jacobians + matvec
//
// Pinocchio has no matrix-free products; its rows are the dense baselines.
//
// With several --threads, CPU-<N>T runs the four dynamics products (RNEA-jvp, M-matvec, ABA-jvp,
// Minv-matvec) over the batch and Pinocchio-<N>T their dense baselines.

#include "families.hpp"
#include "matvec.hpp"
#include "products.hpp"
#include "rows.hpp"
#include <articulus/algorithm/center_of_mass.hpp>
#include <articulus/algorithm/frame_kinematics.hpp>
#include <articulus/algorithm/simd/center_of_mass.hpp>
#include <articulus/algorithm/simd/frame_kinematics.hpp>

#include "../support/models.hpp"
#include "../support/pinocchio.hpp"
#include "../support/state.hpp"

#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/center_of_mass_jvp.hpp>
#include <articulus/algorithm/configuration_derivatives.hpp>
#include <articulus/algorithm/configuration_jvp.hpp>
#include <articulus/algorithm/crba.hpp>
#include <articulus/algorithm/frame_kinematics_jvp.hpp>
#include <articulus/algorithm/inverse_mass_matrix.hpp>
#include <articulus/algorithm/inverse_mass_matvec.hpp>
#include <articulus/algorithm/mass_matvec.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/simd/aba_derivatives.hpp>
#include <articulus/algorithm/simd/aba_jvp.hpp>
#include <articulus/algorithm/simd/center_of_mass_jvp.hpp>
#include <articulus/algorithm/simd/configuration_derivatives.hpp>
#include <articulus/algorithm/simd/configuration_jvp.hpp>
#include <articulus/algorithm/simd/frame_kinematics_jvp.hpp>
#include <articulus/algorithm/simd/inverse_mass_matrix.hpp>
#include <articulus/algorithm/simd/inverse_mass_matvec.hpp>
#include <articulus/algorithm/simd/mass_matvec.hpp>
#include <articulus/algorithm/simd/rnea_derivatives.hpp>
#include <articulus/algorithm/simd/rnea_jvp.hpp>
#include <articulus/simd.hpp>

#include <cstddef>
#include <memory>
#include <string_view>
#include <vector>

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
#include <pinocchio/algorithm/aba-derivatives.hpp>
#include <pinocchio/algorithm/aba.hpp>
#include <pinocchio/algorithm/crba.hpp>
#include <pinocchio/algorithm/rnea-derivatives.hpp>
#endif

namespace articulus::benchmarks
{
    namespace
    {

        // The tangent directions of every robot (robot-major). M-matvec multiplies `da`,
        // Minv-matvec multiplies `dtau`, like the CUDA rows.
        template <class T> struct Tangents
        {
            Tangents(int nv, int robots) :
                dq(make_direction<T>(direction_dq, nv, robots)),
                dv(make_direction<T>(direction_dv, nv, robots)),
                da(make_direction<T>(direction_da, nv, robots)),
                dtau(make_direction<T>(direction_dtau, nv, robots))
            { }

            std::vector<T> dq, dv, da, dtau;
        };

        template <class T>
        void cpu_rows(const Options& options, const Model<T>& model, const BatchState<T>& state)
        {
            const int nv = model.nv();
            const std::size_t n = static_cast<std::size_t>(nv);
            const RobotInputs<T> in = first_robot(model, state);
            const Tangents<T> t(nv, 1);
            Workspace<T> workspace(model);
            JvpWorkspace<T> jvp(model);
            DerivativeWorkspace<T> derivatives(model);
            std::vector<T> A(n * n), B(n * n), C(n * n), primal(n), y1(n), y2(n), y3(n);
            std::vector<T> fast(n), dense(n);
            const auto sum3 = [&] {
                for (std::size_t i = 0; i < n; ++i) {
                    dense[i] = y1[i] + y2[i] + y3[i];
                }
            };

            compare_rows(
                options, "CPU", 1, "RNEA-jvp", "RNEA-deriv+CRBA+matvec", n, fast, dense,
                [&] {
                    articulus::rnea_jvp(model, workspace, jvp, in.q.data(), in.v.data(),
                        in.a.data(), t.dq.data(), t.dv.data(), t.da.data(), primal.data(),
                        fast.data());
                },
                [&] {
                    articulus::rnea_derivatives(model, workspace, derivatives, in.q.data(),
                        in.v.data(), in.a.data(), A.data(), B.data());
                    articulus::crba(model, workspace, in.q.data(), C.data());
                    simd_matvec(A.data(), t.dq.data(), y1.data(), nv);
                    simd_matvec(B.data(), t.dv.data(), y2.data(), nv);
                    simd_matvec(C.data(), t.da.data(), y3.data(), nv);
                    sum3();
                },
                { { &fast, &dense } });

            compare_rows(
                options, "CPU", 1, "M-matvec", "CRBA+matvec", n, fast, dense,
                [&] {
                    articulus::mass_matvec(
                        model, workspace, jvp, in.q.data(), t.da.data(), fast.data());
                },
                [&] {
                    articulus::crba(model, workspace, in.q.data(), C.data());
                    simd_matvec(C.data(), t.da.data(), dense.data(), nv);
                },
                { { &fast, &dense } });

            compare_rows(
                options, "CPU", 1, "ABA-jvp", "ABA-deriv+matvec", n, fast, dense,
                [&] {
                    articulus::aba_jvp(model, workspace, jvp, in.q.data(), in.v.data(),
                        in.tau.data(), t.dq.data(), t.dv.data(), t.dtau.data(), primal.data(),
                        fast.data());
                },
                [&] {
                    articulus::aba_derivatives(model, workspace, derivatives, in.q.data(),
                        in.v.data(), in.tau.data(), A.data(), B.data(), C.data(), primal.data());
                    simd_matvec(A.data(), t.dq.data(), y1.data(), nv);
                    simd_matvec(B.data(), t.dv.data(), y2.data(), nv);
                    simd_matvec(C.data(), t.dtau.data(), y3.data(), nv);
                    sum3();
                },
                { { &fast, &dense } });

            compare_rows(
                options, "CPU", 1, "Minv-matvec", "Minv+matvec", n, fast, dense,
                [&] {
                    articulus::inverse_mass_matvec(
                        model, workspace, jvp, in.q.data(), t.dtau.data(), fast.data());
                },
                [&] {
                    articulus::inverse_mass_matrix(model, workspace, in.q.data(), C.data());
                    simd_matvec(C.data(), t.dtau.data(), dense.data(), nv);
                },
                { { &fast, &dense } });
        }

        template <class T> struct JvpWorker
        {
            explicit JvpWorker(const Model<T>& model) : workspace(model), jvp(model) { }

            Workspace<T> workspace;
            JvpWorkspace<T> jvp;
        };

        // CPU-<N>T rows of the matrix-free products: the scalar product of every robot, each with
        // its own inputs and tangent, on --threads workers. A robot's slot holds the product
        // (the checksum, as on the other backends), then the primal.
        template <class T>
        void cpu_loop_rows(
            const Options& options, const Model<T>& model, const BatchState<T>& state)
        {
            if (!report().wants_backend("CPU-loop")) {
                return;
            }
            const int robots = options.robots;
            const std::size_t nq = static_cast<std::size_t>(model.nq());
            const std::size_t n = static_cast<std::size_t>(model.nv());
            const std::size_t slot = 2 * n;
            const RobotInputs<T> in = pack_robots(model, state, robots);
            const Tangents<T> t(model.nv(), robots);
            std::vector<T> out(slot * static_cast<std::size_t>(robots));
            const auto loop = [&](std::string_view algorithm, auto&& product) {
                loop_row(
                    options, "CPU-loop", algorithm,
                    [&] { return std::make_unique<JvpWorker<T>>(model); },
                    [&](JvpWorker<T>& w, int robot) {
                        const std::size_t r = static_cast<std::size_t>(robot);
                        product(w, r, out.data() + r * slot);
                    },
                    [&] { return checksum_entries(out.data(), n); });
            };
            loop("RNEA-jvp", [&](JvpWorker<T>& w, std::size_t r, T* o) {
                articulus::rnea_jvp(model, w.workspace, w.jvp, in.q.data() + r * nq,
                    in.v.data() + r * n, in.a.data() + r * n, t.dq.data() + r * n,
                    t.dv.data() + r * n, t.da.data() + r * n, o + n, o);
            });
            loop("M-matvec", [&](JvpWorker<T>& w, std::size_t r, T* o) {
                articulus::mass_matvec(
                    model, w.workspace, w.jvp, in.q.data() + r * nq, t.da.data() + r * n, o);
            });
            loop("ABA-jvp", [&](JvpWorker<T>& w, std::size_t r, T* o) {
                articulus::aba_jvp(model, w.workspace, w.jvp, in.q.data() + r * nq,
                    in.v.data() + r * n, in.tau.data() + r * n, t.dq.data() + r * n,
                    t.dv.data() + r * n, t.dtau.data() + r * n, o + n, o);
            });
            loop("Minv-matvec", [&](JvpWorker<T>& w, std::size_t r, T* o) {
                articulus::inverse_mass_matvec(
                    model, w.workspace, w.jvp, in.q.data() + r * nq, t.dtau.data() + r * n, o);
            });
        }

        template <class T>
        void simd_rows(const Options& options, const Model<T>& model, const BatchState<T>& state)
        {
            constexpr int Width = articulus::simd::native_width_v<T>;
            const int nv = model.nv();
            const int robots = options.robots;
            const std::size_t n = static_cast<std::size_t>(nv) * robots;
            const std::size_t n2 = n * static_cast<std::size_t>(nv);
            const Tangents<T> t(nv, robots);
            articulus::simd::Workspace<T, Width> workspace(model, robots, options.threads);
            apply_parameter_mode(options, model, robots, workspace);
            const T* q = state.q.data();
            const T* v = state.v.data();
            std::vector<T> A(n2), B(n2), C(n2), primal(n), y1(n), y2(n), y3(n), fast(n), dense(n);
            const auto sum3 = [&] {
                for (std::size_t i = 0; i < n; ++i) {
                    dense[i] = y1[i] + y2[i] + y3[i];
                }
            };

            compare_rows(
                options, "SIMD", robots, "RNEA-jvp", "RNEA-deriv+CRBA+matvec",
                static_cast<std::size_t>(nv), fast, dense,
                [&] {
                    articulus::simd::rnea_jvp(model, workspace, q, v, state.a.data(), t.dq.data(),
                        t.dv.data(), t.da.data(), primal.data(), fast.data());
                },
                [&] {
                    articulus::simd::rnea_derivatives(
                        model, workspace, q, v, state.a.data(), A.data(), B.data());
                    articulus::simd::crba(model, workspace, q, C.data());
                    batched_matvec(A.data(), t.dq.data(), y1.data(), nv, robots);
                    batched_matvec(B.data(), t.dv.data(), y2.data(), nv, robots);
                    batched_matvec(C.data(), t.da.data(), y3.data(), nv, robots);
                    sum3();
                },
                { { &fast, &dense } });

            compare_rows(
                options, "SIMD", robots, "M-matvec", "CRBA+matvec", static_cast<std::size_t>(nv),
                fast, dense,
                [&] {
                    articulus::simd::mass_matvec(model, workspace, q, t.da.data(), fast.data());
                },
                [&] {
                    articulus::simd::crba(model, workspace, q, C.data());
                    batched_matvec(C.data(), t.da.data(), dense.data(), nv, robots);
                },
                { { &fast, &dense } });

            compare_rows(
                options, "SIMD", robots, "ABA-jvp", "ABA-deriv+matvec",
                static_cast<std::size_t>(nv), fast, dense,
                [&] {
                    articulus::simd::aba_jvp(model, workspace, q, v, state.tau.data(), t.dq.data(),
                        t.dv.data(), t.dtau.data(), primal.data(), fast.data());
                },
                [&] {
                    articulus::simd::aba_derivatives(model, workspace, q, v, state.tau.data(),
                        A.data(), B.data(), C.data(), primal.data());
                    batched_matvec(A.data(), t.dq.data(), y1.data(), nv, robots);
                    batched_matvec(B.data(), t.dv.data(), y2.data(), nv, robots);
                    batched_matvec(C.data(), t.dtau.data(), y3.data(), nv, robots);
                    sum3();
                },
                { { &fast, &dense } });

            compare_rows(
                options, "SIMD", robots, "Minv-matvec", "Minv+matvec", static_cast<std::size_t>(nv),
                fast, dense,
                [&] {
                    articulus::simd::inverse_mass_matvec(
                        model, workspace, q, t.dtau.data(), fast.data());
                },
                [&] {
                    articulus::simd::inverse_mass_matrix(model, workspace, q, C.data());
                    batched_matvec(C.data(), t.dtau.data(), dense.data(), nv, robots);
                },
                { { &fast, &dense } });
        }

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
        void pinocchio_rows(const Options& options, const ModelSpec& spec,
            const Model<double>& model, const BatchState<double>& state)
        {
            const pinocchio::Model pin_model
                = make_pinocchio_model(spec);
            check_pinocchio_dimensions(model, pin_model, spec.name);
            pinocchio::Data data(pin_model);
            const PinocchioInputs in = pinocchio_inputs(model, pin_model, state);
            const Tangents<double> t(model.nv(), 1);
            const Eigen::VectorXd dq = to_pinocchio_tangent(model, pin_model, t.dq);
            const Eigen::VectorXd dv = to_pinocchio_tangent(model, pin_model, t.dv);
            const Eigen::VectorXd da = to_pinocchio_tangent(model, pin_model, t.da);
            const Eigen::VectorXd dtau = to_pinocchio_tangent(model, pin_model, t.dtau);
            Eigen::VectorXd out(pin_model.nv);
            const auto checksum = [&] { return checksum_matrix(out); };

            pinocchio_row(
                options, "RNEA-deriv+CRBA+matvec",
                [&] {
                    // computeRNEADerivatives also fills data.M (dtau/da), upper triangle.
                    pinocchio::computeRNEADerivatives(pin_model, data, in.q, in.v, in.a);
                    out.noalias() = data.dtau_dq * dq;
                    out.noalias() += data.dtau_dv * dv;
                    out.noalias() += data.M.selfadjointView<Eigen::Upper>() * da;
                    return out[0];
                },
                checksum);
            pinocchio_row(
                options, "CRBA+matvec",
                [&] {
                    pinocchio::crba(pin_model, data, in.q);
                    out.noalias() = data.M.selfadjointView<Eigen::Upper>() * da;
                    return out[0];
                },
                checksum);
            pinocchio_row(
                options, "ABA-deriv+matvec",
                [&] {
                    pinocchio::computeABADerivatives(pin_model, data, in.q, in.v, in.tau);
                    out.noalias() = data.ddq_dq * dq;
                    out.noalias() += data.ddq_dv * dv;
                    out.noalias() += data.Minv.selfadjointView<Eigen::Upper>() * dtau;
                    return out[0];
                },
                checksum);
            pinocchio_row(
                options, "Minv+matvec",
                [&] {
                    pinocchio::computeMinverse(pin_model, data, in.q);
                    out.noalias() = data.Minv.selfadjointView<Eigen::Upper>() * dtau;
                    return out[0];
                },
                checksum);

            // The same dense routes over a batch (Pinocchio-<N>T): every robot's dense matrices,
            // then its product into its slot. Every robot takes robot 0's tangent.
            using Out = Eigen::Map<Eigen::VectorXd>;
            const auto product_checksum = [](const Eigen::VectorXd& product) {
                return checksum_matrix(product);
            };
            const std::size_t n = static_cast<std::size_t>(pin_model.nv);
            pinocchio_loop_row(
                options, model, pin_model, state, "RNEA-deriv+CRBA+matvec", n,
                [&](pinocchio::Data& d, const PinocchioInputs& x) {
                    pinocchio::computeRNEADerivatives(pin_model, d, x.q, x.v, x.a);
                },
                [&](const pinocchio::Data& d, double* o) {
                    Out y(o, pin_model.nv);
                    y.noalias() = d.dtau_dq * dq;
                    y.noalias() += d.dtau_dv * dv;
                    y.noalias() += d.M.selfadjointView<Eigen::Upper>() * da;
                },
                [&](const pinocchio::Data& d) {
                    return product_checksum(d.dtau_dq * dq + d.dtau_dv * dv
                        + d.M.selfadjointView<Eigen::Upper>() * da);
                });
            pinocchio_loop_row(
                options, model, pin_model, state, "CRBA+matvec", n,
                [&](pinocchio::Data& d, const PinocchioInputs& x) {
                    pinocchio::crba(pin_model, d, x.q);
                },
                [&](const pinocchio::Data& d, double* o) {
                    Out(o, pin_model.nv).noalias() = d.M.selfadjointView<Eigen::Upper>() * da;
                },
                [&](const pinocchio::Data& d) {
                    return product_checksum(d.M.selfadjointView<Eigen::Upper>() * da);
                });
            pinocchio_loop_row(
                options, model, pin_model, state, "ABA-deriv+matvec", n,
                [&](pinocchio::Data& d, const PinocchioInputs& x) {
                    pinocchio::computeABADerivatives(pin_model, d, x.q, x.v, x.tau);
                },
                [&](const pinocchio::Data& d, double* o) {
                    Out y(o, pin_model.nv);
                    y.noalias() = d.ddq_dq * dq;
                    y.noalias() += d.ddq_dv * dv;
                    y.noalias() += d.Minv.selfadjointView<Eigen::Upper>() * dtau;
                },
                [&](const pinocchio::Data& d) {
                    return product_checksum(d.ddq_dq * dq + d.ddq_dv * dv
                        + d.Minv.selfadjointView<Eigen::Upper>() * dtau);
                });
            pinocchio_loop_row(
                options, model, pin_model, state, "Minv+matvec", n,
                [&](pinocchio::Data& d, const PinocchioInputs& x) {
                    pinocchio::computeMinverse(pin_model, d, x.q);
                },
                [&](const pinocchio::Data& d, double* o) {
                    Out(o, pin_model.nv).noalias() = d.Minv.selfadjointView<Eigen::Upper>() * dtau;
                },
                [&](const pinocchio::Data& d) {
                    return product_checksum(d.Minv.selfadjointView<Eigen::Upper>() * dtau);
                });
        }
#endif

        // The tangents of a frame's pose, velocity and acceleration together.
        template <class T>
        void frame_rows(const Options& options, const Model<T>& model, const BatchState<T>& state,
            int frame, int body)
        {
            constexpr int Width = articulus::simd::native_width_v<T>;
            const std::size_t n = static_cast<std::size_t>(model.nv());
            const int nv = model.nv();
            const int robots = options.robots;
            const std::vector<T> dq = make_direction<T>(direction_dq, nv, robots),
                                 dv = make_direction<T>(direction_dv, nv, robots),
                                 da = make_direction<T>(direction_da, nv, robots);
            const auto first = [&](const std::vector<T>& values) {
                std::vector<T> one(n);
                for (std::size_t i = 0; i < n; ++i) {
                    one[i] = values[i];
                }
                return one;
            };
            const std::vector<T> one_dq = first(dq), one_dv = first(dv), one_da = first(da);
            const RobotInputs<T> in = first_robot(model, state);
            Workspace<T> workspace(model);
            JvpWorkspace<T> jvp(model);
            std::vector<T> pose(6), velocity(6), acceleration(6);
            const auto compute = [&] {
                articulus::frame_kinematics_jvp(model, workspace, jvp, in.q.data(), in.v.data(),
                    in.a.data(), one_dq.data(), one_dv.data(), one_da.data(), &frame, 1,
                    pose.data(), velocity.data(), acceleration.data());
            };
            host_row(options, "CPU", 1, "compute", "Frame-jvp", compute,
                [&] { return checksum_entries(pose.data(), std::size_t { 6 }); });

            articulus::simd::Workspace<T, Width> batch(model, robots, options.threads);
            apply_parameter_mode(options, model, robots, batch);
            const std::size_t entries = static_cast<std::size_t>(6) * robots;
            std::vector<T> batch_pose(entries), batch_velocity(entries),
                batch_acceleration(entries);
            const auto compute_batch = [&] {
                articulus::simd::frame_kinematics_jvp(model, batch, state.q.data(), state.v.data(),
                    state.a.data(), dq.data(), dv.data(), da.data(), &frame, 1, batch_pose.data(),
                    batch_velocity.data(), batch_acceleration.data());
            };
            host_row(options, "SIMD", robots, "compute", "Frame-jvp", compute_batch,
                [&] { return checksum_entries(batch_pose.data(), std::size_t { 6 }); });

            std::vector<T> tangent(n * 6), batch_tangent(n * 6 * robots);
            const auto compute_jacobian = [&] {
                articulus::frame_jacobian_jvp(model, workspace, in.q.data(), one_dq.data(), frame,
                    static_cast<T*>(nullptr), tangent.data());
            };
            host_row(options, "CPU", 1, "compute", "Frame-J-jvp", compute_jacobian,
                [&] { return checksum_entries(tangent.data(), n * 6); });
            const auto compute_jacobian_batch = [&] {
                articulus::simd::frame_jacobian_jvp(model, batch, state.q.data(), dq.data(), frame,
                    static_cast<T*>(nullptr), batch_tangent.data());
            };
            host_row(options, "SIMD", robots, "compute", "Frame-J-jvp", compute_jacobian_batch,
                [&] { return checksum_entries(batch_tangent.data(), n * 6); });

            const auto compute_body = [&] {
                articulus::body_jacobian_jvp(model, workspace, in.q.data(), one_dq.data(), body,
                    static_cast<T*>(nullptr), tangent.data());
            };
            host_row(options, "CPU", 1, "compute", "Body-J-jvp", compute_body,
                [&] { return checksum_entries(tangent.data(), n * 6); });
            const auto compute_body_batch = [&] {
                articulus::simd::body_jacobian_jvp(model, batch, state.q.data(), dq.data(), body,
                    static_cast<T*>(nullptr), batch_tangent.data());
            };
            host_row(options, "SIMD", robots, "compute", "Body-J-jvp", compute_body_batch,
                [&] { return checksum_entries(batch_tangent.data(), n * 6); });

            std::vector<T> com_tangent(n * 3), batch_com_tangent(n * 3 * robots);
            const auto compute_com = [&] {
                articulus::center_of_mass_jacobian_jvp(model, workspace, in.q.data(), one_dq.data(),
                    static_cast<T*>(nullptr), com_tangent.data());
            };
            host_row(options, "CPU", 1, "compute", "COM-J-jvp", compute_com,
                [&] { return checksum_entries(com_tangent.data(), n * 3); });
            const auto compute_com_batch = [&] {
                articulus::simd::center_of_mass_jacobian_jvp(model, batch, state.q.data(),
                    dq.data(), static_cast<T*>(nullptr), batch_com_tangent.data());
            };
            host_row(options, "SIMD", robots, "compute", "COM-J-jvp", compute_com_batch,
                [&] { return checksum_entries(batch_com_tangent.data(), n * 3); });
        }

        // integrate(q, v, dt) along (dq, dv), difference(q, q1) along (dq, dv) and
        // interpolate(q, q1, alpha) along (dq, dv, dalpha = 1), q1 = integrate(q, v, 1): each
        // against its block-diagonal Jacobians and a matvec.
        template <class T>
        void configuration_rows(
            const Options& options, const Model<T>& model, const BatchState<T>& state)
        {
            constexpr int Width = articulus::simd::native_width_v<T>;
            const T dt = T(0.05);
            const T alpha = T(0.3);
            const int nv = model.nv();
            const int robots = options.robots;
            const std::size_t n = static_cast<std::size_t>(nv);
            const std::size_t nq = static_cast<std::size_t>(model.nq());
            const Tangents<T> t(nv, robots);
            const std::vector<T> moved = moved_configuration(model, state);
            const RobotInputs<T> in = first_robot(model, state);
            const auto first = [&](const std::vector<T>& values, std::size_t count) {
                std::vector<T> one(count);
                for (std::size_t i = 0; i < count; ++i) {
                    one[i] = values[i];
                }
                return one;
            };
            const std::vector<T> q1 = first(moved, nq), dq = first(t.dq, n), dv = first(t.dv, n);
            std::vector<T> A(n * n), B(n * n), c(n), y1(n), y2(n), fast(n), dense(n);
            const auto sum2 = [&](std::vector<T>& out, std::size_t count) {
                for (std::size_t i = 0; i < count; ++i) {
                    out[i] = y1[i] + y2[i];
                }
            };

            compare_rows(
                options, "CPU", 1, "Integrate-jvp", "Integrate-deriv+matvec", n, fast, dense,
                [&] {
                    articulus::integrate_jvp(model, in.q.data(), in.v.data(), dt, dq.data(),
                        dv.data(), static_cast<T*>(nullptr), fast.data());
                },
                [&] {
                    articulus::integrate_derivatives(
                        model, in.q.data(), in.v.data(), dt, A.data(), B.data());
                    simd_matvec(A.data(), dq.data(), y1.data(), nv);
                    simd_matvec(B.data(), dv.data(), y2.data(), nv);
                    sum2(dense, n);
                },
                { { &fast, &dense } });
            compare_rows(
                options, "CPU", 1, "Difference-jvp", "Difference-deriv+matvec", n, fast, dense,
                [&] {
                    articulus::difference_jvp(model, in.q.data(), q1.data(), dq.data(), dv.data(),
                        static_cast<T*>(nullptr), fast.data());
                },
                [&] {
                    articulus::difference_derivatives(
                        model, in.q.data(), q1.data(), A.data(), B.data());
                    simd_matvec(A.data(), dq.data(), y1.data(), nv);
                    simd_matvec(B.data(), dv.data(), y2.data(), nv);
                    sum2(dense, n);
                },
                { { &fast, &dense } });
            compare_rows(
                options, "CPU", 1, "Interpolate-jvp", "Interpolate-deriv+matvec", n, fast, dense,
                [&] {
                    articulus::interpolate_jvp(model, in.q.data(), q1.data(), alpha, dq.data(),
                        dv.data(), T(1), static_cast<T*>(nullptr), fast.data());
                },
                [&] {
                    articulus::interpolate_derivatives(
                        model, in.q.data(), q1.data(), alpha, A.data(), B.data(), c.data());
                    simd_matvec(A.data(), dq.data(), y1.data(), nv);
                    simd_matvec(B.data(), dv.data(), y2.data(), nv);
                    for (std::size_t i = 0; i < n; ++i) {
                        dense[i] = y1[i] + y2[i] + c[i];
                    }
                },
                { { &fast, &dense } });

            const std::size_t count = n * static_cast<std::size_t>(robots);
            articulus::simd::Workspace<T, Width> workspace(model, robots, options.threads);
            apply_parameter_mode(options, model, robots, workspace);
            const T* q = state.q.data();
            std::vector<T> batch_A(count * n), batch_B(count * n), batch_c(count), batch_y1(count),
                batch_y2(count), batch_fast(count), batch_dense(count);
            const auto batch_sum = [&](const T* extra) {
                for (std::size_t i = 0; i < count; ++i) {
                    batch_dense[i]
                        = batch_y1[i] + batch_y2[i] + (extra != nullptr ? extra[i] : T(0));
                }
            };
            compare_rows(
                options, "SIMD", robots, "Integrate-jvp", "Integrate-deriv+matvec", n, batch_fast,
                batch_dense,
                [&] {
                    articulus::simd::integrate_jvp(model, workspace, q, state.v.data(), dt,
                        t.dq.data(), t.dv.data(), static_cast<T*>(nullptr), batch_fast.data());
                },
                [&] {
                    articulus::simd::integrate_derivatives(
                        model, workspace, q, state.v.data(), dt, batch_A.data(), batch_B.data());
                    batched_matvec(batch_A.data(), t.dq.data(), batch_y1.data(), nv, robots);
                    batched_matvec(batch_B.data(), t.dv.data(), batch_y2.data(), nv, robots);
                    batch_sum(nullptr);
                },
                { { &batch_fast, &batch_dense } });
            compare_rows(
                options, "SIMD", robots, "Difference-jvp", "Difference-deriv+matvec", n, batch_fast,
                batch_dense,
                [&] {
                    articulus::simd::difference_jvp(model, workspace, q, moved.data(), t.dq.data(),
                        t.dv.data(), static_cast<T*>(nullptr), batch_fast.data());
                },
                [&] {
                    articulus::simd::difference_derivatives(
                        model, workspace, q, moved.data(), batch_A.data(), batch_B.data());
                    batched_matvec(batch_A.data(), t.dq.data(), batch_y1.data(), nv, robots);
                    batched_matvec(batch_B.data(), t.dv.data(), batch_y2.data(), nv, robots);
                    batch_sum(nullptr);
                },
                { { &batch_fast, &batch_dense } });
            compare_rows(
                options, "SIMD", robots, "Interpolate-jvp", "Interpolate-deriv+matvec", n,
                batch_fast, batch_dense,
                [&] {
                    articulus::simd::interpolate_jvp(model, workspace, q, moved.data(), alpha,
                        t.dq.data(), t.dv.data(), T(1), static_cast<T*>(nullptr),
                        batch_fast.data());
                },
                [&] {
                    articulus::simd::interpolate_derivatives(model, workspace, q, moved.data(),
                        alpha, batch_A.data(), batch_B.data(), batch_c.data());
                    batched_matvec(batch_A.data(), t.dq.data(), batch_y1.data(), nv, robots);
                    batched_matvec(batch_B.data(), t.dv.data(), batch_y2.data(), nv, robots);
                    batch_sum(batch_c.data());
                },
                { { &batch_fast, &batch_dense } });
        }

        template <class T>
        void run_model(const Options& options, const ModelSpec& spec,
            const Model<double>& model_double, const KinematicsTargets& targets,
            std::string_view pose)
        {
            const Model<T> model = model_double.template cast<T>();
            const BatchState<T> state = make_state(model, options.robots, pose);
            cpu_rows(options, model, state);
            cpu_loop_rows(options, model, state);
            simd_rows(options, model, state);
            frame_rows(options, model, state, targets.frame, targets.body);
            configuration_rows(options, model, state);
#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
            if constexpr (std::is_same_v<T, double>) {
                if (want_pinocchio_rows<T>(options)) {
                    pinocchio_rows(options, spec, model, state);
                }
            }
#else
            (void)spec;
#endif
        }

    } // namespace

    void run_jvp(const Options& options)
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
