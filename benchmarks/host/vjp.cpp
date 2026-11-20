// vjp: the matrix-free reverse-mode products, each against a baseline on the same backend:
//
//   RNEA-vjp      (q_bar, v_bar, a_bar) = J^T tau_bar   vs RNEA-deriv+CRBA+matvec^T
//   ABA-vjp       (tau_bar, q_bar, v_bar) = J^T a_bar   vs ABA-deriv+matvec^T
//   M-matvec-vjp  cotangents of y = M(q) x              vs CRBA+FD(2nv)+matvec
//   Minv-matvec-vjp      cotangents of z = M(q)^-1 x           vs Minv+FD(2nv)+matvec
//   Integrate-vjp, Difference-vjp, Interpolate-vjp: the configuration maps' cotangents for y_bar
//   vs their dense Jacobians + matvec^T (the rows check q_bar, q_from_bar for the last two)
//
// There is no dense dM/dq in Articulus, so the CRBA baselines get q_bar from central finite
// differences of mass_matvec()/inverse_mass_matvec() over every coordinate (2 nv calls) and x_bar
// from the dense (symmetric) M or M^-1. Every row checks q_bar. Pinocchio has no matrix-free
// products; its rows are the RNEA and ABA dense baselines.

#include "families.hpp"
#include "matvec.hpp"
#include "products.hpp"
#include "rows.hpp"

#include "../support/models.hpp"
#include "../support/pinocchio.hpp"
#include "../support/state.hpp"

#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/center_of_mass.hpp>
#include <articulus/algorithm/center_of_mass_vjp.hpp>
#include <articulus/algorithm/configuration.hpp>
#include <articulus/algorithm/configuration_derivatives.hpp>
#include <articulus/algorithm/configuration_vjp.hpp>
#include <articulus/algorithm/crba.hpp>
#include <articulus/algorithm/frame_kinematics.hpp>
#include <articulus/algorithm/frame_kinematics_vjp.hpp>
#include <articulus/algorithm/inverse_mass_matrix.hpp>
#include <articulus/algorithm/inverse_mass_matvec.hpp>
#include <articulus/algorithm/mass_matvec.hpp>
#include <articulus/algorithm/mass_matvec_vjp.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>
#include <articulus/algorithm/simd/aba_derivatives.hpp>
#include <articulus/algorithm/simd/aba_vjp.hpp>
#include <articulus/algorithm/simd/center_of_mass.hpp>
#include <articulus/algorithm/simd/center_of_mass_vjp.hpp>
#include <articulus/algorithm/simd/configuration.hpp>
#include <articulus/algorithm/simd/configuration_derivatives.hpp>
#include <articulus/algorithm/simd/configuration_vjp.hpp>
#include <articulus/algorithm/simd/frame_kinematics.hpp>
#include <articulus/algorithm/simd/frame_kinematics_vjp.hpp>
#include <articulus/algorithm/simd/inverse_mass_matrix.hpp>
#include <articulus/algorithm/simd/inverse_mass_matvec.hpp>
#include <articulus/algorithm/simd/mass_matvec.hpp>
#include <articulus/algorithm/simd/mass_matvec_vjp.hpp>
#include <articulus/algorithm/simd/rnea_derivatives.hpp>
#include <articulus/algorithm/simd/rnea_vjp.hpp>
#include <articulus/math/constants.hpp>
#include <articulus/simd.hpp>

#include <cstddef>
#include <memory>
#include <string_view>
#include <vector>

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
#include <pinocchio/algorithm/aba-derivatives.hpp>
#include <pinocchio/algorithm/rnea-derivatives.hpp>
#endif

namespace articulus::benchmarks
{
    namespace
    {

        // The cotangent seeds and products' inputs of every robot (robot-major).
        // M-matvec-vjp takes x = da and Minv-matvec-vjp x = dtau, like the jvp family and CUDA.
        template <class T> struct Cotangents
        {
            Cotangents(int nv, int robots) :
                tau_bar(make_direction<T>(direction_tau_bar, nv, robots)),
                a_bar(make_direction<T>(direction_a_bar, nv, robots)),
                y_bar(make_direction<T>(direction_y_bar, nv, robots)),
                x_mvp(make_direction<T>(direction_da, nv, robots)),
                x_minv(make_direction<T>(direction_dtau, nv, robots))
            { }

            std::vector<T> tau_bar, a_bar, y_bar, x_mvp, x_minv;
        };

        // q_bar[i] = y_bar . (f(q + eps e_i) - f(q - eps e_i)) / (2 eps) for every robot:
        // `perturb(i, sign)` integrates q along coordinate i into q_plus/q_minus and
        // `product(sign)` evaluates f there into plus/minus.
        template <class T, class Perturb, class Product>
        void finite_difference_q_bar(int nv, int robots, const std::vector<T>& y_bar,
            const std::vector<T>& plus, const std::vector<T>& minus, std::vector<T>& q_bar,
            Perturb&& perturb, Product&& product)
        {
            const T eps = articulus::math::constants<T>::finite_difference_step;
            for (int i = 0; i < nv; ++i) {
                perturb(i, eps);
                product();
                for (int r = 0; r < robots; ++r) {
                    T dot = T(0);
                    for (int j = 0; j < nv; ++j) {
                        const std::size_t index = static_cast<std::size_t>(r) * nv + j;
                        dot += y_bar[index] * (plus[index] - minus[index]);
                    }
                    q_bar[static_cast<std::size_t>(r) * nv + i] = dot / (T(2) * eps);
                }
            }
        }

        template <class T>
        void cpu_rows(const Options& options, const Model<T>& model, const BatchState<T>& state)
        {
            const int nv = model.nv();
            const std::size_t n = static_cast<std::size_t>(nv);
            const RobotInputs<T> in = first_robot(model, state);
            const Cotangents<T> c(nv, 1);
            Workspace<T> workspace(model);
            VjpWorkspace<T> vjp(model);
            JvpWorkspace<T> jvp(model);
            DerivativeWorkspace<T> derivatives(model);
            std::vector<T> A(n * n), B(n * n), C(n * n), primal(n);
            std::vector<T> q_bar(n), v_bar(n), a_bar(n), dense_q_bar(n), dense_v_bar(n),
                dense_a_bar(n);

            compare_rows(
                options, "CPU", 1, "RNEA-vjp", "RNEA-deriv+CRBA+matvec^T", n, q_bar, dense_q_bar,
                [&] {
                    articulus::rnea_vjp(model, workspace, vjp, in.q.data(), in.v.data(),
                        in.a.data(), c.tau_bar.data(), primal.data(), q_bar.data(), v_bar.data(),
                        a_bar.data());
                },
                [&] {
                    articulus::rnea_derivatives(model, workspace, derivatives, in.q.data(),
                        in.v.data(), in.a.data(), A.data(), B.data());
                    articulus::crba(model, workspace, in.q.data(), C.data());
                    simd_matvec_transpose(A.data(), c.tau_bar.data(), dense_q_bar.data(), nv);
                    simd_matvec_transpose(B.data(), c.tau_bar.data(), dense_v_bar.data(), nv);
                    simd_matvec_transpose(C.data(), c.tau_bar.data(), dense_a_bar.data(), nv);
                },
                { { &q_bar, &dense_q_bar }, { &v_bar, &dense_v_bar }, { &a_bar, &dense_a_bar } });

            // ABA-vjp's cotangents: tau_bar (in a_bar), q_bar, v_bar.
            compare_rows(
                options, "CPU", 1, "ABA-vjp", "ABA-deriv+matvec^T", n, q_bar, dense_q_bar,
                [&] {
                    articulus::aba_vjp(model, workspace, vjp, in.q.data(), in.v.data(),
                        in.tau.data(), c.a_bar.data(), primal.data(), a_bar.data(), q_bar.data(),
                        v_bar.data());
                },
                [&] {
                    articulus::aba_derivatives(model, workspace, derivatives, in.q.data(),
                        in.v.data(), in.tau.data(), A.data(), B.data(), C.data(), primal.data());
                    simd_matvec_transpose(A.data(), c.a_bar.data(), dense_q_bar.data(), nv);
                    simd_matvec_transpose(B.data(), c.a_bar.data(), dense_v_bar.data(), nv);
                    simd_matvec_transpose(C.data(), c.a_bar.data(), dense_a_bar.data(), nv);
                },
                { { &q_bar, &dense_q_bar }, { &v_bar, &dense_v_bar }, { &a_bar, &dense_a_bar } });

            std::vector<T> unit(n, T(0)), q_plus(in.q.size()), q_minus(in.q.size()), plus(n),
                minus(n);
            const auto perturb = [&](int i, T eps) {
                unit[static_cast<std::size_t>(i)] = T(1);
                articulus::integrate(model, in.q.data(), unit.data(), eps, q_plus.data());
                articulus::integrate(model, in.q.data(), unit.data(), -eps, q_minus.data());
                unit[static_cast<std::size_t>(i)] = T(0);
            };
            const auto mvp_fd = [&] {
                articulus::crba(model, workspace, in.q.data(), C.data());
                simd_matvec(C.data(), c.y_bar.data(), dense_v_bar.data(), nv);
                finite_difference_q_bar(nv, 1, c.y_bar, plus, minus, dense_q_bar, perturb, [&] {
                    articulus::mass_matvec(
                        model, workspace, jvp, q_plus.data(), c.x_mvp.data(), plus.data());
                    articulus::mass_matvec(
                        model, workspace, jvp, q_minus.data(), c.x_mvp.data(), minus.data());
                });
            };
            compare_rows(options, "CPU", 1, "M-matvec-vjp", "CRBA+FD(2nv)+matvec", n, q_bar,
                dense_q_bar,
                [&] {
                    articulus::mass_matvec_vjp(model, workspace, vjp, in.q.data(), c.x_mvp.data(),
                        c.y_bar.data(), primal.data(), q_bar.data(), v_bar.data());
                },
                mvp_fd, { { &q_bar, &dense_q_bar }, { &v_bar, &dense_v_bar } });

            const auto minv_fd = [&] {
                articulus::inverse_mass_matrix(model, workspace, in.q.data(), C.data());
                simd_matvec(C.data(), c.y_bar.data(), dense_v_bar.data(), nv);
                finite_difference_q_bar(nv, 1, c.y_bar, plus, minus, dense_q_bar, perturb, [&] {
                    articulus::inverse_mass_matvec(
                        model, workspace, jvp, q_plus.data(), c.x_minv.data(), plus.data());
                    articulus::inverse_mass_matvec(
                        model, workspace, jvp, q_minus.data(), c.x_minv.data(), minus.data());
                });
            };
            compare_rows(options, "CPU", 1, "Minv-matvec-vjp", "Minv+FD(2nv)+matvec", n, q_bar,
                dense_q_bar,
                [&] {
                    articulus::inverse_mass_matvec_vjp(model, workspace, vjp, in.q.data(),
                        c.x_minv.data(), c.y_bar.data(), primal.data(), q_bar.data(), v_bar.data());
                },
                minv_fd, { { &q_bar, &dense_q_bar }, { &v_bar, &dense_v_bar } });
        }

        template <class T> struct VjpWorker
        {
            explicit VjpWorker(const Model<T>& model) : workspace(model), vjp(model) { }

            Workspace<T> workspace;
            VjpWorkspace<T> vjp;
        };

        // CPU-<N>T rows of RNEA-vjp, ABA-vjp, M-matvec-vjp and Minv-matvec-vjp, as the derivatives
        // family's CPU-<N>T rows: the scalar VJP of every robot, each with its own inputs and
        // cotangent, on --threads workers. A robot's slot holds its cotangents, q_bar first (the
        // checksum, as on the other backends), then the primal.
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
            const std::size_t slot = 4 * n;
            const RobotInputs<T> in = pack_robots(model, state, robots);
            const Cotangents<T> c(model.nv(), robots);
            std::vector<T> out(slot * static_cast<std::size_t>(robots));
            articulus::simd::detail::ThreadPool pool(report().threads());
            std::vector<std::unique_ptr<VjpWorker<T>>> workers;
            for (int worker = 0; worker < pool.thread_count(); ++worker) {
                workers.push_back(std::make_unique<VjpWorker<T>>(model));
            }
            const auto loop_row = [&](std::string_view algorithm, auto&& vjp) {
                host_row(
                    options, "CPU-loop", robots, "compute", algorithm,
                    [&] {
                        for_each_loop_robot(pool, robots, [&](int robot, int worker) {
                            const std::size_t r = static_cast<std::size_t>(robot);
                            vjp(*workers[static_cast<std::size_t>(worker)], r,
                                out.data() + r * slot);
                        });
                    },
                    [&] { return checksum_entries(out.data(), n); });
            };
            loop_row("RNEA-vjp", [&](VjpWorker<T>& w, std::size_t r, T* o) {
                articulus::rnea_vjp(model, w.workspace, w.vjp, in.q.data() + r * nq,
                    in.v.data() + r * n, in.a.data() + r * n, c.tau_bar.data() + r * n, o + 3 * n,
                    o, o + n, o + 2 * n);
            });
            // ABA-vjp's cotangents: q_bar, v_bar, tau_bar.
            loop_row("ABA-vjp", [&](VjpWorker<T>& w, std::size_t r, T* o) {
                articulus::aba_vjp(model, w.workspace, w.vjp, in.q.data() + r * nq,
                    in.v.data() + r * n, in.tau.data() + r * n, c.a_bar.data() + r * n, o + 3 * n,
                    o + 2 * n, o, o + n);
            });
            // The matvec VJPs' cotangents: q_bar, x_bar.
            loop_row("M-matvec-vjp", [&](VjpWorker<T>& w, std::size_t r, T* o) {
                articulus::mass_matvec_vjp(model, w.workspace, w.vjp, in.q.data() + r * nq,
                    c.x_mvp.data() + r * n, c.y_bar.data() + r * n, o + 2 * n, o, o + n);
            });
            loop_row("Minv-matvec-vjp", [&](VjpWorker<T>& w, std::size_t r, T* o) {
                articulus::inverse_mass_matvec_vjp(model, w.workspace, w.vjp, in.q.data() + r * nq,
                    c.x_minv.data() + r * n, c.y_bar.data() + r * n, o + 2 * n, o, o + n);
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
            const std::size_t count = static_cast<std::size_t>(nv);
            const Cotangents<T> c(nv, robots);
            articulus::simd::Workspace<T, Width> workspace(model, robots, options.threads);
            apply_parameter_mode(options, model, robots, workspace);
            const T* q = state.q.data();
            const T* v = state.v.data();
            std::vector<T> A(n2), B(n2), C(n2), primal(n);
            std::vector<T> q_bar(n), v_bar(n), a_bar(n), dense_q_bar(n), dense_v_bar(n),
                dense_a_bar(n);

            compare_rows(
                options, "SIMD", robots, "RNEA-vjp", "RNEA-deriv+CRBA+matvec^T", count, q_bar,
                dense_q_bar,
                [&] {
                    articulus::simd::rnea_vjp(model, workspace, q, v, state.a.data(),
                        c.tau_bar.data(), primal.data(), q_bar.data(), v_bar.data(), a_bar.data());
                },
                [&] {
                    articulus::simd::rnea_derivatives(
                        model, workspace, q, v, state.a.data(), A.data(), B.data());
                    articulus::simd::crba(model, workspace, q, C.data());
                    batched_matvec_transpose(
                        A.data(), c.tau_bar.data(), dense_q_bar.data(), nv, robots);
                    batched_matvec_transpose(
                        B.data(), c.tau_bar.data(), dense_v_bar.data(), nv, robots);
                    batched_matvec_transpose(
                        C.data(), c.tau_bar.data(), dense_a_bar.data(), nv, robots);
                },
                { { &q_bar, &dense_q_bar }, { &v_bar, &dense_v_bar }, { &a_bar, &dense_a_bar } });

            compare_rows(
                options, "SIMD", robots, "ABA-vjp", "ABA-deriv+matvec^T", count, q_bar, dense_q_bar,
                [&] {
                    articulus::simd::aba_vjp(model, workspace, q, v, state.tau.data(),
                        c.a_bar.data(), primal.data(), a_bar.data(), q_bar.data(), v_bar.data());
                },
                [&] {
                    articulus::simd::aba_derivatives(model, workspace, q, v, state.tau.data(),
                        A.data(), B.data(), C.data(), primal.data());
                    batched_matvec_transpose(
                        A.data(), c.a_bar.data(), dense_q_bar.data(), nv, robots);
                    batched_matvec_transpose(
                        B.data(), c.a_bar.data(), dense_v_bar.data(), nv, robots);
                    batched_matvec_transpose(
                        C.data(), c.a_bar.data(), dense_a_bar.data(), nv, robots);
                },
                { { &q_bar, &dense_q_bar }, { &v_bar, &dense_v_bar }, { &a_bar, &dense_a_bar } });

            std::vector<T> unit(n, T(0)), q_plus(state.q.size()), q_minus(state.q.size()), plus(n),
                minus(n);
            const auto perturb = [&](int i, T eps) {
                for (int r = 0; r < robots; ++r) {
                    unit[static_cast<std::size_t>(r) * nv + i] = T(1);
                }
                articulus::simd::integrate(model, workspace, q, unit.data(), eps, q_plus.data());
                articulus::simd::integrate(model, workspace, q, unit.data(), -eps, q_minus.data());
                for (int r = 0; r < robots; ++r) {
                    unit[static_cast<std::size_t>(r) * nv + i] = T(0);
                }
            };
            const auto mvp_fd = [&] {
                articulus::simd::crba(model, workspace, q, C.data());
                batched_matvec(C.data(), c.y_bar.data(), dense_v_bar.data(), nv, robots);
                finite_difference_q_bar(
                    nv, robots, c.y_bar, plus, minus, dense_q_bar, perturb, [&] {
                        articulus::simd::mass_matvec(
                            model, workspace, q_plus.data(), c.x_mvp.data(), plus.data());
                        articulus::simd::mass_matvec(
                            model, workspace, q_minus.data(), c.x_mvp.data(), minus.data());
                    });
            };
            compare_rows(options, "SIMD", robots, "M-matvec-vjp", "CRBA+FD(2nv)+matvec", count,
                q_bar, dense_q_bar,
                [&] {
                    articulus::simd::mass_matvec_vjp(model, workspace, q, c.x_mvp.data(),
                        c.y_bar.data(), primal.data(), q_bar.data(), v_bar.data());
                },
                mvp_fd, { { &q_bar, &dense_q_bar }, { &v_bar, &dense_v_bar } });

            const auto minv_fd = [&] {
                articulus::simd::inverse_mass_matrix(model, workspace, q, C.data());
                batched_matvec(C.data(), c.y_bar.data(), dense_v_bar.data(), nv, robots);
                finite_difference_q_bar(
                    nv, robots, c.y_bar, plus, minus, dense_q_bar, perturb, [&] {
                        articulus::simd::inverse_mass_matvec(
                            model, workspace, q_plus.data(), c.x_minv.data(), plus.data());
                        articulus::simd::inverse_mass_matvec(
                            model, workspace, q_minus.data(), c.x_minv.data(), minus.data());
                    });
            };
            compare_rows(options, "SIMD", robots, "Minv-matvec-vjp", "Minv+FD(2nv)+matvec", count,
                q_bar, dense_q_bar,
                [&] {
                    articulus::simd::inverse_mass_matvec_vjp(model, workspace, q, c.x_minv.data(),
                        c.y_bar.data(), primal.data(), q_bar.data(), v_bar.data());
                },
                minv_fd, { { &q_bar, &dense_q_bar }, { &v_bar, &dense_v_bar } });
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
            const Cotangents<double> c(model.nv(), 1);
            const Eigen::VectorXd tau_bar = to_pinocchio_tangent(model, pin_model, c.tau_bar);
            const Eigen::VectorXd a_bar = to_pinocchio_tangent(model, pin_model, c.a_bar);
            Eigen::VectorXd q_bar(pin_model.nv), v_bar(pin_model.nv), x_bar(pin_model.nv);
            const auto checksum = [&] { return checksum_matrix(q_bar); };

            pinocchio_row(
                options, "RNEA-deriv+CRBA+matvec^T",
                [&] {
                    pinocchio::computeRNEADerivatives(pin_model, data, in.q, in.v, in.a);
                    q_bar.noalias() = data.dtau_dq.transpose() * tau_bar;
                    v_bar.noalias() = data.dtau_dv.transpose() * tau_bar;
                    x_bar.noalias() = data.M.selfadjointView<Eigen::Upper>() * tau_bar;
                    return q_bar[0];
                },
                checksum);
            pinocchio_row(
                options, "ABA-deriv+matvec^T",
                [&] {
                    pinocchio::computeABADerivatives(pin_model, data, in.q, in.v, in.tau);
                    q_bar.noalias() = data.ddq_dq.transpose() * a_bar;
                    v_bar.noalias() = data.ddq_dv.transpose() * a_bar;
                    x_bar.noalias() = data.Minv.selfadjointView<Eigen::Upper>() * a_bar;
                    return q_bar[0];
                },
                checksum);

            // The same dense routes over a batch (Pinocchio-<N>T): the derivatives of every robot,
            // then its three cotangents into its slot (q_bar first). Every robot takes robot 0's
            // cotangent.
            const std::size_t n = static_cast<std::size_t>(pin_model.nv);
            using Out = Eigen::Map<Eigen::VectorXd>;
            pinocchio_loop_row(
                options, model, pin_model, state, "RNEA-deriv+CRBA+matvec^T", 3 * n,
                [&](pinocchio::Data& d, const PinocchioInputs& x) {
                    pinocchio::computeRNEADerivatives(pin_model, d, x.q, x.v, x.a);
                },
                [&](const pinocchio::Data& d, double* o) {
                    Out(o, pin_model.nv).noalias() = d.dtau_dq.transpose() * tau_bar;
                    Out(o + n, pin_model.nv).noalias() = d.dtau_dv.transpose() * tau_bar;
                    Out(o + 2 * n, pin_model.nv).noalias()
                        = d.M.selfadjointView<Eigen::Upper>() * tau_bar;
                },
                [&](const pinocchio::Data& d) {
                    return checksum_matrix(Eigen::VectorXd(d.dtau_dq.transpose() * tau_bar));
                });
            pinocchio_loop_row(
                options, model, pin_model, state, "ABA-deriv+matvec^T", 3 * n,
                [&](pinocchio::Data& d, const PinocchioInputs& x) {
                    pinocchio::computeABADerivatives(pin_model, d, x.q, x.v, x.tau);
                },
                [&](const pinocchio::Data& d, double* o) {
                    Out(o, pin_model.nv).noalias() = d.ddq_dq.transpose() * a_bar;
                    Out(o + n, pin_model.nv).noalias() = d.ddq_dv.transpose() * a_bar;
                    Out(o + 2 * n, pin_model.nv).noalias()
                        = d.Minv.selfadjointView<Eigen::Upper>() * a_bar;
                },
                [&](const pinocchio::Data& d) {
                    return checksum_matrix(Eigen::VectorXd(d.ddq_dq.transpose() * a_bar));
                });
        }
#endif

        // The frame's pose, velocity and acceleration together: one reverse pass over the tree.
        template <class T>
        void frame_rows(const Options& options, const Model<T>& model, const BatchState<T>& state,
            int frame, int body)
        {
            constexpr int Width = articulus::simd::native_width_v<T>;
            const std::size_t n = static_cast<std::size_t>(model.nv());
            const int nv = model.nv();
            const int robots = options.robots;
            const std::vector<T> bar = make_direction<T>(direction_tau_bar, 6, robots);
            std::vector<T> one_bar(6);
            for (std::size_t i = 0; i < 6; ++i) {
                one_bar[i] = bar[i];
            }
            const RobotInputs<T> in = first_robot(model, state);
            Workspace<T> workspace(model);
            VjpWorkspace<T> vjp(model);
            std::vector<T> q_bar(n), v_bar(n), a_bar(n);
            const auto compute = [&] {
                articulus::frame_kinematics_vjp(model, workspace, vjp, in.q.data(), in.v.data(),
                    in.a.data(), &frame, 1, one_bar.data(), one_bar.data(), one_bar.data(),
                    q_bar.data(), v_bar.data(), a_bar.data());
            };
            host_row(options, "CPU", 1, "compute", "Frame-vjp", compute,
                [&] { return checksum_entries(q_bar.data(), n); });

            articulus::simd::Workspace<T, Width> batch(model, robots, options.threads);
            apply_parameter_mode(options, model, robots, batch);
            std::vector<T> batch_q_bar(n * robots), batch_v_bar(n * robots),
                batch_a_bar(n * robots);
            const auto compute_batch = [&] {
                articulus::simd::frame_kinematics_vjp(model, batch, state.q.data(), state.v.data(),
                    state.a.data(), &frame, 1, bar.data(), bar.data(), bar.data(),
                    batch_q_bar.data(), batch_v_bar.data(), batch_a_bar.data());
            };
            host_row(options, "SIMD", robots, "compute", "Frame-vjp", compute_batch,
                [&] { return checksum_entries(batch_q_bar.data(), n); });

            const std::vector<T> jacobian_bar
                = make_direction<T>(direction_tau_bar, 6 * nv, robots);
            std::vector<T> one_jacobian_bar(n * 6);
            for (std::size_t i = 0; i < n * 6; ++i) {
                one_jacobian_bar[i] = jacobian_bar[i];
            }
            const auto compute_jacobian = [&] {
                articulus::frame_jacobian_vjp(
                    model, workspace, in.q.data(), frame, one_jacobian_bar.data(), q_bar.data());
            };
            host_row(options, "CPU", 1, "compute", "Frame-J-vjp", compute_jacobian,
                [&] { return checksum_entries(q_bar.data(), n); });
            const auto compute_jacobian_batch = [&] {
                articulus::simd::frame_jacobian_vjp(
                    model, batch, state.q.data(), frame, jacobian_bar.data(), batch_q_bar.data());
            };
            host_row(options, "SIMD", robots, "compute", "Frame-J-vjp", compute_jacobian_batch,
                [&] { return checksum_entries(batch_q_bar.data(), n); });

            const auto compute_body = [&] {
                articulus::body_jacobian_vjp(
                    model, workspace, in.q.data(), body, one_jacobian_bar.data(), q_bar.data());
            };
            host_row(options, "CPU", 1, "compute", "Body-J-vjp", compute_body,
                [&] { return checksum_entries(q_bar.data(), n); });
            const auto compute_body_batch = [&] {
                articulus::simd::body_jacobian_vjp(
                    model, batch, state.q.data(), body, jacobian_bar.data(), batch_q_bar.data());
            };
            host_row(options, "SIMD", robots, "compute", "Body-J-vjp", compute_body_batch,
                [&] { return checksum_entries(batch_q_bar.data(), n); });

            const std::vector<T> com_bar = make_direction<T>(direction_tau_bar, 3 * nv, robots);
            std::vector<T> one_com_bar(n * 3);
            for (std::size_t i = 0; i < n * 3; ++i) {
                one_com_bar[i] = com_bar[i];
            }
            const auto compute_com = [&] {
                articulus::center_of_mass_jacobian_vjp(
                    model, workspace, in.q.data(), one_com_bar.data(), q_bar.data());
            };
            host_row(options, "CPU", 1, "compute", "COM-J-vjp", compute_com,
                [&] { return checksum_entries(q_bar.data(), n); });
            const auto compute_com_batch = [&] {
                articulus::simd::center_of_mass_jacobian_vjp(
                    model, batch, state.q.data(), com_bar.data(), batch_q_bar.data());
            };
            host_row(options, "SIMD", robots, "compute", "COM-J-vjp", compute_com_batch,
                [&] { return checksum_entries(batch_q_bar.data(), n); });
        }

        // The cotangents of integrate(q, v, dt), difference(q, q1) and interpolate(q, q1, alpha)
        // for y_bar, q1 = integrate(q, v, 1), each against its block-diagonal Jacobians and a
        // transposed matvec.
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
            const Cotangents<T> c(nv, robots);
            const std::vector<T> moved = moved_configuration(model, state);
            const RobotInputs<T> in = first_robot(model, state);
            std::vector<T> q1(nq), bar(n);
            for (std::size_t i = 0; i < nq; ++i) {
                q1[i] = moved[i];
            }
            for (std::size_t i = 0; i < n; ++i) {
                bar[i] = c.y_bar[i];
            }
            std::vector<T> A(n * n), B(n * n), d(n), first(n), second(n), dense_first(n),
                dense_second(n);
            T alpha_bar { };

            compare_rows(
                options, "CPU", 1, "Integrate-vjp", "Integrate-deriv+matvec^T", n, first,
                dense_first,
                [&] {
                    articulus::integrate_vjp(model, in.q.data(), in.v.data(), dt, bar.data(),
                        first.data(), second.data());
                },
                [&] {
                    articulus::integrate_derivatives(
                        model, in.q.data(), in.v.data(), dt, A.data(), B.data());
                    simd_matvec_transpose(A.data(), bar.data(), dense_first.data(), nv);
                    simd_matvec_transpose(B.data(), bar.data(), dense_second.data(), nv);
                },
                { { &first, &dense_first }, { &second, &dense_second } });
            compare_rows(
                options, "CPU", 1, "Difference-vjp", "Difference-deriv+matvec^T", n, first,
                dense_first,
                [&] {
                    articulus::difference_vjp(
                        model, in.q.data(), q1.data(), bar.data(), first.data(), second.data());
                },
                [&] {
                    articulus::difference_derivatives(
                        model, in.q.data(), q1.data(), A.data(), B.data());
                    simd_matvec_transpose(A.data(), bar.data(), dense_first.data(), nv);
                    simd_matvec_transpose(B.data(), bar.data(), dense_second.data(), nv);
                },
                { { &first, &dense_first }, { &second, &dense_second } });
            compare_rows(
                options, "CPU", 1, "Interpolate-vjp", "Interpolate-deriv+matvec^T", n, first,
                dense_first,
                [&] {
                    articulus::interpolate_vjp(model, in.q.data(), q1.data(), alpha, bar.data(),
                        first.data(), second.data(), alpha_bar);
                },
                [&] {
                    articulus::interpolate_derivatives(
                        model, in.q.data(), q1.data(), alpha, A.data(), B.data(), d.data());
                    simd_matvec_transpose(A.data(), bar.data(), dense_first.data(), nv);
                    simd_matvec_transpose(B.data(), bar.data(), dense_second.data(), nv);
                },
                { { &first, &dense_first }, { &second, &dense_second } });

            const std::size_t count = n * static_cast<std::size_t>(robots);
            articulus::simd::Workspace<T, Width> workspace(model, robots, options.threads);
            apply_parameter_mode(options, model, robots, workspace);
            const T* q = state.q.data();
            std::vector<T> batch_A(count * n), batch_B(count * n), batch_d(count),
                batch_first(count), batch_second(count), batch_dense_first(count),
                batch_dense_second(count), batch_alpha_bar(static_cast<std::size_t>(robots));
            compare_rows(
                options, "SIMD", robots, "Integrate-vjp", "Integrate-deriv+matvec^T", n,
                batch_first, batch_dense_first,
                [&] {
                    articulus::simd::integrate_vjp(model, workspace, q, state.v.data(), dt,
                        c.y_bar.data(), batch_first.data(), batch_second.data());
                },
                [&] {
                    articulus::simd::integrate_derivatives(
                        model, workspace, q, state.v.data(), dt, batch_A.data(), batch_B.data());
                    batched_matvec_transpose(
                        batch_A.data(), c.y_bar.data(), batch_dense_first.data(), nv, robots);
                    batched_matvec_transpose(
                        batch_B.data(), c.y_bar.data(), batch_dense_second.data(), nv, robots);
                },
                { { &batch_first, &batch_dense_first }, { &batch_second, &batch_dense_second } });
            compare_rows(
                options, "SIMD", robots, "Difference-vjp", "Difference-deriv+matvec^T", n,
                batch_first, batch_dense_first,
                [&] {
                    articulus::simd::difference_vjp(model, workspace, q, moved.data(),
                        c.y_bar.data(), batch_first.data(), batch_second.data());
                },
                [&] {
                    articulus::simd::difference_derivatives(
                        model, workspace, q, moved.data(), batch_A.data(), batch_B.data());
                    batched_matvec_transpose(
                        batch_A.data(), c.y_bar.data(), batch_dense_first.data(), nv, robots);
                    batched_matvec_transpose(
                        batch_B.data(), c.y_bar.data(), batch_dense_second.data(), nv, robots);
                },
                { { &batch_first, &batch_dense_first }, { &batch_second, &batch_dense_second } });
            compare_rows(
                options, "SIMD", robots, "Interpolate-vjp", "Interpolate-deriv+matvec^T", n,
                batch_first, batch_dense_first,
                [&] {
                    articulus::simd::interpolate_vjp(model, workspace, q, moved.data(), alpha,
                        c.y_bar.data(), batch_first.data(), batch_second.data(),
                        batch_alpha_bar.data());
                },
                [&] {
                    articulus::simd::interpolate_derivatives(model, workspace, q, moved.data(),
                        alpha, batch_A.data(), batch_B.data(), batch_d.data());
                    batched_matvec_transpose(
                        batch_A.data(), c.y_bar.data(), batch_dense_first.data(), nv, robots);
                    batched_matvec_transpose(
                        batch_B.data(), c.y_bar.data(), batch_dense_second.data(), nv, robots);
                },
                { { &batch_first, &batch_dense_first }, { &batch_second, &batch_dense_second } });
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

    void run_vjp(const Options& options)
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
