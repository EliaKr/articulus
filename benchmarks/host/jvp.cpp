// jvp: the matrix-free forward-mode products, each against its dense baseline (assemble the
// Jacobian, then multiply) on the same backend:
//
//   RNEA-jvp   dtau = dtau/dq dq + dtau/dv dv + M da   vs RNEA-deriv+CRBA+matvec
//   CRBA-jvp   M(q) x                                  vs CRBA+matvec
//   ABA-jvp    da = da/dq dq + da/dv dv + M^-1 dtau    vs ABA-deriv+matvec
//   Minv-jvp   M(q)^-1 x                               vs Minv+matvec
//
// Pinocchio has no matrix-free products; its rows are the dense baselines.

#include "families.hpp"
#include "matvec.hpp"
#include "products.hpp"

#include "../support/models.hpp"
#include "../support/pinocchio.hpp"
#include "../support/state.hpp"

#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/crba.hpp>
#include <articulus/algorithm/crba_derivatives.hpp>
#include <articulus/algorithm/crba_jvp.hpp>
#include <articulus/algorithm/crba_mvp.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/simd/aba_derivatives.hpp>
#include <articulus/algorithm/simd/aba_jvp.hpp>
#include <articulus/algorithm/simd/crba_derivatives.hpp>
#include <articulus/algorithm/simd/crba_jvp.hpp>
#include <articulus/algorithm/simd/crba_mvp.hpp>
#include <articulus/algorithm/simd/rnea_derivatives.hpp>
#include <articulus/algorithm/simd/rnea_jvp.hpp>
#include <articulus/simd.hpp>

#include <cstddef>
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

        // The tangent directions of every robot (robot-fastest). CRBA-jvp multiplies `da`,
        // Minv-jvp multiplies `dtau`, like the CUDA rows.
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
                options, "CPU", 1, "CRBA-jvp", "CRBA+matvec", n, fast, dense,
                [&] {
                    articulus::crba_mvp(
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
                options, "CPU", 1, "Minv-jvp", "Minv+matvec", n, fast, dense,
                [&] {
                    articulus::crba_jvp(
                        model, workspace, jvp, in.q.data(), t.dtau.data(), fast.data());
                },
                [&] {
                    articulus::crba_derivatives(model, workspace, in.q.data(), C.data());
                    simd_matvec(C.data(), t.dtau.data(), dense.data(), nv);
                },
                { { &fast, &dense } });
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
                    batched_matvec<T, Width>(A.data(), t.dq.data(), y1.data(), nv, robots);
                    batched_matvec<T, Width>(B.data(), t.dv.data(), y2.data(), nv, robots);
                    batched_matvec<T, Width>(C.data(), t.da.data(), y3.data(), nv, robots);
                    sum3();
                },
                { { &fast, &dense } });

            compare_rows(
                options, "SIMD", robots, "CRBA-jvp", "CRBA+matvec", static_cast<std::size_t>(nv),
                fast, dense,
                [&] { articulus::simd::crba_mvp(model, workspace, q, t.da.data(), fast.data()); },
                [&] {
                    articulus::simd::crba(model, workspace, q, C.data());
                    batched_matvec<T, Width>(C.data(), t.da.data(), dense.data(), nv, robots);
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
                    batched_matvec<T, Width>(A.data(), t.dq.data(), y1.data(), nv, robots);
                    batched_matvec<T, Width>(B.data(), t.dv.data(), y2.data(), nv, robots);
                    batched_matvec<T, Width>(C.data(), t.dtau.data(), y3.data(), nv, robots);
                    sum3();
                },
                { { &fast, &dense } });

            compare_rows(
                options, "SIMD", robots, "Minv-jvp", "Minv+matvec", static_cast<std::size_t>(nv),
                fast, dense,
                [&] { articulus::simd::crba_jvp(model, workspace, q, t.dtau.data(), fast.data()); },
                [&] {
                    articulus::simd::crba_derivatives(model, workspace, q, C.data());
                    batched_matvec<T, Width>(C.data(), t.dtau.data(), dense.data(), nv, robots);
                },
                { { &fast, &dense } });
        }

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
        void pinocchio_rows(const Options& options, const ModelSpec& spec,
            const Model<double>& model, const BatchState<double>& state)
        {
            const pinocchio::Model pin_model
                = make_pinocchio_model(spec, options.free_floating_base);
            check_pinocchio_dimensions(model, pin_model, spec.name);
            pinocchio::Data data(pin_model);
            const PinocchioInputs in = pinocchio_inputs(model, pin_model, state);
            const Tangents<double> t(model.nv(), 1);
            const Eigen::VectorXd dq = to_pinocchio_tangent(model, pin_model, t.dq, 1);
            const Eigen::VectorXd dv = to_pinocchio_tangent(model, pin_model, t.dv, 1);
            const Eigen::VectorXd da = to_pinocchio_tangent(model, pin_model, t.da, 1);
            const Eigen::VectorXd dtau = to_pinocchio_tangent(model, pin_model, t.dtau, 1);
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
        }
#endif

        template <class T>
        void run_model(const Options& options, const ModelSpec& spec,
            const Model<double>& model_double, std::string_view pose)
        {
            const Model<T> model = model_double.template cast<T>();
            const BatchState<T> state = make_state(model, options.robots, pose);
            cpu_rows(options, model, state);
            simd_rows(options, model, state);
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
                [&](const ModelSpec& spec, const Model<double>& model, const KinematicsTargets&,
                    std::string_view pose) { run_model<T>(options, spec, model, pose); });
        });
    }

} // namespace articulus::benchmarks
