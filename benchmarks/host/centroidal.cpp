// centroidal: the nonlinear effects, the Coriolis matrix, the centroidal quantities and their
// matrix-free products with their derivatives.
//
//   NLE, NLE-jvp, NLE-vjp                 C(q, v) v + g(q) and its derivatives in (q, v)
//   Gravity, Gravity-jvp, Gravity-vjp     g(q) and its derivatives in q
//   PE, KE, KE-grad                       the potential and kinetic energies, and the gradients of
//   T Coriolis                              the nv x nv matrix Coriolis-jvp, Coriolis-vjp its dense
//   derivatives in (q, v), one pass each Coriolis-mv, -tmv                     C x and C^T x,
//   without forming C Coriolis-mv-jvp, -mv-vjp, -tmv-jvp, -tmv-vjp   their derivatives in (q, v, x)
//   CMM, CMM-jvp, CMM-vjp                 centroidal momentum h and its derivatives in (q, v)
//   CMM-rate, CMM-rate-jvp, CMM-rate-vjp  dh/dt and its derivatives in (q, v, a)
//   AG, AG-tmv, AG-tmv-jvp, AG-tmv-vjp    the map, A_G^T f and its derivatives in (q, f)
//   AG-vjp                                the dense map's gradient in q, one pass
//                                         (A_G x is the CMM row at v = x)
//   dAG, dAG-mv, dAG-tmv                  the map's time variation and its products
//   dAG-mv-jvp, -mv-vjp, -tmv-jvp, -tmv-vjp   their derivatives in (q, v, x or f)
//   dAG-jvp, dAG-vjp                      the dense time variation's derivatives in (q, v)
//   Centroidal-deriv                      Pinocchio's computeCentroidalDynamicsDerivatives
//
// Pinocchio has the NLE, Gravity, PE, KE, Coriolis, CMM, CMM-rate, AG, dAG and Centroidal-deriv
// rows.
//
// With several --threads, CPU-<N>T runs AG, CMM, CMM-jvp, CMM-vjp and Centroidal-deriv over the
// batch, and Pinocchio-<N>T AG, CMM and Centroidal-deriv (rows.hpp loop_row; "compute" only),
// every robot's outputs written to its slots of batch arrays.

#include "families.hpp"
#include "rows.hpp"

#include "../support/checksum.hpp"
#include "../support/models.hpp"
#include "../support/pinocchio.hpp"
#include "../support/state.hpp"

#include <articulus/algorithm/centroidal_derivatives.hpp>
#include <articulus/algorithm/centroidal_jvp.hpp>
#include <articulus/algorithm/centroidal_vjp.hpp>
#include <articulus/algorithm/coriolis_jvp.hpp>
#include <articulus/algorithm/coriolis_vjp.hpp>
#include <articulus/algorithm/energy_jvp.hpp>
#include <articulus/algorithm/energy_vjp.hpp>
#include <articulus/algorithm/nonlinear_effects_jvp.hpp>
#include <articulus/algorithm/nonlinear_effects_vjp.hpp>
#include <articulus/algorithm/simd/centroidal_derivatives.hpp>
#include <articulus/algorithm/simd/centroidal_jvp.hpp>
#include <articulus/algorithm/simd/centroidal_vjp.hpp>
#include <articulus/algorithm/simd/coriolis_jvp.hpp>
#include <articulus/algorithm/simd/coriolis_vjp.hpp>
#include <articulus/algorithm/simd/energy_jvp.hpp>
#include <articulus/algorithm/simd/energy_vjp.hpp>
#include <articulus/algorithm/simd/nonlinear_effects_jvp.hpp>
#include <articulus/algorithm/simd/nonlinear_effects_vjp.hpp>
#include <articulus/simd.hpp>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <string_view>
#include <type_traits>
#include <vector>

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
#include <pinocchio/algorithm/centroidal-derivatives.hpp>
#include <pinocchio/algorithm/centroidal.hpp>
#include <pinocchio/algorithm/energy.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#endif

namespace articulus::benchmarks
{
    namespace
    {

        template <class T> std::vector<T> cotangent(std::size_t count)
        {
            std::vector<T> values(count);
            for (std::size_t i = 0; i < count; ++i) {
                values[i] = T(0.1) + T(0.07) * T(i % 11);
            }
            return values;
        }

        // cotangent's values of `entries` for every robot, robot-major: robot 0 gets what the
        // CPU rows use (whatever the batch size), so the rows of every backend compute the same
        // quantity.
        template <class T> std::vector<T> cotangent(std::size_t entries, std::size_t robots)
        {
            const std::vector<T> one = cotangent<T>(entries);
            std::vector<T> values(entries * robots);
            for (std::size_t robot = 0; robot < robots; ++robot) {
                std::copy(one.begin(), one.end(), values.begin() + robot * entries);
            }
            return values;
        }

        template <class T>
        void cpu_rows(const Options& options, const Model<T>& model, const BatchState<T>& state)
        {
            Workspace<T> ws(model);
            JvpWorkspace<T> jvp(model);
            VjpWorkspace<T> vjp(model);
            DerivativeWorkspace<T> derivatives(model);
            const RobotInputs<T> in = first_robot(model, state);
            const std::size_t nv = static_cast<std::size_t>(model.nv());
            const std::vector<T> dq = cotangent<T>(nv), dv = cotangent<T>(nv),
                                 bar = cotangent<T>(nv);
            const std::vector<T> f = cotangent<T>(6), df = cotangent<T>(6);
            std::vector<T> y(nv), dy(nv), q_bar(nv), v_bar(nv), x_bar(nv), h(6), dh(6);
            std::vector<T> C(nv * nv), A(nv * 6), dA(nv * 6), dA2(nv * 6), dA3(nv * 6);
            std::vector<T> dC(nv * nv);
            const std::vector<T> C_bar = cotangent<T>(nv * nv), map_bar = cotangent<T>(nv * 6);
            const auto row = [&](const char* algorithm, auto&& compute, const std::vector<T>& out) {
                host_row(options, "CPU", 1, "compute", algorithm, compute,
                    [&] { return checksum_all(out); });
            };
            const T* q = in.q.data();
            const T* v = in.v.data();
            const T* a = in.a.data();

            row("NLE", [&] { articulus::nonlinear_effects(model, ws, q, v, y.data()); }, y);
            row(
                "NLE-jvp",
                [&] {
                    articulus::nonlinear_effects_jvp(
                        model, ws, jvp, q, v, dq.data(), dv.data(), y.data(), dy.data());
                },
                dy);
            row(
                "NLE-vjp",
                [&] {
                    articulus::nonlinear_effects_vjp(
                        model, ws, vjp, q, v, bar.data(), y.data(), q_bar.data(), v_bar.data());
                },
                q_bar);
            row("Gravity", [&] { articulus::generalized_gravity(model, ws, q, y.data()); }, y);
            row(
                "Gravity-jvp",
                [&] {
                    articulus::generalized_gravity_jvp(
                        model, ws, q, dq.data(), y.data(), dy.data());
                },
                dy);
            row(
                "Gravity-vjp",
                [&] {
                    articulus::generalized_gravity_vjp(
                        model, ws, q, bar.data(), y.data(), q_bar.data());
                },
                q_bar);
            row("PE", [&] { h[0] = articulus::potential_energy(model, ws, q); }, h);
            row("KE", [&] { h[0] = articulus::kinetic_energy(model, ws, q, v); }, h);
            row(
                "KE-grad",
                [&] {
                    h[0] = articulus::kinetic_energy(model, ws, q, v, q_bar.data(), v_bar.data());
                },
                q_bar);
            row(
                "Coriolis",
                [&] { articulus::coriolis_matrix(model, ws, derivatives, q, v, C.data()); }, C);
            row(
                "Coriolis-jvp",
                [&] {
                    articulus::coriolis_matrix_jvp(
                        model, ws, derivatives, q, v, dq.data(), dv.data(), C.data(), dC.data());
                },
                dC);
            row(
                "Coriolis-vjp",
                [&] {
                    articulus::coriolis_matrix_vjp(
                        model, ws, derivatives, q, v, C_bar.data(), q_bar.data(), v_bar.data());
                },
                q_bar);
            row(
                "AG-vjp",
                [&] {
                    articulus::centroidal_map_vjp(
                        model, ws, derivatives, q, map_bar.data(), q_bar.data());
                },
                q_bar);
            row(
                "dAG-jvp",
                [&] {
                    articulus::centroidal_map_time_variation_jvp(
                        model, ws, derivatives, q, v, dq.data(), dv.data(), dA.data(), dA2.data());
                },
                dA2);
            row(
                "dAG-vjp",
                [&] {
                    articulus::centroidal_map_time_variation_vjp(
                        model, ws, derivatives, q, v, map_bar.data(), q_bar.data(), v_bar.data());
                },
                q_bar);
            row(
                "Coriolis-mv", [&] { articulus::coriolis_matvec(model, ws, q, v, a, y.data()); },
                y);
            row(
                "Coriolis-tmv",
                [&] { articulus::coriolis_transpose_matvec(model, ws, q, v, a, y.data()); }, y);
            row(
                "Coriolis-mv-jvp",
                [&] {
                    articulus::coriolis_matvec_jvp(model, ws, jvp, q, v, a, dq.data(), dv.data(),
                        dv.data(), y.data(), dy.data());
                },
                dy);
            row(
                "Coriolis-mv-vjp",
                [&] {
                    articulus::coriolis_matvec_vjp(model, ws, vjp, q, v, a, bar.data(), y.data(),
                        q_bar.data(), v_bar.data(), x_bar.data());
                },
                q_bar);
            row(
                "Coriolis-tmv-jvp",
                [&] {
                    articulus::coriolis_transpose_matvec_jvp(model, ws, jvp, q, v, a, dq.data(),
                        dv.data(), dv.data(), y.data(), dy.data());
                },
                dy);
            row(
                "Coriolis-tmv-vjp",
                [&] {
                    articulus::coriolis_transpose_matvec_vjp(model, ws, vjp, q, v, a, bar.data(),
                        y.data(), q_bar.data(), v_bar.data(), x_bar.data());
                },
                q_bar);
            row("CMM", [&] { articulus::centroidal_momentum(model, ws, q, v, h.data()); }, h);
            row(
                "CMM-jvp",
                [&] {
                    articulus::centroidal_momentum_jvp(
                        model, ws, jvp, q, v, dq.data(), dv.data(), h.data(), dh.data());
                },
                dh);
            row(
                "CMM-vjp",
                [&] {
                    articulus::centroidal_momentum_vjp(
                        model, ws, vjp, q, v, f.data(), q_bar.data(), v_bar.data(), h.data());
                },
                q_bar);
            row(
                "CMM-rate",
                [&] {
                    articulus::centroidal_momentum_time_variation(
                        model, ws, q, v, a, h.data(), dh.data());
                },
                dh);
            row(
                "CMM-rate-jvp",
                [&] {
                    articulus::centroidal_momentum_time_variation_jvp(model, ws, jvp, q, v, a,
                        dq.data(), dv.data(), dv.data(), h.data(), dh.data());
                },
                dh);
            row(
                "CMM-rate-vjp",
                [&] {
                    articulus::centroidal_momentum_time_variation_vjp(model, ws, vjp, q, v, a,
                        f.data(), q_bar.data(), v_bar.data(), x_bar.data(), h.data());
                },
                q_bar);
            row("AG", [&] { articulus::centroidal_map(model, ws, q, A.data()); }, A);
            row(
                "AG-tmv",
                [&] {
                    articulus::centroidal_map_transpose_matvec(model, ws, q, f.data(), y.data());
                },
                y);
            row(
                "AG-tmv-jvp",
                [&] {
                    articulus::centroidal_map_transpose_matvec_jvp(
                        model, ws, jvp, q, dq.data(), f.data(), df.data(), y.data(), dy.data());
                },
                dy);
            row(
                "AG-tmv-vjp",
                [&] {
                    articulus::centroidal_map_transpose_matvec_vjp(
                        model, ws, vjp, q, bar.data(), f.data(), y.data(), q_bar.data(), h.data());
                },
                q_bar);
            row(
                "dAG",
                [&] { articulus::centroidal_map_time_variation(model, ws, q, v, dA.data()); }, dA);
            row(
                "dAG-mv",
                [&] {
                    articulus::centroidal_map_time_variation_matvec(
                        model, ws, jvp, q, v, a, h.data());
                },
                h);
            row(
                "dAG-tmv",
                [&] {
                    articulus::centroidal_map_time_variation_transpose_matvec(
                        model, ws, q, v, f.data(), y.data());
                },
                y);
            row(
                "dAG-mv-jvp",
                [&] {
                    articulus::centroidal_map_time_variation_matvec_jvp(model, ws, jvp, q, v, a,
                        dq.data(), dv.data(), dv.data(), h.data(), dh.data());
                },
                dh);
            row(
                "dAG-mv-vjp",
                [&] {
                    articulus::centroidal_map_time_variation_matvec_vjp(model, ws, vjp, q, v, a,
                        f.data(), q_bar.data(), v_bar.data(), x_bar.data(), h.data());
                },
                q_bar);
            row(
                "dAG-tmv-jvp",
                [&] {
                    articulus::centroidal_map_time_variation_transpose_matvec_jvp(model, ws, jvp, q,
                        v, dq.data(), dv.data(), f.data(), df.data(), y.data(), dy.data());
                },
                dy);
            row(
                "dAG-tmv-vjp",
                [&] {
                    articulus::centroidal_map_time_variation_transpose_matvec_vjp(model, ws, vjp, q,
                        v, bar.data(), f.data(), y.data(), q_bar.data(), v_bar.data(), h.data());
                },
                q_bar);
            row(
                "Centroidal-deriv",
                [&] {
                    articulus::centroidal_dynamics_derivatives(
                        model, ws, q, v, a, dA.data(), dA2.data(), dA3.data(), A.data());
                },
                dA2);
        }

        template <class T> struct CentroidalWorker
        {
            explicit CentroidalWorker(const Model<T>& model) : ws(model), jvp(model), vjp(model) { }

            Workspace<T> ws;
            JvpWorkspace<T> jvp;
            VjpWorkspace<T> vjp;
        };

        // CPU-<N>T rows of the centroidal map, the momentum, its products and the dense
        // derivatives: every robot's outputs go to its slots of batch arrays. Every robot takes
        // the CPU rows' tangents and cotangent.
        template <class T>
        void cpu_loop_rows(
            const Options& options, const Model<T>& model, const BatchState<T>& state)
        {
            if (!wants_loops("CPU-loop")
                || !wants_any({ "AG", "CMM", "CMM-jvp", "CMM-vjp", "Centroidal-deriv" })) {
                return;
            }
            const int robots = options.robots;
            const std::size_t count = static_cast<std::size_t>(robots);
            const std::size_t nq = static_cast<std::size_t>(model.nq());
            const std::size_t nv = static_cast<std::size_t>(model.nv());
            const RobotInputs<T> in = pack_robots(model, state, robots);
            const std::vector<T> dq = cotangent<T>(nv), dv = cotangent<T>(nv), f = cotangent<T>(6);
            std::vector<T> A(nv * 6 * count), dA(A), dA2(A), dA3(A);
            std::vector<T> h(6 * count), dh(6 * count), q_bar(nv * count), v_bar(nv * count);
            const auto slot = [&](std::vector<T>& values, int r, std::size_t size) {
                return values.data() + static_cast<std::size_t>(r) * size;
            };
            const auto loop = [&](std::string_view algorithm, auto&& job, const std::vector<T>& out,
                                  std::size_t size) {
                loop_row(
                    options, "CPU-loop", algorithm,
                    [&] { return std::make_unique<CentroidalWorker<T>>(model); },
                    [&](CentroidalWorker<T>& w, int r) {
                        const std::size_t i = static_cast<std::size_t>(r);
                        job(w, r, in.q.data() + i * nq, in.v.data() + i * nv, in.a.data() + i * nv);
                    },
                    [&] { return checksum_entries(out.data(), size); });
            };
            loop(
                "AG",
                [&](CentroidalWorker<T>& w, int r, const T* q, const T*, const T*) {
                    articulus::centroidal_map(model, w.ws, q, slot(A, r, 6 * nv));
                },
                A, 6 * nv);
            loop(
                "CMM",
                [&](CentroidalWorker<T>& w, int r, const T* q, const T* v, const T*) {
                    articulus::centroidal_momentum(model, w.ws, q, v, slot(h, r, 6));
                },
                h, 6);
            loop(
                "CMM-jvp",
                [&](CentroidalWorker<T>& w, int r, const T* q, const T* v, const T*) {
                    articulus::centroidal_momentum_jvp(model, w.ws, w.jvp, q, v, dq.data(),
                        dv.data(), slot(h, r, 6), slot(dh, r, 6));
                },
                dh, 6);
            loop(
                "CMM-vjp",
                [&](CentroidalWorker<T>& w, int r, const T* q, const T* v, const T*) {
                    articulus::centroidal_momentum_vjp(model, w.ws, w.vjp, q, v, f.data(),
                        slot(q_bar, r, nv), slot(v_bar, r, nv), slot(h, r, 6));
                },
                q_bar, nv);
            loop(
                "Centroidal-deriv",
                [&](CentroidalWorker<T>& w, int r, const T* q, const T* v, const T* a) {
                    articulus::centroidal_dynamics_derivatives(model, w.ws, q, v, a,
                        slot(dA, r, 6 * nv), slot(dA2, r, 6 * nv), slot(dA3, r, 6 * nv),
                        slot(A, r, 6 * nv));
                },
                dA2, 6 * nv);
        }

        template <class T>
        void simd_rows(const Options& options, const Model<T>& model, const BatchState<T>& state)
        {
            if (!report().wants_backend("SIMD")) {
                return;
            }
            constexpr int Width = articulus::simd::native_width_v<T>;
            namespace simd = articulus::simd;
            const int robots = options.robots;
            const std::size_t count = static_cast<std::size_t>(robots);
            const std::size_t nv = static_cast<std::size_t>(model.nv());
            simd::Workspace<T, Width> ws(model, robots, options.threads);
            apply_parameter_mode(options, model, robots, ws);
            const std::vector<T> dq = cotangent<T>(nv, count), dv = cotangent<T>(nv, count),
                                 bar = cotangent<T>(nv, count), f = cotangent<T>(6, count),
                                 df = cotangent<T>(6, count);
            std::vector<T> y(nv * count), dy(y), q_bar(y), v_bar(y), x_bar(y), h(6 * count), dh(h);
            std::vector<T> C(nv * nv * count), A(nv * 6 * count), dA(A), dA2(A), dA3(A), dC(C);
            const std::vector<T> C_bar = cotangent<T>(nv * nv, count),
                                 map_bar = cotangent<T>(nv * 6, count);
            const T* q = state.q.data();
            const T* v = state.v.data();
            const T* a = state.a.data();
            const auto row = [&](const char* algorithm, auto&& compute, const std::vector<T>& out,
                                 std::size_t entries) {
                host_row(options, "SIMD", robots, "compute", algorithm, compute,
                    [&, entries] { return checksum_entries(out.data(), entries); });
            };

            row("NLE", [&] { simd::nonlinear_effects(model, ws, q, v, y.data()); }, y, nv);
            row(
                "NLE-jvp",
                [&] {
                    simd::nonlinear_effects_jvp(
                        model, ws, q, v, dq.data(), dv.data(), y.data(), dy.data());
                },
                dy, nv);
            row(
                "NLE-vjp",
                [&] {
                    simd::nonlinear_effects_vjp(
                        model, ws, q, v, bar.data(), y.data(), q_bar.data(), v_bar.data());
                },
                q_bar, nv);
            row("Gravity", [&] { simd::generalized_gravity(model, ws, q, y.data()); }, y, nv);
            row(
                "Gravity-jvp",
                [&] {
                    simd::generalized_gravity_jvp(model, ws, q, dq.data(), y.data(), dy.data());
                },
                dy, nv);
            row(
                "Gravity-vjp",
                [&] {
                    simd::generalized_gravity_vjp(model, ws, q, bar.data(), y.data(), q_bar.data());
                },
                q_bar, nv);
            row("PE", [&] { simd::potential_energy(model, ws, q, h.data()); }, h, 1);
            row("KE", [&] { simd::kinetic_energy(model, ws, q, v, h.data()); }, h, 1);
            row(
                "KE-grad",
                [&] {
                    simd::kinetic_energy(model, ws, q, v, h.data(), q_bar.data(), v_bar.data());
                },
                q_bar, nv);
            row("Coriolis", [&] { simd::coriolis_matrix(model, ws, q, v, C.data()); }, C, nv * nv);
            row(
                "Coriolis-jvp",
                [&] {
                    simd::coriolis_matrix_jvp(
                        model, ws, q, v, dq.data(), dv.data(), C.data(), dC.data());
                },
                dC, nv * nv);
            row(
                "Coriolis-vjp",
                [&] {
                    simd::coriolis_matrix_vjp(
                        model, ws, q, v, C_bar.data(), q_bar.data(), v_bar.data());
                },
                q_bar, nv);
            row(
                "AG-vjp",
                [&] { simd::centroidal_map_vjp(model, ws, q, map_bar.data(), q_bar.data()); },
                q_bar, nv);
            row(
                "dAG-jvp",
                [&] {
                    simd::centroidal_map_time_variation_jvp(
                        model, ws, q, v, dq.data(), dv.data(), dA.data(), dA2.data());
                },
                dA2, nv * 6);
            row(
                "dAG-vjp",
                [&] {
                    simd::centroidal_map_time_variation_vjp(
                        model, ws, q, v, map_bar.data(), q_bar.data(), v_bar.data());
                },
                q_bar, nv);
            row("Coriolis-mv", [&] { simd::coriolis_matvec(model, ws, q, v, a, y.data()); }, y, nv);
            row(
                "Coriolis-tmv",
                [&] { simd::coriolis_transpose_matvec(model, ws, q, v, a, y.data()); }, y, nv);
            row(
                "Coriolis-mv-jvp",
                [&] {
                    simd::coriolis_matvec_jvp(
                        model, ws, q, v, a, dq.data(), dv.data(), dv.data(), y.data(), dy.data());
                },
                dy, nv);
            row(
                "Coriolis-mv-vjp",
                [&] {
                    simd::coriolis_matvec_vjp(model, ws, q, v, a, bar.data(), y.data(),
                        q_bar.data(), v_bar.data(), x_bar.data());
                },
                q_bar, nv);
            row(
                "Coriolis-tmv-jvp",
                [&] {
                    simd::coriolis_transpose_matvec_jvp(
                        model, ws, q, v, a, dq.data(), dv.data(), dv.data(), y.data(), dy.data());
                },
                dy, nv);
            row(
                "Coriolis-tmv-vjp",
                [&] {
                    simd::coriolis_transpose_matvec_vjp(model, ws, q, v, a, bar.data(), y.data(),
                        q_bar.data(), v_bar.data(), x_bar.data());
                },
                q_bar, nv);
            row("CMM", [&] { simd::centroidal_momentum(model, ws, q, v, h.data()); }, h, 6);
            row(
                "CMM-jvp",
                [&] {
                    simd::centroidal_momentum_jvp(
                        model, ws, q, v, dq.data(), dv.data(), h.data(), dh.data());
                },
                dh, 6);
            row(
                "CMM-vjp",
                [&] {
                    simd::centroidal_momentum_vjp(
                        model, ws, q, v, f.data(), q_bar.data(), v_bar.data(), h.data());
                },
                q_bar, nv);
            row(
                "CMM-rate",
                [&] {
                    simd::centroidal_momentum_time_variation(
                        model, ws, q, v, a, h.data(), dh.data());
                },
                dh, 6);
            row(
                "CMM-rate-jvp",
                [&] {
                    simd::centroidal_momentum_time_variation_jvp(
                        model, ws, q, v, a, dq.data(), dv.data(), dv.data(), h.data(), dh.data());
                },
                dh, 6);
            row(
                "CMM-rate-vjp",
                [&] {
                    simd::centroidal_momentum_time_variation_vjp(model, ws, q, v, a, f.data(),
                        q_bar.data(), v_bar.data(), x_bar.data(), h.data());
                },
                q_bar, nv);
            row("AG", [&] { simd::centroidal_map(model, ws, q, A.data()); }, A, nv * 6);
            row(
                "AG-tmv",
                [&] { simd::centroidal_map_transpose_matvec(model, ws, q, f.data(), y.data()); }, y,
                nv);
            row(
                "AG-tmv-jvp",
                [&] {
                    simd::centroidal_map_transpose_matvec_jvp(
                        model, ws, q, dq.data(), f.data(), df.data(), y.data(), dy.data());
                },
                dy, nv);
            row(
                "AG-tmv-vjp",
                [&] {
                    simd::centroidal_map_transpose_matvec_vjp(
                        model, ws, q, bar.data(), f.data(), y.data(), q_bar.data(), h.data());
                },
                q_bar, nv);
            row(
                "dAG", [&] { simd::centroidal_map_time_variation(model, ws, q, v, dA.data()); }, dA,
                nv * 6);
            row(
                "dAG-mv",
                [&] { simd::centroidal_map_time_variation_matvec(model, ws, q, v, a, h.data()); },
                h, 6);
            row(
                "dAG-tmv",
                [&] {
                    simd::centroidal_map_time_variation_transpose_matvec(
                        model, ws, q, v, f.data(), y.data());
                },
                y, nv);
            row(
                "dAG-mv-jvp",
                [&] {
                    simd::centroidal_map_time_variation_matvec_jvp(
                        model, ws, q, v, a, dq.data(), dv.data(), dv.data(), h.data(), dh.data());
                },
                dh, 6);
            row(
                "dAG-mv-vjp",
                [&] {
                    simd::centroidal_map_time_variation_matvec_vjp(model, ws, q, v, a, f.data(),
                        q_bar.data(), v_bar.data(), x_bar.data(), h.data());
                },
                q_bar, nv);
            row(
                "dAG-tmv-jvp",
                [&] {
                    simd::centroidal_map_time_variation_transpose_matvec_jvp(model, ws, q, v,
                        dq.data(), dv.data(), f.data(), df.data(), y.data(), dy.data());
                },
                dy, nv);
            row(
                "dAG-tmv-vjp",
                [&] {
                    simd::centroidal_map_time_variation_transpose_matvec_vjp(model, ws, q, v,
                        bar.data(), f.data(), y.data(), q_bar.data(), v_bar.data(), h.data());
                },
                q_bar, nv);
            row(
                "Centroidal-deriv",
                [&] {
                    simd::centroidal_dynamics_derivatives(
                        model, ws, q, v, a, dA.data(), dA2.data(), dA3.data(), A.data());
                },
                dA2, nv * 6);
        }

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
        void pinocchio_rows(const Options& options, const ModelSpec& spec,
            const Model<double>& model, const BatchState<double>& state)
        {
            const pinocchio::Model pin_model = make_pinocchio_model(spec);
            check_pinocchio_dimensions(model, pin_model, spec.name);
            pinocchio::Data data(pin_model);
            const PinocchioInputs in = pinocchio_inputs(model, pin_model, state);
            Eigen::MatrixXd dh_dq(6, pin_model.nv), dhdot_dq(6, pin_model.nv),
                dhdot_dv(6, pin_model.nv), dhdot_da(6, pin_model.nv);

            pinocchio_row(
                options, "NLE", [&] { pinocchio::nonLinearEffects(pin_model, data, in.q, in.v); },
                [&] { return checksum_matrix(data.nle); });
            pinocchio_row(
                options, "Gravity",
                [&] { pinocchio::computeGeneralizedGravity(pin_model, data, in.q); },
                [&] { return checksum_matrix(data.g); });
            double energy = 0.0;
            pinocchio_row(
                options, "PE",
                [&] { energy = pinocchio::computePotentialEnergy(pin_model, data, in.q); },
                [&] { return checksum_matrix(Eigen::VectorXd::Constant(1, energy)); });
            pinocchio_row(
                options, "KE",
                [&] { energy = pinocchio::computeKineticEnergy(pin_model, data, in.q, in.v); },
                [&] { return checksum_matrix(Eigen::VectorXd::Constant(1, energy)); });
            pinocchio_row(
                options, "Coriolis",
                [&] { pinocchio::computeCoriolisMatrix(pin_model, data, in.q, in.v); },
                [&] { return checksum_matrix(data.C); });
            pinocchio_row(
                options, "CMM",
                [&] { pinocchio::computeCentroidalMomentum(pin_model, data, in.q, in.v); },
                [&] { return checksum_matrix(data.hg.toVector()); });
            pinocchio_row(
                options, "CMM-rate",
                [&] {
                    pinocchio::computeCentroidalMomentumTimeVariation(
                        pin_model, data, in.q, in.v, in.a);
                },
                [&] { return checksum_matrix(data.dhg.toVector()); });
            pinocchio_row(
                options, "AG", [&] { pinocchio::computeCentroidalMap(pin_model, data, in.q); },
                [&] { return checksum_matrix(data.Ag); });
            if (report().wants("dAG")) {
                // computeCentroidalMapTimeVariation reads data.vcom[0]; populate it so dAG runs
                // standalone even when CMM is filtered out.
                pinocchio::computeCentroidalMomentum(pin_model, data, in.q, in.v);
            }
            pinocchio_row(
                options, "dAG",
                [&] { pinocchio::computeCentroidalMapTimeVariation(pin_model, data, in.q, in.v); },
                [&] { return checksum_matrix(data.dAg); });
            pinocchio_row(
                options, "Centroidal-deriv",
                [&] {
                    pinocchio::computeCentroidalDynamicsDerivatives(
                        pin_model, data, in.q, in.v, in.a, dh_dq, dhdot_dq, dhdot_dv, dhdot_da);
                },
                [&] { return checksum_matrix(dhdot_dq); });
        }

        void pinocchio_loop_rows(const Options& options, const ModelSpec& spec,
            const Model<double>& model, const BatchState<double>& state)
        {
            if (!wants_loops("Pinocchio-loop") || !wants_any({ "AG", "CMM", "Centroidal-deriv" })) {
                return;
            }
            const pinocchio::Model pin_model = make_pinocchio_model(spec);
            check_pinocchio_dimensions(model, pin_model, spec.name);
            const int robots = options.robots;
            const std::size_t count = static_cast<std::size_t>(robots);
            const std::size_t nv = static_cast<std::size_t>(pin_model.nv);
            const PinocchioBatchInputs in = pinocchio_batch_inputs(model, pin_model, state, robots);
            std::vector<double> dh_dq(6 * nv * count), dhdot_dq(dh_dq), dhdot_dv(dh_dq),
                dhdot_da(dh_dq);
            using Block = Eigen::Map<Eigen::Matrix<double, 6, Eigen::Dynamic>>;
            const auto slot = [&](std::vector<double>& values, int r) {
                return Block(values.data() + static_cast<std::size_t>(r) * 6 * nv, 6, pin_model.nv);
            };
            loop_row(
                options, "Pinocchio-loop", "Centroidal-deriv",
                [&] { return std::make_unique<pinocchio::Data>(pin_model); },
                [&](pinocchio::Data& d, int r) {
                    const auto x = in[r];
                    Block a = slot(dh_dq, r), b = slot(dhdot_dq, r), c = slot(dhdot_dv, r),
                          e = slot(dhdot_da, r);
                    pinocchio::computeCentroidalDynamicsDerivatives(
                        pin_model, d, x.q, x.v, x.a, a, b, c, e);
                },
                [&] { return checksum_entries(dhdot_dq.data(), 6 * nv); });
            std::vector<double> ag(6 * nv * count), hg(6 * count);
            loop_row(
                options, "Pinocchio-loop", "AG",
                [&] { return std::make_unique<pinocchio::Data>(pin_model); },
                [&](pinocchio::Data& d, int r) {
                    pinocchio::computeCentroidalMap(pin_model, d, in.q.col(r));
                    slot(ag, r) = d.Ag;
                },
                [&] { return checksum_entries(ag.data(), 6 * nv); });
            loop_row(
                options, "Pinocchio-loop", "CMM",
                [&] { return std::make_unique<pinocchio::Data>(pin_model); },
                [&](pinocchio::Data& d, int r) {
                    const auto x = in[r];
                    pinocchio::computeCentroidalMomentum(pin_model, d, x.q, x.v);
                    Eigen::Map<Eigen::Matrix<double, 6, 1>>(
                        hg.data() + 6 * static_cast<std::size_t>(r)) = d.hg.toVector();
                },
                [&] { return checksum_entries(hg.data(), 6); });
        }
#endif

        template <class T>
        void run_model(const Options& options, const ModelSpec& spec,
            const Model<double>& model_double, std::string_view pose)
        {
            const Model<T> model = model_double.template cast<T>();
            const BatchState<T> state = make_state(model, options.robots, pose);
            cpu_rows(options, model, state);
            cpu_loop_rows(options, model, state);
            simd_rows(options, model, state);
#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
            if constexpr (std::is_same_v<T, double>) {
                if (want_pinocchio_rows<T>(options)) {
                    pinocchio_rows(options, spec, model, state);
                    pinocchio_loop_rows(options, spec, model, state);
                }
            }
#else
            (void)spec;
#endif
        }

    } // namespace

    void run_centroidal(const Options& options)
    {
        for_each_precision(options, [&](auto tag) {
            using T = typename decltype(tag)::type;
            for_each_model_pose(options,
                [&](const ModelSpec& spec, const Model<double>& model, const KinematicsTargets&,
                    std::string_view pose) { run_model<T>(options, spec, model, pose); });
        });
    }

} // namespace articulus::benchmarks
