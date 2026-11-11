#pragma once

// The oracle of the batched Coriolis and centroidal tests: every product of every robot from the
// scalar routines, each robot on a model of its own. Results are keyed by name and robot-major,
// `values[robot * entries + entry]`, whichever layout a backend returned them in.

#include <articulus/algorithm/centroidal_derivatives.hpp>
#include <articulus/algorithm/centroidal_jvp.hpp>
#include <articulus/algorithm/centroidal_vjp.hpp>
#include <articulus/algorithm/coriolis_jvp.hpp>
#include <articulus/algorithm/coriolis_vjp.hpp>
#include <articulus/algorithm/energy_jvp.hpp>
#include <articulus/algorithm/energy_vjp.hpp>
#include <articulus/algorithm/nonlinear_effects_jvp.hpp>
#include <articulus/algorithm/nonlinear_effects_vjp.hpp>
#include <articulus/articulus.hpp>

#include <cstddef>
#include <map>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include "assertions.hpp"

namespace articulus_test::product_parity
{

    template <class T> using Results = std::map<std::string, std::vector<T>>;

    template <class T> T tolerance_of() { return std::is_same_v<T, float> ? T(4e-3) : T(1e-10); }

    // Robot-major inputs.
    template <class T> struct Inputs
    {
        int batch;
        int nq;
        int nv;
        std::vector<T> q, v, a, x, dq, dv, dx, da, y_bar;
        std::vector<T> f, df, bar6;
        // Cotangents of the dense C (nv x nv), A_G and dA_G (6 x nv), and I_G (6 x 6).
        std::vector<T> matrix_bar, map_bar, rate_bar, inertia_bar;

        Inputs(const articulus::Model<T>& model, int batch_size, unsigned seed) :
            batch(batch_size), nq(model.nq()), nv(model.nv())
        {
            std::mt19937_64 rng(seed);
            std::uniform_real_distribution<double> uniform(-1.0, 1.0);
            const std::size_t robots = static_cast<std::size_t>(batch);
            q.resize(robots * nq);
            for (std::size_t robot = 0; robot < robots; ++robot) {
                articulus::random_configuration(model, rng, q.data() + robot * nq);
            }
            for (auto* values : { &v, &a, &x, &dq, &dv, &dx, &da, &y_bar }) {
                values->resize(robots * nv);
                for (T& value : *values) {
                    value = static_cast<T>(uniform(rng));
                }
            }
            for (auto* values : { &f, &df, &bar6 }) {
                values->resize(robots * 6);
                for (T& value : *values) {
                    value = static_cast<T>(uniform(rng));
                }
            }
            matrix_bar.resize(robots * nv * nv);
            map_bar.resize(robots * nv * 6);
            rate_bar.resize(robots * nv * 6);
            inertia_bar.resize(robots * 36);
            for (auto* values : { &matrix_bar, &map_bar, &rate_bar, &inertia_bar }) {
                for (T& value : *values) {
                    value = static_cast<T>(uniform(rng));
                }
            }
        }
    };

    // array[robot * entries + entry] from array[entry * batch + robot].
    template <class T>
    std::vector<T> to_robot_major(const std::vector<T>& values, int entries, int batch)
    {
        std::vector<T> result(values.size());
        for (int robot = 0; robot < batch; ++robot) {
            for (int entry = 0; entry < entries; ++entry) {
                result[static_cast<std::size_t>(robot) * entries + entry]
                    = values[static_cast<std::size_t>(entry) * batch + robot];
            }
        }
        return result;
    }

    template <class T>
    std::vector<T> to_coordinate_major(const std::vector<T>& values, int entries, int batch)
    {
        std::vector<T> result(values.size());
        for (int robot = 0; robot < batch; ++robot) {
            for (int entry = 0; entry < entries; ++entry) {
                result[static_cast<std::size_t>(entry) * batch + robot]
                    = values[static_cast<std::size_t>(robot) * entries + entry];
            }
        }
        return result;
    }

    template <class T>
    Results<T> scalar_results(const std::vector<articulus::Model<T>>& models, const Inputs<T>& in)
    {
        const std::size_t nq = static_cast<std::size_t>(in.nq);
        const std::size_t nv = static_cast<std::size_t>(in.nv);
        Results<T> out;
        const auto slot = [&](const char* name, std::size_t entries, int robot) -> T* {
            auto& values = out[name];
            values.resize(entries * in.batch);
            return values.data() + static_cast<std::size_t>(robot) * entries;
        };
        for (int r = 0; r < in.batch; ++r) {
            const articulus::Model<T>& model = models[static_cast<std::size_t>(r)];
            const std::size_t robot = static_cast<std::size_t>(r);
            articulus::Workspace<T> ws(model);
            articulus::JvpWorkspace<T> jvp(model);
            articulus::VjpWorkspace<T> vjp(model);
            articulus::DerivativeWorkspace<T> derivatives(model);
            const T* q = in.q.data() + robot * nq;
            const T* v = in.v.data() + robot * nv;
            const T* a = in.a.data() + robot * nv;
            const T* x = in.x.data() + robot * nv;
            const T* dq = in.dq.data() + robot * nv;
            const T* dv = in.dv.data() + robot * nv;
            const T* dx = in.dx.data() + robot * nv;
            const T* da = in.da.data() + robot * nv;
            const T* y_bar = in.y_bar.data() + robot * nv;
            const T* f = in.f.data() + robot * 6;
            const T* df = in.df.data() + robot * 6;
            const T* bar6 = in.bar6.data() + robot * 6;

            articulus::nonlinear_effects(model, ws, q, v, slot("nle", nv, r));
            articulus::nonlinear_effects_jvp(
                model, ws, jvp, q, v, dq, dv, slot("nle_jvp_y", nv, r), slot("nle_jvp_dy", nv, r));
            articulus::nonlinear_effects_vjp(model, ws, vjp, q, v, y_bar, slot("nle_vjp_y", nv, r),
                slot("nle_vjp_q", nv, r), slot("nle_vjp_v", nv, r));

            articulus::coriolis_matrix(model, ws, derivatives, q, v, slot("C", nv * nv, r));
            articulus::coriolis_matvec(model, ws, q, v, x, slot("Cx", nv, r));
            articulus::coriolis_transpose_matvec(model, ws, q, v, x, slot("Ctx", nv, r));
            articulus::coriolis_matvec_jvp(model, ws, jvp, q, v, x, dq, dv, dx,
                slot("Cx_jvp_y", nv, r), slot("Cx_jvp_dy", nv, r));
            articulus::coriolis_transpose_matvec_jvp(model, ws, jvp, q, v, x, dq, dv, dx,
                slot("Ctx_jvp_y", nv, r), slot("Ctx_jvp_dy", nv, r));
            articulus::coriolis_matvec_vjp(model, ws, vjp, q, v, x, y_bar, slot("Cx_vjp_y", nv, r),
                slot("Cx_vjp_q", nv, r), slot("Cx_vjp_v", nv, r), slot("Cx_vjp_x", nv, r));
            articulus::coriolis_transpose_matvec_vjp(model, ws, vjp, q, v, x, y_bar,
                slot("Ctx_vjp_y", nv, r), slot("Ctx_vjp_q", nv, r), slot("Ctx_vjp_v", nv, r),
                slot("Ctx_vjp_x", nv, r));

            articulus::centroidal_momentum(model, ws, q, v, slot("h", 6, r));
            articulus::centroidal_map_matvec(model, ws, q, x, slot("Ax", 6, r));
            articulus::centroidal_map_transpose_matvec(model, ws, q, f, slot("Atf", nv, r));
            articulus::centroidal_momentum_jvp(
                model, ws, jvp, q, v, dq, dv, slot("h_jvp_y", 6, r), slot("h_jvp_dy", 6, r));
            articulus::centroidal_map_matvec_jvp(
                model, ws, jvp, q, x, dq, dx, slot("Ax_jvp_y", 6, r), slot("Ax_jvp_dy", 6, r));
            articulus::centroidal_momentum_vjp(model, ws, vjp, q, v, bar6, slot("h_vjp_q", nv, r),
                slot("h_vjp_v", nv, r), slot("h_vjp_y", 6, r));
            articulus::centroidal_map_matvec_vjp(model, ws, vjp, q, x, bar6,
                slot("Ax_vjp_q", nv, r), slot("Ax_vjp_x", nv, r), slot("Ax_vjp_y", 6, r));
            articulus::centroidal_map_transpose_matvec_jvp(
                model, ws, jvp, q, dq, f, df, slot("Atf_jvp_y", nv, r), slot("Atf_jvp_dy", nv, r));
            articulus::centroidal_map_transpose_matvec_vjp(model, ws, vjp, q, y_bar, f,
                slot("Atf_vjp_y", nv, r), slot("Atf_vjp_q", nv, r), slot("Atf_vjp_f", 6, r));
            articulus::centroidal_momentum_time_variation(
                model, ws, q, v, a, slot("tv_h", 6, r), slot("tv_dh", 6, r));
            articulus::centroidal_momentum_time_variation_jvp(model, ws, jvp, q, v, a, dq, dv, da,
                slot("tv_jvp_y", 6, r), slot("tv_jvp_dy", 6, r));
            articulus::centroidal_momentum_time_variation_vjp(model, ws, vjp, q, v, a, bar6,
                slot("tv_vjp_q", nv, r), slot("tv_vjp_v", nv, r), slot("tv_vjp_a", nv, r),
                slot("tv_vjp_y", 6, r));
            articulus::centroidal_map_time_variation_matvec(
                model, ws, jvp, q, v, x, slot("dAx", 6, r));
            articulus::centroidal_map_time_variation_transpose_matvec(
                model, ws, q, v, f, slot("dAtf", nv, r));
            articulus::centroidal_map_time_variation_matvec_jvp(model, ws, jvp, q, v, x, dq, dv, dx,
                slot("dAx_jvp_y", 6, r), slot("dAx_jvp_dy", 6, r));
            articulus::centroidal_map_time_variation_matvec_vjp(model, ws, vjp, q, v, x, bar6,
                slot("dAx_vjp_q", nv, r), slot("dAx_vjp_v", nv, r), slot("dAx_vjp_x", nv, r),
                slot("dAx_vjp_y", 6, r));
            articulus::centroidal_map_time_variation_transpose_matvec_jvp(model, ws, jvp, q, v, dq,
                dv, f, df, slot("dAtf_jvp_y", nv, r), slot("dAtf_jvp_dy", nv, r));
            articulus::centroidal_map_time_variation_transpose_matvec_vjp(model, ws, vjp, q, v,
                y_bar, f, slot("dAtf_vjp_y", nv, r), slot("dAtf_vjp_q", nv, r),
                slot("dAtf_vjp_v", nv, r), slot("dAtf_vjp_f", 6, r));

            articulus::centroidal_map_time_variation(model, ws, q, v, slot("A", nv * 6, r),
                slot("dA", nv * 6, r), slot("Ig", 36, r), slot("map_h", 6, r));
            articulus::centroidal_dynamics_derivatives(model, ws, q, v, a, slot("dh_dq", nv * 6, r),
                slot("dhdot_dq", nv * 6, r), slot("dhdot_dv", nv * 6, r),
                slot("dhdot_da", nv * 6, r));
            const std::size_t square = static_cast<std::size_t>(nv) * nv;
            const std::size_t frames = static_cast<std::size_t>(nv) * 6;
            articulus::coriolis_matrix_jvp(model, ws, derivatives, q, v, dq, dv,
                slot("C_jvp_y", nv * nv, r), slot("C_jvp_dy", nv * nv, r));
            articulus::coriolis_matrix_vjp(model, ws, derivatives, q, v,
                in.matrix_bar.data() + robot * square, slot("C_vjp_q", nv, r),
                slot("C_vjp_v", nv, r));
            articulus::centroidal_map_vjp(model, ws, derivatives, q,
                in.map_bar.data() + robot * frames, slot("A_vjp_q", nv, r));
            articulus::centroidal_map_vjp(model, ws, derivatives, q,
                in.map_bar.data() + robot * frames, in.inertia_bar.data() + robot * 36,
                slot("AI_vjp_q", nv, r));
            articulus::centroidal_map_jvp(model, ws, q, dq, slot("AI_jvp_A", nv * 6, r),
                slot("AI_jvp_dA", nv * 6, r), slot("AI_jvp_I", 36, r), slot("AI_jvp_dI", 36, r));
            articulus::centroidal_map_time_variation_jvp(model, ws, derivatives, q, v, dq, dv,
                slot("dA_jvp_y", nv * 6, r), slot("dA_jvp_dy", nv * 6, r));
            articulus::centroidal_map_time_variation_vjp(model, ws, derivatives, q, v,
                in.rate_bar.data() + robot * frames, slot("dA_vjp_q", nv, r),
                slot("dA_vjp_v", nv, r));
            articulus::generalized_gravity(model, ws, q, slot("g", nv, r));
            articulus::generalized_gravity_jvp(
                model, ws, q, dq, slot("g_jvp_y", nv, r), slot("g_jvp_dy", nv, r));
            articulus::generalized_gravity_vjp(
                model, ws, q, y_bar, slot("g_vjp_y", nv, r), slot("g_vjp_q", nv, r));
            *slot("V", 1, r) = articulus::potential_energy(model, ws, q, slot("V_q", nv, r));
            *slot("T", 1, r) = articulus::kinetic_energy(
                model, ws, q, v, slot("T_q", nv, r), slot("T_v", nv, r));
        }
        return out;
    }

    template <class T>
    void expect_results_match(
        const Results<T>& expected, const Results<T>& actual, const std::string& label)
    {
        expect(!actual.empty(), label + ": nothing to compare");
        for (const auto& [name, values] : actual) {
            const auto found = expected.find(name);
            expect(found != expected.end(), label + ": unknown result " + name);
            expect(found->second.size() == values.size(), label + ": size of " + name);
            for (std::size_t i = 0; i < values.size(); ++i) {
                const T reference = found->second[i];
                const T scale = T(1) + (reference < T(0) ? -reference : reference);
                expect_near(values[i], reference, tolerance_of<T>() * scale,
                    label + " " + name + "[" + std::to_string(i) + "]");
            }
        }
    }

} // namespace articulus_test::product_parity
