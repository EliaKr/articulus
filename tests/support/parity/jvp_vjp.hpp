#pragma once

// Scalar oracles for batched RNEA/ABA/mass_matvec/inverse_mass_matvec JVP and VJP parity tests
// (shared by SIMD and CUDA).

#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/inverse_mass_matvec.hpp>
#include <articulus/algorithm/mass_matvec.hpp>
#include <articulus/algorithm/mass_matvec_vjp.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>
#include <articulus/articulus.hpp>

#include <cstddef>
#include <string>
#include <vector>

#include "../assertions.hpp"
#include "../batched_external_forces.hpp"
#include "branching_tree_batch.hpp"

namespace articulus_test::parity
{

    template <class T>
    void verify_vector_near(const std::vector<T>& actual, const std::vector<T>& expected,
        T tolerance, const std::string& label)
    {
        expect(actual.size() == expected.size(), label + ": size mismatch");
        for (std::size_t i = 0; i < expected.size(); ++i) {
            expect_near(actual[i], expected[i], tolerance, label);
        }
    }

    // Scalar oracle for rnea_jvp, aba_jvp, mass_matvec, and inverse_mass_matvec on a
    // BranchingTreeBatch. When `with_external` is true, applies an external force + tangent on
    // the last body; `rnea_a`, `rnea_da`, `mass_x`, and `inv_mass_x` allow matching each
    // backend's input buffer bindings.
    template <class T> struct JvpOracle
    {
        std::vector<T> external, external_tangent;
        std::vector<T> tau, dtau, a, da, Mx, z;

        JvpOracle(const BranchingTreeBatch<T>& in, const std::vector<T>& rnea_a,
            const std::vector<T>& rnea_da, const std::vector<T>& mass_x,
            const std::vector<T>& inv_mass_x, bool with_external) :
            tau(static_cast<std::size_t>(in.nv) * in.batch_size),
            dtau(tau.size()),
            a(tau.size()),
            da(tau.size()),
            Mx(tau.size()),
            z(tau.size())
        {
            const int bodies = in.model.num_bodies();
            const int nv = in.nv;
            if (with_external) {
                external.assign(static_cast<std::size_t>(bodies) * 6 * in.batch_size, T(0));
                external_tangent.assign(external.size(), T(0));
            }
            articulus::Workspace<T> ws(in.model);
            articulus::JvpWorkspace<T> jvp(in.model);
            std::vector<articulus::SpatialForce<T>> ext_env(static_cast<std::size_t>(bodies));
            std::vector<articulus::SpatialForce<T>> dext_env(static_cast<std::size_t>(bodies));
            if (with_external) {
                ext_env[static_cast<std::size_t>(bodies - 1)]
                    = { { T(0.3), T(-0.2), T(0.1) }, { T(1.0), T(0.5), T(-0.7) } };
                dext_env[static_cast<std::size_t>(bodies - 1)]
                    = { { T(-0.1), T(0.2), T(0.05) }, { T(0.2), T(-0.3), T(0.1) } };
            }
            for (int env = 0; env < in.batch_size; ++env) {
                const std::size_t off = static_cast<std::size_t>(env) * nv;
                const T* q = in.q_of(env);
                const T* v = in.v_of(env);
                const T* tau_in = in.tau_of(env);
                const T* dq = in.dq_of(env);
                const T* dv = in.dv_of(env);
                const T* dtau_in = in.dtau_of(env);
                if (with_external) {
                    for (int b = 0; b < bodies; ++b) {
                        set_batched_external_force(
                            external, b, in.batch_size, env, ext_env[static_cast<std::size_t>(b)]);
                        set_batched_external_force(external_tangent, b, in.batch_size, env,
                            dext_env[static_cast<std::size_t>(b)]);
                    }
                    articulus::rnea_jvp(in.model, ws, jvp, q, v, rnea_a.data() + off, dq, dv,
                        rnea_da.data() + off, ext_env.data(), dext_env.data(), tau.data() + off,
                        dtau.data() + off);
                    articulus::aba_jvp(in.model, ws, jvp, q, v, tau_in, dq, dv, dtau_in,
                        ext_env.data(), dext_env.data(), a.data() + off, da.data() + off);
                } else {
                    articulus::rnea_jvp(in.model, ws, jvp, q, v, rnea_a.data() + off, dq, dv,
                        rnea_da.data() + off, tau.data() + off, dtau.data() + off);
                    articulus::aba_jvp(in.model, ws, jvp, q, v, tau_in, dq, dv, dtau_in,
                        a.data() + off, da.data() + off);
                }
                articulus::mass_matvec(in.model, ws, jvp, q, mass_x.data() + off, Mx.data() + off);
                articulus::inverse_mass_matvec(
                    in.model, ws, jvp, q, inv_mass_x.data() + off, z.data() + off);
            }
        }
    };

    // Scalar oracle for rnea_vjp and aba_vjp on a BranchingTreeBatch.
    template <class T> struct VjpOracle
    {
        std::vector<T> tau, rnea_q_bar, rnea_v_bar, rnea_a_bar;
        std::vector<T> a, aba_tau_bar, aba_q_bar, aba_v_bar;

        VjpOracle(const BranchingTreeBatch<T>& in, const std::vector<T>& rnea_a) :
            tau(static_cast<std::size_t>(in.nv) * in.batch_size),
            rnea_q_bar(tau.size()),
            rnea_v_bar(tau.size()),
            rnea_a_bar(tau.size()),
            a(tau.size()),
            aba_tau_bar(tau.size()),
            aba_q_bar(tau.size()),
            aba_v_bar(tau.size())
        {
            const int nv = in.nv;
            articulus::Workspace<T> ws(in.model);
            articulus::VjpWorkspace<T> vjp(in.model);
            for (int env = 0; env < in.batch_size; ++env) {
                const std::size_t off = static_cast<std::size_t>(env) * nv;
                articulus::rnea_vjp(in.model, ws, vjp, in.q_of(env), in.v_of(env),
                    rnea_a.data() + off, in.tau_bar_of(env), tau.data() + off,
                    rnea_q_bar.data() + off, rnea_v_bar.data() + off, rnea_a_bar.data() + off);
                articulus::aba_vjp(in.model, ws, vjp, in.q_of(env), in.v_of(env), in.tau_of(env),
                    in.a_bar_of(env), a.data() + off, aba_tau_bar.data() + off,
                    aba_q_bar.data() + off, aba_v_bar.data() + off);
            }
        }
    };

    // Scalar oracle for mass_matvec_vjp and inverse_mass_matvec_vjp on a BranchingTreeBatch.
    template <class T> struct MassMatvecVjpOracle
    {
        std::vector<T> y, q_bar, x_bar, z, qz_bar, xz_bar;

        explicit MassMatvecVjpOracle(const BranchingTreeBatch<T>& in) :
            y(static_cast<std::size_t>(in.nv) * in.batch_size),
            q_bar(y.size()),
            x_bar(y.size()),
            z(y.size()),
            qz_bar(y.size()),
            xz_bar(y.size())
        {
            const int nv = in.nv;
            articulus::Workspace<T> ws(in.model);
            articulus::VjpWorkspace<T> vjp(in.model);
            for (int env = 0; env < in.batch_size; ++env) {
                const std::size_t off = static_cast<std::size_t>(env) * nv;
                articulus::mass_matvec_vjp(in.model, ws, vjp, in.q_of(env), in.x_of(env),
                    in.y_bar_of(env), y.data() + off, q_bar.data() + off, x_bar.data() + off);
                articulus::inverse_mass_matvec_vjp(in.model, ws, vjp, in.q_of(env), in.x_of(env),
                    in.y_bar_of(env), z.data() + off, qz_bar.data() + off, xz_bar.data() + off);
            }
        }
    };

} // namespace articulus_test::parity
