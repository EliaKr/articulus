#pragma once

// Scalar oracle for batched RNEA/ABA/CRBA/Minv derivative parity tests (SIMD and CUDA).

#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/crba.hpp>
#include <articulus/algorithm/inverse_mass_matrix.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/articulus.hpp>

#include <cstddef>
#include <string>
#include <vector>

#include "../assertions.hpp"
#include "branching_tree_batch.hpp"

namespace articulus_test::parity
{

    template <class T> struct DerivativesOracle
    {
        int batch_size { 0 };
        int nv { 0 };
        std::size_t nv2 { 0 };
        std::vector<T> dq, dv, mass, minv, ddq, ddv, ddtau, acc;

        DerivativesOracle(const articulus::Model<T>& model, const articulus::BatchState<T>& state,
            int batch_size_in) :
            batch_size(batch_size_in),
            nv(model.nv()),
            nv2(static_cast<std::size_t>(nv) * nv),
            dq(nv2 * batch_size_in),
            dv(nv2 * batch_size_in),
            mass(nv2 * batch_size_in),
            minv(nv2 * batch_size_in),
            ddq(nv2 * batch_size_in),
            ddv(nv2 * batch_size_in),
            ddtau(nv2 * batch_size_in),
            acc(static_cast<std::size_t>(nv) * batch_size_in)
        {
            articulus::Workspace<T> ws(model);
            articulus::DerivativeWorkspace<T> deriv(model);
            for (int env = 0; env < batch_size; ++env) {
                const std::size_t m_off = static_cast<std::size_t>(env) * nv2;
                const std::size_t v_off = static_cast<std::size_t>(env) * nv;
                const T* q = state.q_of(env);
                const T* v = state.v_of(env);
                const T* a = state.a_of(env);
                const T* tau = state.tau_of(env);
                articulus::rnea_derivatives(
                    model, ws, deriv, q, v, a, dq.data() + m_off, dv.data() + m_off);
                articulus::crba(model, ws, q, mass.data() + m_off);
                articulus::inverse_mass_matrix(model, ws, q, minv.data() + m_off);
                articulus::aba_derivatives(model, ws, deriv, q, v, tau, ddq.data() + m_off,
                    ddv.data() + m_off, ddtau.data() + m_off, acc.data() + v_off);
            }
        }

        static void verify_vec(const std::vector<T>& actual, const std::vector<T>& expected,
            T tolerance, const std::string& label)
        {
            expect(actual.size() == expected.size(), label + ": size mismatch");
            for (std::size_t i = 0; i < expected.size(); ++i) {
                expect_near(actual[i], expected[i], tolerance, label);
            }
        }
    };

} // namespace articulus_test::parity
