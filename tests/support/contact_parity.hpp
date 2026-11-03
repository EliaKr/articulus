#pragma once

// The oracle of the batched contact tests: every contact function of every robot from the scalar
// routines, each robot on a model of its own. Results are keyed by name and robot-major,
// `values[robot * entries + entry]`, as in dynamics_product_parity.hpp.

#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/contacts_jvp.hpp>
#include <articulus/algorithm/contacts_vjp.hpp>
#include <articulus/algorithm/nonlinear_effects_jvp.hpp>
#include <articulus/algorithm/nonlinear_effects_vjp.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>
#include <articulus/articulus.hpp>

#include <random>
#include <vector>

#include "dynamics_product_parity.hpp"

namespace articulus_test::contact_parity
{

    using namespace articulus_test::product_parity;
    using articulus::ContactKind;
    using articulus::ReferenceFrame;

    // A point and a wrench contact in each coordinates, on the last body and on body 1.
    template <class T> articulus::Model<T> with_contact_frames(articulus::Model<T> model)
    {
        model.add_frame("contact_tip", model.num_bodies() - 1,
            articulus::SE3<T> { articulus::SO3<T>::exp({ T(0.2), T(-0.1), T(0.3) }),
                { T(0.05), T(-0.1), T(0.08) } });
        model.add_frame("contact_middle", 1,
            articulus::SE3<T> { articulus::SO3<T>::exp({ T(-0.3), T(0.2), T(0.1) }),
                { T(0.1), T(0.02), T(-0.04) } });
        return model;
    }

    template <class T> std::vector<articulus::Contact> contacts_of(const articulus::Model<T>& model)
    {
        const int tip = model.frame_index("contact_tip");
        const int middle = model.frame_index("contact_middle");
        return {
            { tip, ContactKind::Point, ReferenceFrame::LocalWorldAligned },
            { tip, ContactKind::Wrench, ReferenceFrame::World },
            { middle, ContactKind::Point, ReferenceFrame::Local },
            { middle, ContactKind::Wrench, ReferenceFrame::LocalWorldAligned },
            { tip, ContactKind::Wrench, ReferenceFrame::Local },
            { middle, ContactKind::Point, ReferenceFrame::World },
        };
    }

    // Robot-major inputs, including the contact forces, their tangents and cotangent seeds.
    template <class T> struct ContactInputs
    {
        Inputs<T> base;
        int dimension;
        std::vector<T> tau, dtau, lambda, dlambda, r_bar;

        ContactInputs(const articulus::Model<T>& model, int batch, int dimension_, unsigned seed) :
            base(model, batch, seed), dimension(dimension_)
        {
            std::mt19937_64 rng(seed + 1);
            std::uniform_real_distribution<double> uniform(-1.0, 1.0);
            const std::size_t robots = static_cast<std::size_t>(batch);
            for (auto* values : { &tau, &dtau }) {
                values->resize(robots * model.nv());
            }
            for (auto* values : { &lambda, &dlambda, &r_bar }) {
                values->resize(robots * dimension);
            }
            for (auto* values : { &tau, &dtau, &lambda, &dlambda, &r_bar }) {
                for (T& value : *values) {
                    value = static_cast<T>(uniform(rng));
                }
            }
        }
    };

    template <class T>
    Results<T> scalar_results(const std::vector<articulus::Model<T>>& models,
        const std::vector<articulus::Contact>& contacts, const ContactInputs<T>& in)
    {
        const Inputs<T>& b = in.base;
        const std::size_t nq = static_cast<std::size_t>(b.nq);
        const std::size_t nv = static_cast<std::size_t>(b.nv);
        const std::size_t dim = static_cast<std::size_t>(in.dimension);
        Results<T> out;
        const auto slot = [&](const char* name, std::size_t entries, int robot) -> T* {
            auto& values = out[name];
            values.resize(entries * b.batch);
            return values.data() + static_cast<std::size_t>(robot) * entries;
        };
        const articulus::SpatialForce<T>* const none = nullptr;
        for (int r = 0; r < b.batch; ++r) {
            const articulus::Model<T>& model = models[static_cast<std::size_t>(r)];
            const std::size_t robot = static_cast<std::size_t>(r);
            const articulus::ContactSet<T> set(model, contacts);
            articulus::Workspace<T> ws(model);
            articulus::JvpWorkspace<T> jvp(model);
            articulus::VjpWorkspace<T> vjp(model);
            articulus::DerivativeWorkspace<T> derivatives(model);
            const T* q = b.q.data() + robot * nq;
            const T* v = b.v.data() + robot * nv;
            const T* a = b.a.data() + robot * nv;
            const T* dq = b.dq.data() + robot * nv;
            const T* dv = b.dv.data() + robot * nv;
            const T* da = b.da.data() + robot * nv;
            const T* bar = b.y_bar.data() + robot * nv;
            const T* tau = in.tau.data() + robot * nv;
            const T* dtau = in.dtau.data() + robot * nv;
            const T* lambda = in.lambda.data() + robot * dim;
            const T* dlambda = in.dlambda.data() + robot * dim;
            const T* r_bar = in.r_bar.data() + robot * dim;
            const articulus::ContactForces<T> forces { &set, lambda };
            const articulus::ContactForces<T> tangents { &set, lambda, dlambda };
            const auto cotangents = [&](const char* name) {
                return articulus::ContactForces<T> { &set, lambda, nullptr, slot(name, dim, r) };
            };

            articulus::rnea(model, ws, q, v, a, none, forces, slot("rnea", nv, r));
            articulus::rnea_jvp(model, ws, jvp, q, v, a, dq, dv, da, none, none, tangents,
                slot("rnea_jvp_y", nv, r), slot("rnea_jvp_dy", nv, r));
            articulus::rnea_vjp(model, ws, vjp, q, v, a, bar, none, cotangents("rnea_vjp_l"),
                slot("rnea_vjp_y", nv, r), slot("rnea_vjp_q", nv, r), slot("rnea_vjp_v", nv, r),
                slot("rnea_vjp_a", nv, r));
            articulus::rnea_derivatives(model, ws, derivatives, q, v, a, none, forces,
                slot("rnea_dq", nv * nv, r), slot("rnea_dv", nv * nv, r));
            articulus::aba(model, ws, q, v, tau, none, forces, slot("aba", nv, r));
            articulus::aba_jvp(model, ws, jvp, q, v, tau, dq, dv, dtau, none, none, tangents,
                slot("aba_jvp_y", nv, r), slot("aba_jvp_dy", nv, r));
            articulus::aba_vjp(model, ws, vjp, q, v, tau, bar, none, cotangents("aba_vjp_l"),
                slot("aba_vjp_y", nv, r), slot("aba_vjp_tau", nv, r), slot("aba_vjp_q", nv, r),
                slot("aba_vjp_v", nv, r));
            articulus::aba_derivatives(model, ws, derivatives, q, v, tau, none, forces,
                slot("aba_dq", nv * nv, r), slot("aba_dv", nv * nv, r),
                slot("aba_dtau", nv * nv, r), slot("aba_a", nv, r));
            articulus::nonlinear_effects(model, ws, q, v, none, forces, slot("h", nv, r));
            articulus::nonlinear_effects_jvp(model, ws, jvp, q, v, dq, dv, none, tangents,
                slot("h_jvp_y", nv, r), slot("h_jvp_dy", nv, r));
            articulus::nonlinear_effects_vjp(model, ws, vjp, q, v, bar, none, cotangents("h_vjp_l"),
                slot("h_vjp_y", nv, r), slot("h_vjp_q", nv, r), slot("h_vjp_v", nv, r));
            articulus::contact_jacobian(model, ws, set, q, slot("Jc", dim * nv, r));
            articulus::contact_jacobian_transpose_matvec(model, ws, forces, q, slot("Jtl", nv, r));
            articulus::contact_jacobian_transpose_matvec_jvp(
                model, ws, tangents, q, dq, slot("Jtl_jvp_y", nv, r), slot("Jtl_jvp_dy", nv, r));
            articulus::contact_jacobian_transpose_matvec_vjp(model, ws, cotangents("Jtl_vjp_l"), q,
                bar, slot("Jtl_vjp_y", nv, r), slot("Jtl_vjp_q", nv, r));
            articulus::contact_acceleration(model, ws, set, q, v, a, slot("r", dim, r));
            articulus::contact_acceleration_jvp(model, ws, jvp, set, q, v, a, dq, dv, da,
                slot("r_jvp_y", dim, r), slot("r_jvp_dy", dim, r));
            articulus::contact_acceleration_vjp(model, ws, vjp, set, q, v, a, r_bar,
                slot("r_vjp_y", dim, r), slot("r_vjp_q", nv, r), slot("r_vjp_v", nv, r),
                slot("r_vjp_a", nv, r));
        }
        return out;
    }

} // namespace articulus_test::contact_parity
