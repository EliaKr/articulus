// contacts: the dynamics with contact forces, and the contact functions, at point contacts in world
// axes on up to four leaf bodies (support/models.hpp add_benchmark_contacts).
//
//   RNEA-contacts, -jvp, -vjp, -deriv     rnea with contacts and its derivatives (lambda included)
//   ABA-contacts, -jvp, -vjp               aba with contacts and its derivatives
//   Jc                                     the stacked contact Jacobian
//   JcT, JcT-jvp, JcT-vjp                  Jc^T lambda without Jc, and its derivatives in (q,
//   lambda) Contact-acc, -jvp, -vjp                the contact residual and its derivatives in (q,
//   v, a)
//
// There are no Pinocchio rows: Pinocchio takes contact forces as joint wrenches, which the caller
// computes.

#include "families.hpp"

#include "../support/checksum.hpp"
#include "../support/models.hpp"
#include "../support/state.hpp"

#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/contacts_jvp.hpp>
#include <articulus/algorithm/contacts_vjp.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>
#include <articulus/algorithm/simd/aba_jvp.hpp>
#include <articulus/algorithm/simd/aba_vjp.hpp>
#include <articulus/algorithm/simd/contacts_jvp.hpp>
#include <articulus/algorithm/simd/contacts_vjp.hpp>
#include <articulus/algorithm/simd/rnea_derivatives.hpp>
#include <articulus/algorithm/simd/rnea_jvp.hpp>
#include <articulus/algorithm/simd/rnea_vjp.hpp>
#include <articulus/simd.hpp>

#include <cstddef>
#include <string_view>
#include <vector>

namespace articulus::benchmarks
{
    namespace
    {

        template <class T> std::vector<T> fill(std::size_t count)
        {
            std::vector<T> values(count);
            for (std::size_t i = 0; i < count; ++i) {
                values[i] = T(0.1) + T(0.07) * T(i % 11);
            }
            return values;
        }

        template <class T>
        void cpu_rows(const Options& options, const Model<T>& model, const ContactSet<T>& set,
            const BatchState<T>& state)
        {
            Workspace<T> ws(model);
            JvpWorkspace<T> jvp(model);
            VjpWorkspace<T> vjp(model);
            DerivativeWorkspace<T> derivatives(model);
            const RobotInputs<T> input = first_robot(model, state);
            RobotInputs<T> in = input;
            const std::size_t nv = static_cast<std::size_t>(model.nv());
            const std::size_t dim = static_cast<std::size_t>(set.force_dimension());
            const std::vector<T> dq = fill<T>(nv), bar = fill<T>(nv), lambda = fill<T>(dim),
                                 dlambda = fill<T>(dim), r_bar = fill<T>(dim);
            std::vector<T> y(nv), dy(nv), q_bar(nv), v_bar(nv), a_bar(nv), lambda_bar(dim);
            std::vector<T> r(dim), dr(dim), Jc(dim * nv), Dq(nv * nv), Dv(nv * nv);
            const ContactForces<T> forces { &set, lambda.data() };
            const ContactForces<T> tangents { &set, lambda.data(), dlambda.data() };
            const ContactForces<T> cotangents { &set, lambda.data(), nullptr, lambda_bar.data() };
            const SpatialForce<T>* none = nullptr;
            const auto row = [&](const char* algorithm, auto&& compute, const std::vector<T>& out) {
                host_rows(
                    options, "CPU", 1, algorithm, compute,
                    [&] {
                        in = input;
                        compute();
                    },
                    [&] { return checksum_all(out); });
            };
            const T* q = in.q.data();
            const T* v = in.v.data();
            const T* a = in.a.data();

            row(
                "RNEA-contacts",
                [&] { articulus::rnea(model, ws, q, v, a, none, forces, y.data()); }, y);
            row(
                "RNEA-contacts-jvp",
                [&] {
                    articulus::rnea_jvp(model, ws, jvp, q, v, a, dq.data(), dq.data(), dq.data(),
                        none, none, tangents, y.data(), dy.data());
                },
                dy);
            row(
                "RNEA-contacts-vjp",
                [&] {
                    articulus::rnea_vjp(model, ws, vjp, q, v, a, bar.data(), none, cotangents,
                        y.data(), q_bar.data(), v_bar.data(), a_bar.data());
                },
                q_bar);
            row(
                "RNEA-contacts-deriv",
                [&] {
                    articulus::rnea_derivatives(
                        model, ws, derivatives, q, v, a, none, forces, Dq.data(), Dv.data());
                },
                Dq);
            row(
                "ABA-contacts", [&] { articulus::aba(model, ws, q, v, a, none, forces, y.data()); },
                y);
            row(
                "ABA-contacts-jvp",
                [&] {
                    articulus::aba_jvp(model, ws, jvp, q, v, a, dq.data(), dq.data(), dq.data(),
                        none, none, tangents, y.data(), dy.data());
                },
                dy);
            row(
                "ABA-contacts-vjp",
                [&] {
                    articulus::aba_vjp(model, ws, vjp, q, v, a, bar.data(), none, cotangents,
                        y.data(), a_bar.data(), q_bar.data(), v_bar.data());
                },
                q_bar);
            row("Jc", [&] { articulus::contact_jacobian(model, ws, set, q, Jc.data()); }, Jc);
            row(
                "JcT",
                [&] {
                    articulus::contact_jacobian_transpose_matvec(model, ws, forces, q, y.data());
                },
                y);
            row(
                "JcT-jvp",
                [&] {
                    articulus::contact_jacobian_transpose_matvec_jvp(
                        model, ws, tangents, q, dq.data(), y.data(), dy.data());
                },
                dy);
            row(
                "JcT-vjp",
                [&] {
                    articulus::contact_jacobian_transpose_matvec_vjp(
                        model, ws, cotangents, q, bar.data(), y.data(), q_bar.data());
                },
                q_bar);
            row(
                "Contact-acc",
                [&] { articulus::contact_acceleration(model, ws, set, q, v, a, r.data()); }, r);
            row(
                "Contact-acc-jvp",
                [&] {
                    articulus::contact_acceleration_jvp(model, ws, jvp, set, q, v, a, dq.data(),
                        dq.data(), dq.data(), r.data(), dr.data());
                },
                dr);
            row(
                "Contact-acc-vjp",
                [&] {
                    articulus::contact_acceleration_vjp(model, ws, vjp, set, q, v, a, r_bar.data(),
                        r.data(), q_bar.data(), v_bar.data(), a_bar.data());
                },
                q_bar);
        }

        template <class T>
        void simd_rows(const Options& options, const Model<T>& model, const ContactSet<T>& set,
            const BatchState<T>& state)
        {
            constexpr int Width = articulus::simd::native_width_v<T>;
            namespace simd = articulus::simd;
            const int robots = options.robots;
            const std::size_t count = static_cast<std::size_t>(robots);
            const std::size_t nv = static_cast<std::size_t>(model.nv());
            const std::size_t dim = static_cast<std::size_t>(set.force_dimension());
            simd::Workspace<T, Width> ws(model, robots, options.threads);
            apply_parameter_mode(options, model, robots, ws);
            simd::Batch<T, Width> batch(model, robots, options.threads);
            apply_parameter_mode(options, model, robots, batch.workspace());
            const std::vector<T> dq = fill<T>(nv * count), bar = fill<T>(nv * count),
                                 lambda = fill<T>(dim * count), dlambda = fill<T>(dim * count),
                                 r_bar = fill<T>(dim * count);
            std::vector<T> y(nv * count), dy(y), q_bar(y), v_bar(y), a_bar(y),
                lambda_bar(dim * count), r(dim * count), dr(r), Jc(dim * nv * count),
                Dq(nv * nv * count), Dv(Dq);
            const ContactForces<T> forces { &set, lambda.data() };
            const ContactForces<T> tangents { &set, lambda.data(), dlambda.data() };
            const ContactForces<T> cotangents { &set, lambda.data(), nullptr, lambda_bar.data() };
            const T* none = nullptr;
            const T* q = state.q.data();
            const T* v = state.v.data();
            const T* a = state.a.data();
            const auto row = [&](const char* algorithm, auto&& compute, const std::vector<T>& out,
                                 std::size_t entries) {
                host_rows(
                    options, "SIMD", robots, algorithm, compute,
                    [&] {
                        batch.upload_state(state);
                        compute();
                    },
                    [&, entries] { return checksum_entries(out.data(), entries, count); });
            };

            row(
                "RNEA-contacts", [&] { simd::rnea(model, ws, q, v, a, none, forces, y.data()); }, y,
                nv);
            row(
                "RNEA-contacts-jvp",
                [&] {
                    simd::rnea_jvp(model, ws, q, v, a, dq.data(), dq.data(), dq.data(), none, none,
                        tangents, y.data(), dy.data());
                },
                dy, nv);
            row(
                "RNEA-contacts-vjp",
                [&] {
                    simd::rnea_vjp(model, ws, q, v, a, bar.data(), none, cotangents, y.data(),
                        q_bar.data(), v_bar.data(), a_bar.data());
                },
                q_bar, nv);
            row(
                "RNEA-contacts-deriv",
                [&] {
                    simd::rnea_derivatives(model, ws, q, v, a, none, forces, Dq.data(), Dv.data());
                },
                Dq, nv * nv);
            row(
                "ABA-contacts", [&] { simd::aba(model, ws, q, v, a, none, forces, y.data()); }, y,
                nv);
            row(
                "ABA-contacts-jvp",
                [&] {
                    simd::aba_jvp(model, ws, q, v, a, dq.data(), dq.data(), dq.data(), none, none,
                        tangents, y.data(), dy.data());
                },
                dy, nv);
            row(
                "ABA-contacts-vjp",
                [&] {
                    simd::aba_vjp(model, ws, q, v, a, bar.data(), none, cotangents, y.data(),
                        a_bar.data(), q_bar.data(), v_bar.data());
                },
                q_bar, nv);
            row("Jc", [&] { simd::contact_jacobian(model, ws, set, q, Jc.data()); }, Jc, dim * nv);
            row(
                "JcT",
                [&] { simd::contact_jacobian_transpose_matvec(model, ws, forces, q, y.data()); }, y,
                nv);
            row(
                "JcT-jvp",
                [&] {
                    simd::contact_jacobian_transpose_matvec_jvp(
                        model, ws, tangents, q, dq.data(), y.data(), dy.data());
                },
                dy, nv);
            row(
                "JcT-vjp",
                [&] {
                    simd::contact_jacobian_transpose_matvec_vjp(
                        model, ws, cotangents, q, bar.data(), y.data(), q_bar.data());
                },
                q_bar, nv);
            row(
                "Contact-acc",
                [&] { simd::contact_acceleration(model, ws, set, q, v, a, r.data()); }, r, dim);
            row(
                "Contact-acc-jvp",
                [&] {
                    simd::contact_acceleration_jvp(model, ws, set, q, v, a, dq.data(), dq.data(),
                        dq.data(), r.data(), dr.data());
                },
                dr, dim);
            row(
                "Contact-acc-vjp",
                [&] {
                    simd::contact_acceleration_vjp(model, ws, set, q, v, a, r_bar.data(), r.data(),
                        q_bar.data(), v_bar.data(), a_bar.data());
                },
                q_bar, nv);
        }

        template <class T>
        void run_model(
            const Options& options, const Model<double>& model_double, std::string_view pose)
        {
            Model<T> model = model_double.template cast<T>();
            const std::vector<Contact> contacts = add_benchmark_contacts(model);
            const ContactSet<T> set(model, contacts);
            const BatchState<T> state = make_state(model, options.robots, pose);
            cpu_rows(options, model, set, state);
            simd_rows(options, model, set, state);
        }

    } // namespace

    void run_contacts(const Options& options)
    {
        for_each_precision(options, [&](auto tag) {
            using T = typename decltype(tag)::type;
            for_each_model_pose(options,
                [&](const ModelSpec&, const Model<double>& model, const KinematicsTargets&,
                    std::string_view pose) { run_model<T>(options, model, pose); });
        });
    }

} // namespace articulus::benchmarks
