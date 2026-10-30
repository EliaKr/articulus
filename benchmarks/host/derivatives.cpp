// derivatives: the analytical derivatives dtau/dq, dtau/dv (RNEA-deriv), the mass-matrix
// inverse (Minv, inverse_mass_matrix) and da/dq, da/dv, da/dtau (ABA-deriv) on every host
// backend, plus Pinocchio.

#include "families.hpp"
#include "rows.hpp"

#include "../support/models.hpp"
#include "../support/pinocchio.hpp"
#include "../support/state.hpp"

#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/inverse_mass_matrix.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/simd/aba_derivatives.hpp>
#include <articulus/algorithm/simd/inverse_mass_matrix.hpp>
#include <articulus/algorithm/simd/rnea_derivatives.hpp>
#include <articulus/simd.hpp>

#include <cstddef>
#include <string_view>
#include <vector>

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
#include <pinocchio/algorithm/aba-derivatives.hpp>
#include <pinocchio/algorithm/aba.hpp>
#include <pinocchio/algorithm/rnea-derivatives.hpp>
#endif

namespace articulus::benchmarks
{
    namespace
    {

        template <class T>
        void run_model(const Options& options, const ModelSpec& spec,
            const Model<double>& model_double, std::string_view pose)
        {
            constexpr int Width = articulus::simd::native_width_v<T>;
            using View = articulus::simd::BatchView<T, Width>;
            using SimdWorkspace = articulus::simd::Workspace<T, Width>;
            using Batch = articulus::simd::Batch<T, Width>;
            const Model<T> model = model_double.template cast<T>();
            const BatchState<T> state = make_state(model, options.robots, pose);
            const std::size_t nv = static_cast<std::size_t>(model.nv());
            // One nv x nv matrix of every robot; a family's outputs follow each other.
            const std::size_t matrix = nv * nv * static_cast<std::size_t>(options.robots);
            std::vector<T> outputs(3 * matrix);
            T* first = outputs.data();
            T* second = first + matrix;
            T* third = second + matrix;

            scalar_rows(options, model, state, "RNEA-deriv", uses_q | uses_v | uses_a, 2 * nv * nv,
                [&](ScalarWorker<T>& worker, const T* q, const T* v, const T* a, const T*, T* out) {
                    articulus::rnea_derivatives(
                        model, worker.workspace, worker.derivatives, q, v, a, out, out + nv * nv);
                });
            simd_rows<T, Width>(
                options, model, state, "RNEA-deriv", uses_q | uses_v | uses_a, 2 * nv * nv,
                [&](View&, SimdWorkspace& workspace, BatchState<T>& work) {
                    articulus::simd::rnea_derivatives(model, workspace, work.q.data(),
                        work.v.data(), work.a.data(), first, second);
                    return first;
                },
                [&](Batch& batch, BatchState<T>&) {
                    articulus::simd::rnea_derivatives(model, batch, first, second);
                    return first;
                });

            scalar_rows(options, model, state, "Minv", uses_q, nv * nv,
                [&](ScalarWorker<T>& worker, const T* q, const T*, const T*, const T*, T* out) {
                    articulus::inverse_mass_matrix(model, worker.workspace, q, out);
                });
            simd_rows<T, Width>(
                options, model, state, "Minv", uses_q, nv * nv,
                [&](View&, SimdWorkspace& workspace, BatchState<T>& work) {
                    articulus::simd::inverse_mass_matrix(model, workspace, work.q.data(), first);
                    return first;
                },
                [&](Batch& batch, BatchState<T>&) {
                    articulus::simd::inverse_mass_matrix(model, batch, first);
                    return first;
                });

            scalar_rows(options, model, state, "ABA-deriv", uses_q | uses_v | uses_tau, 3 * nv * nv,
                [&](ScalarWorker<T>& worker, const T* q, const T* v, const T*, const T* tau,
                    T* out) {
                    articulus::aba_derivatives(model, worker.workspace, worker.derivatives, q, v,
                        tau, out, out + nv * nv, out + 2 * nv * nv);
                });
            simd_rows<T, Width>(
                options, model, state, "ABA-deriv", uses_q | uses_v | uses_tau, 3 * nv * nv,
                [&](View&, SimdWorkspace& workspace, BatchState<T>& work) {
                    articulus::simd::aba_derivatives(model, workspace, work.q.data(), work.v.data(),
                        work.tau.data(), first, second, third);
                    return first;
                },
                [&](Batch& batch, BatchState<T>&) {
                    articulus::simd::aba_derivatives(model, batch, first, second, third);
                    return first;
                });

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
            if constexpr (std::is_same_v<T, double>) {
                if (!want_pinocchio_rows<T>(options)) {
                    return;
                }
                const pinocchio::Model pin_model
                    = make_pinocchio_model(spec, options.free_floating_base);
                check_pinocchio_dimensions(model, pin_model, spec.name);
                pinocchio::Data data(pin_model);
                const PinocchioInputs in = pinocchio_inputs(model, pin_model, state);
                pinocchio_row(
                    options, "RNEA-deriv",
                    [&] {
                        pinocchio::computeRNEADerivatives(pin_model, data, in.q, in.v, in.a);
                        return data.dtau_dq(0, 0);
                    },
                    [&] { return checksum_matrix(data.dtau_dq) + checksum_matrix(data.dtau_dv); });
                pinocchio_row(
                    options, "Minv",
                    [&] {
                        pinocchio::computeMinverse(pin_model, data, in.q);
                        return data.Minv(0, 0);
                    },
                    [&] { return symmetric_checksum(data.Minv); });
                pinocchio_row(
                    options, "ABA-deriv",
                    [&] {
                        pinocchio::computeABADerivatives(pin_model, data, in.q, in.v, in.tau);
                        return data.ddq_dq(0, 0);
                    },
                    [&] {
                        return checksum_matrix(data.ddq_dq) + checksum_matrix(data.ddq_dv)
                            + symmetric_checksum(data.Minv);
                    });
            }
#else
            (void)spec;
#endif
        }

    } // namespace

    void run_derivatives(const Options& options)
    {
        for_each_precision(options, [&](auto tag) {
            using T = typename decltype(tag)::type;
            for_each_model_pose(options,
                [&](const ModelSpec& spec, const Model<double>& model, const KinematicsTargets&,
                    std::string_view pose) { run_model<T>(options, spec, model, pose); });
        });
    }

} // namespace articulus::benchmarks
