// dynamics: RNEA, ABA and CRBA on every host backend, plus Pinocchio.

#include "families.hpp"
#include "rows.hpp"

#include "../support/models.hpp"
#include "../support/pinocchio.hpp"
#include "../support/state.hpp"

#include <articulus/simd.hpp>

#include <cstddef>
#include <string_view>
#include <vector>

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
#include <pinocchio/algorithm/aba.hpp>
#include <pinocchio/algorithm/crba.hpp>
#include <pinocchio/algorithm/rnea.hpp>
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
            const std::size_t robots = static_cast<std::size_t>(options.robots);

            scalar_rows(options, model, state, "RNEA", uses_q | uses_v | uses_a, nv,
                [&](ScalarWorker<T>& worker, const T* q, const T* v, const T* a, const T*, T* tau) {
                    articulus::rnea(model, worker.workspace, q, v, a, tau);
                });
            simd_rows<T, Width>(
                options, model, state, "RNEA", uses_q | uses_v | uses_a, nv,
                [&](View& view, SimdWorkspace&, BatchState<T>& work) {
                    articulus::simd::rnea(model, view);
                    return work.tau.data();
                },
                [&](Batch& batch, BatchState<T>& destination) {
                    articulus::simd::rnea(model, batch);
                    batch.download_tau(destination);
                    return destination.tau.data();
                });

            scalar_rows(options, model, state, "ABA", uses_q | uses_v | uses_tau, nv,
                [&](ScalarWorker<T>& worker, const T* q, const T* v, const T*, const T* tau, T* a) {
                    articulus::aba(model, worker.workspace, q, v, tau, a);
                });
            simd_rows<T, Width>(
                options, model, state, "ABA", uses_q | uses_v | uses_tau, nv,
                [&](View& view, SimdWorkspace&, BatchState<T>& work) {
                    articulus::simd::aba(model, view);
                    return work.a.data();
                },
                [&](Batch& batch, BatchState<T>& destination) {
                    articulus::simd::aba(model, batch);
                    batch.download_accelerations(destination);
                    return destination.a.data();
                });

            // CRBA is position-only and its output is the dense nv x nv mass matrix.
            std::vector<T> mass_matrix(nv * nv * robots);
            scalar_rows(options, model, state, "CRBA", uses_q, nv * nv,
                [&](ScalarWorker<T>& worker, const T* q, const T*, const T*, const T*, T* M) {
                    articulus::crba(model, worker.workspace, q, M);
                });
            simd_rows<T, Width>(
                options, model, state, "CRBA", uses_q, nv * nv,
                [&](View&, SimdWorkspace& workspace, BatchState<T>& work) {
                    articulus::simd::crba(model, workspace, work.q.data(), mass_matrix.data());
                    return mass_matrix.data();
                },
                [&](Batch& batch, BatchState<T>&) {
                    articulus::simd::crba(model, batch, mass_matrix.data());
                    return mass_matrix.data();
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
                    options, "RNEA",
                    [&] { return pinocchio::rnea(pin_model, data, in.q, in.v, in.a)[0]; },
                    [&] { return checksum_matrix(data.tau); });
                pinocchio_row(
                    options, "ABA",
                    [&] { return pinocchio::aba(pin_model, data, in.q, in.v, in.tau)[0]; },
                    [&] { return checksum_matrix(data.ddq); });
                // Default (LOCAL) convention: WORLD also builds the centroidal momentum
                // matrix, which Articulus's crba() does not compute.
                pinocchio_row(
                    options, "CRBA", [&] { return pinocchio::crba(pin_model, data, in.q)(0, 0); },
                    [&] { return symmetric_checksum(data.M); });
            }
#else
            (void)spec;
#endif
        }

    } // namespace

    void run_dynamics(const Options& options)
    {
        for_each_precision(options, [&](auto tag) {
            using T = typename decltype(tag)::type;
            for_each_model_pose(options,
                [&](const ModelSpec& spec, const Model<double>& model, const KinematicsTargets&,
                    std::string_view pose) { run_model<T>(options, spec, model, pose); });
        });
    }

} // namespace articulus::benchmarks
