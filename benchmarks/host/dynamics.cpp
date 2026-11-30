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
            const Model<T> model = model_double.template cast<T>();
            const BatchState<T> state = make_state(model, options.robots, pose);
            const std::size_t nv = static_cast<std::size_t>(model.nv());
            const std::size_t robots = static_cast<std::size_t>(options.robots);

            const auto rnea_scalar
                = [&](ScalarWorker<T>& worker, const T* q, const T* v, const T* a, const T*,
                      T* tau) { articulus::rnea(model, worker.workspace, q, v, a, tau); };
            scalar_rows(options, model, state, "RNEA", nv, rnea_scalar);
            scalar_loop_rows(options, model, state, "RNEA", nv, rnea_scalar);
            simd_rows<T, Width>(options, model, state, "RNEA", nv,
                [&](View& view, SimdWorkspace&, BatchState<T>& work) {
                    articulus::simd::rnea(model, view);
                    return work.tau.data();
                });

            const auto aba_scalar
                = [&](ScalarWorker<T>& worker, const T* q, const T* v, const T*, const T* tau,
                      T* a) { articulus::aba(model, worker.workspace, q, v, tau, a); };
            scalar_rows(options, model, state, "ABA", nv, aba_scalar);
            scalar_loop_rows(options, model, state, "ABA", nv, aba_scalar);
            simd_rows<T, Width>(options, model, state, "ABA", nv,
                [&](View& view, SimdWorkspace&, BatchState<T>& work) {
                    articulus::simd::aba(model, view);
                    return work.a.data();
                });

            // CRBA is position-only and its output is the dense nv x nv mass matrix.
            std::vector<T> mass_matrix(nv * nv * robots);
            const auto crba_scalar
                = [&](ScalarWorker<T>& worker, const T* q, const T*, const T*, const T*, T* M) {
                      articulus::crba(model, worker.workspace, q, M);
                  };
            scalar_rows(options, model, state, "CRBA", nv * nv, crba_scalar);
            scalar_loop_rows(options, model, state, "CRBA", nv * nv, crba_scalar);
            simd_rows<T, Width>(options, model, state, "CRBA", nv * nv,
                [&](View&, SimdWorkspace& workspace, BatchState<T>& work) {
                    articulus::simd::crba(model, workspace, work.q.data(), mass_matrix.data());
                    return mass_matrix.data();
                });

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
            if constexpr (std::is_same_v<T, double>) {
                if (!want_pinocchio_rows<T>(options)) {
                    return;
                }
                const pinocchio::Model pin_model = make_pinocchio_model(spec);
                check_pinocchio_dimensions(model, pin_model, spec.name);
                pinocchio::Data data(pin_model);
                const PinocchioInputs in = pinocchio_inputs(model, pin_model, state);
                const auto rnea = [&](pinocchio::Data& d, const auto& x) {
                    return pinocchio::rnea(pin_model, d, x.q, x.v, x.a)[0];
                };
                // WORLD convention is 5-11% faster than LOCAL for Pinocchio's ABA across every
                // model (and matches Pinocchio's own abaInParallel); LOCAL is faster for CRBA
                // because WORLD CRBA also builds the centroidal momentum matrix.
                const auto aba = [&](pinocchio::Data& d, const auto& x) {
                    return pinocchio::aba(
                        pin_model, d, x.q, x.v, x.tau, pinocchio::Convention::WORLD)[0];
                };
                const auto crba = [&](pinocchio::Data& d, const auto& x) {
                    return pinocchio::crba(pin_model, d, x.q)(0, 0);
                };
                const auto tau = [](const pinocchio::Data& d) { return checksum_matrix(d.tau); };
                const auto ddq = [](const pinocchio::Data& d) { return checksum_matrix(d.ddq); };
                const auto M = [](const pinocchio::Data& d) { return symmetric_checksum(d.M); };
                pinocchio_row(
                    options, "RNEA", [&] { return rnea(data, in); }, [&] { return tau(data); });
                pinocchio_row(
                    options, "ABA", [&] { return aba(data, in); }, [&] { return ddq(data); });
                pinocchio_row(
                    options, "CRBA", [&] { return crba(data, in); }, [&] { return M(data); });
                const std::size_t upper_size = nv * (nv + 1) / 2;
                pinocchio_loop_row(
                    options, model, pin_model, state, "RNEA", nv, rnea,
                    [](const pinocchio::Data& d, double* o) { copy_out(d.tau, o); },
                    [nv](const double* o) { return checksum_entries(o, nv); });
                pinocchio_loop_row(
                    options, model, pin_model, state, "ABA", nv, aba,
                    [](const pinocchio::Data& d, double* o) { copy_out(d.ddq, o); },
                    [nv](const double* o) { return checksum_entries(o, nv); });
                pinocchio_loop_row(
                    options, model, pin_model, state, "CRBA", upper_size, crba,
                    [](const pinocchio::Data& d, double* o) { copy_out_upper(d.M, o); },
                    [nv](const double* o) {
                        return packed_symmetric_checksum<decltype(pinocchio::Data::M)>(o, nv);
                    });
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
