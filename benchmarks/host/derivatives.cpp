// derivatives: the analytical derivatives dtau/dq, dtau/dv, dtau/da = M (RNEA-deriv), the
// mass-matrix inverse (Minv, inverse_mass_matrix) and da/dq, da/dv, da/dtau (ABA-deriv) on every
// host backend, plus Pinocchio.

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
            const Model<T> model = model_double.template cast<T>();
            const BatchState<T> state = make_state(model, options.robots, pose);
            const std::size_t nv = static_cast<std::size_t>(model.nv());
            // One nv x nv matrix of every robot; a family's outputs follow each other (robot 0's
            // block of each at `first`, `second` and `third`).
            const std::size_t matrix = nv * nv * static_cast<std::size_t>(options.robots);
            std::vector<T> outputs(3 * matrix);
            T* first = outputs.data();
            T* second = first + matrix;
            T* third = second + matrix;

            const auto rnea_deriv_scalar = [&](ScalarWorker<T>& worker, const T* q, const T* v,
                                               const T* a, const T*, T* out) {
                articulus::rnea_derivatives(model, worker.workspace, worker.derivatives, q, v, a,
                    out, out + nv * nv, out + 2 * nv * nv);
            };
            scalar_rows(options, model, state, "RNEA-deriv", 3 * nv * nv, rnea_deriv_scalar);
            scalar_loop_rows(options, model, state, "RNEA-deriv", 3 * nv * nv, rnea_deriv_scalar);
            simd_rows<T, Width>(
                options, model, state, "RNEA-deriv", 3 * nv * nv,
                [&](View&, SimdWorkspace& workspace, BatchState<T>& work) {
                    articulus::simd::rnea_derivatives(model, workspace, work.q.data(),
                        work.v.data(), work.a.data(), static_cast<const T*>(nullptr), first, second,
                        third);
                    return first;
                },
                3);

            const auto minv_scalar
                = [&](ScalarWorker<T>& worker, const T* q, const T*, const T*, const T*, T* out) {
                      articulus::inverse_mass_matrix(model, worker.workspace, q, out);
                  };
            scalar_rows(options, model, state, "Minv", nv * nv, minv_scalar);
            scalar_loop_rows(options, model, state, "Minv", nv * nv, minv_scalar);
            simd_rows<T, Width>(options, model, state, "Minv", nv * nv,
                [&](View&, SimdWorkspace& workspace, BatchState<T>& work) {
                    articulus::simd::inverse_mass_matrix(model, workspace, work.q.data(), first);
                    return first;
                });

            const auto aba_deriv_scalar = [&](ScalarWorker<T>& worker, const T* q, const T* v,
                                              const T*, const T* tau, T* out) {
                articulus::aba_derivatives(model, worker.workspace, worker.derivatives, q, v, tau,
                    out, out + nv * nv, out + 2 * nv * nv);
            };
            scalar_rows(options, model, state, "ABA-deriv", 3 * nv * nv, aba_deriv_scalar);
            scalar_loop_rows(options, model, state, "ABA-deriv", 3 * nv * nv, aba_deriv_scalar);
            simd_rows<T, Width>(
                options, model, state, "ABA-deriv", 3 * nv * nv,
                [&](View&, SimdWorkspace& workspace, BatchState<T>& work) {
                    articulus::simd::aba_derivatives(model, workspace, work.q.data(), work.v.data(),
                        work.tau.data(), first, second, third);
                    return first;
                },
                3);

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
            if constexpr (std::is_same_v<T, double>) {
                if (!want_pinocchio_rows<T>(options)) {
                    return;
                }
                const pinocchio::Model pin_model = make_pinocchio_model(spec);
                check_pinocchio_dimensions(model, pin_model, spec.name);
                pinocchio::Data data(pin_model);
                const PinocchioInputs in = pinocchio_inputs(model, pin_model, state);
                const auto rnea_deriv = [&](pinocchio::Data& d, const auto& x) {
                    pinocchio::computeRNEADerivatives(pin_model, d, x.q, x.v, x.a);
                    return d.dtau_dq(0, 0);
                };
                const auto minv = [&](pinocchio::Data& d, const auto& x) {
                    pinocchio::computeMinverse(pin_model, d, x.q);
                    return d.Minv(0, 0);
                };
                const auto aba_deriv = [&](pinocchio::Data& d, const auto& x) {
                    pinocchio::computeABADerivatives(pin_model, d, x.q, x.v, x.tau);
                    return d.ddq_dq(0, 0);
                };
                const auto rnea_deriv_sum = [](const pinocchio::Data& d) {
                    return checksum_matrix(d.dtau_dq) + checksum_matrix(d.dtau_dv)
                        + symmetric_checksum(d.M);
                };
                const auto minv_sum
                    = [](const pinocchio::Data& d) { return symmetric_checksum(d.Minv); };
                const auto aba_deriv_sum = [](const pinocchio::Data& d) {
                    return checksum_matrix(d.ddq_dq) + checksum_matrix(d.ddq_dv)
                        + symmetric_checksum(d.Minv);
                };
                pinocchio_row(
                    options, "RNEA-deriv", [&] { return rnea_deriv(data, in); },
                    [&] { return rnea_deriv_sum(data); });
                pinocchio_row(
                    options, "Minv", [&] { return minv(data, in); },
                    [&] { return minv_sum(data); });
                pinocchio_row(
                    options, "ABA-deriv", [&] { return aba_deriv(data, in); },
                    [&] { return aba_deriv_sum(data); });
                if (wants_loops("Pinocchio-loop") && report().wants("RNEA-deriv")) {
                    const PinocchioBatchInputs batch_in
                        = pinocchio_batch_inputs(model, pin_model, state, options.robots);
                    const auto worker
                        = [&] { return std::make_unique<pinocchio::Data>(pin_model); };
                    using MatrixMap = Eigen::Map<Eigen::MatrixXd>;
                    const Eigen::Index n = pin_model.nv;
                    const std::size_t block = nv * nv;
                    const std::size_t stride = 3 * block;
                    // Write directly into each robot's zero-initialized output slot via
                    // Pinocchio's 8-arg Eigen::Map overload so structural zeros are never copied.
                    std::vector<double> out(stride * static_cast<std::size_t>(options.robots));
                    loop_row(
                        options, "Pinocchio-loop", "RNEA-deriv", worker,
                        [&](pinocchio::Data& d, int robot) {
                            const auto x = batch_in[robot];
                            double* base = out.data() + static_cast<std::size_t>(robot) * stride;
                            MatrixMap dq(base, n, n);
                            MatrixMap dv(base + block, n, n);
                            MatrixMap mass(base + 2 * block, n, n);
                            pinocchio::computeRNEADerivatives(
                                pin_model, d, x.q, x.v, x.a, dq, dv, mass);
                        },
                        [&] {
                            const double* base = out.data();
                            return checksum_matrix(Eigen::Map<const Eigen::MatrixXd>(base, n, n))
                                + checksum_matrix(
                                    Eigen::Map<const Eigen::MatrixXd>(base + block, n, n))
                                + symmetric_checksum(
                                    Eigen::Map<const Eigen::MatrixXd>(base + 2 * block, n, n));
                        });
                }
                const std::size_t upper_size = nv * (nv + 1) / 2;
                using MinvType = decltype(pinocchio::Data::Minv);
                pinocchio_loop_row(
                    options, model, pin_model, state, "Minv", upper_size, minv,
                    [](const pinocchio::Data& d, double* o) { copy_out_upper(d.Minv, o); },
                    [nv](const double* o) { return packed_symmetric_checksum<MinvType>(o, nv); });
                // Keep ABA-deriv writing into thread-local L1-hot d.ddq_dq/ddq_dv/Minv during its
                // dense GEMMs and streaming sequentially to the batch output (faster on large
                // batches than writing GEMM tiles straight into cold DRAM).
                pinocchio_loop_row(
                    options, model, pin_model, state, "ABA-deriv", 2 * nv * nv + upper_size,
                    aba_deriv,
                    [](const pinocchio::Data& d, double* o) {
                        copy_out_upper(d.Minv, copy_out(d.ddq_dv, copy_out(d.ddq_dq, o)));
                    },
                    [nv](const double* o) {
                        const std::size_t block = nv * nv;
                        return checksum_entries(o, 2 * block)
                            + packed_symmetric_checksum<MinvType>(o + 2 * block, nv);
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
