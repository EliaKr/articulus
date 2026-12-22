#include <articulus/algorithm/simd/energy.hpp>
#include <articulus/simd.hpp>

#include <cmath>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::simd_degenerate_models
{

    namespace simd = articulus::simd;
    using articulus::JointModel;
    using articulus::Mat3;
    using articulus::Model;
    using articulus::SE3;
    using articulus::SpatialInertia;

    namespace
    {

        template <int Width> void check_zero_dof_model(const Model<double>& model, const char* name)
        {
            for (const int batch : { 0, 1, Width, Width + 1 }) {
                simd::Workspace<double, Width> ws(model, batch, 2);
                std::vector<double> V(static_cast<std::size_t>(batch), 1.0);
                std::vector<double> T(static_cast<std::size_t>(batch), 1.0);
                double* vp = V.empty() ? nullptr : V.data();
                double* tp = T.empty() ? nullptr : T.data();
                const double* cn = nullptr;
                double* n = nullptr;
                simd::rnea(model, ws, cn, cn, cn, n);
                simd::aba(model, ws, cn, cn, cn, n);
                simd::crba(model, ws, cn, n);
                simd::potential_energy(model, ws, cn, vp);
                simd::kinetic_energy(model, ws, cn, cn, tp);
                for (int r = 0; r < batch; ++r) {
                    expect(std::isfinite(V[r]) && std::isfinite(T[r]),
                        std::string(name) + ": SIMD energies finite");
                    expect_near(T[r], 0.0, 1e-12, std::string(name) + ": SIMD T == 0");
                }
            }
        }

        template <int Width> void test_empty_and_fixed()
        {
            check_zero_dof_model<Width>(Model<double> { }, "empty");
            Model<double> root_only;
            root_only.add_root();
            check_zero_dof_model<Width>(root_only, "root_only");

            Model<double> fixed_mass;
            fixed_mass.add_root();
            fixed_mass.add_body("fixed", 0, JointModel<double>::fixed(),
                SE3<double> { articulus::SO3<double>::identity(), { 0.0, 0.0, 0.5 } },
                SpatialInertia<double>::from_com(
                    2.0, { 0.0, 0.0, 0.0 }, Mat3<double>::identity() * 0.1));
            check_zero_dof_model<Width>(fixed_mass, "root_plus_fixed_mass");
        }

        template <int Width> void test_singular_revolute()
        {
            Model<double> massless;
            massless.add_root();
            massless.add_body("massless_rev", 0, JointModel<double>::revolute({ 0.0, 0.0, 1.0 }),
                SE3<double>::identity(),
                SpatialInertia<double>::from_com(0.0, { 0.0, 0.0, 0.0 }, Mat3<double>::zero()));

            for (const int batch : { 1, Width, Width + 1 }) {
                simd::Workspace<double, Width> ws(massless, batch, 2);
                std::vector<double> q(static_cast<std::size_t>(batch), 0.1);
                std::vector<double> v(static_cast<std::size_t>(batch), 0.2);
                std::vector<double> tau(static_cast<std::size_t>(batch), 0.3);
                std::vector<double> out(static_cast<std::size_t>(batch), 0.0);
                simd::rnea(massless, ws, q.data(), v.data(), tau.data(), out.data());
                expect_finite(out, "SIMD RNEA on massless revolute is finite");
                simd::aba(massless, ws, q.data(), v.data(), tau.data(), out.data());
                for (const double val : out) {
                    expect(std::isnan(val), "SIMD ABA poisons failed lanes with NaN");
                }
            }
        }

    } // namespace

    TestCases cases()
    {
        constexpr int W = articulus::simd::native_width_v<double>;
        return {
            { "empty_and_fixed<double, native>", [] { test_empty_and_fixed<W>(); } },
            { "singular_revolute<double, native>", [] { test_singular_revolute<W>(); } },
        };
    }

} // namespace articulus_test::simd_degenerate_models
