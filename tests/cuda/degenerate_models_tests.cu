#include <articulus/cuda.hpp>

#include <cmath>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/cuda_device_array.hpp"
#include "../support/test_runner.hpp"

namespace
{

    namespace cu = articulus::cuda;
    using articulus::JointModel;
    using articulus::Mat3;
    using articulus::Model;
    using articulus::SE3;
    using articulus::SpatialInertia;
    using articulus_test::DeviceArray;
    using articulus_test::expect;
    using articulus_test::expect_near;

    void check_zero_dof_cuda(const Model<double>& model, const char* name)
    {
        cu::DeviceModel<double> device(model);
        for (const int size : { 1, 5 }) {
            cu::Batch<double> batch(device, size);
            DeviceArray<double> d_V(size), d_T(size);
            cu::rnea(device, batch);
            cu::aba(device, batch);
            cu::crba(device, batch);
            cu::potential_energy(device, batch, d_V.data, false);
            cu::kinetic_energy(device, batch, d_T.data, false);
            const auto V = d_V.download();
            const auto T = d_T.download();
            for (int r = 0; r < size; ++r) {
                expect(std::isfinite(V[r]) && std::isfinite(T[r]),
                    std::string(name) + ": CUDA energies finite");
                expect_near(T[r], 0.0, 1e-12, std::string(name) + ": CUDA T == 0");
            }
        }
    }

    void test_cuda_empty_and_fixed()
    {
        check_zero_dof_cuda(Model<double> { }, "empty");
        Model<double> root_only;
        root_only.add_root();
        check_zero_dof_cuda(root_only, "root_only");

        Model<double> fixed_mass;
        fixed_mass.add_root();
        fixed_mass.add_body("fixed", 0, JointModel<double>::fixed(),
            SE3<double> { articulus::SO3<double>::identity(), { 0.0, 0.0, 0.5 } },
            SpatialInertia<double>::from_com(
                2.0, { 0.0, 0.0, 0.0 }, Mat3<double>::identity() * 0.1));
        check_zero_dof_cuda(fixed_mass, "root_plus_fixed_mass");
    }

    void test_cuda_singular_revolute()
    {
        Model<double> massless;
        massless.add_root();
        massless.add_body("massless_rev", 0, JointModel<double>::revolute({ 0.0, 0.0, 1.0 }),
            SE3<double>::identity(),
            SpatialInertia<double>::from_com(0.0, { 0.0, 0.0, 0.0 }, Mat3<double>::zero()));

        cu::DeviceModel<double> device(massless);
        constexpr int size = 5;
        cu::Batch<double> batch(device, size);
        articulus::BatchState<double> state(massless, size);
        state.q.assign(size, 0.1);
        state.v.assign(size, 0.2);
        state.tau.assign(size, 0.3);
        batch.upload_state(state);
        batch.upload_tau(state);
        cu::rnea(device, batch);
        batch.download_tau(state);
        for (const double val : state.tau) {
            expect(std::isfinite(val), "CUDA RNEA on massless revolute is finite");
        }
        cu::aba(device, batch);
        batch.download_accelerations(state);
        for (const double val : state.a) {
            expect(std::isnan(val), "CUDA ABA poisons singular massless revolute with NaN");
        }
    }

} // namespace

articulus_test::TestCases cuda_degenerate_models_cases()
{
    return {
        { "empty_and_fixed<double>", test_cuda_empty_and_fixed },
        { "singular_revolute<double>", test_cuda_singular_revolute },
    };
}
