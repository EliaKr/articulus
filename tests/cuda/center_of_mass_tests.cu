#include <articulus/cuda.hpp>

#include <articulus/algorithm/center_of_mass.hpp>

#include <cuda_runtime_api.h>

#include <string>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/cuda_batch_state.hpp"
#include "../support/random_tree_model.hpp"
#include "../support/test_runner.hpp"
using articulus_test::expect_near;

namespace
{

    void sync()
    {
        articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA center-of-mass sync");
    }

    // The CUDA center of mass, its Jacobian and their time derivatives against the scalar
    // routines, robot by robot (random tree, fixed or floating base, with or without mimic
    // joints; the CUDA kernels test for mimic joints at run time).
    template <class T>
    void check_parity(const articulus::Model<T>& model, unsigned seed, const std::string& name)
    {
        const int batch_size = 37;
        const int nv = model.nv();
        const T tolerance = std::is_same_v<T, float> ? T(2e-3) : T(1e-10);
        articulus_test::CudaBatchState<T> data(model, batch_size, seed);

        articulus::cuda::DeviceModel<T> device_model(model);
        articulus::cuda::Batch<T> batch(
            device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config());
        batch.upload_state(data.state);

        // Position first, then velocity (reusing the cached poses), then acceleration.
        std::vector<T> com(static_cast<std::size_t>(3) * batch_size), vcom(com), acom(com);
        articulus::cuda::center_of_mass(device_model, batch);
        sync();
        batch.download_center_of_mass(com);
        articulus::cuda::center_of_mass_velocity(device_model, batch);
        sync();
        batch.download_center_of_mass_velocity(vcom);
        articulus::cuda::center_of_mass_acceleration(device_model, batch);
        sync();
        batch.download_center_of_mass_acceleration(acom);
        // The earlier results are still valid: the state did not change.
        std::vector<T> com_again(com.size());
        batch.download_center_of_mass(com_again);

        std::vector<T> jacobian(static_cast<std::size_t>(3) * nv * batch_size),
            derivative(jacobian);
        articulus::cuda::center_of_mass_jacobian(device_model, batch);
        articulus::cuda::center_of_mass_jacobian_time_derivative(device_model, batch);
        sync();
        batch.download_center_of_mass_jacobian(jacobian);
        batch.download_center_of_mass_jacobian_time_derivative(derivative);

        // The joint-rate cache gives the same COM Jacobian derivative.
        articulus::cuda::compute_jacobians_time_derivative(device_model, batch);
        articulus::cuda::center_of_mass_jacobian_time_derivative(device_model, batch);
        sync();
        std::vector<T> derivative_rates(derivative.size());
        batch.download_center_of_mass_jacobian_time_derivative(derivative_rates);
        for (std::size_t i = 0; i < derivative.size(); ++i) {
            expect_near(derivative_rates[i], derivative[i], tolerance,
                name + " rate-cached COM Jacobian derivative");
        }

        articulus::Workspace<T> scalar(model);
        for (int robot = 0; robot < batch_size; ++robot) {
            const auto r = static_cast<std::size_t>(robot);
            articulus::Vec3<T> c, vc, ac;
            articulus::center_of_mass(
                model, scalar, data.q[r].data(), data.v[r].data(), data.a[r].data(), &c, &vc, &ac);
            const std::string label = name + " robot " + std::to_string(robot);
            for (int i = 0; i < 3; ++i) {
                const std::size_t at = static_cast<std::size_t>(i) * batch_size + robot;
                expect_near(com[at], c[i], tolerance, label + " COM");
                expect_near(com_again[at], c[i], tolerance, label + " COM after velocity");
                expect_near(vcom[at], vc[i], tolerance, label + " COM velocity");
                expect_near(acom[at], ac[i], tolerance, label + " COM acceleration");
            }
            std::vector<T> j(static_cast<std::size_t>(3) * nv), dj(j.size());
            articulus::center_of_mass_jacobian(model, scalar, data.q[r].data(), j.data());
            articulus::center_of_mass_jacobian_time_derivative(
                model, scalar, data.q[r].data(), data.v[r].data(), dj.data());
            for (std::size_t entry = 0; entry < j.size(); ++entry) {
                const std::size_t at = entry * batch_size + robot;
                expect_near(jacobian[at], j[entry], tolerance, label + " COM Jacobian");
                expect_near(
                    derivative[at], dj[entry], tolerance, label + " COM Jacobian derivative");
            }
        }
    }

} // namespace

// One case per random tree and precision: fixed/floating base, free/mimic-constrained.
articulus_test::TestCases cuda_center_of_mass_cases()
{
    articulus_test::TestCases cases;
    for (const bool floating : { false, true }) {
        for (unsigned seed = 1; seed <= 4; ++seed) {
            for (const bool constrained : { false, true }) {
                const std::string name = std::string(floating ? "floating " : "fixed ")
                    + (constrained ? "mimic " : "free ") + std::to_string(seed);
                const auto model = [floating, seed, constrained] {
                    const auto tree = articulus_test::random_tree::make_random_tree(
                        50 * seed + (floating ? 3 : 0), floating, 8);
                    return articulus_test::random_tree::build_random(tree, constrained);
                };
                cases.push_back({ "parity<double>[" + name + "]",
                    [=] { check_parity<double>(model(), seed, "CUDA " + name + " double"); } });
                cases.push_back({ "parity<float>[" + name + "]", [=] {
                                     check_parity<float>(
                                         model().cast<float>(), seed, "CUDA " + name + " float");
                                 } });
            }
        }
    }
    return cases;
}
