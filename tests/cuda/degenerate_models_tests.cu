#include <articulus/cuda.hpp>

#include <cmath>
#include <string>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/cuda_device_array.hpp"
#include "../support/no_dof_models.hpp"
#include "../support/test_runner.hpp"

namespace
{

    namespace cu = articulus::cuda;
    namespace no_dof = articulus_test::no_dof;
    using articulus::Model;
    using articulus_test::DeviceArray;
    using articulus_test::expect;
    using articulus_test::expect_near;

    template <class T> constexpr T value_tolerance()
    {
        return std::is_same_v<T, float> ? T(1e-5) : T(1e-12);
    }

    template <class T>
    void check_zero_dof_cuda(const Model<T>& model, T expected_V, const char* name)
    {
        const T tol = value_tolerance<T>();
        cu::DeviceModel<T> device(model);
        for (const int size : { 0, 1, 5 }) {
            cu::Batch<T> batch(device, size);
            const std::vector<T> sentinel_V(static_cast<std::size_t>(size), T(123.45));
            const std::vector<T> sentinel_T(static_cast<std::size_t>(size), T(67.89));
            DeviceArray<T> d_V(sentinel_V);
            DeviceArray<T> d_T(sentinel_T);

            cu::rnea(device, batch);
            cu::aba(device, batch);
            cu::crba(device, batch);
            cu::potential_energy(device, batch, d_V.data, false);
            cu::kinetic_energy(device, batch, d_T.data, false);

            const auto V = d_V.download();
            const auto T_kin = d_T.download();
            for (int r = 0; r < size; ++r) {
                const std::size_t idx = static_cast<std::size_t>(r);
                expect(std::isfinite(V[idx]) && std::isfinite(T_kin[idx]),
                    std::string(name) + ": CUDA energies finite");
                expect_near(V[idx], expected_V, tol, std::string(name) + ": CUDA V analytical");
                expect_near(T_kin[idx], T(0), tol, std::string(name) + ": CUDA T == 0");
            }
        }
    }

    template <class T> void test_cuda_empty_and_fixed()
    {
        check_zero_dof_cuda<T>(no_dof::empty<T>(), T(0), "empty");
        check_zero_dof_cuda<T>(no_dof::root_only<T>(), T(0), "root_only");

        const Model<T> fixed_mass = no_dof::root_plus_fixed_mass<T>();
        const T expected_V = -no_dof::fixed_mass_value<T>() * fixed_mass.gravity().z
            * no_dof::fixed_mass_com_world<T>().z;
        check_zero_dof_cuda<T>(fixed_mass, expected_V, "root_plus_fixed_mass");
    }

    template <class T>
    void check_singular_revolute_cuda(const Model<T>& model, T expected_V, const char* name)
    {
        const T tol = value_tolerance<T>();
        cu::DeviceModel<T> device(model);
        for (const int size : { 0, 1, 5 }) {
            const std::size_t B = static_cast<std::size_t>(size);
            cu::Batch<T> batch(device, size);
            articulus::BatchState<T> state(model, size);
            state.q.assign(B, T(0.1));
            state.v.assign(B, T(0.2));
            state.a.assign(B, T(-0.1));
            state.tau.assign(B, T(0.3));
            batch.upload_state(state);
            batch.upload_tau(state);

            cu::rnea(device, batch);
            batch.download_tau(state);
            for (const T val : state.tau) {
                expect_near(val, T(0), tol, std::string(name) + ": CUDA RNEA == 0");
            }

            cu::crba(device, batch);
            std::vector<T> M(B, T(42.5));
            batch.download_mass_matrix(M);
            for (const T val : M) {
                expect_near(val, T(0), tol, std::string(name) + ": CUDA CRBA M == 0");
            }

            const std::vector<T> sentinel_V(B, T(123.45));
            const std::vector<T> sentinel_T(B, T(67.89));
            DeviceArray<T> d_V(sentinel_V);
            DeviceArray<T> d_T(sentinel_T);
            cu::potential_energy(device, batch, d_V.data, false);
            cu::kinetic_energy(device, batch, d_T.data, false);
            const auto V = d_V.download();
            const auto T_kin = d_T.download();
            for (int r = 0; r < size; ++r) {
                const std::size_t idx = static_cast<std::size_t>(r);
                expect_near(V[idx], expected_V, tol, std::string(name) + ": CUDA V analytical");
                expect_near(T_kin[idx], T(0), tol, std::string(name) + ": CUDA T == 0");
            }

            // Re-upload non-zero torques before ABA so RNEA's zero output does not mask tau.
            state.tau.assign(B, T(0.3));
            batch.upload_tau(state);
            cu::aba(device, batch);
            batch.download_accelerations(state);
            for (const T val : state.a) {
                expect(std::isnan(val),
                    std::string(name) + ": CUDA ABA poisons singular revolute with NaN");
            }
        }
    }

    template <class T> void test_cuda_singular_revolute()
    {
        check_singular_revolute_cuda<T>(no_dof::revolute_massless<T>(), T(0), "revolute_massless");

        const Model<T> point_mass = no_dof::revolute_point_mass_on_axis<T>();
        const T expected_V = -no_dof::point_mass_value<T>() * point_mass.gravity().z
            * no_dof::point_mass_com_world<T>().z;
        check_singular_revolute_cuda<T>(point_mass, expected_V, "revolute_point_mass_on_axis");
    }

} // namespace

articulus_test::TestCases cuda_degenerate_models_cases()
{
    return {
        { "empty_and_fixed<double>", test_cuda_empty_and_fixed<double> },
        { "empty_and_fixed<float>", test_cuda_empty_and_fixed<float> },
        { "singular_revolute<double>", test_cuda_singular_revolute<double> },
        { "singular_revolute<float>", test_cuda_singular_revolute<float> },
    };
}
