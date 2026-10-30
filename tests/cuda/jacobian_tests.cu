#include <articulus/cuda.hpp>

#include <articulus/algorithm/jacobian_time_derivative.hpp>

#include <cuda_runtime_api.h>

#include <string>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/cuda_batch_state.hpp"
#include "../support/random_tree_model.hpp"
#include "../support/test_runner.hpp"
using articulus_test::expect;
using articulus_test::expect_near;

namespace
{

    // The CUDA time derivative of every body and frame Jacobian, in every reference
    // convention, against the scalar routine robot by robot.
    template <class T>
    void check_parity(const articulus::Model<T>& model, unsigned seed, const std::string& name)
    {
        using articulus::ReferenceFrame;
        const int batch_size = 37;
        const int nv = model.nv();
        const T tolerance = std::is_same_v<T, float> ? T(2e-3) : T(1e-10);
        articulus_test::CudaBatchState<T> data(model, batch_size, seed);
        articulus::cuda::DeviceModel<T> device_model(model);
        articulus::cuda::Batch<T> batch(
            device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config());
        batch.upload_state(data.state);

        // A second batch with the joint-rate cache computed up front.
        articulus::cuda::Batch<T> cached_batch(
            device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config());
        cached_batch.upload_state(data.state);
        articulus::cuda::compute_jacobians_time_derivative(device_model, cached_batch);
        articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA rate cache sync");
        expect(cached_batch.has_jacobians() && cached_batch.has_jacobian_rates(),
            name + " CUDA rate cache state");
        std::vector<T> rate_packed(static_cast<std::size_t>(6) * nv * batch_size);

        articulus::Workspace<T> scalar(model);
        std::vector<T> packed(static_cast<std::size_t>(6) * nv * batch_size);
        std::vector<T> expected(static_cast<std::size_t>(6) * nv);
        const int bodies = model.num_bodies();
        for (int target = 1; target < bodies + model.num_frames(); ++target) {
            const bool is_frame = target >= bodies;
            const int index = is_frame ? target - bodies : target;
            for (const ReferenceFrame reference : { ReferenceFrame::Local,
                     ReferenceFrame::LocalWorldAligned, ReferenceFrame::World }) {
                if (is_frame) {
                    articulus::cuda::frame_jacobian_time_derivative(
                        device_model, batch, index, reference);
                } else {
                    articulus::cuda::body_jacobian_time_derivative(
                        device_model, batch, index, reference);
                }
                if (is_frame) {
                    articulus::cuda::frame_jacobian_time_derivative(
                        device_model, cached_batch, index, reference);
                } else {
                    articulus::cuda::body_jacobian_time_derivative(
                        device_model, cached_batch, index, reference);
                }
                articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA Jacobian sync");
                batch.download_jacobian_time_derivative(packed);
                cached_batch.download_jacobian_time_derivative(rate_packed);
                for (int robot = 0; robot < batch_size; ++robot) {
                    const auto r = static_cast<std::size_t>(robot);
                    if (is_frame) {
                        articulus::frame_jacobian_time_derivative(model, scalar, data.q[r].data(),
                            data.v[r].data(), index, expected.data(), reference);
                    } else {
                        articulus::body_jacobian_time_derivative(model, scalar, data.q[r].data(),
                            data.v[r].data(), index, expected.data(), reference);
                    }
                    for (std::size_t i = 0; i < expected.size(); ++i) {
                        const std::string label = name + (is_frame ? " frame " : " body ")
                            + std::to_string(index) + " robot " + std::to_string(robot);
                        expect_near(
                            packed[i * batch_size + robot], expected[i], tolerance, label + " dJ");
                        expect_near(rate_packed[i * batch_size + robot], expected[i], tolerance,
                            label + " rate-cached dJ");
                    }
                }
            }
        }

        // A new state invalidates the caches: the next query uses the new velocities, not the
        // stale rates, and rebuilding the cache gives the same result again.
        articulus_test::CudaBatchState<T> other(model, batch_size, seed + 101);
        cached_batch.upload_state(other.state);
        expect(!cached_batch.has_jacobian_rates(), name + " CUDA rate cache survives a new state");
        const int last = bodies - 1;
        for (const bool rebuild : { false, true }) {
            if (rebuild) {
                articulus::cuda::compute_jacobians_time_derivative(device_model, cached_batch);
            }
            articulus::cuda::body_jacobian_time_derivative(device_model, cached_batch, last);
            articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA Jacobian sync");
            cached_batch.download_jacobian_time_derivative(rate_packed);
            for (int robot = 0; robot < batch_size; ++robot) {
                const auto r = static_cast<std::size_t>(robot);
                articulus::body_jacobian_time_derivative(
                    model, scalar, other.q[r].data(), other.v[r].data(), last, expected.data());
                for (std::size_t i = 0; i < expected.size(); ++i) {
                    expect_near(rate_packed[i * batch_size + robot], expected[i], tolerance,
                        name + (rebuild ? " rebuilt" : " stale") + " CUDA rate cache");
                }
            }
        }
    }

} // namespace

// One case per random tree and precision: fixed/floating base, free/mimic-constrained.
articulus_test::TestCases cuda_jacobian_cases()
{
    articulus_test::TestCases cases;
    for (const bool floating : { false, true }) {
        for (unsigned seed = 1; seed <= 3; ++seed) {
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
