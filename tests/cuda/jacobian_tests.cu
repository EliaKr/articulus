#include <articulus/algorithm/jacobian.hpp>
#include <articulus/cuda.hpp>

#include <articulus/algorithm/jacobian_time_derivative.hpp>

#include <cuda_runtime_api.h>

#include <string>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/cuda_ball_free_chain.hpp"
#include "../support/cuda_batch_state.hpp"
#include "../support/cuda_mimic_batch.hpp"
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
                            packed[robot * expected.size() + i], expected[i], tolerance, label + " dJ");
                        expect_near(rate_packed[robot * expected.size() + i], expected[i], tolerance,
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
                    expect_near(rate_packed[robot * expected.size() + i], expected[i], tolerance,
                        name + (rebuild ? " rebuilt" : " stale") + " CUDA rate cache");
                }
            }
        }
    }

} // namespace

// Body and frame Jacobians in Local and LocalWorldAligned against the CPU, and the full Jacobian
// cache of compute_jacobians against the per-target results.
template <class T> void test_cuda_jacobians_match_cpu()
{
    articulus_test::CudaBallFreeChain<T> chain;
    using Chain = articulus_test::CudaBallFreeChain<T>;
    const auto& model = chain.model;
    const int tool = chain.tool;
    constexpr int batch_size = Chain::batch_size;
    constexpr T jacobian_tolerance = Chain::jacobian_tolerance;
    const std::size_t jacobian_size = static_cast<std::size_t>(6) * model.nv() * batch_size;
    const auto device_jacobian = [&](auto compute, const char* label) {
        compute();
        articulus_test::synchronize_device(label);
        std::vector<T> jacobian(jacobian_size);
        chain.batch.download_jacobian(jacobian);
        return jacobian;
    };
    const std::vector<T> device_frame_jacobian = device_jacobian(
        [&] { articulus::cuda::frame_jacobian(chain.device_model, chain.batch, tool); },
        "CUDA frame Jacobian");
    const std::vector<T> device_world_frame_jacobian = device_jacobian(
        [&] {
            articulus::cuda::frame_jacobian(chain.device_model, chain.batch, tool,
                articulus::ReferenceFrame::LocalWorldAligned);
        },
        "CUDA world frame Jacobian");
    const std::vector<T> device_body_jacobian = device_jacobian(
        [&] { articulus::cuda::body_jacobian(chain.device_model, chain.batch, 2); },
        "CUDA body Jacobian");
    const std::vector<T> device_world_body_jacobian = device_jacobian(
        [&] {
            articulus::cuda::body_jacobian(
                chain.device_model, chain.batch, 2, articulus::ReferenceFrame::LocalWorldAligned);
        },
        "CUDA world body Jacobian");

    articulus::cuda::compute_jacobians(chain.device_model, chain.batch);
    articulus_test::synchronize_device("CUDA Jacobian cache");
    expect(chain.batch.has_jacobians(), "CUDA Jacobian cache is not valid");
    const std::vector<T> cached_body_jacobian = device_jacobian(
        [&] { articulus::cuda::body_jacobian(chain.device_model, chain.batch, 2); },
        "CUDA cached body Jacobian");
    for (std::size_t index = 0; index < cached_body_jacobian.size(); ++index) {
        expect_near(cached_body_jacobian[index], device_body_jacobian[index], jacobian_tolerance,
            "CUDA cached body Jacobian differs from target computation");
    }
    const std::vector<T> cached_frame_jacobian = device_jacobian(
        [&] { articulus::cuda::frame_jacobian(chain.device_model, chain.batch, tool); },
        "CUDA cached frame Jacobian");
    for (std::size_t index = 0; index < cached_frame_jacobian.size(); ++index) {
        expect_near(cached_frame_jacobian[index], device_frame_jacobian[index], jacobian_tolerance,
            "CUDA cached frame Jacobian differs from target computation");
    }

    articulus::Workspace<T> host_workspace(model);
    for (int env = 0; env < batch_size; ++env) {
        T q[11] { };
        T v[9] { };
        T a[9] { };
        chain.inputs(env, q, v, a);
        const auto expect_jacobian
            = [&](const std::vector<T>& device, const T* expected, const char* message) {
                  for (int column = 0; column < model.nv(); ++column) {
                      for (int row = 0; row < 6; ++row) {
                          expect_near(device[chain.jacobian_index(row, column, env)],
                              expected[6 * column + row], jacobian_tolerance, message);
                      }
                  }
              };
        T expected_frame_jacobian[54] { };
        articulus::frame_jacobian(model, host_workspace, q, tool, expected_frame_jacobian);
        expect_jacobian(
            device_frame_jacobian, expected_frame_jacobian, "CUDA frame Jacobian differs from CPU");
        T expected_world_frame_jacobian[54] { };
        articulus::frame_jacobian(model, host_workspace, q, tool, expected_world_frame_jacobian,
            articulus::ReferenceFrame::LocalWorldAligned);
        expect_jacobian(device_world_frame_jacobian, expected_world_frame_jacobian,
            "CUDA world frame Jacobian differs from CPU");
        T expected_body_jacobian[54] { };
        articulus::body_jacobian(model, host_workspace, q, 2, expected_body_jacobian);
        expect_jacobian(
            device_body_jacobian, expected_body_jacobian, "CUDA body Jacobian differs from CPU");
        T expected_world_body_jacobian[54] { };
        articulus::body_jacobian(model, host_workspace, q, 2, expected_world_body_jacobian,
            articulus::ReferenceFrame::LocalWorldAligned);
        expect_jacobian(device_world_body_jacobian, expected_world_body_jacobian,
            "CUDA world body Jacobian differs from CPU");
    }
}

// Mimic model: The World Jacobian of the last body.
template <class T> void test_cuda_mimic_jacobian(bool floating = false)
{
    articulus_test::cuda_mimic::MimicBatch<T> m(floating);
    const int nv = m.model.nv();
    const int jacobian_body = m.model.num_bodies() - 1;
    articulus::Workspace<T> workspace(m.model);
    std::vector<T> e_jacobian(
        static_cast<std::size_t>(6) * nv * articulus_test::cuda_mimic::MimicBatch<T>::batch_size);
    for (int environment = 0; environment < articulus_test::cuda_mimic::MimicBatch<T>::batch_size;
        ++environment) {
        std::vector<T> jacobian(static_cast<std::size_t>(6) * nv);
        articulus::body_jacobian(m.model, workspace, m.q[environment].data(), jacobian_body,
            jacobian.data(), articulus::ReferenceFrame::World);
        m.scatter(e_jacobian, jacobian, environment);
    }
    articulus::cuda::body_jacobian(
        m.device_model, m.batch, jacobian_body, articulus::ReferenceFrame::World);
    m.sync();
    std::vector<T> jacobian(e_jacobian.size());
    m.batch.download_jacobian(jacobian);
    m.compare(jacobian, e_jacobian, "CUDA mimic Jacobian differs from CPU");
}

// One case per random tree and precision: fixed/floating base, free/mimic-constrained.
articulus_test::TestCases cuda_jacobian_cases()
{
    articulus_test::TestCases cases;
    cases.push_back({ "mimic<float>", [] { test_cuda_mimic_jacobian<float>(); } });
    cases.push_back({ "mimic<double>", [] { test_cuda_mimic_jacobian<double>(); } });
    cases.push_back({ "mimic<float>(floating)", [] { test_cuda_mimic_jacobian<float>(true); } });
    cases.push_back({ "mimic<double>(floating)", [] { test_cuda_mimic_jacobian<double>(true); } });
    cases.push_back(
        { "jacobians_match_cpu<float>", [] { test_cuda_jacobians_match_cpu<float>(); } });
    cases.push_back(
        { "jacobians_match_cpu<double>", [] { test_cuda_jacobians_match_cpu<double>(); } });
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
