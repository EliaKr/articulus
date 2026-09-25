#include <articulus/cuda.hpp>

#include <articulus/algorithm/jacobian_time_derivative.hpp>

#include <cuda_runtime_api.h>

#include <string>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/cuda_batch_state.hpp"
#include "../support/random_tree_model.hpp"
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
                articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA Jacobian sync");
                batch.download_jacobian_time_derivative(packed);
                for (int robot = 0; robot < batch_size; ++robot) {
                    const auto r = static_cast<std::size_t>(robot);
                    if (is_frame) {
                        articulus::frame_jacobian_time_derivative(model, scalar,
                            data.q[r].data(), data.v[r].data(), index, expected.data(), reference);
                    } else {
                        articulus::body_jacobian_time_derivative(model, scalar, data.q[r].data(),
                            data.v[r].data(), index, expected.data(), reference);
                    }
                    for (std::size_t i = 0; i < expected.size(); ++i) {
                        expect_near(packed[i * batch_size + robot], expected[i], tolerance,
                            name + (is_frame ? " frame " : " body ") + std::to_string(index)
                                + " robot " + std::to_string(robot) + " dJ");
                    }
                }
            }
        }
    }

} // namespace

void run_cuda_jacobian_tests()
{
    for (const bool floating : { false, true }) {
        for (unsigned seed = 1; seed <= 3; ++seed) {
            const auto tree = articulus_test::random_tree::make_random_tree(
                50 * seed + (floating ? 3 : 0), floating, 8);
            for (const bool constrained : { false, true }) {
                const articulus::Model<double> model
                    = articulus_test::random_tree::build_random(tree, constrained);
                const std::string name = std::string("CUDA ") + (floating ? "floating " : "fixed ")
                    + (constrained ? "mimic " : "free ") + std::to_string(seed);
                check_parity<double>(model, seed, name + " double");
                check_parity<float>(model.cast<float>(), seed, name + " float");
            }
        }
    }
}
