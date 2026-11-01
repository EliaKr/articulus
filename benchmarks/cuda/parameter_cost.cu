// articulus_cuda_parameter_cost: what per-robot parameters cost on the CUDA backend, in device
// memory and at upload (the read path is timed by `articulus_cuda_benchmarks --parameters
// per-robot`).

#include "../support/models.hpp"
#include "../support/options.hpp"
#include "../support/parameter_cost.hpp"
#include "../support/state.hpp"

#include <articulus/cuda.hpp>

#include <cuda_runtime_api.h>

namespace
{
    using namespace articulus;
    using namespace articulus::benchmarks;

    std::size_t device_bytes_used()
    {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        cuda::detail::check(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
        return total_bytes - free_bytes;
    }

    template <class T>
    void measure(const Options& options, const ModelSpec& spec, const Model<double>& model_double,
        std::string_view pose)
    {
        const Model<T> model = model_double.template cast<T>();
        const int robots = options.robots;
        const BatchState<T> state = make_state(model, robots, pose);

        cuda::DeviceModel<T> device_model(model);
        const std::size_t before = device_bytes_used();
        cuda::Batch<T> batch(device_model, robots);
        batch.upload_state(state);
        batch.upload_tau(state);
        cuda::rnea(device_model, batch);
        cuda::aba(device_model, batch);
        cuda::crba(device_model, batch);
        cuda::inverse_mass_matrix(device_model, batch);
        cuda::detail::check(cudaDeviceSynchronize(), "cost synchronization");
        const std::size_t batch_bytes = device_bytes_used() - before;

        const auto inertias = varied_inertias(model, robots);
        const auto gravity = varied_gravity(model, robots);
        CostRow row { "CUDA", std::string(spec.name), sizeof(T) == 4 ? "float" : "double",
            model.nv(), model.num_bodies(), robots, batch_bytes };
        row.first_inertia_upload_ms = time_ms([&] { batch.upload_inertias(inertias); });
        row.inertia_bytes = batch.parameter_override_bytes();
        row.first_gravity_upload_ms = time_ms([&] { batch.upload_gravity(gravity); });
        row.gravity_bytes = batch.parameter_override_bytes() - row.inertia_bytes;
        row.inertia_upload_ms = median_ms([&] { batch.upload_inertias(inertias); });
        const PartialUpload<T> partial(model, inertias, robots);
        row.partial_robots = static_cast<int>(partial.robots.size());
        row.partial_upload_ms
            = median_ms([&] { batch.upload_inertias(partial.robots, partial.inertias); });
        row.print();
    }
}

int main(int argc, char** argv)
{
    try {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
            std::cout << "no CUDA device available: skipping\n";
            return 77;
        }
        Options defaults;
        defaults.robots = 4096;
        const Options options = parse_options(argc, argv, Executable::Cuda, defaults);
        CostRow::print_header();
        for_each_precision(options, [&](auto tag) {
            using T = typename decltype(tag)::type;
            for_each_model_pose(options,
                [&](const ModelSpec& spec, const Model<double>& model, const KinematicsTargets&,
                    std::string_view pose) { measure<T>(options, spec, model, pose); });
        });
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
