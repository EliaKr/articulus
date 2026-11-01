// articulus_parameter_cost: what per-robot parameters cost on the SIMD backend, in memory and at
// upload (the read path is timed by `articulus_benchmarks --parameters per-robot`).

#include "../support/parameter_cost.hpp"
#include "../support/models.hpp"
#include "../support/options.hpp"
#include "../support/state.hpp"

#include <articulus/algorithm/simd/inverse_mass_matrix.hpp>
#include <articulus/simd.hpp>

#include <malloc.h>

namespace
{
    using namespace articulus;
    using namespace articulus::benchmarks;

    std::size_t heap_bytes()
    {
        const struct mallinfo2 info = mallinfo2();
        return info.uordblks + info.hblkhd;
    }

    template <class T>
    void measure(const Options& options, const ModelSpec& spec, const Model<double>& model_double,
        std::string_view pose)
    {
        constexpr int Width = simd::native_width_v<T>;
        const Model<T> model = model_double.template cast<T>();
        const int robots = options.robots;
        const BatchState<T> state = make_state(model, robots, pose);
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        std::vector<T> tau(nv * robots), matrix(nv * nv * robots);

        const std::size_t before = heap_bytes();
        simd::Workspace<T, Width> workspace(model, robots, options.threads);
        simd::rnea(model, workspace, state.q.data(), state.v.data(), state.a.data(), tau.data());
        simd::aba(model, workspace, state.q.data(), state.v.data(), state.tau.data(), tau.data());
        simd::crba(model, workspace, state.q.data(), matrix.data());
        simd::inverse_mass_matrix(model, workspace, state.q.data(), matrix.data());
        const std::size_t batch_bytes = heap_bytes() - before;

        const auto inertias = varied_inertias(model, robots);
        const auto gravity = varied_gravity(model, robots);
        CostRow row { "SIMD", std::string(spec.name), sizeof(T) == 4 ? "float" : "double",
            model.nv(), model.num_bodies(), robots, batch_bytes };
        row.first_inertia_upload_ms = time_ms([&] { workspace.upload_inertias(inertias); });
        row.inertia_bytes = workspace.parameter_override_bytes();
        row.first_gravity_upload_ms = time_ms([&] { workspace.upload_gravity(gravity); });
        row.gravity_bytes = workspace.parameter_override_bytes() - row.inertia_bytes;
        row.inertia_upload_ms = median_ms([&] { workspace.upload_inertias(inertias); });
        const PartialUpload<T> partial(model, inertias, robots);
        row.partial_robots = static_cast<int>(partial.robots.size());
        row.partial_upload_ms
            = median_ms([&] { workspace.upload_inertias(partial.robots, partial.inertias); });
        row.print();
    }
}

int main(int argc, char** argv)
{
    try {
        Options defaults;
        defaults.robots = 4096;
        const Options options = parse_options(argc, argv, Executable::Host, defaults);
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
