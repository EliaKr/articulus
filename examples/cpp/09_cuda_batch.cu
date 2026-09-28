// Many robots at once on the GPU. The batch lives on the device (coordinate-major, robot fastest);
// the host uploads the states once, launches algorithms (asynchronous), and downloads only what it
// needs. Here: RNEA, CRBA, a frame Jacobian and an ABA round trip on N random states, checked
// against the scalar algorithms and timed.
#include "batch_workload.hpp"

#include <articulus/cuda.hpp>

#include <cuda_runtime_api.h>

using namespace articulus;
using namespace articulus::examples;

int main(int argc, char** argv)
{
    try {
        Args args(argc, argv,
            "Usage: 09_cuda_batch [--robot go2|a1|g1|talos|panda] [--robots 16384] [--frame NAME] "
            "[--repetitions 20]");
        const std::string name = args.robot({ "go2", "a1", "g1", "talos", "panda" });
        const int robots = args.integer("robots", 16384);
        const std::string frame_name = args.text("frame", default_frame(name));
        const int repetitions = args.integer("repetitions", 20);
        args.finish();
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
            std::printf("no CUDA device available: skipping\n");
            return EXIT_SUCCESS;
        }
        Robot robot = load_robot(name, name != "panda");
        const Model<double>& model = robot.model;
        const int nv = model.nv();
        const int frame = model.frame_index(frame_name);

        const BatchState<double> state = random_states(model, robots, 1);
        cuda::DeviceModel<double> device_model(model); // the model copied to the GPU
        cuda::Batch<double> batch(device_model, robots, cuda::LaunchConfig::automatic_config());
        batch.upload_state(state); // host -> device, once
        std::printf("%s: %d robots, nv=%d on the GPU\n", name.c_str(), robots, nv);
        const auto wait = [] {
            const cudaError_t status = cudaDeviceSynchronize();
            if (status != cudaSuccess) {
                throw std::runtime_error(
                    std::string("CUDA execution failed: ") + cudaGetErrorString(status));
            }
        };

        // ---- results, checked against the scalar algorithms
        // ---------------------------------------------
        BatchState<double> result(model, robots);
        Vec M(static_cast<std::size_t>(nv) * nv * robots),
            J(static_cast<std::size_t>(6) * nv * robots);
        cuda::rnea(device_model, batch); // asynchronous launches: nothing waits until a download
        cuda::crba(device_model, batch);
        cuda::frame_jacobian(device_model, batch, frame);
        wait();
        batch.download_tau(result);
        batch.download_mass_matrix(M);
        batch.download_jacobian(J);

        Workspace<double> workspace(model);
        Report report;
        double worst = 0;
        for (const int sample : { 0, robots / 2, robots - 1 }) {
            const Reference reference = scalar_reference(model, workspace, state, sample, frame);
            worst = std::max(worst, worst_error(reference, result.tau, M, J, robots, sample));
        }
        report.small(
            worst, 1e-9, "RNEA, CRBA and Jacobian of 3 sample robots match the scalar algorithms");

        cuda::aba(device_model, batch); // reads the device's q, v and the tau RNEA just left there
        wait();
        batch.download_accelerations(result);
        double roundtrip = 0;
        for (int c = 0; c < nv; ++c) {
            for (int r = 0; r < robots; ++r) {
                roundtrip = std::max(roundtrip, std::abs(result.a_at(c)[r] - state.a_at(c)[r]));
            }
        }
        report.small(roundtrip, 1e-7, "ABA(RNEA(a)) = a for every robot");

        // ---- speed
        // ---------------------------------------------------------------------------------------
        const double rnea_us = microseconds(repetitions, [&] {
            cuda::rnea(device_model, batch);
            wait();
        }) / robots;
        const double aba_us = microseconds(repetitions, [&] {
            cuda::aba(device_model, batch);
            wait();
        }) / robots;
        const double download_us
            = microseconds(repetitions, [&] { batch.download_tau(result); }) / robots;
        const double upload_us = microseconds(repetitions, [&] {
            batch.upload_state(state);
            wait();
        }) / robots;
        std::printf("per robot: RNEA %.4f us, ABA %.4f us on the device; download tau %.4f us, "
                    "upload q,v,a %.4f us\n",
            rnea_us, aba_us, download_us, upload_us);
        std::printf("(transfers cost as much as the kernels: upload once, chain algorithms with "
                    "nothing downloaded in between, download what you need)\n");
        return report.finish();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
