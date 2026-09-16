#include "robot.hpp"

#include <articulus/simd.hpp>

#include <iomanip>
#include <iostream>

int main()
{
    using T = float;
    constexpr int robots = 8;
    const auto model = articulus::examples::make_chain_model<T>();
    articulus::BatchState<T> input(model, robots);
    for (int robot = 0; robot < robots; ++robot) {
        for (int coordinate = 0; coordinate < model.nq(); ++coordinate) {
            input.q_at(coordinate)[robot] = T(0.02) * T(robot + coordinate + 1);
        }
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            input.v_at(coordinate)[robot] = T(0.01) * T(robot - coordinate);
            input.a_at(coordinate)[robot] = T(0.02) * T(coordinate + 1);
        }
    }

    articulus::simd::Batch<T> batch(model, robots);
    batch.upload_state(input);
    articulus::simd::rnea(model, batch);

    articulus::BatchState<T> output(model, robots);
    batch.download_tau(output);
    std::cout << std::setprecision(7) << "SIMD robots: " << robots
              << ", tau[robot 0, coordinate 0]: " << output.tau_at(0)[0] << '\n';
}
