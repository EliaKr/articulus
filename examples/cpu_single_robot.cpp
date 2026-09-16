#include "robot.hpp"

#include <array>
#include <iomanip>
#include <iostream>

int main()
{
    using T = double;
    const auto model = articulus::examples::make_chain_model<T>();
    articulus::Workspace<T> workspace(model);
    std::array<T, 7> q { 0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7 };
    std::array<T, 7> v { 0.2, 0.1, -0.3, 0.4, -0.1, 0.2, -0.2 };
    std::array<T, 7> a { -0.2, 0.3, 0.1, -0.4, 0.2, 0.1, 0.3 };
    std::array<T, 7> tau { };
    std::array<articulus::SE3<T>, 8> poses { };

    articulus::forward_kinematics(model, workspace, q.data(), poses.data());
    articulus::rnea(model, workspace, q.data(), v.data(), a.data(), tau.data());

    std::array<T, 7> recovered_a { };
    articulus::aba(model, workspace, q.data(), v.data(), tau.data(), recovered_a.data());
    std::cout << std::setprecision(10) << "CPU pose of link 7: [" << poses[7].translation.x << ", "
              << poses[7].translation.y << ", " << poses[7].translation.z << "]\n"
              << "CPU RNEA tau[0]: " << tau[0] << "\n"
              << "CPU ABA recovered a[0]: " << recovered_a[0] << "\n";
}
