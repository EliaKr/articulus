#pragma once

#include <articulus/spatial/force.hpp>

#include <cstddef>
#include <vector>

namespace articulus_test
{

    template <class T>
    void set_batched_external_force(std::vector<T>& values, int body, int batch_size,
        int environment, const articulus::SpatialForce<T>& force)
    {
        // Robot-major (batch, bodies, 6): the body count is the array's size per robot.
        const std::size_t bodies = values.size() / (6 * static_cast<std::size_t>(batch_size));
        const auto index = [&](int component) {
            return (static_cast<std::size_t>(environment) * bodies + body) * 6 + component;
        };
        values[index(0)] = force.torque.x;
        values[index(1)] = force.torque.y;
        values[index(2)] = force.torque.z;
        values[index(3)] = force.force.x;
        values[index(4)] = force.force.y;
        values[index(5)] = force.force.z;
    }

    template <class T>
    articulus::SpatialForce<T> get_batched_external_force(
        const std::vector<T>& values, int body, int batch_size, int environment)
    {
        // Robot-major (batch, bodies, 6): the body count is the array's size per robot.
        const std::size_t bodies = values.size() / (6 * static_cast<std::size_t>(batch_size));
        const auto index = [&](int component) {
            return (static_cast<std::size_t>(environment) * bodies + body) * 6 + component;
        };
        return { { values[index(0)], values[index(1)], values[index(2)] },
            { values[index(3)], values[index(4)], values[index(5)] } };
    }

} // namespace articulus_test
