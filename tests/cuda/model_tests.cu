#include <articulus/cuda.hpp>

#include <articulus/algorithm/aba.hpp>
#include <articulus/algorithm/configuration.hpp>
#include <articulus/algorithm/jacobian.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/rnea.hpp>

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/test_runner.hpp"
using articulus_test::expect_near;

namespace
{

    template <class T> struct MetadataSnapshot
    {
        int has_position_limits { };
        T position_lower { };
        T position_upper { };
        int has_velocity_limit { };
        T velocity { };
        int has_effort_limit { };
        T effort { };
        int has_damping { };
        T damping { };
        int has_friction { };
        T friction { };
        T lower_q_first { };
        T upper_q_first { };
        T lower_q_second { };
        T upper_q_second { };
        T velocity_first { };
        T effort_first { };
        T velocity_second { };
        T effort_second { };
    };

    template <class T>
    __global__ void read_metadata_kernel(
        articulus::ModelView<T> model, MetadataSnapshot<T>* snapshot)
    {
        if (blockIdx.x != 0 || threadIdx.x != 0) {
            return;
        }

        const articulus::JointInfoView<T>& info = model.joint_info[1];
        snapshot->has_position_limits = info.limits.has_position_limits ? 1 : 0;
        snapshot->position_lower = info.limits.position_lower;
        snapshot->position_upper = info.limits.position_upper;
        snapshot->has_velocity_limit = info.limits.has_velocity_limit ? 1 : 0;
        snapshot->velocity = info.limits.velocity;
        snapshot->has_effort_limit = info.limits.has_effort_limit ? 1 : 0;
        snapshot->effort = info.limits.effort;
        snapshot->has_damping = info.has_damping ? 1 : 0;
        snapshot->damping = info.damping;
        snapshot->has_friction = info.has_friction ? 1 : 0;
        snapshot->friction = info.friction;
        snapshot->lower_q_first = model.lower_q_limits[0];
        snapshot->upper_q_first = model.upper_q_limits[0];
        snapshot->lower_q_second = model.lower_q_limits[1];
        snapshot->upper_q_second = model.upper_q_limits[1];
        snapshot->velocity_first = model.velocity_limits[0];
        snapshot->effort_first = model.effort_limits[0];
        snapshot->velocity_second = model.velocity_limits[1];
        snapshot->effort_second = model.effort_limits[1];
    }

} // namespace

template <class T> void test_cuda_model_metadata()
{
    articulus::Model<T> metadata_model;
    metadata_model.add_root();
    articulus::JointInfo<T> hinge_info;
    hinge_info.name = "hinge";
    hinge_info.limits = { true, T(-1.25), T(1.5), true, T(2.5), true, T(8.0) };
    hinge_info.has_damping = true;
    hinge_info.damping = T(0.15);
    hinge_info.has_friction = true;
    hinge_info.friction = T(0.03);
    metadata_model.add_body("hinge", 0, articulus::JointModel<T>::revolute({ 0, 0, 1 }),
        articulus::SE3<T>::identity(), articulus::SpatialInertia<T> { }, hinge_info);
    metadata_model.add_body(
        "free", 1, articulus::JointModel<T>::se3(), articulus::SE3<T>::identity());

    articulus::cuda::DeviceModel<T> metadata_device_model(metadata_model);

    MetadataSnapshot<T>* device_snapshot = nullptr;
    articulus::cuda::detail::check(
        cudaMalloc(reinterpret_cast<void**>(&device_snapshot), sizeof(MetadataSnapshot<T>)),
        "cudaMalloc metadata snapshot");
    read_metadata_kernel<T><<<1, 1>>>(metadata_device_model.view(), device_snapshot);
    articulus::cuda::detail::check(cudaGetLastError(), "metadata kernel launch");
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "metadata kernel synchronization");
    MetadataSnapshot<T> host_snapshot;
    articulus::cuda::detail::check(cudaMemcpy(&host_snapshot, device_snapshot,
                                       sizeof(MetadataSnapshot<T>), cudaMemcpyDeviceToHost),
        "cudaMemcpy metadata snapshot D2H");
    articulus::cuda::detail::check(cudaFree(device_snapshot), "cudaFree metadata snapshot");

    if (host_snapshot.has_position_limits != 1 || host_snapshot.has_velocity_limit != 1
        || host_snapshot.has_effort_limit != 1 || host_snapshot.has_damping != 1
        || host_snapshot.has_friction != 1) {
        throw std::runtime_error("CUDA joint metadata flags differ from CPU");
    }
    expect_near(host_snapshot.position_lower, T(-1.25), T(0),
        "CUDA joint position lower limit differs from CPU");
    expect_near(host_snapshot.position_upper, T(1.5), T(0),
        "CUDA joint position upper limit differs from CPU");
    expect_near(host_snapshot.velocity, T(2.5), T(0), "CUDA joint velocity limit differs from CPU");
    expect_near(host_snapshot.effort, T(8.0), T(0), "CUDA joint effort limit differs from CPU");
    expect_near(host_snapshot.damping, T(0.15), T(0), "CUDA joint damping differs from CPU");
    expect_near(host_snapshot.friction, T(0.03), T(0), "CUDA joint friction differs from CPU");
    expect_near(host_snapshot.lower_q_first, T(-1.25), T(0),
        "CUDA expanded lower q limit differs from CPU");
    expect_near(
        host_snapshot.upper_q_first, T(1.5), T(0), "CUDA expanded upper q limit differs from CPU");
    const T unbounded = std::numeric_limits<T>::max();
    expect_near(host_snapshot.lower_q_second, -unbounded, T(0),
        "CUDA multidof lower q limit differs from CPU");
    expect_near(host_snapshot.upper_q_second, unbounded, T(0),
        "CUDA multidof upper q limit differs from CPU");
    expect_near(host_snapshot.velocity_first, T(2.5), T(0),
        "CUDA expanded velocity limit differs from CPU");
    expect_near(
        host_snapshot.effort_first, T(8.0), T(0), "CUDA expanded effort limit differs from CPU");
    expect_near(host_snapshot.velocity_second, unbounded, T(0),
        "CUDA multidof velocity limit differs from CPU");
    expect_near(host_snapshot.effort_second, unbounded, T(0),
        "CUDA multidof effort limit differs from CPU");
}

articulus_test::TestCases cuda_model_cases()
{
    return {
        { "model_metadata<float>", [] { test_cuda_model_metadata<float>(); } },
        { "model_metadata<double>", [] { test_cuda_model_metadata<double>(); } },
    };
}
