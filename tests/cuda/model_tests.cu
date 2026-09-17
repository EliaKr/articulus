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
using articulus_test::expect_near;

namespace
{

    struct MetadataSnapshot
    {
        int has_position_limits { };
        float position_lower { };
        float position_upper { };
        int has_velocity_limit { };
        float velocity { };
        int has_effort_limit { };
        float effort { };
        int has_damping { };
        float damping { };
        int has_friction { };
        float friction { };
        float lower_q_first { };
        float upper_q_first { };
        float lower_q_second { };
        float upper_q_second { };
        float velocity_first { };
        float effort_first { };
        float velocity_second { };
        float effort_second { };
    };

    __global__ void read_metadata_kernel(
        articulus::ModelView<float> model, MetadataSnapshot* snapshot)
    {
        if (blockIdx.x != 0 || threadIdx.x != 0) {
            return;
        }

        const articulus::JointInfoView<float>& info = model.joint_info[1];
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

void test_cuda_model_metadata()
{
    articulus::Model<float> metadata_model;
    metadata_model.add_root();
    articulus::JointInfo<float> hinge_info;
    hinge_info.name = "hinge";
    hinge_info.limits = { true, -1.25F, 1.5F, true, 2.5F, true, 8.0F };
    hinge_info.has_damping = true;
    hinge_info.damping = 0.15F;
    hinge_info.has_friction = true;
    hinge_info.friction = 0.03F;
    metadata_model.add_body("hinge", 0, articulus::JointModel<float>::revolute({ 0, 0, 1 }),
        articulus::SE3<float>::identity(), articulus::SpatialInertia<float> { }, hinge_info);
    metadata_model.add_body(
        "free", 1, articulus::JointModel<float>::se3(), articulus::SE3<float>::identity());

    articulus::cuda::DeviceModel<float> metadata_device_model(metadata_model);

    MetadataSnapshot* device_snapshot = nullptr;
    articulus::cuda::detail::check(
        cudaMalloc(reinterpret_cast<void**>(&device_snapshot), sizeof(MetadataSnapshot)),
        "cudaMalloc metadata snapshot");
    read_metadata_kernel<<<1, 1>>>(metadata_device_model.view(), device_snapshot);
    articulus::cuda::detail::check(cudaGetLastError(), "metadata kernel launch");
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "metadata kernel synchronization");
    MetadataSnapshot host_snapshot;
    articulus::cuda::detail::check(cudaMemcpy(&host_snapshot, device_snapshot,
                                       sizeof(MetadataSnapshot), cudaMemcpyDeviceToHost),
        "cudaMemcpy metadata snapshot D2H");
    articulus::cuda::detail::check(cudaFree(device_snapshot), "cudaFree metadata snapshot");

    if (host_snapshot.has_position_limits != 1 || host_snapshot.has_velocity_limit != 1
        || host_snapshot.has_effort_limit != 1 || host_snapshot.has_damping != 1
        || host_snapshot.has_friction != 1) {
        throw std::runtime_error("CUDA joint metadata flags differ from CPU");
    }
    expect_near(host_snapshot.position_lower, -1.25F, 0.0F,
        "CUDA joint position lower limit differs from CPU");
    expect_near(host_snapshot.position_upper, 1.5F, 0.0F,
        "CUDA joint position upper limit differs from CPU");
    expect_near(host_snapshot.velocity, 2.5F, 0.0F, "CUDA joint velocity limit differs from CPU");
    expect_near(host_snapshot.effort, 8.0F, 0.0F, "CUDA joint effort limit differs from CPU");
    expect_near(host_snapshot.damping, 0.15F, 0.0F, "CUDA joint damping differs from CPU");
    expect_near(host_snapshot.friction, 0.03F, 0.0F, "CUDA joint friction differs from CPU");
    expect_near(
        host_snapshot.lower_q_first, -1.25F, 0.0F, "CUDA expanded lower q limit differs from CPU");
    expect_near(
        host_snapshot.upper_q_first, 1.5F, 0.0F, "CUDA expanded upper q limit differs from CPU");
    const float unbounded = std::numeric_limits<float>::max();
    expect_near(host_snapshot.lower_q_second, -unbounded, 0.0F,
        "CUDA multidof lower q limit differs from CPU");
    expect_near(host_snapshot.upper_q_second, unbounded, 0.0F,
        "CUDA multidof upper q limit differs from CPU");
    expect_near(
        host_snapshot.velocity_first, 2.5F, 0.0F, "CUDA expanded velocity limit differs from CPU");
    expect_near(
        host_snapshot.effort_first, 8.0F, 0.0F, "CUDA expanded effort limit differs from CPU");
    expect_near(host_snapshot.velocity_second, unbounded, 0.0F,
        "CUDA multidof velocity limit differs from CPU");
    expect_near(host_snapshot.effort_second, unbounded, 0.0F,
        "CUDA multidof effort limit differs from CPU");
}

void run_cuda_model_tests() { test_cuda_model_metadata(); }
