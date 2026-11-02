#include <articulus/cuda.hpp>

#include <cuda_runtime_api.h>

#include <limits>
#include <stdexcept>
#include <vector>

#include "../support/cuda_mimic_batch.hpp"
#include "../support/models.hpp"
#include "../support/per_robot_parameters.hpp"
#include "../support/test_runner.hpp"

using namespace articulus_test;
using namespace articulus_test::per_robot;

namespace
{

    void wait() { articulus::cuda::detail::check(cudaDeviceSynchronize(), "parameter tests"); }

    // The primal algorithms overwrite a_data()/tau_data(), so every call starts from the inputs.
    template <class T>
    Results<T> batch_results(const articulus::cuda::DeviceModel<T>& model,
        articulus::cuda::Batch<T>& batch, const Inputs<T>& in)
    {
        namespace cuda = articulus::cuda;
        Results<T> out(in.state.nv, in.state.batch_size);
        const auto reset = [&] {
            wait();
            batch.upload_state(in.state);
            batch.upload_tau(in.state);
        };
        const auto fetch = [&](T* source, std::vector<T>& destination) {
            wait();
            batch.download(source, destination);
        };
        batch.upload_dq(in.dq);
        batch.upload_dv(in.dv);
        batch.upload_da(in.da);
        batch.upload_dtau(in.dtau);
        batch.upload_tau_bar(in.tau_bar);
        batch.upload_a_bar(in.a_bar);
        batch.upload_inverse_mass_matvec_vjp_y_bar(in.a_bar);

        reset();
        cuda::rnea(model, batch);
        fetch(batch.tau_data(), out.tau);
        reset();
        cuda::aba(model, batch);
        fetch(batch.a_data(), out.a);
        reset();
        cuda::crba(model, batch);
        wait();
        batch.download_mass_matrix(out.M);
        cuda::inverse_mass_matrix(model, batch);
        wait();
        batch.download_inverse_mass_matrix(out.Minv);
        reset();
        cuda::rnea_derivatives(model, batch);
        wait();
        batch.download_rnea_derivatives(out.dtau_dq, out.dtau_dv);
        reset();
        cuda::aba_derivatives(model, batch);
        wait();
        batch.download_aba_derivatives(out.ddq_dq, out.ddq_dv, out.ddq_dtau);
        reset();
        cuda::mass_matvec(model, batch);
        fetch(batch.mass_matvec_Mx_device(), out.Mx);
        reset();
        cuda::inverse_mass_matvec(model, batch);
        fetch(batch.inverse_mass_matvec_z_device(), out.z);
        reset();
        cuda::rnea_jvp(model, batch);
        fetch(batch.rnea_jvp_dtau_device(), out.jvp_dtau);
        reset();
        cuda::aba_jvp(model, batch);
        fetch(batch.aba_jvp_da_device(), out.jvp_da);
        reset();
        cuda::rnea_vjp(model, batch);
        fetch(batch.rnea_vjp_q_bar_device(), out.rnea_q_bar);
        fetch(batch.rnea_vjp_v_bar_device(), out.rnea_v_bar);
        fetch(batch.rnea_vjp_a_bar_device(), out.rnea_a_bar);
        reset();
        cuda::aba_vjp(model, batch);
        fetch(batch.aba_vjp_tau_bar_device(), out.aba_tau_bar);
        fetch(batch.aba_vjp_q_bar_device(), out.aba_q_bar);
        fetch(batch.aba_vjp_v_bar_device(), out.aba_v_bar);
        reset();
        cuda::mass_matvec_vjp(model, batch);
        fetch(batch.mass_matvec_vjp_q_bar_device(), out.mass_q_bar);
        fetch(batch.mass_matvec_vjp_x_bar_device(), out.mass_x_bar);
        reset();
        cuda::inverse_mass_matvec_vjp(model, batch);
        fetch(batch.inverse_mass_matvec_vjp_q_bar_device(), out.inverse_q_bar);
        fetch(batch.inverse_mass_matvec_vjp_x_bar_device(), out.inverse_x_bar);
        reset();
        cuda::center_of_mass(model, batch);
        wait();
        std::vector<T> com(static_cast<std::size_t>(3) * out.com.size());
        batch.download_center_of_mass(com);
        for (std::size_t robot = 0; robot < out.com.size(); ++robot) {
            out.com[robot]
                = { com[robot], com[robot + out.com.size()], com[robot + 2 * out.com.size()] };
        }
        return out;
    }

    // Every robot differs. batch_size is not a multiple of a block size.
    template <class T> void test_every_algorithm(const articulus::Model<T>& model)
    {
        constexpr int batch_size = 37;
        const Parameters<T> parameters = make_parameters(model, batch_size);
        const Inputs<T> in(model, batch_size);
        articulus::cuda::DeviceModel<T> device_model(model);
        articulus::cuda::Batch<T> batch(device_model, batch_size);
        batch.upload_inertias(parameters.inertias);
        batch.upload_gravity(parameters.gravity);
        expect_results_near(
            batch_results(device_model, batch, in), scalar_results(parameters.models, in));
    }

    // Uploads for some robots change only those; clearing restores the model's values.
    template <class T> void test_partial_upload_and_clear()
    {
        const articulus::Model<T> model = models::branching_tree<T>();
        constexpr int batch_size = 37;
        const Parameters<T> parameters = make_parameters(model, batch_size);
        const Inputs<T> in(model, batch_size);
        articulus::cuda::DeviceModel<T> device_model(model);
        articulus::cuda::Batch<T> batch(device_model, batch_size);
        expect(batch.parameter_override_bytes() == 0, "no upload, no memory");

        const std::vector<int> robots { 1, 20, batch_size - 1 };
        const int bodies = model.num_bodies();
        std::vector<articulus::SpatialInertia<T>> some(
            static_cast<std::size_t>(bodies) * robots.size());
        std::vector<articulus::Vec3<T>> some_gravity;
        for (std::size_t i = 0; i < robots.size(); ++i) {
            for (int body = 0; body < bodies; ++body) {
                some[static_cast<std::size_t>(body) * robots.size() + i]
                    = parameters.inertias[static_cast<std::size_t>(body) * batch_size + robots[i]];
            }
            some_gravity.push_back(parameters.gravity[static_cast<std::size_t>(robots[i])]);
        }
        batch.upload_inertias(robots, some);
        batch.upload_gravity(robots, some_gravity);
        expect(batch.parameter_override_bytes() > 0, "uploads hold memory");

        std::vector<articulus::Model<T>> expected(static_cast<std::size_t>(batch_size), model);
        for (const int robot : robots) {
            expected[static_cast<std::size_t>(robot)]
                = parameters.models[static_cast<std::size_t>(robot)];
        }
        expect_results_near(batch_results(device_model, batch, in), scalar_results(expected, in));

        batch.clear_parameter_overrides();
        expect(batch.parameter_override_bytes() == 0, "clearing frees the uploads");
        const std::vector<articulus::Model<T>> nominal(static_cast<std::size_t>(batch_size), model);
        expect_results_near(batch_results(device_model, batch, in), scalar_results(nominal, in));
    }

    template <class T> void test_shared_joint_dynamics(const articulus::Model<T>& model)
    {
        constexpr int batch_size = 37;
        const articulus::Model<T> shared = with_robot_joint_dynamics(model, 3);
        const Inputs<T> in(model, batch_size);
        articulus::cuda::DeviceModel<T> device_model(shared);
        articulus::cuda::Batch<T> batch(device_model, batch_size);
        expect(batch.parameter_override_bytes() == 0, "shared values hold no per-robot memory");
        const std::vector<articulus::Model<T>> models(static_cast<std::size_t>(batch_size), shared);
        expect_results_near(batch_results(device_model, batch, in), scalar_results(models, in));
    }

    template <class T> void test_per_robot_joint_dynamics(const articulus::Model<T>& model)
    {
        constexpr int batch_size = 37;
        const JointParameters<T> parameters = make_joint_parameters(model, batch_size);
        const Inputs<T> in(model, batch_size);
        articulus::cuda::DeviceModel<T> device_model(model);
        articulus::cuda::Batch<T> batch(device_model, batch_size);
        batch.upload_armature(parameters.armature);
        batch.upload_damping(parameters.damping);
        batch.upload_friction(parameters.friction, parameters.friction_velocity);
        expect(batch.parameter_override_bytes() > 0, "uploads hold memory");
        expect_results_near(
            batch_results(device_model, batch, in), scalar_results(parameters.models, in));
    }

    template <class T> void test_partial_joint_dynamics(const articulus::Model<T>& model)
    {
        constexpr int batch_size = 37;
        const int nv = model.nv();
        const articulus::Model<T> shared = with_robot_joint_dynamics(model, 1);
        const Inputs<T> in(model, batch_size);
        articulus::cuda::DeviceModel<T> device_model(shared);
        articulus::cuda::Batch<T> batch(device_model, batch_size);
        const std::vector<int> robots { 0, 20, batch_size - 1 };
        std::vector<T> armature, damping, friction, velocity;
        for (int i = 0; i < nv; ++i) {
            for (const int robot : robots) {
                armature.push_back(varied_armature<T>(i, robot + 10));
                damping.push_back(varied_damping<T>(i, robot + 10));
                friction.push_back(varied_friction<T>(i, robot + 10));
                velocity.push_back(varied_friction_velocity<T>(i, robot + 10));
            }
        }
        batch.upload_armature(robots, armature);
        batch.upload_damping(robots, damping);
        batch.upload_friction(robots, friction, velocity);
        std::vector<articulus::Model<T>> models(static_cast<std::size_t>(batch_size), shared);
        for (const int robot : robots) {
            models[static_cast<std::size_t>(robot)] = with_robot_joint_dynamics(model, robot + 10);
        }
        expect_results_near(batch_results(device_model, batch, in), scalar_results(models, in));

        batch.clear_parameter_overrides();
        expect(batch.parameter_override_bytes() == 0, "clearing frees the uploads");
        const std::vector<articulus::Model<T>> nominal(
            static_cast<std::size_t>(batch_size), shared);
        expect_results_near(batch_results(device_model, batch, in), scalar_results(nominal, in));
    }

    template <class T> void test_invalid_joint_dynamics()
    {
        const articulus::Model<T> model = models::branching_tree<T>();
        articulus::cuda::DeviceModel<T> device_model(model);
        articulus::cuda::Batch<T> batch(device_model, 3);
        const std::size_t count = static_cast<std::size_t>(model.nv()) * 3;
        std::vector<T> good(count, T(0.1));
        std::vector<T> negative = good;
        negative[1] = T(-1);
        std::vector<T> zero = good;
        zero[1] = T(0);
        expect_throws_as<std::invalid_argument>(
            [&] { batch.upload_armature(std::vector<T>(1)); }, "wrong count");
        expect_throws_as<std::invalid_argument>(
            [&] { batch.upload_damping(negative); }, "negative damping");
        expect_throws_as<std::invalid_argument>(
            [&] { batch.upload_friction(good, zero); }, "zero scale");
        expect_throws_as<std::invalid_argument>(
            [&] { batch.upload_armature({ 0, 0 }, std::vector<T>(count * 2 / 3)); },
            "repeated robot");
        expect(batch.parameter_override_bytes() == 0, "a rejected upload holds no memory");
    }

    template <class T> void test_invalid_uploads()
    {
        const articulus::Model<T> model = models::branching_tree<T>();
        articulus::cuda::DeviceModel<T> device_model(model);
        articulus::cuda::Batch<T> batch(device_model, 3);
        std::vector<articulus::SpatialInertia<T>> inertias(
            static_cast<std::size_t>(model.num_bodies()) * 3, model.inertia()[1]);
        expect_throws_as<std::invalid_argument>(
            [&] { batch.upload_inertias(std::vector<articulus::SpatialInertia<T>>(1)); },
            "wrong inertia count");
        expect_throws_as<std::invalid_argument>(
            [&] { batch.upload_gravity(std::vector<articulus::Vec3<T>>(1)); },
            "wrong gravity count");
        expect_throws_as<std::invalid_argument>(
            [&] { batch.upload_gravity({ 3 }, { articulus::Vec3<T> { } }); }, "robot out of range");
        expect_throws_as<std::invalid_argument>(
            [&] { batch.upload_gravity({ 1, 1 }, std::vector<articulus::Vec3<T>>(2)); },
            "repeated robot");
        inertias[2].mass = T(-1);
        expect_throws_as<std::invalid_argument>(
            [&] { batch.upload_inertias(inertias); }, "negative mass");
        inertias[2].mass = std::numeric_limits<T>::infinity();
        expect_throws_as<std::invalid_argument>(
            [&] { batch.upload_inertias(inertias); }, "non-finite mass");
        expect(batch.parameter_override_bytes() == 0, "a rejected upload holds no memory");
    }

} // namespace

articulus_test::TestCases cuda_parameters_cases()
{
    return {
        { "every_algorithm<float>",
            [] { test_every_algorithm<float>(models::branching_tree<float>()); } },
        { "every_algorithm<double>",
            [] { test_every_algorithm<double>(models::branching_tree<double>()); } },
        { "every_algorithm_mimic<float>",
            [] { test_every_algorithm<float>(cuda_mimic::make_mimic_model<float>(false)); } },
        { "every_algorithm_mimic<double>",
            [] { test_every_algorithm<double>(cuda_mimic::make_mimic_model<double>(false)); } },
        { "every_algorithm_mimic_floating<double>",
            [] { test_every_algorithm<double>(cuda_mimic::make_mimic_model<double>(true)); } },
        { "partial_upload_and_clear<float>", [] { test_partial_upload_and_clear<float>(); } },
        { "partial_upload_and_clear<double>", [] { test_partial_upload_and_clear<double>(); } },
        { "invalid_uploads<double>", [] { test_invalid_uploads<double>(); } },
        { "joint_dynamics_shared<double>",
            [] { test_shared_joint_dynamics<double>(models::branching_tree<double>()); } },
        { "joint_dynamics_shared<float>",
            [] { test_shared_joint_dynamics<float>(models::branching_tree<float>()); } },
        { "joint_dynamics_shared_mimic<double>",
            [] {
                test_shared_joint_dynamics<double>(cuda_mimic::make_mimic_model<double>(false));
            } },
        { "joint_dynamics_per_robot<double>",
            [] { test_per_robot_joint_dynamics<double>(models::branching_tree<double>()); } },
        { "joint_dynamics_per_robot_mimic<double>",
            [] {
                test_per_robot_joint_dynamics<double>(cuda_mimic::make_mimic_model<double>(false));
            } },
        { "joint_dynamics_per_robot_mimic_floating<double>",
            [] {
                test_per_robot_joint_dynamics<double>(cuda_mimic::make_mimic_model<double>(true));
            } },
        { "joint_dynamics_partial<double>",
            [] { test_partial_joint_dynamics<double>(models::branching_tree<double>()); } },
        { "joint_dynamics_partial_mimic<double>",
            [] {
                test_partial_joint_dynamics<double>(cuda_mimic::make_mimic_model<double>(false));
            } },
        { "joint_dynamics_invalid<double>", [] { test_invalid_joint_dynamics<double>(); } },
    };
}
