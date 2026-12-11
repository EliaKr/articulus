#include <articulus/algorithm/constrained_dynamics_jvp.hpp>
#include <articulus/algorithm/constrained_dynamics_vjp.hpp>
#include <articulus/algorithm/contacts_jvp.hpp>
#include <articulus/algorithm/contacts_vjp.hpp>
#include <articulus/algorithm/step_jvp.hpp>
#include <articulus/algorithm/step_vjp.hpp>
#include <articulus/articulus.hpp>
#include <articulus/cuda.hpp>

#include <cuda_runtime_api.h>

#include <cmath>
#include <limits>
#include <random>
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
            out.com[robot] = { com[3 * robot], com[3 * robot + 1], com[3 * robot + 2] };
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
                some[i * bodies + body]
                    = parameters.inertias[static_cast<std::size_t>(robots[i]) * bodies + body];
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
        for (const int robot : robots) {
            for (int i = 0; i < nv; ++i) {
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

    template <class T>
    void test_placements_every_algorithm(
        const articulus::Model<T>& model, bool also_vary_inertias = false)
    {
        namespace cuda = articulus::cuda;
        const int batch_size = 7;
        const PlacementParameters<T> parameters
            = make_placement_parameters(model, batch_size, also_vary_inertias);
        const Inputs<T> in(model, batch_size);
        cuda::DeviceModel<T> device_model(model);
        cuda::Batch<T> batch(device_model, batch_size);
        expect(batch.parameter_override_bytes() == 0, "no placement bytes before upload");
        batch.upload_placements(parameters.placements);
        if (also_vary_inertias) {
            batch.upload_inertias(parameters.inertias);
            batch.upload_gravity(parameters.gravity);
        }
        expect(batch.parameter_override_bytes() > 0, "placement bytes allocated");
        expect_results_near(
            batch_results(device_model, batch, in), scalar_results(parameters.models, in));

        // Check FK body poses and body Jacobian.
        wait();
        batch.upload_state(in.state);
        cuda::forward_kinematics(device_model, batch);
        wait();
        std::vector<articulus::SE3<T>> poses(
            static_cast<std::size_t>(batch_size) * model.num_bodies());
        batch.download_body_poses(poses);
        const int target_body = model.num_bodies() - 1;
        cuda::body_jacobian(device_model, batch, target_body);
        wait();
        std::vector<T> J_batch(static_cast<std::size_t>(batch_size) * 6 * model.nv());
        batch.download_jacobian(J_batch);
        const T tol = std::is_same_v<T, float> ? T(5e-4) : T(1e-11);
        for (int robot = 0; robot < batch_size; ++robot) {
            const articulus::Model<T>& rm = parameters.models[static_cast<std::size_t>(robot)];
            articulus::Workspace<T> sw(rm);
            const T* q_r = in.state.q.data() + static_cast<std::size_t>(robot) * model.nq();
            articulus::forward_kinematics(rm, sw, q_r);
            for (int body = 0; body < model.num_bodies(); ++body) {
                const articulus::SE3<T>& got
                    = poses[static_cast<std::size_t>(robot) * model.num_bodies() + body];
                const articulus::SE3<T>& ref = sw.pose[static_cast<std::size_t>(body)];
                expect_vec_near(got.translation, ref.translation, tol, "cuda placement fk trans");
                for (int entry = 0; entry < 9; ++entry) {
                    expect_near(got.rotation.matrix().v[entry], ref.rotation.matrix().v[entry], tol,
                        "cuda placement fk rot");
                }
            }
            std::vector<T> J_ref(static_cast<std::size_t>(6) * model.nv());
            articulus::body_jacobian(rm, sw, q_r, target_body, J_ref.data());
            for (int entry = 0; entry < 6 * model.nv(); ++entry) {
                expect_near(J_batch[static_cast<std::size_t>(robot) * 6 * model.nv() + entry],
                    J_ref[static_cast<std::size_t>(entry)], tol, "cuda placement body jacobian");
            }
        }
    }

    template <class T> void test_placements_device_and_partial()
    {
        namespace cuda = articulus::cuda;
        const articulus::Model<T> model = models::branching_tree<T>();
        const int batch_size = 7;
        const int bodies = model.num_bodies();
        const PlacementParameters<T> parameters
            = make_placement_parameters(model, batch_size, true);
        const Inputs<T> in(model, batch_size);
        cuda::DeviceModel<T> device_model(model);

        // Upload order invariance: inertias then placements.
        {
            cuda::Batch<T> batch(device_model, batch_size);
            batch.upload_inertias(parameters.inertias);
            batch.upload_placements(parameters.placements);
            batch.upload_gravity(parameters.gravity);
            expect_results_near(
                batch_results(device_model, batch, in), scalar_results(parameters.models, in));
        }

        // Device upload_placements_device + upload_translations_device parity with host uploads.
        {
            cuda::Batch<T> host_b(device_model, batch_size);
            cuda::Batch<T> dev_b(device_model, batch_size);
            const std::vector<int> robots { 0, 3, 6 };
            std::vector<articulus::SE3<T>> some_poses;
            std::vector<T> pose_rows;
            std::vector<articulus::Model<T>> expected(static_cast<std::size_t>(batch_size), model);
            for (const int robot : robots) {
                std::vector<articulus::SE3<T>> own(static_cast<std::size_t>(bodies));
                for (int body = 0; body < bodies; ++body) {
                    const articulus::SE3<T>& p
                        = parameters.placements[static_cast<std::size_t>(robot) * bodies + body];
                    own[static_cast<std::size_t>(body)] = p;
                    some_poses.push_back(p);
                    const articulus::Quaternion<T> q = p.rotation.quaternion();
                    pose_rows.push_back(q.w);
                    pose_rows.push_back(q.x);
                    pose_rows.push_back(q.y);
                    pose_rows.push_back(q.z);
                    pose_rows.push_back(p.translation.x);
                    pose_rows.push_back(p.translation.y);
                    pose_rows.push_back(p.translation.z);
                }
                expected[static_cast<std::size_t>(robot)] = model.with_placements(own);
            }
            host_b.upload_placements(robots, some_poses);
            auto d_poses = cuda::detail::allocate_buffer<T>(pose_rows.size());
            auto d_robots = cuda::detail::allocate_buffer<int>(robots.size());
            cuda::detail::copy_to_device(d_poses, pose_rows.data(), pose_rows.size());
            cuda::detail::copy_to_device(d_robots, robots.data(), robots.size());
            dev_b.upload_placements_device(
                d_poses.get(), d_robots.get(), static_cast<int>(robots.size()));
            wait();
            expect_results_near(
                batch_results(device_model, host_b, in), scalar_results(expected, in));
            expect_results_near(
                batch_results(device_model, dev_b, in), scalar_results(expected, in));

            // Translation-only update on robot 3 preserving its custom rotations.
            std::vector<articulus::Vec3<T>> shifted(static_cast<std::size_t>(bodies));
            std::vector<T> trans_rows;
            std::vector<articulus::SE3<T>> updated_pose = expected[3].placements();
            for (int body = 0; body < bodies; ++body) {
                shifted[static_cast<std::size_t>(body)]
                    = updated_pose[static_cast<std::size_t>(body)].translation
                    + articulus::Vec3<T> { T(0.05) * T(body), T(-0.02), T(0.03) };
                updated_pose[static_cast<std::size_t>(body)].translation
                    = shifted[static_cast<std::size_t>(body)];
                trans_rows.push_back(shifted[static_cast<std::size_t>(body)].x);
                trans_rows.push_back(shifted[static_cast<std::size_t>(body)].y);
                trans_rows.push_back(shifted[static_cast<std::size_t>(body)].z);
            }
            host_b.upload_translations({ 3 }, shifted);
            auto d_trans = cuda::detail::allocate_buffer<T>(trans_rows.size());
            const int single_robot = 3;
            auto d_single = cuda::detail::allocate_buffer<int>(1);
            cuda::detail::copy_to_device(d_trans, trans_rows.data(), trans_rows.size());
            cuda::detail::copy_to_device(d_single, &single_robot, 1);
            dev_b.upload_translations_device(d_trans.get(), d_single.get(), 1);
            wait();
            expected[3] = model.with_placements(updated_pose);
            expect_results_near(
                batch_results(device_model, host_b, in), scalar_results(expected, in));
            expect_results_near(
                batch_results(device_model, dev_b, in), scalar_results(expected, in));

            host_b.clear_parameter_overrides();
            expect(host_b.parameter_override_bytes() == 0, "clearing placements frees bytes");
            const std::vector<articulus::Model<T>> nominal(
                static_cast<std::size_t>(batch_size), model);
            expect_results_near(
                batch_results(device_model, host_b, in), scalar_results(nominal, in));
        }
    }

    template <class T> void test_placements_invalid()
    {
        const articulus::Model<T> model = models::branching_tree<T>();
        articulus::cuda::DeviceModel<T> device_model(model);
        articulus::cuda::Batch<T> batch(device_model, 3);
        const std::size_t bodies = static_cast<std::size_t>(model.num_bodies());
        expect_throws_as<std::invalid_argument>(
            [&] { batch.upload_placements(std::vector<articulus::SE3<T>>(1)); },
            "wrong placement count");
        expect_throws_as<std::invalid_argument>(
            [&] { batch.upload_translations(std::vector<articulus::Vec3<T>>(1)); },
            "wrong translation count");
        std::vector<articulus::SE3<T>> placements(bodies * 3);
        for (int r = 0; r < 3; ++r) {
            for (std::size_t b = 0; b < bodies; ++b) {
                placements[static_cast<std::size_t>(r) * bodies + b]
                    = model.placement(static_cast<int>(b));
            }
        }
        placements[1].rotation = articulus::SO3<T>(articulus::Mat3<T>::identity() * T(2));
        expect_throws_as<std::invalid_argument>(
            [&] { batch.upload_placements(placements); }, "non-orthonormal placement");
        placements[1] = model.placement(1);
        placements[1].translation.x = std::numeric_limits<T>::quiet_NaN();
        expect_throws_as<std::invalid_argument>(
            [&] { batch.upload_placements(placements); }, "non-finite placement");
        std::vector<articulus::Vec3<T>> translations(bodies * 3);
        translations[1].z = std::numeric_limits<T>::infinity();
        expect_throws_as<std::invalid_argument>(
            [&] { batch.upload_translations(translations); }, "non-finite translation");
        expect(batch.parameter_override_bytes() == 0, "a rejected upload holds no memory");
    }

    template <class T> struct DeviceArray
    {
        T* ptr { nullptr };
        std::size_t count { 0 };

        DeviceArray() = default;

        explicit DeviceArray(std::size_t n) : count(n)
        {
            if (n > 0) {
                articulus::cuda::detail::check(
                    cudaMalloc(&ptr, n * sizeof(T)), "DeviceArray cudaMalloc");
            }
        }

        explicit DeviceArray(const std::vector<T>& host) : DeviceArray(host.size())
        {
            upload(host);
        }

        ~DeviceArray()
        {
            if (ptr != nullptr) {
                cudaFree(ptr);
            }
        }

        DeviceArray(const DeviceArray&) = delete;
        DeviceArray& operator=(const DeviceArray&) = delete;

        void upload(const std::vector<T>& host)
        {
            if (count > 0) {
                articulus::cuda::detail::check(
                    cudaMemcpy(ptr, host.data(), count * sizeof(T), cudaMemcpyHostToDevice),
                    "DeviceArray upload");
            }
        }

        void fill_dirty(T value)
        {
            std::vector<T> dirty(count, value);
            upload(dirty);
        }

        std::vector<T> download() const
        {
            std::vector<T> out(count);
            if (count > 0) {
                articulus::cuda::detail::check(
                    cudaMemcpy(out.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost),
                    "DeviceArray download");
            }
            return out;
        }
    };

    template <class T>
    void test_parameter_derivatives_and_regressors(
        const articulus::Model<T>& base_model, bool with_redundant_contacts)
    {
        using namespace articulus;
        namespace cu = articulus::cuda;
        const int B = 7;
        const int K = 3;
        const int nb = base_model.num_bodies();
        const int nq = base_model.nq();
        const int nv = base_model.nv();
        const T tol = std::is_same_v<T, float> ? T(2e-3) : T(1e-10);
        const T ctol = std::is_same_v<T, float> ? T(5e-3) : T(1e-9);

        std::mt19937 rng(424242 + nb + nv + (with_redundant_contacts ? 17 : 0));
        std::uniform_real_distribution<double> u(-1.0, 1.0);
        const auto rand_vec = [&](std::size_t n, double scale = 0.5) {
            std::vector<T> out(n);
            for (std::size_t i = 0; i < n; ++i) {
                out[i] = static_cast<T>(scale * u(rng));
            }
            return out;
        };

        std::vector<Model<T>> per_robot_models;
        per_robot_models.reserve(B);
        std::vector<SpatialInertia<T>> all_inertias(static_cast<std::size_t>(B) * nb);
        std::vector<SE3<T>> all_placements(static_cast<std::size_t>(B) * nb);
        std::vector<Vec3<T>> all_gravity(B);
        std::vector<T> all_arm(static_cast<std::size_t>(B) * nv);
        std::vector<T> all_damp(static_cast<std::size_t>(B) * nv);
        std::vector<T> all_fric(static_cast<std::size_t>(B) * nv);
        std::vector<T> all_fvel(static_cast<std::size_t>(B) * nv);
        for (int r = 0; r < B; ++r) {
            std::vector<SpatialInertia<T>> in_r = base_model.inertia();
            std::vector<SE3<T>> pl_r = base_model.placements();
            for (int b = 0; b < nb; ++b) {
                if (in_r[b].mass > T(0)) {
                    const T m = in_r[b].mass * T(1.0 + 0.15 * u(rng));
                    const Vec3<T> c = in_r[b].center
                        + Vec3<T> { T(0.02 * u(rng)), T(0.02 * u(rng)), T(0.02 * u(rng)) };
                    Mat3<T> Ic = in_r[b].inertia_com;
                    const T s = T(1.0 + 0.1 * u(rng));
                    for (int k = 0; k < 9; ++k) {
                        Ic.v[k] *= s;
                    }
                    in_r[b] = SpatialInertia<T>::from_com(m, c, Ic);
                }
                if (b > 0) {
                    pl_r[b] = SE3<T> { pl_r[b].rotation
                            * SO3<T>::exp({ T(0.06 * u(rng)), T(0.06 * u(rng)), T(0.06 * u(rng)) }),
                        pl_r[b].translation
                            + Vec3<T> { T(0.03 * u(rng)), T(0.03 * u(rng)), T(0.03 * u(rng)) } };
                }
                all_inertias[static_cast<std::size_t>(r) * nb + b] = in_r[b];
                all_placements[static_cast<std::size_t>(r) * nb + b] = pl_r[b];
            }
            all_gravity[r] = { T(0.3 * u(rng)), T(-0.2 * u(rng)), T(-9.81 + 0.4 * u(rng)) };
            std::vector<T> arm_r(nv), damp_r(nv), fric_r(nv), fvel_r(nv);
            for (int k = 0; k < nv; ++k) {
                arm_r[k] = T(0.04 + 0.02 * (r % 3) + 0.01 * k);
                damp_r[k] = T(0.12 + 0.03 * (r % 4) + 0.01 * k);
                fric_r[k] = T(0.08 + 0.02 * (r % 3));
                fvel_r[k] = T(0.15 + 0.04 * (r % 2));
                all_arm[static_cast<std::size_t>(r) * nv + k] = arm_r[k];
                all_damp[static_cast<std::size_t>(r) * nv + k] = damp_r[k];
                all_fric[static_cast<std::size_t>(r) * nv + k] = fric_r[k];
                all_fvel[static_cast<std::size_t>(r) * nv + k] = fvel_r[k];
            }
            per_robot_models.push_back(base_model.with_inertias(in_r)
                    .with_placements(pl_r)
                    .with_gravity(all_gravity[r])
                    .with_armature(arm_r)
                    .with_damping(damp_r)
                    .with_friction(fric_r, fvel_r));
        }

        cu::DeviceModel<T> dev_model(base_model);
        cu::Batch<T> batch(dev_model, B);
        batch.upload_inertias(all_inertias);
        batch.upload_placements(all_placements);
        batch.upload_gravity(all_gravity);
        batch.upload_armature(all_arm);
        batch.upload_damping(all_damp);
        batch.upload_friction(all_fric, all_fvel);

        BatchState<T> state(base_model, B);
        const auto q_ptr = [&](int r) { return state.q.data() + static_cast<std::size_t>(r) * nq; };
        const auto v_ptr = [&](int r) { return state.v.data() + static_cast<std::size_t>(r) * nv; };
        const auto a_ptr = [&](int r) { return state.a.data() + static_cast<std::size_t>(r) * nv; };
        const auto tau_ptr
            = [&](int r) { return state.tau.data() + static_cast<std::size_t>(r) * nv; };
        for (int r = 0; r < B; ++r) {
            random_configuration(base_model, rng, q_ptr(r));
        }
        state.v = rand_vec(static_cast<std::size_t>(B) * nv);
        state.a = rand_vec(static_cast<std::size_t>(B) * nv);
        state.tau = rand_vec(static_cast<std::size_t>(B) * nv);

        const auto dq = rand_vec(static_cast<std::size_t>(B) * nv);
        const auto dv = rand_vec(static_cast<std::size_t>(B) * nv);
        const auto da = rand_vec(static_cast<std::size_t>(B) * nv);
        const auto dtau = rand_vec(static_cast<std::size_t>(B) * nv);
        const auto tau_bar = rand_vec(static_cast<std::size_t>(B) * nv);
        const auto a_bar = rand_vec(static_cast<std::size_t>(B) * nv);
        const auto qn_bar = rand_vec(static_cast<std::size_t>(B) * nv);
        const auto vn_bar = rand_vec(static_cast<std::size_t>(B) * nv);

        const auto d_mass = rand_vec(static_cast<std::size_t>(B) * nb);
        const auto d_com = rand_vec(static_cast<std::size_t>(B) * nb * 3);
        const auto d_ic = rand_vec(static_cast<std::size_t>(B) * nb * 6);
        const auto d_pi = rand_vec(static_cast<std::size_t>(B) * nb * 10);
        const auto d_pl = rand_vec(static_cast<std::size_t>(B) * nb * 6);
        const auto d_tr = rand_vec(static_cast<std::size_t>(B) * nb * 3);
        const auto d_grav = rand_vec(static_cast<std::size_t>(B) * 3);
        const auto d_arm = rand_vec(static_cast<std::size_t>(B) * nv);
        const auto d_damp = rand_vec(static_cast<std::size_t>(B) * nv);
        const auto d_fric = rand_vec(static_cast<std::size_t>(B) * nv);

        DeviceArray<T> dev_dm(d_mass), dev_dc(d_com), dev_dic(d_ic), dev_dpi(d_pi);
        DeviceArray<T> dev_dpl(d_pl), dev_dtr(d_tr), dev_dg(d_grav);
        DeviceArray<T> dev_darm(d_arm), dev_ddamp(d_damp), dev_dfric(d_fric);

        ParameterTangents<T> pt_phys_dev { };
        pt_phys_dev.mass = dev_dm.ptr;
        pt_phys_dev.com = dev_dc.ptr;
        pt_phys_dev.inertia_com = dev_dic.ptr;
        pt_phys_dev.placements = dev_dpl.ptr;
        pt_phys_dev.translations = dev_dtr.ptr;
        pt_phys_dev.gravity = dev_dg.ptr;
        pt_phys_dev.armature = dev_darm.ptr;
        pt_phys_dev.damping = dev_ddamp.ptr;
        pt_phys_dev.friction = dev_dfric.ptr;

        ParameterTangents<T> pt_std_dev { };
        pt_std_dev.inertial_params = dev_dpi.ptr;
        pt_std_dev.placements = dev_dpl.ptr;
        pt_std_dev.gravity = dev_dg.ptr;
        pt_std_dev.armature = dev_darm.ptr;
        pt_std_dev.damping = dev_ddamp.ptr;
        pt_std_dev.friction = dev_dfric.ptr;

        const auto pt_phys_r = [&](int r) {
            ParameterTangents<T> p { };
            p.mass = d_mass.data() + static_cast<std::size_t>(r) * nb;
            p.com = d_com.data() + static_cast<std::size_t>(r) * nb * 3;
            p.inertia_com = d_ic.data() + static_cast<std::size_t>(r) * nb * 6;
            p.placements = d_pl.data() + static_cast<std::size_t>(r) * nb * 6;
            p.translations = d_tr.data() + static_cast<std::size_t>(r) * nb * 3;
            p.gravity = d_grav.data() + static_cast<std::size_t>(r) * 3;
            p.armature = d_arm.data() + static_cast<std::size_t>(r) * nv;
            p.damping = d_damp.data() + static_cast<std::size_t>(r) * nv;
            p.friction = d_fric.data() + static_cast<std::size_t>(r) * nv;
            return p;
        };
        const auto pt_std_r = [&](int r) {
            ParameterTangents<T> p { };
            p.inertial_params = d_pi.data() + static_cast<std::size_t>(r) * nb * 10;
            p.placements = d_pl.data() + static_cast<std::size_t>(r) * nb * 6;
            p.gravity = d_grav.data() + static_cast<std::size_t>(r) * 3;
            p.armature = d_arm.data() + static_cast<std::size_t>(r) * nv;
            p.damping = d_damp.data() + static_cast<std::size_t>(r) * nv;
            p.friction = d_fric.data() + static_cast<std::size_t>(r) * nv;
            return p;
        };

        const std::size_t BK = static_cast<std::size_t>(B) * K;
        const auto g_dq = rand_vec(BK * nv);
        const auto g_dv = rand_vec(BK * nv);
        const auto g_da = rand_vec(BK * nv);
        const auto g_dtau = rand_vec(BK * nv);
        const auto g_dm = rand_vec(BK * nb);
        const auto g_dc = rand_vec(BK * nb * 3);
        const auto g_dic = rand_vec(BK * nb * 6);
        const auto g_dpl = rand_vec(BK * nb * 6);
        const auto g_dtr = rand_vec(BK * nb * 3);
        const auto g_dg = rand_vec(BK * 3);
        const auto g_darm = rand_vec(BK * nv);
        const auto g_ddamp = rand_vec(BK * nv);
        const auto g_dfric = rand_vec(BK * nv);

        DeviceArray<T> dev_gdq(g_dq), dev_gdv(g_dv), dev_gda(g_da), dev_gdtau(g_dtau);
        DeviceArray<T> dev_gdm(g_dm), dev_gdc(g_dc), dev_gdic(g_dic), dev_gdpl(g_dpl),
            dev_gdtr(g_dtr), dev_gdg(g_dg), dev_gdarm(g_darm), dev_gddamp(g_ddamp),
            dev_gdfric(g_dfric);

        ParameterTangents<T> gpt_dev { };
        gpt_dev.mass = dev_gdm.ptr;
        gpt_dev.com = dev_gdc.ptr;
        gpt_dev.inertia_com = dev_gdic.ptr;
        gpt_dev.placements = dev_gdpl.ptr;
        gpt_dev.translations = dev_gdtr.ptr;
        gpt_dev.gravity = dev_gdg.ptr;
        gpt_dev.armature = dev_gdarm.ptr;
        gpt_dev.damping = dev_gddamp.ptr;
        gpt_dev.friction = dev_gdfric.ptr;

        const auto tg_r = [&](int r, bool use_da, bool use_dtau) {
            const std::size_t off = static_cast<std::size_t>(r) * K;
            TangentGroup<T> tg(K);
            tg.dq = g_dq.data() + off * nv;
            tg.dv = g_dv.data() + off * nv;
            if (use_da) {
                tg.da = g_da.data() + off * nv;
            }
            if (use_dtau) {
                tg.dtau = g_dtau.data() + off * nv;
            }
            tg.parameters.mass = g_dm.data() + off * nb;
            tg.parameters.com = g_dc.data() + off * nb * 3;
            tg.parameters.inertia_com = g_dic.data() + off * nb * 6;
            tg.parameters.placements = g_dpl.data() + off * nb * 6;
            tg.parameters.translations = g_dtr.data() + off * nb * 3;
            tg.parameters.gravity = g_dg.data() + off * 3;
            tg.parameters.armature = g_darm.data() + off * nv;
            tg.parameters.damping = g_ddamp.data() + off * nv;
            tg.parameters.friction = g_dfric.data() + off * nv;
            return tg;
        };

        struct DeviceCotangents
        {
            DeviceArray<T> mass, com, ic, pi, pl, tr, grav, arm, damp, fric;
            DeviceCotangents(int B_, int nb_, int nv_) :
                mass(static_cast<std::size_t>(B_) * nb_),
                com(static_cast<std::size_t>(B_) * nb_ * 3),
                ic(static_cast<std::size_t>(B_) * nb_ * 6),
                pi(static_cast<std::size_t>(B_) * nb_ * 10),
                pl(static_cast<std::size_t>(B_) * nb_ * 6),
                tr(static_cast<std::size_t>(B_) * nb_ * 3),
                grav(static_cast<std::size_t>(B_) * 3),
                arm(static_cast<std::size_t>(B_) * nv_),
                damp(static_cast<std::size_t>(B_) * nv_),
                fric(static_cast<std::size_t>(B_) * nv_)
            { }
            void dirty()
            {
                const T d = T(77.5);
                mass.fill_dirty(d);
                com.fill_dirty(d);
                ic.fill_dirty(d);
                pi.fill_dirty(d);
                pl.fill_dirty(d);
                tr.fill_dirty(d);
                grav.fill_dirty(d);
                arm.fill_dirty(d);
                damp.fill_dirty(d);
                fric.fill_dirty(d);
            }
            ParameterCotangents<T> view()
            {
                ParameterCotangents<T> c { };
                c.mass = mass.ptr;
                c.com = com.ptr;
                c.inertia_com = ic.ptr;
                c.inertial_params = pi.ptr;
                c.placements = pl.ptr;
                c.translations = tr.ptr;
                c.gravity = grav.ptr;
                c.armature = arm.ptr;
                c.damping = damp.ptr;
                c.friction = fric.ptr;
                return c;
            }
        };
        struct HostCotangents
        {
            std::vector<T> mass, com, ic, pi, pl, tr, grav, arm, damp, fric;
            HostCotangents(int nb_, int nv_) :
                mass(nb_),
                com(nb_ * 3),
                ic(nb_ * 6),
                pi(nb_ * 10),
                pl(nb_ * 6),
                tr(nb_ * 3),
                grav(3),
                arm(nv_),
                damp(nv_),
                fric(nv_)
            { }
            ParameterCotangents<T> view()
            {
                ParameterCotangents<T> c { };
                c.mass = mass.data();
                c.com = com.data();
                c.inertia_com = ic.data();
                c.inertial_params = pi.data();
                c.placements = pl.data();
                c.translations = tr.data();
                c.gravity = grav.data();
                c.armature = arm.data();
                c.damping = damp.data();
                c.friction = fric.data();
                return c;
            }
        };
        const auto check_vec = [&](const std::vector<T>& got, const std::vector<T>& ref,
                                   std::size_t offset, std::size_t n, T t, const char* label) {
            for (std::size_t i = 0; i < n; ++i) {
                const T diff = std::abs(got[offset + i] - ref[i]);
                const T bound = t * (T(1) + std::abs(ref[i]));
                expect(diff <= bound, label);
            }
        };
        const auto check_cotangents = [&](const DeviceCotangents& dev,
                                          const std::vector<HostCotangents>& ref, T t,
                                          const char* label) {
            const auto gm = dev.mass.download(), gc = dev.com.download(), gic = dev.ic.download(),
                       gpi = dev.pi.download(), gpl = dev.pl.download(), gtr = dev.tr.download(),
                       gg = dev.grav.download(), ga = dev.arm.download(), gd = dev.damp.download(),
                       gf = dev.fric.download();
            for (int r = 0; r < B; ++r) {
                check_vec(gm, ref[r].mass, static_cast<std::size_t>(r) * nb, nb, t, label);
                check_vec(gc, ref[r].com, static_cast<std::size_t>(r) * nb * 3, nb * 3, t, label);
                check_vec(gic, ref[r].ic, static_cast<std::size_t>(r) * nb * 6, nb * 6, t, label);
                check_vec(gpi, ref[r].pi, static_cast<std::size_t>(r) * nb * 10, nb * 10, t, label);
                check_vec(gpl, ref[r].pl, static_cast<std::size_t>(r) * nb * 6, nb * 6, t, label);
                check_vec(gtr, ref[r].tr, static_cast<std::size_t>(r) * nb * 3, nb * 3, t, label);
                check_vec(gg, ref[r].grav, static_cast<std::size_t>(r) * 3, 3, t, label);
                check_vec(ga, ref[r].arm, static_cast<std::size_t>(r) * nv, nv, t, label);
                check_vec(gd, ref[r].damp, static_cast<std::size_t>(r) * nv, nv, t, label);
                check_vec(gf, ref[r].fric, static_cast<std::size_t>(r) * nv, nv, t, label);
            }
        };

        const auto reset_state = [&] {
            wait();
            batch.upload_state(state);
            batch.upload_tau(state);
            batch.upload_dq(dq);
            batch.upload_dv(dv);
            batch.upload_da(da);
            batch.upload_dtau(dtau);
            batch.upload_tau_bar(tau_bar);
            batch.upload_a_bar(a_bar);
        };

        DeviceCotangents dev_cot(B, nb, nv);

        // 1. RNEA JVP (physical, standard, TangentGroup) & VJP
        {
            reset_state();
            cu::rnea_jvp(dev_model, batch, pt_phys_dev);
            wait();
            std::vector<T> got_dtau(static_cast<std::size_t>(B) * nv);
            batch.download(batch.rnea_jvp_dtau_device(), got_dtau);
            for (int r = 0; r < B; ++r) {
                Workspace<T> s_ws(per_robot_models[r]);
                JvpWorkspace<T> s_jvp(per_robot_models[r]);
                std::vector<T> stau(nv), sdtau(nv);
                rnea_jvp(per_robot_models[r], s_ws, s_jvp, q_ptr(r), v_ptr(r), a_ptr(r),
                    dq.data() + static_cast<std::size_t>(r) * nv,
                    dv.data() + static_cast<std::size_t>(r) * nv,
                    da.data() + static_cast<std::size_t>(r) * nv, pt_phys_r(r), stau.data(),
                    sdtau.data());
                check_vec(got_dtau, sdtau, static_cast<std::size_t>(r) * nv, nv, tol,
                    "CUDA rnea_jvp physical");
            }

            reset_state();
            cu::rnea_jvp(dev_model, batch, pt_std_dev);
            wait();
            batch.download(batch.rnea_jvp_dtau_device(), got_dtau);
            for (int r = 0; r < B; ++r) {
                Workspace<T> s_ws(per_robot_models[r]);
                JvpWorkspace<T> s_jvp(per_robot_models[r]);
                std::vector<T> stau(nv), sdtau(nv);
                rnea_jvp(per_robot_models[r], s_ws, s_jvp, q_ptr(r), v_ptr(r), a_ptr(r),
                    dq.data() + static_cast<std::size_t>(r) * nv,
                    dv.data() + static_cast<std::size_t>(r) * nv,
                    da.data() + static_cast<std::size_t>(r) * nv, pt_std_r(r), stau.data(),
                    sdtau.data());
                check_vec(got_dtau, sdtau, static_cast<std::size_t>(r) * nv, nv, tol,
                    "CUDA rnea_jvp standard");
            }

            reset_state();
            TangentGroup<T> tg_rnea(K);
            tg_rnea.dq = dev_gdq.ptr;
            tg_rnea.dv = dev_gdv.ptr;
            tg_rnea.da = dev_gda.ptr;
            tg_rnea.parameters = gpt_dev;
            DeviceArray<T> dev_gdtau_out(BK * nv);
            cu::rnea_jvp(dev_model, batch, tg_rnea, dev_gdtau_out.ptr);
            wait();
            const auto got_gdtau = dev_gdtau_out.download();
            for (int r = 0; r < B; ++r) {
                Workspace<T> s_ws(per_robot_models[r]);
                JvpWorkspace<T> s_jvp(per_robot_models[r]);
                std::vector<T> stau(nv), sdtau(static_cast<std::size_t>(K) * nv);
                rnea_jvp(per_robot_models[r], s_ws, s_jvp, q_ptr(r), v_ptr(r), a_ptr(r),
                    tg_r(r, true, false), stau.data(), sdtau.data());
                check_vec(got_gdtau, sdtau, static_cast<std::size_t>(r) * K * nv,
                    static_cast<std::size_t>(K) * nv, tol, "CUDA rnea_jvp TangentGroup");
            }

            reset_state();
            dev_cot.dirty();
            cu::rnea_vjp(dev_model, batch, dev_cot.view());
            wait();
            std::vector<HostCotangents> ref_cot;
            for (int r = 0; r < B; ++r) {
                Workspace<T> s_ws(per_robot_models[r]);
                VjpWorkspace<T> s_vjp(per_robot_models[r]);
                ref_cot.emplace_back(nb, nv);
                std::vector<T> stau(nv), sqb(nv), svb(nv), sab(nv);
                auto pc = ref_cot.back().view();
                rnea_vjp(per_robot_models[r], s_ws, s_vjp, q_ptr(r), v_ptr(r), a_ptr(r),
                    tau_bar.data() + static_cast<std::size_t>(r) * nv, stau.data(), sqb.data(),
                    svb.data(), sab.data(), pc);
            }
            check_cotangents(dev_cot, ref_cot, tol, "CUDA rnea_vjp");
        }

        // 2. ABA JVP (single + TangentGroup) & VJP
        {
            reset_state();
            cu::aba_jvp(dev_model, batch, pt_phys_dev);
            wait();
            std::vector<T> got_da(static_cast<std::size_t>(B) * nv);
            batch.download(batch.aba_jvp_da_device(), got_da);
            for (int r = 0; r < B; ++r) {
                Workspace<T> s_ws(per_robot_models[r]);
                JvpWorkspace<T> s_jvp(per_robot_models[r]);
                std::vector<T> sa(nv), sda(nv);
                aba_jvp(per_robot_models[r], s_ws, s_jvp, q_ptr(r), v_ptr(r), tau_ptr(r),
                    dq.data() + static_cast<std::size_t>(r) * nv,
                    dv.data() + static_cast<std::size_t>(r) * nv,
                    dtau.data() + static_cast<std::size_t>(r) * nv, pt_phys_r(r), sa.data(),
                    sda.data());
                check_vec(got_da, sda, static_cast<std::size_t>(r) * nv, nv, tol, "CUDA aba_jvp");
            }

            reset_state();
            TangentGroup<T> tg_aba(K);
            tg_aba.dq = dev_gdq.ptr;
            tg_aba.dv = dev_gdv.ptr;
            tg_aba.dtau = dev_gdtau.ptr;
            tg_aba.parameters = gpt_dev;
            DeviceArray<T> dev_gda_out(BK * nv);
            cu::aba_jvp(dev_model, batch, tg_aba, dev_gda_out.ptr);
            wait();
            const auto got_gda = dev_gda_out.download();
            for (int r = 0; r < B; ++r) {
                Workspace<T> s_ws(per_robot_models[r]);
                JvpWorkspace<T> s_jvp(per_robot_models[r]);
                std::vector<T> sa(nv), sda(static_cast<std::size_t>(K) * nv);
                aba_jvp(per_robot_models[r], s_ws, s_jvp, q_ptr(r), v_ptr(r), tau_ptr(r),
                    tg_r(r, false, true), sa.data(), sda.data());
                check_vec(got_gda, sda, static_cast<std::size_t>(r) * K * nv,
                    static_cast<std::size_t>(K) * nv, tol, "CUDA aba_jvp TangentGroup");
            }

            reset_state();
            dev_cot.dirty();
            cu::aba_vjp(dev_model, batch, dev_cot.view());
            wait();
            std::vector<HostCotangents> ref_cot;
            for (int r = 0; r < B; ++r) {
                Workspace<T> s_ws(per_robot_models[r]);
                VjpWorkspace<T> s_vjp(per_robot_models[r]);
                ref_cot.emplace_back(nb, nv);
                std::vector<T> sa(nv), stb(nv), sqb(nv), svb(nv);
                auto pc = ref_cot.back().view();
                aba_vjp(per_robot_models[r], s_ws, s_vjp, q_ptr(r), v_ptr(r), tau_ptr(r),
                    a_bar.data() + static_cast<std::size_t>(r) * nv, sa.data(), stb.data(),
                    sqb.data(), svb.data(), pc);
            }
            check_cotangents(dev_cot, ref_cot, tol, "CUDA aba_vjp");
        }

        // 3. Step JVP (single + TangentGroup) & VJP
        {
            const T dt = T(0.01);
            reset_state();
            DeviceArray<T> dev_qn(static_cast<std::size_t>(B) * nq),
                dev_vn(static_cast<std::size_t>(B) * nv), dev_dqn(static_cast<std::size_t>(B) * nv),
                dev_dvn(static_cast<std::size_t>(B) * nv);
            cu::step_jvp(dev_model, batch, dt, pt_phys_dev, dev_qn.ptr, dev_vn.ptr, dev_dqn.ptr,
                dev_dvn.ptr);
            wait();
            const auto got_dqn = dev_dqn.download(), got_dvn = dev_dvn.download(),
                       got_vn = dev_vn.download();
            for (int r = 0; r < B; ++r) {
                Workspace<T> s_ws(per_robot_models[r]);
                JvpWorkspace<T> s_jvp(per_robot_models[r]);
                std::vector<T> sqn(nq), svn(nv), sdqn(nv), sdvn(nv);
                step_jvp(per_robot_models[r], s_ws, s_jvp, q_ptr(r), v_ptr(r), tau_ptr(r),
                    dq.data() + static_cast<std::size_t>(r) * nv,
                    dv.data() + static_cast<std::size_t>(r) * nv,
                    dtau.data() + static_cast<std::size_t>(r) * nv, pt_phys_r(r), dt, sqn.data(),
                    svn.data(), sdqn.data(), sdvn.data());
                check_vec(
                    got_dqn, sdqn, static_cast<std::size_t>(r) * nv, nv, tol, "CUDA step_jvp dq");
                check_vec(
                    got_dvn, sdvn, static_cast<std::size_t>(r) * nv, nv, tol, "CUDA step_jvp dv");
            }

            reset_state();
            TangentGroup<T> tg_step(K);
            tg_step.dq = dev_gdq.ptr;
            tg_step.dv = dev_gdv.ptr;
            tg_step.dtau = dev_gdtau.ptr;
            tg_step.parameters = gpt_dev;
            DeviceArray<T> dev_gdqn(BK * nv), dev_gdvn(BK * nv);
            cu::step_jvp(
                dev_model, batch, dt, tg_step, dev_qn.ptr, dev_vn.ptr, dev_gdqn.ptr, dev_gdvn.ptr);
            wait();
            const auto got_gdqn = dev_gdqn.download(), got_gdvn = dev_gdvn.download();
            for (int r = 0; r < B; ++r) {
                Workspace<T> s_ws(per_robot_models[r]);
                JvpWorkspace<T> s_jvp(per_robot_models[r]);
                std::vector<T> sqn(nq), svn(nv), sdqn(static_cast<std::size_t>(K) * nv),
                    sdvn(static_cast<std::size_t>(K) * nv);
                step_jvp(per_robot_models[r], s_ws, s_jvp, q_ptr(r), v_ptr(r), tau_ptr(r),
                    tg_r(r, false, true), dt, sqn.data(), svn.data(), sdqn.data(), sdvn.data());
                check_vec(got_gdqn, sdqn, static_cast<std::size_t>(r) * K * nv,
                    static_cast<std::size_t>(K) * nv, tol, "CUDA step_jvp TG dq");
                check_vec(got_gdvn, sdvn, static_cast<std::size_t>(r) * K * nv,
                    static_cast<std::size_t>(K) * nv, tol, "CUDA step_jvp TG dv");
            }

            reset_state();
            DeviceArray<T> dev_qnb(qn_bar), dev_vnb(vn_bar),
                dev_qb(static_cast<std::size_t>(B) * nv), dev_vb(static_cast<std::size_t>(B) * nv),
                dev_tb(static_cast<std::size_t>(B) * nv);
            dev_cot.dirty();
            cu::step_vjp(dev_model, batch, dt, dev_vn.ptr, dev_qnb.ptr, dev_vnb.ptr, dev_qb.ptr,
                dev_vb.ptr, dev_tb.ptr, dev_cot.view());
            wait();
            std::vector<HostCotangents> ref_cot;
            for (int r = 0; r < B; ++r) {
                Workspace<T> s_ws(per_robot_models[r]);
                VjpWorkspace<T> s_vjp(per_robot_models[r]);
                ref_cot.emplace_back(nb, nv);
                std::vector<T> sqb(nv), svb(nv), stb(nv);
                auto pc = ref_cot.back().view();
                step_vjp(per_robot_models[r], s_ws, s_vjp, q_ptr(r), v_ptr(r), tau_ptr(r), dt,
                    got_vn.data() + static_cast<std::size_t>(r) * nv,
                    qn_bar.data() + static_cast<std::size_t>(r) * nv,
                    vn_bar.data() + static_cast<std::size_t>(r) * nv, sqb.data(), svb.data(),
                    stb.data(), pc);
            }
            check_cotangents(dev_cot, ref_cot, tol, "CUDA step_vjp");
        }

        // 4. Constrained ABA, Impulse Dynamics, Constrained Step (Direct + Recursive) & Contacts
        if (base_model.num_frames() > 0) {
            std::vector<Contact> contacts;
            const int frame_id = base_model.num_frames() - 1;
            contacts.push_back(
                Contact { frame_id, ContactKind::Point, ReferenceFrame::LocalWorldAligned });
            if (with_redundant_contacts) {
                contacts.push_back(Contact { frame_id, ContactKind::Point, ReferenceFrame::World });
            }
            ContactSet<T> set(base_model, contacts);
            const int m = set.force_dimension();
            batch.upload_contacts(set);

            {
                const auto lam = rand_vec(static_cast<std::size_t>(B) * m);
                const auto dlam = rand_vec(static_cast<std::size_t>(B) * m);
                const auto gdlam = rand_vec(BK * m);
                batch.upload_contact_forces(lam);
                batch.upload_contact_force_tangent(dlam);
                reset_state();
                DeviceArray<T> dev_y(static_cast<std::size_t>(B) * nv),
                    dev_dy(static_cast<std::size_t>(B) * nv);
                cu::contact_jacobian_transpose_matvec_jvp(
                    dev_model, batch, pt_phys_dev, dev_y.ptr, dev_dy.ptr);
                wait();
                const auto got_dy = dev_dy.download();
                for (int r = 0; r < B; ++r) {
                    Workspace<T> s_ws(per_robot_models[r]);
                    ContactSet<T> sset(per_robot_models[r], contacts);
                    ContactForces<T> cf { &sset, lam.data() + static_cast<std::size_t>(r) * m,
                        dlam.data() + static_cast<std::size_t>(r) * m };
                    TangentGroup<T> tg1(1);
                    tg1.dq = dq.data() + static_cast<std::size_t>(r) * nv;
                    tg1.parameters = pt_phys_r(r);
                    std::vector<T> sy(nv), sdy(nv);
                    contact_jacobian_transpose_matvec_jvp(
                        per_robot_models[r], s_ws, cf, q_ptr(r), tg1, sy.data(), sdy.data());
                    check_vec(
                        got_dy, sdy, static_cast<std::size_t>(r) * nv, nv, tol, "CUDA contact_jvp");
                }

                DeviceArray<T> dev_gdlam(gdlam), dev_gdy(BK * nv);
                TangentGroup<T> tg_c(K);
                tg_c.dq = dev_gdq.ptr;
                tg_c.d_contact_forces = dev_gdlam.ptr;
                tg_c.parameters = gpt_dev;
                cu::contact_jacobian_transpose_matvec_jvp(
                    dev_model, batch, tg_c, dev_gdlam.ptr, dev_y.ptr, dev_gdy.ptr);
                wait();
                const auto got_gdy = dev_gdy.download();
                for (int r = 0; r < B; ++r) {
                    Workspace<T> s_ws(per_robot_models[r]);
                    ContactSet<T> sset(per_robot_models[r], contacts);
                    ContactForces<T> cf { &sset, lam.data() + static_cast<std::size_t>(r) * m,
                        gdlam.data() + static_cast<std::size_t>(r) * K * m };
                    std::vector<T> sy(nv), sdy(static_cast<std::size_t>(K) * nv);
                    contact_jacobian_transpose_matvec_jvp(per_robot_models[r], s_ws, cf, q_ptr(r),
                        tg_r(r, false, false), sy.data(), sdy.data());
                    check_vec(got_gdy, sdy, static_cast<std::size_t>(r) * K * nv,
                        static_cast<std::size_t>(K) * nv, tol, "CUDA contact_jvp TG");
                }

                DeviceArray<T> dev_yb(tau_bar);
                dev_cot.dirty();
                cu::contact_jacobian_transpose_matvec_vjp(
                    dev_model, batch, dev_yb.ptr, dev_y.ptr, dev_cot.view());
                wait();
                std::vector<HostCotangents> ref_cot;
                for (int r = 0; r < B; ++r) {
                    Workspace<T> s_ws(per_robot_models[r]);
                    ContactSet<T> sset(per_robot_models[r], contacts);
                    ref_cot.emplace_back(nb, nv);
                    std::vector<T> sy(nv), sqb(nv), slb(m);
                    ContactForces<T> cf { &sset, lam.data() + static_cast<std::size_t>(r) * m,
                        nullptr, slb.data() };
                    auto pc = ref_cot.back().view();
                    contact_jacobian_transpose_matvec_vjp(per_robot_models[r], s_ws, cf, q_ptr(r),
                        tau_bar.data() + static_cast<std::size_t>(r) * nv, sy.data(), sqb.data(),
                        pc);
                }
                check_cotangents(dev_cot, ref_cot, tol, "CUDA contact_vjp");
            }

            const auto lam_bar = rand_vec(static_cast<std::size_t>(B) * m);
            DeviceArray<T> dev_a(static_cast<std::size_t>(B) * nv),
                dev_lam(static_cast<std::size_t>(B) * m), dev_da(static_cast<std::size_t>(B) * nv),
                dev_dlam(static_cast<std::size_t>(B) * m), dev_gda_c(BK * nv), dev_gdlam_c(BK * m),
                dev_ab(a_bar), dev_lb(lam_bar), dev_qb(static_cast<std::size_t>(B) * nv),
                dev_vb(static_cast<std::size_t>(B) * nv), dev_tb(static_cast<std::size_t>(B) * nv);

            for (ConstraintSolver solver :
                { ConstraintSolver::Direct, ConstraintSolver::Recursive }) {
                ConstraintSettings<T> settings { };
                settings.solver = solver;
                settings.tolerance = std::is_same_v<T, float> ? T(1e-5) : T(1e-12);
                settings.max_iterations = 200;

                reset_state();
                cu::constrained_aba_jvp(dev_model, batch, settings, pt_phys_dev, dev_a.ptr,
                    dev_lam.ptr, dev_da.ptr, dev_dlam.ptr);
                wait();
                const auto got_da = dev_da.download(), got_dlam = dev_dlam.download();
                for (int r = 0; r < B; ++r) {
                    Workspace<T> s_ws(per_robot_models[r]);
                    JvpWorkspace<T> s_jvp(per_robot_models[r]);
                    ContactSet<T> sset(per_robot_models[r], contacts);
                    std::vector<T> sa(nv), slam(m), sda(nv), sdlam(m);
                    constrained_aba_jvp(per_robot_models[r], s_ws, s_jvp, sset, q_ptr(r), v_ptr(r),
                        tau_ptr(r), dq.data() + static_cast<std::size_t>(r) * nv,
                        dv.data() + static_cast<std::size_t>(r) * nv,
                        dtau.data() + static_cast<std::size_t>(r) * nv, pt_phys_r(r), settings,
                        sa.data(), slam.data(), sda.data(), sdlam.data());
                    check_vec(got_da, sda, static_cast<std::size_t>(r) * nv, nv, ctol,
                        "CUDA constrained_aba_jvp da");
                    check_vec(got_dlam, sdlam, static_cast<std::size_t>(r) * m, m, ctol,
                        "CUDA constrained_aba_jvp dlam");
                }

                reset_state();
                TangentGroup<T> tg_c(K);
                tg_c.dq = dev_gdq.ptr;
                tg_c.dv = dev_gdv.ptr;
                tg_c.dtau = dev_gdtau.ptr;
                tg_c.parameters = gpt_dev;
                cu::constrained_aba_jvp(dev_model, batch, settings, tg_c, dev_a.ptr, dev_lam.ptr,
                    dev_gda_c.ptr, dev_gdlam_c.ptr);
                wait();
                const auto got_gda_c = dev_gda_c.download(), got_gdlam_c = dev_gdlam_c.download();
                for (int r = 0; r < B; ++r) {
                    Workspace<T> s_ws(per_robot_models[r]);
                    JvpWorkspace<T> s_jvp(per_robot_models[r]);
                    ContactSet<T> sset(per_robot_models[r], contacts);
                    std::vector<T> sa(nv), slam(m), sda(static_cast<std::size_t>(K) * nv),
                        sdlam(static_cast<std::size_t>(K) * m);
                    constrained_aba_jvp(per_robot_models[r], s_ws, s_jvp, sset, q_ptr(r), v_ptr(r),
                        tau_ptr(r), tg_r(r, false, true), settings, sa.data(), slam.data(),
                        sda.data(), sdlam.data());
                    check_vec(got_gda_c, sda, static_cast<std::size_t>(r) * K * nv,
                        static_cast<std::size_t>(K) * nv, ctol, "CUDA constrained_aba_jvp TG da");
                    check_vec(got_gdlam_c, sdlam, static_cast<std::size_t>(r) * K * m,
                        static_cast<std::size_t>(K) * m, ctol, "CUDA constrained_aba_jvp TG dlam");
                }

                reset_state();
                dev_cot.dirty();
                cu::constrained_aba_vjp(dev_model, batch, settings, dev_ab.ptr, dev_lb.ptr,
                    dev_a.ptr, dev_lam.ptr, dev_qb.ptr, dev_vb.ptr, dev_tb.ptr, dev_cot.view());
                wait();
                {
                    std::vector<HostCotangents> ref_cot;
                    for (int r = 0; r < B; ++r) {
                        Workspace<T> s_ws(per_robot_models[r]);
                        VjpWorkspace<T> s_vjp(per_robot_models[r]);
                        ContactSet<T> sset(per_robot_models[r], contacts);
                        ref_cot.emplace_back(nb, nv);
                        std::vector<T> sa(nv), slam(m), sqb(nv), svb(nv), stb(nv);
                        auto pc = ref_cot.back().view();
                        constrained_aba_vjp(per_robot_models[r], s_ws, s_vjp, sset, q_ptr(r),
                            v_ptr(r), tau_ptr(r), a_bar.data() + static_cast<std::size_t>(r) * nv,
                            lam_bar.data() + static_cast<std::size_t>(r) * m, settings, sa.data(),
                            slam.data(), sqb.data(), svb.data(), stb.data(), pc);
                    }
                    check_cotangents(dev_cot, ref_cot, ctol, "CUDA constrained_aba_vjp");
                }

                const T restitution = T(0.35);
                reset_state();
                cu::impulse_dynamics_jvp(dev_model, batch, restitution, settings, pt_phys_dev,
                    dev_a.ptr, dev_lam.ptr, dev_da.ptr, dev_dlam.ptr);
                wait();
                const auto got_dvp = dev_da.download(), got_dimp = dev_dlam.download();
                for (int r = 0; r < B; ++r) {
                    Workspace<T> s_ws(per_robot_models[r]);
                    JvpWorkspace<T> s_jvp(per_robot_models[r]);
                    ContactSet<T> sset(per_robot_models[r], contacts);
                    std::vector<T> svp(nv), simp(m), sdvp(nv), sdimp(m);
                    impulse_dynamics_jvp(per_robot_models[r], s_ws, s_jvp, sset, q_ptr(r), v_ptr(r),
                        restitution, dq.data() + static_cast<std::size_t>(r) * nv,
                        dv.data() + static_cast<std::size_t>(r) * nv, pt_phys_r(r), settings,
                        svp.data(), simp.data(), sdvp.data(), sdimp.data());
                    check_vec(got_dvp, sdvp, static_cast<std::size_t>(r) * nv, nv, ctol,
                        "CUDA impulse_jvp dv+");
                    check_vec(got_dimp, sdimp, static_cast<std::size_t>(r) * m, m, ctol,
                        "CUDA impulse_jvp dimp");
                }

                reset_state();
                cu::impulse_dynamics_jvp(dev_model, batch, restitution, settings, tg_c, dev_a.ptr,
                    dev_lam.ptr, dev_gda_c.ptr, dev_gdlam_c.ptr);
                wait();
                const auto got_gdvp = dev_gda_c.download(), got_gdimp = dev_gdlam_c.download();
                for (int r = 0; r < B; ++r) {
                    Workspace<T> s_ws(per_robot_models[r]);
                    JvpWorkspace<T> s_jvp(per_robot_models[r]);
                    ContactSet<T> sset(per_robot_models[r], contacts);
                    std::vector<T> svp(nv), simp(m), sdvp(static_cast<std::size_t>(K) * nv),
                        sdimp(static_cast<std::size_t>(K) * m);
                    impulse_dynamics_jvp(per_robot_models[r], s_ws, s_jvp, sset, q_ptr(r), v_ptr(r),
                        restitution, tg_r(r, false, false), settings, svp.data(), simp.data(),
                        sdvp.data(), sdimp.data());
                    check_vec(got_gdvp, sdvp, static_cast<std::size_t>(r) * K * nv,
                        static_cast<std::size_t>(K) * nv, ctol, "CUDA impulse_jvp TG dv+");
                    check_vec(got_gdimp, sdimp, static_cast<std::size_t>(r) * K * m,
                        static_cast<std::size_t>(K) * m, ctol, "CUDA impulse_jvp TG dimp");
                }

                reset_state();
                dev_cot.dirty();
                cu::impulse_dynamics_vjp(dev_model, batch, restitution, settings, dev_ab.ptr,
                    dev_lb.ptr, dev_a.ptr, dev_lam.ptr, dev_qb.ptr, dev_vb.ptr, dev_cot.view());
                wait();
                {
                    std::vector<HostCotangents> ref_cot;
                    for (int r = 0; r < B; ++r) {
                        Workspace<T> s_ws(per_robot_models[r]);
                        VjpWorkspace<T> s_vjp(per_robot_models[r]);
                        ContactSet<T> sset(per_robot_models[r], contacts);
                        ref_cot.emplace_back(nb, nv);
                        std::vector<T> svp(nv), simp(m), sqb(nv), svb(nv);
                        auto pc = ref_cot.back().view();
                        impulse_dynamics_vjp(per_robot_models[r], s_ws, s_vjp, sset, q_ptr(r),
                            v_ptr(r), restitution, a_bar.data() + static_cast<std::size_t>(r) * nv,
                            lam_bar.data() + static_cast<std::size_t>(r) * m, settings, svp.data(),
                            simp.data(), sqb.data(), svb.data(), pc);
                    }
                    check_cotangents(dev_cot, ref_cot, ctol, "CUDA impulse_vjp");
                }

                const T dt = T(0.01);
                reset_state();
                DeviceArray<T> dev_qn(static_cast<std::size_t>(B) * nq),
                    dev_vn(static_cast<std::size_t>(B) * nv),
                    dev_dqn(static_cast<std::size_t>(B) * nv),
                    dev_dvn(static_cast<std::size_t>(B) * nv);
                cu::constrained_step_jvp(dev_model, batch, settings, dt, pt_phys_dev, dev_qn.ptr,
                    dev_vn.ptr, dev_lam.ptr, dev_dqn.ptr, dev_dvn.ptr, dev_dlam.ptr);
                wait();
                const auto got_dqn = dev_dqn.download(), got_dvn = dev_dvn.download(),
                           got_vn = dev_vn.download();
                for (int r = 0; r < B; ++r) {
                    Workspace<T> s_ws(per_robot_models[r]);
                    JvpWorkspace<T> s_jvp(per_robot_models[r]);
                    ContactSet<T> sset(per_robot_models[r], contacts);
                    std::vector<T> sqn(nq), svn(nv), slam(m), sdqn(nv), sdvn(nv), sdlam(m);
                    constrained_step_jvp(per_robot_models[r], s_ws, s_jvp, sset, q_ptr(r), v_ptr(r),
                        tau_ptr(r), dq.data() + static_cast<std::size_t>(r) * nv,
                        dv.data() + static_cast<std::size_t>(r) * nv,
                        dtau.data() + static_cast<std::size_t>(r) * nv, pt_phys_r(r), dt, settings,
                        sqn.data(), svn.data(), slam.data(), sdqn.data(), sdvn.data(),
                        sdlam.data());
                    check_vec(got_dqn, sdqn, static_cast<std::size_t>(r) * nv, nv, ctol,
                        "CUDA constrained_step_jvp dq");
                    check_vec(got_dvn, sdvn, static_cast<std::size_t>(r) * nv, nv, ctol,
                        "CUDA constrained_step_jvp dv");
                }

                reset_state();
                DeviceArray<T> dev_gdqn(BK * nv), dev_gdvn(BK * nv);
                cu::constrained_step_jvp(dev_model, batch, settings, dt, tg_c, dev_qn.ptr,
                    dev_vn.ptr, dev_lam.ptr, dev_gda_c.ptr, dev_gdqn.ptr, dev_gdvn.ptr,
                    dev_gdlam_c.ptr);
                wait();
                const auto got_gdqn = dev_gdqn.download(), got_gdvn = dev_gdvn.download();
                for (int r = 0; r < B; ++r) {
                    Workspace<T> s_ws(per_robot_models[r]);
                    JvpWorkspace<T> s_jvp(per_robot_models[r]);
                    ContactSet<T> sset(per_robot_models[r], contacts);
                    std::vector<T> sqn(nq), svn(nv), slam(m),
                        sdqn(static_cast<std::size_t>(K) * nv),
                        sdvn(static_cast<std::size_t>(K) * nv),
                        sdlam(static_cast<std::size_t>(K) * m);
                    constrained_step_jvp(per_robot_models[r], s_ws, s_jvp, sset, q_ptr(r), v_ptr(r),
                        tau_ptr(r), tg_r(r, false, true), dt, settings, sqn.data(), svn.data(),
                        slam.data(), sdqn.data(), sdvn.data(), sdlam.data());
                    check_vec(got_gdqn, sdqn, static_cast<std::size_t>(r) * K * nv,
                        static_cast<std::size_t>(K) * nv, ctol, "CUDA constrained_step_jvp TG dq");
                    check_vec(got_gdvn, sdvn, static_cast<std::size_t>(r) * K * nv,
                        static_cast<std::size_t>(K) * nv, ctol, "CUDA constrained_step_jvp TG dv");
                }

                reset_state();
                DeviceArray<T> dev_qnb(qn_bar), dev_vnb(vn_bar);
                dev_cot.dirty();
                cu::constrained_step_vjp(dev_model, batch, settings, dt, dev_vn.ptr, dev_qnb.ptr,
                    dev_vnb.ptr, dev_lb.ptr, dev_lam.ptr, dev_qb.ptr, dev_vb.ptr, dev_tb.ptr,
                    dev_cot.view());
                wait();
                {
                    std::vector<HostCotangents> ref_cot;
                    for (int r = 0; r < B; ++r) {
                        Workspace<T> s_ws(per_robot_models[r]);
                        VjpWorkspace<T> s_vjp(per_robot_models[r]);
                        ContactSet<T> sset(per_robot_models[r], contacts);
                        ref_cot.emplace_back(nb, nv);
                        std::vector<T> slam(m), sqb(nv), svb(nv), stb(nv);
                        auto pc = ref_cot.back().view();
                        constrained_step_vjp(per_robot_models[r], s_ws, s_vjp, sset, q_ptr(r),
                            v_ptr(r), tau_ptr(r), dt,
                            got_vn.data() + static_cast<std::size_t>(r) * nv,
                            qn_bar.data() + static_cast<std::size_t>(r) * nv,
                            vn_bar.data() + static_cast<std::size_t>(r) * nv,
                            lam_bar.data() + static_cast<std::size_t>(r) * m, settings, slam.data(),
                            sqb.data(), svb.data(), stb.data(), pc);
                    }
                    check_cotangents(dev_cot, ref_cot, ctol, "CUDA constrained_step_vjp");
                }
            }
            batch.clear_contacts();
        }

        // 5. Dense RNEA Regressors & Standalone Gravity / Joint-Dynamics Jacobians (dirty buffers!)
        {
            reset_state();
            const std::size_t Y_sz = static_cast<std::size_t>(nv) * 10 * nb;
            const std::size_t P_sz = static_cast<std::size_t>(nv) * 6 * nb;
            const std::size_t G_sz = static_cast<std::size_t>(nv) * 3;
            DeviceArray<T> dev_Y(static_cast<std::size_t>(B) * Y_sz),
                dev_P(static_cast<std::size_t>(B) * P_sz),
                dev_G(static_cast<std::size_t>(B) * G_sz),
                dev_arm(static_cast<std::size_t>(B) * nv),
                dev_damp(static_cast<std::size_t>(B) * nv),
                dev_fric(static_cast<std::size_t>(B) * nv);
            dev_Y.fill_dirty(T(-99.5));
            dev_P.fill_dirty(T(-99.5));
            dev_G.fill_dirty(T(-99.5));
            dev_arm.fill_dirty(T(-99.5));
            dev_damp.fill_dirty(T(-99.5));
            dev_fric.fill_dirty(T(-99.5));

            ParameterRegressorOutputs<T> outs { };
            outs.inertial_params = dev_Y.ptr;
            outs.placements = dev_P.ptr;
            outs.gravity = dev_G.ptr;
            outs.armature = dev_arm.ptr;
            outs.damping = dev_damp.ptr;
            outs.friction = dev_fric.ptr;
            cu::joint_torque_regressor(dev_model, batch, outs);
            wait();

            const auto got_Y = dev_Y.download(), got_P = dev_P.download(), got_G = dev_G.download(),
                       got_arm = dev_arm.download(), got_damp = dev_damp.download(),
                       got_fric = dev_fric.download();

            DeviceArray<T> dev_Y_simple(static_cast<std::size_t>(B) * Y_sz),
                dev_G_only(static_cast<std::size_t>(B) * G_sz),
                dev_arm_only(static_cast<std::size_t>(B) * nv),
                dev_damp_only(static_cast<std::size_t>(B) * nv),
                dev_fric_only(static_cast<std::size_t>(B) * nv);
            dev_Y_simple.fill_dirty(T(123.0));
            dev_G_only.fill_dirty(T(123.0));
            dev_arm_only.fill_dirty(T(123.0));
            dev_damp_only.fill_dirty(T(123.0));
            dev_fric_only.fill_dirty(T(123.0));
            cu::joint_torque_regressor(dev_model, batch, dev_Y_simple.ptr);
            cu::rnea_gravity_jacobian(dev_model, batch, dev_G_only.ptr);
            cu::rnea_joint_dynamics_jacobian(
                dev_model, batch, dev_arm_only.ptr, dev_damp_only.ptr, dev_fric_only.ptr);
            wait();
            const auto got_Y_simple = dev_Y_simple.download(), got_G_only = dev_G_only.download(),
                       got_arm_only = dev_arm_only.download(),
                       got_damp_only = dev_damp_only.download(),
                       got_fric_only = dev_fric_only.download();

            for (int r = 0; r < B; ++r) {
                Workspace<T> s_ws(per_robot_models[r]);
                DerivativeWorkspace<T> s_deriv(per_robot_models[r]);
                std::vector<T> sY(Y_sz), sP(P_sz), sG(G_sz), sarm(nv), sdamp(nv), sfric(nv);
                ParameterRegressorOutputs<T> souts { };
                souts.inertial_params = sY.data();
                souts.placements = sP.data();
                souts.gravity = sG.data();
                souts.armature = sarm.data();
                souts.damping = sdamp.data();
                souts.friction = sfric.data();
                joint_torque_regressor(
                    per_robot_models[r], s_ws, s_deriv, q_ptr(r), v_ptr(r), a_ptr(r), souts);
                check_vec(got_Y, sY, static_cast<std::size_t>(r) * Y_sz, Y_sz, tol,
                    "CUDA joint_torque_regressor Y");
                check_vec(got_Y_simple, sY, static_cast<std::size_t>(r) * Y_sz, Y_sz, tol,
                    "CUDA joint_torque_regressor simple Y");
                check_vec(got_P, sP, static_cast<std::size_t>(r) * P_sz, P_sz, tol,
                    "CUDA joint_torque_regressor P");
                check_vec(got_G, sG, static_cast<std::size_t>(r) * G_sz, G_sz, tol,
                    "CUDA joint_torque_regressor G");
                check_vec(got_G_only, sG, static_cast<std::size_t>(r) * G_sz, G_sz, tol,
                    "CUDA rnea_gravity_jacobian");
                check_vec(got_arm, sarm, static_cast<std::size_t>(r) * nv, nv, tol,
                    "CUDA joint_torque_regressor arm");
                check_vec(got_damp, sdamp, static_cast<std::size_t>(r) * nv, nv, tol,
                    "CUDA joint_torque_regressor damp");
                check_vec(got_fric, sfric, static_cast<std::size_t>(r) * nv, nv, tol,
                    "CUDA joint_torque_regressor fric");
                check_vec(got_arm_only, sarm, static_cast<std::size_t>(r) * nv, nv, tol,
                    "CUDA rnea_joint_dynamics_jacobian arm");
                check_vec(got_damp_only, sdamp, static_cast<std::size_t>(r) * nv, nv, tol,
                    "CUDA rnea_joint_dynamics_jacobian damp");
                check_vec(got_fric_only, sfric, static_cast<std::size_t>(r) * nv, nv, tol,
                    "CUDA rnea_joint_dynamics_jacobian fric");
            }
        }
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
        { "placements_every_algorithm<float>",
            [] { test_placements_every_algorithm<float>(models::branching_tree<float>()); } },
        { "placements_every_algorithm<double>",
            [] {
                test_placements_every_algorithm<double>(models::branching_tree<double>(), true);
            } },
        { "placements_every_algorithm_mimic<float>",
            [] {
                test_placements_every_algorithm<float>(
                    cuda_mimic::make_mimic_model<float>(false), true);
            } },
        { "placements_every_algorithm_mimic<double>",
            [] {
                test_placements_every_algorithm<double>(
                    cuda_mimic::make_mimic_model<double>(false), true);
            } },
        { "placements_every_algorithm_mimic_floating<double>",
            [] {
                test_placements_every_algorithm<double>(
                    cuda_mimic::make_mimic_model<double>(true), true);
            } },
        { "placements_device_and_partial<float>",
            [] { test_placements_device_and_partial<float>(); } },
        { "placements_device_and_partial<double>",
            [] { test_placements_device_and_partial<double>(); } },
        { "placements_invalid<double>", [] { test_placements_invalid<double>(); } },
        { "param_derivatives_regressors<float>",
            [] {
                test_parameter_derivatives_and_regressors<float>(
                    models::branching_tree<float>(), false);
            } },
        { "param_derivatives_regressors<double>",
            [] {
                test_parameter_derivatives_and_regressors<double>(
                    models::branching_tree<double>(), true);
            } },
        { "param_derivatives_regressors_mimic<double>",
            [] {
                test_parameter_derivatives_and_regressors<double>(
                    cuda_mimic::make_mimic_model<double>(false), false);
            } },
        { "param_derivatives_regressors_mimic_floating<double>",
            [] {
                test_parameter_derivatives_and_regressors<double>(
                    cuda_mimic::make_mimic_model<double>(true), true);
            } },
    };
}
