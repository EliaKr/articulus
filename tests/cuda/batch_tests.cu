#include <articulus/cuda.hpp>

#include <articulus/algorithm/aba.hpp>
#include <articulus/algorithm/configuration.hpp>
#include <articulus/algorithm/jacobian.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/rnea.hpp>

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/cuda_device_array.hpp"
#include "../support/cuda_mimic_batch.hpp"
#include "../support/models.hpp"
#include "../support/test_runner.hpp"

namespace
{

    template <class T> articulus::Model<T> make_batch_size_model()
    {
        articulus::Model<T> model;
        model.add_root();
        const auto inertia = articulus::SpatialInertia<T>::from_com(T(1.4),
            { T(0.08), -T(0.03), T(0.05) },
            { T(0.25), T(0.01), T(0.02), T(0.01), T(0.3), T(0.015), T(0.02), T(0.015), T(0.35) });
        const int hinge = model.add_body("hinge", 0,
            articulus::JointModel<T>::revolute({ T(0.2), T(0.4), T(0.7) }),
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_y(T(0.15))),
                { T(0.3), -T(0.1), T(0.2) } },
            inertia);
        model.add_frame("tool", hinge,
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_x(T(-0.2))),
                { T(0.12), T(-0.04), T(0.08) } });
        model = model.with_gravity({ T(0.3), -T(0.4), -T(9.7) });
        return model;
    }

    std::vector<int> cuda_batch_sizes()
    {
        // The 63/64/65 cases straddle the default two-warp launch size;
        // the smaller cases exercise zero, one, and short batches.
        return { 0, 1, 2, 31, 32, 33, 63, 64, 65 };
    }

    template <class T>
    std::vector<T> download_values(const T* device_values, std::size_t count, const char* operation)
    {
        std::vector<T> values(count);
        if (count != 0) {
            articulus::cuda::detail::check(
                cudaMemcpy(values.data(), device_values, count * sizeof(T), cudaMemcpyDeviceToHost),
                operation);
        }
        return values;
    }

    template <class T> void test_cuda_batch_size_boundaries()
    {
        const articulus::Model<T> model = make_batch_size_model<T>();
        const int nq = model.nq();
        const int nv = model.nv();
        const int body_count = model.num_bodies();
        const int frame_count = model.num_frames();
        const T tolerance = std::is_same_v<T, float> ? T(8e-4) : T(8e-11);
        articulus::cuda::DeviceModel<T> device_model(model);

        for (const int batch_size : cuda_batch_sizes()) {
            const std::size_t q_count = static_cast<std::size_t>(nq) * batch_size;
            const std::size_t v_count = static_cast<std::size_t>(nv) * batch_size;
            articulus::BatchState<T> input(model, batch_size);
            for (int environment = 0; environment < batch_size; ++environment) {
                const T scale = T(environment + 1);
                input.q_of(environment)[0] = T(0.07) * scale;
                input.v_of(environment)[0] = -T(0.03) + T(0.01) * scale;
                input.a_of(environment)[0] = T(0.02) * scale;
                input.tau_of(environment)[0] = T(0.15) - T(0.02) * scale;
            }
            const std::vector<T> input_tau = input.tau;

            articulus::cuda::Batch<T> batch(
                device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config());
            batch.upload_state(input);

            std::vector<articulus::SE3<T>> body_poses(
                static_cast<std::size_t>(body_count) * batch_size);
            std::vector<articulus::SE3<T>> frame_poses(
                static_cast<std::size_t>(frame_count) * batch_size);
            articulus::cuda::forward_frame_kinematics(device_model, batch);
            articulus::cuda::detail::check(
                cudaDeviceSynchronize(), "CUDA boundary FK synchronization");
            batch.download_body_poses(body_poses);
            batch.download_frame_poses(frame_poses);

            articulus::cuda::forward_frame_velocities(device_model, batch);
            articulus::cuda::detail::check(
                cudaDeviceSynchronize(), "CUDA boundary velocity synchronization");
            std::vector<articulus::SpatialMotion<T>> body_velocities(
                static_cast<std::size_t>(body_count) * batch_size);
            std::vector<articulus::SpatialMotion<T>> frame_velocities(
                static_cast<std::size_t>(frame_count) * batch_size);
            batch.download_body_velocities(body_velocities);
            batch.download_frame_velocities(frame_velocities);

            articulus::cuda::forward_frame_accelerations(device_model, batch);
            articulus::cuda::detail::check(
                cudaDeviceSynchronize(), "CUDA boundary acceleration synchronization");
            std::vector<articulus::SpatialMotion<T>> body_accelerations(
                static_cast<std::size_t>(body_count) * batch_size);
            std::vector<articulus::SpatialMotion<T>> frame_accelerations(
                static_cast<std::size_t>(frame_count) * batch_size);
            batch.download_body_accelerations(body_accelerations);
            batch.download_frame_accelerations(frame_accelerations);

            articulus::cuda::rnea(device_model, batch);
            articulus::cuda::detail::check(
                cudaDeviceSynchronize(), "CUDA boundary RNEA synchronization");
            articulus::BatchState<T> rnea_output(model, batch_size);
            batch.download_tau(rnea_output);

            batch.upload_tau(input);
            articulus::cuda::aba(device_model, batch);
            articulus::cuda::detail::check(
                cudaDeviceSynchronize(), "CUDA boundary ABA synchronization");
            articulus::BatchState<T> aba_output(model, batch_size);
            batch.download_accelerations(aba_output);

            std::vector<T> body_jacobian(static_cast<std::size_t>(6) * nv * batch_size);
            std::vector<T> frame_jacobian(static_cast<std::size_t>(6) * nv * batch_size);
            articulus::cuda::body_jacobian(
                device_model, batch, 1, articulus::ReferenceFrame::LocalWorldAligned);
            articulus::cuda::detail::check(
                cudaDeviceSynchronize(), "CUDA boundary body Jacobian synchronization");
            batch.download_jacobian(body_jacobian);
            articulus::cuda::frame_jacobian(
                device_model, batch, 0, articulus::ReferenceFrame::Local);
            articulus::cuda::detail::check(
                cudaDeviceSynchronize(), "CUDA boundary frame Jacobian synchronization");
            batch.download_jacobian(frame_jacobian);

            // Exercise every configuration entry point with the same batch
            // shape. Zero-sized calls intentionally pass null device buffers.
            std::vector<T> q_to = input.q;
            for (int environment = 0; environment < batch_size; ++environment) {
                q_to[static_cast<std::size_t>(environment)] += T(0.11);
            }
            T* device_q_to = articulus::cuda::detail::allocate<T>(q_count);
            T* device_q_next = articulus::cuda::detail::allocate<T>(q_count);
            T* device_interpolated = articulus::cuda::detail::allocate<T>(q_count);
            T* device_distance = articulus::cuda::detail::allocate<T>(batch_size);
            std::uint8_t* device_validity
                = articulus::cuda::detail::allocate<std::uint8_t>(batch_size);
            articulus::cuda::detail::copy_to_device(device_q_to, q_to.data(), q_count);
            articulus::cuda::integrate(
                device_model, batch, batch.q_data(), batch.v_data(), T(0.025), device_q_next);
            articulus::cuda::interpolate(
                device_model, batch, batch.q_data(), device_q_to, T(0.5), device_interpolated);
            articulus::cuda::difference(
                device_model, batch, batch.q_data(), device_q_to, batch.v_data());
            articulus::cuda::distance(
                device_model, batch, batch.q_data(), device_q_to, device_distance);
            articulus::cuda::zero(device_model, batch, batch.q_data());
            articulus::cuda::neutral(device_model, batch, batch.q_data());
            articulus::cuda::random_configuration(device_model, batch, 42, batch.q_data());
            articulus::cuda::is_configuration_valid(
                device_model, batch, batch.q_data(), device_validity);
            articulus::cuda::detail::check(
                cudaDeviceSynchronize(), "CUDA boundary configuration synchronization");

            const std::vector<T> q_next
                = download_values(device_q_next, q_count, "CUDA boundary integrate D2H");
            const std::vector<T> interpolated
                = download_values(device_interpolated, q_count, "CUDA boundary interpolate D2H");
            const std::vector<T> difference
                = download_values(batch.v_data(), v_count, "CUDA boundary difference D2H");
            const std::vector<T> distances
                = download_values(device_distance, batch_size, "CUDA boundary distance D2H");
            std::vector<std::uint8_t> validity(static_cast<std::size_t>(batch_size));
            if (batch_size != 0) {
                articulus::cuda::detail::check(
                    cudaMemcpy(validity.data(), device_validity,
                        static_cast<std::size_t>(batch_size), cudaMemcpyDeviceToHost),
                    "CUDA boundary validity D2H");
            }

            articulus::Workspace<T> reference_workspace(model);
            for (int environment = 0; environment < batch_size; ++environment) {
                T q[1] { input.q_of(environment)[0] };
                T v[1] { input.v_of(environment)[0] };
                T a[1] { input.a_of(environment)[0] };
                T tau[1] { input_tau[environment] };
                std::vector<articulus::SE3<T>> expected_body(static_cast<std::size_t>(body_count));
                std::vector<articulus::SE3<T>> expected_frame(
                    static_cast<std::size_t>(frame_count));
                std::vector<articulus::SpatialMotion<T>> expected_body_velocity(
                    static_cast<std::size_t>(body_count));
                std::vector<articulus::SpatialMotion<T>> expected_frame_velocity(
                    static_cast<std::size_t>(frame_count));
                std::vector<articulus::SpatialMotion<T>> expected_body_acceleration(
                    static_cast<std::size_t>(body_count));
                std::vector<articulus::SpatialMotion<T>> expected_frame_acceleration(
                    static_cast<std::size_t>(frame_count));
                articulus::forward_frame_kinematics(
                    model, reference_workspace, q, expected_body.data(), expected_frame.data());
                articulus::forward_frame_velocities(model, reference_workspace, q, v,
                    expected_body_velocity.data(), expected_frame_velocity.data());
                articulus::forward_frame_accelerations(model, reference_workspace, q, v, a,
                    expected_body_acceleration.data(), expected_frame_acceleration.data());
                T expected_tau[1] { };
                T expected_acceleration[1] { };
                articulus::rnea(model, reference_workspace, q, v, a, expected_tau);
                articulus::aba(model, reference_workspace, q, v, tau, expected_acceleration);

                for (int body = 0; body < body_count; ++body) {
                    articulus_test::expect_pose_near(
                        body_poses[static_cast<std::size_t>(environment) * body_count + body],
                        expected_body[body], tolerance, "CUDA boundary FK body mismatch");
                    articulus_test::expect_motion_near(
                        body_velocities[static_cast<std::size_t>(environment) * body_count + body],
                        expected_body_velocity[body], tolerance,
                        "CUDA boundary body velocity mismatch");
                    articulus_test::expect_motion_near(
                        body_accelerations[static_cast<std::size_t>(environment) * body_count
                            + body],
                        expected_body_acceleration[body], tolerance,
                        "CUDA boundary body acceleration mismatch");
                }
                articulus_test::expect_pose_near(frame_poses[environment], expected_frame[0],
                    tolerance, "CUDA boundary FK frame mismatch");
                articulus_test::expect_motion_near(frame_velocities[environment],
                    expected_frame_velocity[0], tolerance, "CUDA boundary frame velocity mismatch");
                articulus_test::expect_motion_near(frame_accelerations[environment],
                    expected_frame_acceleration[0], tolerance,
                    "CUDA boundary frame acceleration mismatch");
                articulus_test::expect_near(rnea_output.tau_of(environment)[0], expected_tau[0],
                    tolerance, "CUDA boundary RNEA mismatch");
                articulus_test::expect_near(aba_output.a_of(environment)[0],
                    expected_acceleration[0], tolerance, "CUDA boundary ABA mismatch");

                T expected_next[1] { };
                T expected_interpolated[1] { };
                T q_to_environment[1] { q_to[environment] };
                articulus::integrate(model, q, v, T(0.025), expected_next);
                articulus::interpolate(model, q, q_to_environment, T(0.5), expected_interpolated);
                articulus_test::expect_near(q_next[environment], expected_next[0], tolerance,
                    "CUDA boundary integrate mismatch");
                articulus_test::expect_near(interpolated[environment], expected_interpolated[0],
                    tolerance, "CUDA boundary interpolate mismatch");
                articulus_test::expect_near(difference[environment], T(0.11), tolerance,
                    "CUDA boundary difference mismatch");
                articulus_test::expect_near(
                    distances[environment], T(0.11), tolerance, "CUDA boundary distance mismatch");
                articulus_test::expect(
                    validity[environment] == 1, "CUDA boundary random configuration is invalid");
            }

            articulus_test::expect_finite(
                body_jacobian, "CUDA boundary body Jacobian is non-finite");
            articulus_test::expect_finite(
                frame_jacobian, "CUDA boundary frame Jacobian is non-finite");
            articulus_test::expect_finite(q_next, "CUDA boundary integrate output is non-finite");
            articulus_test::expect_finite(
                interpolated, "CUDA boundary interpolation output is non-finite");
            articulus_test::expect_finite(
                difference, "CUDA boundary difference output is non-finite");
            articulus_test::expect_finite(distances, "CUDA boundary distance output is non-finite");

            cudaFree(device_q_to);
            cudaFree(device_q_next);
            cudaFree(device_interpolated);
            cudaFree(device_distance);
            cudaFree(device_validity);
        }
    }

    // Every bindable array of one batch bound to caller memory (the outputs filled with NaN
    // first), the same inputs uploaded to a second batch: each algorithm writes identical results.
    template <class T> void test_cuda_bound_arrays(const articulus::Model<T>& model)
    {
        using articulus::cuda::BatchArray;
        using articulus_test::DeviceArray;
        constexpr int batch_size = 37;
        const int nq = model.nq();
        const int nv = model.nv();
        articulus::cuda::DeviceModel<T> device_model(model);
        articulus::cuda::Batch<T> owned(device_model, batch_size);
        articulus::cuda::Batch<T> bound(device_model, batch_size);

        std::mt19937_64 rng(11);
        std::uniform_real_distribution<T> uniform(T(-0.6), T(0.6));
        articulus::BatchState<T> state(model, batch_size);
        for (int environment = 0; environment < batch_size; ++environment) {
            articulus::random_configuration(model, rng, state.q_of(environment));
            for (int dof = 0; dof < nv; ++dof) {
                state.v_of(environment)[dof] = uniform(rng);
                state.a_of(environment)[dof] = uniform(rng);
                state.tau_of(environment)[dof] = uniform(rng);
            }
        }
        const auto random_vector = [&] {
            std::vector<T> values(static_cast<std::size_t>(nv) * batch_size);
            for (T& value : values) {
                value = uniform(rng);
            }
            return values;
        };
        const std::vector<T> dq = random_vector(), dv = random_vector(), da = random_vector(),
                             dtau = random_vector(), tau_bar = random_vector(),
                             a_bar = random_vector();
        owned.upload_state(state);
        owned.upload_tau(state);
        owned.upload_dq(dq);
        owned.upload_dv(dv);
        owned.upload_da(da);
        owned.upload_dtau(dtau);
        owned.upload_tau_bar(tau_bar);
        owned.upload_a_bar(a_bar);

        const std::vector<std::pair<BatchArray, const std::vector<T>*>> inputs {
            { BatchArray::q, &state.q }, { BatchArray::v, &state.v }, { BatchArray::a, &state.a },
            { BatchArray::tau, &state.tau }, { BatchArray::dq, &dq }, { BatchArray::dv, &dv },
            { BatchArray::da, &da }, { BatchArray::dtau, &dtau }, { BatchArray::tau_bar, &tau_bar },
            { BatchArray::a_bar, &a_bar }
        };
        const BatchArray outputs[] { BatchArray::mass_matrix, BatchArray::inverse_mass_matrix,
            BatchArray::dtau_dq, BatchArray::dtau_dv, BatchArray::ddq_dq, BatchArray::ddq_dv,
            BatchArray::rnea_jvp_dtau, BatchArray::aba_jvp_da, BatchArray::rnea_vjp_q_bar,
            BatchArray::rnea_vjp_v_bar, BatchArray::rnea_vjp_a_bar, BatchArray::aba_vjp_tau_bar,
            BatchArray::aba_vjp_q_bar, BatchArray::aba_vjp_v_bar };
        // The batch's own q, which must survive the binding unchanged.
        bound.upload_state(state);
        const std::vector<T> own_q_before = state.q;
        std::map<BatchArray, std::unique_ptr<DeviceArray<T>>> memory;
        for (const auto& [array, values] : inputs) {
            memory[array] = std::make_unique<DeviceArray<T>>(*values);
            bound.bind(array, memory[array]->data);
        }
        for (const BatchArray array : outputs) {
            memory[array] = std::make_unique<DeviceArray<T>>(
                std::vector<T>(bound.array_size(array), std::numeric_limits<T>::quiet_NaN()));
            bound.bind(array, memory[array]->data);
        }
        for (const auto& [array, values] : memory) {
            articulus_test::expect(bound.is_bound(array) && !owned.is_bound(array),
                "CUDA bound array not reported bound");
        }
        articulus_test::expect(bound.q_data() == memory[BatchArray::q]->data
                && bound.array_size(BatchArray::q) == static_cast<std::size_t>(nq) * batch_size,
            "CUDA bound q is not the caller's memory");

        const auto compare = [&](BatchArray array, const T* own, const char* message) {
            const std::vector<T> expected = download_values(own, owned.array_size(array), message);
            const std::vector<T> actual = memory[array]->download();
            for (std::size_t entry = 0; entry < expected.size(); ++entry) {
                articulus_test::expect(actual[entry] == expected[entry], message);
            }
        };
        const auto run = [&](auto algorithm) {
            algorithm(owned);
            algorithm(bound);
            articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA bound synchronization");
        };

        run([&](auto& batch) { articulus::cuda::rnea(device_model, batch); });
        compare(BatchArray::tau, owned.tau_data(), "CUDA bound rnea mismatch");
        run([&](auto& batch) { articulus::cuda::aba(device_model, batch); });
        compare(BatchArray::a, owned.a_data(), "CUDA bound aba mismatch");
        run([&](auto& batch) { articulus::cuda::crba(device_model, batch); });
        compare(BatchArray::mass_matrix, owned.mass_matrix_device(), "CUDA bound crba mismatch");
        run([&](auto& batch) { articulus::cuda::inverse_mass_matrix(device_model, batch); });
        compare(BatchArray::inverse_mass_matrix, owned.inverse_mass_matrix_device(),
            "CUDA bound inverse_mass_matrix mismatch");
        run([&](auto& batch) { articulus::cuda::rnea_derivatives(device_model, batch); });
        compare(BatchArray::dtau_dq, owned.dtau_dq_device(), "CUDA bound dtau/dq mismatch");
        compare(BatchArray::dtau_dv, owned.dtau_dv_device(), "CUDA bound dtau/dv mismatch");
        run([&](auto& batch) { articulus::cuda::aba_derivatives(device_model, batch); });
        compare(BatchArray::ddq_dq, owned.ddq_dq_device(), "CUDA bound da/dq mismatch");
        compare(BatchArray::ddq_dv, owned.ddq_dv_device(), "CUDA bound da/dv mismatch");
        compare(BatchArray::inverse_mass_matrix, owned.inverse_mass_matrix_device(),
            "CUDA bound da/dtau mismatch");
        compare(BatchArray::a, owned.a_data(), "CUDA bound aba_derivatives a mismatch");
        run([&](auto& batch) { articulus::cuda::rnea_jvp(device_model, batch); });
        compare(BatchArray::rnea_jvp_dtau, owned.rnea_jvp_dtau_device(),
            "CUDA bound rnea_jvp mismatch");
        run([&](auto& batch) { articulus::cuda::aba_jvp(device_model, batch); });
        compare(BatchArray::aba_jvp_da, owned.aba_jvp_da_device(), "CUDA bound aba_jvp mismatch");
        run([&](auto& batch) { articulus::cuda::rnea_vjp(device_model, batch); });
        compare(BatchArray::rnea_vjp_q_bar, owned.rnea_vjp_q_bar_device(),
            "CUDA bound rnea_vjp q_bar mismatch");
        compare(BatchArray::rnea_vjp_v_bar, owned.rnea_vjp_v_bar_device(),
            "CUDA bound rnea_vjp v_bar mismatch");
        compare(BatchArray::rnea_vjp_a_bar, owned.rnea_vjp_a_bar_device(),
            "CUDA bound rnea_vjp a_bar mismatch");
        run([&](auto& batch) { articulus::cuda::aba_vjp(device_model, batch); });
        compare(BatchArray::aba_vjp_tau_bar, owned.aba_vjp_tau_bar_device(),
            "CUDA bound aba_vjp tau_bar mismatch");
        compare(BatchArray::aba_vjp_q_bar, owned.aba_vjp_q_bar_device(),
            "CUDA bound aba_vjp q_bar mismatch");
        compare(BatchArray::aba_vjp_v_bar, owned.aba_vjp_v_bar_device(),
            "CUDA bound aba_vjp v_bar mismatch");

        // A bound input written in place, then invalidated: the next call reads the new values.
        articulus::BatchState<T> moved(model, batch_size);
        for (int environment = 0; environment < batch_size; ++environment) {
            articulus::random_configuration(model, rng, moved.q_of(environment));
        }
        articulus::cuda::detail::copy_to_device(
            memory[BatchArray::q]->data, moved.q.data(), moved.q.size());
        bound.invalidate_body_state();
        state.q = moved.q;
        owned.upload_state(state);
        run([&](auto& batch) { articulus::cuda::crba(device_model, batch); });
        compare(BatchArray::mass_matrix, owned.mass_matrix_device(),
            "CUDA bound crba after an in-place write mismatch");

        // Overlapping another bound array is refused; unbinding restores the batch's own array.
        articulus_test::expect_throws_with<std::invalid_argument>(
            [&] { bound.bind(BatchArray::v, memory[BatchArray::q]->data + 1); }, "overlaps",
            "CUDA bind accepted an array overlapping a bound one");
        T* const caller_q = bound.q_data();
        bound.unbind(BatchArray::q);
        articulus_test::expect(!bound.is_bound(BatchArray::q) && bound.q_data() != caller_q,
            "CUDA unbind did not restore the batch's own q");
        bound.unbind_all();
        for (const BatchArray array : outputs) {
            articulus_test::expect(!bound.is_bound(array), "CUDA unbind_all left an array bound");
        }
        // The batch's own q still holds what it held before the binding.
        const std::vector<T> own_q = download_values(
            bound.q_data(), bound.array_size(BatchArray::q), "CUDA own q download");
        for (std::size_t index = 0; index < own_q.size(); ++index) {
            articulus_test::expect(
                own_q[index] == own_q_before[index], "CUDA unbind changed the batch's own q");
        }
    }

    // A caller array bound to a zero-size batch array (batch size 0) stays the caller's: the
    // batch's own storage is null there, and destroying the batch must not free the caller's.
    template <class T> void test_cuda_bind_zero_size()
    {
        using articulus::cuda::BatchArray;
        const auto model = make_batch_size_model<T>();
        articulus::cuda::DeviceModel<T> device_model(model);
        T* caller = nullptr;
        articulus::cuda::detail::check(cudaMalloc(&caller, 16 * sizeof(T)), "CUDA test allocation");
        {
            articulus::cuda::Batch<T> batch(device_model, 0);
            for (const BatchArray array : { BatchArray::q, BatchArray::tau, BatchArray::dq }) {
                batch.bind(array, caller);
                articulus_test::expect(
                    batch.is_bound(array), "CUDA bind of a zero-size array is not bound");
                batch.unbind(array);
                articulus_test::expect(
                    !batch.is_bound(array), "CUDA unbind of a zero-size array left it bound");
            }
            batch.bind(BatchArray::v, caller);
            articulus_test::expect(batch.v_data() == caller, "CUDA bound zero-size v not used");
        }
        cudaPointerAttributes attributes { };
        articulus_test::expect(cudaPointerGetAttributes(&attributes, caller) == cudaSuccess
                && attributes.type == cudaMemoryTypeDevice,
            "~Batch() freed a caller array bound to a zero-size array");
        articulus_test::expect(cudaFree(caller) == cudaSuccess,
            "the caller's array bound to a zero-size array was already freed");
    }

    // A batch that runs out of device memory part-way through its construction frees what it had
    // allocated: its first array takes an eighth of the free memory, so the first few fit and a
    // larger one after them does not.
    template <class T> void test_cuda_failed_construction_frees_its_memory()
    {
        const auto model = articulus_test::models::branching_tree<T>();
        articulus::cuda::DeviceModel<T> device_model(model);
        articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA test synchronize");
        std::size_t free_before = 0;
        std::size_t total = 0;
        articulus::cuda::detail::check(cudaMemGetInfo(&free_before, &total), "cudaMemGetInfo");
        const std::size_t robots
            = free_before / 8 / (static_cast<std::size_t>(model.nq()) * sizeof(T));
        if (robots > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            return; // more device memory than one batch can address: nothing to exhaust
        }
        articulus_test::expect_throws_as<std::runtime_error>(
            [&] { articulus::cuda::Batch<T> batch(device_model, static_cast<int>(robots)); },
            "CUDA batch larger than the device memory");
        static_cast<void>(cudaGetLastError()); // the failed cudaMalloc's error
        std::size_t free_after = 0;
        articulus::cuda::detail::check(cudaMemGetInfo(&free_after, &total), "cudaMemGetInfo");
        // Other processes on the device (ctest runs tests in parallel) move the free memory; the
        // batch's first array alone takes an eighth of it, so a leak is at least twice the slack.
        const std::size_t slack = free_before / 16;
        articulus_test::expect(free_after + slack >= free_before,
            "a CUDA batch that failed to construct leaked "
                + std::to_string((free_before - free_after) >> 20) + " MiB of device memory");
    }

    // The tangent and cotangent uploads check their size (nv per robot) with validation.
    template <class T> void test_cuda_coordinate_upload_sizes()
    {
        const auto model = make_batch_size_model<T>();
        articulus::cuda::DeviceModel<T> device_model(model);
        constexpr int batch_size = 3;
        articulus::cuda::Batch<T> batch(device_model, batch_size);
        const std::vector<T> right(static_cast<std::size_t>(model.nv()) * batch_size, T(0.5));
        const std::vector<T> short_values(right.size() - 1, T(0.5));
        using Upload = void (articulus::cuda::Batch<T>::*)(const std::vector<T>&);
        const std::pair<Upload, const char*> uploads[] = {
            { &articulus::cuda::Batch<T>::upload_dq, "upload_dq" },
            { &articulus::cuda::Batch<T>::upload_dv, "upload_dv" },
            { &articulus::cuda::Batch<T>::upload_da, "upload_da" },
            { &articulus::cuda::Batch<T>::upload_dtau, "upload_dtau" },
            { &articulus::cuda::Batch<T>::upload_tau_bar, "upload_tau_bar" },
            { &articulus::cuda::Batch<T>::upload_a_bar, "upload_a_bar" },
            { &articulus::cuda::Batch<T>::upload_inverse_mass_matvec_vjp_y_bar,
                "upload_inverse_mass_matvec_vjp_y_bar" },
        };
        for (const auto& entry : uploads) {
            const Upload upload = entry.first;
            const char* const name = entry.second;
            (batch.*upload)(right);
            articulus_test::expect_throws_as<std::invalid_argument>(
                [&] { (batch.*upload)(short_values); },
                std::string("CUDA ") + name + " accepted a short input");
        }
    }

} // namespace

articulus_test::TestCases cuda_batch_cases()
{
    return {
        { "batch_size_boundaries<float>", [] { test_cuda_batch_size_boundaries<float>(); } },
        { "batch_size_boundaries<double>", [] { test_cuda_batch_size_boundaries<double>(); } },
        { "bind_zero_size<float>", [] { test_cuda_bind_zero_size<float>(); } },
        { "bind_zero_size<double>", [] { test_cuda_bind_zero_size<double>(); } },
        { "coordinate_upload_sizes<double>", [] { test_cuda_coordinate_upload_sizes<double>(); } },
        { "failed_construction_frees_its_memory<double>",
            [] { test_cuda_failed_construction_frees_its_memory<double>(); } },
        { "bound_arrays<float>",
            [] {
                test_cuda_bound_arrays<float>(articulus_test::models::branching_tree<float>());
            } },
        { "bound_arrays<double>",
            [] {
                test_cuda_bound_arrays<double>(articulus_test::models::branching_tree<double>());
            } },
        { "bound_arrays_mimic<double>",
            [] {
                test_cuda_bound_arrays<double>(
                    articulus_test::cuda_mimic::make_mimic_model<double>(true));
            } },
    };
}
