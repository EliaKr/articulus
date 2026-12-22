#include <articulus/algorithm/aba.hpp>
#include <articulus/algorithm/configuration.hpp>
#include <articulus/algorithm/jacobian.hpp>
#include <articulus/algorithm/jacobian_time_derivative.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/rnea.hpp>
#include <articulus/algorithm/simd/aba_derivatives.hpp>
#include <articulus/algorithm/simd/constrained_dynamics.hpp>
#include <articulus/algorithm/simd/constrained_dynamics_vjp.hpp>
#include <articulus/algorithm/simd/crba.hpp>
#include <articulus/algorithm/simd/inverse_mass_matrix.hpp>
#include <articulus/algorithm/simd/rnea_derivatives.hpp>
#include <articulus/simd.hpp>

#include <algorithm>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/models.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::simd_errors
{

    void test_buffers_and_parameters()
    {
        using T = float;
        constexpr int width = 4;
        constexpr int batch_size = 3;
        const auto model = models::revolute_with_tool<T>();
        articulus::simd::Workspace<T, width> workspace(model, batch_size);
        const std::vector<T> q(model.nq() * batch_size, T(0));
        const std::vector<T> v(model.nv() * batch_size, T(0));
        const std::vector<T> a(model.nv() * batch_size, T(0));
        std::vector<T> tau(model.nv() * batch_size, T(0));
        std::mt19937 generator(42);

        expect_throws_with<std::invalid_argument>(
            [&] {
                articulus::simd::forward_kinematics(
                    model, workspace, static_cast<const T*>(nullptr));
            },
            "must not be null", "SIMD FK accepts a null configuration");
        expect_throws_with<std::invalid_argument>(
            [&] {
                articulus::simd::forward_velocities(
                    model, workspace, q.data(), static_cast<const T*>(nullptr));
            },
            "must not be null", "SIMD velocity FK accepts a null velocity");
        expect_throws_with<std::invalid_argument>(
            [&] {
                articulus::simd::forward_accelerations(
                    model, workspace, q.data(), v.data(), static_cast<const T*>(nullptr));
            },
            "must not be null", "SIMD acceleration FK accepts a null acceleration");
        expect_throws_with<std::invalid_argument>(
            [&] {
                articulus::simd::rnea(
                    model, workspace, q.data(), v.data(), a.data(), static_cast<T*>(nullptr));
            },
            "must not be null", "SIMD RNEA accepts null output storage");
        expect_throws_with<std::invalid_argument>(
            [&] {
                articulus::simd::aba(model, workspace, q.data(), v.data(),
                    static_cast<const T*>(nullptr), tau.data());
            },
            "must not be null", "SIMD ABA accepts null torque storage");
        expect_throws_with<std::invalid_argument>(
            [&] {
                articulus::simd::integrate(model, workspace, q.data(), v.data(),
                    std::numeric_limits<T>::quiet_NaN(), tau.data());
            },
            "must be finite", "SIMD integration accepts a non-finite timestep");
        expect_throws_with<std::invalid_argument>(
            [&] {
                articulus::simd::interpolate(model, workspace, q.data(), q.data(),
                    std::numeric_limits<T>::infinity(), tau.data());
            },
            "must be finite", "SIMD interpolation accepts a non-finite parameter");
        expect_throws_with<std::invalid_argument>(
            [&] {
                articulus::simd::random_configuration(
                    model, workspace, generator, tau.data(), T(0));
            },
            "must be finite and positive",
            "SIMD random configuration accepts a non-positive range");
        expect_throws_with<std::invalid_argument>(
            [&] {
                articulus::simd::forward_velocities(model, workspace, q.data(), v.data(),
                    static_cast<articulus::SpatialMotion<T>*>(nullptr),
                    static_cast<articulus::ReferenceFrame>(255));
            },
            "Unknown reference frame", "SIMD kinematics accepts an invalid reference frame");

        expect_throws_as<std::logic_error>(
            [&] { articulus::simd::update_frames(model, workspace); },
            "SIMD frame update before FK is not a valid operation");
        expect_throws_as<std::logic_error>(
            [&] { articulus::simd::update_frame_velocities(model, workspace); },
            "SIMD frame velocity update before velocity FK is not a valid operation");
        expect_throws_as<std::logic_error>(
            [&] { articulus::simd::update_frame_accelerations(model, workspace); },
            "SIMD frame acceleration update before acceleration FK is not a valid operation");

        auto other_model = models::revolute_with_tool<T>();
        articulus::simd::Workspace<T, width> other_workspace(other_model, batch_size);
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::simd::forward_kinematics(model, other_workspace, q.data()); },
            "SIMD workspace from another model is accepted");
    }

    void test_batch_validation_and_download_lifecycle()
    {
        using T = float;
        constexpr int width = 4;
        const auto model = models::revolute_with_tool<T>();

        expect_throws_as<std::invalid_argument>(
            [&] { articulus::simd::Workspace<T, width> invalid(model, 1, -1); },
            "negative SIMD thread count is accepted");
        articulus::simd::Workspace<T, width> workspace(model, 1);
        expect_throws_as<std::invalid_argument>([&] { workspace.parallel_for(-1, [](int) { }); },
            "negative SIMD parallel-for count is accepted");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::BatchView<T, width> invalid(
                    model, 1, nullptr, nullptr, nullptr, nullptr);
            },
            "SIMD BatchView accepts null storage for a non-empty batch");

        articulus::BatchState<T> malformed(model, 2);
        malformed.q.pop_back();
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::simd::BatchView<T, width> invalid(model, malformed); },
            "SIMD BatchView accepts malformed BatchState storage");

        articulus::simd::Batch<T, width> batch(model, 1);
        std::vector<articulus::SE3<T>> poses(model.num_bodies());
        expect_throws_as<std::logic_error>([&] { batch.download_body_poses(poses); },
            "SIMD pose download before FK is not rejected");
        std::vector<articulus::SpatialMotion<T>> velocities(model.num_bodies());
        expect_throws_as<std::logic_error>([&] { batch.download_body_velocities(velocities); },
            "SIMD velocity download before FK is not rejected");
        articulus::BatchState<T> accelerations(model, 1);
        expect_throws_as<std::logic_error>([&] { batch.download_accelerations(accelerations); },
            "SIMD generalized acceleration download before ABA is not rejected");
    }

    // The Batch and BatchView overloads with caller outputs check those outputs and the model,
    // like the workspace overloads.
    void test_batch_overload_outputs()
    {
        using T = float;
        constexpr int width = 4;
        constexpr int batch_size = 3;
        const auto model = models::revolute_with_tool<T>();
        const auto other = models::revolute_with_tool<T>();
        articulus::simd::Batch<T, width> batch(model, batch_size);
        articulus::BatchState<T> state(model, batch_size);
        articulus::simd::BatchView<T, width> view(model, state);
        std::vector<T> matrix(static_cast<std::size_t>(model.nv()) * model.nv() * batch_size);
        T* none = nullptr;
        const auto check = [&](auto& target, const char* what) {
            expect_throws_as<std::invalid_argument>(
                [&] { articulus::simd::crba(model, target, none); },
                std::string(what) + " crba accepts a null M");
            expect_throws_as<std::invalid_argument>(
                [&] { articulus::simd::crba(other, target, matrix.data()); },
                std::string(what) + " crba accepts another model");
            expect_throws_as<std::invalid_argument>(
                [&] { articulus::simd::inverse_mass_matrix(model, target, none); },
                std::string(what) + " inverse_mass_matrix accepts a null Minv");
            expect_throws_as<std::invalid_argument>(
                [&] { articulus::simd::rnea_derivatives(model, target, matrix.data(), none); },
                std::string(what) + " rnea_derivatives accepts a null dtau_dv");
            expect_throws_as<std::invalid_argument>(
                [&] {
                    articulus::simd::aba_derivatives(
                        model, target, matrix.data(), matrix.data(), none);
                },
                std::string(what) + " aba_derivatives accepts a null ddq_dtau");
        };
        check(batch, "Batch");
        check(view, "BatchView");
    }

    // The constrained calls check their coordinate and force arrays before writing anything (the
    // direct solver would otherwise copy v into v_plus first), the impulse VJP its v_plus_bar.
    void test_constrained_buffers()
    {
        using T = double;
        constexpr int width = articulus::simd::native_width_v<T>;
        constexpr int batch = 3;
        auto model = models::branching_tree<T>();
        const int tip = model.add_frame("contact", model.num_bodies() - 1);
        const articulus::ContactSet<T> set(
            model, { { tip, articulus::ContactKind::Point, articulus::ReferenceFrame::Local } });
        articulus::simd::Workspace<T, width> workspace(model, batch, 1);
        const std::size_t nv = static_cast<std::size_t>(model.nv()) * batch;
        const std::size_t m = static_cast<std::size_t>(set.force_dimension());
        std::vector<T> q(static_cast<std::size_t>(model.nq()) * batch);
        for (int robot = 0; robot < batch; ++robot) {
            articulus::neutral(model, q.data() + static_cast<std::size_t>(robot) * model.nq());
        }
        const std::vector<T> x(nv, T(0.1));
        std::vector<T> out(nv), out2(nv), out3(nv), forces(m * batch), G(m * m * batch);
        T* none = nullptr;
        for (const auto solver :
            { articulus::ConstraintSolver::Recursive, articulus::ConstraintSolver::Direct }) {
            articulus::ConstraintSettings<T> settings;
            settings.solver = solver;
            const std::string where = solver == articulus::ConstraintSolver::Direct
                ? " (direct solver)"
                : " (recursive solver)";
            const auto rejects = [&](auto&& call, const std::string& what) {
                expect_throws_as<std::invalid_argument>(call, what + where);
            };
            rejects(
                [&] {
                    articulus::simd::constrained_aba(model, workspace, set, q.data(), none,
                        x.data(), settings, out.data(), forces.data());
                },
                "constrained_aba accepts a null v");
            rejects(
                [&] {
                    articulus::simd::constrained_aba(model, workspace, set, q.data(), x.data(),
                        none, settings, out.data(), forces.data());
                },
                "constrained_aba accepts a null tau");
            rejects(
                [&] {
                    articulus::simd::constrained_aba(model, workspace, set, q.data(), x.data(),
                        x.data(), settings, none, forces.data());
                },
                "constrained_aba accepts a null a");
            rejects(
                [&] {
                    articulus::simd::constrained_aba(model, workspace, set, q.data(), x.data(),
                        x.data(), settings, out.data(), none);
                },
                "constrained_aba accepts a null lambda");
            std::fill(out.begin(), out.end(), T(7));
            rejects(
                [&] {
                    articulus::simd::impulse_dynamics(model, workspace, set, q.data(), none, T(0),
                        settings, out.data(), forces.data());
                },
                "impulse_dynamics accepts a null v");
            expect(out[0] == T(7), "impulse_dynamics wrote v_plus before checking v" + where);
            rejects(
                [&] {
                    articulus::simd::impulse_dynamics(model, workspace, set, q.data(), x.data(),
                        T(0), settings, out.data(), none);
                },
                "impulse_dynamics accepts a null impulse");
            rejects(
                [&] {
                    articulus::simd::constrained_aba_vjp(model, workspace, set, q.data(), x.data(),
                        x.data(), none, static_cast<const T*>(nullptr), settings, out.data(),
                        forces.data(), out2.data(), out3.data(), out3.data());
                },
                "constrained_aba_vjp accepts a null a_bar");
            rejects(
                [&] {
                    articulus::simd::impulse_dynamics_vjp(model, workspace, set, q.data(), x.data(),
                        T(0), none, static_cast<const T*>(nullptr), settings, out.data(),
                        forces.data(), out2.data(), out3.data());
                },
                "impulse_dynamics_vjp accepts a null v_plus_bar");
        }
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::simd::delassus(model, workspace, set, q.data(), none); },
            "delassus accepts a null G");
    }

    // A pack block refuses arrays beyond its end.
    void test_pack_block_bound()
    {
        constexpr int width = 4;
        std::vector<double> storage(4 * width); // a block of 3 arrays, then room it must not use
        articulus::simd::detail::PackBlock<double, width> block { storage.data(), 0, width,
            storage.data() + 3 * width };
        block.output(2);
        block.output(1);
        expect_throws_as<std::logic_error>([&] { block.output(1); }, "a pack block overflow");
    }

    // A thread pool needs a thread.
    void test_thread_pool_size()
    {
        expect_throws_as<std::invalid_argument>(
            [] { articulus::simd::detail::ThreadPool pool(0); }, "a pool of no thread");
    }

    // The in-place configuration operations of a Batch drop its Jacobian and accelerations.
    void test_in_place_configuration_invalidates_results()
    {
        using T = double;
        constexpr int width = articulus::simd::native_width_v<T>;
        constexpr int batch = 3;
        auto model = models::branching_tree<T>();
        const int tip = model.add_frame("contact", model.num_bodies() - 1);
        articulus::simd::Batch<T, width> state(model, batch);
        articulus::BatchState<T> host(model, batch);
        std::vector<T> jacobian(static_cast<std::size_t>(6) * model.nv() * batch);
        const auto computed = [&] {
            articulus::simd::neutral(model, state);
            articulus::simd::aba(model, state);
            articulus::simd::frame_jacobian(model, state, tip);
        };
        const auto stale = [&](const char* what) {
            expect_throws_as<std::logic_error>(
                [&] { state.download_jacobian(jacobian); }, std::string(what) + ": Jacobian");
            expect_throws_as<std::logic_error>(
                [&] { state.download_accelerations(host); }, std::string(what) + ": accelerations");
        };
        computed();
        articulus::simd::integrate(model, state, T(0.01));
        stale("integrate");
        computed();
        articulus::simd::zero(model, state);
        stale("zero");
        computed();
        articulus::simd::neutral(model, state);
        stale("neutral");
        computed();
        std::mt19937 generator(5);
        articulus::simd::random_configuration(model, state, generator);
        stale("random_configuration");
    }

    // Center of mass, its Jacobian and the Jacobian time derivatives: null inputs and outputs,
    // states that were not computed, out-of-range targets, unknown reference frames and a
    // workspace of another model.
    void test_center_of_mass_and_derivative_errors()
    {
        using T = float;
        using articulus::ReferenceFrame;
        using articulus::Vec3;
        constexpr int width = 4;
        constexpr int batch_size = 3;
        const auto model = models::revolute_with_tool<T>();
        articulus::simd::Workspace<T, width> workspace(model, batch_size);
        const std::vector<T> q(model.nq() * batch_size, T(0));
        const std::vector<T> v(model.nv() * batch_size, T(0));
        const std::vector<T> a(model.nv() * batch_size, T(0));
        const T* null_input = nullptr;
        std::vector<Vec3<T>> com(batch_size), vcom(batch_size), acom(batch_size);
        std::vector<T> matrix(static_cast<std::size_t>(6) * model.nv() * batch_size);
        const auto bad_reference = static_cast<ReferenceFrame>(255);
        const auto null_vectors = static_cast<Vec3<T>*>(nullptr);

        expect_throws_as<std::invalid_argument>(
            [&] { articulus::simd::center_of_mass(model, workspace, null_input, com.data()); },
            "SIMD COM accepts a null configuration");
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::simd::center_of_mass(model, workspace, q.data(), null_vectors); },
            "SIMD COM accepts a null position output");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::center_of_mass(
                    model, workspace, q.data(), null_input, com.data(), vcom.data());
            },
            "SIMD COM velocity accepts a null velocity");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::center_of_mass(
                    model, workspace, q.data(), v.data(), com.data(), null_vectors);
            },
            "SIMD COM velocity accepts a null velocity output");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::center_of_mass(model, workspace, q.data(), v.data(), null_input,
                    com.data(), vcom.data(), acom.data());
            },
            "SIMD COM acceleration accepts a null acceleration");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::center_of_mass(model, workspace, q.data(), v.data(), a.data(),
                    com.data(), vcom.data(), null_vectors);
            },
            "SIMD COM acceleration accepts a null acceleration output");

        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::center_of_mass_jacobian(
                    model, workspace, null_input, matrix.data());
            },
            "SIMD COM Jacobian accepts a null configuration");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::center_of_mass_jacobian(
                    model, workspace, q.data(), static_cast<T*>(nullptr));
            },
            "SIMD COM Jacobian accepts a null output");
        expect_throws_as<std::logic_error>(
            [&] { articulus::simd::center_of_mass_jacobian(model, workspace, matrix.data()); },
            "SIMD COM Jacobian without body poses is not a valid operation");
        expect_throws_as<std::logic_error>(
            [&] {
                articulus::simd::center_of_mass_jacobian_time_derivative(
                    model, workspace, matrix.data());
            },
            "SIMD COM Jacobian derivative without velocities is not a valid operation");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::center_of_mass_jacobian_time_derivative(
                    model, workspace, q.data(), null_input, matrix.data());
            },
            "SIMD COM Jacobian derivative accepts a null velocity");

        // Poses alone do not make the velocity-dependent results valid.
        articulus::simd::forward_kinematics(model, workspace, q.data());
        expect_throws_as<std::logic_error>(
            [&] {
                articulus::simd::center_of_mass_jacobian_time_derivative(
                    model, workspace, matrix.data());
            },
            "SIMD COM Jacobian derivative with poses only is not a valid operation");
        expect_throws_as<std::logic_error>(
            [&] {
                articulus::simd::body_jacobian_time_derivative(model, workspace, 1, matrix.data());
            },
            "SIMD body Jacobian derivative with poses only is not a valid operation");
        expect_throws_as<std::logic_error>(
            [&] {
                articulus::simd::frame_jacobian_time_derivative(model, workspace, 0, matrix.data());
            },
            "SIMD frame Jacobian derivative with poses only is not a valid operation");

        articulus::simd::Workspace<T, width> fresh(model, batch_size);
        expect_throws_as<std::logic_error>(
            [&] { articulus::simd::body_jacobian_time_derivative(model, fresh, 1, matrix.data()); },
            "SIMD body Jacobian derivative from an uninitialized workspace is not a valid "
            "operation");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::body_jacobian_time_derivative(
                    model, fresh, null_input, v.data(), 1, matrix.data());
            },
            "SIMD body Jacobian derivative accepts a null configuration");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::body_jacobian_time_derivative(
                    model, fresh, q.data(), null_input, 1, matrix.data());
            },
            "SIMD body Jacobian derivative accepts a null velocity");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::body_jacobian_time_derivative(
                    model, fresh, q.data(), v.data(), 1, static_cast<T*>(nullptr));
            },
            "SIMD body Jacobian derivative accepts a null output");
        expect_throws_as<std::out_of_range>(
            [&] {
                articulus::simd::body_jacobian_time_derivative(
                    model, fresh, q.data(), v.data(), -1, matrix.data());
            },
            "negative SIMD body Jacobian derivative index is not rejected as out of range");
        expect_throws_as<std::out_of_range>(
            [&] {
                articulus::simd::body_jacobian_time_derivative(
                    model, fresh, q.data(), v.data(), 2, matrix.data());
            },
            "SIMD body Jacobian derivative index past the last body is not rejected");
        expect_throws_as<std::out_of_range>(
            [&] {
                articulus::simd::frame_jacobian_time_derivative(
                    model, fresh, q.data(), v.data(), 1, matrix.data());
            },
            "invalid SIMD frame Jacobian derivative index is not rejected as out of range");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::body_jacobian_time_derivative(
                    model, fresh, q.data(), v.data(), 1, matrix.data(), bad_reference);
            },
            "SIMD body Jacobian derivative accepts an invalid reference frame");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::frame_jacobian_time_derivative(
                    model, fresh, q.data(), v.data(), 0, matrix.data(), bad_reference);
            },
            "SIMD frame Jacobian derivative accepts an invalid reference frame");

        auto other_model = models::revolute_with_tool<T>();
        articulus::simd::Workspace<T, width> other_workspace(other_model, batch_size);
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::simd::center_of_mass(model, other_workspace, q.data(), com.data()); },
            "SIMD COM accepts a workspace from another model");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::body_jacobian_time_derivative(
                    model, other_workspace, q.data(), v.data(), 1, matrix.data());
            },
            "SIMD body Jacobian derivative accepts a workspace from another model");

        // The joint-rate cache: velocities are required, inputs are checked, and the workspace
        // must belong to the model.
        articulus::simd::Workspace<T, width> rate_workspace(model, batch_size);
        expect_throws_as<std::logic_error>(
            [&] { articulus::simd::compute_jacobians_time_derivative(model, rate_workspace); },
            "SIMD rate cache from an uninitialized workspace is not a valid operation");
        articulus::simd::forward_kinematics(model, rate_workspace, q.data());
        expect_throws_as<std::logic_error>(
            [&] { articulus::simd::compute_jacobians_time_derivative(model, rate_workspace); },
            "SIMD rate cache with poses only is not a valid operation");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::compute_jacobians_time_derivative(
                    model, rate_workspace, null_input, v.data());
            },
            "SIMD rate cache accepts a null configuration");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::compute_jacobians_time_derivative(
                    model, rate_workspace, q.data(), null_input);
            },
            "SIMD rate cache accepts a null velocity");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::compute_jacobians_time_derivative(
                    model, other_workspace, q.data(), v.data());
            },
            "SIMD rate cache accepts a workspace from another model");
        articulus::simd::compute_jacobians_time_derivative(
            model, rate_workspace, q.data(), v.data());
        expect(rate_workspace.has_jacobians() && rate_workspace.has_jacobian_rates(),
            "the SIMD rate cache did not build both caches");
        articulus::simd::forward_velocities(model, rate_workspace, q.data(), v.data());
        expect(!rate_workspace.has_jacobian_rates() && !rate_workspace.has_jacobians(),
            "new SIMD velocities do not invalidate the rate cache");

        // The valid calls still work after all the rejections.
        articulus::simd::center_of_mass(
            model, workspace, q.data(), v.data(), a.data(), com.data(), vcom.data(), acom.data());
        articulus::simd::center_of_mass_jacobian_time_derivative(model, workspace, matrix.data());
        articulus::simd::body_jacobian_time_derivative(model, workspace, 1, matrix.data());
        articulus::simd::frame_jacobian_time_derivative(model, workspace, 0, matrix.data());
    }

    TestCases cases()
    {
        return {
            { "buffers_and_parameters", [] { test_buffers_and_parameters(); } },
            { "batch_validation_and_download_lifecycle",
                [] { test_batch_validation_and_download_lifecycle(); } },
            { "batch_overload_outputs", [] { test_batch_overload_outputs(); } },
            { "constrained_buffers", [] { test_constrained_buffers(); } },
            { "thread_pool_size", [] { test_thread_pool_size(); } },
            { "pack_block_bound", [] { test_pack_block_bound(); } },
            { "in_place_configuration_invalidates_results",
                [] { test_in_place_configuration_invalidates_results(); } },
            { "center_of_mass_and_derivative_errors",
                [] { test_center_of_mass_and_derivative_errors(); } },
        };
    }

} // namespace articulus_test::simd_errors
