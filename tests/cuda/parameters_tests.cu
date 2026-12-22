#include <articulus/articulus.hpp>
#include <articulus/cuda.hpp>

#include <cuda_runtime_api.h>

#include <random>
#include <type_traits>
#include <vector>

#include "../support/cuda_device_array.hpp"
#include "../support/cuda_mimic_batch.hpp"
#include "../support/models.hpp"
#include "../support/parity/parameters.hpp"
#include "../support/test_runner.hpp"

using namespace articulus_test;
using namespace articulus_test::per_robot;
using namespace articulus_test::parity;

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
        const PartialInertiasCase<T> c(model, batch_size, { 1, 20, batch_size - 1 });
        articulus::cuda::DeviceModel<T> device_model(model);
        articulus::cuda::Batch<T> batch(device_model, batch_size);
        expect(batch.parameter_override_bytes() == 0, "no upload, no memory");

        batch.upload_inertias(c.robots, c.some_inertias);
        batch.upload_gravity(c.robots, c.some_gravity);
        expect(batch.parameter_override_bytes() > 0, "uploads hold memory");
        expect_results_near(
            batch_results(device_model, batch, c.in), scalar_results(c.expected_models, c.in));

        batch.clear_parameter_overrides();
        expect(batch.parameter_override_bytes() == 0, "clearing frees the uploads");
        expect_results_near(
            batch_results(device_model, batch, c.in), scalar_results(c.nominal_models, c.in));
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
        const PartialJointDynamicsCase<T> c(model, batch_size, { 0, 20, batch_size - 1 });
        articulus::cuda::DeviceModel<T> device_model(c.shared);
        articulus::cuda::Batch<T> batch(device_model, batch_size);
        batch.upload_armature(c.robots, c.armature);
        batch.upload_damping(c.robots, c.damping);
        batch.upload_friction(c.robots, c.friction, c.velocity);
        expect_results_near(
            batch_results(device_model, batch, c.in), scalar_results(c.expected_models, c.in));

        batch.clear_parameter_overrides();
        expect(batch.parameter_override_bytes() == 0, "clearing frees the uploads");
        expect_results_near(
            batch_results(device_model, batch, c.in), scalar_results(c.nominal_models, c.in));
    }

    template <class T> void test_invalid_joint_dynamics()
    {
        const articulus::Model<T> model = models::branching_tree<T>();
        articulus::cuda::DeviceModel<T> device_model(model);
        articulus::cuda::Batch<T> batch(device_model, 3);
        verify_invalid_joint_dynamics(batch, model, 3);
    }

    template <class T> void test_invalid_uploads()
    {
        const articulus::Model<T> model = models::branching_tree<T>();
        articulus::cuda::DeviceModel<T> device_model(model);
        articulus::cuda::Batch<T> batch(device_model, 3);
        verify_invalid_uploads(batch, model, 3);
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
        verify_placement_fk_and_body_jacobian(
            parameters.models, in.state.q, target_body,
            [&](int body, int robot) {
                return poses[static_cast<std::size_t>(robot) * model.num_bodies() + body];
            },
            J_batch, tol, "cuda");
    }

    template <class T> void test_placements_device_and_partial()
    {
        namespace cuda = articulus::cuda;
        const articulus::Model<T> model = models::branching_tree<T>();
        constexpr int batch_size = 7;
        const PartialPlacementsCase<T> c(model, batch_size, { 0, 3, 6 }, 3);
        cuda::DeviceModel<T> device_model(model);

        // Upload order invariance: inertias then placements.
        {
            cuda::Batch<T> batch(device_model, batch_size);
            batch.upload_inertias(c.parameters.inertias);
            batch.upload_placements(c.parameters.placements);
            batch.upload_gravity(c.parameters.gravity);
            expect_results_near(batch_results(device_model, batch, c.in),
                scalar_results(c.parameters.models, c.in));
        }

        // Device upload_placements_device + upload_translations_device parity with host uploads.
        {
            cuda::Batch<T> host_b(device_model, batch_size);
            cuda::Batch<T> dev_b(device_model, batch_size);
            std::vector<T> pose_rows;
            pose_rows.reserve(c.some_placements.size() * 7);
            for (const articulus::SE3<T>& p : c.some_placements) {
                const articulus::Quaternion<T> q = p.rotation.quaternion();
                pose_rows.push_back(q.w);
                pose_rows.push_back(q.x);
                pose_rows.push_back(q.y);
                pose_rows.push_back(q.z);
                pose_rows.push_back(p.translation.x);
                pose_rows.push_back(p.translation.y);
                pose_rows.push_back(p.translation.z);
            }
            host_b.upload_placements(c.robots, c.some_placements);
            auto d_poses = cuda::detail::allocate_buffer<T>(pose_rows.size());
            auto d_robots = cuda::detail::allocate_buffer<int>(c.robots.size());
            cuda::detail::copy_to_device(d_poses, pose_rows.data(), pose_rows.size());
            cuda::detail::copy_to_device(d_robots, c.robots.data(), c.robots.size());
            dev_b.upload_placements_device(
                d_poses.get(), d_robots.get(), static_cast<int>(c.robots.size()));
            wait();
            expect_results_near(
                batch_results(device_model, host_b, c.in), scalar_results(c.expected_models, c.in));
            expect_results_near(
                batch_results(device_model, dev_b, c.in), scalar_results(c.expected_models, c.in));

            // Translation-only update on robot 3 preserving its custom rotations.
            std::vector<T> trans_rows;
            trans_rows.reserve(c.shifted_translations.size() * 3);
            for (const articulus::Vec3<T>& t : c.shifted_translations) {
                trans_rows.push_back(t.x);
                trans_rows.push_back(t.y);
                trans_rows.push_back(t.z);
            }
            host_b.upload_translations({ c.target_robot }, c.shifted_translations);
            auto d_trans = cuda::detail::allocate_buffer<T>(trans_rows.size());
            auto d_single = cuda::detail::allocate_buffer<int>(1);
            cuda::detail::copy_to_device(d_trans, trans_rows.data(), trans_rows.size());
            cuda::detail::copy_to_device(d_single, &c.target_robot, 1);
            dev_b.upload_translations_device(d_trans.get(), d_single.get(), 1);
            wait();
            expect_results_near(batch_results(device_model, host_b, c.in),
                scalar_results(c.after_translations_models, c.in));
            expect_results_near(batch_results(device_model, dev_b, c.in),
                scalar_results(c.after_translations_models, c.in));

            host_b.clear_parameter_overrides();
            expect(host_b.parameter_override_bytes() == 0, "clearing placements frees bytes");
            expect_results_near(
                batch_results(device_model, host_b, c.in), scalar_results(c.nominal_models, c.in));
        }
    }

    template <class T> void test_placements_invalid()
    {
        const articulus::Model<T> model = models::branching_tree<T>();
        articulus::cuda::DeviceModel<T> device_model(model);
        articulus::cuda::Batch<T> batch(device_model, 3);
        verify_invalid_placements(batch, model, 3);
    }

    template <class T> struct DeviceCotangents
    {
        DeviceArray<T> mass, com, ic, pi, pl, tr, grav, arm, damp, fric;

        DeviceCotangents(int B, int nb, int nv) :
            mass(static_cast<std::size_t>(B) * nb),
            com(static_cast<std::size_t>(B) * nb * 3),
            ic(static_cast<std::size_t>(B) * nb * 6),
            pi(static_cast<std::size_t>(B) * nb * 10),
            pl(static_cast<std::size_t>(B) * nb * 6),
            tr(static_cast<std::size_t>(B) * nb * 3),
            grav(static_cast<std::size_t>(B) * 3),
            arm(static_cast<std::size_t>(B) * nv),
            damp(static_cast<std::size_t>(B) * nv),
            fric(static_cast<std::size_t>(B) * nv)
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

        articulus::ParameterCotangents<T> view()
        {
            articulus::ParameterCotangents<T> c { };
            c.mass = mass.data;
            c.com = com.data;
            c.inertia_com = ic.data;
            c.inertial_params = pi.data;
            c.placements = pl.data;
            c.translations = tr.data;
            c.gravity = grav.data;
            c.armature = arm.data;
            c.damping = damp.data;
            c.friction = fric.data;
            return c;
        }

        HostCotangents<T> download() const
        {
            HostCotangents<T> out;
            out.mass = mass.download();
            out.com = com.download();
            out.ic = ic.download();
            out.pi = pi.download();
            out.pl = pl.download();
            out.tr = tr.download();
            out.grav = grav.download();
            out.arm = arm.download();
            out.damp = damp.download();
            out.fric = fric.download();
            return out;
        }
    };

    template <class T>
    void test_parameter_derivatives_and_regressors(
        const articulus::Model<T>& base_model, bool with_redundant_contacts)
    {
        using namespace articulus;
        namespace cu = articulus::cuda;
        constexpr int B = 7;
        constexpr int K = 3;
        const int nb = base_model.num_bodies();
        const int nq = base_model.nq();
        const int nv = base_model.nv();
        const std::size_t BK = static_cast<std::size_t>(B) * K;
        const T tol = std::is_same_v<T, float> ? T(2e-3) : T(1e-10);
        const T ctol = std::is_same_v<T, float> ? T(5e-3) : T(1e-9);
        const unsigned seed
            = static_cast<unsigned>(424242 + nb + nv + (with_redundant_contacts ? 17 : 0));

        const FullPerRobotOverrides<T> overrides(base_model, B, seed, 1.0);
        cu::DeviceModel<T> dev_model(base_model);
        cu::Batch<T> batch(dev_model, B);
        overrides.upload_to(batch);

        const ParamDerivInputs<T> in(base_model, B, K, seed + 1);

        DeviceArray<T> dev_dm(in.dm), dev_dc(in.dc), dev_dic(in.dic), dev_dpi(in.dpi);
        DeviceArray<T> dev_dpl(in.dpl), dev_dtr(in.dtr), dev_dg(in.dg);
        DeviceArray<T> dev_darm(in.darm), dev_ddamp(in.ddamp), dev_dfric(in.dfric);

        ParameterTangents<T> pt_phys_dev { };
        pt_phys_dev.mass = dev_dm.data;
        pt_phys_dev.com = dev_dc.data;
        pt_phys_dev.inertia_com = dev_dic.data;
        pt_phys_dev.placements = dev_dpl.data;
        pt_phys_dev.translations = dev_dtr.data;
        pt_phys_dev.gravity = dev_dg.data;
        pt_phys_dev.armature = dev_darm.data;
        pt_phys_dev.damping = dev_ddamp.data;
        pt_phys_dev.friction = dev_dfric.data;

        ParameterTangents<T> pt_std_dev { };
        pt_std_dev.inertial_params = dev_dpi.data;
        pt_std_dev.placements = dev_dpl.data;
        pt_std_dev.gravity = dev_dg.data;
        pt_std_dev.armature = dev_darm.data;
        pt_std_dev.damping = dev_ddamp.data;
        pt_std_dev.friction = dev_dfric.data;

        const ParameterTangents<T> pt_phys_host = in.pt_physical(true);
        const ParameterTangents<T> pt_std_host = in.pt_standard(true, false);

        DeviceArray<T> dev_gdq(in.g_dq), dev_gdv(in.g_dv), dev_gda(in.g_da), dev_gdtau(in.g_dtau);
        DeviceArray<T> dev_gdm(in.g_dm), dev_gdc(in.g_dc), dev_gdic(in.g_dic), dev_gdpl(in.g_dpl),
            dev_gdtr(in.g_dtr), dev_gdg(in.g_dg), dev_gdarm(in.g_darm), dev_gddamp(in.g_ddamp),
            dev_gdfric(in.g_dfric);

        ParameterTangents<T> gpt_dev { };
        gpt_dev.mass = dev_gdm.data;
        gpt_dev.com = dev_gdc.data;
        gpt_dev.inertia_com = dev_gdic.data;
        gpt_dev.placements = dev_gdpl.data;
        gpt_dev.translations = dev_gdtr.data;
        gpt_dev.gravity = dev_gdg.data;
        gpt_dev.armature = dev_gdarm.data;
        gpt_dev.damping = dev_gddamp.data;
        gpt_dev.friction = dev_gdfric.data;

        const auto reset_state = [&] {
            wait();
            batch.upload_state(in.state);
            batch.upload_tau(in.state);
            batch.upload_dq(in.dq);
            batch.upload_dv(in.dv);
            batch.upload_da(in.da);
            batch.upload_dtau(in.dtau);
            batch.upload_tau_bar(in.tau_bar);
            batch.upload_a_bar(in.a_bar);
        };

        DeviceCotangents<T> dev_cot(B, nb, nv);

        // 1. RNEA JVP (physical, standard, TangentGroup) & VJP
        {
            reset_state();
            cu::rnea_jvp(dev_model, batch, pt_phys_dev);
            wait();
            std::vector<T> got_dtau(static_cast<std::size_t>(B) * nv);
            batch.download(batch.rnea_jvp_dtau_device(), got_dtau);
            verify_rnea_jvp_parity(
                overrides.models, in, pt_phys_host, got_dtau, tol, "CUDA rnea_jvp physical", true);

            reset_state();
            cu::rnea_jvp(dev_model, batch, pt_std_dev);
            wait();
            batch.download(batch.rnea_jvp_dtau_device(), got_dtau);
            verify_rnea_jvp_parity(
                overrides.models, in, pt_std_host, got_dtau, tol, "CUDA rnea_jvp standard", true);

            reset_state();
            TangentGroup<T> tg_rnea(K);
            tg_rnea.dq = dev_gdq.data;
            tg_rnea.dv = dev_gdv.data;
            tg_rnea.da = dev_gda.data;
            tg_rnea.parameters = gpt_dev;
            DeviceArray<T> dev_gdtau_out(BK * nv);
            cu::rnea_jvp(dev_model, batch, tg_rnea, dev_gdtau_out.data);
            verify_rnea_tg_jvp_parity(overrides.models, in, true, dev_gdtau_out.download(), tol,
                "CUDA rnea_jvp TangentGroup", true);

            reset_state();
            dev_cot.dirty();
            cu::rnea_vjp(dev_model, batch, dev_cot.view());
            verify_rnea_vjp_parity(
                overrides.models, in, dev_cot.download(), tol, "CUDA rnea_vjp", true);
        }

        // 2. ABA JVP (single + TangentGroup) & VJP
        {
            reset_state();
            cu::aba_jvp(dev_model, batch, pt_phys_dev);
            wait();
            std::vector<T> got_da(static_cast<std::size_t>(B) * nv);
            batch.download(batch.aba_jvp_da_device(), got_da);
            verify_aba_jvp_parity(
                overrides.models, in, pt_phys_host, got_da, tol, "CUDA aba_jvp", true);

            reset_state();
            TangentGroup<T> tg_aba(K);
            tg_aba.dq = dev_gdq.data;
            tg_aba.dv = dev_gdv.data;
            tg_aba.dtau = dev_gdtau.data;
            tg_aba.parameters = gpt_dev;
            DeviceArray<T> dev_gda_out(BK * nv);
            cu::aba_jvp(dev_model, batch, tg_aba, dev_gda_out.data);
            verify_aba_tg_jvp_parity(overrides.models, in, true, dev_gda_out.download(), tol,
                "CUDA aba_jvp TangentGroup", true);

            reset_state();
            dev_cot.dirty();
            cu::aba_vjp(dev_model, batch, dev_cot.view());
            verify_aba_vjp_parity(
                overrides.models, in, dev_cot.download(), tol, "CUDA aba_vjp", true);
        }

        // 3. Step JVP (single + TangentGroup) & VJP
        {
            const T dt = T(0.01);
            reset_state();
            DeviceArray<T> dev_qn(static_cast<std::size_t>(B) * nq),
                dev_vn(static_cast<std::size_t>(B) * nv), dev_dqn(static_cast<std::size_t>(B) * nv),
                dev_dvn(static_cast<std::size_t>(B) * nv);
            cu::step_jvp(dev_model, batch, dt, pt_phys_dev, dev_qn.data, dev_vn.data, dev_dqn.data,
                dev_dvn.data);
            const auto got_vn = dev_vn.download();
            verify_step_jvp_parity(overrides.models, in, pt_phys_host, dt, dev_dqn.download(),
                dev_dvn.download(), tol, "CUDA step_jvp", true);

            reset_state();
            TangentGroup<T> tg_step(K);
            tg_step.dq = dev_gdq.data;
            tg_step.dv = dev_gdv.data;
            tg_step.dtau = dev_gdtau.data;
            tg_step.parameters = gpt_dev;
            DeviceArray<T> dev_gdqn(BK * nv), dev_gdvn(BK * nv);
            cu::step_jvp(dev_model, batch, dt, tg_step, dev_qn.data, dev_vn.data, dev_gdqn.data,
                dev_gdvn.data);
            verify_step_tg_jvp_parity(overrides.models, in, true, dt, dev_gdqn.download(),
                dev_gdvn.download(), tol, "CUDA step_jvp TG", true);

            reset_state();
            DeviceArray<T> dev_qnb(in.qn_bar), dev_vnb(in.vn_bar),
                dev_qb(static_cast<std::size_t>(B) * nv), dev_vb(static_cast<std::size_t>(B) * nv),
                dev_tb(static_cast<std::size_t>(B) * nv);
            dev_cot.dirty();
            cu::step_vjp(dev_model, batch, dt, dev_vn.data, dev_qnb.data, dev_vnb.data, dev_qb.data,
                dev_vb.data, dev_tb.data, dev_cot.view());
            verify_step_vjp_parity(
                overrides.models, in, dt, got_vn, dev_cot.download(), tol, "CUDA step_vjp", true);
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

            std::mt19937 rng(seed + 7);
            std::uniform_real_distribution<double> u(-1.0, 1.0);
            const auto rand_vec = [&](std::size_t n) {
                std::vector<T> out(n);
                for (T& x : out) {
                    x = static_cast<T>(0.5 * u(rng));
                }
                return out;
            };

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
                    dev_model, batch, pt_phys_dev, dev_y.data, dev_dy.data);
                verify_contact_jvp_parity(overrides.models, in, contacts, lam, dlam, pt_phys_host,
                    dev_dy.download(), tol, "CUDA contact_jvp", true);

                DeviceArray<T> dev_gdlam(gdlam), dev_gdy(BK * nv);
                TangentGroup<T> tg_c(K);
                tg_c.dq = dev_gdq.data;
                tg_c.d_contact_forces = dev_gdlam.data;
                tg_c.parameters = gpt_dev;
                cu::contact_jacobian_transpose_matvec_jvp(
                    dev_model, batch, tg_c, dev_gdlam.data, dev_y.data, dev_gdy.data);
                verify_contact_tg_jvp_parity(overrides.models, in, contacts, lam, gdlam, true,
                    dev_gdy.download(), tol, "CUDA contact_jvp TG", true);

                DeviceArray<T> dev_yb(in.tau_bar);
                dev_cot.dirty();
                cu::contact_jacobian_transpose_matvec_vjp(
                    dev_model, batch, dev_yb.data, dev_y.data, dev_cot.view());
                verify_contact_vjp_parity(overrides.models, in, contacts, lam, dev_cot.download(),
                    tol, "CUDA contact_vjp", true);
            }

            const auto lam_bar = rand_vec(static_cast<std::size_t>(B) * m);
            const std::vector<Contact> no_app;
            const std::vector<T> no_vals;
            DeviceArray<T> dev_a(static_cast<std::size_t>(B) * nv),
                dev_lam(static_cast<std::size_t>(B) * m), dev_da(static_cast<std::size_t>(B) * nv),
                dev_dlam(static_cast<std::size_t>(B) * m), dev_gda_c(BK * nv), dev_gdlam_c(BK * m),
                dev_ab(in.a_bar), dev_lb(lam_bar), dev_qb(static_cast<std::size_t>(B) * nv),
                dev_vb(static_cast<std::size_t>(B) * nv), dev_tb(static_cast<std::size_t>(B) * nv);

            for (ConstraintSolver solver :
                { ConstraintSolver::Direct, ConstraintSolver::Recursive }) {
                ConstraintSettings<T> settings { };
                settings.solver = solver;
                settings.tolerance = std::is_same_v<T, float> ? T(1e-5) : T(1e-12);
                settings.max_iterations = 200;

                reset_state();
                cu::constrained_aba_jvp(dev_model, batch, settings, pt_phys_dev, dev_a.data,
                    dev_lam.data, dev_da.data, dev_dlam.data);
                verify_constrained_aba_jvp_parity(overrides.models, in, contacts, pt_phys_host,
                    settings, dev_da.download(), dev_dlam.download(), ctol,
                    "CUDA constrained_aba_jvp", true);

                reset_state();
                TangentGroup<T> tg_c(K);
                tg_c.dq = dev_gdq.data;
                tg_c.dv = dev_gdv.data;
                tg_c.dtau = dev_gdtau.data;
                tg_c.parameters = gpt_dev;
                cu::constrained_aba_jvp(dev_model, batch, settings, tg_c, dev_a.data, dev_lam.data,
                    dev_gda_c.data, dev_gdlam_c.data);
                verify_constrained_aba_tg_jvp_parity(overrides.models, in, contacts, true, settings,
                    dev_gda_c.download(), dev_gdlam_c.download(), ctol,
                    "CUDA constrained_aba_jvp TG", true);

                reset_state();
                dev_cot.dirty();
                cu::constrained_aba_vjp(dev_model, batch, settings, dev_ab.data, dev_lb.data,
                    dev_a.data, dev_lam.data, dev_qb.data, dev_vb.data, dev_tb.data,
                    dev_cot.view());
                verify_constrained_aba_vjp_parity(overrides.models, in, contacts, lam_bar, settings,
                    dev_cot.download(), ctol, "CUDA constrained_aba_vjp", true);

                const T restitution = T(0.35);
                reset_state();
                cu::impulse_dynamics_jvp(dev_model, batch, restitution, settings, pt_phys_dev,
                    dev_a.data, dev_lam.data, dev_da.data, dev_dlam.data);
                verify_impulse_jvp_parity(overrides.models, in, contacts, restitution, pt_phys_host,
                    settings, dev_da.download(), dev_dlam.download(), ctol, "CUDA impulse_jvp",
                    true);

                reset_state();
                cu::impulse_dynamics_jvp(dev_model, batch, restitution, settings, tg_c, dev_a.data,
                    dev_lam.data, dev_gda_c.data, dev_gdlam_c.data);
                verify_impulse_tg_jvp_parity(overrides.models, in, contacts, restitution, true,
                    settings, dev_gda_c.download(), dev_gdlam_c.download(), ctol,
                    "CUDA impulse_jvp TG", true);

                reset_state();
                dev_cot.dirty();
                cu::impulse_dynamics_vjp(dev_model, batch, restitution, settings, dev_ab.data,
                    dev_lb.data, dev_a.data, dev_lam.data, dev_qb.data, dev_vb.data,
                    dev_cot.view());
                verify_impulse_vjp_parity(overrides.models, in, contacts, restitution, lam_bar,
                    settings, dev_cot.download(), ctol, "CUDA impulse_vjp", true);

                const T dt = T(0.01);
                reset_state();
                DeviceArray<T> dev_qn(static_cast<std::size_t>(B) * nq),
                    dev_vn(static_cast<std::size_t>(B) * nv),
                    dev_dqn(static_cast<std::size_t>(B) * nv),
                    dev_dvn(static_cast<std::size_t>(B) * nv);
                cu::constrained_step_jvp(dev_model, batch, settings, dt, pt_phys_dev, dev_qn.data,
                    dev_vn.data, dev_lam.data, dev_dqn.data, dev_dvn.data, dev_dlam.data);
                const auto got_vn = dev_vn.download();
                verify_constrained_step_jvp_parity(overrides.models, in, contacts, pt_phys_host, dt,
                    settings, no_app, no_vals, no_vals, dev_dqn.download(), dev_dvn.download(),
                    ctol, "CUDA constrained_step_jvp", true);

                reset_state();
                DeviceArray<T> dev_gdqn(BK * nv), dev_gdvn(BK * nv);
                cu::constrained_step_jvp(dev_model, batch, settings, dt, tg_c, dev_qn.data,
                    dev_vn.data, dev_lam.data, dev_gda_c.data, dev_gdqn.data, dev_gdvn.data,
                    dev_gdlam_c.data);
                verify_constrained_step_tg_jvp_parity(overrides.models, in, contacts, true, dt,
                    settings, dev_gdqn.download(), dev_gdvn.download(), ctol,
                    "CUDA constrained_step_jvp TG", true);

                reset_state();
                DeviceArray<T> dev_qnb(in.qn_bar), dev_vnb(in.vn_bar);
                dev_cot.dirty();
                cu::constrained_step_vjp(dev_model, batch, settings, dt, dev_vn.data, dev_qnb.data,
                    dev_vnb.data, dev_lb.data, dev_lam.data, dev_qb.data, dev_vb.data, dev_tb.data,
                    dev_cot.view());
                verify_constrained_step_vjp_parity(overrides.models, in, contacts, dt, got_vn,
                    lam_bar, settings, no_app, no_vals, dev_cot.download(), ctol,
                    "CUDA constrained_step_vjp", true);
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

            ParameterRegressorOutputs<T> outs { dev_Y.data, dev_P.data, dev_G.data, dev_arm.data,
                dev_damp.data, dev_fric.data };
            cu::joint_torque_regressor(dev_model, batch, outs);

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
            cu::joint_torque_regressor(dev_model, batch, dev_Y_simple.data);
            cu::rnea_gravity_jacobian(dev_model, batch, dev_G_only.data);
            cu::rnea_joint_dynamics_jacobian(
                dev_model, batch, dev_arm_only.data, dev_damp_only.data, dev_fric_only.data);

            const auto got_Y_simple = dev_Y_simple.download();
            const auto got_G_only = dev_G_only.download();
            const auto got_arm_only = dev_arm_only.download();
            const auto got_damp_only = dev_damp_only.download();
            const auto got_fric_only = dev_fric_only.download();
            verify_regressors_parity(overrides.models, in, dev_Y.download(), dev_P.download(),
                dev_G.download(), dev_arm.download(), dev_damp.download(), dev_fric.download(), tol,
                "CUDA joint_torque_regressor", true, &got_Y_simple, &got_G_only, &got_arm_only,
                &got_damp_only, &got_fric_only);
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
