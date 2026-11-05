#include "../support/pinocchio_go2.hpp"
#include "../support/pinocchio_random_chain.hpp"
#include <articulus/algorithm/constrained_dynamics.hpp>
#include <articulus/algorithm/constrained_dynamics_derivatives.hpp>
#include <articulus/articulus.hpp>

#include <pinocchio/algorithm/constrained-dynamics-derivatives.hpp>
#include <pinocchio/algorithm/constrained-dynamics.hpp>
#include <pinocchio/algorithm/delassus.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/impulse-dynamics-derivatives.hpp>
#include <pinocchio/algorithm/impulse-dynamics.hpp>
#include <pinocchio/multibody.hpp>

#include <random>
#include <string>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::pinocchio_constrained
{
    using articulus::Contact;
    using articulus::ContactKind;
    using articulus::ReferenceFrame;
    using Vector = std::vector<double>;
    using ConstraintModels
        = PINOCCHIO_STD_VECTOR_WITH_EIGEN_ALLOCATOR(pinocchio::RigidConstraintModel);
    using ConstraintDatas
        = PINOCCHIO_STD_VECTOR_WITH_EIGEN_ALLOCATOR(pinocchio::RigidConstraintData);

    // A contact in both models: the Articulus contact and its Pinocchio frame.
    struct Pair
    {
        Contact contact;
        pinocchio::FrameIndex pin_frame;
    };

    struct Case
    {
        const articulus::Model<double>& model;
        const pinocchio::Model& pin_model;
        std::vector<Pair> pairs;
        Vector q, v, tau;
        Eigen::VectorXd pin_q, pin_v, pin_tau;
    };

    // The Pinocchio row of row `row` of a contact: Pinocchio puts a wrench's force first.
    int pin_row(const Contact& contact, int row)
    {
        return contact.kind == ContactKind::Point ? row : (row + 3) % 6;
    }

    int dimension(const Contact& contact) { return contact.kind == ContactKind::Point ? 3 : 6; }

    ConstraintModels constraint_models(
        const Case& c, double Kp, double Kd, const std::vector<pinocchio::SE3>& references)
    {
        ConstraintModels models;
        for (std::size_t index = 0; index < c.pairs.size(); ++index) {
            const Pair& pair = c.pairs[index];
            const pinocchio::Frame& frame = c.pin_model.frames[pair.pin_frame];
            const pinocchio::ReferenceFrame reference
                = pair.contact.reference == ReferenceFrame::Local ? pinocchio::LOCAL
                                                                  : pinocchio::LOCAL_WORLD_ALIGNED;
            pinocchio::RigidConstraintModel model(pair.contact.kind == ContactKind::Point
                    ? pinocchio::CONTACT_3D
                    : pinocchio::CONTACT_6D,
                c.pin_model, frame.parentJoint, frame.placement, 0,
                references.empty() ? pinocchio::SE3::Identity() : references[index], reference);
            model.baumgarte_corrector_parameters()
                = pinocchio::RigidConstraintModel::BaumgarteCorrectorParameters(Kp, Kd);
            models.push_back(model);
        }
        return models;
    }

    ConstraintDatas constraint_datas(const ConstraintModels& models)
    {
        ConstraintDatas datas;
        for (const auto& model : models) {
            datas.emplace_back(model);
        }
        return datas;
    }

    // `values` in the set's order against Pinocchio's stacked vector.
    void expect_contact_values(const Case& c, const Vector& values, const Eigen::VectorXd& pin,
        double tolerance, const std::string& message)
    {
        int offset = 0;
        for (const Pair& pair : c.pairs) {
            for (int row = 0; row < dimension(pair.contact); ++row) {
                expect_near(values[static_cast<std::size_t>(offset + row)],
                    pin[offset + pin_row(pair.contact, row)], tolerance, message);
            }
            offset += dimension(pair.contact);
        }
    }

    // A row-major matrix with the contacts' rows against Pinocchio's.
    void expect_contact_rows(const Case& c, const Vector& matrix, const Eigen::MatrixXd& pin,
        double tolerance, const std::string& message)
    {
        const int nv = c.model.nv();
        int offset = 0;
        for (const Pair& pair : c.pairs) {
            for (int row = 0; row < dimension(pair.contact); ++row) {
                for (int column = 0; column < nv; ++column) {
                    expect_near(matrix[static_cast<std::size_t>((offset + row) * nv + column)],
                        pin(offset + pin_row(pair.contact, row), column), tolerance, message);
                }
            }
            offset += dimension(pair.contact);
        }
    }

    void expect_matrix(const Vector& matrix, const Eigen::MatrixXd& pin, double tolerance,
        const std::string& message)
    {
        for (Eigen::Index row = 0; row < pin.rows(); ++row) {
            for (Eigen::Index column = 0; column < pin.cols(); ++column) {
                expect_near(matrix[static_cast<std::size_t>(row * pin.cols() + column)],
                    pin(row, column), tolerance, message);
            }
        }
    }

    // The forward dynamics, their derivatives, the impulses and the Delassus matrix, with
    // Baumgarte's terms against references at the frames moved by small twists.
    void compare(const Case& c, double Kp, double Kd, double tolerance, const std::string& label)
    {
        std::vector<Contact> contacts;
        for (const Pair& pair : c.pairs) {
            contacts.push_back(pair.contact);
        }
        const articulus::ContactSet<double> set(c.model, contacts);
        const int nv = c.model.nv();
        const std::size_t n = static_cast<std::size_t>(nv);
        const std::size_t m = static_cast<std::size_t>(set.force_dimension());
        articulus::Workspace<double> workspace(c.model);
        articulus::JvpWorkspace<double> jvp(c.model);
        articulus::DerivativeWorkspace<double> derivatives(c.model);
        pinocchio::Data data(c.pin_model);

        // References in both conventions.
        pinocchio::framesForwardKinematics(c.pin_model, data, c.pin_q);
        std::vector<pinocchio::SE3> pin_references;
        Vector references;
        for (std::size_t index = 0; index < c.pairs.size(); ++index) {
            Eigen::Matrix<double, 6, 1> twist;
            twist << 0.03, -0.02 * double(index + 1), 0.01, 0.05, 0.02, -0.04 * double(index + 1);
            const pinocchio::SE3 reference
                = data.oMf[c.pairs[index].pin_frame] * pinocchio::exp6(pinocchio::Motion(twist));
            pin_references.push_back(reference);
            const Eigen::Quaterniond quaternion(reference.rotation());
            for (const double value : { quaternion.w(), quaternion.x(), quaternion.y(),
                     quaternion.z(), reference.translation().x(), reference.translation().y(),
                     reference.translation().z() }) {
                references.push_back(value);
            }
        }

        articulus::ConstraintSettings<double> settings { };
        settings.Kp = Kp;
        settings.Kd = Kd;
        settings.tolerance = 1e-13;
        settings.max_iterations = 100;
        settings.mu = 1e-3;
        Vector a(n), lambda(m), da_dq(n * n), da_dv(n * n), da_dtau(n * n), dl_dq(m * n),
            dl_dv(m * n), dl_dtau(m * n);
        const auto result = articulus::constrained_aba_derivatives(c.model, workspace, derivatives,
            jvp, set, c.q.data(), c.v.data(), c.tau.data(), settings, a.data(), lambda.data(),
            da_dq.data(), da_dv.data(), da_dtau.data(), dl_dq.data(), dl_dv.data(), dl_dtau.data(),
            references.data());
        expect(result.residual < 1e-11, label + ": the iteration converges");

        ConstraintModels models = constraint_models(c, Kp, Kd, pin_references);
        ConstraintDatas datas = constraint_datas(models);
        pinocchio::ProximalSettings exact(1e-14, 0.0, 1);
        pinocchio::initConstraintDynamics(c.pin_model, data, models, datas);
        pinocchio::constraintDynamics(
            c.pin_model, data, c.pin_q, c.pin_v, c.pin_tau, models, datas, exact);
        for (int k = 0; k < nv; ++k) {
            expect_near(a[static_cast<std::size_t>(k)], data.ddq[k], tolerance,
                label + ": constrained accelerations differ");
        }
        expect_contact_values(
            c, lambda, data.lambda_c, tolerance, label + ": contact forces differ");

        // The direct solver without mu, as Pinocchio's.
        {
            articulus::ConstraintSettings<double> direct = settings;
            direct.solver = articulus::ConstraintSolver::Direct;
            direct.mu = 0.0;
            Vector a_direct(n), lambda_direct(m);
            articulus::constrained_aba(c.model, workspace, set, c.q.data(), c.v.data(),
                c.tau.data(), direct, a_direct.data(), lambda_direct.data(), references.data());
            for (int k = 0; k < nv; ++k) {
                expect_near(a_direct[static_cast<std::size_t>(k)], data.ddq[k], tolerance,
                    label + ": direct accelerations differ");
            }
            expect_contact_values(c, lambda_direct, data.lambda_c, tolerance,
                label + ": direct contact forces differ");
        }

        Eigen::MatrixXd pin_da_dq(nv, nv), pin_da_dv(nv, nv), pin_da_dtau(nv, nv),
            pin_dl_dq(static_cast<Eigen::Index>(m), nv),
            pin_dl_dv(static_cast<Eigen::Index>(m), nv),
            pin_dl_dtau(static_cast<Eigen::Index>(m), nv);
        pinocchio::computeConstraintDynamicsDerivatives(c.pin_model, data, models, datas, exact,
            pin_da_dq, pin_da_dv, pin_da_dtau, pin_dl_dq, pin_dl_dv, pin_dl_dtau);
        expect_matrix(da_dq, pin_da_dq, 10 * tolerance, label + ": da/dq differs");
        expect_matrix(da_dv, pin_da_dv, 10 * tolerance, label + ": da/dv differs");
        expect_matrix(da_dtau, pin_da_dtau, 10 * tolerance, label + ": da/dtau differs");
        expect_contact_rows(c, dl_dq, pin_dl_dq, 10 * tolerance, label + ": dlambda/dq differs");
        expect_contact_rows(c, dl_dv, pin_dl_dv, 10 * tolerance, label + ": dlambda/dv differs");
        expect_contact_rows(
            c, dl_dtau, pin_dl_dtau, 10 * tolerance, label + ": dlambda/dtau differs");

        if (Kp != 0.0 || Kd != 0.0) {
            return;
        }

        // The impulses and their derivatives.
        const double restitution = 0.25;
        Vector v_plus(n), impulse(m), dv_dq(n * n), dv_dv(n * n), di_dq(m * n), di_dv(m * n);
        articulus::impulse_dynamics_derivatives(c.model, workspace, derivatives, jvp, set,
            c.q.data(), c.v.data(), restitution, settings, v_plus.data(), impulse.data(),
            dv_dq.data(), dv_dv.data(), di_dq.data(), di_dv.data());
        ConstraintDatas impulse_datas = constraint_datas(models);
        pinocchio::impulseDynamics(
            c.pin_model, data, c.pin_q, c.pin_v, models, impulse_datas, restitution, exact);
        for (int k = 0; k < nv; ++k) {
            expect_near(v_plus[static_cast<std::size_t>(k)], data.dq_after[k], tolerance,
                label + ": velocities after the impact differ");
        }
        expect_contact_values(c, impulse, data.impulse_c, tolerance, label + ": impulses differ");
        Eigen::MatrixXd pin_dv_dq(nv, nv), pin_dv_dv(nv, nv),
            pin_di_dq(static_cast<Eigen::Index>(m), nv),
            pin_di_dv(static_cast<Eigen::Index>(m), nv);
        pinocchio::computeImpulseDynamicsDerivatives(c.pin_model, data, models, impulse_datas,
            restitution, exact, pin_dv_dq, pin_dv_dv, pin_di_dq, pin_di_dv);
        expect_matrix(dv_dq, pin_dv_dq, 10 * tolerance, label + ": dv_plus/dq differs");
        // Pinocchio's derivative in v is that of the velocity change.
        pin_dv_dv += Eigen::MatrixXd::Identity(nv, nv);
        expect_matrix(dv_dv, pin_dv_dv, 10 * tolerance, label + ": dv_plus/dv differs");
        expect_contact_rows(c, di_dq, pin_di_dq, 10 * tolerance, label + ": dimpulse/dq differs");
        expect_contact_rows(c, di_dv, pin_di_dv, 10 * tolerance, label + ": dimpulse/dv differs");

        // The Delassus matrix, which Pinocchio has in the frames' axes only.
        for (const Pair& pair : c.pairs) {
            if (pair.contact.reference != ReferenceFrame::Local) {
                return;
            }
        }
        Vector G(m * m);
        articulus::delassus(c.model, workspace, set, c.q.data(), G.data());
        Eigen::MatrixXd pin_G(static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(m));
        ConstraintDatas delassus_datas = constraint_datas(models);
        pin_G.setZero();
        pinocchio::computeDelassusMatrix(c.pin_model, data, c.pin_q, models, delassus_datas, pin_G);
        // Pinocchio fills the upper blocks.
        pin_G = Eigen::MatrixXd(pin_G.selfadjointView<Eigen::Upper>());
        int column_offset = 0;
        for (const Pair& column_pair : c.pairs) {
            for (int column = 0; column < dimension(column_pair.contact); ++column) {
                int row_offset = 0;
                for (const Pair& row_pair : c.pairs) {
                    for (int row = 0; row < dimension(row_pair.contact); ++row) {
                        expect_near(G[static_cast<std::size_t>(
                                        (column_offset + column) * m + row_offset + row)],
                            pin_G(row_offset + pin_row(row_pair.contact, row),
                                column_offset + pin_row(column_pair.contact, column)),
                            tolerance, label + ": Delassus matrix differs");
                    }
                    row_offset += dimension(row_pair.contact);
                }
            }
            column_offset += dimension(column_pair.contact);
        }
    }

    Eigen::VectorXd to_eigen(const Vector& values)
    {
        return Eigen::Map<const Eigen::VectorXd>(
            values.data(), static_cast<Eigen::Index>(values.size()));
    }

    // A wrench at the tip, then points at the tip and at a middle body, in the frames' axes and in
    // world axes.
    void test_random_chain()
    {
        std::mt19937_64 generator(0x7c3a91e5ULL);
        pinocchio_chain::RandomChain chain = pinocchio_chain::make_random_chain(generator);
        const articulus::SE3<double> placement { articulus::SO3<double>::exp({ -0.3, 0.2, 0.5 }),
            { 0.1, 0.25, -0.15 } };
        const int middle = chain.model.add_frame("middle", 4, placement);
        const pinocchio::FrameIndex pin_middle
            = chain.pin_model.addFrame(pinocchio::Frame("middle", chain.pin_joints[3],
                pinocchio::SE3(pinocchio_chain::to_eigen(placement.rotation.matrix()),
                    pinocchio_chain::to_eigen(placement.translation)),
                pinocchio::OP_FRAME));
        const std::vector<std::vector<Pair>> sets {
            { { { chain.tip_frame, ContactKind::Wrench, ReferenceFrame::Local },
                chain.pin_tip_frame } },
            { { { chain.tip_frame, ContactKind::Point, ReferenceFrame::Local },
                  chain.pin_tip_frame },
                { { middle, ContactKind::Point, ReferenceFrame::LocalWorldAligned }, pin_middle } },
        };
        const std::size_t nv = static_cast<std::size_t>(chain.model.nv());
        Vector q(static_cast<std::size_t>(chain.model.nq())), v(nv), tau(nv);
        for (int iteration = 0; iteration < 6; ++iteration) {
            pinocchio_chain::fill_random_state(chain, iteration, generator, q, v, tau);
            for (std::size_t s = 0; s < sets.size(); ++s) {
                const Case c { chain.model, chain.pin_model, sets[s], q, v, tau, to_eigen(q),
                    to_eigen(v), to_eigen(tau) };
                const std::string label = "random chain, set " + std::to_string(s) + ", state "
                    + std::to_string(iteration);
                compare(c, 0.0, 0.0, 1e-8, label);
                compare(c, 6.0, 2.0, 1e-8, label + ", Baumgarte");
            }
        }
    }

    // Go2's four feet as point contacts, in world axes and in the feet's axes.
    void test_go2_feet()
    {
        pinocchio_go2::Models models = pinocchio_go2::load_models();
        std::vector<Pair> world, local;
        for (const char* foot : { "FL_foot", "FR_foot", "RL_foot", "RR_foot" }) {
            const int frame = models.model.add_frame(
                std::string(foot) + "_contact", models.model.body_index(foot));
            const pinocchio::FrameIndex pin_frame = models.pin_model.getFrameId(foot);
            world.push_back(
                { { frame, ContactKind::Point, ReferenceFrame::LocalWorldAligned }, pin_frame });
            local.push_back({ { frame, ContactKind::Point, ReferenceFrame::Local }, pin_frame });
        }
        const std::vector<pinocchio_go2::State> states = pinocchio_go2::make_states(models);
        // From the third state: the first ones have straight legs, where the forces are not unique.
        for (std::size_t index = 3; index < states.size(); index += 16) {
            const pinocchio_go2::State& state = states[index];
            for (const auto* pairs : { &world, &local }) {
                // The accelerations of the state serve as torques.
                const Case c { models.model, models.pin_model, *pairs, state.q, state.v, state.a,
                    pinocchio_go2::map(state.pin_q), pinocchio_go2::map(state.pin_v),
                    pinocchio_go2::map(state.pin_a) };
                const std::string label = std::string("Go2, ")
                    + (pairs == &world ? "world axes" : "local axes") + ", state "
                    + std::to_string(index);
                compare(c, 0.0, 0.0, 1e-7, label);
                compare(c, 6.0, 2.0, 1e-7, label + ", Baumgarte");
            }
        }
    }

    TestCases cases()
    {
        return {
            { "random_chain", [] { test_random_chain(); } },
            { "go2_feet", [] { test_go2_feet(); } },
        };
    }

} // namespace articulus_test::pinocchio_constrained
