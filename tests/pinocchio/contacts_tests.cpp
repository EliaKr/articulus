#include "../support/pinocchio_go2.hpp"
#include "../support/pinocchio_random_chain.hpp"
#include <articulus/algorithm/contacts.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/articulus.hpp>

#include <pinocchio/algorithm/aba.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/rnea-derivatives.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/multibody.hpp>

#include <random>
#include <string>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::pinocchio_contacts
{
    using articulus::Contact;
    using articulus::ContactKind;
    using articulus::ReferenceFrame;
    using Vector = std::vector<double>;

    // A contact in both models: the Articulus contact and its Pinocchio frame.
    struct Pair
    {
        Contact contact;
        pinocchio::FrameIndex pin_frame;
    };

    pinocchio::ReferenceFrame pin_reference(ReferenceFrame reference)
    {
        switch (reference) {
        case ReferenceFrame::Local:
            return pinocchio::LOCAL;
        case ReferenceFrame::LocalWorldAligned:
            return pinocchio::LOCAL_WORLD_ALIGNED;
        default:
            return pinocchio::WORLD;
        }
    }

    int dimension(const Contact& contact) { return contact.kind == ContactKind::Point ? 3 : 6; }

    // The Pinocchio joint wrenches of the contact forces, built from Pinocchio's frame placements
    // (data must hold them for q).
    std::vector<pinocchio::Force> joint_wrenches(const pinocchio::Model& pin_model,
        const pinocchio::Data& data, const std::vector<Pair>& pairs, const Vector& lambda)
    {
        std::vector<pinocchio::Force> fext(
            static_cast<std::size_t>(pin_model.njoints), pinocchio::Force::Zero());
        int offset = 0;
        for (const Pair& pair : pairs) {
            const auto value
                = [&](int entry) { return lambda[static_cast<std::size_t>(offset + entry)]; };
            Eigen::Vector3d torque = Eigen::Vector3d::Zero();
            Eigen::Vector3d force;
            if (pair.contact.kind == ContactKind::Point) {
                force = { value(0), value(1), value(2) };
            } else {
                torque = { value(0), value(1), value(2) };
                force = { value(3), value(4), value(5) };
            }
            offset += dimension(pair.contact);
            const pinocchio::Frame& frame = pin_model.frames[pair.pin_frame];
            const pinocchio::SE3& oMf = data.oMf[pair.pin_frame];
            const pinocchio::SE3& oMi = data.oMi[frame.parentJoint];
            ReferenceFrame reference = pair.contact.reference;
            if (pair.contact.kind == ContactKind::Point && reference == ReferenceFrame::World) {
                reference = ReferenceFrame::LocalWorldAligned;
            }
            pinocchio::Force joint_force;
            switch (reference) {
            case ReferenceFrame::Local:
                joint_force = frame.placement.act(pinocchio::Force(force, torque));
                break;
            case ReferenceFrame::LocalWorldAligned: {
                const Eigen::Matrix3d Rt = oMf.rotation().transpose();
                joint_force = frame.placement.act(pinocchio::Force(Rt * force, Rt * torque));
                break;
            }
            default:
                joint_force = oMi.actInv(pinocchio::Force(force, torque));
                break;
            }
            fext[frame.parentJoint] += joint_force;
        }
        return fext;
    }

    // Compares every contact quantity with Pinocchio at one state.
    void compare(const articulus::Model<double>& model, const pinocchio::Model& pin_model,
        const std::vector<Pair>& pairs, const Vector& q, const Vector& v, const Vector& a,
        const Eigen::VectorXd& pin_q, const Eigen::VectorXd& pin_v, const Eigen::VectorXd& pin_a,
        const Vector& lambda, double tolerance, const std::string& label)
    {
        std::vector<Contact> contacts;
        for (const Pair& pair : pairs) {
            contacts.push_back(pair.contact);
        }
        const articulus::ContactSet<double> set(model, contacts);
        const articulus::ContactForces<double> forces { &set, lambda.data() };
        const int nv = model.nv();
        const int dim = set.force_dimension();
        articulus::Workspace<double> workspace(model);
        const articulus::SpatialForce<double>* const none = nullptr;
        pinocchio::Data data(pin_model);

        // Jc against the frame Jacobians, torque rows first.
        Vector Jc(static_cast<std::size_t>(dim) * nv);
        articulus::contact_jacobian(model, workspace, set, q.data(), Jc.data());
        pinocchio::computeJointJacobians(pin_model, data, pin_q);
        pinocchio::updateFramePlacements(pin_model, data);
        int offset = 0;
        for (const Pair& pair : pairs) {
            Eigen::Matrix<double, 6, Eigen::Dynamic> J(6, nv);
            J.setZero();
            ReferenceFrame reference = pair.contact.reference;
            if (pair.contact.kind == ContactKind::Point && reference == ReferenceFrame::World) {
                reference = ReferenceFrame::LocalWorldAligned;
            }
            pinocchio::getFrameJacobian(
                pin_model, data, pair.pin_frame, pin_reference(reference), J);
            for (int column = 0; column < nv; ++column) {
                for (int row = 0; row < dimension(pair.contact); ++row) {
                    const int pin_row
                        = pair.contact.kind == ContactKind::Point ? row : (row + 3) % 6;
                    expect_near(Jc[static_cast<std::size_t>(column) * dim + offset + row],
                        J(pin_row, column), tolerance, label + ": contact Jacobian differs");
                }
            }
            offset += dimension(pair.contact);
        }

        // RNEA and ABA against Pinocchio's with the same joint wrenches.
        const auto fext = joint_wrenches(pin_model, data, pairs, lambda);
        Vector tau(static_cast<std::size_t>(nv));
        articulus::rnea(model, workspace, q.data(), v.data(), a.data(), none, forces, tau.data());
        const Eigen::VectorXd pin_tau = pinocchio::rnea(pin_model, data, pin_q, pin_v, pin_a, fext);
        for (int k = 0; k < nv; ++k) {
            expect_near(tau[k], pin_tau[k], tolerance, label + ": RNEA with contacts differs");
        }
        Vector aba_a(static_cast<std::size_t>(nv));
        articulus::aba(
            model, workspace, q.data(), v.data(), tau.data(), none, forces, aba_a.data());
        const Eigen::VectorXd pin_aba
            = pinocchio::aba(pin_model, data, pin_q, pin_v, pin_tau, fext);
        for (int k = 0; k < nv; ++k) {
            expect_near(
                aba_a[k], pin_aba[k], 10 * tolerance, label + ": ABA with contacts differs");
        }

        // The contact accelerations: classical for points and LocalWorldAligned wrenches,
        // spatial for Local and World wrenches.
        Vector r(static_cast<std::size_t>(dim));
        articulus::contact_acceleration(
            model, workspace, set, q.data(), v.data(), a.data(), r.data());
        pinocchio::forwardKinematics(pin_model, data, pin_q, pin_v, pin_a);
        pinocchio::updateFramePlacements(pin_model, data);
        offset = 0;
        for (const Pair& pair : pairs) {
            ReferenceFrame reference = pair.contact.reference;
            if (pair.contact.kind == ContactKind::Point && reference == ReferenceFrame::World) {
                reference = ReferenceFrame::LocalWorldAligned;
            }
            const bool classical = pair.contact.kind == ContactKind::Point
                || reference == ReferenceFrame::LocalWorldAligned;
            const pinocchio::Motion expected = classical
                ? pinocchio::getFrameClassicalAcceleration(
                      pin_model, data, pair.pin_frame, pin_reference(reference))
                : pinocchio::getFrameAcceleration(
                      pin_model, data, pair.pin_frame, pin_reference(reference));
            for (int row = 0; row < 3; ++row) {
                if (pair.contact.kind == ContactKind::Point) {
                    expect_near(r[static_cast<std::size_t>(offset + row)], expected.linear()[row],
                        tolerance, label + ": point contact acceleration differs");
                } else {
                    expect_near(r[static_cast<std::size_t>(offset + row)], expected.angular()[row],
                        tolerance, label + ": wrench contact acceleration differs (angular)");
                    expect_near(r[static_cast<std::size_t>(offset + 3 + row)],
                        expected.linear()[row], tolerance,
                        label + ": wrench contact acceleration differs (linear)");
                }
            }
            offset += dimension(pair.contact);
        }
    }

    // Pinocchio holds its joint wrenches fixed in the joints, as a Local contact is.
    void compare_local_derivatives(const articulus::Model<double>& model,
        const pinocchio::Model& pin_model, const std::vector<Pair>& pairs, const Vector& q,
        const Vector& v, const Vector& a, const Eigen::VectorXd& pin_q,
        const Eigen::VectorXd& pin_v, const Eigen::VectorXd& pin_a, const Vector& lambda,
        double tolerance, const std::string& label)
    {
        std::vector<Contact> contacts;
        for (const Pair& pair : pairs) {
            expect(pair.contact.reference == ReferenceFrame::Local, "local contacts only");
            contacts.push_back(pair.contact);
        }
        const articulus::ContactSet<double> set(model, contacts);
        const int nv = model.nv();
        articulus::Workspace<double> workspace(model);
        articulus::DerivativeWorkspace<double> derivatives(model);
        const articulus::SpatialForce<double>* const none = nullptr;
        Vector Dq(static_cast<std::size_t>(nv) * nv), Dv(static_cast<std::size_t>(nv) * nv);
        articulus::rnea_derivatives(model, workspace, derivatives, q.data(), v.data(), a.data(),
            none, articulus::ContactForces<double> { &set, lambda.data() }, Dq.data(), Dv.data());

        pinocchio::Data data(pin_model);
        pinocchio::framesForwardKinematics(pin_model, data, pin_q);
        const auto fext = joint_wrenches(pin_model, data, pairs, lambda);
        pinocchio::computeRNEADerivatives(pin_model, data, pin_q, pin_v, pin_a, fext);
        for (int row = 0; row < nv; ++row) {
            for (int column = 0; column < nv; ++column) {
                const std::size_t index = static_cast<std::size_t>(row) * nv + column;
                expect_near(Dq[index], data.dtau_dq(row, column), tolerance,
                    label + ": dtau/dq with contacts differs");
                expect_near(Dv[index], data.dtau_dv(row, column), tolerance,
                    label + ": dtau/dv with contacts differs");
            }
        }
    }

    Vector random_forces(std::mt19937_64& generator, int dimension)
    {
        std::uniform_real_distribution<double> distribution(-3.0, 3.0);
        Vector lambda(static_cast<std::size_t>(dimension));
        for (double& value : lambda) {
            value = distribution(generator);
        }
        return lambda;
    }

    Eigen::VectorXd to_eigen(const Vector& values)
    {
        return Eigen::Map<const Eigen::VectorXd>(
            values.data(), static_cast<Eigen::Index>(values.size()));
    }

    // Every kind and coordinates on the random chain, at the tip and on a middle body.
    void test_random_chain_contacts()
    {
        std::mt19937_64 generator(0x51c0a7e3ULL);
        pinocchio_chain::RandomChain chain = pinocchio_chain::make_random_chain(generator);
        const articulus::SE3<double> placement { articulus::SO3<double>::exp({ -0.3, 0.2, 0.5 }),
            { 0.1, 0.25, -0.15 } };
        const int middle = chain.model.add_frame("middle", 4, placement);
        const pinocchio::FrameIndex pin_middle
            = chain.pin_model.addFrame(pinocchio::Frame("middle", chain.pin_joints[3],
                pinocchio::SE3(pinocchio_chain::to_eigen(placement.rotation.matrix()),
                    pinocchio_chain::to_eigen(placement.translation)),
                pinocchio::OP_FRAME));

        std::vector<Pair> all;
        std::vector<Pair> local;
        for (const ContactKind kind : { ContactKind::Point, ContactKind::Wrench }) {
            for (const ReferenceFrame reference : { ReferenceFrame::Local,
                     ReferenceFrame::LocalWorldAligned, ReferenceFrame::World }) {
                all.push_back({ { chain.tip_frame, kind, reference }, chain.pin_tip_frame });
                all.push_back({ { middle, kind, reference }, pin_middle });
            }
            local.push_back(
                { { chain.tip_frame, kind, ReferenceFrame::Local }, chain.pin_tip_frame });
            local.push_back({ { middle, kind, ReferenceFrame::Local }, pin_middle });
        }
        int all_dimension = 0, local_dimension = 0;
        for (const Pair& pair : all) {
            all_dimension += dimension(pair.contact);
        }
        for (const Pair& pair : local) {
            local_dimension += dimension(pair.contact);
        }

        const int nv = chain.model.nv();
        Vector q(static_cast<std::size_t>(chain.model.nq())), v(static_cast<std::size_t>(nv)),
            a(static_cast<std::size_t>(nv));
        for (int iteration = 0; iteration < 16; ++iteration) {
            pinocchio_chain::fill_random_state(chain, iteration, generator, q, v, a);
            const std::string label = "random chain, state " + std::to_string(iteration);
            compare(chain.model, chain.pin_model, all, q, v, a, to_eigen(q), to_eigen(v),
                to_eigen(a), random_forces(generator, all_dimension), 3e-9, label);
            compare_local_derivatives(chain.model, chain.pin_model, local, q, v, a, to_eigen(q),
                to_eigen(v), to_eigen(a), random_forces(generator, local_dimension), 3e-8, label);
        }
    }

    // The four feet as point contacts in world axes, and as Local ones for the derivatives.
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
        std::mt19937_64 generator(0x2f91d4b7ULL);
        const std::vector<pinocchio_go2::State> states = pinocchio_go2::make_states(models);
        for (std::size_t index = 0; index < states.size(); index += 8) {
            const pinocchio_go2::State& state = states[index];
            const std::string label = "Go2, state " + std::to_string(index);
            compare(models.model, models.pin_model, world, state.q, state.v, state.a,
                pinocchio_go2::map(state.pin_q), pinocchio_go2::map(state.pin_v),
                pinocchio_go2::map(state.pin_a), random_forces(generator, 12), 5e-9, label);
            compare_local_derivatives(models.model, models.pin_model, local, state.q, state.v,
                state.a, pinocchio_go2::map(state.pin_q), pinocchio_go2::map(state.pin_v),
                pinocchio_go2::map(state.pin_a), random_forces(generator, 12), 5e-8, label);
        }
    }

    TestCases cases()
    {
        return {
            { "random_chain_contacts", [] { test_random_chain_contacts(); } },
            { "go2_feet", [] { test_go2_feet(); } },
        };
    }

} // namespace articulus_test::pinocchio_contacts
