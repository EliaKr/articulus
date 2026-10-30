#include "../support/go2_fixture.hpp"
#include "../support/pinocchio_center_of_mass.hpp"
#include "../support/pinocchio_random_chain.hpp"
#include <articulus/articulus.hpp>

#include <pinocchio/parsers/urdf.hpp>

#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::pinocchio_center_of_mass
{

    void test_random_scalar_chain()
    {
        std::mt19937_64 generator(0x51a3c7ULL);
        const pinocchio_chain::RandomChain chain = pinocchio_chain::make_random_chain(generator);
        const int nv = chain.model.nv();
        pinocchio_com::Comparison comparison { chain.model, chain.pin_model, { }, { }, { }, { },
            1e-9 };

        std::vector<double> q(static_cast<std::size_t>(chain.model.nq()));
        std::vector<double> v(static_cast<std::size_t>(nv)), a(static_cast<std::size_t>(nv));
        for (int iteration = 0; iteration < 32; ++iteration) {
            pinocchio_chain::fill_random_state(chain, iteration, generator, q, v, a);
            Eigen::VectorXd pin_q(chain.model.nq()), pin_v(nv), pin_a(nv);
            for (int i = 0; i < chain.model.nq(); ++i) {
                pin_q[i] = q[static_cast<std::size_t>(i)];
            }
            for (int i = 0; i < nv; ++i) {
                pin_v[i] = v[static_cast<std::size_t>(i)];
                pin_a[i] = a[static_cast<std::size_t>(i)];
            }
            pinocchio_com::compare_center_of_mass(comparison, q, v, a, pin_q, pin_v, pin_a,
                "random chain " + std::to_string(iteration));
        }
    }

    void test_go2()
    {
        // Fixed joints are merged: mass welded to the fixed universe is not part of the moving
        // robot in Pinocchio (nor in `total_mass`), and merging puts it on the universe.
        const std::string path = go2_urdf_path();
        std::ifstream stream(path);
        std::ostringstream contents;
        contents << stream.rdbuf();

        articulus::urdf::UrdfOptions options;
        options.merge_fixed_joints = true;
        options.add_visual_frames = false;
        options.add_collision_frames = false;
        const articulus::Model<double> model = articulus::urdf::load_file(path, options);
        pinocchio::Model pin_model;
        pinocchio::urdf::buildModelFromXML(contents.str(), pin_model);
        expect(model.nv() == pin_model.nv, "Go2 dimensions differ");

        pinocchio_com::Comparison comparison { model, pin_model, { }, { }, { }, { }, 1e-9 };

        std::mt19937_64 generator(0x9e3779b9ULL);
        std::uniform_real_distribution<double> u(-2.0, 2.0);
        const int nv = model.nv();
        std::vector<double> q(static_cast<std::size_t>(model.nq()));
        std::vector<double> v(static_cast<std::size_t>(nv)), a(static_cast<std::size_t>(nv));
        for (int iteration = 0; iteration < 8; ++iteration) {
            articulus::random_configuration(model, generator, q.data(), 0.75);
            Eigen::VectorXd pin_q(model.nq()), pin_v(nv), pin_a(nv);
            for (int i = 0; i < model.nq(); ++i) {
                pin_q[i] = q[static_cast<std::size_t>(i)];
            }
            for (int i = 0; i < nv; ++i) {
                v[static_cast<std::size_t>(i)] = u(generator);
                a[static_cast<std::size_t>(i)] = u(generator);
                pin_v[i] = v[static_cast<std::size_t>(i)];
                pin_a[i] = a[static_cast<std::size_t>(i)];
            }
            pinocchio_com::compare_center_of_mass(
                comparison, q, v, a, pin_q, pin_v, pin_a, "Go2 " + std::to_string(iteration));
        }
    }

    TestCases cases()
    {
        return {
            { "random_scalar_chain", [] { test_random_scalar_chain(); } },
            { "go2", [] { test_go2(); } },
        };
    }

} // namespace articulus_test::pinocchio_center_of_mass
