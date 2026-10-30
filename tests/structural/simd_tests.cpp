// Structural checks for the CPU SIMD batch objects. Like the core structural
// tests, this target does not force ARTICULUS_ENABLE_RUNTIME_VALIDATION on.
#include <articulus/simd.hpp>

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::structural_simd
{
    articulus::Model<double> make_model(int joints = 2)
    {
        articulus::Model<double> model;
        model.add_root();
        int parent = 0;
        for (int i = 0; i < joints; ++i) {
            parent = model.add_body("link" + std::to_string(i), parent,
                articulus::JointModel<double>::revolute({ 0, 0, 1 }),
                articulus::SE3<double>::identity(),
                articulus::SpatialInertia<double>::from_com(1.0, { 0.1, 0, 0 },
                    articulus::Mat3<double>(0.01, 0, 0, 0, 0.02, 0, 0, 0, 0.03)));
        }
        return model;
    }

    void test_sizes()
    {
        const auto model = make_model();
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::simd::Workspace<double> workspace(model, -1); },
            "SIMD workspace with a negative batch size");
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::simd::Workspace<double> workspace(model, 4, -1); },
            "SIMD workspace with a negative thread count");
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::simd::Batch<double> batch(model, -1); },
            "SIMD batch with a negative batch size");
        expect_throws_as<std::invalid_argument>(
            [&] {
                std::vector<double> q(1), v(1), a(1), tau(1);
                articulus::simd::BatchView<double> view(
                    model, -1, q.data(), v.data(), a.data(), tau.data());
            },
            "SIMD batch view with a negative batch size");
    }

    void test_null_storage()
    {
        const auto model = make_model();
        const int batch = 4;
        std::vector<double> q(static_cast<std::size_t>(model.nq()) * batch);
        std::vector<double> v(static_cast<std::size_t>(model.nv()) * batch);
        std::vector<double> a(v.size());
        std::vector<double> tau(v.size());
        // A well-formed view is accepted...
        articulus::simd::BatchView<double> good(
            model, batch, q.data(), v.data(), a.data(), tau.data());
        // ...and every required buffer is checked.
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::BatchView<double> view(
                    model, batch, nullptr, v.data(), a.data(), tau.data());
            },
            "null q accepted");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::BatchView<double> view(
                    model, batch, q.data(), nullptr, a.data(), tau.data());
            },
            "null v accepted");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::BatchView<double> view(
                    model, batch, q.data(), v.data(), nullptr, tau.data());
            },
            "null a accepted");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::BatchView<double> view(
                    model, batch, q.data(), v.data(), a.data(), nullptr);
            },
            "null tau accepted");
    }

    void test_mismatched_workspace_and_state()
    {
        const auto model = make_model();
        const auto other_model = make_model(3);
        const int batch = 4;
        articulus::simd::Workspace<double> workspace(model, batch);
        std::vector<double> q(static_cast<std::size_t>(model.nq()) * 8);
        std::vector<double> v(static_cast<std::size_t>(model.nv()) * 8);
        std::vector<double> a(v.size());
        std::vector<double> tau(v.size());

        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::BatchView<double> view(
                    model, workspace, 8, q.data(), v.data(), a.data(), tau.data());
            },
            "workspace built for a different batch size accepted");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::BatchView<double> view(
                    other_model, workspace, batch, q.data(), v.data(), a.data(), tau.data());
            },
            "workspace built for a different model accepted");

        articulus::BatchState<double> wrong_size(model, 8);
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::simd::BatchView<double> view(model, workspace, wrong_size); },
            "state with a different batch size accepted");
        articulus::BatchState<double> wrong_model(other_model, batch);
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::simd::BatchView<double> view(model, workspace, wrong_model); },
            "state built for a different model accepted");
    }

    TestCases cases()
    {
        return {
            { "sizes", [] { test_sizes(); } },
            { "null_storage", [] { test_null_storage(); } },
            { "mismatched_workspace_and_state", [] { test_mismatched_workspace_and_state(); } },
        };
    }

} // namespace articulus_test::structural_simd

int main(int argc, char** argv)
{
    std::cout << "runtime validation macro: " << ARTICULUS_ENABLE_RUNTIME_VALIDATION << '\n';
    return articulus_test::run_tests("articulus structural tests (SIMD)",
        { { "simd", &articulus_test::structural_simd::cases } }, argc, argv);
}
