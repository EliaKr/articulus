// Shared helpers of the C++ examples: command line, robot loading, the optional browser viewer, and
// a small pass/fail report. The examples themselves only use the public Articulus API.
#pragma once

#include "urdf_assets.hpp"

#include <articulus/articulus.hpp>

#if defined(ARTICULUS_EXAMPLE_HAS_VIEWER)
#include <articulus/viz/geometry.hpp>
#include <articulus/viz/viewer.hpp>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace articulus::examples
{

    using Vec = std::vector<double>;

    // ---- command line
    // ------------------------------------------------------------------------------
    // `--name value` options and `--flag` switches. Every example lists what it reads; finish()
    // rejects anything else, so a typo is an error rather than a silently ignored option.
    class Args
    {
    public:
        Args(int argc, char** argv, std::string usage) : usage_(std::move(usage))
        {
            for (int i = 1; i < argc; ++i) {
                const std::string token = argv[i];
                if (token == "--help" || token == "-h") {
                    std::cout << usage_
                              << "\nCommon options: --robot NAME (see the usage line for the "
                                 "supported ones), --seconds S,\n"
                                 "  --viewer (watch it in a browser, in real time; --collision "
                                 "shows the collision geometry), --port N, --wait S\n"
                                 "  (seconds to wait for a browser tab to connect).\n";
                    std::exit(EXIT_SUCCESS);
                }
                if (token.rfind("--", 0) != 0) {
                    throw std::invalid_argument("unexpected argument: " + token);
                }
                const std::string name = token.substr(2);
                if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) {
                    values_[name] = argv[++i];
                } else {
                    values_[name] = "true";
                }
            }
        }

        // The --robot option: the first of `allowed` is the default, anything else is rejected
        // (each example is written for specific robots: joint names, the payload link, ...).
        std::string robot(const std::vector<std::string>& allowed)
        {
            const std::string name = text("robot", allowed.front());
            if (std::find(allowed.begin(), allowed.end(), name) == allowed.end()) {
                std::string list;
                for (const std::string& option : allowed) {
                    list += (list.empty() ? "" : ", ") + option;
                }
                throw std::invalid_argument(
                    "--robot " + name + " is not supported by this example (use: " + list + ")");
            }
            return name;
        }

        bool flag(const std::string& name) { return take(name) == "true"; }

        double number(const std::string& name, double fallback)
        {
            const std::string value = take(name);
            return value.empty() ? fallback : std::stod(value);
        }

        int integer(const std::string& name, int fallback)
        {
            const std::string value = take(name);
            return value.empty() ? fallback : std::stoi(value);
        }

        std::string text(const std::string& name, const std::string& fallback)
        {
            const std::string value = take(name);
            return value.empty() ? fallback : value;
        }

        void finish() const
        {
            if (!values_.empty()) {
                throw std::invalid_argument(
                    "unknown option --" + values_.begin()->first + "\n" + usage_);
            }
        }

    private:
        std::string take(const std::string& name)
        {
            const auto found = values_.find(name);
            if (found == values_.end()) {
                return { };
            }
            const std::string value = found->second;
            values_.erase(found);
            return value;
        }

        std::string usage_;
        std::map<std::string, std::string> values_;
    };

    // ---- robots
    // ---------------------------------------------------------------------------------------
    struct Robot
    {
        std::string name;
        std::string urdf_path;
        Model<double> model;
    };

    // Fixed links are merged (they stay available as frames); mimic joints are enforced.
    inline Robot load_robot(const std::string& name, bool free_floating_base)
    {
        const UrdfAsset& asset = find_urdf_asset(name);
        Robot robot;
        robot.name = name;
        robot.urdf_path = urdf_asset_path(asset);
        urdf::UrdfOptions options;
        options.constrain_mimic_joints = true;
        options.free_floating_base = free_floating_base;
        robot.model = urdf::load_file(robot.urdf_path, options);
        return robot;
    }

    // A frame worth looking at on each bundled robot: the end effector, a foot, or a head.
    inline std::string default_frame(const std::string& robot)
    {
        if (robot == "panda") {
            return "panda_ee";
        }
        if (robot == "g1") {
            return "head_link";
        }
        return robot == "talos" ? "left_sole_link" : "FL_foot";
    }

    inline int coordinate_of(const Model<double>& model, const std::string& body)
    {
        return model.q_index()[static_cast<std::size_t>(model.body_index(body))];
    }

    inline int velocity_index_of(const Model<double>& model, const std::string& body)
    {
        return model.v_index()[static_cast<std::size_t>(model.body_index(body))];
    }

    inline double norm(const Vec& x)
    {
        double sum = 0;
        for (const double value : x) {
            sum += value * value;
        }
        return std::sqrt(sum);
    }

    // ---- the optional viewer
    // --------------------------------------------------------------------------- With --viewer the
    // examples serve the robot to a browser and run in real time; without it they run as fast as
    // possible and only print. show() is cheap to call every simulation step.
    class Display
    {
    public:
        Display(const Robot& robot, Args& args)
        {
            enabled_ = args.flag("viewer");
            collision_ = args.flag("collision");
            port_ = args.integer("port", 8765);
            wait_ = args.number("wait", 20.0);
            if (!enabled_) {
                return;
            }
#if defined(ARTICULUS_EXAMPLE_HAS_VIEWER)
            viz::ViewerOptions options;
            options.port = port_;
            viewer_ = std::make_unique<viz::Viewer>(robot.model,
                collision_ ? viz::load_urdf_collision_geometry(robot.urdf_path, robot.model)
                           : viz::load_urdf_visual_geometry(robot.urdf_path, robot.model),
                options);
            std::cout << "Viewer: open " << viewer_->url() << " in a browser (waiting up to "
                      << wait_ << " s for a tab to connect)\n";
            const auto deadline = std::chrono::steady_clock::now()
                + std::chrono::milliseconds(static_cast<long>(wait_ * 1000));
            while (
                viewer_->connected_clients() == 0 && std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            if (viewer_->connected_clients() > 0) { // stall until the page has loaded every mesh
                std::cout << "Viewer: tab connected, waiting for its meshes to load...\n";
                if (!viewer_->wait_until_loaded(60.0)) {
                    std::cout << "Viewer: the page did not finish loading; continuing\n";
                }
            }
            start_ = std::chrono::steady_clock::now();
#else
            (void)robot;
            throw std::runtime_error(
                "this build has no viewer (configure with -DARTICULUS_BUILD_VIEWER=ON)");
#endif
        }

        bool enabled() const { return enabled_; }

        // Shows configuration q at simulation time t (at most 60 frames per second) and sleeps so
        // that the simulation runs in real time. `slowdown` > 1 plays it slower than real time.
        void show(double t, const double* q, double slowdown = 1.0)
        {
#if defined(ARTICULUS_EXAMPLE_HAS_VIEWER)
            if (!viewer_ || t - last_shown_ < 1.0 / 60.0) {
                return;
            }
            last_shown_ = t;
            viewer_->update(q);
            std::this_thread::sleep_until(start_
                + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                    std::chrono::duration<double>(t * slowdown)));
#else
            (void)t;
            (void)q;
            (void)slowdown;
#endif
        }

        // Restarts the real-time clock (call before a new phase that starts at simulation time 0).
        void restart()
        {
#if defined(ARTICULUS_EXAMPLE_HAS_VIEWER)
            start_ = std::chrono::steady_clock::now();
            last_shown_ = -1.0;
#endif
        }

    private:
        bool enabled_ { false };
        bool collision_ {
            false
        }; // --collision: show the collision geometry instead of the visual meshes
        int port_ { 8765 };
        double wait_ { 20.0 };
#if defined(ARTICULUS_EXAMPLE_HAS_VIEWER)
        double last_shown_ { -1.0 };
        std::unique_ptr<viz::Viewer> viewer_;
        std::chrono::steady_clock::time_point start_;
#endif
    };

    // ---- self-checks
    // ----------------------------------------------------------------------------------- The
    // examples verify their own results (a non-zero exit status means one failed), so they double
    // as integration tests.
    class Report
    {
    public:
        void check(bool ok, const std::string& what)
        {
            std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what.c_str());
            failures_ += ok ? 0 : 1;
        }

        // check(|value| <= tolerance) with the numbers printed.
        void small(double value, double tolerance, const std::string& what)
        {
            char text[160];
            std::snprintf(text, sizeof text, "%s: %.3g (<= %.3g)", what.c_str(), value, tolerance);
            check(std::isfinite(value) && std::abs(value) <= tolerance, text);
        }

        int finish() const
        {
            std::printf("%s\n", failures_ == 0 ? "all checks passed" : "SOME CHECKS FAILED");
            return failures_ == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
        }

    private:
        int failures_ { 0 };
    };

    // ---- small dense linear algebra (the library has none of its own)
    // ----------------------------------- Solves the symmetric positive definite system A x = b (A
    // is n x n, row-major) by Cholesky; A is overwritten. Used for the damped least-squares step of
    // the inverse kinematics.
    inline Vec solve_spd(std::vector<double> A, Vec b)
    {
        const std::size_t n = b.size();
        for (std::size_t j = 0; j < n; ++j) {
            for (std::size_t k = 0; k < j; ++k) {
                A[j * n + j] -= A[j * n + k] * A[j * n + k];
            }
            if (A[j * n + j] <= 0) {
                throw std::runtime_error("matrix is not positive definite");
            }
            A[j * n + j] = std::sqrt(A[j * n + j]);
            for (std::size_t i = j + 1; i < n; ++i) {
                for (std::size_t k = 0; k < j; ++k) {
                    A[i * n + j] -= A[i * n + k] * A[j * n + k];
                }
                A[i * n + j] /= A[j * n + j];
            }
        }
        for (std::size_t i = 0; i < n; ++i) { // L y = b
            for (std::size_t k = 0; k < i; ++k) {
                b[i] -= A[i * n + k] * b[k];
            }
            b[i] /= A[i * n + i];
        }
        for (std::size_t i = n; i-- > 0;) { // L^T x = y
            for (std::size_t k = i + 1; k < n; ++k) {
                b[i] -= A[k * n + i] * b[k];
            }
            b[i] /= A[i * n + i];
        }
        return b;
    }

    // Non-throwing Cholesky solver for symmetric positive definite A x = b (A is n x n, row-major).
    // Returns false if A fails the positive-definiteness check.
    inline bool try_solve_spd(const std::vector<double>& A, const Vec& b, int n, Vec& x)
    {
        std::vector<double> L(static_cast<std::size_t>(n) * n, 0.0);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j <= i; ++j) {
                double sum = A[static_cast<std::size_t>(i) * n + j];
                for (int p = 0; p < j; ++p) {
                    sum -= L[static_cast<std::size_t>(i) * n + p]
                        * L[static_cast<std::size_t>(j) * n + p];
                }
                if (i == j) {
                    if (sum <= 1e-18 || !std::isfinite(sum)) {
                        return false;
                    }
                    L[static_cast<std::size_t>(i) * n + j] = std::sqrt(sum);
                } else {
                    L[static_cast<std::size_t>(i) * n + j]
                        = sum / L[static_cast<std::size_t>(j) * n + j];
                }
            }
        }
        Vec y(static_cast<std::size_t>(n), 0.0);
        for (int i = 0; i < n; ++i) {
            double sum = b[i];
            for (int p = 0; p < i; ++p) {
                sum -= L[static_cast<std::size_t>(i) * n + p] * y[p];
            }
            y[i] = sum / L[static_cast<std::size_t>(i) * n + i];
        }
        x.assign(static_cast<std::size_t>(n), 0.0);
        for (int i = n - 1; i >= 0; --i) {
            double sum = y[i];
            for (int p = i + 1; p < n; ++p) {
                sum -= L[static_cast<std::size_t>(p) * n + i] * x[p];
            }
            x[i] = sum / L[static_cast<std::size_t>(i) * n + i];
        }
        return true;
    }

    // One semi-implicit Euler step of the forward dynamics: a = ABA(q, v, tau), v += dt a, q += dt
    // v. `external` (one wrench per body, or nullptr) is applied on top of tau.
    inline void step_dynamics(const Model<double>& model, Workspace<double>& workspace, Vec& q,
        Vec& v, const Vec& tau, double dt, const SpatialForce<double>* external = nullptr)
    {
        Vec a(v.size());
        aba(model, workspace, q.data(), v.data(), tau.data(), external, a.data());
        for (std::size_t i = 0; i < v.size(); ++i) {
            v[i] += dt * a[i];
        }
        integrate(model, q.data(), v.data(), dt, q.data());
    }

} // namespace articulus::examples
