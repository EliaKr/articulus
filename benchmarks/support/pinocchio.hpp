#pragma once

// Pinocchio counterparts of the benchmark models and inputs.

#include "models.hpp"
#include "report.hpp"

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <algorithm>
#include <pinocchio/algorithm/aba.hpp>
#include <pinocchio/algorithm/crba.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/multibody.hpp>
#include <pinocchio/parsers/urdf.hpp>
#endif

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
namespace articulus::benchmarks
{

    // Same checksum as checksum_entries() for a Pinocchio result. Pinocchio's M and Minv are
    // only valid in the upper triangle, so symmetric_checksum mirrors it first.
    inline double checksum_matrix(const Eigen::MatrixXd& matrix)
    {
        double sum = 0.0;
        for (Eigen::Index column = 0; column < matrix.cols(); ++column) {
            for (Eigen::Index row = 0; row < matrix.rows(); ++row) {
                const double x = matrix(row, column);
                sum += x + x * x;
            }
        }
        return sum;
    }

    inline double symmetric_checksum(const Eigen::MatrixXd& upper)
    {
        Eigen::MatrixXd full = upper;
        full.triangularView<Eigen::StrictlyLower>() = upper.transpose();
        return checksum_matrix(full);
    }

    // Checksum of an n x n symmetric matrix stored as packed upper triangle (as written by
    // copy_out_upper), matching symmetric_checksum() and checksum_entries().
    template <class Matrix>
    inline double packed_symmetric_checksum(const double* upper, std::size_t n)
    {
        double sum = 0.0;
        if constexpr (Matrix::IsRowMajor) {
            for (std::size_t row = 0; row < n; ++row) {
                for (std::size_t col = row; col < n; ++col) {
                    const double x = *upper++;
                    const double term = x + x * x;
                    sum += (row == col) ? term : 2.0 * term;
                }
            }
        } else {
            for (std::size_t col = 0; col < n; ++col) {
                for (std::size_t row = 0; row <= col; ++row) {
                    const double x = *upper++;
                    const double term = x + x * x;
                    sum += (row == col) ? term : 2.0 * term;
                }
            }
        }
        return sum;
    }

    inline pinocchio::Model make_pinocchio_arm_model()
    {
        pinocchio::Model model;
        model.gravity.linear() = Eigen::Vector3d(0.0, 0.0, -9.81);
        pinocchio::JointIndex parent = 0;
        for (int body = 0; body < 7; ++body) {
            const Eigen::Vector3d translation(0.3, 0.0, 0.0);
            const pinocchio::SE3 placement(Eigen::Matrix3d::Identity(), translation);
            if (body % 2 == 0) {
                parent = model.addJoint(
                    parent, pinocchio::JointModelRZ(), placement, "link" + std::to_string(body));
            } else {
                parent = model.addJoint(
                    parent, pinocchio::JointModelRY(), placement, "link" + std::to_string(body));
            }
            model.appendBodyToJoint(parent,
                pinocchio::Inertia(
                    1.0, Eigen::Vector3d(0.15, 0.0, 0.0), Eigen::Matrix3d::Identity() * 0.01),
                pinocchio::SE3::Identity());
        }
        return model;
    }

    inline pinocchio::Model make_pinocchio_urdf_model(
        const std::string& path, bool free_floating_base = false, bool mimic = false)
    {
        pinocchio::Model model;
        if (free_floating_base) {
            pinocchio::urdf::buildModel(
                path, pinocchio::JointModelFreeFlyer(), model, false, mimic);
        } else {
            pinocchio::urdf::buildModel(path, model, false, mimic);
        }
        model.gravity.linear() = Eigen::Vector3d(0.0, 0.0, -9.81);
        return model;
    }

    template <class T>
    void copy_state_to_pinocchio(const Model<T>& model, const pinocchio::Model& pin_model,
        const BatchState<T>& source, Eigen::Ref<Eigen::VectorXd> q, Eigen::Ref<Eigen::VectorXd> v,
        Eigen::Ref<Eigen::VectorXd> a, Eigen::Ref<Eigen::VectorXd> tau, int robot = 0)
    {
        q.setZero();
        v.setZero();
        a.setZero();
        tau.setZero();
        bool has_joint_names = false;
        for (int body = 1; body < model.num_bodies(); ++body) {
            has_joint_names = has_joint_names || !model.joint_info()[body].name.empty();
        }
        if (!has_joint_names) {
            for (int coordinate = 0; coordinate < source.nq; ++coordinate) {
                q[coordinate] = static_cast<double>(source.q_of(robot)[coordinate]);
            }
            for (int coordinate = 0; coordinate < source.nv; ++coordinate) {
                v[coordinate] = static_cast<double>(source.v_of(robot)[coordinate]);
                a[coordinate] = static_cast<double>(source.a_of(robot)[coordinate]);
                tau[coordinate] = static_cast<double>(source.tau_of(robot)[coordinate]);
            }
            return;
        }

        for (int body = 1; body < model.num_bodies(); ++body) {
            const int qi = model.q_index()[body];
            const int vi = model.v_index()[body];
            if (model.joint_info()[body].name.empty()) {
                continue;
            }
            const pinocchio::JointIndex pin_joint
                = pin_model.getJointId(model.joint_info()[body].name);
            if (pin_joint >= static_cast<pinocchio::JointIndex>(pin_model.njoints)) {
                continue;
            }
            if (qi >= 0) {
                const int dimension = model.joint_models()[body].nq();
                if (body == 1 && dimension == 7 && model.joint_models()[body].nv() == 6) {
                    q[pin_model.idx_qs[pin_joint] + 0]
                        = static_cast<double>(source.q_of(robot)[qi + 4]);
                    q[pin_model.idx_qs[pin_joint] + 1]
                        = static_cast<double>(source.q_of(robot)[qi + 5]);
                    q[pin_model.idx_qs[pin_joint] + 2]
                        = static_cast<double>(source.q_of(robot)[qi + 6]);
                    q[pin_model.idx_qs[pin_joint] + 3]
                        = static_cast<double>(source.q_of(robot)[qi + 1]);
                    q[pin_model.idx_qs[pin_joint] + 4]
                        = static_cast<double>(source.q_of(robot)[qi + 2]);
                    q[pin_model.idx_qs[pin_joint] + 5]
                        = static_cast<double>(source.q_of(robot)[qi + 3]);
                    q[pin_model.idx_qs[pin_joint] + 6]
                        = static_cast<double>(source.q_of(robot)[qi + 0]);
                } else {
                    for (int coordinate = 0; coordinate < dimension; ++coordinate) {
                        q[pin_model.idx_qs[pin_joint] + coordinate]
                            = static_cast<double>(source.q_of(robot)[qi + coordinate]);
                    }
                }
            }
            if (vi >= 0) {
                const int dimension = model.joint_models()[body].nv();
                if (body == 1 && dimension == 6) {
                    for (int coordinate = 0; coordinate < 3; ++coordinate) {
                        v[pin_model.idx_vs[pin_joint] + coordinate]
                            = static_cast<double>(source.v_of(robot)[vi + 3 + coordinate]);
                        a[pin_model.idx_vs[pin_joint] + coordinate]
                            = static_cast<double>(source.a_of(robot)[vi + 3 + coordinate]);
                        tau[pin_model.idx_vs[pin_joint] + coordinate]
                            = static_cast<double>(source.tau_of(robot)[vi + 3 + coordinate]);
                        v[pin_model.idx_vs[pin_joint] + 3 + coordinate]
                            = static_cast<double>(source.v_of(robot)[vi + coordinate]);
                        a[pin_model.idx_vs[pin_joint] + 3 + coordinate]
                            = static_cast<double>(source.a_of(robot)[vi + coordinate]);
                        tau[pin_model.idx_vs[pin_joint] + 3 + coordinate]
                            = static_cast<double>(source.tau_of(robot)[vi + coordinate]);
                    }
                } else {
                    for (int coordinate = 0; coordinate < dimension; ++coordinate) {
                        v[pin_model.idx_vs[pin_joint] + coordinate]
                            = static_cast<double>(source.v_of(robot)[vi + coordinate]);
                        a[pin_model.idx_vs[pin_joint] + coordinate]
                            = static_cast<double>(source.a_of(robot)[vi + coordinate]);
                        tau[pin_model.idx_vs[pin_joint] + coordinate]
                            = static_cast<double>(source.tau_of(robot)[vi + coordinate]);
                    }
                }
            }
        }
    }

    inline void check_pinocchio_dimensions(const Model<double>& articulus_model,
        const pinocchio::Model& pinocchio_model, std::string_view label)
    {
        if (pinocchio_model.nq != articulus_model.nq()
            || pinocchio_model.nv != articulus_model.nv()) {
            throw std::runtime_error(
                std::string(label) + ": Pinocchio and Articulus dimensions differ");
        }
    }

    inline int pinocchio_velocity_index(
        const Model<double>& model, const pinocchio::Model& pin_model, int articulus_index)
    {
        for (int body = 1; body < model.num_bodies(); ++body) {
            const int vi = model.v_index()[body];
            const int dimension = model.joint_models()[body].nv();
            if (vi < 0 || articulus_index < vi || articulus_index >= vi + dimension) {
                continue;
            }
            if (model.joint_info()[body].name.empty()) {
                return articulus_index;
            }
            const pinocchio::JointIndex pin_joint
                = pin_model.getJointId(model.joint_info()[body].name);
            const int offset = articulus_index - vi;
            if (body == 1 && dimension == 6) {
                return pin_model.idx_vs[pin_joint] + (offset < 3 ? offset + 3 : offset - 3);
            }
            return pin_model.idx_vs[pin_joint] + offset;
        }
        return articulus_index;
    }

    inline pinocchio::Model make_pinocchio_model(const ModelSpec& spec, bool free_floating_base)
    {
        if (!is_urdf(spec)) {
            return make_pinocchio_arm_model();
        }
#if defined(ARTICULUS_BENCHMARK_HAS_URDF)
        return make_pinocchio_urdf_model(urdf_path(spec), free_floating_base, spec.mimic);
#else
        (void)free_floating_base;
        throw std::runtime_error("URDF benchmarks are unavailable");
#endif
    }

    inline pinocchio::Model make_pinocchio_model(const ModelSpec& spec)
    {
        return make_pinocchio_model(spec, spec.floating);
    }

    // Robot 0's (q, v, a, tau) in Pinocchio's coordinates.
    struct PinocchioInputs
    {
        Eigen::VectorXd q, v, a, tau;
    };

    inline PinocchioInputs pinocchio_inputs(const Model<double>& model,
        const pinocchio::Model& pin_model, const BatchState<double>& state, int robot = 0)
    {
        PinocchioInputs inputs { Eigen::VectorXd(pin_model.nq), Eigen::VectorXd(pin_model.nv),
            Eigen::VectorXd(pin_model.nv), Eigen::VectorXd(pin_model.nv) };
        copy_state_to_pinocchio(
            model, pin_model, state, inputs.q, inputs.v, inputs.a, inputs.tau, robot);
        return inputs;
    }

    // Every robot's inputs of a batch stored in four contiguous column-major matrices, for the
    // Pinocchio-<N>T rows. Each robot's slice is a zero-copy Eigen::Ref over column `robot`.
    struct PinocchioBatchInputs
    {
        Eigen::MatrixXd q, v, a, tau;

        struct View
        {
            Eigen::Ref<const Eigen::VectorXd> q, v, a, tau;
        };

        View operator[](int robot) const
        {
            return { q.col(robot), v.col(robot), a.col(robot), tau.col(robot) };
        }
    };

    inline PinocchioBatchInputs pinocchio_batch_inputs(const Model<double>& model,
        const pinocchio::Model& pin_model, const BatchState<double>& state, int robots)
    {
        PinocchioBatchInputs inputs { Eigen::MatrixXd(pin_model.nq, robots),
            Eigen::MatrixXd(pin_model.nv, robots), Eigen::MatrixXd(pin_model.nv, robots),
            Eigen::MatrixXd(pin_model.nv, robots) };
        for (int robot = 0; robot < robots; ++robot) {
            copy_state_to_pinocchio(model, pin_model, state, inputs.q.col(robot),
                inputs.v.col(robot), inputs.a.col(robot), inputs.tau.col(robot), robot);
        }
        return inputs;
    }

    // An Articulus tangent vector (robot 0 of a robot-major array) in Pinocchio's velocity
    // ordering.
    template <class T>
    Eigen::VectorXd to_pinocchio_tangent(
        const Model<double>& model, const pinocchio::Model& pin_model, const std::vector<T>& values)
    {
        Eigen::VectorXd result(pin_model.nv);
        for (int index = 0; index < model.nv(); ++index) {
            result[pinocchio_velocity_index(model, pin_model, index)]
                = static_cast<double>(values[static_cast<std::size_t>(index)]);
        }
        return result;
    }

    // The Pinocchio counterpart of add_benchmark_targets(): the same body (by joint name)
    // and tool frame, plus an operational frame on the body itself for LOCAL_WORLD_ALIGNED
    // body Jacobians.
    struct PinocchioTargets
    {
        pinocchio::JointIndex body { 0 };
        pinocchio::FrameIndex body_frame { 0 };
        pinocchio::FrameIndex frame { 0 };
    };

    inline PinocchioTargets add_pinocchio_targets(const Model<double>& model,
        pinocchio::Model& pinocchio_model, const KinematicsTargets& targets)
    {
        const std::string& name = model.joint_info()[targets.body].name;
        const pinocchio::JointIndex body = pinocchio_model.getJointId(name);
        if (body == 0 || body >= static_cast<pinocchio::JointIndex>(pinocchio_model.njoints)) {
            throw std::runtime_error("Could not map benchmark body to Pinocchio: " + name);
        }
        const pinocchio::SE3 frame_pose(
            Eigen::AngleAxisd(0.18, Eigen::Vector3d::UnitZ()).toRotationMatrix(),
            Eigen::Vector3d(0.12, -0.04, 0.08));
        const pinocchio::FrameIndex body_frame = pinocchio_model.addFrame(pinocchio::Frame(
            "articulus_benchmark_body", body, pinocchio::SE3::Identity(), pinocchio::OP_FRAME));
        const pinocchio::FrameIndex frame = pinocchio_model.addFrame(
            pinocchio::Frame("articulus_benchmark_tool", body, frame_pose, pinocchio::OP_FRAME));
        return { body, body_frame, frame };
    }

    inline double pinocchio_pose_checksum(const pinocchio::SE3& pose)
    {
        return checksum_matrix(pose.rotation()) + checksum_matrix(pose.translation());
    }

    inline double pinocchio_motion_checksum(const pinocchio::Motion& motion)
    {
        return checksum_matrix(motion.toVector());
    }

    // Times a Pinocchio "compute" row (single robot).
    template <class Compute, class Checksum>
    void pinocchio_row(
        const Options& options, std::string_view algorithm, Compute&& compute, Checksum&& checksum)
    {
        host_row(options, "Pinocchio", 1, "compute", algorithm, compute, checksum);
    }

    // Copies `matrix` (column-major, as Pinocchio stores it) to `out`; returns the end.
    template <class Matrix> double* copy_out(const Matrix& matrix, double* out)
    {
        return std::copy(matrix.data(), matrix.data() + matrix.size(), out);
    }

    // Copies only the upper triangle of a square matrix (n*(n+1)/2 entries) using contiguous
    // slices along the matrix's major storage order (row slices for RowMajor, col slices for
    // ColMajor).
    template <class Matrix> double* copy_out_upper(const Matrix& matrix, double* out)
    {
        const Eigen::Index n = matrix.rows();
        const Eigen::Index stride = matrix.outerStride();
        const double* data = matrix.data();
        if constexpr (Matrix::IsRowMajor) {
            for (Eigen::Index row = 0; row < n; ++row) {
                out = std::copy_n(data + row * stride + row, n - row, out);
            }
        } else {
            for (Eigen::Index col = 0; col < n; ++col) {
                out = std::copy_n(data + col * stride, col + 1, out);
            }
        }
        return out;
    }

    // Whether a family should add Pinocchio rows for this model and precision; notes why not.
    template <class T> bool want_pinocchio_rows(const Options& options)
    {
        if constexpr (!std::is_same_v<T, double>) {
            return false;
        } else {
            if (!report().wants_backend("Pinocchio") && !report().wants_backend("Pinocchio-loop")) {
                return false;
            }
            if (!report().pinocchio_loads_model()) {
                report().note("Pinocchio rows skipped: Pinocchio cannot load this model");
                return false;
            }
            if (options.joint_dynamics) {
                report().note(
                    "Pinocchio rows skipped: its algorithms do not apply damping and friction");
                return false;
            }
            return true;
        }
    }

} // namespace articulus::benchmarks
#endif
