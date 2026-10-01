#pragma once

// A small, dependency-free (no Eigen, no Pinocchio) static contact-wrench
// solver used by the floating-base simulation scenario. cuda_benchmark.cu
// intentionally links neither Eigen nor Pinocchio (see docs/core.md: "it is
// not linked into the CUDA benchmark"), so its floating-balance rows need an
// Articulus-only way to compute the same physical quantity that
// simulation_benchmark.cpp obtains from Pinocchio for its own Pinocchio
// reference row. simulation_benchmark.cpp uses this solver too for every
// Articulus-side row (scalar/CPU-loop/SIMD), so all Articulus backends solve
// the balance with one canonical implementation instead of one file trusting
// a value converted from Pinocchio's solve and another trusting its own.

#include <articulus/articulus.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace articulus::benchmarks
{

    // Force + torque (xyz, xyz) expressed in a contact frame.
    using FrameWrench = std::array<double, 6>;

    // Adds a named frame at `link_name` if the model does not already expose
    // one there (URDF fixed-joint merging can remove a link as a body while
    // keeping it as a frame, but for a body that is still its own link the
    // benchmark still needs a queryable frame name to attach a contact force
    // to).
    template <class T>
    inline std::string ensure_articulus_force_frame(
        Model<T>& model, std::string_view asset_name, std::string_view link_name)
    {
        try {
            (void)model.frame_index(std::string(link_name));
            return std::string(link_name);
        } catch (const std::out_of_range&) {
            const int body = model.body_index(std::string(link_name));
            const std::string frame_name = "articulus_benchmark_force_" + std::string(asset_name)
                + "_" + std::string(link_name);
            model.add_frame(frame_name, body);
            return frame_name;
        }
    }

    // Expresses `wrench` (given in `frame`'s own axes) as one external force
    // per body (all zero except the frame's parent body), in the layout
    // rnea's external-force overload expects.
    template <class T>
    inline std::vector<SpatialForce<T>> single_frame_external_force(
        const Model<T>& model, int frame, const FrameWrench& wrench)
    {
        std::vector<SpatialForce<T>> external_forces(
            static_cast<std::size_t>(model.num_bodies()), SpatialForce<T> { });
        const auto& frame_model = model.frames()[static_cast<std::size_t>(frame)];
        const SpatialForce<T> force(
            { T(wrench[3]), T(wrench[4]), T(wrench[5]) },
            { T(wrench[0]), T(wrench[1]), T(wrench[2]) });
        external_forces[static_cast<std::size_t>(frame_model.parent_body)]
            += frame_model.Xframe.apply_force_to_parent(force);
        return external_forces;
    }

    // Combines one solved wrench per contact frame into a single per-body
    // external-force vector for the whole model.
    template <class T>
    inline std::vector<SpatialForce<T>> combine_frame_external_forces(
        const Model<T>& model, const std::vector<std::string>& force_frames,
        const std::vector<FrameWrench>& frame_wrenches)
    {
        if (force_frames.empty()) {
            return { };
        }
        if (force_frames.size() != frame_wrenches.size()) {
            throw std::runtime_error("External-force frame/wrench count mismatch");
        }
        std::vector<SpatialForce<T>> external_forces(
            static_cast<std::size_t>(model.num_bodies()), SpatialForce<T> { });
        for (std::size_t index = 0; index < force_frames.size(); ++index) {
            const int frame = model.frame_index(force_frames[index]);
            const auto& frame_model = model.frames()[static_cast<std::size_t>(frame)];
            const FrameWrench& wrench = frame_wrenches[index];
            const SpatialForce<T> force(
                { T(wrench[3]), T(wrench[4]), T(wrench[5]) },
                { T(wrench[0]), T(wrench[1]), T(wrench[2]) });
            external_forces[static_cast<std::size_t>(frame_model.parent_body)]
                += frame_model.Xframe.apply_force_to_parent(force);
        }
        return external_forces;
    }

    namespace detail
    {

        // Minimum-norm solution of the underdetermined (or exactly
        // determined) linear system whose columns are `columns` (each a
        // 6-vector) and right-hand side `b`: solves the 6x6 normal-equation
        // system (sum_k columns[k] columns[k]^T) y = b by Gauss-Jordan
        // elimination with partial pivoting, then returns
        // x_k = columns[k] . y. Equivalent to Eigen's
        // colPivHouseholderQr().solve() for this shape of problem (a
        // consistent system with at least 6 independent columns), without
        // an Eigen dependency.
        // `singular` is set to true (and the returned vector is empty) when
        // the normal-equation matrix is singular to working precision --
        // e.g. a force-only (3-DoF) contact set whose geometry cannot
        // produce every torque component at all, which happens for some
        // real robots (G1's two ankle contacts, unlike Talos's) -- so the
        // caller's existing force-only-to-full-wrench fallback can treat it
        // the same as "solved but residual too large" instead of this being
        // an unhandled exception that aborts the whole benchmark run.
        inline std::vector<double> solve_min_norm_6(
            const std::vector<std::array<double, 6>>& columns, const std::array<double, 6>& b,
            bool& singular)
        {
            singular = false;
            std::array<std::array<double, 7>, 6> augmented { };
            for (const auto& column : columns) {
                for (int row = 0; row < 6; ++row) {
                    for (int col = 0; col < 6; ++col) {
                        augmented[static_cast<std::size_t>(row)][static_cast<std::size_t>(col)]
                            += column[static_cast<std::size_t>(row)]
                            * column[static_cast<std::size_t>(col)];
                    }
                }
            }
            for (int row = 0; row < 6; ++row) {
                augmented[static_cast<std::size_t>(row)][6] = b[static_cast<std::size_t>(row)];
            }

            for (int pivot_col = 0; pivot_col < 6; ++pivot_col) {
                int pivot_row = pivot_col;
                double best = std::abs(augmented[static_cast<std::size_t>(pivot_col)]
                                                [static_cast<std::size_t>(pivot_col)]);
                for (int row = pivot_col + 1; row < 6; ++row) {
                    const double value = std::abs(augmented[static_cast<std::size_t>(row)]
                                                           [static_cast<std::size_t>(pivot_col)]);
                    if (value > best) {
                        best = value;
                        pivot_row = row;
                    }
                }
                if (best < 1e-14) {
                    singular = true;
                    return { };
                }
                std::swap(augmented[static_cast<std::size_t>(pivot_col)],
                    augmented[static_cast<std::size_t>(pivot_row)]);
                auto& pivot = augmented[static_cast<std::size_t>(pivot_col)];
                const double diagonal = pivot[static_cast<std::size_t>(pivot_col)];
                for (int col = pivot_col; col < 7; ++col) {
                    pivot[static_cast<std::size_t>(col)] /= diagonal;
                }
                for (int row = 0; row < 6; ++row) {
                    if (row == pivot_col) {
                        continue;
                    }
                    auto& other = augmented[static_cast<std::size_t>(row)];
                    const double factor = other[static_cast<std::size_t>(pivot_col)];
                    if (factor == 0.0) {
                        continue;
                    }
                    for (int col = pivot_col; col < 7; ++col) {
                        other[static_cast<std::size_t>(col)]
                            -= factor * pivot[static_cast<std::size_t>(col)];
                    }
                }
            }

            std::array<double, 6> y { };
            for (int row = 0; row < 6; ++row) {
                y[static_cast<std::size_t>(row)] = augmented[static_cast<std::size_t>(row)][6];
            }
            std::vector<double> solution(columns.size());
            for (std::size_t k = 0; k < columns.size(); ++k) {
                double dot = 0.0;
                for (int row = 0; row < 6; ++row) {
                    dot += columns[k][static_cast<std::size_t>(row)]
                        * y[static_cast<std::size_t>(row)];
                }
                solution[k] = dot;
            }
            return solution;
        }

    } // namespace detail

    // Solves for the per-contact-frame wrench that exactly balances the
    // model's own zero-velocity, zero-external-force gravity wrench at `q`,
    // by probing each contact's unit wrenches with rnea and solving the
    // resulting linear system for the minimum-norm combination. Falls back
    // from 3-DoF (force-only) to 6-DoF (full wrench) contacts if a force-only
    // solution cannot balance the wrench within tolerance, exactly like the
    // Pinocchio-based solver this mirrors.
    template <class T>
    inline std::vector<FrameWrench> solve_static_contact_wrenches(const Model<T>& model,
        const T* q, const std::vector<std::string>& force_frames, bool full_wrench = false)
    {
        if (model.nv() < 6) {
            throw std::runtime_error("Floating balance requires a free-flyer model");
        }
        const int variables_per_frame = full_wrench ? 6 : 3;
        const std::size_t variables
            = static_cast<std::size_t>(variables_per_frame) * force_frames.size();

        Workspace<T> workspace(model);
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        const std::vector<T> zero_velocity(nv, T(0));
        const std::vector<T> zero_acceleration(nv, T(0));
        std::vector<T> no_contact(nv);
        rnea(
            model, workspace, q, zero_velocity.data(), zero_acceleration.data(), no_contact.data());
        std::array<double, 6> base_wrench { };
        for (int i = 0; i < 6; ++i) {
            base_wrench[static_cast<std::size_t>(i)] = no_contact[static_cast<std::size_t>(i)];
        }

        std::vector<std::array<double, 6>> columns(variables);
        std::vector<T> with_contact(nv);
        for (std::size_t frame_index = 0; frame_index < force_frames.size(); ++frame_index) {
            const int frame = model.frame_index(force_frames[frame_index]);
            for (int component = 0; component < variables_per_frame; ++component) {
                FrameWrench unit { };
                unit[static_cast<std::size_t>(component)] = 1.0;
                const auto external_forces = single_frame_external_force(model, frame, unit);
                rnea(model, workspace, q, zero_velocity.data(), zero_acceleration.data(),
                    external_forces.data(), with_contact.data());
                std::array<double, 6> column { };
                for (int i = 0; i < 6; ++i) {
                    column[static_cast<std::size_t>(i)] = with_contact[static_cast<std::size_t>(i)]
                        - base_wrench[static_cast<std::size_t>(i)];
                }
                columns[frame_index * static_cast<std::size_t>(variables_per_frame)
                    + static_cast<std::size_t>(component)] = column;
            }
        }

        std::array<double, 6> rhs { };
        for (int i = 0; i < 6; ++i) {
            rhs[static_cast<std::size_t>(i)] = -base_wrench[static_cast<std::size_t>(i)];
        }
        bool singular = false;
        const std::vector<double> solution = detail::solve_min_norm_6(columns, rhs, singular);
        if (singular) {
            if (!full_wrench) {
                return solve_static_contact_wrenches(model, q, force_frames, true);
            }
            throw std::runtime_error(
                "Contact-balance normal-equation system is singular even for full 6-DoF wrenches");
        }

        std::array<double, 6> residual = base_wrench;
        for (std::size_t k = 0; k < variables; ++k) {
            for (int i = 0; i < 6; ++i) {
                residual[static_cast<std::size_t>(i)]
                    += columns[k][static_cast<std::size_t>(i)] * solution[k];
            }
        }
        double residual_norm = 0.0;
        double base_norm = 0.0;
        for (int i = 0; i < 6; ++i) {
            residual_norm
                += residual[static_cast<std::size_t>(i)] * residual[static_cast<std::size_t>(i)];
            base_norm += base_wrench[static_cast<std::size_t>(i)]
                * base_wrench[static_cast<std::size_t>(i)];
        }
        residual_norm = std::sqrt(residual_norm);
        const double scale = std::max(1.0, std::sqrt(base_norm));
        if (residual_norm > 1e-8 * scale) {
            if (!full_wrench) {
                return solve_static_contact_wrenches(model, q, force_frames, true);
            }
            throw std::runtime_error(
                "Contact frames cannot exactly balance the floating-base gravity wrench");
        }

        std::vector<FrameWrench> result(force_frames.size());
        for (std::size_t frame_index = 0; frame_index < force_frames.size(); ++frame_index) {
            for (int component = 0; component < variables_per_frame; ++component) {
                result[frame_index][static_cast<std::size_t>(component)]
                    = solution[frame_index * static_cast<std::size_t>(variables_per_frame)
                        + static_cast<std::size_t>(component)];
            }
        }
        return result;
    }

} // namespace articulus::benchmarks
