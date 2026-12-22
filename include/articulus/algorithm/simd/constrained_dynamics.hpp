#pragma once

// clang-format off
/**
 * @file constrained_dynamics.hpp
 * @brief Packed CPU SIMD constrained dynamics, impulses and Delassus matrices; their tangents, cotangents and
 * dense derivatives are in `constrained_dynamics_jvp.hpp`, `constrained_dynamics_vjp.hpp` and
 * `constrained_dynamics_derivatives.hpp`.
 *
 * The same quantities and conventions as the scalar `algorithm/constrained_dynamics.hpp`, for every robot of a
 * batch, with one contact set for the whole batch and the layouts of `simd/contacts.hpp`. The references are
 * `references[(robot * contacts + contact) * 7 + entry]`, each a unit quaternion @f$(w,x,y,z)@f$ and a position, as
 * the scalar `constrained_aba`'s. The outputs must not alias the inputs or each other. Body-local wrenches (`external_forces`, and their
 * tangents for the JVPs) are in `aba`'s layout, `[(robot * num_bodies + body) * 6 + component]`. A pack
 * iterates until all its robots have converged; the result is the most refinements and the largest residual over
 * the batch.
 *
 * @guide{math,Section "Constrained dynamics"}
 */
// clang-format on

#include <articulus/algorithm/constrained_dynamics.hpp>
#include <articulus/algorithm/detail/core/constrained_aba.hpp>
#include <articulus/algorithm/simd/contacts.hpp>
#include <articulus/algorithm/simd/crba.hpp>
#include <articulus/algorithm/simd/detail/pack_dense.hpp>
#include <articulus/algorithm/simd/inverse_mass_matrix.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace articulus::simd
{

    namespace detail
    {

        // Body-local wrenches and their tangents, `aba`'s layout
        // (`forces[(robot * num_bodies + body) * 6 + component]`), either null.
        template <class T> struct ConstraintExternal
        {
            const T* forces { nullptr };
            const T* tangents { nullptr };
        };

        template <class T> void validate_constraint_settings(const ConstraintSettings<T>& settings)
        {
            articulus::detail::validate_constraint_settings(settings);
        }

        // `job(context, block, packed_robot)` for every pack, with the set attached, the
        // transforms at q, the body-local wrenches, and the constraint scratch.
        template <bool HasMimic, class T, int Width, class Job>
        void constraint_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const ContactSet<T>& set, const T* q, const T* references, bool cotangents,
            const ConstraintExternal<T>& external, Job&& job)
        {
            const ContactForces<T> contacts { &set };
            const ContactSetView<T> arrays = contact_view(&contacts);
            auto* jvp_storage = &workspace.jvp_storage();
            auto* vjp_storage = cotangents ? &workspace.vjp_storage() : nullptr;
            auto* clusters = HasMimic ? &workspace.mimic_storage() : nullptr;
            for_each_block_pack<HasMimic, true>(
                model, workspace, q, [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, nullptr,
                        nullptr, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    attach_contacts(context, &contacts, arrays);
                    context.jvp_storage = jvp_storage;
                    context.vjp_storage = vjp_storage;
                    if constexpr (HasMimic) {
                        context.mimic_storage = clusters;
                    }
                    context.constraint_step_data = block.output(model.nv());
                    context.constraint_base_data = block.output(model.nv());
                    context.constraint_references = references;
                    context.external_forces = external.forces;
                    context.external_force_tangents = external.tangents;
                    job(context, block, packed_robot);
                });
        }

        // The larger of two residuals, NaN (a failed robot) winning over any finite one.
        template <class T> T worst_residual(T residual, T value)
        {
            return value > residual || value != value ? value : residual;
        }

#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        // The coordinate (nv per robot) and force (force_dimension per robot) arrays of a
        // constrained call, checked before anything is written.
        template <class T, int Width>
        void require_constraint_buffers(const Model<T>& model, const Workspace<T, Width>& workspace,
            const ContactSet<T>& set,
            std::initializer_list<std::pair<const T*, const char*>> coordinates,
            std::initializer_list<std::pair<const T*, const char*>> forces)
        {
            const std::size_t batch = static_cast<std::size_t>(workspace.batch_size());
            for (const auto& [data, name] : coordinates) {
                articulus::detail::require_buffer(
                    data, batch * static_cast<std::size_t>(model.nv()), name);
            }
            for (const auto& [data, name] : forces) {
                articulus::detail::require_buffer(
                    data, batch * static_cast<std::size_t>(set.force_dimension()), name);
            }
        }
#endif

        // Validation, the scratch, and the pass; the result over the batch from what each job
        // recorded with record_constraint_status.
        template <class T, int Width, class Job>
        ConstraintResult<T> constraint_run(const Model<T>& model, Workspace<T, Width>& workspace,
            const ContactSet<T>& set, const ConstraintSettings<T>& settings, const T* q,
            const T* references, bool cotangents, const ConstraintExternal<T>& external, Job&& job)
        {
            articulus::detail::require_degrees_of_freedom(model.nv(), set);
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
            validate_constraint_settings(settings);
            const std::size_t batch = static_cast<std::size_t>(workspace.batch_size());
            articulus::detail::require_buffer(q, batch * model.nq(), "q input");
            if (set.num_bodies() != model.num_bodies()) {
                throw std::invalid_argument("ContactSet was built for another model");
            }
            if (references != nullptr) {
                articulus::detail::require_buffer(
                    references, batch * static_cast<std::size_t>(set.size()) * 7, "references");
            }
#else
            (void)settings;
#endif
            workspace.reserve_constraints(set.size(), set.force_dimension());
            workspace.invalidate_body_state();
            if (model.num_mimic_joints() > 0) {
                constraint_pass<true>(
                    model, workspace, set, q, references, cotangents, external, job);
            } else {
                constraint_pass<false>(
                    model, workspace, set, q, references, cotangents, external, job);
            }
            ConstraintResult<T> result { };
            for (int pack = 0; pack < workspace.packed_batch_size(); ++pack) {
                result.iterations
                    = std::max(result.iterations, workspace.constraint_iterations(pack));
                result.residual
                    = worst_residual(result.residual, workspace.constraint_residual(pack));
            }
            result.converged = result.residual <= settings.tolerance;
            return result;
        }

        template <class T, int Width>
        void record_constraint_status(Workspace<T, Width>& workspace, int packed_robot,
            const articulus::detail::algorithm_core::ConstraintStatus<Pack<T, Width>>& status)
        {
            T residual { };
            const int base = packed_robot * Width;
            for (int lane = 0; lane < Width && base + lane < workspace.batch_size(); ++lane) {
                const T value = std::sqrt(status.residual_squared.lane(lane));
                residual = worst_residual(residual, value);
            }
            workspace.constraint_iterations(packed_robot) = status.iterations;
            workspace.constraint_residual(packed_robot) = residual;
        }

        // The contact forces of the lanes whose joint-space inertia failed (with validation) as
        // NaN, like context.poison() does for their coordinates; the other lanes are unchanged.
        template <class Context, class T> void poison_failed_forces(Context& context, T* forces)
        {
            if (!any_mask(context.aba_failed)) {
                return;
            }
            using value_type = typename Context::value_type;
            const value_type nan(std::numeric_limits<T>::quiet_NaN());
            const auto mask = [&](Vec3<value_type>& value) {
                value = { select(context.aba_failed, nan, value.x),
                    select(context.aba_failed, nan, value.y),
                    select(context.aba_failed, nan, value.z) };
            };
            for (int contact = 0; contact < context.contact_set->count; ++contact) {
                auto& force = context.constraint_force(contact);
                mask(force.torque);
                mask(force.force);
            }
            articulus::detail::algorithm_core::store_constraint_forces(context, forces);
        }

        // y = x + scale * z over a pack block's coordinate arrays.
        template <class T, int Width> void block_axpy(T* y, const T* x, T scale, const T* z, int nv)
        {
            for (int i = 0; i < nv * Width; ++i) {
                y[i] = x[i] + scale * z[i];
            }
        }

        // Index of value `entry` (of `entries` per robot) of robot `robot` in a batch array.
        inline std::size_t batch_index(std::size_t entry, std::size_t entries, std::size_t robot)
        {
            return robot * entries + entry;
        }

        // The batch's dense arrays (robot-major, as the dense SIMD outputs are; the contacts'
        // frames lane-wise, robot fastest, as the passes store them), and each worker's scalar
        // dense solve with its vectors.
        template <class T> struct ConstraintBatch
        {
            std::size_t B, N, K, count;
            T *Dq, *Dv, *M, *Jc, *R2q, *R2v, *frames, *workers, *extra;
            std::size_t per_worker, dense;
            ModelView<T> model;
            ContactSetView<T> set;
        };

        // J in the frames and the frames' transforms, in a pass whose world transforms are done;
        // d.Jc is zero on entry (begin_frame_pass).
        template <class Context, class T>
        void constraint_frame_pass(Context& context, ConstraintBatch<T>& d)
        {
            articulus::detail::algorithm_core::store_constraint_frames(context, d.frames);
            articulus::detail::algorithm_core::constraint_frame_jacobian(context, d.Jc);
        }

        template <class T> void begin_frame_pass(ConstraintBatch<T>& d)
        {
            std::fill(d.Jc, d.Jc + d.B * d.K * d.N, T(0));
        }

        template <class T, int Width>
        ConstraintBatch<T> constraint_batch(const Model<T>& model, Workspace<T, Width>& workspace,
            const ContactSet<T>& set, const T* q, std::size_t extra = 0)
        {
            articulus::detail::require_degrees_of_freedom(model.nv(), set);
            // The direct paths take contact-value scratch before their first pass reserves it.
            workspace.reserve_constraints(set.size(), set.force_dimension());
            ConstraintBatch<T> d { };
            d.B = static_cast<std::size_t>(workspace.batch_size());
            d.N = static_cast<std::size_t>(model.nv());
            d.K = static_cast<std::size_t>(set.force_dimension());
            d.count = static_cast<std::size_t>(set.size());
            d.model = model.view();
            d.set = set.view();
            d.dense = articulus::detail::constraint_dense_size<T>(
                model.nv(), set.force_dimension(), set.size());
            d.per_worker = d.dense + 2 * d.N + 2 * d.K;
            const std::size_t square = d.N * d.N, wide = d.K * d.N, maps = 12 * d.count;
            const std::size_t workers
                = static_cast<std::size_t>(workspace.thread_count()) * d.per_worker;
            auto& dense = workspace.constraint_dense(
                d.B * (3 * square + 3 * wide + maps) + workers + extra);
            d.Dq = dense.data();
            d.Dv = d.Dq + d.B * square;
            d.M = d.Dv + d.B * square;
            d.Jc = d.M + d.B * square;
            d.R2q = d.Jc + d.B * wide;
            d.R2v = d.R2q + d.B * wide;
            d.frames = d.R2v + d.B * wide;
            d.workers = d.frames + d.B * maps;
            d.extra = d.workers + workers;
            crba(model, workspace, q, d.M);
            begin_frame_pass(d);
            return d;
        }

        // Robot `robot`'s dense solve in its frames, on worker `worker`'s scratch, with its
        // derivative matrices when asked; `vectors` gets 2 n + 2 m values of scratch.
        template <class T>
        articulus::detail::ConstraintDirect<T> constraint_robot(ConstraintBatch<T>& d,
            const ConstraintSettings<T>& settings, int worker, std::size_t robot, bool derivatives,
            T*& vectors)
        {
            const std::size_t B = d.B, N = d.N, K = d.K;
            const int n = static_cast<int>(N), m = static_cast<int>(K);
            T* own = d.workers + static_cast<std::size_t>(worker) * d.per_worker;
            vectors = own + d.dense;
            auto scratch
                = articulus::detail::constraint_dense_layout(own, d.model, d.set, settings);
            for (std::size_t i = 0; i < N * N; ++i) {
                scratch.M[i] = d.M[robot * N * N + i];
            }
            for (std::size_t i = 0; i < K * N; ++i) {
                scratch.Jc[i] = d.Jc[robot * K * N + i];
            }
            for (std::size_t i = 0; i < 12 * d.count; ++i) {
                scratch.frames[i] = d.frames[i * B + robot];
            }
            if (derivatives) {
                for (std::size_t i = 0; i < N * N; ++i) {
                    scratch.Dq[i] = d.Dq[robot * N * N + i];
                    scratch.Dv[i] = d.Dv[robot * N * N + i];
                }
                for (std::size_t i = 0; i < K * N; ++i) {
                    scratch.R2q[i] = d.R2q[robot * K * N + i];
                    scratch.R2v[i] = d.R2v[robot * K * N + i];
                }
            }
            scratch.solve.prepare();
            return { scratch, n, m };
        }

        // The pack scratch of each worker: the dense solve of a pack, and 2 n + 2 m vectors.
        template <class T, int Width> std::size_t constraint_pack_size(const ConstraintBatch<T>& d)
        {
            return articulus::detail::constraint_dense_size<Pack<T, Width>>(
                       static_cast<int>(d.N), static_cast<int>(d.K), static_cast<int>(d.count))
                + 2 * d.N + 2 * d.K;
        }

        // The workers' pack scratch, sized before a parallel loop (a resize inside one would move
        // the storage under the other workers).
        template <class T, int Width>
        Pack<T, Width>* reserve_constraint_packs(
            ConstraintBatch<T>& d, Workspace<T, Width>& workspace)
        {
            return workspace.constraint_packs(constraint_pack_size<T, Width>(d)
                * static_cast<std::size_t>(workspace.thread_count()));
        }

        // The pack of robots base .. base + Width - 1's dense solve in their frames, on worker
        // `worker`'s pack scratch (`packs`, from reserve_constraint_packs), factored (check
        // `dense.solve.fallback`: a pack with a singular lane is solved robot by robot); `vectors`
        // gets 2 n + 2 m packs of scratch.
        template <class T, int Width>
        articulus::detail::ConstraintDirect<Pack<T, Width>> constraint_pack(ConstraintBatch<T>& d,
            const ConstraintSettings<T>& settings, Pack<T, Width>* packs, int worker, int base,
            Pack<T, Width>*& vectors)
        {
            using P = Pack<T, Width>;
            const int B = static_cast<int>(d.B);
            const std::size_t N = d.N, K = d.K;
            const std::size_t size = constraint_pack_size<T, Width>(d);
            P* own = packs + static_cast<std::size_t>(worker) * size;
            auto scratch
                = articulus::detail::constraint_dense_layout(own, d.model, d.set, settings);
            vectors = own + (size - 2 * N - 2 * K);
            for (std::size_t i = 0; i < N * N; ++i) {
                scratch.M[i] = load_dense_robots<T, Width>(d.M, i, N * N, B, base);
            }
            for (std::size_t i = 0; i < K * N; ++i) {
                scratch.Jc[i] = load_dense_robots<T, Width>(d.Jc, i, K * N, B, base);
            }
            for (std::size_t i = 0; i < 12 * d.count; ++i) {
                scratch.frames[i] = load_dense_lanes<T, Width>(d.frames, i, B, base);
            }
            scratch.solve.prepare();
            return { scratch, static_cast<int>(N), static_cast<int>(K) };
        }

        // Entry `entry` (of `entries` per robot) of a pack's robots in a batch array of layout
        // `Layout` (a short last pack repeats its last robot), scaled; and the store back.
        template <class T, int Width>
        Pack<T, Width> gather_pack(const T* batch_array, std::size_t entry, std::size_t entries,
            std::size_t B, int base, T scale = T(1))
        {
            std::array<T, Width> lanes { };
            for (int lane = 0; lane < Width; ++lane) {
                const std::size_t robot = static_cast<std::size_t>(
                    base + lane < static_cast<int>(B) ? base + lane : static_cast<int>(B) - 1);
                lanes[static_cast<std::size_t>(lane)] = batch_array != nullptr
                    ? scale * batch_array[batch_index(entry, entries, robot)]
                    : T(0);
            }
            return Pack<T, Width>::load(lanes.data());
        }

        template <class T, int Width>
        void scatter_pack(T* batch_array, std::size_t entry, std::size_t entries, std::size_t B,
            int base, const Pack<T, Width>& value, bool add = false)
        {
            for (int lane = 0; lane < Width && base + lane < static_cast<int>(B); ++lane) {
                T& target = batch_array[batch_index(
                    entry, entries, static_cast<std::size_t>(base + lane))];
                target = add ? target + value.lane(lane) : value.lane(lane);
            }
        }

        template <class T>
        void gather(
            const T* batch_array, std::size_t entries, std::size_t robot, T* values, T scale = T(1))
        {
            for (std::size_t i = 0; i < entries; ++i) {
                values[i] = batch_array != nullptr
                    ? scale * batch_array[batch_index(i, entries, robot)]
                    : T(0);
            }
        }

        template <class T>
        void scatter(T* batch_array, std::size_t entries, std::size_t robot, const T* values,
            bool add = false)
        {
            for (std::size_t i = 0; i < entries; ++i) {
                T& target = batch_array[batch_index(i, entries, robot)];
                target = add ? target + values[i] : values[i];
            }
        }

        // Each robot's x and y of K (x, y) = (b1, scale_b2 * b2) on whole packs, with b2 projected
        // for redundant contacts when `project`: x into `x_out` (added when `add_x`), scale_y * y
        // into `y_out`. b1 and b2 are robot-major batch arrays (null is zero). A pack with a
        // singular lane solves its robots one by one, and only those can need the projection.
        template <class T, int Width>
        void direct_solves(Workspace<T, Width>& workspace, const ConstraintSettings<T>& settings,
            ConstraintBatch<T>& d, const T* b1, const T* b2, T scale_b2, bool project, T* x_out,
            bool add_x, T* y_out, T scale_y, bool* has_redundant_eta = nullptr)
        {
            const std::size_t B = d.B, N = d.N, K = d.K;
            std::atomic<bool> redundant_eta { false };
            const auto solve_robot = [&](std::size_t robot, int worker) {
                T* vectors = nullptr;
                auto direct = constraint_robot(d, settings, worker, robot, false, vectors);
                T* v1 = vectors;
                T* v2 = v1 + N;
                T* x = v2 + K;
                T* y = x + N;
                gather(b1, N, robot, v1);
                gather(b2, K, robot, v2, scale_b2);
                if (project && b2 != nullptr && articulus::detail::direct_singular(direct)) {
                    if (articulus::detail::direct_split_cotangent(
                            direct, v2, v2, direct.dense.R2v)) {
                        redundant_eta.store(true, std::memory_order_relaxed);
                    }
                }
                articulus::detail::direct_solve(direct, b1 != nullptr ? v1 : nullptr, v2, x, y);
                for (std::size_t c = 0; c < K; ++c) {
                    y[c] *= scale_y;
                }
                scatter(x_out, N, robot, x, add_x);
                scatter(y_out, K, robot, y);
            };
            Pack<T, Width>* packs = reserve_constraint_packs(d, workspace);
            workspace.parallel_for_dynamic(
                workspace.packed_batch_size(), [&](int pack, int worker) {
                    using P = Pack<T, Width>;
                    const int base = pack * Width;
                    P* vectors = nullptr;
                    auto direct = constraint_pack(d, settings, packs, worker, base, vectors);
                    if (direct.dense.solve.fallback) {
                        for (int lane = 0; lane < Width && base + lane < static_cast<int>(B);
                            ++lane) {
                            solve_robot(static_cast<std::size_t>(base + lane), worker);
                        }
                        return;
                    }
                    P* v1 = vectors;
                    P* v2 = v1 + N;
                    P* x = v2 + K;
                    P* y = x + N;
                    for (std::size_t i = 0; i < N; ++i) {
                        v1[i] = gather_pack<T, Width>(b1, i, N, B, base);
                    }
                    for (std::size_t c = 0; c < K; ++c) {
                        v2[c] = gather_pack<T, Width>(b2, c, K, B, base, scale_b2);
                    }
                    articulus::detail::direct_solve(direct, b1 != nullptr ? v1 : nullptr, v2, x, y);
                    for (std::size_t i = 0; i < N; ++i) {
                        scatter_pack(x_out, i, N, B, base, x[i], add_x);
                    }
                    for (std::size_t c = 0; c < K; ++c) {
                        scatter_pack(y_out, c, K, B, base, y[c] * P(scale_y));
                    }
                });
            if (has_redundant_eta != nullptr) {
                *has_redundant_eta = redundant_eta.load(std::memory_order_relaxed);
            }
        }

        // A cotangent solved on the factors of a direct_run: each robot's K (w1, y) = (b1,
        // -lambda_bar), with lambda_bar projected for redundant contacts; w1 into `w1` and w2 = -y
        // into `w2` (b1 and lambda_bar null are zero). When `has_redundant_eta` is given, it is
        // set if any robot is rank-deficient with nonzero null-space cotangent residual.
        template <class T> struct DirectCotangent
        {
            const T* b1 { };
            const T* lambda_bar { };
            T* w1 { };
            T* w2 { };
            bool* has_redundant_eta { };
        };

        // The direct solve of every robot: the free dynamics (or the impulses' free residual)
        // with the maps in a pass, then each robot's x and y of K (x, y) = (0, -r); x is added
        // to `jump`'s robot. Per-robot iterations and residuals go to `status` (2 per robot).
        // With a `cotangent`, it is solved on the same factors.
        template <class T, int Width, class Free>
        ConstraintResult<T> direct_run(const Model<T>& model, Workspace<T, Width>& workspace,
            const ContactSet<T>& set, const ConstraintSettings<T>& settings, const T* q,
            const T* references, const ConstraintExternal<T>& external, ConstraintBatch<T>& d,
            T* jump, T* forces, Free&& free, const DirectCotangent<T>* cotangent = nullptr)
        {
            const std::size_t B = d.B, N = d.N, K = d.K;
            T* r = workspace.constraint_values(2, set.force_dimension());
            begin_frame_pass(d);
            constraint_run(model, workspace, set, settings, q, references, false, external,
                [&](auto& context, auto& block, int packed_robot) {
                    free(context, block, packed_robot, r);
                    constraint_frame_pass(context, d);
                });
            T* status = d.extra;
            std::atomic<bool> redundant_eta { false };
            std::atomic<bool> incompatible { false };
            // One robot's solve: a pack with a singular lane falls back to it.
            const auto solve_robot = [&](std::size_t robot, int worker) {
                T* vectors = nullptr;
                auto direct = constraint_robot(d, settings, worker, robot, false, vectors);
                T* b2 = vectors;
                T* x = b2 + K;
                T* y = x + N;
                gather(r, K, robot, b2, T(-1));
                status[2 * robot] = T(articulus::detail::direct_solve(
                    direct, static_cast<const T*>(nullptr), b2, x, y));
                for (std::size_t c = 0; c < K; ++c) {
                    b2[c] = -b2[c];
                }
                const T res = articulus::detail::direct_residual(direct, x, b2);
                status[2 * robot + 1] = res;
                if (!(res <= settings.tolerance) && articulus::detail::direct_singular(direct)
                    && !direct.dense.solve.is_compatible(settings.tolerance)) {
                    incompatible.store(true, std::memory_order_relaxed);
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
                    const T nan = std::numeric_limits<T>::quiet_NaN();
                    for (std::size_t i = 0; i < N; ++i) {
                        x[i] = nan;
                    }
                    for (std::size_t c = 0; c < K; ++c) {
                        y[c] = nan;
                    }
                    status[2 * robot + 1] = nan;
#endif
                }
                scatter(jump, N, robot, x, true);
                scatter(forces, K, robot, y);
                if (cotangent != nullptr) {
                    // b1 in x: direct_solve reads it before writing x.
                    gather(cotangent->b1, N, robot, x);
                    gather(cotangent->lambda_bar, K, robot, b2, T(-1));
                    if (cotangent->lambda_bar != nullptr
                        && articulus::detail::direct_singular(direct)) {
                        if (articulus::detail::direct_split_cotangent(
                                direct, b2, b2, direct.dense.R2v)) {
                            redundant_eta.store(true, std::memory_order_relaxed);
                        }
                    }
                    articulus::detail::direct_solve(
                        direct, cotangent->b1 != nullptr ? x : nullptr, b2, x, y);
                    articulus::detail::negate_values(y, static_cast<int>(K));
                    scatter(cotangent->w1, N, robot, x);
                    scatter(cotangent->w2, K, robot, y);
                }
            };
            Pack<T, Width>* packs = reserve_constraint_packs(d, workspace);
            workspace.parallel_for_dynamic(
                workspace.packed_batch_size(), [&](int pack, int worker) {
                    using P = Pack<T, Width>;
                    const int base = pack * Width;
                    P* vectors = nullptr;
                    auto direct = constraint_pack(d, settings, packs, worker, base, vectors);
                    if (direct.dense.solve.fallback) {
                        for (int lane = 0; lane < Width && base + lane < static_cast<int>(B);
                            ++lane) {
                            solve_robot(static_cast<std::size_t>(base + lane), worker);
                        }
                        return;
                    }
                    P* b2 = vectors;
                    P* x = b2 + K;
                    P* y = x + N;
                    for (std::size_t c = 0; c < K; ++c) {
                        b2[c] = gather_pack<T, Width>(r, c, K, B, base, T(-1));
                    }
                    const int iterations = articulus::detail::direct_solve(
                        direct, static_cast<const P*>(nullptr), b2, x, y);
                    articulus::detail::negate_values(b2, static_cast<int>(K));
                    const P residual = articulus::detail::direct_residual(direct, x, b2);
                    for (std::size_t i = 0; i < N; ++i) {
                        scatter_pack(jump, i, N, B, base, x[i], true);
                    }
                    for (std::size_t c = 0; c < K; ++c) {
                        scatter_pack(forces, c, K, B, base, y[c]);
                    }
                    for (int lane = 0; lane < Width && base + lane < static_cast<int>(B); ++lane) {
                        status[2 * (base + lane)] = T(iterations);
                        status[2 * (base + lane) + 1] = residual.lane(lane);
                    }
                    if (cotangent != nullptr) {
                        // A pack solves only with exact factors: no projection.
                        for (std::size_t i = 0; i < N; ++i) {
                            x[i] = gather_pack<T, Width>(cotangent->b1, i, N, B, base);
                        }
                        for (std::size_t c = 0; c < K; ++c) {
                            b2[c] = gather_pack<T, Width>(
                                cotangent->lambda_bar, c, K, B, base, T(-1));
                        }
                        articulus::detail::direct_solve(
                            direct, cotangent->b1 != nullptr ? x : nullptr, b2, x, y);
                        for (std::size_t i = 0; i < N; ++i) {
                            scatter_pack(cotangent->w1, i, N, B, base, x[i]);
                        }
                        for (std::size_t c = 0; c < K; ++c) {
                            scatter_pack(cotangent->w2, c, K, B, base, -y[c]);
                        }
                    }
                });
            if (cotangent != nullptr && cotangent->has_redundant_eta != nullptr) {
                *cotangent->has_redundant_eta = redundant_eta.load(std::memory_order_relaxed);
            }
            ConstraintResult<T> result { };
            for (std::size_t robot = 0; robot < B; ++robot) {
                result.iterations = std::max(result.iterations, int(status[2 * robot]));
                result.residual = worst_residual(result.residual, status[2 * robot + 1]);
            }
            result.converged = result.residual <= settings.tolerance;
            result.compatible = !incompatible.load(std::memory_order_relaxed);
            return result;
        }

        // The direct constrained_aba on the batch `d` (from constraint_batch, at least 2 B extra
        // entries), which then holds M, J_c and the frames for a tangent or cotangent; with a
        // `cotangent`, also that (on the same factors).
        template <class T, int Width>
        ConstraintResult<T> direct_constrained_aba(const Model<T>& model,
            Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
            const T* tau, const ConstraintSettings<T>& settings, T* a, T* lambda,
            const T* references, const ConstraintExternal<T>& external, ConstraintBatch<T>& d,
            const DirectCotangent<T>* cotangent = nullptr)
        {
            const int nv = model.nv();
            return direct_run(
                model, workspace, set, settings, q, references, external, d, a, lambda,
                [&](auto& context, auto& block, int packed_robot, T* r) {
                    context.v_input = block.input(v, nv);
                    context.tau_input = block.input(tau, nv);
                    T* pack_a = block.output(nv);
                    context.acceleration_output = pack_a;
                    articulus::detail::algorithm_core::forward_velocities(context);
                    articulus::detail::algorithm_core::constraint_free_dynamics(
                        context, workspace.root_acceleration(packed_robot), settings, r);
                    block.store(pack_a, a, nv);
                },
                cotangent);
        }

        template <class T, int Width>
        ConstraintResult<T> constrained_aba(const Model<T>& model, Workspace<T, Width>& workspace,
            const ContactSet<T>& set, const T* q, const T* v, const T* tau,
            const ConstraintSettings<T>& settings, T* a, T* lambda, const T* references,
            const ConstraintExternal<T>& external = { })
        {
            const int nv = model.nv();
            if (settings.solver == ConstraintSolver::Direct) {
                auto d = constraint_batch(
                    model, workspace, set, q, 2 * static_cast<std::size_t>(workspace.batch_size()));
                return direct_constrained_aba(
                    model, workspace, set, q, v, tau, settings, a, lambda, references, external, d);
            }
            return constraint_run(model, workspace, set, settings, q, references, false, external,
                [&](auto& context, auto& block, int packed_robot) {
                    context.v_input = block.input(v, nv);
                    context.tau_input = block.input(tau, nv);
                    T* pack_a = block.output(nv);
                    context.acceleration_output = pack_a;
                    articulus::detail::algorithm_core::forward_velocities(context);
                    record_constraint_status(workspace, packed_robot,
                        articulus::detail::algorithm_core::constrained_aba(context,
                            workspace.root_acceleration(packed_robot), settings, pack_a, lambda));
                    context.poison(pack_a);
                    poison_failed_forces(context, lambda);
                    block.store(pack_a, a, nv);
                });
        }

        // The direct impulse_dynamics on the batch `d`, as direct_constrained_aba.
        template <class T, int Width>
        ConstraintResult<T> direct_impulse_dynamics(const Model<T>& model,
            Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
            T restitution, const ConstraintSettings<T>& settings, T* v_plus, T* impulse,
            ConstraintBatch<T>& d, const DirectCotangent<T>* cotangent = nullptr)
        {
            const int nv = model.nv();
            const std::size_t count = static_cast<std::size_t>(workspace.batch_size()) * nv;
            std::copy(v, v + count, v_plus);
            return direct_run(
                model, workspace, set, settings, q, static_cast<const T*>(nullptr),
                ConstraintExternal<T> { }, d, v_plus, impulse,
                [&](auto& context, auto& block, int, T* r) {
                    context.v_input = block.input(v, nv);
                    articulus::detail::algorithm_core::forward_velocities(context);
                    articulus::detail::algorithm_core::impulse_free_residual(
                        context, Pack<T, Width>(restitution), r);
                },
                cotangent);
        }

        template <class T, int Width>
        ConstraintResult<T> impulse_dynamics(const Model<T>& model, Workspace<T, Width>& workspace,
            const ContactSet<T>& set, const T* q, const T* v, T restitution,
            const ConstraintSettings<T>& settings, T* v_plus, T* impulse)
        {
            articulus::detail::require_restitution(
                restitution, "simd::impulse_dynamics: restitution");
            const int nv = model.nv();
            if (settings.solver == ConstraintSolver::Direct) {
                auto d = constraint_batch(
                    model, workspace, set, q, 2 * static_cast<std::size_t>(workspace.batch_size()));
                return direct_impulse_dynamics(
                    model, workspace, set, q, v, restitution, settings, v_plus, impulse, d);
            }
            return constraint_run(model, workspace, set, settings, q,
                static_cast<const T*>(nullptr), false, ConstraintExternal<T> { },
                [&](auto& context, auto& block, int packed_robot) {
                    const T* pack_v = block.input(v, nv);
                    context.v_input = pack_v;
                    T* pack_jump = block.output(nv);
                    articulus::detail::algorithm_core::forward_velocities(context);
                    record_constraint_status(workspace, packed_robot,
                        articulus::detail::algorithm_core::impulse_dynamics(
                            context, settings, Pack<T, Width>(restitution), pack_jump, impulse));
                    block_axpy<T, Width>(pack_jump, pack_v, T(1), pack_jump, nv);
                    context.poison(pack_jump);
                    poison_failed_forces(context, impulse);
                    block.store(pack_jump, v_plus, nv);
                });
        }

    } // namespace detail

    // clang-format off
    /** @brief See `articulus::constrained_aba`, for every robot. */
    // clang-format on
    template <class T, int Width>
    ConstraintResult<T> constrained_aba(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, const T* tau,
        const ConstraintSettings<T>& settings, T* a, T* lambda, const T* references = nullptr,
        const T* external_forces = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_constraint_settings(settings);
        detail::require_constraint_buffers(model, workspace, set,
            { { v, "v input" }, { tau, "tau input" }, { a, "a output" } },
            { { lambda, "lambda output" } });
#endif
        return detail::constrained_aba(model, workspace, set, q, v, tau, settings, a, lambda,
            references, detail::ConstraintExternal<T> { external_forces });
    }

    // clang-format off
    /** @brief See `articulus::impulse_dynamics`, for every robot. */
    // clang-format on
    template <class T, int Width>
    ConstraintResult<T> impulse_dynamics(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, T restitution,
        const ConstraintSettings<T>& settings, T* v_plus, T* impulse)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_constraint_settings(settings);
        detail::require_constraint_buffers(model, workspace, set,
            { { v, "v input" }, { v_plus, "v_plus output" } }, { { impulse, "impulse output" } });
#endif
        return detail::impulse_dynamics(
            model, workspace, set, q, v, restitution, settings, v_plus, impulse);
    }

    // clang-format off
    /**
     * @brief See `articulus::delassus`: `G[(robot * force_dimension + column) * force_dimension + row]`.
     * @complexity `simd::crba`, one pass for the contacts' frames and per-robot tree-sparse solves.
     */
    // clang-format on
    template <class T, int Width>
    void delassus(const Model<T>& model, Workspace<T, Width>& workspace, const ContactSet<T>& set,
        const T* q, T* G, T damping = T(0))
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        const std::size_t dimension = static_cast<std::size_t>(set.force_dimension());
        articulus::detail::require_buffer(G,
            static_cast<std::size_t>(workspace.batch_size()) * dimension * dimension, "G output");
#endif
        const ConstraintSettings<T> settings { };
        auto d = detail::constraint_batch(model, workspace, set, q);
        const std::size_t B = d.B, K = d.K;
        const int m = static_cast<int>(K);
        detail::constraint_run(model, workspace, set, settings, q, static_cast<const T*>(nullptr),
            false, detail::ConstraintExternal<T> { }, [&](auto& context, auto&, int) {
                articulus::detail::algorithm_core::contact_world_transforms(context);
                detail::constraint_frame_pass(context, d);
            });
        // T G_f T^T of one scratch (a pack's or a robot's), in its m x m work matrix.
        const auto delassus_of = [&](auto& scratch) {
            auto* values = scratch.solve.work;
            for (int i = 0; i < m * m; ++i) {
                values[i] = scratch.solve.G_kept[i];
            }
            articulus::detail::constraint_frame_map(scratch.set, scratch.frames,
                articulus::detail::ConstraintMap::motion_to_coordinates, values, m);
            for (int row = 0; row < m; ++row) {
                articulus::detail::constraint_frame_map(scratch.set, scratch.frames,
                    articulus::detail::ConstraintMap::motion_to_coordinates, values + row * m);
            }
            return values;
        };
        Pack<T, Width>* packs = detail::reserve_constraint_packs(d, workspace);
        workspace.parallel_for_dynamic(workspace.packed_batch_size(), [&](int pack, int worker) {
            const int base = pack * Width;
            Pack<T, Width>* pack_vectors = nullptr;
            auto packed = detail::constraint_pack(d, settings, packs, worker, base, pack_vectors);
            // G_f is formed before the factors: only a mass matrix that is not positive in some
            // lane sends the pack robot by robot.
            if (!packed.dense.solve.failed) {
                const auto* values = delassus_of(packed.dense);
                for (std::size_t i = 0; i < K * K; ++i) {
                    detail::store_dense_robots<T, Width>(
                        values[i] + Pack<T, Width>(i % (K + 1) == 0 ? damping : T(0)), G, i, K * K,
                        static_cast<int>(B), base);
                }
                return;
            }
            for (int lane = 0; lane < Width && base + lane < static_cast<int>(B); ++lane) {
                const std::size_t robot = static_cast<std::size_t>(base + lane);
                T* vectors = nullptr;
                auto direct = detail::constraint_robot(d, settings, worker, robot, false, vectors);
                const T* values = delassus_of(direct.dense);
                for (std::size_t i = 0; i < K * K; ++i) {
                    G[robot * K * K + i] = values[i] + (i % (K + 1) == 0 ? damping : T(0));
                }
            }
        });
    }

} // namespace articulus::simd
