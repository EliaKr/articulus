#include "benchmark_assets.hpp"
#include "benchmark_common.hpp"

#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/configuration.hpp>
#include <articulus/algorithm/crba.hpp>
#include <articulus/algorithm/crba_derivatives.hpp>
#include <articulus/algorithm/crba_jvp.hpp>
#include <articulus/algorithm/crba_mvp.hpp>
#include <articulus/algorithm/crba_vjp.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>
#include <articulus/algorithm/simd/aba_derivatives.hpp>
#include <articulus/algorithm/simd/aba_jvp.hpp>
#include <articulus/algorithm/simd/aba_vjp.hpp>
#include <articulus/algorithm/simd/configuration.hpp>
#include <articulus/algorithm/simd/crba_derivatives.hpp>
#include <articulus/algorithm/simd/crba_jvp.hpp>
#include <articulus/algorithm/simd/crba_mvp.hpp>
#include <articulus/algorithm/simd/crba_vjp.hpp>
#include <articulus/algorithm/simd/rnea_derivatives.hpp>
#include <articulus/algorithm/simd/rnea_jvp.hpp>
#include <articulus/algorithm/simd/rnea_vjp.hpp>
#include <articulus/math/constants.hpp>
#include <articulus/simd.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <type_traits>

namespace
{

    using articulus::benchmarks::BenchmarkOptions;

    // Row-major M (nv x nv) times x (length nv), SIMD-vectorized across each
    // row's columns with Articulus's own Pack type: the fair baseline for
    // "build the full Jacobian, then multiply" against rnea_jvp() below. A
    // naive scalar triple loop would make rnea_jvp() look better relative to
    // a baseline nobody would actually ship.
    template <class T> void simd_matvec(const T* M, const T* x, T* y, int nv)
    {
        constexpr int width = articulus::simd::native_width_v<T>;
        using Pack = articulus::simd::Pack<T, width>;
        for (int row = 0; row < nv; ++row) {
            const T* row_values = M + static_cast<std::size_t>(row) * static_cast<std::size_t>(nv);
            Pack accumulator(T(0));
            int column = 0;
            for (; column + width <= nv; column += width) {
                accumulator += Pack::load(row_values + column) * Pack::load(x + column);
            }
            T sum = articulus::simd::reduce_sum(accumulator);
            for (; column < nv; ++column) {
                sum += row_values[column] * x[column];
            }
            y[row] = sum;
        }
    }

    // Batch-layout (M[(row * nv + column) * batch_size + robot], x/y[coordinate *
    // batch_size + robot]) row-major M times x, for every robot in the batch: the fair
    // baseline for "build the full Jacobian for every robot, then multiply" against the
    // SIMD *_jvp() entry points below. Vectorized across robots with Articulus's own Pack
    // type -- the batch's own fastest-varying axis -- rather than a naive per-robot scalar
    // loop.
    template <class T, int Width>
    void batched_matvec(const T* M, const T* x, T* y, int nv, int batch_size)
    {
        using Pack = articulus::simd::Pack<T, Width>;
        std::fill(y, y + static_cast<std::size_t>(nv) * batch_size, T(0));
        for (int row = 0; row < nv; ++row) {
            T* y_row = y + static_cast<std::size_t>(row) * batch_size;
            for (int column = 0; column < nv; ++column) {
                const T* m_row = M
                    + (static_cast<std::size_t>(row) * nv + column)
                        * static_cast<std::size_t>(batch_size);
                const T* x_row = x + static_cast<std::size_t>(column) * batch_size;
                int base = 0;
                for (; base + Width <= batch_size; base += Width) {
                    (Pack::load(y_row + base) + Pack::load(m_row + base) * Pack::load(x_row + base))
                        .store(y_row + base);
                }
                for (; base < batch_size; ++base) {
                    y_row[base] += m_row[base] * x_row[base];
                }
            }
        }
    }

    // Row-major M^T (nv x nv) times x: the fair baseline for "build the full Jacobian,
    // then contract with the transposed matrix" against rnea_vjp()/aba_vjp() below (a VJP
    // needs M^T . tau_bar, not M . x). Written as an AXPY per row -- y[:] += M[row,:] *
    // x[row] -- so the inner loop still vectorizes over columns with Articulus's own Pack
    // type, same as simd_matvec() above; a naive column-major read of M would defeat that.
    template <class T> void simd_matvec_transpose(const T* M, const T* x, T* y, int nv)
    {
        constexpr int width = articulus::simd::native_width_v<T>;
        using Pack = articulus::simd::Pack<T, width>;
        std::fill(y, y + nv, T(0));
        for (int row = 0; row < nv; ++row) {
            const T* row_values = M + static_cast<std::size_t>(row) * static_cast<std::size_t>(nv);
            const Pack scale(x[row]);
            int column = 0;
            for (; column + width <= nv; column += width) {
                (Pack::load(y + column) + Pack::load(row_values + column) * scale)
                    .store(y + column);
            }
            for (; column < nv; ++column) {
                y[column] += row_values[column] * x[row];
            }
        }
    }

    // Batch-layout M^T times x, for every robot in the batch: the fair baseline for
    // "build the full Jacobian for every robot, then contract with the transposed matrix"
    // against the SIMD *_vjp() entry points below. Same AXPY-per-row shape as
    // simd_matvec_transpose() above, vectorized across robots instead of across columns.
    template <class T, int Width>
    void batched_matvec_transpose(const T* M, const T* x, T* y, int nv, int batch_size)
    {
        using Pack = articulus::simd::Pack<T, Width>;
        std::fill(y, y + static_cast<std::size_t>(nv) * batch_size, T(0));
        for (int row = 0; row < nv; ++row) {
            const T* x_row = x + static_cast<std::size_t>(row) * batch_size;
            for (int column = 0; column < nv; ++column) {
                T* y_column = y + static_cast<std::size_t>(column) * batch_size;
                const T* m_row = M
                    + (static_cast<std::size_t>(row) * nv + column)
                        * static_cast<std::size_t>(batch_size);
                int base = 0;
                for (; base + Width <= batch_size; base += Width) {
                    (Pack::load(y_column + base)
                        + Pack::load(m_row + base) * Pack::load(x_row + base))
                        .store(y_column + base);
                }
                for (; base < batch_size; ++base) {
                    y_column[base] += m_row[base] * x_row[base];
                }
            }
        }
    }

    // rnea_jvp() (one forward+backward tree pass on top of rnea() itself)
    // against assembling the full Jacobians (rnea_derivatives() + crba())
    // and contracting them with the same direction via a SIMD matvec. Both
    // compute the identical dtau for the same (q, v, a, dq, dv, da); the max
    // difference printed below is a cheap sanity check that this is a real
    // comparison, not two unrelated timings.
    template <class T>
    void benchmark_jvp(
        const BenchmarkOptions& options, const articulus::Model<T>& model, std::string_view pose)
    {
        articulus::Workspace<T> workspace(model);
        articulus::JvpWorkspace<T> jvp(model);
        articulus::DerivativeWorkspace<T> derivatives(model);
        const int nv = model.nv();
        std::vector<T> q(static_cast<std::size_t>(model.nq()));
        std::vector<T> v(static_cast<std::size_t>(nv));
        std::vector<T> a(static_cast<std::size_t>(nv));
        articulus::BatchState<T> state(model, 1);
        articulus::benchmarks::fill_state(model, state, pose);
        for (int coordinate = 0; coordinate < model.nq(); ++coordinate) {
            q[static_cast<std::size_t>(coordinate)] = state.q_at(coordinate)[0];
        }
        for (int coordinate = 0; coordinate < nv; ++coordinate) {
            v[static_cast<std::size_t>(coordinate)] = state.v_at(coordinate)[0];
            a[static_cast<std::size_t>(coordinate)] = state.a_at(coordinate)[0];
        }

        std::mt19937_64 rng(0xa17eb1cdULL);
        std::uniform_real_distribution<double> uniform(-1.0, 1.0);
        std::vector<T> dq(static_cast<std::size_t>(nv));
        std::vector<T> dv(static_cast<std::size_t>(nv));
        std::vector<T> da(static_cast<std::size_t>(nv));
        for (int i = 0; i < nv; ++i) {
            dq[static_cast<std::size_t>(i)] = static_cast<T>(uniform(rng));
            dv[static_cast<std::size_t>(i)] = static_cast<T>(uniform(rng));
            da[static_cast<std::size_t>(i)] = static_cast<T>(uniform(rng));
        }

        std::vector<T> tau(static_cast<std::size_t>(nv));
        std::vector<T> dtau_jvp(static_cast<std::size_t>(nv));
        double checksum = 0.0;
        const double jvp_time = articulus::benchmarks::time_host(
            [&] {
                articulus::rnea_jvp(model, workspace, jvp, q.data(), v.data(), a.data(), dq.data(),
                    dv.data(), da.data(), tau.data(), dtau_jvp.data());
                return static_cast<double>(dtau_jvp.empty() ? T(0) : dtau_jvp[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = articulus::benchmarks::checksum_entries(dtau_jvp);
        articulus::benchmarks::print_result("CPU", 1, "compute", "RNEA-jvp", jvp_time, checksum);

        const std::size_t nv2 = static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv);
        std::vector<T> dtau_dq(nv2);
        std::vector<T> dtau_dv(nv2);
        std::vector<T> M(nv2);
        std::vector<T> y_dq(static_cast<std::size_t>(nv));
        std::vector<T> y_dv(static_cast<std::size_t>(nv));
        std::vector<T> y_da(static_cast<std::size_t>(nv));
        std::vector<T> dtau_full(static_cast<std::size_t>(nv));
        const double full_time = articulus::benchmarks::time_host(
            [&] {
                articulus::rnea_derivatives(model, workspace, derivatives, q.data(), v.data(),
                    a.data(), dtau_dq.data(), dtau_dv.data());
                articulus::crba(model, workspace, q.data(), M.data());
                simd_matvec(dtau_dq.data(), dq.data(), y_dq.data(), nv);
                simd_matvec(dtau_dv.data(), dv.data(), y_dv.data(), nv);
                simd_matvec(M.data(), da.data(), y_da.data(), nv);
                for (int i = 0; i < nv; ++i) {
                    dtau_full[static_cast<std::size_t>(i)] = y_dq[static_cast<std::size_t>(i)]
                        + y_dv[static_cast<std::size_t>(i)] + y_da[static_cast<std::size_t>(i)];
                }
                return static_cast<double>(dtau_full.empty() ? T(0) : dtau_full[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = articulus::benchmarks::checksum_entries(dtau_full);
        articulus::benchmarks::print_result(
            "CPU", 1, "compute", "full+matvec", full_time, checksum);

        double max_difference = 0.0;
        for (int i = 0; i < nv; ++i) {
            const double difference
                = std::abs(static_cast<double>(dtau_jvp[static_cast<std::size_t>(i)])
                    - static_cast<double>(dtau_full[static_cast<std::size_t>(i)]));
            max_difference = std::max(max_difference, difference);
        }
        std::cout << "  speed-up (full+matvec / rnea_jvp) = " << std::fixed << std::setprecision(2)
                  << full_time / jvp_time
                  << "x, max |rnea_jvp - (full+matvec)| = " << std::scientific << max_difference
                  << std::defaultfloat << '\n';

        // crba_mvp(): M(q).x directly, without assembling M -- the same
        // comparison as above, specialized to the (dq=0, dv=0, da=x)
        // direction RNEA is affine in.
        articulus::JvpWorkspace<T> crba_mvp_workspace(model);
        std::vector<T> Mx_jvp(static_cast<std::size_t>(nv));
        const double crba_mvp_time = articulus::benchmarks::time_host(
            [&] {
                articulus::crba_mvp(
                    model, workspace, crba_mvp_workspace, q.data(), da.data(), Mx_jvp.data());
                return static_cast<double>(Mx_jvp.empty() ? T(0) : Mx_jvp[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = articulus::benchmarks::checksum_entries(Mx_jvp);
        articulus::benchmarks::print_result(
            "CPU", 1, "compute", "CRBA-jvp", crba_mvp_time, checksum);

        std::vector<T> Mx_full(static_cast<std::size_t>(nv));
        const double crba_full_time = articulus::benchmarks::time_host(
            [&] {
                articulus::crba(model, workspace, q.data(), M.data());
                simd_matvec(M.data(), da.data(), Mx_full.data(), nv);
                return static_cast<double>(Mx_full.empty() ? T(0) : Mx_full[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = articulus::benchmarks::checksum_entries(Mx_full);
        articulus::benchmarks::print_result(
            "CPU", 1, "compute", "CRBA+matvec", crba_full_time, checksum);

        double crba_max_difference = 0.0;
        for (int i = 0; i < nv; ++i) {
            const double difference
                = std::abs(static_cast<double>(Mx_jvp[static_cast<std::size_t>(i)])
                    - static_cast<double>(Mx_full[static_cast<std::size_t>(i)]));
            crba_max_difference = std::max(crba_max_difference, difference);
        }
        std::cout << "  speed-up (CRBA+matvec / crba_mvp) = " << std::fixed << std::setprecision(2)
                  << crba_full_time / crba_mvp_time
                  << "x, max |crba_mvp - (CRBA+matvec)| = " << std::scientific
                  << crba_max_difference << std::defaultfloat << '\n';

        // aba_jvp(): d(qddot) directly, without assembling ddq_dq/ddq_dv or a
        // dense Minv (for a mimic model, via a matrix-free solve against the
        // cluster ABA's own constraint-embedding factorization).
        std::vector<T> tau_aba(static_cast<std::size_t>(nv));
        std::vector<T> dtau(static_cast<std::size_t>(nv));
        for (int i = 0; i < nv; ++i) {
            tau_aba[static_cast<std::size_t>(i)] = uniform(rng);
            dtau[static_cast<std::size_t>(i)] = static_cast<T>(uniform(rng));
        }
        std::vector<T> qddot(static_cast<std::size_t>(nv));
        std::vector<T> dqddot_jvp(static_cast<std::size_t>(nv));
        const double aba_jvp_time = articulus::benchmarks::time_host(
            [&] {
                articulus::aba_jvp(model, workspace, jvp, q.data(), v.data(), tau_aba.data(),
                    dq.data(), dv.data(), dtau.data(), qddot.data(), dqddot_jvp.data());
                return static_cast<double>(dqddot_jvp.empty() ? T(0) : dqddot_jvp[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = articulus::benchmarks::checksum_entries(dqddot_jvp);
        articulus::benchmarks::print_result("CPU", 1, "compute", "ABA-jvp", aba_jvp_time, checksum);

        std::vector<T> ddq_dq(nv2);
        std::vector<T> ddq_dv(nv2);
        std::vector<T> Minv(nv2);
        std::vector<T> acc(static_cast<std::size_t>(nv));
        std::vector<T> y_ddq_dq(static_cast<std::size_t>(nv));
        std::vector<T> y_ddq_dv(static_cast<std::size_t>(nv));
        std::vector<T> y_minv(static_cast<std::size_t>(nv));
        std::vector<T> dqddot_full(static_cast<std::size_t>(nv));
        const double aba_full_time = articulus::benchmarks::time_host(
            [&] {
                articulus::aba_derivatives(model, workspace, derivatives, q.data(), v.data(),
                    tau_aba.data(), ddq_dq.data(), ddq_dv.data(), Minv.data(), acc.data());
                simd_matvec(ddq_dq.data(), dq.data(), y_ddq_dq.data(), nv);
                simd_matvec(ddq_dv.data(), dv.data(), y_ddq_dv.data(), nv);
                simd_matvec(Minv.data(), dtau.data(), y_minv.data(), nv);
                for (int i = 0; i < nv; ++i) {
                    dqddot_full[static_cast<std::size_t>(i)] = y_ddq_dq[static_cast<std::size_t>(i)]
                        + y_ddq_dv[static_cast<std::size_t>(i)]
                        + y_minv[static_cast<std::size_t>(i)];
                }
                return static_cast<double>(dqddot_full.empty() ? T(0) : dqddot_full[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = articulus::benchmarks::checksum_entries(dqddot_full);
        articulus::benchmarks::print_result(
            "CPU", 1, "compute", "full+matvec", aba_full_time, checksum);

        double aba_max_difference = 0.0;
        for (int i = 0; i < nv; ++i) {
            const double difference
                = std::abs(static_cast<double>(dqddot_jvp[static_cast<std::size_t>(i)])
                    - static_cast<double>(dqddot_full[static_cast<std::size_t>(i)]));
            aba_max_difference = std::max(aba_max_difference, difference);
        }
        std::cout << "  speed-up (full+matvec / aba_jvp) = " << std::fixed << std::setprecision(2)
                  << aba_full_time / aba_jvp_time
                  << "x, max |aba_jvp - (full+matvec)| = " << std::scientific << aba_max_difference
                  << std::defaultfloat << '\n';

        // crba_jvp(): M(q)^-1 . dtau directly, without
        // assembling the dense Minv -- the same comparison as CRBA-jvp
        // above, but for M^-1 instead of M.
        std::vector<T> Minv_x_jvp(static_cast<std::size_t>(nv));
        const double crba_jvp_time = articulus::benchmarks::time_host(
            [&] {
                articulus::crba_jvp(
                    model, workspace, jvp, q.data(), dtau.data(), Minv_x_jvp.data());
                return static_cast<double>(Minv_x_jvp.empty() ? T(0) : Minv_x_jvp[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = articulus::benchmarks::checksum_entries(Minv_x_jvp);
        articulus::benchmarks::print_result(
            "CPU", 1, "compute", "Minv-jvp", crba_jvp_time, checksum);

        std::vector<T> Minv_x_full(static_cast<std::size_t>(nv));
        const double minv_full_time = articulus::benchmarks::time_host(
            [&] {
                articulus::crba_derivatives(model, workspace, q.data(), Minv.data());
                simd_matvec(Minv.data(), dtau.data(), Minv_x_full.data(), nv);
                return static_cast<double>(Minv_x_full.empty() ? T(0) : Minv_x_full[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = articulus::benchmarks::checksum_entries(Minv_x_full);
        articulus::benchmarks::print_result(
            "CPU", 1, "compute", "Minv+matvec", minv_full_time, checksum);

        double minv_max_difference = 0.0;
        for (int i = 0; i < nv; ++i) {
            const double difference
                = std::abs(static_cast<double>(Minv_x_jvp[static_cast<std::size_t>(i)])
                    - static_cast<double>(Minv_x_full[static_cast<std::size_t>(i)]));
            minv_max_difference = std::max(minv_max_difference, difference);
        }
        std::cout << "  speed-up (Minv+matvec / crba_jvp) = " << std::fixed << std::setprecision(2)
                  << minv_full_time / crba_jvp_time
                  << "x, max |crba_jvp - (Minv+matvec)| = " << std::scientific
                  << minv_max_difference << std::defaultfloat << '\n';
    }

    // rnea_vjp()/aba_vjp() (one reverse tree pass on top of rnea()/aba() itself) against
    // assembling the full Jacobians and contracting them with the transposed matvec above.
    // Both compute the identical cotangent for the same (q, v, a, tau_bar) /
    // (q, v, tau, a_bar); the max difference printed below is a cheap sanity check that
    // this is a real comparison, not two unrelated timings.
    template <class T>
    void benchmark_vjp(
        const BenchmarkOptions& options, const articulus::Model<T>& model, std::string_view pose)
    {
        articulus::Workspace<T> workspace(model);
        articulus::VjpWorkspace<T> vjp(model);
        articulus::DerivativeWorkspace<T> derivatives(model);
        const int nv = model.nv();
        std::vector<T> q(static_cast<std::size_t>(model.nq()));
        std::vector<T> v(static_cast<std::size_t>(nv));
        std::vector<T> a(static_cast<std::size_t>(nv));
        articulus::BatchState<T> state(model, 1);
        articulus::benchmarks::fill_state(model, state, pose);
        for (int coordinate = 0; coordinate < model.nq(); ++coordinate) {
            q[static_cast<std::size_t>(coordinate)] = state.q_at(coordinate)[0];
        }
        for (int coordinate = 0; coordinate < nv; ++coordinate) {
            v[static_cast<std::size_t>(coordinate)] = state.v_at(coordinate)[0];
            a[static_cast<std::size_t>(coordinate)] = state.a_at(coordinate)[0];
        }

        std::mt19937_64 rng(0xa17eb1cdULL);
        std::uniform_real_distribution<double> uniform(-1.0, 1.0);
        std::vector<T> tau_bar(static_cast<std::size_t>(nv));
        for (int i = 0; i < nv; ++i) {
            tau_bar[static_cast<std::size_t>(i)] = static_cast<T>(uniform(rng));
        }

        std::vector<T> tau(static_cast<std::size_t>(nv));
        std::vector<T> q_bar_vjp(static_cast<std::size_t>(nv));
        std::vector<T> v_bar_vjp(static_cast<std::size_t>(nv));
        std::vector<T> a_bar_vjp(static_cast<std::size_t>(nv));
        double checksum = 0.0;
        const double rnea_vjp_time = articulus::benchmarks::time_host(
            [&] {
                articulus::rnea_vjp(model, workspace, vjp, q.data(), v.data(), a.data(),
                    tau_bar.data(), tau.data(), q_bar_vjp.data(), v_bar_vjp.data(),
                    a_bar_vjp.data());
                return static_cast<double>(q_bar_vjp.empty() ? T(0) : q_bar_vjp[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = articulus::benchmarks::checksum_entries(q_bar_vjp);
        articulus::benchmarks::print_result(
            "CPU", 1, "compute", "RNEA-vjp", rnea_vjp_time, checksum);

        const std::size_t nv2 = static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv);
        std::vector<T> dtau_dq(nv2);
        std::vector<T> dtau_dv(nv2);
        std::vector<T> M(nv2);
        std::vector<T> q_bar_full(static_cast<std::size_t>(nv));
        std::vector<T> v_bar_full(static_cast<std::size_t>(nv));
        std::vector<T> a_bar_full(static_cast<std::size_t>(nv));
        const double rnea_full_time = articulus::benchmarks::time_host(
            [&] {
                articulus::rnea_derivatives(model, workspace, derivatives, q.data(), v.data(),
                    a.data(), dtau_dq.data(), dtau_dv.data());
                articulus::crba(model, workspace, q.data(), M.data());
                simd_matvec_transpose(dtau_dq.data(), tau_bar.data(), q_bar_full.data(), nv);
                simd_matvec_transpose(dtau_dv.data(), tau_bar.data(), v_bar_full.data(), nv);
                simd_matvec_transpose(M.data(), tau_bar.data(), a_bar_full.data(), nv);
                return static_cast<double>(q_bar_full.empty() ? T(0) : q_bar_full[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = articulus::benchmarks::checksum_entries(q_bar_full);
        articulus::benchmarks::print_result(
            "CPU", 1, "compute", "full+matvec^T", rnea_full_time, checksum);

        double rnea_vjp_max_difference = 0.0;
        for (int i = 0; i < nv; ++i) {
            const double difference
                = std::max(std::abs(static_cast<double>(q_bar_vjp[static_cast<std::size_t>(i)])
                               - static_cast<double>(q_bar_full[static_cast<std::size_t>(i)])),
                    std::abs(static_cast<double>(v_bar_vjp[static_cast<std::size_t>(i)])
                        - static_cast<double>(v_bar_full[static_cast<std::size_t>(i)])));
            rnea_vjp_max_difference = std::max(rnea_vjp_max_difference, difference);
        }
        std::cout << "  speed-up (full+matvec^T / rnea_vjp) = " << std::fixed
                  << std::setprecision(2) << rnea_full_time / rnea_vjp_time
                  << "x, max |rnea_vjp - (full+matvec^T)| = " << std::scientific
                  << rnea_vjp_max_difference << std::defaultfloat << '\n';

        // aba_vjp(): (tau_bar, q_bar, v_bar) directly, without assembling
        // ddq_dq/ddq_dv or a dense Minv.
        std::vector<T> tau_aba(static_cast<std::size_t>(nv));
        std::vector<T> a_bar(static_cast<std::size_t>(nv));
        for (int i = 0; i < nv; ++i) {
            tau_aba[static_cast<std::size_t>(i)] = static_cast<T>(uniform(rng));
            a_bar[static_cast<std::size_t>(i)] = static_cast<T>(uniform(rng));
        }
        std::vector<T> qddot(static_cast<std::size_t>(nv));
        std::vector<T> tau_bar_vjp(static_cast<std::size_t>(nv));
        std::vector<T> q_bar2_vjp(static_cast<std::size_t>(nv));
        std::vector<T> v_bar2_vjp(static_cast<std::size_t>(nv));
        const double aba_vjp_time = articulus::benchmarks::time_host(
            [&] {
                articulus::aba_vjp(model, workspace, vjp, q.data(), v.data(), tau_aba.data(),
                    a_bar.data(), qddot.data(), tau_bar_vjp.data(), q_bar2_vjp.data(),
                    v_bar2_vjp.data());
                return static_cast<double>(q_bar2_vjp.empty() ? T(0) : q_bar2_vjp[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = articulus::benchmarks::checksum_entries(q_bar2_vjp);
        articulus::benchmarks::print_result("CPU", 1, "compute", "ABA-vjp", aba_vjp_time, checksum);

        std::vector<T> ddq_dq(nv2);
        std::vector<T> ddq_dv(nv2);
        std::vector<T> Minv(nv2);
        std::vector<T> acc(static_cast<std::size_t>(nv));
        std::vector<T> tau_bar2_full(static_cast<std::size_t>(nv));
        std::vector<T> q_bar2_full(static_cast<std::size_t>(nv));
        std::vector<T> v_bar2_full(static_cast<std::size_t>(nv));
        const double aba_full_time = articulus::benchmarks::time_host(
            [&] {
                articulus::aba_derivatives(model, workspace, derivatives, q.data(), v.data(),
                    tau_aba.data(), ddq_dq.data(), ddq_dv.data(), Minv.data(), acc.data());
                simd_matvec_transpose(ddq_dq.data(), a_bar.data(), q_bar2_full.data(), nv);
                simd_matvec_transpose(ddq_dv.data(), a_bar.data(), v_bar2_full.data(), nv);
                simd_matvec_transpose(Minv.data(), a_bar.data(), tau_bar2_full.data(), nv);
                return static_cast<double>(q_bar2_full.empty() ? T(0) : q_bar2_full[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = articulus::benchmarks::checksum_entries(q_bar2_full);
        articulus::benchmarks::print_result(
            "CPU", 1, "compute", "full+matvec^T", aba_full_time, checksum);

        double aba_vjp_max_difference = 0.0;
        for (int i = 0; i < nv; ++i) {
            const double difference
                = std::max(std::abs(static_cast<double>(tau_bar_vjp[static_cast<std::size_t>(i)])
                               - static_cast<double>(tau_bar2_full[static_cast<std::size_t>(i)])),
                    std::max(std::abs(static_cast<double>(q_bar2_vjp[static_cast<std::size_t>(i)])
                                 - static_cast<double>(q_bar2_full[static_cast<std::size_t>(i)])),
                        std::abs(static_cast<double>(v_bar2_vjp[static_cast<std::size_t>(i)])
                            - static_cast<double>(v_bar2_full[static_cast<std::size_t>(i)]))));
            aba_vjp_max_difference = std::max(aba_vjp_max_difference, difference);
        }
        std::cout << "  speed-up (full+matvec^T / aba_vjp) = " << std::fixed << std::setprecision(2)
                  << aba_full_time / aba_vjp_time
                  << "x, max |aba_vjp - (full+matvec^T)| = " << std::scientific
                  << aba_vjp_max_difference << std::defaultfloat << '\n';

        // crba_mvp_vjp()/crba_vjp() are the reverse-mode companions of crba_mvp()/
        // crba_jvp() themselves (M(q)x and M(q)^-1 x), not of RNEA/ABA's own dense
        // Jacobians -- no dense d M(q)/d q oracle exists in this library (the reason
        // their own correctness tests use finite differences instead of a dense
        // check; see crba_vjp.hpp). The fair "without crba_mvp_vjp/crba_vjp" baseline
        // for q_bar is therefore central finite differences of crba_mvp()/crba_jvp()
        // across every column of q (2 * nv calls); x_bar has a dense equivalent
        // (crba()'s M / crba_derivatives()'s Minv, since x_bar = M(q)^T . y_bar =
        // M(q) . y_bar by symmetry, and likewise for M^-1).
        const T eps = articulus::math::constants<T>::finite_difference_step;
        articulus::JvpWorkspace<T> fd_jvp(model);
        std::vector<T> dq_unit(static_cast<std::size_t>(nv), T(0));
        std::vector<T> q_plus(static_cast<std::size_t>(model.nq()));
        std::vector<T> q_minus(static_cast<std::size_t>(model.nq()));

        std::vector<T> x_mvp(static_cast<std::size_t>(nv));
        std::vector<T> y_bar_mvp(static_cast<std::size_t>(nv));
        for (int i = 0; i < nv; ++i) {
            x_mvp[static_cast<std::size_t>(i)] = static_cast<T>(uniform(rng));
            y_bar_mvp[static_cast<std::size_t>(i)] = static_cast<T>(uniform(rng));
        }
        std::vector<T> y_mvp(static_cast<std::size_t>(nv));
        std::vector<T> q_bar_mvp(static_cast<std::size_t>(nv));
        std::vector<T> x_bar_mvp(static_cast<std::size_t>(nv));
        const double crba_mvp_vjp_time = articulus::benchmarks::time_host(
            [&] {
                articulus::crba_mvp_vjp(model, workspace, vjp, q.data(), x_mvp.data(),
                    y_bar_mvp.data(), y_mvp.data(), q_bar_mvp.data(), x_bar_mvp.data());
                return static_cast<double>(q_bar_mvp.empty() ? T(0) : q_bar_mvp[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = articulus::benchmarks::checksum_entries(q_bar_mvp);
        articulus::benchmarks::print_result(
            "CPU", 1, "compute", "CRBA-mvp-vjp", crba_mvp_vjp_time, checksum);

        std::vector<T> x_bar_mvp_full(static_cast<std::size_t>(nv));
        std::vector<T> q_bar_mvp_full(static_cast<std::size_t>(nv));
        std::vector<T> Mx_plus(static_cast<std::size_t>(nv));
        std::vector<T> Mx_minus(static_cast<std::size_t>(nv));
        const double crba_mvp_vjp_full_time = articulus::benchmarks::time_host(
            [&] {
                articulus::crba(model, workspace, q.data(), M.data());
                simd_matvec(M.data(), y_bar_mvp.data(), x_bar_mvp_full.data(), nv);
                for (int i = 0; i < nv; ++i) {
                    dq_unit[static_cast<std::size_t>(i)] = T(1);
                    articulus::integrate(model, q.data(), dq_unit.data(), eps, q_plus.data());
                    articulus::integrate(model, q.data(), dq_unit.data(), -eps, q_minus.data());
                    articulus::crba_mvp(
                        model, workspace, fd_jvp, q_plus.data(), x_mvp.data(), Mx_plus.data());
                    articulus::crba_mvp(
                        model, workspace, fd_jvp, q_minus.data(), x_mvp.data(), Mx_minus.data());
                    T dot = T(0);
                    for (int j = 0; j < nv; ++j) {
                        dot += y_bar_mvp[static_cast<std::size_t>(j)]
                            * (Mx_plus[static_cast<std::size_t>(j)]
                                - Mx_minus[static_cast<std::size_t>(j)]);
                    }
                    q_bar_mvp_full[static_cast<std::size_t>(i)] = dot / (T(2) * eps);
                    dq_unit[static_cast<std::size_t>(i)] = T(0);
                }
                return static_cast<double>(q_bar_mvp_full.empty() ? T(0) : q_bar_mvp_full[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = articulus::benchmarks::checksum_entries(q_bar_mvp_full);
        articulus::benchmarks::print_result(
            "CPU", 1, "compute", "CRBA+FD(2nv)+matvec^T", crba_mvp_vjp_full_time, checksum);

        double crba_mvp_vjp_max_difference = 0.0;
        for (int i = 0; i < nv; ++i) {
            const double difference
                = std::max(std::abs(static_cast<double>(q_bar_mvp[static_cast<std::size_t>(i)])
                               - static_cast<double>(q_bar_mvp_full[static_cast<std::size_t>(i)])),
                    std::abs(static_cast<double>(x_bar_mvp[static_cast<std::size_t>(i)])
                        - static_cast<double>(x_bar_mvp_full[static_cast<std::size_t>(i)])));
            crba_mvp_vjp_max_difference = std::max(crba_mvp_vjp_max_difference, difference);
        }
        std::cout << "  speed-up (CRBA+FD(2nv)+matvec^T / crba_mvp_vjp) = " << std::fixed
                  << std::setprecision(2) << crba_mvp_vjp_full_time / crba_mvp_vjp_time
                  << "x, max |crba_mvp_vjp - (CRBA+FD(2nv)+matvec^T)| = " << std::scientific
                  << crba_mvp_vjp_max_difference << std::defaultfloat << '\n';

        // crba_vjp(): mirrors crba_mvp_vjp() above but for M(q)^-1 . x; x_bar's dense
        // equivalent is crba_derivatives()'s own Minv instead of crba()'s M, and the
        // FD baseline for q_bar perturbs crba_jvp() instead of crba_mvp().
        std::vector<T> x_jvp2(static_cast<std::size_t>(nv));
        std::vector<T> z_bar(static_cast<std::size_t>(nv));
        for (int i = 0; i < nv; ++i) {
            x_jvp2[static_cast<std::size_t>(i)] = static_cast<T>(uniform(rng));
            z_bar[static_cast<std::size_t>(i)] = static_cast<T>(uniform(rng));
        }
        std::vector<T> z_vjp(static_cast<std::size_t>(nv));
        std::vector<T> qz_bar_vjp(static_cast<std::size_t>(nv));
        std::vector<T> xz_bar_vjp(static_cast<std::size_t>(nv));
        const double crba_vjp_time = articulus::benchmarks::time_host(
            [&] {
                articulus::crba_vjp(model, workspace, vjp, q.data(), x_jvp2.data(), z_bar.data(),
                    z_vjp.data(), qz_bar_vjp.data(), xz_bar_vjp.data());
                return static_cast<double>(qz_bar_vjp.empty() ? T(0) : qz_bar_vjp[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = articulus::benchmarks::checksum_entries(qz_bar_vjp);
        articulus::benchmarks::print_result(
            "CPU", 1, "compute", "CRBA-vjp", crba_vjp_time, checksum);

        std::vector<T> xz_bar_full(static_cast<std::size_t>(nv));
        std::vector<T> qz_bar_full(static_cast<std::size_t>(nv));
        std::vector<T> z_plus(static_cast<std::size_t>(nv));
        std::vector<T> z_minus(static_cast<std::size_t>(nv));
        const double crba_vjp_full_time = articulus::benchmarks::time_host(
            [&] {
                articulus::crba_derivatives(model, workspace, q.data(), Minv.data());
                simd_matvec(Minv.data(), z_bar.data(), xz_bar_full.data(), nv);
                for (int i = 0; i < nv; ++i) {
                    dq_unit[static_cast<std::size_t>(i)] = T(1);
                    articulus::integrate(model, q.data(), dq_unit.data(), eps, q_plus.data());
                    articulus::integrate(model, q.data(), dq_unit.data(), -eps, q_minus.data());
                    articulus::crba_jvp(
                        model, workspace, fd_jvp, q_plus.data(), x_jvp2.data(), z_plus.data());
                    articulus::crba_jvp(
                        model, workspace, fd_jvp, q_minus.data(), x_jvp2.data(), z_minus.data());
                    T dot = T(0);
                    for (int j = 0; j < nv; ++j) {
                        dot += z_bar[static_cast<std::size_t>(j)]
                            * (z_plus[static_cast<std::size_t>(j)]
                                - z_minus[static_cast<std::size_t>(j)]);
                    }
                    qz_bar_full[static_cast<std::size_t>(i)] = dot / (T(2) * eps);
                    dq_unit[static_cast<std::size_t>(i)] = T(0);
                }
                return static_cast<double>(qz_bar_full.empty() ? T(0) : qz_bar_full[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = articulus::benchmarks::checksum_entries(qz_bar_full);
        articulus::benchmarks::print_result(
            "CPU", 1, "compute", "Minv+FD(2nv)+matvec^T", crba_vjp_full_time, checksum);

        double crba_vjp_max_difference = 0.0;
        for (int i = 0; i < nv; ++i) {
            const double difference
                = std::max(std::abs(static_cast<double>(qz_bar_vjp[static_cast<std::size_t>(i)])
                               - static_cast<double>(qz_bar_full[static_cast<std::size_t>(i)])),
                    std::abs(static_cast<double>(xz_bar_vjp[static_cast<std::size_t>(i)])
                        - static_cast<double>(xz_bar_full[static_cast<std::size_t>(i)])));
            crba_vjp_max_difference = std::max(crba_vjp_max_difference, difference);
        }
        std::cout << "  speed-up (Minv+FD(2nv)+matvec^T / crba_vjp) = " << std::fixed
                  << std::setprecision(2) << crba_vjp_full_time / crba_vjp_time
                  << "x, max |crba_vjp - (Minv+FD(2nv)+matvec^T)| = " << std::scientific
                  << crba_vjp_max_difference << std::defaultfloat << '\n';
    }

    // Same four comparisons as benchmark_jvp() above, but batched: Width independent
    // robots per pack, options.robots robots total. The dense alternative also runs on
    // the SIMD backend (simd::rnea_derivatives/aba_derivatives/crba/crba_derivatives),
    // so the comparison isolates the JVP-vs-dense-Jacobian question from any scalar-vs-SIMD
    // question.
    template <class T, int Width>
    void benchmark_simd_jvp(
        const BenchmarkOptions& options, const articulus::Model<T>& model, std::string_view pose)
    {
        articulus::BatchState<T> source(model, options.robots);
        articulus::benchmarks::fill_state(model, source, pose);
        articulus::simd::Workspace<T, Width> workspace(model, options.robots, options.threads);
        const int nv = model.nv();
        const int robots = options.robots;
        const std::size_t nv_count = static_cast<std::size_t>(nv) * robots;
        const std::size_t nv2_count = nv_count * static_cast<std::size_t>(nv);

        std::mt19937_64 rng(0xa17eb1cdULL);
        std::uniform_real_distribution<double> uniform(-1.0, 1.0);
        std::vector<T> dq(nv_count), dv(nv_count), da(nv_count), dtau(nv_count), x(nv_count),
            tau_aba(nv_count);
        for (std::size_t i = 0; i < nv_count; ++i) {
            dq[i] = static_cast<T>(uniform(rng));
            dv[i] = static_cast<T>(uniform(rng));
            da[i] = static_cast<T>(uniform(rng));
            dtau[i] = static_cast<T>(uniform(rng));
            x[i] = static_cast<T>(uniform(rng));
            tau_aba[i] = static_cast<T>(uniform(rng));
        }

        // Robot 0's whole output (entries are strided by the robot count), matching
        // benchmark_simd_derivatives()'s own checksum convention.
        const auto robot0 = [&](const std::vector<T>& values) {
            return articulus::benchmarks::checksum_entries(
                values.data(), static_cast<std::size_t>(nv), static_cast<std::size_t>(robots));
        };
        const auto max_difference = [&](const std::vector<T>& a_values, const std::vector<T>& b) {
            double result = 0.0;
            for (std::size_t i = 0; i < nv_count; ++i) {
                result = std::max(
                    result, std::abs(static_cast<double>(a_values[i]) - static_cast<double>(b[i])));
            }
            return result;
        };

        double checksum = 0.0;

        // RNEA-jvp vs rnea_derivatives()+crba()+matvec.
        std::vector<T> tau_jvp(nv_count), dtau_jvp(nv_count);
        const double rnea_jvp_time = articulus::benchmarks::time_host(
            [&] {
                articulus::simd::rnea_jvp(model, workspace, source.q.data(), source.v.data(),
                    source.a.data(), dq.data(), dv.data(), da.data(), tau_jvp.data(),
                    dtau_jvp.data());
                return static_cast<double>(dtau_jvp.empty() ? T(0) : dtau_jvp[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = robot0(dtau_jvp);
        articulus::benchmarks::print_result(
            "SIMD", robots, "compute", "RNEA-jvp", rnea_jvp_time, checksum);

        std::vector<T> dtau_dq(nv2_count), dtau_dv(nv2_count), M(nv2_count);
        std::vector<T> y_dq(nv_count), y_dv(nv_count), y_da(nv_count), dtau_full(nv_count);
        const double rnea_full_time = articulus::benchmarks::time_host(
            [&] {
                articulus::simd::rnea_derivatives(model, workspace, source.q.data(),
                    source.v.data(), source.a.data(), dtau_dq.data(), dtau_dv.data());
                articulus::simd::crba(model, workspace, source.q.data(), M.data());
                batched_matvec<T, Width>(dtau_dq.data(), dq.data(), y_dq.data(), nv, robots);
                batched_matvec<T, Width>(dtau_dv.data(), dv.data(), y_dv.data(), nv, robots);
                batched_matvec<T, Width>(M.data(), da.data(), y_da.data(), nv, robots);
                for (std::size_t i = 0; i < nv_count; ++i) {
                    dtau_full[i] = y_dq[i] + y_dv[i] + y_da[i];
                }
                return static_cast<double>(dtau_full.empty() ? T(0) : dtau_full[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = robot0(dtau_full);
        articulus::benchmarks::print_result(
            "SIMD", robots, "compute", "full+matvec", rnea_full_time, checksum);
        std::cout << "  speed-up (full+matvec / rnea_jvp) = " << std::fixed << std::setprecision(2)
                  << rnea_full_time / rnea_jvp_time
                  << "x, max |rnea_jvp - (full+matvec)| = " << std::scientific
                  << max_difference(dtau_jvp, dtau_full) << std::defaultfloat << '\n';

        // CRBA-jvp vs crba()+matvec.
        std::vector<T> Mx_jvp(nv_count);
        const double crba_mvp_time = articulus::benchmarks::time_host(
            [&] {
                articulus::simd::crba_mvp(
                    model, workspace, source.q.data(), da.data(), Mx_jvp.data());
                return static_cast<double>(Mx_jvp.empty() ? T(0) : Mx_jvp[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = robot0(Mx_jvp);
        articulus::benchmarks::print_result(
            "SIMD", robots, "compute", "CRBA-jvp", crba_mvp_time, checksum);

        std::vector<T> Mx_full(nv_count);
        const double crba_full_time = articulus::benchmarks::time_host(
            [&] {
                articulus::simd::crba(model, workspace, source.q.data(), M.data());
                batched_matvec<T, Width>(M.data(), da.data(), Mx_full.data(), nv, robots);
                return static_cast<double>(Mx_full.empty() ? T(0) : Mx_full[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = robot0(Mx_full);
        articulus::benchmarks::print_result(
            "SIMD", robots, "compute", "CRBA+matvec", crba_full_time, checksum);
        std::cout << "  speed-up (CRBA+matvec / crba_mvp) = " << std::fixed << std::setprecision(2)
                  << crba_full_time / crba_mvp_time
                  << "x, max |crba_mvp - (CRBA+matvec)| = " << std::scientific
                  << max_difference(Mx_jvp, Mx_full) << std::defaultfloat << '\n';

        // ABA-jvp vs aba_derivatives()+matvec.
        std::vector<T> qddot(nv_count), dqddot_jvp(nv_count);
        const double aba_jvp_time = articulus::benchmarks::time_host(
            [&] {
                articulus::simd::aba_jvp(model, workspace, source.q.data(), source.v.data(),
                    tau_aba.data(), dq.data(), dv.data(), dtau.data(), qddot.data(),
                    dqddot_jvp.data());
                return static_cast<double>(dqddot_jvp.empty() ? T(0) : dqddot_jvp[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = robot0(dqddot_jvp);
        articulus::benchmarks::print_result(
            "SIMD", robots, "compute", "ABA-jvp", aba_jvp_time, checksum);

        std::vector<T> ddq_dq(nv2_count), ddq_dv(nv2_count), Minv(nv2_count), acc(nv_count);
        std::vector<T> y_ddq_dq(nv_count), y_ddq_dv(nv_count), y_minv(nv_count),
            dqddot_full(nv_count);
        const double aba_full_time = articulus::benchmarks::time_host(
            [&] {
                articulus::simd::aba_derivatives(model, workspace, source.q.data(), source.v.data(),
                    tau_aba.data(), ddq_dq.data(), ddq_dv.data(), Minv.data(), acc.data());
                batched_matvec<T, Width>(ddq_dq.data(), dq.data(), y_ddq_dq.data(), nv, robots);
                batched_matvec<T, Width>(ddq_dv.data(), dv.data(), y_ddq_dv.data(), nv, robots);
                batched_matvec<T, Width>(Minv.data(), dtau.data(), y_minv.data(), nv, robots);
                for (std::size_t i = 0; i < nv_count; ++i) {
                    dqddot_full[i] = y_ddq_dq[i] + y_ddq_dv[i] + y_minv[i];
                }
                return static_cast<double>(dqddot_full.empty() ? T(0) : dqddot_full[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = robot0(dqddot_full);
        articulus::benchmarks::print_result(
            "SIMD", robots, "compute", "full+matvec", aba_full_time, checksum);
        std::cout << "  speed-up (full+matvec / aba_jvp) = " << std::fixed << std::setprecision(2)
                  << aba_full_time / aba_jvp_time
                  << "x, max |aba_jvp - (full+matvec)| = " << std::scientific
                  << max_difference(dqddot_jvp, dqddot_full) << std::defaultfloat << '\n';

        // Minv-jvp vs crba_derivatives()+matvec.
        std::vector<T> Minv_x_jvp(nv_count);
        const double crba_jvp_time = articulus::benchmarks::time_host(
            [&] {
                articulus::simd::crba_jvp(
                    model, workspace, source.q.data(), dtau.data(), Minv_x_jvp.data());
                return static_cast<double>(Minv_x_jvp.empty() ? T(0) : Minv_x_jvp[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = robot0(Minv_x_jvp);
        articulus::benchmarks::print_result(
            "SIMD", robots, "compute", "Minv-jvp", crba_jvp_time, checksum);

        std::vector<T> Minv_x_full(nv_count);
        const double minv_full_time = articulus::benchmarks::time_host(
            [&] {
                articulus::simd::crba_derivatives(model, workspace, source.q.data(), Minv.data());
                batched_matvec<T, Width>(Minv.data(), dtau.data(), Minv_x_full.data(), nv, robots);
                return static_cast<double>(Minv_x_full.empty() ? T(0) : Minv_x_full[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = robot0(Minv_x_full);
        articulus::benchmarks::print_result(
            "SIMD", robots, "compute", "Minv+matvec", minv_full_time, checksum);
        std::cout << "  speed-up (Minv+matvec / crba_jvp) = " << std::fixed << std::setprecision(2)
                  << minv_full_time / crba_jvp_time
                  << "x, max |crba_jvp - (Minv+matvec)| = " << std::scientific
                  << max_difference(Minv_x_jvp, Minv_x_full) << std::defaultfloat << '\n';
    }

    // Same two comparisons as benchmark_vjp() above, but batched: Width independent
    // robots per pack, options.robots robots total. The dense alternative also runs on
    // the SIMD backend, so the comparison isolates the VJP-vs-dense-Jacobian question
    // from any scalar-vs-SIMD question.
    template <class T, int Width>
    void benchmark_simd_vjp(
        const BenchmarkOptions& options, const articulus::Model<T>& model, std::string_view pose)
    {
        articulus::BatchState<T> source(model, options.robots);
        articulus::benchmarks::fill_state(model, source, pose);
        articulus::simd::Workspace<T, Width> workspace(model, options.robots, options.threads);
        const int nv = model.nv();
        const int robots = options.robots;
        const std::size_t nv_count = static_cast<std::size_t>(nv) * robots;
        const std::size_t nv2_count = nv_count * static_cast<std::size_t>(nv);

        std::mt19937_64 rng(0xa17eb1cdULL);
        std::uniform_real_distribution<double> uniform(-1.0, 1.0);
        std::vector<T> tau_bar(nv_count), a_bar(nv_count), tau_aba(nv_count);
        for (std::size_t i = 0; i < nv_count; ++i) {
            tau_bar[i] = static_cast<T>(uniform(rng));
            a_bar[i] = static_cast<T>(uniform(rng));
            tau_aba[i] = static_cast<T>(uniform(rng));
        }

        const auto robot0 = [&](const std::vector<T>& values) {
            return articulus::benchmarks::checksum_entries(
                values.data(), static_cast<std::size_t>(nv), static_cast<std::size_t>(robots));
        };
        const auto max_difference = [&](const std::vector<T>& a_values, const std::vector<T>& b) {
            double result = 0.0;
            for (std::size_t i = 0; i < nv_count; ++i) {
                result = std::max(
                    result, std::abs(static_cast<double>(a_values[i]) - static_cast<double>(b[i])));
            }
            return result;
        };

        double checksum = 0.0;

        // RNEA-vjp vs rnea_derivatives()+crba()+matvec^T.
        std::vector<T> tau(nv_count), q_bar_vjp(nv_count), v_bar_vjp(nv_count), a_bar_vjp(nv_count);
        const double rnea_vjp_time = articulus::benchmarks::time_host(
            [&] {
                articulus::simd::rnea_vjp(model, workspace, source.q.data(), source.v.data(),
                    source.a.data(), tau_bar.data(), tau.data(), q_bar_vjp.data(), v_bar_vjp.data(),
                    a_bar_vjp.data());
                return static_cast<double>(q_bar_vjp.empty() ? T(0) : q_bar_vjp[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = robot0(q_bar_vjp);
        articulus::benchmarks::print_result(
            "SIMD", robots, "compute", "RNEA-vjp", rnea_vjp_time, checksum);

        std::vector<T> dtau_dq(nv2_count), dtau_dv(nv2_count), M(nv2_count);
        std::vector<T> q_bar_full(nv_count), v_bar_full(nv_count), a_bar_full(nv_count);
        const double rnea_full_time = articulus::benchmarks::time_host(
            [&] {
                articulus::simd::rnea_derivatives(model, workspace, source.q.data(),
                    source.v.data(), source.a.data(), dtau_dq.data(), dtau_dv.data());
                articulus::simd::crba(model, workspace, source.q.data(), M.data());
                batched_matvec_transpose<T, Width>(
                    dtau_dq.data(), tau_bar.data(), q_bar_full.data(), nv, robots);
                batched_matvec_transpose<T, Width>(
                    dtau_dv.data(), tau_bar.data(), v_bar_full.data(), nv, robots);
                batched_matvec_transpose<T, Width>(
                    M.data(), tau_bar.data(), a_bar_full.data(), nv, robots);
                return static_cast<double>(q_bar_full.empty() ? T(0) : q_bar_full[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = robot0(q_bar_full);
        articulus::benchmarks::print_result(
            "SIMD", robots, "compute", "full+matvec^T", rnea_full_time, checksum);
        std::cout << "  speed-up (full+matvec^T / rnea_vjp) = " << std::fixed
                  << std::setprecision(2) << rnea_full_time / rnea_vjp_time
                  << "x, max |rnea_vjp - (full+matvec^T)| = " << std::scientific
                  << std::max(max_difference(q_bar_vjp, q_bar_full),
                         max_difference(v_bar_vjp, v_bar_full))
                  << std::defaultfloat << '\n';

        // ABA-vjp vs aba_derivatives()+matvec^T.
        std::vector<T> qddot(nv_count), tau_bar_vjp(nv_count), q_bar2_vjp(nv_count),
            v_bar2_vjp(nv_count);
        const double aba_vjp_time = articulus::benchmarks::time_host(
            [&] {
                articulus::simd::aba_vjp(model, workspace, source.q.data(), source.v.data(),
                    tau_aba.data(), a_bar.data(), qddot.data(), tau_bar_vjp.data(),
                    q_bar2_vjp.data(), v_bar2_vjp.data());
                return static_cast<double>(q_bar2_vjp.empty() ? T(0) : q_bar2_vjp[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = robot0(q_bar2_vjp);
        articulus::benchmarks::print_result(
            "SIMD", robots, "compute", "ABA-vjp", aba_vjp_time, checksum);

        std::vector<T> ddq_dq(nv2_count), ddq_dv(nv2_count), Minv(nv2_count), acc(nv_count);
        std::vector<T> tau_bar2_full(nv_count), q_bar2_full(nv_count), v_bar2_full(nv_count);
        const double aba_full_time = articulus::benchmarks::time_host(
            [&] {
                articulus::simd::aba_derivatives(model, workspace, source.q.data(), source.v.data(),
                    tau_aba.data(), ddq_dq.data(), ddq_dv.data(), Minv.data(), acc.data());
                batched_matvec_transpose<T, Width>(
                    ddq_dq.data(), a_bar.data(), q_bar2_full.data(), nv, robots);
                batched_matvec_transpose<T, Width>(
                    ddq_dv.data(), a_bar.data(), v_bar2_full.data(), nv, robots);
                batched_matvec_transpose<T, Width>(
                    Minv.data(), a_bar.data(), tau_bar2_full.data(), nv, robots);
                return static_cast<double>(q_bar2_full.empty() ? T(0) : q_bar2_full[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = robot0(q_bar2_full);
        articulus::benchmarks::print_result(
            "SIMD", robots, "compute", "full+matvec^T", aba_full_time, checksum);
        std::cout << "  speed-up (full+matvec^T / aba_vjp) = " << std::fixed << std::setprecision(2)
                  << aba_full_time / aba_vjp_time
                  << "x, max |aba_vjp - (full+matvec^T)| = " << std::scientific
                  << std::max(max_difference(tau_bar_vjp, tau_bar2_full),
                         std::max(max_difference(q_bar2_vjp, q_bar2_full),
                             max_difference(v_bar2_vjp, v_bar2_full)))
                  << std::defaultfloat << '\n';

        // crba_mvp_vjp()/crba_vjp(), batched: same FD-vs-dense-M comparison as
        // benchmark_vjp()'s own crba_mvp_vjp/crba_vjp section, run for every robot.
        const T eps = articulus::math::constants<T>::finite_difference_step;
        std::vector<T> dq_unit(nv_count, T(0));
        std::vector<T> q_plus(static_cast<std::size_t>(model.nq()) * robots);
        std::vector<T> q_minus(static_cast<std::size_t>(model.nq()) * robots);

        std::vector<T> x_mvp(nv_count), y_bar_mvp(nv_count);
        for (std::size_t i = 0; i < nv_count; ++i) {
            x_mvp[i] = static_cast<T>(uniform(rng));
            y_bar_mvp[i] = static_cast<T>(uniform(rng));
        }
        std::vector<T> y_mvp(nv_count), q_bar_mvp(nv_count), x_bar_mvp(nv_count);
        const double crba_mvp_vjp_time = articulus::benchmarks::time_host(
            [&] {
                articulus::simd::crba_mvp_vjp(model, workspace, source.q.data(), x_mvp.data(),
                    y_bar_mvp.data(), y_mvp.data(), q_bar_mvp.data(), x_bar_mvp.data());
                return static_cast<double>(q_bar_mvp.empty() ? T(0) : q_bar_mvp[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = robot0(q_bar_mvp);
        articulus::benchmarks::print_result(
            "SIMD", robots, "compute", "CRBA-mvp-vjp", crba_mvp_vjp_time, checksum);

        std::vector<T> x_bar_mvp_full(nv_count), q_bar_mvp_full(nv_count);
        std::vector<T> Mx_plus(nv_count), Mx_minus(nv_count);
        const double crba_mvp_vjp_full_time = articulus::benchmarks::time_host(
            [&] {
                articulus::simd::crba(model, workspace, source.q.data(), M.data());
                batched_matvec<T, Width>(
                    M.data(), y_bar_mvp.data(), x_bar_mvp_full.data(), nv, robots);
                for (int i = 0; i < nv; ++i) {
                    for (int r = 0; r < robots; ++r) {
                        dq_unit[static_cast<std::size_t>(i) * robots + r] = T(1);
                    }
                    articulus::simd::integrate(
                        model, workspace, source.q.data(), dq_unit.data(), eps, q_plus.data());
                    articulus::simd::integrate(
                        model, workspace, source.q.data(), dq_unit.data(), -eps, q_minus.data());
                    articulus::simd::crba_mvp(
                        model, workspace, q_plus.data(), x_mvp.data(), Mx_plus.data());
                    articulus::simd::crba_mvp(
                        model, workspace, q_minus.data(), x_mvp.data(), Mx_minus.data());
                    for (int r = 0; r < robots; ++r) {
                        T dot = T(0);
                        for (int j = 0; j < nv; ++j) {
                            const std::size_t idx = static_cast<std::size_t>(j) * robots + r;
                            dot += y_bar_mvp[idx] * (Mx_plus[idx] - Mx_minus[idx]);
                        }
                        q_bar_mvp_full[static_cast<std::size_t>(i) * robots + r]
                            = dot / (T(2) * eps);
                    }
                    for (int r = 0; r < robots; ++r) {
                        dq_unit[static_cast<std::size_t>(i) * robots + r] = T(0);
                    }
                }
                return static_cast<double>(q_bar_mvp_full.empty() ? T(0) : q_bar_mvp_full[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = robot0(q_bar_mvp_full);
        articulus::benchmarks::print_result(
            "SIMD", robots, "compute", "CRBA+FD(2nv)+matvec^T", crba_mvp_vjp_full_time, checksum);
        std::cout << "  speed-up (CRBA+FD(2nv)+matvec^T / crba_mvp_vjp) = " << std::fixed
                  << std::setprecision(2) << crba_mvp_vjp_full_time / crba_mvp_vjp_time
                  << "x, max |crba_mvp_vjp - (CRBA+FD(2nv)+matvec^T)| = " << std::scientific
                  << std::max(max_difference(q_bar_mvp, q_bar_mvp_full),
                         max_difference(x_bar_mvp, x_bar_mvp_full))
                  << std::defaultfloat << '\n';

        // crba_vjp(), batched: mirrors crba_mvp_vjp above but for M(q)^-1 . x.
        std::vector<T> x_jvp2(nv_count), z_bar(nv_count);
        for (std::size_t i = 0; i < nv_count; ++i) {
            x_jvp2[i] = static_cast<T>(uniform(rng));
            z_bar[i] = static_cast<T>(uniform(rng));
        }
        std::vector<T> z_vjp(nv_count), qz_bar_vjp(nv_count), xz_bar_vjp(nv_count);
        const double crba_vjp_time = articulus::benchmarks::time_host(
            [&] {
                articulus::simd::crba_vjp(model, workspace, source.q.data(), x_jvp2.data(),
                    z_bar.data(), z_vjp.data(), qz_bar_vjp.data(), xz_bar_vjp.data());
                return static_cast<double>(qz_bar_vjp.empty() ? T(0) : qz_bar_vjp[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = robot0(qz_bar_vjp);
        articulus::benchmarks::print_result(
            "SIMD", robots, "compute", "CRBA-vjp", crba_vjp_time, checksum);

        std::vector<T> xz_bar_full(nv_count), qz_bar_full(nv_count);
        std::vector<T> z_plus(nv_count), z_minus(nv_count);
        const double crba_vjp_full_time = articulus::benchmarks::time_host(
            [&] {
                articulus::simd::crba_derivatives(model, workspace, source.q.data(), Minv.data());
                batched_matvec<T, Width>(Minv.data(), z_bar.data(), xz_bar_full.data(), nv, robots);
                for (int i = 0; i < nv; ++i) {
                    for (int r = 0; r < robots; ++r) {
                        dq_unit[static_cast<std::size_t>(i) * robots + r] = T(1);
                    }
                    articulus::simd::integrate(
                        model, workspace, source.q.data(), dq_unit.data(), eps, q_plus.data());
                    articulus::simd::integrate(
                        model, workspace, source.q.data(), dq_unit.data(), -eps, q_minus.data());
                    articulus::simd::crba_jvp(
                        model, workspace, q_plus.data(), x_jvp2.data(), z_plus.data());
                    articulus::simd::crba_jvp(
                        model, workspace, q_minus.data(), x_jvp2.data(), z_minus.data());
                    for (int r = 0; r < robots; ++r) {
                        T dot = T(0);
                        for (int j = 0; j < nv; ++j) {
                            const std::size_t idx = static_cast<std::size_t>(j) * robots + r;
                            dot += z_bar[idx] * (z_plus[idx] - z_minus[idx]);
                        }
                        qz_bar_full[static_cast<std::size_t>(i) * robots + r] = dot / (T(2) * eps);
                    }
                    for (int r = 0; r < robots; ++r) {
                        dq_unit[static_cast<std::size_t>(i) * robots + r] = T(0);
                    }
                }
                return static_cast<double>(qz_bar_full.empty() ? T(0) : qz_bar_full[0]);
            },
            options.warmup, options.iterations, checksum);
        checksum = robot0(qz_bar_full);
        articulus::benchmarks::print_result(
            "SIMD", robots, "compute", "Minv+FD(2nv)+matvec^T", crba_vjp_full_time, checksum);
        std::cout << "  speed-up (Minv+FD(2nv)+matvec^T / crba_vjp) = " << std::fixed
                  << std::setprecision(2) << crba_vjp_full_time / crba_vjp_time
                  << "x, max |crba_vjp - (Minv+FD(2nv)+matvec^T)| = " << std::scientific
                  << std::max(max_difference(qz_bar_vjp, qz_bar_full),
                         max_difference(xz_bar_vjp, xz_bar_full))
                  << std::defaultfloat << '\n';
    }

    template <class T> void run_arm_precision(const BenchmarkOptions& options)
    {
        const auto model = articulus::benchmarks::make_arm_model<T>();
        for (const std::string_view pose : articulus::benchmarks::selected_poses(options, false)) {
            articulus::benchmarks::print_model_header("Articulus 7-DoF arm", model, pose);
            benchmark_jvp(options, model, pose);
            benchmark_simd_jvp<T, articulus::simd::native_width_v<T>>(options, model, pose);
            benchmark_vjp(options, model, pose);
            benchmark_simd_vjp<T, articulus::simd::native_width_v<T>>(options, model, pose);
        }
    }

    template <class T>
    void run_urdf_asset_precision(
        const BenchmarkOptions& options, const articulus::benchmarks::UrdfAsset& asset)
    {
#if defined(ARTICULUS_BENCHMARK_HAS_URDF)
        const auto model = articulus::benchmarks::load_urdf_asset_as<T>(
            asset, options.merge_fixed_joints, options.free_floating_base, options.constrain_mimic);
        const std::string label = "Articulus " + std::string(asset.name);
        for (const std::string_view pose :
            articulus::benchmarks::selected_poses(options, asset.name == "go2")) {
            articulus::benchmarks::print_model_header(label.c_str(), model, pose);
            benchmark_jvp(options, model, pose);
            benchmark_simd_jvp<T, articulus::simd::native_width_v<T>>(options, model, pose);
            benchmark_vjp(options, model, pose);
            benchmark_simd_vjp<T, articulus::simd::native_width_v<T>>(options, model, pose);
        }
#else
        throw std::runtime_error(
            "URDF benchmark is unavailable; configure with ARTICULUS_BUILD_URDF=ON");
#endif
    }

    void run_arm(const BenchmarkOptions& options)
    {
        articulus::benchmarks::dispatch_precision(options, [&](auto tag) {
            using T = typename decltype(tag)::type;
            run_arm_precision<T>(options);
        });
    }

    void run_urdf_asset(
        const BenchmarkOptions& options, const articulus::benchmarks::UrdfAsset& asset)
    {
        articulus::benchmarks::dispatch_precision(options, [&](auto tag) {
            using T = typename decltype(tag)::type;
            run_urdf_asset_precision<T>(options, asset);
        });
    }

} // namespace

int main(int argc, char** argv)
{
    try {
        const BenchmarkOptions options = articulus::benchmarks::parse_options(argc, argv);
        if (articulus::benchmarks::requests_arm(options)) {
            run_arm(options);
        }
        for (const auto& asset : articulus::benchmarks::urdf_assets) {
            if (!articulus::benchmarks::requests_model(options, asset.name)) {
                continue;
            }
#if defined(ARTICULUS_BENCHMARK_HAS_URDF)
            run_urdf_asset(options, asset);
#else
            if (options.model == asset.name) {
                throw std::runtime_error(
                    "URDF benchmark is unavailable; configure with ARTICULUS_BUILD_URDF=ON");
            }
#endif
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
