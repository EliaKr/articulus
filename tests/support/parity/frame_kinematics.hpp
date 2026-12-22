#pragma once

// Scalar oracles and parity runners for batched frame kinematics, frame/body/multi-body
// Jacobians, and frame acceleration derivatives (shared by SIMD and CUDA).

#include <articulus/algorithm/frame_kinematics_derivatives.hpp>
#include <articulus/articulus.hpp>

#include <cstddef>
#include <string>
#include <vector>

#include "../assertions.hpp"
#include "../frame_kinematics_cases.hpp"

namespace articulus_test::parity
{

    template <class T>
    inline std::vector<T> make_jacobian_cotangent(std::size_t count, std::size_t mod, T shift)
    {
        std::vector<T> bar(count);
        for (std::size_t i = 0; i < count; ++i) {
            bar[i] = T(0.1) * T(i % mod) - shift;
        }
        return bar;
    }

    template <class T> struct FrameJacobianOracle
    {
        std::vector<T> J, dJ, q_bar;

        FrameJacobianOracle(const articulus::Model<T>& model,
            const frame_kinematics_cases::Inputs<T>& in, int batch_size, int frame,
            const std::vector<T>& bar)
        {
            const std::size_t nq = static_cast<std::size_t>(model.nq());
            const std::size_t nv = static_cast<std::size_t>(model.nv());
            const std::size_t stride = nv * 6;
            J.resize(stride * static_cast<std::size_t>(batch_size));
            dJ.resize(stride * static_cast<std::size_t>(batch_size));
            q_bar.resize(nv * static_cast<std::size_t>(batch_size));
            articulus::Workspace<T> scalar(model);
            for (int robot = 0; robot < batch_size; ++robot) {
                const std::size_t r = static_cast<std::size_t>(robot);
                articulus::frame_jacobian_jvp(model, scalar, in.q.data() + r * nq,
                    in.dq.data() + r * nv, frame, J.data() + r * stride, dJ.data() + r * stride);
                articulus::frame_jacobian_vjp(model, scalar, in.q.data() + r * nq, frame,
                    bar.data() + r * stride, q_bar.data() + r * nv);
            }
        }

        static void compute_expressed(const articulus::Model<T>& model,
            const frame_kinematics_cases::Inputs<T>& in, int batch_size, int frame,
            articulus::ReferenceFrame reference, std::vector<T>& expected_J,
            std::vector<T>& expected_dJ)
        {
            const std::size_t nq = static_cast<std::size_t>(model.nq());
            const std::size_t nv = static_cast<std::size_t>(model.nv());
            const std::size_t stride = nv * 6;
            expected_J.resize(stride * static_cast<std::size_t>(batch_size));
            expected_dJ.resize(stride * static_cast<std::size_t>(batch_size));
            articulus::Workspace<T> scalar(model);
            for (int robot = 0; robot < batch_size; ++robot) {
                const std::size_t r = static_cast<std::size_t>(robot);
                articulus::frame_jacobian_jvp(model, scalar, in.q.data() + r * nq,
                    in.dq.data() + r * nv, frame, expected_J.data() + r * stride,
                    expected_dJ.data() + r * stride, reference);
            }
        }

        void verify(const std::vector<T>& actual_J, const std::vector<T>& actual_dJ,
            const std::vector<T>& actual_q_bar, T tolerance, const std::string& prefix) const
        {
            verify_vector_near(actual_J, J, tolerance, prefix + " Jacobian");
            verify_vector_near(actual_dJ, dJ, tolerance, prefix + " Jacobian tangent");
            verify_vector_near(actual_q_bar, q_bar, tolerance, prefix + " Jacobian cotangent");
        }
    };

    template <class T> struct BodyJacobianOracle
    {
        std::vector<T> J, dJ, q_bar;

        BodyJacobianOracle(const articulus::Model<T>& model,
            const frame_kinematics_cases::Inputs<T>& in, int batch_size, int body,
            const std::vector<T>& bar)
        {
            const std::size_t nq = static_cast<std::size_t>(model.nq());
            const std::size_t nv = static_cast<std::size_t>(model.nv());
            const std::size_t stride = nv * 6;
            J.resize(stride * static_cast<std::size_t>(batch_size));
            dJ.resize(stride * static_cast<std::size_t>(batch_size));
            q_bar.resize(nv * static_cast<std::size_t>(batch_size));
            articulus::Workspace<T> scalar(model);
            for (int robot = 0; robot < batch_size; ++robot) {
                const std::size_t r = static_cast<std::size_t>(robot);
                articulus::body_jacobian_jvp(model, scalar, in.q.data() + r * nq,
                    in.dq.data() + r * nv, body, J.data() + r * stride, dJ.data() + r * stride);
                articulus::body_jacobian_vjp(model, scalar, in.q.data() + r * nq, body,
                    bar.data() + r * stride, q_bar.data() + r * nv);
            }
        }

        void verify(const std::vector<T>& actual_J, const std::vector<T>& actual_dJ,
            const std::vector<T>& actual_q_bar, T tolerance, const std::string& prefix) const
        {
            verify_vector_near(actual_J, J, tolerance, prefix + " body Jacobian");
            verify_vector_near(actual_dJ, dJ, tolerance, prefix + " body Jacobian tangent");
            verify_vector_near(actual_q_bar, q_bar, tolerance, prefix + " body Jacobian cotangent");
        }
    };

    template <class T> struct MultiBodyJacobianOracle
    {
        std::vector<T> J, dJ, q_bar;

        MultiBodyJacobianOracle(const articulus::Model<T>& model,
            const frame_kinematics_cases::Inputs<T>& in, int batch_size,
            const std::vector<int>& bodies, const std::vector<T>& bar,
            articulus::ReferenceFrame reference)
        {
            const std::size_t nq = static_cast<std::size_t>(model.nq());
            const std::size_t nv = static_cast<std::size_t>(model.nv());
            const int count = static_cast<int>(bodies.size());
            const std::size_t robot_stride = bodies.size() * nv * 6;
            J.resize(robot_stride * static_cast<std::size_t>(batch_size));
            dJ.resize(robot_stride * static_cast<std::size_t>(batch_size));
            q_bar.resize(nv * static_cast<std::size_t>(batch_size));
            articulus::Workspace<T> scalar(model);
            for (int robot = 0; robot < batch_size; ++robot) {
                const std::size_t r = static_cast<std::size_t>(robot);
                articulus::body_jacobian_jvp(model, scalar, in.q.data() + r * nq,
                    in.dq.data() + r * nv, bodies.data(), count, J.data() + r * robot_stride,
                    dJ.data() + r * robot_stride, reference);
                articulus::body_jacobian_vjp(model, scalar, in.q.data() + r * nq, bodies.data(),
                    count, bar.data() + r * robot_stride, q_bar.data() + r * nv, reference);
            }
        }

        void verify(const std::vector<T>& actual_J, const std::vector<T>& actual_dJ,
            const std::vector<T>& actual_q_bar, T tolerance, const std::string& prefix) const
        {
            verify_vector_near(actual_J, J, tolerance, prefix + " multi-body Jacobian");
            verify_vector_near(actual_dJ, dJ, tolerance, prefix + " multi-body Jacobian tangent");
            verify_vector_near(
                actual_q_bar, q_bar, tolerance, prefix + " multi-body Jacobian cotangent");
        }

        static void verify_empty_vjp(
            const std::vector<T>& actual_q_bar, T tolerance, const std::string& label)
        {
            verify_vector_near(
                actual_q_bar, std::vector<T>(actual_q_bar.size(), T(0)), tolerance, label);
        }
    };

    template <class T> struct FrameAccelDerivativesOracle
    {
        std::vector<T> acc, da_dq, da_dv, da_da;

        FrameAccelDerivativesOracle(const articulus::Model<T>& model,
            const frame_kinematics_cases::Inputs<T>& in, int batch_size,
            const std::vector<int>& frames, articulus::ReferenceFrame reference)
        {
            const std::size_t nq = static_cast<std::size_t>(model.nq());
            const std::size_t nv = static_cast<std::size_t>(model.nv());
            const int fc = static_cast<int>(frames.size());
            const std::size_t acc_stride = static_cast<std::size_t>(fc) * 6;
            const std::size_t deriv_stride = acc_stride * nv;
            acc.resize(acc_stride * static_cast<std::size_t>(batch_size));
            da_dq.resize(deriv_stride * static_cast<std::size_t>(batch_size));
            da_dv.resize(deriv_stride * static_cast<std::size_t>(batch_size));
            da_da.resize(deriv_stride * static_cast<std::size_t>(batch_size));
            articulus::Workspace<T> scalar(model);
            for (int r = 0; r < batch_size; ++r) {
                const std::size_t idx = static_cast<std::size_t>(r);
                articulus::frame_acceleration_derivatives(model, scalar, in.q.data() + idx * nq,
                    in.v.data() + idx * nv, in.a.data() + idx * nv, frames.data(), fc,
                    da_dq.data() + idx * deriv_stride, da_dv.data() + idx * deriv_stride,
                    da_da.data() + idx * deriv_stride, acc.data() + idx * acc_stride, reference);
            }
        }

        void verify(const std::vector<T>& actual_acc, const std::vector<T>& actual_dq,
            const std::vector<T>& actual_dv, const std::vector<T>& actual_da, double rel_tolerance,
            const std::string& prefix) const
        {
            expect_all_near_relative(
                actual_acc, acc, rel_tolerance, prefix + " frame_acceleration_derivatives acc");
            expect_all_near_relative(
                actual_dq, da_dq, rel_tolerance, prefix + " frame_acceleration_derivatives da_dq");
            expect_all_near_relative(
                actual_dv, da_dv, rel_tolerance, prefix + " frame_acceleration_derivatives da_dv");
            expect_all_near_relative(
                actual_da, da_da, rel_tolerance, prefix + " frame_acceleration_derivatives da_da");
        }
    };

    template <class T, class EvalLocal, class EvalExpressed>
    void run_frame_jacobian_parity(const articulus::Model<T>& model,
        const frame_kinematics_cases::Inputs<T>& in, int batch_size, T tolerance,
        const std::string& prefix, EvalLocal&& eval_local, EvalExpressed&& eval_expressed)
    {
        const int frame = model.num_frames() - 1;
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        const std::size_t entries = nv * 6 * static_cast<std::size_t>(batch_size);
        const std::vector<T> bar = make_jacobian_cotangent<T>(entries, 11, T(0.4));
        const FrameJacobianOracle<T> oracle(model, in, batch_size, frame, bar);

        std::vector<T> J(entries), dJ(entries), q_bar(nv * static_cast<std::size_t>(batch_size));
        eval_local(frame, bar, J, dJ, q_bar);
        oracle.verify(J, dJ, q_bar, tolerance, prefix);

        std::vector<T> expected_J, expected_dJ;
        for (const auto reference :
            { articulus::ReferenceFrame::LocalWorldAligned, articulus::ReferenceFrame::World }) {
            FrameJacobianOracle<T>::compute_expressed(
                model, in, batch_size, frame, reference, expected_J, expected_dJ);
            eval_expressed(frame, reference, J, dJ);
            verify_vector_near(J, expected_J, tolerance, prefix + " expressed Jacobian");
            verify_vector_near(dJ, expected_dJ, tolerance, prefix + " expressed Jacobian tangent");
        }
    }

    template <class T, class EvalBody>
    void run_body_jacobian_parity(const articulus::Model<T>& model,
        const frame_kinematics_cases::Inputs<T>& in, int batch_size, T tolerance,
        const std::string& prefix, EvalBody&& eval_body)
    {
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        const std::size_t entries = nv * 6 * static_cast<std::size_t>(batch_size);
        const std::vector<T> bar = make_jacobian_cotangent<T>(entries, 11, T(0.4));
        for (const int body : { model.num_bodies() - 1, model.num_bodies() / 2 }) {
            const BodyJacobianOracle<T> oracle(model, in, batch_size, body, bar);
            std::vector<T> J(entries), dJ(entries),
                q_bar(nv * static_cast<std::size_t>(batch_size));
            eval_body(body, bar, J, dJ, q_bar);
            oracle.verify(J, dJ, q_bar, tolerance, prefix);
        }
    }

    template <class T, class EvalRef, class EvalEmpty>
    void run_multi_body_jacobian_parity(const articulus::Model<T>& model,
        const frame_kinematics_cases::Inputs<T>& in, int batch_size, T tolerance,
        const std::string& prefix, EvalRef&& eval_ref, EvalEmpty&& eval_empty)
    {
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        const std::vector<int> bodies { model.num_bodies() - 1, model.num_bodies() / 2, 0 };
        const std::size_t entries = bodies.size() * nv * 6 * static_cast<std::size_t>(batch_size);
        const std::vector<T> bar = make_jacobian_cotangent<T>(entries, 13, T(0.5));
        for (const auto reference : { articulus::ReferenceFrame::Local,
                 articulus::ReferenceFrame::LocalWorldAligned, articulus::ReferenceFrame::World }) {
            const MultiBodyJacobianOracle<T> oracle(model, in, batch_size, bodies, bar, reference);
            std::vector<T> J(entries), dJ(entries),
                q_bar(nv * static_cast<std::size_t>(batch_size));
            eval_ref(bodies, bar, reference, J, dJ, q_bar);
            oracle.verify(J, dJ, q_bar, tolerance, prefix);

            std::vector<T> empty_q_bar(nv * static_cast<std::size_t>(batch_size), T(1));
            eval_empty(reference, empty_q_bar);
            MultiBodyJacobianOracle<T>::verify_empty_vjp(
                empty_q_bar, tolerance, prefix + " empty multi-body VJP zeros q_bar");
        }
    }

    template <class T, class EvalRef>
    void run_frame_accel_derivatives_parity(const articulus::Model<T>& model, int batch_size,
        double rel_tolerance, const std::string& prefix, EvalRef&& eval_ref)
    {
        const std::vector<int> frames { model.num_frames() - 1, model.num_frames() - 2 };
        const int fc = static_cast<int>(frames.size());
        const frame_kinematics_cases::Inputs<T> in(model, batch_size, fc);
        const std::size_t acc_size = static_cast<std::size_t>(batch_size) * fc * 6;
        const std::size_t deriv_size = acc_size * static_cast<std::size_t>(model.nv());
        for (const auto ref : { articulus::ReferenceFrame::Local,
                 articulus::ReferenceFrame::LocalWorldAligned, articulus::ReferenceFrame::World }) {
            const FrameAccelDerivativesOracle<T> oracle(model, in, batch_size, frames, ref);
            std::vector<T> acc(acc_size), da_dq(deriv_size), da_dv(deriv_size), da_da(deriv_size);
            eval_ref(in, frames, ref, acc, da_dq, da_dv, da_da);
            oracle.verify(acc, da_dq, da_dv, da_da, rel_tolerance, prefix);
        }
    }

} // namespace articulus_test::parity
