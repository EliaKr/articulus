#pragma once

#include <articulus/model/model.hpp>
#include <articulus/simd/pack.hpp>
#include <articulus/spatial/reference.hpp>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace articulus::simd
{

    // CPU SIMD lanes represent independent robots. The workspace owns both
    // the execution shape and the packed kinematics scratch so all batched
    // algorithms can reuse one allocation.
    template <class T, int Width = native_width_v<T>> class Workspace
    {
    public:
        static_assert(Width > 0, "SIMD workspace width must be positive");

        using pack_type = Pack<T, Width>;
        using packed_pose_type = SE3<pack_type>;
        using packed_transform_type = SpatialTransform<pack_type>;

        Workspace(const Model<T>& model, int batch_size) :
            model_(&model),
            batch_size_(batch_size),
            packed_batch_size_(checked_packed_batch_size(batch_size)),
            Xup_(static_cast<std::size_t>(model.num_bodies()) * packed_batch_size_),
            pose_(static_cast<std::size_t>(model.num_bodies()) * packed_batch_size_),
            frame_pose_(static_cast<std::size_t>(model.num_frames()) * packed_batch_size_),
            Xtree_(static_cast<std::size_t>(model.num_bodies())),
            Xtree_transform_(static_cast<std::size_t>(model.num_bodies())),
            frame_transform_(static_cast<std::size_t>(model.num_frames())),
            spatial_inertia_(static_cast<std::size_t>(model.num_bodies())),
            inertia_(static_cast<std::size_t>(model.num_bodies())),
            joint_nv_(static_cast<std::size_t>(model.num_bodies())),
            joint_subspace_(static_cast<std::size_t>(model.num_bodies()) * 6),
            v_(static_cast<std::size_t>(model.num_bodies()) * packed_batch_size_),
            a_(static_cast<std::size_t>(model.num_bodies()) * packed_batch_size_),
            frame_v_(static_cast<std::size_t>(model.num_frames()) * packed_batch_size_),
            frame_a_(static_cast<std::size_t>(model.num_frames()) * packed_batch_size_),
            c_(static_cast<std::size_t>(model.num_bodies()) * packed_batch_size_),
            f_(static_cast<std::size_t>(model.num_bodies()) * packed_batch_size_),
            articulated_inertia_(static_cast<std::size_t>(model.num_bodies()) * packed_batch_size_),
            articulated_U_(static_cast<std::size_t>(model.num_bodies()) * packed_batch_size_ * 6),
            articulated_bias_(static_cast<std::size_t>(model.num_bodies()) * packed_batch_size_),
            articulated_D_factor_(
                static_cast<std::size_t>(model.num_bodies()) * packed_batch_size_ * 36),
            articulated_D_inverse_scalar_(
                static_cast<std::size_t>(model.num_bodies()) * packed_batch_size_),
            articulated_u_(static_cast<std::size_t>(model.num_bodies()) * packed_batch_size_ * 6)
        {
            const ModelView<T> model_view = model.view();
            for (int body = 0; body < model.num_bodies(); ++body) {
                Xtree_[static_cast<std::size_t>(body)] = pack_pose(model.Xtree()[body].to_pose());
                Xtree_transform_[static_cast<std::size_t>(body)]
                    = pack_transform(model.Xtree()[body]);
                spatial_inertia_[static_cast<std::size_t>(body)]
                    = pack_spatial_inertia(model.inertia()[body]);
                inertia_[static_cast<std::size_t>(body)]
                    = pack_spatial_matrix(model_view.inertia_matrix[body]);
                joint_nv_[static_cast<std::size_t>(body)] = model_view.joint_nv[body];
                for (int column = 0; column < 6; ++column) {
                    joint_subspace_[static_cast<std::size_t>(body) * 6 + column]
                        = pack_motion(model_view.joint_subspaces[body * 6 + column]);
                }
            }
            for (int frame = 0; frame < model.num_frames(); ++frame) {
                frame_transform_[static_cast<std::size_t>(frame)]
                    = pack_pose(model.frames()[frame].Xframe.to_pose());
            }
        }

        const Model<T>& model() const { return *model_; }
        int batch_size() const { return batch_size_; }
        int packed_batch_size() const { return packed_batch_size_; }

        // Packed scratch is traversed pack-major: one SIMD pack walks the
        // complete kinematic tree before the next pack is started.
        std::size_t body_index(int body, int packed_robot) const
        {
            return static_cast<std::size_t>(packed_robot) * model_->num_bodies() + body;
        }

        std::size_t frame_index(int frame, int packed_robot) const
        {
            return static_cast<std::size_t>(packed_robot) * model_->num_frames() + frame;
        }

        packed_transform_type* Xup_data() { return Xup_.data(); }
        const packed_transform_type* Xup_data() const { return Xup_.data(); }
        packed_pose_type* pose_data() { return pose_.data(); }
        const packed_pose_type* pose_data() const { return pose_.data(); }
        packed_pose_type* frame_pose_data() { return frame_pose_.data(); }
        const packed_pose_type* frame_pose_data() const { return frame_pose_.data(); }
        const packed_pose_type* Xtree_data() const { return Xtree_.data(); }
        const packed_transform_type* Xtree_transform_data() const
        {
            return Xtree_transform_.data();
        }
        const packed_pose_type* frame_transform_data() const { return frame_transform_.data(); }
        const SpatialMatrix6<pack_type>* inertia_data() const { return inertia_.data(); }
        const SpatialInertia<pack_type>* spatial_inertia_data() const
        {
            return spatial_inertia_.data();
        }
        const int* joint_nv_data() const { return joint_nv_.data(); }
        SpatialMotion<pack_type>* joint_subspace_data(int body)
        {
            return joint_subspace_.data() + static_cast<std::size_t>(body) * 6;
        }
        const SpatialMotion<pack_type>* joint_subspace_data(int body) const
        {
            return joint_subspace_.data() + static_cast<std::size_t>(body) * 6;
        }

        SE3<T> body_pose(int body, int robot) const
        {
            return scalar_pose(pose_, model_->num_bodies(), body, robot, "body");
        }

        SE3<T> frame_pose(int frame, int robot) const
        {
            return scalar_pose(frame_pose_, model_->num_frames(), frame, robot, "frame");
        }

        SpatialMotion<T> body_velocity(
            int body, int robot, ReferenceFrame reference = ReferenceFrame::Local) const
        {
            return express_body_motion(v_, body, robot, reference, "velocity");
        }

        SpatialMotion<T> body_acceleration(
            int body, int robot, ReferenceFrame reference = ReferenceFrame::Local) const
        {
            return express_body_motion(a_, body, robot, reference, "acceleration");
        }

        SpatialMotion<T> frame_velocity(
            int frame, int robot, ReferenceFrame reference = ReferenceFrame::Local) const
        {
            return express_frame_motion(frame_v_, frame, robot, reference, "velocity");
        }

        SpatialMotion<T> frame_acceleration(
            int frame, int robot, ReferenceFrame reference = ReferenceFrame::Local) const
        {
            return express_frame_motion(frame_a_, frame, robot, reference, "acceleration");
        }

        SpatialMotion<pack_type>* v_data() { return v_.data(); }
        const SpatialMotion<pack_type>* v_data() const { return v_.data(); }
        SpatialMotion<pack_type>* a_data() { return a_.data(); }
        const SpatialMotion<pack_type>* a_data() const { return a_.data(); }
        SpatialMotion<pack_type>* frame_v_data() { return frame_v_.data(); }
        const SpatialMotion<pack_type>* frame_v_data() const { return frame_v_.data(); }
        SpatialMotion<pack_type>* frame_a_data() { return frame_a_.data(); }
        const SpatialMotion<pack_type>* frame_a_data() const { return frame_a_.data(); }
        SpatialMotion<pack_type>* c_data() { return c_.data(); }
        const SpatialMotion<pack_type>* c_data() const { return c_.data(); }
        SpatialForce<pack_type>* f_data() { return f_.data(); }
        const SpatialForce<pack_type>* f_data() const { return f_.data(); }
        SpatialMatrix6<pack_type>* articulated_inertia_data()
        {
            return articulated_inertia_.data();
        }
        const SpatialMatrix6<pack_type>* articulated_inertia_data() const
        {
            return articulated_inertia_.data();
        }
        SpatialForce<pack_type>* articulated_U_data() { return articulated_U_.data(); }
        const SpatialForce<pack_type>* articulated_U_data() const { return articulated_U_.data(); }
        SpatialForce<pack_type>* articulated_bias_data() { return articulated_bias_.data(); }
        const SpatialForce<pack_type>* articulated_bias_data() const
        {
            return articulated_bias_.data();
        }
        pack_type* articulated_D_factor_data() { return articulated_D_factor_.data(); }
        const pack_type* articulated_D_factor_data() const { return articulated_D_factor_.data(); }
        pack_type* articulated_D_inverse_scalar_data()
        {
            return articulated_D_inverse_scalar_.data();
        }
        const pack_type* articulated_D_inverse_scalar_data() const
        {
            return articulated_D_inverse_scalar_.data();
        }
        pack_type* articulated_u_data() { return articulated_u_.data(); }
        const pack_type* articulated_u_data() const { return articulated_u_.data(); }

        static SpatialMotion<T> unpack_motion(const SpatialMotion<pack_type>& packed, int lane)
        {
            return unpack_motion_impl(packed, lane);
        }

        Workspace(const Workspace&) = delete;
        Workspace& operator=(const Workspace&) = delete;

    private:
        static int checked_packed_batch_size(int batch_size)
        {
            if (batch_size < 0) {
                throw std::invalid_argument("SIMD batch size cannot be negative");
            }
            return (batch_size + Width - 1) / Width;
        }

        static packed_pose_type pack_pose(const SE3<T>& pose)
        {
            Mat3<pack_type> rotation;
            const Mat3<T>& scalar_rotation = pose.rotation.matrix();
            for (int entry = 0; entry < 9; ++entry) {
                rotation.v[entry] = pack_type(scalar_rotation.v[entry]);
            }
            return { SO3<pack_type>(rotation),
                { pack_type(pose.translation.x), pack_type(pose.translation.y),
                    pack_type(pose.translation.z) } };
        }

        static SpatialMotion<pack_type> pack_motion(const SpatialMotion<T>& motion)
        {
            return { { pack_type(motion.angular.x), pack_type(motion.angular.y),
                         pack_type(motion.angular.z) },
                { pack_type(motion.linear.x), pack_type(motion.linear.y),
                    pack_type(motion.linear.z) } };
        }

        static packed_transform_type pack_transform(const SpatialTransform<T>& transform)
        {
            Mat3<pack_type> rotation;
            for (int entry = 0; entry < 9; ++entry) {
                rotation.v[entry] = pack_type(transform.E.v[entry]);
            }
            return { rotation,
                { pack_type(transform.r.x), pack_type(transform.r.y), pack_type(transform.r.z) } };
        }

        static SpatialMotion<T> unpack_motion_impl(const SpatialMotion<pack_type>& packed, int lane)
        {
            return { { packed.angular.x.lane(lane), packed.angular.y.lane(lane),
                         packed.angular.z.lane(lane) },
                { packed.linear.x.lane(lane), packed.linear.y.lane(lane),
                    packed.linear.z.lane(lane) } };
        }

        SpatialMotion<T> express_body_motion(const std::vector<SpatialMotion<pack_type>>& motions,
            int body, int robot, ReferenceFrame reference, const char* label) const
        {
            if (body < 0 || body >= model_->num_bodies() || robot < 0 || robot >= batch_size_) {
                throw std::out_of_range(std::string("Invalid SIMD body ") + label + " index");
            }
            const int packed_robot = robot / Width;
            const int lane = robot % Width;
            const auto& packed = motions[body_index(body, packed_robot)];
            if (reference == ReferenceFrame::World) {
                const auto& pose = pose_[body_index(body, packed_robot)];
                return unpack_motion(
                    { pose.rotation.act(packed.angular), pose.rotation.act(packed.linear) }, lane);
            }
            return unpack_motion(packed, lane);
        }

        SpatialMotion<T> express_frame_motion(const std::vector<SpatialMotion<pack_type>>& motions,
            int frame, int robot, ReferenceFrame reference, const char* label) const
        {
            if (frame < 0 || frame >= model_->num_frames() || robot < 0 || robot >= batch_size_) {
                throw std::out_of_range(std::string("Invalid SIMD frame ") + label + " index");
            }
            const int packed_robot = robot / Width;
            const int lane = robot % Width;
            const auto& packed = motions[frame_index(frame, packed_robot)];
            if (reference == ReferenceFrame::World) {
                const int body = model_->frames()[frame].parent_body;
                const auto& body_pose = pose_[body_index(body, packed_robot)];
                const auto& frame_pose = frame_transform_[static_cast<std::size_t>(frame)];
                const SO3<pack_type> rotation = body_pose.rotation * frame_pose.rotation;
                return unpack_motion(
                    { rotation.act(packed.angular), rotation.act(packed.linear) }, lane);
            }
            return unpack_motion(packed, lane);
        }

        SE3<T> scalar_pose(const std::vector<packed_pose_type>& poses, int count, int index,
            int robot, const char* label) const
        {
            if (index < 0 || index >= count || robot < 0) {
                throw std::out_of_range(std::string("Invalid SIMD ") + label + " pose index");
            }
            const int packed_robot = robot / Width;
            const int lane = robot % Width;
            if (robot >= batch_size_ || packed_robot >= packed_batch_size_) {
                throw std::out_of_range(std::string("Invalid SIMD ") + label + " pose index");
            }
            const auto& packed = poses[static_cast<std::size_t>(packed_robot) * count + index];
            Mat3<T> rotation;
            const Mat3<pack_type>& packed_rotation = packed.rotation.matrix();
            for (int entry = 0; entry < 9; ++entry) {
                rotation.v[entry] = packed_rotation.v[entry].lane(lane);
            }
            return { SO3<T>(rotation),
                { packed.translation.x.lane(lane), packed.translation.y.lane(lane),
                    packed.translation.z.lane(lane) } };
        }

        static SpatialInertia<pack_type> pack_spatial_inertia(const SpatialInertia<T>& inertia)
        {
            Mat3<pack_type> inertia_com;
            for (int entry = 0; entry < 9; ++entry) {
                inertia_com.v[entry] = pack_type(inertia.inertia_com.v[entry]);
            }
            return { pack_type(inertia.mass),
                { pack_type(inertia.center.x), pack_type(inertia.center.y),
                    pack_type(inertia.center.z) },
                inertia_com };
        }

        static SpatialMatrix6<pack_type> pack_spatial_matrix(const SpatialMatrix6<T>& matrix)
        {
            SpatialMatrix6<pack_type> result;
            for (int entry = 0; entry < 36; ++entry) {
                result.v[entry] = pack_type(matrix.v[entry]);
            }
            return result;
        }

        const Model<T>* model_ { };
        int batch_size_ { };
        int packed_batch_size_ { };
        std::vector<packed_transform_type> Xup_;
        std::vector<packed_pose_type> pose_;
        std::vector<packed_pose_type> frame_pose_;
        std::vector<packed_pose_type> Xtree_;
        std::vector<packed_transform_type> Xtree_transform_;
        std::vector<packed_pose_type> frame_transform_;
        std::vector<SpatialInertia<pack_type>> spatial_inertia_;
        std::vector<SpatialMatrix6<pack_type>> inertia_;
        std::vector<int> joint_nv_;
        std::vector<SpatialMotion<pack_type>> joint_subspace_;
        std::vector<SpatialMotion<pack_type>> v_;
        std::vector<SpatialMotion<pack_type>> a_;
        std::vector<SpatialMotion<pack_type>> frame_v_;
        std::vector<SpatialMotion<pack_type>> frame_a_;
        std::vector<SpatialMotion<pack_type>> c_;
        std::vector<SpatialForce<pack_type>> f_;
        std::vector<SpatialMatrix6<pack_type>> articulated_inertia_;
        std::vector<SpatialForce<pack_type>> articulated_U_;
        std::vector<SpatialForce<pack_type>> articulated_bias_;
        std::vector<pack_type> articulated_D_factor_;
        std::vector<pack_type> articulated_D_inverse_scalar_;
        std::vector<pack_type> articulated_u_;
    };

} // namespace articulus::simd
