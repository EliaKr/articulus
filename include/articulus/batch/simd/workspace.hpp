#pragma once

#include <articulus/model/model.hpp>
#include <articulus/simd/pack.hpp>

#include <cstddef>
#include <stdexcept>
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
            frame_transform_(static_cast<std::size_t>(model.num_frames()))
        {
            for (int body = 0; body < model.num_bodies(); ++body) {
                Xtree_[static_cast<std::size_t>(body)] = pack_pose(model.Xtree()[body].to_pose());
            }
            for (int frame = 0; frame < model.num_frames(); ++frame) {
                frame_transform_[static_cast<std::size_t>(frame)]
                    = pack_pose(model.frames()[frame].Xframe.to_pose());
            }
        }

        const Model<T>& model() const { return *model_; }
        int batch_size() const { return batch_size_; }
        int packed_batch_size() const { return packed_batch_size_; }

        packed_transform_type* Xup_data() { return Xup_.data(); }
        const packed_transform_type* Xup_data() const { return Xup_.data(); }
        packed_pose_type* pose_data() { return pose_.data(); }
        const packed_pose_type* pose_data() const { return pose_.data(); }
        packed_pose_type* frame_pose_data() { return frame_pose_.data(); }
        const packed_pose_type* frame_pose_data() const { return frame_pose_.data(); }
        const packed_pose_type* Xtree_data() const { return Xtree_.data(); }
        const packed_pose_type* frame_transform_data() const { return frame_transform_.data(); }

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

        const Model<T>* model_ { };
        int batch_size_ { };
        int packed_batch_size_ { };
        std::vector<packed_transform_type> Xup_;
        std::vector<packed_pose_type> pose_;
        std::vector<packed_pose_type> frame_pose_;
        std::vector<packed_pose_type> Xtree_;
        std::vector<packed_pose_type> frame_transform_;
    };

} // namespace articulus::simd
