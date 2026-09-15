#pragma once

#include <articulus/model/frame.hpp>
#include <articulus/model/joint.hpp>
#include <articulus/spatial/inertia.hpp>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace articulus
{

    template <class T> struct ModelView
    {
        int njoints { };
        int nq { };
        int nv { };
        const std::int32_t* parent { };
        const JointModelView<T>* joint_models { };
        const SpatialTransform<T>* Xtree { };
        const SpatialInertia<T>* inertia { };
        const std::int32_t* q_index { };
        const std::int32_t* v_index { };
        int nframes { };
        const FrameModelView<T>* frames { };
        Vec3<T> gravity { T(0), T(0), T(-9.81) };
    };

    template <class T> class Model
    {
    public:
        Model() = default;

        int add_root(std::string name = "universe",
            const SpatialInertia<T>& root_inertia = SpatialInertia<T> { })
        {
            if (!parent_.empty()) {
                throw std::logic_error("Articulus models may only have one root");
            }
            return add_body_internal(std::move(name), -1, JointModel<T>::fixed().view(),
                SpatialTransform<T>::identity(), root_inertia);
        }

        int add_body(std::string name, int parent, JointType type,
            const SE3<T>& child_to_parent_at_zero, const Vec3<T>& axis,
            const SpatialInertia<T>& inertia = SpatialInertia<T> { })
        {
            return add_body(std::move(name), parent, JointModel<T>(type, axis),
                child_to_parent_at_zero, inertia);
        }

        int add_body(std::string name, int parent, const JointModel<T>& joint,
            const SE3<T>& child_to_parent_at_zero,
            const SpatialInertia<T>& inertia = SpatialInertia<T> { })
        {
            if (parent < 0 || parent >= num_bodies()) {
                throw std::out_of_range("Articulus joint parent is not a valid body");
            }
            JointModelView<T> descriptor = joint.view();
            if (descriptor.type == JointType::Fixed && descriptor.axis.squared_norm() != T(0)) {
                throw std::invalid_argument("Fixed joints cannot have a joint axis");
            }
            if ((descriptor.type == JointType::Revolute || descriptor.type == JointType::Prismatic)
                && descriptor.axis.squared_norm() == T(0)) {
                throw std::invalid_argument("Scalar joints require a non-zero joint axis");
            }
            if ((descriptor.type == JointType::Spherical || descriptor.type == JointType::Free)
                && descriptor.axis.squared_norm() != T(0)) {
                throw std::invalid_argument("Manifold joints cannot have a scalar joint axis");
            }
            if (descriptor.type == JointType::Revolute || descriptor.type == JointType::Prismatic) {
                descriptor.axis = descriptor.axis.normalized();
            }
            return add_body_internal(std::move(name), parent, descriptor,
                SpatialTransform<T>::from_pose(child_to_parent_at_zero), inertia);
        }

        void set_gravity(const Vec3<T>& gravity) { gravity_ = gravity; }

        int num_bodies() const { return static_cast<int>(parent_.size()); }
        int num_frames() const { return static_cast<int>(frames_.size()); }
        int nq() const { return nq_; }
        int nv() const { return nv_; }

        int body_index(const std::string& name) const
        {
            const auto it = name_to_index_.find(name);
            if (it == name_to_index_.end()) {
                throw std::out_of_range("Unknown Articulus body: " + name);
            }
            return it->second;
        }

        int add_frame(
            std::string name, int parent_body, const SE3<T>& frame_to_body = SE3<T>::identity())
        {
            if (parent_body < 0 || parent_body >= num_bodies()) {
                throw std::out_of_range("Articulus frame parent is not a valid body");
            }
            if (name_to_index_.find(name) != name_to_index_.end()
                || frame_name_to_index_.find(name) != frame_name_to_index_.end()) {
                throw std::invalid_argument("Duplicate Articulus frame: " + name);
            }
            const int index = num_frames();
            frames_.push_back({ parent_body, SpatialTransform<T>::from_pose(frame_to_body) });
            frame_names_.push_back(std::move(name));
            frame_name_to_index_[frame_names_.back()] = index;
            return index;
        }

        int frame_index(const std::string& name) const
        {
            const auto it = frame_name_to_index_.find(name);
            if (it == frame_name_to_index_.end()) {
                throw std::out_of_range("Unknown Articulus frame: " + name);
            }
            return it->second;
        }

        const std::vector<std::int32_t>& parent() const { return parent_; }
        const std::vector<JointModelView<T>>& joint_models() const { return joint_models_; }
        const std::vector<SpatialTransform<T>>& Xtree() const { return Xtree_; }
        const std::vector<SpatialInertia<T>>& inertia() const { return inertia_; }
        const std::vector<std::int32_t>& q_index() const { return q_index_; }
        const std::vector<std::int32_t>& v_index() const { return v_index_; }
        const std::vector<FrameModelView<T>>& frames() const { return frames_; }
        const Vec3<T>& gravity() const { return gravity_; }

        ModelView<T> view() const
        {
            return {
                num_bodies(),
                nq_,
                nv_,
                parent_.data(),
                joint_models_.data(),
                Xtree_.data(),
                inertia_.data(),
                q_index_.data(),
                v_index_.data(),
                num_frames(),
                frames_.data(),
                gravity_,
            };
        }

        void neutral_configuration(T* q) const
        {
            for (int i = 0; i < num_bodies(); ++i) {
                const int qi = q_index_[i];
                if (qi >= 0) {
                    joint_models_[i].neutral_configuration(q + qi);
                }
            }
        }

        template <class U> Model<U> cast() const
        {
            Model<U> result;
            result.set_gravity(cast_vec<U>(gravity_));
            for (int i = 0; i < num_bodies(); ++i) {
                const SpatialTransform<U> x
                    = { cast_mat<U>(Xtree_[i].E), cast_vec<U>(Xtree_[i].r) };
                const SpatialInertia<U> I = {
                    static_cast<U>(inertia_[i].mass),
                    cast_vec<U>(inertia_[i].center),
                    cast_mat<U>(inertia_[i].inertia_com),
                };
                if (i == 0) {
                    result.add_root(names_[i], I);
                } else {
                    result.add_body(names_[i], parent_[i],
                        JointModel<U>(static_cast<JointType>(joint_models_[i].type),
                            cast_vec<U>(joint_models_[i].axis)),
                        x.to_pose(), I);
                }
            }
            for (int i = 0; i < num_frames(); ++i) {
                const FrameModelView<T>& frame = frames_[i];
                const SpatialTransform<U> xframe
                    = { cast_mat<U>(frame.Xframe.E), cast_vec<U>(frame.Xframe.r) };
                result.add_frame(frame_names_[i], frame.parent_body, xframe.to_pose());
            }
            return result;
        }

    private:
        template <class U> static Vec3<U> cast_vec(const Vec3<T>& value)
        {
            return { static_cast<U>(value.x), static_cast<U>(value.y), static_cast<U>(value.z) };
        }

        template <class U> static Mat3<U> cast_mat(const Mat3<T>& value)
        {
            return {
                static_cast<U>(value.v[0]),
                static_cast<U>(value.v[1]),
                static_cast<U>(value.v[2]),
                static_cast<U>(value.v[3]),
                static_cast<U>(value.v[4]),
                static_cast<U>(value.v[5]),
                static_cast<U>(value.v[6]),
                static_cast<U>(value.v[7]),
                static_cast<U>(value.v[8]),
            };
        }

        int add_body_internal(std::string name, int parent, const JointModelView<T>& joint,
            const SpatialTransform<T>& xtree, const SpatialInertia<T>& inertia)
        {
            if (name_to_index_.find(name) != name_to_index_.end()
                || frame_name_to_index_.find(name) != frame_name_to_index_.end()) {
                throw std::invalid_argument("Duplicate Articulus body: " + name);
            }
            const int index = num_bodies();
            const int nq = joint.nq();
            const int nv = joint.nv();
            parent_.push_back(parent);
            joint_models_.push_back(joint);
            Xtree_.push_back(xtree);
            inertia_.push_back(inertia);
            q_index_.push_back(nq == 0 ? -1 : nq_);
            v_index_.push_back(nv == 0 ? -1 : nv_);
            names_.push_back(std::move(name));
            name_to_index_[names_.back()] = index;
            nq_ += nq;
            nv_ += nv;
            return index;
        }

        std::vector<std::int32_t> parent_;
        std::vector<JointModelView<T>> joint_models_;
        std::vector<SpatialTransform<T>> Xtree_;
        std::vector<SpatialInertia<T>> inertia_;
        std::vector<std::int32_t> q_index_;
        std::vector<std::int32_t> v_index_;
        std::vector<FrameModelView<T>> frames_;
        std::vector<std::string> names_;
        std::unordered_map<std::string, int> name_to_index_;
        std::vector<std::string> frame_names_;
        std::unordered_map<std::string, int> frame_name_to_index_;
        Vec3<T> gravity_ { T(0), T(0), T(-9.81) };
        int nq_ { };
        int nv_ { };
    };

} // namespace articulus
