#pragma once

// clang-format off
/**
 * @file contacts.hpp
 * @brief Contacts at frames: point forces and wrenches that the dynamics take as an optional input.
 *
 * @details
 * A contact acts at the origin of a frame. A point contact carries a 3D force, a wrench contact a full wrench
 * (torque first, as every 6-vector here). Its coordinates are the frame's own axes (`Local`), world axes at the frame
 * origin (`LocalWorldAligned`), or, for a wrench, world axes about the world origin (`World`). A point force has no
 * moment of its own, so for it `World` means world axes, as `LocalWorldAligned` does.
 *
 * The forces of a set are one array: each contact's 3 or 6 values in the set's order (`offset`, `dimension`).
 * They are the forces the environment applies to the robot, so with contact Jacobian @f$J_c@f$ the dynamics are
 * @f$M a+h=\tau+J_c^{\mathsf T}\lambda@f$.
 */
// clang-format on

#include <articulus/model/model.hpp>
#include <articulus/spatial/reference.hpp>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace articulus
{

    // clang-format off
    /** @brief What a contact transmits: a 3D force at the frame origin, or a full wrench. */
    // clang-format on
    enum class ContactKind : std::uint8_t
    {
        Point,
        Wrench,
    };

    // clang-format off
    /** @brief One contact: a frame, what it transmits, and the coordinates of its force. */
    // clang-format on
    struct Contact
    {
        int frame { };
        ContactKind kind { ContactKind::Point };
        ReferenceFrame reference { ReferenceFrame::LocalWorldAligned };
    };

    // clang-format off
    /**
     * @brief Plain arrays of a contact set, for the algorithm cores (host or device memory).
     */
    // clang-format on
    template <class T> struct ContactSetView
    {
        int count { };
        int force_dimension { };
        const std::int32_t* frame { };
        const std::int32_t* body { };
        const std::int32_t* offset { };
        const std::uint8_t* kind { };
        const std::uint8_t* reference { };
        // The frame's transform from its body (Xframe), one per contact.
        const SpatialTransform<T>* placement { };

        ARTICULUS_HD bool is_point(int contact) const
        {
            return kind[contact] == static_cast<std::uint8_t>(ContactKind::Point);
        }

        ARTICULUS_HD int dimension(int contact) const { return is_point(contact) ? 3 : 6; }

        ARTICULUS_HD ReferenceFrame coordinates(int contact) const
        {
            const auto value = static_cast<ReferenceFrame>(reference[contact]);
            // A pure force does not depend on the reference point: world axes either way.
            return is_point(contact) && value == ReferenceFrame::World
                ? ReferenceFrame::LocalWorldAligned
                : value;
        }

        // Whether some contact's force turns relative to its body as the body moves.
        ARTICULUS_HD bool has_world_coordinates() const
        {
            for (int contact = 0; contact < count; ++contact) {
                if (coordinates(contact) != ReferenceFrame::Local) {
                    return true;
                }
            }
            return false;
        }
    };

    // clang-format off
    /**
     * @brief A validated list of contacts of a model, with the arrays its algorithms read.
     *
     * Built once and reused. The same set serves every robot of a batch; each robot has its own forces, and an
     * inactive contact is a zero force.
     */
    // clang-format on
    template <class T> class ContactSet
    {
    public:
        ContactSet(const Model<T>& model, std::vector<Contact> contacts) :
            contacts_(std::move(contacts))
        {
            const int count = static_cast<int>(contacts_.size());
            frame_.reserve(contacts_.size());
            body_.reserve(contacts_.size());
            offset_.reserve(contacts_.size());
            kind_.reserve(contacts_.size());
            reference_.reserve(contacts_.size());
            placement_.reserve(contacts_.size());
            for (int index = 0; index < count; ++index) {
                const Contact& contact = contacts_[static_cast<std::size_t>(index)];
                if (contact.frame < 0 || contact.frame >= model.num_frames()) {
                    throw std::out_of_range("ContactSet: contact " + std::to_string(index)
                        + " names frame " + std::to_string(contact.frame)
                        + ", which the model does not have");
                }
                const auto& frame = model.frames()[static_cast<std::size_t>(contact.frame)];
                frame_.push_back(contact.frame);
                body_.push_back(frame.parent_body);
                offset_.push_back(force_dimension_);
                kind_.push_back(static_cast<std::uint8_t>(contact.kind));
                reference_.push_back(static_cast<std::uint8_t>(contact.reference));
                placement_.push_back(frame.Xframe);
                force_dimension_ += contact.kind == ContactKind::Point ? 3 : 6;
            }
            num_bodies_ = model.num_bodies();
        }

        int size() const { return static_cast<int>(contacts_.size()); }
        int force_dimension() const { return force_dimension_; }
        int num_bodies() const { return num_bodies_; }
        const std::vector<Contact>& contacts() const { return contacts_; }

        ContactSetView<T> view() const
        {
            return { size(), force_dimension_, frame_.data(), body_.data(), offset_.data(),
                kind_.data(), reference_.data(), placement_.data() };
        }

    private:
        std::vector<Contact> contacts_;
        std::vector<std::int32_t> frame_, body_, offset_;
        std::vector<std::uint8_t> kind_, reference_;
        std::vector<SpatialTransform<T>> placement_;
        int force_dimension_ { };
        int num_bodies_ { };
    };

} // namespace articulus
