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

#include <articulus/math/constants.hpp>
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
     * @brief How the constrained dynamics are solved.
     *
     * `Recursive` iterates on the forces with ABA on the penalized inertias (@f$O(N_b)@f$ per refinement).
     * `Direct` solves the Delassus system: CRBA's @f$M=L^{\mathsf T}DL@f$ factored on the tree's sparsity,
     * @f$G=J_cM^{-1}J_c^{\mathsf T}@f$ from that factor, and its Cholesky factorization, exact whenever @f$G@f$ is not
     * singular. For redundant contacts (a singular @f$G@f$) it refines proximally with `mu`, or with `mu` 0 takes the
     * least-norm solution of @f$G@f$'s eigendecomposition.
     */
    // clang-format on
    enum class ConstraintSolver : std::uint8_t
    {
        Recursive,
        Direct,
    };

    // clang-format off
    /**
     * @brief Settings of the constrained dynamics (`constrained_aba`, `impulse_dynamics`).
     *
     * The contacts are solved by a proximal (augmented-Lagrangian) iteration whose inner solve is ABA with each
     * contact's constrained directions given a stiffness @f$1/\mu@f$. Each refinement shrinks the error along an
     * eigenvector of the Delassus matrix with eigenvalue @f$\sigma@f$ by @f$\mu/(\mu+\sigma)@f$: smaller `mu`
     * converges in fewer refinements but conditions the inner solve worse, and the solution carries a roundoff of about
     * @f$\epsilon/\mu@f$ relative to its size. `mu` starts at `mu` and decreases when the refinements stall. The
     * iteration stops once the norm of the contact accelerations' residual is below `tolerance`, or after
     * `max_iterations` refinements; the forces' error is then about `tolerance` over the Delassus matrix's smallest
     * eigenvalue. The `Direct` solver uses `mu` only for a singular Delassus matrix.
     *
     * `Kp` and `Kd` are Baumgarte gains: the contacts drive the frame-independent contact
     * accelerations to zero (classical point acceleration @f$R^{\mathsf T}\ddot p = 0@f$ for
     * `Point` contacts, and spatial acceleration @f$J_c a + \dot J_c v = 0@f$ for `Wrench`
     * contacts, with @f$+K_d J_c v + K_p e@f$ where @f$e@f$ is the placement error of each
     * contact frame against its reference when references are given). Note that for a `Local`
     * `Point` contact this is the frame-independent classical acceleration (identical across
     * `Local`, `LocalWorldAligned`, and `World`), which differs from
     * @f$\frac{d}{dt}(J_{c,\mathrm{local}} v)@f$ by @f$-\omega\times v@f$.
     *
     * With `warm_start` the `Recursive` solver starts from the forces already in its output (`lambda` of
     * `constrained_aba`, `impulse` of `impulse_dynamics`), in the contacts' coordinates, instead of zero: passing
     * back the previous step's forces in a simulation loop typically leaves nothing to refine. With redundant
     * contacts the forces then converge to the solution nearest that guess (in the contacts' frames) rather than to
     * the one of least norm. The `Direct` solver ignores it.
     */
    // clang-format on
    template <class T> struct ConstraintSettings
    {
        ConstraintSolver solver { ConstraintSolver::Recursive };
        T mu { math::constants<T>::epsilon > T(1e-12) ? T(1e-3) : T(1e-4) };
        int max_iterations { 50 };
        T tolerance { math::constants<T>::epsilon > T(1e-12) ? T(1e-5) : T(1e-10) };
        // Adaptive mu: when a refinement does not shrink the residual's norm by `mu_stall`, mu is
        // multiplied by `mu_decrease`, down to `mu_min` (mu_min = mu keeps it fixed).
        T mu_min { math::constants<T>::epsilon > T(1e-12) ? T(1e-5) : T(1e-9) };
        T mu_decrease { T(0.1) };
        T mu_stall { T(0.5) };
        T Kp { };
        T Kd { };
        // Start from the forces in the output array instead of zero (Recursive only).
        bool warm_start { false };
    };

    /** @brief What the iteration of the constrained dynamics did: refinements taken, final
     * residual, whether the residual met the tolerance, and whether the constraint RHS was
     * compatible with the contact Jacobian range. */
    template <class T> struct ConstraintResult
    {
        int iterations { };
        T residual { };
        bool converged { true };
        bool compatible { true };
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
                if (contact.kind != ContactKind::Point && contact.kind != ContactKind::Wrench) {
                    throw std::invalid_argument(
                        "ContactSet: contact " + std::to_string(index) + " has an invalid kind");
                }
                if (contact.reference != ReferenceFrame::Local
                    && contact.reference != ReferenceFrame::World
                    && contact.reference != ReferenceFrame::LocalWorldAligned) {
                    throw std::invalid_argument("ContactSet: contact " + std::to_string(index)
                        + " has an invalid reference frame");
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
