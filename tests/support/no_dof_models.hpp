#pragma once

// A model without degrees of freedom and a contact on it: the constrained dynamics have no
// coordinates for the contact forces to act on and reject the pair on every backend.

#include <articulus/articulus.hpp>

#include <vector>

namespace articulus_test::no_dof
{

    // The root alone, with a frame on it.
    template <class T> articulus::Model<T> contact_model()
    {
        articulus::Model<T> model;
        model.add_root();
        model.add_frame(
            "contact", 0, articulus::SE3<T>(articulus::SO3<T>::identity(), { T(0), T(0), T(0.1) }));
        return model;
    }

    inline std::vector<articulus::Contact> contacts()
    {
        return { articulus::Contact {
            0, articulus::ContactKind::Point, articulus::ReferenceFrame::World } };
    }

} // namespace articulus_test::no_dof
