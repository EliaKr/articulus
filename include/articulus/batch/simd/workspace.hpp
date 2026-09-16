#pragma once

#include <articulus/model/model.hpp>
#include <articulus/simd/pack.hpp>

#include <stdexcept>

namespace articulus::simd
{

    // CPU SIMD lanes represent independent robots. The workspace owns the
    // execution shape now and will own packed kinematics/dynamics scratch as
    // those algorithms are added. Configuration algorithms only need its
    // batch metadata and therefore do not allocate intermediate storage here.
    template <class T, int Width = native_width_v<T>> class Workspace
    {
    public:
        static_assert(Width > 0, "SIMD workspace width must be positive");

        Workspace(const Model<T>& model, int batch_size) :
            model_(&model),
            batch_size_(batch_size),
            packed_batch_size_((batch_size + Width - 1) / Width)
        {
            if (batch_size < 0) {
                throw std::invalid_argument("SIMD batch size cannot be negative");
            }
        }

        const Model<T>& model() const { return *model_; }
        int batch_size() const { return batch_size_; }
        int packed_batch_size() const { return packed_batch_size_; }

    private:
        const Model<T>* model_ { };
        int batch_size_ { };
        int packed_batch_size_ { };
    };

} // namespace articulus::simd
