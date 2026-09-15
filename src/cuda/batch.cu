#include <articulus/batch/cuda/batch.hpp>

namespace articulus::cuda
{

    template class DeviceModel<float>;
    template class DeviceModel<double>;
    template class Batch<float>;
    template class Batch<double>;

} // namespace articulus::cuda
