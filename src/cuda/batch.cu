#include <articulus/batch/cuda/batch.hpp>

#include "detail/launch.hpp"

namespace articulus::cuda
{

    namespace detail
    {
        namespace
        {

            template <class T>
            __global__ void scatter_robot_words_kernel(
                T* dst, const T* src, const int* robots, int count, int words)
            {
                const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
                if (i >= count) {
                    return;
                }
                T* robot_dst = dst + static_cast<std::size_t>(robots[i]) * words;
                const T* robot_src = src + static_cast<std::size_t>(i) * words;
                for (int word = 0; word < words; ++word) {
                    robot_dst[word] = robot_src[word];
                }
            }

            template <class T>
            __global__ void scatter_robot_rows_kernel(
                T* dst, const T* src, const int* robots, int count, int words, int batch_size)
            {
                const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
                if (i >= count) {
                    return;
                }
                const int robot = robots == nullptr ? i : robots[i];
                if (robot < 0 || robot >= batch_size) {
                    return;
                }
                T* robot_dst = dst + static_cast<std::size_t>(robot) * words;
                const T* robot_src = src + static_cast<std::size_t>(i) * words;
                for (int word = 0; word < words; ++word) {
                    robot_dst[word] = robot_src[word];
                }
            }

            // One thread per robot: its compact inertias and, as Model::joint_inertia_tolerances
            // (the same sums in the same order), the floor of every body's subtree.
            template <class T>
            __global__ void inertia_rows_kernel(T* inertias, T* tolerances, const T* mass,
                const T* com, const T* inertia_com, const int* robots, int count, int batch_size,
                int bodies, const T* geometry, T scale)
            {
                const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
                if (i >= count) {
                    return;
                }
                const int robot = robots == nullptr ? i : robots[i];
                if (robot < 0 || robot >= batch_size) {
                    return;
                }
                constexpr int words = Model<T>::joint_inertia_tolerance_geometry_words;
                const std::size_t row = static_cast<std::size_t>(i) * bodies;
                const T* m = mass + row;
                const T* c = com + row * 3;
                const T* I = inertia_com + row * 9;
                T* compact = inertias + static_cast<std::size_t>(robot) * bodies * 10;
                T* floor = tolerances + static_cast<std::size_t>(robot) * bodies;
                for (int body = 0; body < bodies; ++body) {
                    T* out = compact + body * 10;
                    const T* inertia = I + body * 9;
                    out[0] = m[body];
                    out[1] = c[body * 3];
                    out[2] = c[body * 3 + 1];
                    out[3] = c[body * 3 + 2];
                    out[4] = inertia[0];
                    out[5] = inertia[1];
                    out[6] = inertia[2];
                    out[7] = inertia[4];
                    out[8] = inertia[5];
                    out[9] = inertia[8];
                }
                for (int slot = 0; slot < bodies; ++slot) {
                    T angular_scale = T(0), cross_scale = T(0), linear_scale = T(0);
                    for (int body = slot; body < bodies; ++body) {
                        T distance = T(0);
                        int ancestor = body;
                        while (ancestor > slot) {
                            distance += geometry[ancestor * words + 2];
                            ancestor = static_cast<int>(geometry[ancestor * words]);
                        }
                        if (ancestor != slot) {
                            continue;
                        }
                        const T* center = c + body * 3;
                        const T* inertia = I + body * 9;
                        const T body_mass = fabs(m[body]);
                        const T reach = distance
                            + math::sqrt(center[0] * center[0] + center[1] * center[1]
                                + center[2] * center[2]);
                        angular_scale += fabs(inertia[0] + inertia[4] + inertia[8])
                            + body_mass * reach * reach;
                        cross_scale += body_mass * reach;
                        linear_scale += body_mass;
                    }
                    const T* entry = geometry + slot * words;
                    T largest = T(0);
                    for (int column = 0; column < static_cast<int>(entry[1]); ++column) {
                        const T angular = entry[3 + 2 * column];
                        const T linear = entry[4 + 2 * column];
                        const T column_scale = angular * angular * angular_scale
                            + T(2) * angular * linear * cross_scale
                            + linear * linear * linear_scale;
                        largest = column_scale > largest ? column_scale : largest;
                    }
                    floor[slot] = scale * largest;
                }
            }

        } // namespace

        template <class T>
        void scatter_robot_rows(T* dst, const T* src, const int* robots, int count, int words,
            int batch_size, cudaStream_t stream)
        {
            launch_kernel(count, 256, scatter_robot_rows_kernel<T>, stream, "scatter_robot_rows",
                dst, src, robots, count, words, batch_size);
        }

        template <class T>
        void upload_inertia_rows(T* inertias, T* tolerances, const T* mass, const T* com,
            const T* inertia_com, const int* robots, int count, int batch_size, int bodies,
            const T* geometry, cudaStream_t stream)
        {
            launch_kernel(count, 128, inertia_rows_kernel<T>, stream, "upload_inertia_rows",
                inertias, tolerances, mass, com, inertia_com, robots, count, batch_size, bodies,
                geometry, Model<T>::joint_inertia_tolerance_scale());
        }

        template void scatter_robot_rows<float>(
            float*, const float*, const int*, int, int, int, cudaStream_t);
        template void scatter_robot_rows<double>(
            double*, const double*, const int*, int, int, int, cudaStream_t);
        template void upload_inertia_rows<float>(float*, float*, const float*, const float*,
            const float*, const int*, int, int, int, const float*, cudaStream_t);
        template void upload_inertia_rows<double>(double*, double*, const double*, const double*,
            const double*, const int*, int, int, int, const double*, cudaStream_t);

        template <class T>
        void scatter_robot_words(T* dst, const T* src, const int* robots, int count, int words)
        {
            launch_kernel(count, 256, scatter_robot_words_kernel<T>, cudaStream_t { },
                "scatter_robot_words", dst, src, robots, count, words);
        }

        template void scatter_robot_words<float>(float*, const float*, const int*, int, int);
        template void scatter_robot_words<double>(double*, const double*, const int*, int, int);

    } // namespace detail

    template class DeviceModel<float>;
    template class DeviceModel<double>;
    template class Batch<float>;
    template class Batch<double>;

} // namespace articulus::cuda
