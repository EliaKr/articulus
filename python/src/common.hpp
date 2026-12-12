#pragma once

// Shared helpers of the nanobind bindings: model wrapper, array conversions and output handling.

// Python.h (via nanobind) must be included before any standard library header so pyconfig.h's
// _POSIX_C_SOURCE / _XOPEN_SOURCE definitions do not collide with glibc's <features.h>.
// clang-format off
#include <nanobind/nanobind.h>
// clang-format on

#include <articulus/algorithm/derivative_workspace.hpp>
#include <articulus/algorithm/jvp_workspace.hpp>
#include <articulus/algorithm/parameter_derivatives.hpp>
#include <articulus/algorithm/parameter_regressor.hpp>
#include <articulus/algorithm/vjp_workspace.hpp>
#include <articulus/articulus.hpp>

#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace articulus_py
{

    namespace nb = nanobind;
    using namespace nb::literals;

    // A read-only, C-contiguous, host input array: a pointer and the shape. It is read through the
    // buffer protocol when the argument already is a C-contiguous array of the model's dtype (numpy
    // arrays are; this is the fast path: nanobind's own array import costs about 0.2 us per
    // argument), and otherwise converted by nanobind (other dtypes and layouts are copied; lists
    // are rejected). See the type_caster below.
    template <class T, int Rank> struct FastIn
    {
        const T* pointer { nullptr };
        std::size_t extents[Rank] { };

        const T* data() const { return pointer; }
        std::size_t shape(std::size_t axis) const { return extents[axis]; }
        std::size_t ndim() const { return Rank; }

        std::size_t size() const
        {
            std::size_t count = 1;
            for (const std::size_t extent : extents) {
                count *= extent;
            }
            return count;
        }
    };
    template <class T> using In1 = FastIn<T, 1>;
    template <class T> using In2 = FastIn<T, 2>;
    template <class T> using In3 = FastIn<T, 3>;
    template <class T> using In4 = FastIn<T, 4>;

    // Whether a buffer-protocol format string ("d", "<d", "=f", ...) names the native scalar T.
    inline bool host_is_little_endian() noexcept
    {
        const std::uint16_t one = 1;
        return *reinterpret_cast<const unsigned char*>(&one) == 1;
    }

    template <class T> bool buffer_format_is(const char* format)
    {
        if (format == nullptr) {
            return false;
        }
        const char native_endian = host_is_little_endian() ? '<' : '>';
        if (*format == native_endian || *format == '=' || *format == '@') {
            ++format;
        }
        return format[0] == (std::is_same_v<T, double> ? 'd' : 'f') && format[1] == '\0';
    }

    // Writable outputs of an `out=` argument (never converted: the caller's buffer is written).
    template <class T> using Out1 = nb::ndarray<T, nb::ndim<1>, nb::device::cpu, nb::c_contig>;
    template <class T> using Out2C = nb::ndarray<T, nb::ndim<2>, nb::device::cpu, nb::c_contig>;
    template <class T> using Out2F = nb::ndarray<T, nb::ndim<2>, nb::device::cpu, nb::f_contig>;
    template <class T> using Out3C = nb::ndarray<T, nb::ndim<3>, nb::device::cpu, nb::c_contig>;

    // A workspace or batch sized for an earlier topology of its model (see PyModel::topology).
    inline void require_topology(std::uint64_t built, std::uint64_t current, const char* what)
    {
        if (built != current) {
            throw std::invalid_argument(std::string(what)
                + " was created before its model changed structure (add_body, add_frame, ...); "
                  "create it again");
        }
    }

    // The Python `Model`: the C++ model plus the default workspaces used when a call does not
    // pass one. Any structural change drops them (a workspace is sized for its model) and moves
    // `topology`, which the caller's own workspaces and batches check before every use.
    template <class T> struct PyModel
    {
        articulus::Model<T> model;
        std::uint64_t topology { };
        std::unique_ptr<articulus::Workspace<T>> workspace;
        std::unique_ptr<articulus::DerivativeWorkspace<T>> derivatives;
        std::unique_ptr<articulus::JvpWorkspace<T>> jvp;
        std::unique_ptr<articulus::VjpWorkspace<T>> vjp;

        PyModel() = default;
        explicit PyModel(articulus::Model<T> value) : model(std::move(value)) { }
        PyModel(const PyModel&) = delete;
        PyModel& operator=(const PyModel&) = delete;

        void invalidate()
        {
            ++topology;
            workspace.reset();
            derivatives.reset();
            jvp.reset();
            vjp.reset();
        }

        articulus::Workspace<T>& default_workspace()
        {
            if (!workspace) {
                workspace = std::make_unique<articulus::Workspace<T>>(model);
            }
            return *workspace;
        }

        articulus::DerivativeWorkspace<T>& default_derivatives()
        {
            if (!derivatives) {
                derivatives = std::make_unique<articulus::DerivativeWorkspace<T>>(model);
            }
            return *derivatives;
        }

        articulus::JvpWorkspace<T>& default_jvp()
        {
            if (!jvp) {
                jvp = std::make_unique<articulus::JvpWorkspace<T>>(model);
            }
            return *jvp;
        }

        articulus::VjpWorkspace<T>& default_vjp()
        {
            if (!vjp) {
                vjp = std::make_unique<articulus::VjpWorkspace<T>>(model);
            }
            return *vjp;
        }
    };

    // The Python `Workspace`: scratch for one model, for callers that need their own (one per
    // thread) or want to control allocation. It keeps the model alive.
    template <class T> struct PyWorkspace
    {
        articulus::Workspace<T> workspace;
        articulus::DerivativeWorkspace<T> derivatives;
        articulus::JvpWorkspace<T> jvp;
        articulus::VjpWorkspace<T> vjp;
        std::uint64_t topology;
        explicit PyWorkspace(PyModel<T>& model) :
            workspace(model.model),
            derivatives(model.model),
            jvp(model.model),
            vjp(model.model),
            topology(model.topology)
        { }
        PyWorkspace(const PyWorkspace&) = delete;
        PyWorkspace& operator=(const PyWorkspace&) = delete;
    };

    template <class T>
    articulus::Workspace<T>& pick_workspace(PyModel<T>& model, PyWorkspace<T>* workspace)
    {
        if (workspace == nullptr) {
            return model.default_workspace();
        }
        require_topology(workspace->topology, model.topology, "Workspace");
        return workspace->workspace;
    }

    template <class T>
    articulus::DerivativeWorkspace<T>& pick_derivatives(
        PyModel<T>& model, PyWorkspace<T>* workspace)
    {
        if (workspace == nullptr) {
            return model.default_derivatives();
        }
        require_topology(workspace->topology, model.topology, "Workspace");
        return workspace->derivatives;
    }

    template <class T>
    articulus::JvpWorkspace<T>& pick_jvp(PyModel<T>& model, PyWorkspace<T>* workspace)
    {
        if (workspace == nullptr) {
            return model.default_jvp();
        }
        require_topology(workspace->topology, model.topology, "Workspace");
        return workspace->jvp;
    }

    template <class T>
    articulus::VjpWorkspace<T>& pick_vjp(PyModel<T>& model, PyWorkspace<T>* workspace)
    {
        if (workspace == nullptr) {
            return model.default_vjp();
        }
        require_topology(workspace->topology, model.topology, "Workspace");
        return workspace->vjp;
    }

    // Runs native code that touches no Python object. With `release_gil` the GIL is released around
    // it, so other Python threads run meanwhile. `mutex` serializes concurrent use of one batch
    // object: it is taken only after the GIL is released, so a thread waiting for it never holds
    // the GIL that the running thread needs to finish (no deadlock). Exceptions propagate after the
    // GIL is reacquired.
    template <class Function>
    void run_native(std::mutex& mutex, bool release_gil, Function&& function)
    {
        if (release_gil) {
            nb::gil_scoped_release release;
            std::lock_guard<std::mutex> lock(mutex);
            function();
        } else {
            std::lock_guard<std::mutex> lock(mutex);
            function();
        }
    }

    inline void require(bool condition, const std::string& message)
    {
        if (!condition) {
            throw nb::value_error(message.c_str());
        }
    }

    // Per-robot parameters of a batch, robot-major: mass (batch, bodies), com (batch, bodies, 3),
    // inertia_com (batch, bodies, 3, 3) into inertias[robot * bodies + body]. `batch` is the
    // number of robots being uploaded.
    template <class T>
    std::vector<articulus::SpatialInertia<T>> inertias_from_arrays(const In2<T>& mass,
        const In3<T>& com, const In4<T>& inertia_com, std::size_t bodies, std::size_t batch)
    {
        require(mass.shape(0) == batch && mass.shape(1) == bodies,
            "mass must have shape (batch, num_bodies)");
        require(com.shape(0) == batch && com.shape(1) == bodies && com.shape(2) == 3,
            "com must have shape (batch, num_bodies, 3)");
        require(inertia_com.shape(0) == batch && inertia_com.shape(1) == bodies
                && inertia_com.shape(2) == 3 && inertia_com.shape(3) == 3,
            "inertia_com must have shape (batch, num_bodies, 3, 3)");
        std::vector<articulus::SpatialInertia<T>> inertias(bodies * batch);
        for (std::size_t index = 0; index < bodies * batch; ++index) {
            articulus::SpatialInertia<T>& inertia = inertias[index];
            inertia.mass = mass.data()[index];
            const T* center = com.data() + index * 3;
            inertia.center = { center[0], center[1], center[2] };
            std::copy_n(inertia_com.data() + index * 9, 9, inertia.inertia_com.v);
        }
        return inertias;
    }

    template <class T> articulus::SE3<T> se3_from_quat_trans(const T* p)
    {
        for (int k = 0; k < 7; ++k) {
            require(std::isfinite(p[k]), "body placement must be finite");
        }
        const articulus::Quaternion<T> q { p[0], p[1], p[2], p[3] };
        const T tol = T(64) * articulus::math::constants<T>::sqrt_epsilon;
        require(std::abs(q.squared_norm() - T(1)) <= tol,
            "body placement quaternion must be unit length");
        return { articulus::SO3<T>(q.normalized().unit_matrix()), { p[4], p[5], p[6] } };
    }

    // A (batch, num_bodies, 7) array of [qw, qx, qy, qz, tx, ty, tz] poses as the uploads take
    // them.
    template <class T>
    std::vector<articulus::SE3<T>> placements_from_array(
        const In3<T>& placements, std::size_t bodies, std::size_t batch)
    {
        require(placements.shape(0) == batch && placements.shape(1) == bodies
                && placements.shape(2) == 7,
            "placements must have shape (batch, num_bodies, 7)");
        std::vector<articulus::SE3<T>> result(bodies * batch);
        for (std::size_t index = 0; index < bodies * batch; ++index) {
            result[index] = se3_from_quat_trans(placements.data() + index * 7);
        }
        return result;
    }

    // A (batch, num_bodies, 3) array of link translation vectors as upload_translations takes them.
    template <class T>
    std::vector<articulus::Vec3<T>> translations_from_array(
        const In3<T>& translations, std::size_t bodies, std::size_t batch)
    {
        require(translations.shape(0) == batch && translations.shape(1) == bodies
                && translations.shape(2) == 3,
            "translations must have shape (batch, num_bodies, 3)");
        std::vector<articulus::Vec3<T>> result(bodies * batch);
        for (std::size_t index = 0; index < bodies * batch; ++index) {
            const T* t = translations.data() + index * 3;
            result[index] = { t[0], t[1], t[2] };
        }
        return result;
    }

    // A (batch, nv) array of joint values as the uploads take them.
    template <class T>
    std::vector<T> joint_values_from_array(
        const In2<T>& values, std::size_t nv, std::size_t batch, const char* name)
    {
        require(values.shape(0) == batch && values.shape(1) == nv,
            std::string(name) + " must have shape (batch, nv)");
        return std::vector<T>(values.data(), values.data() + values.size());
    }

    // gravity (batch, 3) into one vector per robot.
    template <class T>
    std::vector<articulus::Vec3<T>> gravity_from_array(const In2<T>& gravity, std::size_t batch)
    {
        require(gravity.shape(0) == batch && gravity.shape(1) == 3,
            "gravity must have shape (batch, 3)");
        std::vector<articulus::Vec3<T>> vectors(batch);
        for (std::size_t robot = 0; robot < batch; ++robot) {
            vectors[robot] = { gravity.data()[3 * robot], gravity.data()[3 * robot + 1],
                gravity.data()[3 * robot + 2] };
        }
        return vectors;
    }

    template <class Array>
    void check_size(const Array& array, std::size_t expected, const char* name)
    {
        require(array.size() == expected,
            std::string(name) + " has " + std::to_string(array.size()) + " elements, expected "
                + std::to_string(expected));
    }

    // Per-call size checks of the inputs. Like the library's require_* checks they are compiled in
    // only with ARTICULUS_ENABLE_RUNTIME_VALIDATION; with it off, the caller passes the documented
    // sizes.
    template <class Array>
    void require_size(const Array& array, std::size_t expected, const char* name)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        check_size(array, expected, name);
#else
        (void)array;
        (void)expected;
        (void)name;
#endif
    }

    template <class Array>
    void require_size(const std::optional<Array>& array, std::size_t expected, const char* name)
    {
        if (array) {
            require_size(*array, expected, name);
        }
    }

    template <class Array>
    void require_shape(const Array& array, std::size_t rows, std::size_t cols, const char* name)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        require(array.shape(0) == rows && array.shape(1) == cols,
            std::string(name) + " has shape (" + std::to_string(array.shape(0)) + ", "
                + std::to_string(array.shape(1)) + "), expected (" + std::to_string(rows) + ", "
                + std::to_string(cols) + ")");
#else
        (void)array;
        (void)rows;
        (void)cols;
        (void)name;
#endif
    }

    template <class Array>
    void require_shape(
        const std::optional<Array>& array, std::size_t rows, std::size_t cols, const char* name)
    {
        if (array) {
            require_shape(*array, rows, cols, name);
        }
    }

    // Owns a heap buffer for a returned array.
    template <class T> struct Owned
    {
        std::vector<T>* storage { };
        nb::capsule owner;

        explicit Owned(std::size_t count) : storage(new std::vector<T>(count))
        {
            owner = nb::capsule(storage,
                [](void* pointer) noexcept { delete static_cast<std::vector<T>*>(pointer); });
        }

        T* data() { return storage->data(); }
    };

    // A host buffer handed to NumPy like Owned, but left uninitialized: for outputs the callee
    // overwrites whole (a device download), where zero-filling first costs about as much as a
    // quarter of the copy.
    template <class T> struct Uninitialized
    {
        T* values { };
        nb::capsule owner;

        explicit Uninitialized(std::size_t count) : values(new T[count])
        {
            owner = nb::capsule(
                values, [](void* pointer) noexcept { delete[] static_cast<T*>(pointer); });
        }

        T* data() { return values; }
    };

    // values[i] *= factor, a cotangent's scale applied to a gradient.
    template <class T> void scale(T* values, std::size_t count, T factor)
    {
        if (factor != T(1)) {
            for (std::size_t i = 0; i < count; ++i) {
                values[i] *= factor;
            }
        }
    }

    template <class T> nb::object make_vector(Owned<T>& buffer, std::size_t n)
    {
        return nb::cast(nb::ndarray<nb::numpy, T, nb::ndim<1>>(buffer.data(), { n }, buffer.owner));
    }

    inline nb::object make_bool_vector(const std::vector<std::uint8_t>& values)
    {
        bool* data = new bool[values.size() == 0 ? 1 : values.size()];
        for (std::size_t i = 0; i < values.size(); ++i) {
            data[i] = values[i] != 0;
        }
        nb::capsule owner(
            data, [](void* pointer) noexcept { delete[] static_cast<bool*>(pointer); });
        return nb::cast(nb::ndarray<nb::numpy, bool, nb::ndim<1>>(data, { values.size() }, owner));
    }

    // Matrix stored row-major (`out[row * cols + col]`) or column-major.
    template <class T>
    nb::object make_matrix(Owned<T>& buffer, std::size_t rows, std::size_t cols, bool column_major)
    {
        const std::int64_t row_stride = column_major ? 1 : static_cast<std::int64_t>(cols);
        const std::int64_t col_stride = column_major ? static_cast<std::int64_t>(rows) : 1;
        return nb::cast(nb::ndarray<nb::numpy, T, nb::ndim<2>>(
            buffer.data(), { rows, cols }, buffer.owner, { row_stride, col_stride }));
    }

    // A view of `buffer` with arbitrary (element) strides, used to present column-major
    // (Jacobian) blocks with their (rows, cols) axes without copying.
    template <class T>
    nb::object make_strided3(Owned<T>& buffer, std::size_t a, std::size_t b, std::size_t c,
        std::int64_t stride_a, std::int64_t stride_b, std::int64_t stride_c)
    {
        return nb::cast(nb::ndarray<nb::numpy, T, nb::ndim<3>>(
            buffer.data(), { a, b, c }, buffer.owner, { stride_a, stride_b, stride_c }));
    }

    template <class T>
    nb::object make_strided4(Owned<T>& buffer, std::size_t a, std::size_t b, std::size_t c,
        std::size_t d, std::int64_t stride_a, std::int64_t stride_b, std::int64_t stride_c,
        std::int64_t stride_d)
    {
        return nb::cast(nb::ndarray<nb::numpy, T, nb::ndim<4>>(buffer.data(), { a, b, c, d },
            buffer.owner, { stride_a, stride_b, stride_c, stride_d }));
    }

    template <class T>
    nb::object make_tensor(Owned<T>& buffer, std::size_t a, std::size_t b, std::size_t c)
    {
        return nb::cast(nb::ndarray<nb::numpy, T, nb::ndim<3>>(buffer.data(), { a, b, c },
            buffer.owner, { static_cast<std::int64_t>(b * c), static_cast<std::int64_t>(c), 1 }));
    }

    // numpy.empty(shape, dtype, order) with the module's functions cached (leaked on purpose: they
    // must outlive interpreter finalization order problems).
    template <class T>
    nb::object new_numpy_array(const std::vector<std::size_t>& shape, bool column_major)
    {
        static nb::object* empty = new nb::object(nb::module_::import_("numpy").attr("empty"));
        static nb::object* dtype = new nb::object(
            nb::module_::import_("numpy").attr(std::is_same_v<T, double> ? "float64" : "float32"));
        static nb::object* c_order = new nb::object(nb::str("C"));
        static nb::object* f_order = new nb::object(nb::str("F"));
        PyObject* raw_dimensions = PyTuple_New(static_cast<Py_ssize_t>(shape.size()));
        if (raw_dimensions == nullptr) {
            throw nb::python_error();
        }
        nb::object dimensions = nb::steal(raw_dimensions);
        for (std::size_t axis = 0; axis < shape.size(); ++axis) {
            PyObject* extent = PyLong_FromSize_t(shape[axis]);
            if (extent == nullptr) {
                throw nb::python_error();
            }
            PyTuple_SET_ITEM(dimensions.ptr(), static_cast<Py_ssize_t>(axis), extent);
        }
        PyObject* arguments[3]
            = { dimensions.ptr(), dtype->ptr(), (column_major ? f_order : c_order)->ptr() };
        PyObject* result = PyObject_Vectorcall(empty->ptr(), arguments, 3, nullptr);
        if (result == nullptr) {
            throw nb::python_error();
        }
        return nb::steal(result);
    }

    // An output array: the caller's `out=` buffer (checked) or a new one. `Array` fixes the layout
    // (Out1 / Out2C / Out2F / Out3C).
    template <class T, class Array> struct Output
    {
        nb::object object;
        T* data { };
        std::optional<Array> held_array;
        Py_buffer view { };
        bool holds_view { false };

        Output(const Output&) = delete;
        Output& operator=(const Output&) = delete;

        ~Output()
        {
            if (holds_view) {
                PyBuffer_Release(&view);
            }
        }

        // `shape` is the expected shape; `column_major` selects the layout of a fresh 2-D array.
        Output(const nb::object& out, std::vector<std::size_t> shape, const char* name,
            bool column_major = false)
        {
            if (out.is_none()) {
                // A new numpy array made by numpy.empty: cheaper than wrapping a C++ buffer (no
                // capsule, no DLPack round trip). Its data pointer stays valid as long as `object`
                // lives.
                object = new_numpy_array<T>(shape, column_major);
                Py_buffer raw;
                if (PyObject_GetBuffer(object.ptr(), &raw, PyBUF_ANY_CONTIGUOUS) != 0) {
                    throw nb::python_error(); // the Python error (set by the failed call) is
                                              // propagated
                }
                data = static_cast<T*>(raw.buf);
                PyBuffer_Release(&raw);
                return;
            }
            // Fast path: a writable buffer that already has the right layout and dtype.
            if (PyObject_CheckBuffer(out.ptr())) {
                const int layout = column_major ? PyBUF_F_CONTIGUOUS : PyBUF_C_CONTIGUOUS;
                if (PyObject_GetBuffer(out.ptr(), &view, PyBUF_WRITABLE | PyBUF_FORMAT | layout)
                    == 0) {
                    if (view.ndim == static_cast<int>(shape.size())
                        && view.itemsize == static_cast<Py_ssize_t>(sizeof(T))
                        && buffer_format_is<T>(view.format)) {
                        const std::vector<Py_ssize_t> extents(view.shape, view.shape + view.ndim);
                        if (!same_shape(extents, shape)) {
                            PyBuffer_Release(&view);
                            throw_shape(extents, shape, name);
                        }
                        holds_view = true;
                        data = static_cast<T*>(view.buf);
                        object = out;
                        return;
                    }
                    PyBuffer_Release(&view);
                } else {
                    PyErr_Clear();
                }
            }
            try {
                held_array.emplace(nb::cast<Array>(out, false));
            } catch (const nb::cast_error&) {
                throw nb::value_error((std::string(name)
                    + " must be a writable, contiguous array of the model's dtype and layout")
                        .c_str());
            }
            std::vector<Py_ssize_t> extents(shape.size());
            for (std::size_t axis = 0; axis < shape.size(); ++axis) {
                extents[axis] = static_cast<Py_ssize_t>(held_array->shape(axis));
            }
            if (!same_shape(extents, shape)) {
                held_array.reset();
                throw_shape(extents, shape, name);
            }
            data = held_array->data();
            object = out;
        }

        static bool same_shape(
            const std::vector<Py_ssize_t>& extents, const std::vector<std::size_t>& shape)
        {
            for (std::size_t axis = 0; axis < shape.size(); ++axis) {
                if (extents[axis] != static_cast<Py_ssize_t>(shape[axis])) {
                    return false;
                }
            }
            return true;
        }

        [[noreturn]] static void throw_shape(const std::vector<Py_ssize_t>& extents,
            const std::vector<std::size_t>& shape, const char* name)
        {
            const auto format = [](const auto& values) {
                std::string text = "(";
                for (std::size_t axis = 0; axis < values.size(); ++axis) {
                    text += (axis ? ", " : "") + std::to_string(values[axis]);
                }
                return text + (values.size() == 1 ? ",)" : ")");
            };
            throw nb::value_error((
                std::string(name) + " has shape " + format(extents) + ", expected " + format(shape))
                    .c_str());
        }
    };

    template <class T>
    Output<T, Out1<T>> vector_output(const nb::object& out, std::size_t n, const char* name = "out")
    {
        return Output<T, Out1<T>>(out, { n }, name);
    }

    // 2-D C-order output.
    template <class T>
    Output<T, Out2C<T>> matrix_output(
        const nb::object& out, std::size_t rows, std::size_t cols, const char* name = "out")
    {
        return Output<T, Out2C<T>>(out, { rows, cols }, name, false);
    }

    // 2-D Fortran-order output (`out[row + rows * col]`), the layout of the library's Jacobians.
    template <class T>
    Output<T, Out2F<T>> jacobian_output(
        const nb::object& out, std::size_t rows, std::size_t cols, const char* name = "out")
    {
        return Output<T, Out2F<T>>(out, { rows, cols }, name, true);
    }

    template <class T>
    Output<T, Out3C<T>> tensor_output(const nb::object& out, std::size_t a, std::size_t b,
        std::size_t c, const char* name = "out")
    {
        return Output<T, Out3C<T>>(out, { a, b, c }, name);
    }

    // ---- small geometry conversions ------------------------------------------------------

    template <class T> articulus::Vec3<T> to_vec3(const In1<T>& value, const char* name)
    {
        check_size(value, 3, name);
        return { value.data()[0], value.data()[1], value.data()[2] };
    }

    // A pose from a 4 x 4 (or 3 x 4) homogeneous matrix, row-major.
    template <class T> articulus::SE3<T> to_se3(const In2<T>& value, const char* name)
    {
        require(value.shape(1) == 4 && (value.shape(0) == 4 || value.shape(0) == 3),
            std::string(name) + " must be a 4x4 (or 3x4) homogeneous matrix");
        const T* m = value.data();
        return { articulus::SO3<T>(
                     articulus::Mat3<T> { m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10] }),
            { m[3], m[7], m[11] } };
    }

    template <class T> void write_se3(const articulus::SE3<T>& pose, T* out)
    {
        const auto& r = pose.rotation.matrix();
        out[0] = r(0, 0);
        out[1] = r(0, 1);
        out[2] = r(0, 2);
        out[3] = pose.translation.x;
        out[4] = r(1, 0);
        out[5] = r(1, 1);
        out[6] = r(1, 2);
        out[7] = pose.translation.y;
        out[8] = r(2, 0);
        out[9] = r(2, 1);
        out[10] = r(2, 2);
        out[11] = pose.translation.z;
        out[12] = 0;
        out[13] = 0;
        out[14] = 0;
        out[15] = 1;
    }

    // Packs one SE3 per (robot, body), robot-major, into a (robots, bodies, 4, 4) array of
    // homogeneous matrices: the batch-first layout the Python API returns poses in, for both the
    // SIMD and CUDA backends.
    template <class T>
    nb::object pack_poses(
        std::size_t bodies, std::size_t robots, const std::vector<articulus::SE3<T>>& poses)
    {
        Owned<T> buffer(robots * bodies * 16);
        for (std::size_t index = 0; index < robots * bodies; ++index) {
            write_se3(poses[index], buffer.data() + index * 16);
        }
        return nb::cast(
            nb::ndarray<nb::numpy, T, nb::ndim<4>>(buffer.data(), { robots, bodies, 4, 4 },
                buffer.owner, { static_cast<std::int64_t>(16 * bodies), 16, 4, 1 }));
    }

    // The contact arguments of a call: the set, its forces (zero when not given) and their
    // tangents, as the algorithms take them. `count` is the number of values each force array
    // holds (force_dimension, times the batch size for a batch). Without a set there are no
    // contacts, and force arrays are refused.
    template <class T> struct ContactArguments
    {
        const articulus::ContactSet<T>* set { };
        std::vector<T> zeros;
        articulus::ContactForces<T> forces { };
        std::size_t count { };

        template <class ValueArray, class TangentArray>
        ContactArguments(const articulus::ContactSet<T>* contacts,
            const std::optional<ValueArray>& values, const std::optional<TangentArray>& tangents,
            std::size_t robots = 1, std::size_t tangent_group = 1) :
            set(contacts)
        {
            require(set != nullptr || (!values && !tangents),
                "contact_forces and contact_force_tangents need contacts=");
            if (set == nullptr) {
                return;
            }
            count = static_cast<std::size_t>(set->force_dimension()) * robots;
            require(!values || values->size() == count,
                "contact_forces must hold force_dimension values per robot");
            require(!tangents || tangents->size() == count * tangent_group,
                "contact_force_tangents must hold force_dimension values per tangent row");
            if (!values) {
                zeros.assign(count, T(0));
            }
            forces = { set, values ? values->data() : zeros.data(),
                tangents ? tangents->data() : nullptr, nullptr };
        }

        explicit operator bool() const { return set != nullptr; }

        // Calls `run()` without contacts, or `run(forces)` with them.
        template <class Run> decltype(auto) call(Run&& run) const
        {
            return set != nullptr ? run(forces) : run();
        }
    };

    // The settings of the constrained dynamics, one class for both precisions: mu, tolerance and
    // mu_min left unset (None) take the precision's defaults of articulus::ConstraintSettings.
    struct PyConstraintSettings
    {
        articulus::ConstraintSolver solver { articulus::ConstraintSolver::Recursive };
        std::optional<double> mu, tolerance, mu_min;
        int max_iterations { 50 };
        double mu_decrease { 0.1 };
        double mu_stall { 0.5 };
        double Kp { };
        double Kd { };

        template <class T> articulus::ConstraintSettings<T> get() const
        {
            articulus::ConstraintSettings<T> settings;
            settings.solver = solver;
            settings.max_iterations = max_iterations;
            settings.mu_decrease = static_cast<T>(mu_decrease);
            settings.mu_stall = static_cast<T>(mu_stall);
            settings.Kp = static_cast<T>(Kp);
            settings.Kd = static_cast<T>(Kd);
            if (mu) {
                settings.mu = static_cast<T>(*mu);
            }
            if (tolerance) {
                settings.tolerance = static_cast<T>(*tolerance);
            }
            if (mu_min) {
                settings.mu_min = static_cast<T>(*mu_min);
            } else if (mu && settings.mu_min > settings.mu) {
                // A mu below the default floor keeps mu fixed rather than being refused.
                settings.mu_min = settings.mu;
            }
            return settings;
        }
    };

    // The settings of a call, the defaults when none are given; checked whatever the build's
    // runtime validation.
    template <class T>
    articulus::ConstraintSettings<T> constraint_settings(const PyConstraintSettings* settings)
    {
        const articulus::ConstraintSettings<T> result
            = settings != nullptr ? settings->get<T>() : articulus::ConstraintSettings<T> { };
        articulus::detail::validate_constraint_settings(result);
        return result;
    }

    // What the iteration did, for both precisions.
    struct PyConstraintResult
    {
        int iterations { };
        double residual { };
        bool converged { true };
        bool compatible { true };

        template <class T>
        explicit PyConstraintResult(const articulus::ConstraintResult<T>& result) :
            iterations(result.iterations),
            residual(static_cast<double>(result.residual)),
            converged(result.converged),
            compatible(result.compatible)
        { }
    };

    inline articulus::ReferenceFrame to_reference(const std::string& name)
    {
        if (name == "local") {
            return articulus::ReferenceFrame::Local;
        }
        if (name == "local_world_aligned") {
            return articulus::ReferenceFrame::LocalWorldAligned;
        }
        if (name == "world") {
            return articulus::ReferenceFrame::World;
        }
        throw nb::value_error("reference must be 'local', 'local_world_aligned' or 'world'");
    }

    // ---- parameter tangents & cotangents (scalar + SIMD host buffers) ----------------------

    inline std::vector<std::size_t> parameter_field_shape(
        const std::string& name, std::size_t rows, std::size_t nb, std::size_t nv, bool batched)
    {
        std::vector<std::size_t> shape;
        if (batched) {
            shape.push_back(rows);
        }
        if (name == "mass") {
            shape.push_back(nb);
        } else if (name == "com" || name == "translations") {
            shape.push_back(nb);
            shape.push_back(3);
        } else if (name == "inertia_com" || name == "placements") {
            shape.push_back(nb);
            shape.push_back(6);
        } else if (name == "inertial_params") {
            shape.push_back(nb);
            shape.push_back(10);
        } else if (name == "gravity") {
            shape.push_back(3);
        } else if (name == "armature" || name == "damping" || name == "friction") {
            shape.push_back(nv);
        } else {
            throw nb::value_error(("unknown parameter name '" + name
                + "'; expected one of mass, com, inertia_com, inertial_params, "
                  "placements, translations, gravity, armature, damping, friction")
                    .c_str());
        }
        return shape;
    }

    template <class T>
    inline T*& parameter_cotangent_slot(
        articulus::ParameterCotangents<T>& cotangents, const std::string& name)
    {
        if (name == "mass") {
            return cotangents.mass;
        }
        if (name == "com") {
            return cotangents.com;
        }
        if (name == "inertia_com") {
            return cotangents.inertia_com;
        }
        if (name == "inertial_params") {
            return cotangents.inertial_params;
        }
        if (name == "placements") {
            return cotangents.placements;
        }
        if (name == "translations") {
            return cotangents.translations;
        }
        if (name == "gravity") {
            return cotangents.gravity;
        }
        if (name == "armature") {
            return cotangents.armature;
        }
        if (name == "damping") {
            return cotangents.damping;
        }
        if (name == "friction") {
            return cotangents.friction;
        }
        throw nb::value_error(("unknown parameter name '" + name + "'").c_str());
    }

    template <class T>
    inline const T*& parameter_tangent_slot(
        articulus::ParameterTangents<T>& tangents, const std::string& name)
    {
        if (name == "mass") {
            return tangents.mass;
        }
        if (name == "com") {
            return tangents.com;
        }
        if (name == "inertia_com") {
            return tangents.inertia_com;
        }
        if (name == "inertial_params") {
            return tangents.inertial_params;
        }
        if (name == "placements") {
            return tangents.placements;
        }
        if (name == "translations") {
            return tangents.translations;
        }
        if (name == "gravity") {
            return tangents.gravity;
        }
        if (name == "armature") {
            return tangents.armature;
        }
        if (name == "damping") {
            return tangents.damping;
        }
        if (name == "friction") {
            return tangents.friction;
        }
        throw nb::value_error(("unknown parameter name '" + name + "'").c_str());
    }

    template <class T> struct HostParameterTangents
    {
        articulus::ParameterTangents<T> tangents { };
        std::vector<Py_buffer> views;
        std::vector<nb::object> owned;

        HostParameterTangents() = default;
        HostParameterTangents(const HostParameterTangents&) = delete;
        HostParameterTangents& operator=(const HostParameterTangents&) = delete;

        HostParameterTangents(
            nb::handle spec, std::size_t rows, std::size_t nb, std::size_t nv, bool batched)
        {
            if (!spec.is_valid() || spec.is_none()) {
                return;
            }
            require(nb::isinstance<nb::dict>(spec),
                "param_tangents must be a dict mapping parameter names to arrays, or None");
            const nb::dict dict = nb::borrow<nb::dict>(spec);
            for (const auto item : dict) {
                if (item.second.is_none()) {
                    continue;
                }
                const std::string name = nb::cast<std::string>(item.first);
                const std::vector<std::size_t> expected
                    = parameter_field_shape(name, rows, nb, nv, batched);
                const T* ptr = acquire(item.second, expected, name);
                parameter_tangent_slot(tangents, name) = ptr;
            }
            require(!(tangents.inertial_params != nullptr
                        && (tangents.mass != nullptr || tangents.com != nullptr
                            || tangents.inertia_com != nullptr)),
                "param_tangents cannot specify both inertial_params and physical "
                "(mass/com/inertia_com)");
        }

        ~HostParameterTangents()
        {
            for (auto& view : views) {
                PyBuffer_Release(&view);
            }
        }

        bool active() const { return !tangents.empty(); }
        const articulus::ParameterTangents<T>& get() const { return tangents; }

    private:
        const T* acquire(
            nb::handle value, const std::vector<std::size_t>& expected, const std::string& name)
        {
            const auto check_extents = [&](const std::vector<Py_ssize_t>& got) {
                if (got.size() != expected.size()) {
                    Output<T, Out1<T>>::throw_shape(got, expected, name.c_str());
                }
                for (std::size_t i = 0; i < expected.size(); ++i) {
                    if (got[i] != static_cast<Py_ssize_t>(expected[i])) {
                        Output<T, Out1<T>>::throw_shape(got, expected, name.c_str());
                    }
                }
            };
            if (PyObject_CheckBuffer(value.ptr())) {
                Py_buffer view { };
                if (PyObject_GetBuffer(value.ptr(), &view, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT)
                    == 0) {
                    if (view.itemsize == static_cast<Py_ssize_t>(sizeof(T))
                        && buffer_format_is<T>(view.format)) {
                        const std::vector<Py_ssize_t> got(view.shape, view.shape + view.ndim);
                        if (got.size() != expected.size()) {
                            PyBuffer_Release(&view);
                            Output<T, Out1<T>>::throw_shape(got, expected, name.c_str());
                        }
                        for (std::size_t i = 0; i < expected.size(); ++i) {
                            if (got[i] != static_cast<Py_ssize_t>(expected[i])) {
                                PyBuffer_Release(&view);
                                Output<T, Out1<T>>::throw_shape(got, expected, name.c_str());
                            }
                        }
                        views.push_back(view);
                        return static_cast<const T*>(view.buf);
                    }
                    PyBuffer_Release(&view);
                } else {
                    PyErr_Clear();
                }
            }
            static nb::object* ascontiguous
                = new nb::object(nb::module_::import_("numpy").attr("ascontiguousarray"));
            static nb::object* dtype = new nb::object(nb::module_::import_("numpy").attr(
                std::is_same_v<T, double> ? "float64" : "float32"));
            nb::object converted = (*ascontiguous)(value, "dtype"_a = *dtype);
            Py_buffer view { };
            if (PyObject_GetBuffer(converted.ptr(), &view, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT)
                != 0) {
                throw nb::python_error();
            }
            const std::vector<Py_ssize_t> got(view.shape, view.shape + view.ndim);
            try {
                check_extents(got);
            } catch (...) {
                PyBuffer_Release(&view);
                throw;
            }
            owned.push_back(std::move(converted));
            views.push_back(view);
            return static_cast<const T*>(view.buf);
        }
    };

    template <class T> struct HostParameterCotangents
    {
        articulus::ParameterCotangents<T> cotangents { };
        nb::dict result;
        bool requested { false };
        std::vector<Py_buffer> views;

        HostParameterCotangents() = default;
        HostParameterCotangents(const HostParameterCotangents&) = delete;
        HostParameterCotangents& operator=(const HostParameterCotangents&) = delete;

        HostParameterCotangents(
            nb::handle spec, std::size_t rows, std::size_t nb, std::size_t nv, bool batched)
        {
            if (!spec.is_valid() || spec.is_none()) {
                return;
            }
            if (nb::isinstance<nb::bool_>(spec)) {
                if (!nb::cast<bool>(spec)) {
                    return;
                }
                throw nb::value_error(
                    "param_grads must be a sequence/set of parameter names, a dict of output "
                    "arrays, or None");
            }
            requested = true;
            if (nb::isinstance<nb::dict>(spec)) {
                const nb::dict dict = nb::borrow<nb::dict>(spec);
                for (const auto item : dict) {
                    const std::string name = nb::cast<std::string>(item.first);
                    const std::vector<std::size_t> expected
                        = parameter_field_shape(name, rows, nb, nv, batched);
                    nb::object arr;
                    T* ptr = acquire_out(item.second, expected, name, arr);
                    parameter_cotangent_slot(cotangents, name) = ptr;
                    result[item.first] = std::move(arr);
                }
                return;
            }
            require(!nb::isinstance<nb::str>(spec),
                "param_grads must be a sequence/set of parameter names (e.g. ['mass']), not a "
                "bare string");
            for (const auto item : nb::iter(spec)) {
                const std::string name = nb::cast<std::string>(item);
                const std::vector<std::size_t> expected
                    = parameter_field_shape(name, rows, nb, nv, batched);
                nb::object arr;
                T* ptr = acquire_out(nb::none(), expected, name, arr);
                parameter_cotangent_slot(cotangents, name) = ptr;
                result[nb::str(name.c_str())] = std::move(arr);
            }
        }

        ~HostParameterCotangents()
        {
            for (auto& view : views) {
                PyBuffer_Release(&view);
            }
        }

        bool active() const { return requested; }
        articulus::ParameterCotangents<T>& get() { return cotangents; }

    private:
        T* acquire_out(nb::handle out, const std::vector<std::size_t>& expected,
            const std::string& name, nb::object& holder)
        {
            if (out.is_none()) {
                holder = new_numpy_array<T>(expected, false);
                Py_buffer raw { };
                if (PyObject_GetBuffer(holder.ptr(), &raw, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)
                    != 0) {
                    throw nb::python_error();
                }
                T* ptr = static_cast<T*>(raw.buf);
                PyBuffer_Release(&raw);
                return ptr;
            }
            require(PyObject_CheckBuffer(out.ptr()),
                name + " output must be a writable C-contiguous array of the model's dtype");
            Py_buffer view { };
            if (PyObject_GetBuffer(
                    out.ptr(), &view, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT)
                != 0) {
                PyErr_Clear();
                throw nb::value_error(
                    (name + " output must be a writable C-contiguous array of the model's dtype")
                        .c_str());
            }
            if (view.itemsize != static_cast<Py_ssize_t>(sizeof(T))
                || !buffer_format_is<T>(view.format)) {
                PyBuffer_Release(&view);
                throw nb::value_error(
                    (name + " output must have the model's floating-point dtype").c_str());
            }
            const std::vector<Py_ssize_t> got(view.shape, view.shape + view.ndim);
            if (got.size() != expected.size()) {
                PyBuffer_Release(&view);
                Output<T, Out1<T>>::throw_shape(got, expected, name.c_str());
            }
            for (std::size_t i = 0; i < expected.size(); ++i) {
                if (got[i] != static_cast<Py_ssize_t>(expected[i])) {
                    PyBuffer_Release(&view);
                    Output<T, Out1<T>>::throw_shape(got, expected, name.c_str());
                }
            }
            holder = nb::borrow(out);
            views.push_back(view);
            return static_cast<T*>(view.buf);
        }
    };

    inline nb::object append_to_tuple(const nb::object& tuple_obj, const nb::object& extra)
    {
        const nb::tuple tup = nb::borrow<nb::tuple>(tuple_obj);
        const std::size_t n = tup.size();
        PyObject* raw = PyTuple_New(static_cast<Py_ssize_t>(n + 1));
        if (raw == nullptr) {
            throw nb::python_error();
        }
        for (std::size_t i = 0; i < n; ++i) {
            PyObject* item = tup[i].ptr();
            Py_INCREF(item);
            PyTuple_SET_ITEM(raw, static_cast<Py_ssize_t>(i), item);
        }
        PyObject* last = extra.ptr();
        Py_INCREF(last);
        PyTuple_SET_ITEM(raw, static_cast<Py_ssize_t>(n), last);
        return nb::steal(raw);
    }

} // namespace articulus_py

namespace nanobind::detail
{
    template <class T, int Rank> struct type_caster<articulus_py::FastIn<T, Rank>>
    {
        using Value = articulus_py::FastIn<T, Rank>;
        using Fallback = type_caster<ndarray<const T, ndim<Rank>, device::cpu, c_contig>>;
        static constexpr auto Name = Fallback::Name;
        template <typename T_> using Cast = movable_cast_t<T_>;
        template <typename T_> static constexpr bool can_cast() { return true; }
        explicit operator Value*() { return &value; }
        explicit operator Value&() { return value; }
        explicit operator Value&&() { return (Value&&)value; }

        Value value;
        Py_buffer view { };
        bool holds_view { false };
        Fallback fallback;

        type_caster() = default;
        type_caster(const type_caster&) = delete;
        type_caster& operator=(const type_caster&) = delete;

        // Casters live for the duration of the call, which runs with the GIL held around this
        // destructor.
        ~type_caster()
        {
            if (holds_view) {
                PyBuffer_Release(&view);
            }
        }

        bool from_python(handle src, uint8_t flags, cleanup_list* cleanup) noexcept
        {
            PyObject* object = src.ptr();
            if (PyObject_CheckBuffer(object)) {
                if (PyObject_GetBuffer(object, &view, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) == 0) {
                    if (view.ndim == Rank && view.itemsize == static_cast<Py_ssize_t>(sizeof(T))
                        && articulus_py::buffer_format_is<T>(view.format)) {
                        holds_view = true;
                        value.pointer = static_cast<const T*>(view.buf);
                        for (int axis = 0; axis < Rank; ++axis) {
                            value.extents[axis] = static_cast<std::size_t>(view.shape[axis]);
                        }
                        return true;
                    }
                    PyBuffer_Release(&view);
                } else {
                    PyErr_Clear(); // e.g. not contiguous: the fallback converts (copies) it
                }
            }
            if (!fallback.from_python(src, flags, cleanup)) {
                return false;
            }
            const auto& array = fallback.value;
            value.pointer = array.data();
            for (int axis = 0; axis < Rank; ++axis) {
                value.extents[axis] = static_cast<std::size_t>(array.shape(axis));
            }
            return true;
        }
    };
} // namespace nanobind::detail

namespace articulus_py
{
} // namespace articulus_py
