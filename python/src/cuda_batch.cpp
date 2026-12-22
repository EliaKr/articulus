#include "cuda_common.hpp"

namespace articulus_py
{
    namespace
    {

        template <class T> void bind_cuda_batch_precision(nb::module_& m, const char* suffix)
        {
            using DM = PyDeviceModel<T>;
            using B = PyCudaBatch<T>;
            const auto none = nb::none();
            const ReferenceFrame local = ReferenceFrame::Local;
            const auto name = [&](const char* base) { return std::string(base) + suffix; };
            // Every call that launches, transfers or waits has a keyword-only `release_gil`
            // (default True): the GIL is released while the native work runs so other Python
            // threads proceed. A batch is used by one thread at a time; a lock only keeps
            // concurrent misuse from crashing.

            nb::class_<DM>(m, name("DeviceModel").c_str(),
                "A model copied to the GPU. It is a snapshot: later changes to the host Model are "
                "not seen.")
                .def(nb::init<PyModel<T>&>(), "model"_a)
                .def(
                    "clear_scratch",
                    [](DM& self) {
                        std::lock_guard<std::mutex> lock(self.scratch_mutex);
                        self.scratch.clear();
                    },
                    "Free the batches the calls given this DeviceModel compute in (one per batch "
                    "size, kept for the next call).")
                .def_prop_ro("nq", [](const DM& self) { return self.nq; })
                .def_prop_ro("nv", [](const DM& self) { return self.nv; });

            nb::class_<B> cls(m, name("Batch").c_str(),
                "A batch of robots resident on the GPU. Arrays have the batch as their FIRST axis: "
                "q is (batch, nq), v and tau (batch, nv). Upload the state, run algorithms "
                "(asynchronous until a "
                "download or synchronize()), and download results. Calls that transfer, launch or "
                "wait take "
                "release_gil=True: the GIL is released meanwhile (use one batch per thread).");
            cls.def(
                   "__init__",
                   [](B* self, DM& model, PyModel<T>& host, int batch_size, int threads_per_block,
                       const std::string& regime, int cooperative_batch_limit,
                       int cooperative_block_threads) {
                       const DeviceGuard device_guard(model.device_id);
                       new (self)
                           B(model, batch_size, threads_per_block, &host, B::parse_regime(regime),
                               cooperative_batch_limit, cooperative_block_threads);
                   },
                   "device_model"_a, "model"_a, "batch_size"_a, "threads_per_block"_a = 0,
                   "regime"_a = "auto", "cooperative_batch_limit"_a = 0,
                   "cooperative_block_threads"_a = 0, nb::keep_alive<1, 2>(),
                   nb::keep_alive<1, 3>(),
                   "`model` is the host Model the DeviceModel was made from (for the state "
                   "dimensions). "
                   "threads_per_block: 0 = choose by occupancy. "
                   "regime: 'auto', 'thread', 'warp', or 'block'. "
                   "cooperative_batch_limit: 0 = automatic crossover; >0 = use cooperative "
                   "execution while batch_size < limit. "
                   "cooperative_block_threads: 0 = automatic (64/128); >0 = threads per block "
                   "in BlockPerItem.")
                .def_prop_ro("batch_size", [](const B& self) { return self.batch_size; })
                .def_prop_rw(
                    "regime",
                    [](const B& self) { return B::regime_name(self.batch.launch_config().regime); },
                    [](B& self, const std::string& name) {
                        auto cfg = self.batch.launch_config();
                        cfg.regime = B::parse_regime(name);
                        self.batch.set_launch_config(cfg);
                    },
                    "Execution regime for multi-regime kernels ('auto', 'thread', 'warp', "
                    "'block').")
                .def_prop_rw(
                    "cooperative_batch_limit",
                    [](const B& self) {
                        return self.batch.launch_config().cooperative_batch_limit;
                    },
                    [](B& self, int limit) {
                        require(limit >= 0, "cooperative_batch_limit must be >= 0");
                        auto cfg = self.batch.launch_config();
                        cfg.cooperative_batch_limit = limit;
                        self.batch.set_launch_config(cfg);
                    },
                    "Cooperative-regime batch-size crossover (0 = automatic).")
                .def_prop_rw(
                    "cooperative_block_threads",
                    [](const B& self) {
                        return self.batch.launch_config().cooperative_block_threads;
                    },
                    [](B& self, int threads) {
                        require(threads >= 0, "cooperative_block_threads must be >= 0");
                        auto cfg = self.batch.launch_config();
                        cfg.cooperative_block_threads = threads;
                        self.batch.set_launch_config(cfg);
                    },
                    "Threads per block when BlockPerItem is selected (0 = automatic).")
                .def(
                    "bind",
                    [](B& b, nb::kwargs arrays) {
                        std::vector<std::pair<cu::BatchArray, nb::object>> given;
                        for (const auto& [key, value] : arrays) {
                            const std::string name = nb::cast<std::string>(key);
                            const auto found = std::find_if(std::begin(bindable_arrays),
                                std::end(bindable_arrays),
                                [&](const BindableArray& entry) { return name == entry.name; });
                            require(
                                found != std::end(bindable_arrays), "bind: no array named " + name);
                            if (!value.is_none()) {
                                check_cuda_tensor<T>(value, name, b.robots(),
                                    array_dims(b, found->array), b.model.device_id);
                            }
                            given.emplace_back(found->array, nb::borrow(value));
                        }
                        const DeviceGuard device_guard(b.model.device_id);
                        std::lock_guard<std::mutex> lock(b.mutex);
                        for (auto& [array, tensor] : given) {
                            if (tensor.is_none()) {
                                b.batch.unbind(array);
                                b.bound.erase(array);
                                continue;
                            }
                            b.batch.bind(array, cuda_tensor_data<T>(tensor));
                            b.bound[array] = tensor;
                        }
                        b.bound_inputs = std::any_of(b.bound.begin(), b.bound.end(),
                            [](const auto& entry) { return is_input(entry.first); });
                    },
                    "Use the given CUDA tensors as the batch's arrays, with no copy: the inputs "
                    "(q, v, a, tau, dq, dv, da, dtau, tau_bar, a_bar) are read where they are, "
                    "and the outputs (mass_matrix, inverse_mass_matrix, dtau_dq, dtau_dv, ddq_dq, "
                    "ddq_dv, rnea_jvp_dtau, aba_jvp_da, rnea_vjp_q_bar, rnea_vjp_v_bar, "
                    "rnea_vjp_a_bar, aba_vjp_tau_bar, aba_vjp_q_bar, aba_vjp_v_bar, and a and tau "
                    "as the results of aba and rnea) are written there: rnea_cuda(batch), "
                    "crba_cuda(batch), ... then return the bound tensor (or write into out= if "
                    "given). external_forces and external_force_tangents ((batch, num_bodies * "
                    "6)) count as uploaded while bound; contact_forces, contact_force_tangents "
                    "(inputs) and contact_force_bar (the VJPs' lambda_bar) are (batch, "
                    "force_dimension) of the attached set, and upload_contacts/clear_contacts "
                    "unbind them. Each a contiguous tensor of the batch's dtype and device with "
                    "batch * dims values, the batch first; bound tensors must not overlap. None "
                    "unbinds. With an input bound, every *_cuda call recomputes from it (no state "
                    "is cached between calls); uploads write into the bound tensors.")
                .def(
                    "unbind",
                    [](B& b, nb::args names) {
                        std::lock_guard<std::mutex> lock(b.mutex);
                        if (nb::len(names) == 0) {
                            b.batch.unbind_all();
                            b.bound.clear();
                        }
                        for (const auto& item : names) {
                            const std::string name = nb::cast<std::string>(item);
                            const auto found = std::find_if(std::begin(bindable_arrays),
                                std::end(bindable_arrays),
                                [&](const BindableArray& entry) { return name == entry.name; });
                            require(found != std::end(bindable_arrays),
                                "unbind: no array named " + name);
                            b.batch.unbind(found->array);
                            b.bound.erase(found->array);
                        }
                        b.bound_inputs = std::any_of(b.bound.begin(), b.bound.end(),
                            [](const auto& entry) { return is_input(entry.first); });
                    },
                    "Restore the batch's own arrays for the names given (every bound array "
                    "without names). They hold what they held before the binding.")
                .def_prop_ro(
                    "bound",
                    [](B& b) {
                        std::lock_guard<std::mutex> lock(b.mutex);
                        nb::dict arrays;
                        for (const auto& [array, tensor] : b.bound) {
                            arrays[bindable_name(array)] = tensor;
                        }
                        return arrays;
                    },
                    "The bound tensors, by name.")
                .def_prop_ro("device_index", [](const B& self) { return self.model.device_id; })
                .def_prop_ro(
                    "parameter_version", [](const B& self) { return self.parameter_version; },
                    "Changes whenever the per-robot parameters change.")
                .def_prop_ro(
                    "parameter_override_bytes",
                    [](const B& self) { return self.batch.parameter_override_bytes(); },
                    "Device bytes held by the per-robot parameters (zero until the first upload).")
                .def(
                    "uses_model",
                    [](const B& self, const PyModel<T>& model) {
                        return self.host_handle == &model;
                    },
                    "model"_a, "Whether this batch was built for this host model object.")
                .def(
                    "upload_inertias",
                    [](B& b, const In2<T>& mass, const In3<T>& com, const In4<T>& inertia_com,
                        const std::optional<std::vector<int>>& robots, bool release_gil) {
                        const std::size_t count = robots ? robots->size() : b.robots();
                        const std::vector<articulus::SpatialInertia<T>> inertias
                            = inertias_from_arrays(mass, com, inertia_com, b.bodies(), count);
                        run_on_device(b, release_gil, [&] {
                            const DeviceGuard device_guard(b.model.device_id);
                            synchronize();
                            if (robots) {
                                b.batch.upload_inertias(*robots, inertias);
                            } else {
                                b.batch.upload_inertias(inertias);
                            }
                            synchronize();
                            ++b.parameter_version;
                        });
                    },
                    "mass"_a, "com"_a, "inertia_com"_a, nb::kw_only(), "robots"_a = none,
                    "release_gil"_a = true,
                    "Give each robot its own body inertias: mass is (batch, num_bodies), com "
                    "(batch, num_bodies, 3) and inertia_com, about the center of mass, "
                    "(batch, num_bodies, 3, 3). With `robots`, batch is len(robots), the other "
                    "robots keep "
                    "their "
                    "values, and the changed values reach the device in one transfer. Waits for "
                    "the "
                    "device on every stream. The model does not change.")
                .def(
                    "upload_placements",
                    [](B& b, const In3<T>& placements,
                        const std::optional<std::vector<int>>& robots, bool release_gil) {
                        const std::size_t count = robots ? robots->size() : b.robots();
                        if (placements.shape(2) == 3) {
                            const std::vector<articulus::Vec3<T>> offsets
                                = translations_from_array(placements, b.bodies(), count);
                            run_on_device(b, release_gil, [&] {
                                const DeviceGuard device_guard(b.model.device_id);
                                synchronize();
                                if (robots) {
                                    b.batch.upload_translations(*robots, offsets);
                                } else {
                                    b.batch.upload_translations(offsets);
                                }
                                synchronize();
                                ++b.parameter_version;
                            });
                            return;
                        }
                        const std::vector<articulus::SE3<T>> poses
                            = placements_from_array(placements, b.bodies(), count);
                        run_on_device(b, release_gil, [&] {
                            const DeviceGuard device_guard(b.model.device_id);
                            synchronize();
                            if (robots) {
                                b.batch.upload_placements(*robots, poses);
                            } else {
                                b.batch.upload_placements(poses);
                            }
                            synchronize();
                            ++b.parameter_version;
                        });
                    },
                    "placements"_a, nb::kw_only(), "robots"_a = none, "release_gil"_a = true,
                    "Give each robot its own body placements: (batch, num_bodies, 7) in "
                    "[qw, qx, qy, qz, tx, ty, tz] order, or (batch, num_bodies, 3) for "
                    "translations only (keeping current rotations). Waits for the device on "
                    "every stream.")
                .def(
                    "upload_translations",
                    [](B& b, const In3<T>& translations,
                        const std::optional<std::vector<int>>& robots, bool release_gil) {
                        const std::size_t count = robots ? robots->size() : b.robots();
                        const std::vector<articulus::Vec3<T>> offsets
                            = translations_from_array(translations, b.bodies(), count);
                        run_on_device(b, release_gil, [&] {
                            const DeviceGuard device_guard(b.model.device_id);
                            synchronize();
                            if (robots) {
                                b.batch.upload_translations(*robots, offsets);
                            } else {
                                b.batch.upload_translations(offsets);
                            }
                            synchronize();
                            ++b.parameter_version;
                        });
                    },
                    "translations"_a, nb::kw_only(), "robots"_a = none, "release_gil"_a = true,
                    "Give each robot its own body placement translations: (batch, num_bodies, 3), "
                    "keeping current placement rotations unchanged. Waits for the device on "
                    "every stream.")
                .def(
                    "upload_gravity",
                    [](B& b, const In2<T>& gravity, const std::optional<std::vector<int>>& robots,
                        bool release_gil) {
                        const std::vector<articulus::Vec3<T>> vectors
                            = gravity_from_array(gravity, robots ? robots->size() : b.robots());
                        run_on_device(b, release_gil, [&] {
                            const DeviceGuard device_guard(b.model.device_id);
                            synchronize();
                            if (robots) {
                                b.batch.upload_gravity(*robots, vectors);
                            } else {
                                b.batch.upload_gravity(vectors);
                            }
                            synchronize();
                            ++b.parameter_version;
                        });
                    },
                    "gravity"_a, nb::kw_only(), "robots"_a = none, "release_gil"_a = true,
                    "Give each robot its own gravity: gravity is (batch, 3). With `robots`, batch "
                    "is len(robots) and the other robots keep their values. Waits for the device "
                    "on every stream.")
                .def(
                    "upload_armature",
                    [](B& b, const In2<T>& armature, const std::optional<std::vector<int>>& robots,
                        bool release_gil) {
                        const std::vector<T> values = joint_values_from_array(
                            armature, b.nv(), robots ? robots->size() : b.robots(), "armature");
                        run_on_device(b, release_gil, [&] {
                            const DeviceGuard device_guard(b.model.device_id);
                            synchronize();
                            if (robots) {
                                b.batch.upload_armature(*robots, values);
                            } else {
                                b.batch.upload_armature(values);
                            }
                            synchronize();
                            ++b.parameter_version;
                        });
                    },
                    "armature"_a, nb::kw_only(), "robots"_a = none, "release_gil"_a = true,
                    "Give each robot its own armature, (batch, nv). With `robots`, batch is "
                    "len(robots) and the other robots keep their values. Waits for the device on "
                    "every stream.")
                .def(
                    "upload_damping",
                    [](B& b, const In2<T>& damping, const std::optional<std::vector<int>>& robots,
                        bool release_gil) {
                        const std::vector<T> values = joint_values_from_array(
                            damping, b.nv(), robots ? robots->size() : b.robots(), "damping");
                        run_on_device(b, release_gil, [&] {
                            const DeviceGuard device_guard(b.model.device_id);
                            synchronize();
                            if (robots) {
                                b.batch.upload_damping(*robots, values);
                            } else {
                                b.batch.upload_damping(values);
                            }
                            synchronize();
                            ++b.parameter_version;
                        });
                    },
                    "damping"_a, nb::kw_only(), "robots"_a = none, "release_gil"_a = true,
                    "Give each robot its own damping, (batch, nv). With `robots`, batch is "
                    "len(robots) and the other robots keep their values. Waits for the device on "
                    "every stream.")
                .def(
                    "upload_friction",
                    [](B& b, const In2<T>& friction, const In2<T>& velocity_scale,
                        const std::optional<std::vector<int>>& robots, bool release_gil) {
                        const std::size_t count = robots ? robots->size() : b.robots();
                        const std::vector<T> values
                            = joint_values_from_array(friction, b.nv(), count, "friction");
                        const std::vector<T> scales = joint_values_from_array(
                            velocity_scale, b.nv(), count, "velocity_scale");
                        run_on_device(b, release_gil, [&] {
                            const DeviceGuard device_guard(b.model.device_id);
                            synchronize();
                            if (robots) {
                                b.batch.upload_friction(*robots, values, scales);
                            } else {
                                b.batch.upload_friction(values, scales);
                            }
                            synchronize();
                            ++b.parameter_version;
                        });
                    },
                    "friction"_a, "velocity_scale"_a, nb::kw_only(), "robots"_a = none,
                    "release_gil"_a = true,
                    "Give each robot its own joint friction and velocity scale, both (batch, nv). "
                    "With `robots`, batch is len(robots) and the other robots keep their values. "
                    "Waits for the device on every stream.")
                .def(
                    "upload_inertias_cuda",
                    [](B& b, const CudaIn2<T>& mass, const CudaIn2<T>& com,
                        const CudaIn2<T>& inertia_com, const std::optional<CudaRobots>& robots,
                        std::uintptr_t stream) {
                        const std::size_t count = device_rows(b, robots);
                        const std::size_t bodies = b.bodies();
                        require_cuda_device(mass, b.model.device_id, "mass");
                        require_cuda_device(com, b.model.device_id, "com");
                        require_cuda_device(inertia_com, b.model.device_id, "inertia_com");
                        require(mass.shape(0) == count && mass.shape(1) == bodies
                                && com.shape(0) == count && com.shape(1) == bodies * 3
                                && inertia_com.shape(0) == count
                                && inertia_com.shape(1) == bodies * 9,
                            "inertias must be CUDA (count, num_bodies), (count, num_bodies * 3) "
                            "and "
                            "(count, num_bodies * 9) tensors");
                        const DeviceGuard device_guard(b.model.device_id);
                        const auto lock = b.lock_call();
                        b.batch.upload_inertias_device(mass.data(), com.data(), inertia_com.data(),
                            robot_data(robots), static_cast<int>(count), to_stream(stream));
                        ++b.parameter_version;
                    },
                    "mass"_a, "com"_a, "inertia_com"_a, nb::kw_only(), "robots"_a = nb::none(),
                    "stream"_a = 0,
                    "upload_inertias from CUDA tensors, batch first: mass (count, num_bodies), com "
                    "(count, num_bodies * 3), inertia_com about the center of mass (count, "
                    "num_bodies * 9), for the robots of a CUDA int32 `robots` (all of them when "
                    "None, count then the batch size). Enqueued on `stream`, no host round trip "
                    "and "
                    "no synchronization; the values are not checked.")
                .def(
                    "upload_placements_cuda",
                    [](B& b, const CudaIn2<T>& poses, const std::optional<CudaRobots>& robots,
                        std::uintptr_t stream) {
                        const std::size_t count = device_rows(b, robots);
                        const std::size_t bodies = b.bodies();
                        require_cuda_device(poses, b.model.device_id, "placements");
                        require(poses.shape(0) == count && poses.shape(1) == bodies * 7,
                            "placements must be a CUDA (count, num_bodies * 7) tensor");
                        const DeviceGuard device_guard(b.model.device_id);
                        const auto lock = b.lock_call();
                        b.batch.upload_placements_device(poses.data(), robot_data(robots),
                            static_cast<int>(count), to_stream(stream));
                        ++b.parameter_version;
                    },
                    "placements"_a, nb::kw_only(), "robots"_a = nb::none(), "stream"_a = 0,
                    "upload_placements from a CUDA (count, num_bodies * 7) tensor in "
                    "[qw, qx, qy, qz, tx, ty, tz] order; see upload_inertias_cuda.")
                .def(
                    "upload_translations_cuda",
                    [](B& b, const CudaIn2<T>& translations,
                        const std::optional<CudaRobots>& robots, std::uintptr_t stream) {
                        const std::size_t count = device_rows(b, robots);
                        const std::size_t bodies = b.bodies();
                        require_cuda_device(translations, b.model.device_id, "translations");
                        require(
                            translations.shape(0) == count && translations.shape(1) == bodies * 3,
                            "translations must be a CUDA (count, num_bodies * 3) tensor");
                        const DeviceGuard device_guard(b.model.device_id);
                        const auto lock = b.lock_call();
                        b.batch.upload_translations_device(translations.data(), robot_data(robots),
                            static_cast<int>(count), to_stream(stream));
                        ++b.parameter_version;
                    },
                    "translations"_a, nb::kw_only(), "robots"_a = nb::none(), "stream"_a = 0,
                    "upload_translations from a CUDA (count, num_bodies * 3) tensor; see "
                    "upload_inertias_cuda.")
                .def(
                    "upload_gravity_cuda",
                    [](B& b, const CudaIn2<T>& gravity, const std::optional<CudaRobots>& robots,
                        std::uintptr_t stream) {
                        const std::size_t count = device_rows(b, robots);
                        require_cuda_device(gravity, b.model.device_id, "gravity");
                        require(gravity.shape(0) == count && gravity.shape(1) == 3,
                            "gravity must be a CUDA (count, 3) tensor");
                        const DeviceGuard device_guard(b.model.device_id);
                        const auto lock = b.lock_call();
                        b.batch.upload_gravity_device(gravity.data(), robot_data(robots),
                            static_cast<int>(count), to_stream(stream));
                        ++b.parameter_version;
                    },
                    "gravity"_a, nb::kw_only(), "robots"_a = nb::none(), "stream"_a = 0,
                    "upload_gravity from a CUDA (count, 3) tensor; see upload_inertias_cuda.")
                .def(
                    "upload_armature_cuda",
                    [](B& b, const CudaIn2<T>& armature, const std::optional<CudaRobots>& robots,
                        std::uintptr_t stream) {
                        const std::size_t count = device_rows(b, robots);
                        require_cuda_device(armature, b.model.device_id, "armature");
                        require(armature.shape(0) == count && armature.shape(1) == b.nv(),
                            "armature must be a CUDA (count, nv) tensor");
                        const DeviceGuard device_guard(b.model.device_id);
                        const auto lock = b.lock_call();
                        b.batch.upload_armature_device(armature.data(), robot_data(robots),
                            static_cast<int>(count), to_stream(stream));
                        ++b.parameter_version;
                    },
                    "armature"_a, nb::kw_only(), "robots"_a = nb::none(), "stream"_a = 0,
                    "upload_armature from a CUDA (count, nv) tensor; see upload_inertias_cuda.")
                .def(
                    "upload_damping_cuda",
                    [](B& b, const CudaIn2<T>& damping, const std::optional<CudaRobots>& robots,
                        std::uintptr_t stream) {
                        const std::size_t count = device_rows(b, robots);
                        require_cuda_device(damping, b.model.device_id, "damping");
                        require(damping.shape(0) == count && damping.shape(1) == b.nv(),
                            "damping must be a CUDA (count, nv) tensor");
                        const DeviceGuard device_guard(b.model.device_id);
                        const auto lock = b.lock_call();
                        b.batch.upload_damping_device(damping.data(), robot_data(robots),
                            static_cast<int>(count), to_stream(stream));
                        ++b.parameter_version;
                    },
                    "damping"_a, nb::kw_only(), "robots"_a = nb::none(), "stream"_a = 0,
                    "upload_damping from a CUDA (count, nv) tensor; see upload_inertias_cuda.")
                .def(
                    "upload_friction_cuda",
                    [](B& b, const CudaIn2<T>& friction, const CudaIn2<T>& velocity_scale,
                        const std::optional<CudaRobots>& robots, std::uintptr_t stream) {
                        const std::size_t count = device_rows(b, robots);
                        require_cuda_device(friction, b.model.device_id, "friction");
                        require_cuda_device(velocity_scale, b.model.device_id, "velocity_scale");
                        require(friction.shape(0) == count && friction.shape(1) == b.nv()
                                && velocity_scale.shape(0) == count
                                && velocity_scale.shape(1) == b.nv(),
                            "friction and velocity_scale must be CUDA (count, nv) tensors");
                        const DeviceGuard device_guard(b.model.device_id);
                        const auto lock = b.lock_call();
                        b.batch.upload_friction_device(friction.data(), velocity_scale.data(),
                            robot_data(robots), static_cast<int>(count), to_stream(stream));
                        ++b.parameter_version;
                    },
                    "friction"_a, "velocity_scale"_a, nb::kw_only(), "robots"_a = nb::none(),
                    "stream"_a = 0,
                    "upload_friction from CUDA (count, nv) tensors; see upload_inertias_cuda.")
                .def(
                    "clear_parameter_overrides",
                    [](B& b, bool release_gil) {
                        run_on_device(b, release_gil, [&] {
                            const DeviceGuard device_guard(b.model.device_id);
                            synchronize();
                            b.batch.clear_parameter_overrides();
                            ++b.parameter_version;
                        });
                    },
                    nb::kw_only(), "release_gil"_a = true,
                    "Back to the model's inertias and gravity for all robots; frees the uploads.")
                .def(
                    "upload",
                    [](B& b, const std::optional<In2<T>>& q, const std::optional<In2<T>>& v,
                        const std::optional<In2<T>>& a, const std::optional<In2<T>>& tau,
                        bool release_gil) {
                        require_shape(q, b.robots(), b.nq(), "q");
                        require_shape(v, b.robots(), b.nv(), "v");
                        require_shape(a, b.robots(), b.nv(), "a");
                        require_shape(tau, b.robots(), b.nv(), "tau");
                        // Only the arrays given, straight from them: an algorithm that reads only
                        // q (CRBA, the kinematics) costs one transfer.
                        run_on_device(b, release_gil, [&] {
                            if (q) {
                                b.batch.upload_q(q->data());
                            }
                            if (v) {
                                b.batch.upload_v(v->data());
                            }
                            if (a) {
                                b.batch.upload_a(a->data());
                            }
                            if (tau) {
                                b.batch.upload_tau(tau->data());
                            }
                        });
                    },
                    "q"_a = none, "v"_a = none, "a"_a = none, "tau"_a = none, nb::kw_only(),
                    "release_gil"_a = true,
                    "Upload the given arrays; the others keep their last uploaded values (zero at "
                    "first). "
                    "Uploading q, v or a invalidates the computed state.")
                .def(
                    "upload_cuda",
                    [](B& b, const std::optional<CudaIn2<T>>& q, const std::optional<CudaIn2<T>>& v,
                        const std::optional<CudaIn2<T>>& a, const std::optional<CudaIn2<T>>& tau,
                        std::uintptr_t stream) {
                        // Ordinary (batch, dims) row-major tensors (e.g. straight from PyTorch),
                        // copied into the Batch's arrays (the same layout) on the device,
                        // enqueued on the caller's stream (e.g.
                        // torch.cuda.current_stream().cuda_stream) for correct ordering against
                        // whatever produced these tensors.
                        const cudaStream_t cuda_stream = to_stream(stream);
                        const auto check_shape = [&](const CudaIn2<T>& array, std::size_t dims,
                                                     const char* name) {
                            require_cuda_device(array, b.model.device_id, name);
                            require(array.shape(0) == b.robots() && array.shape(1) == dims,
                                std::string(name) + " must have shape (batch, " + name + "_dim)");
                        };
                        if (q) {
                            check_shape(*q, b.nq(), "q");
                        }
                        if (v) {
                            check_shape(*v, b.nv(), "v");
                        }
                        if (a) {
                            check_shape(*a, b.nv(), "a");
                        }
                        if (tau) {
                            check_shape(*tau, b.nv(), "tau");
                        }
                        const DeviceGuard device_guard(b.model.device_id);
                        const auto lock = b.lock_call();
                        if (q) {
                            copy_rows(b.batch.q_data(), q->data(), static_cast<int>(b.nq()),
                                static_cast<int>(b.robots()), cuda_stream);
                        }
                        if (v) {
                            copy_rows(b.batch.v_data(), v->data(), static_cast<int>(b.nv()),
                                static_cast<int>(b.robots()), cuda_stream);
                        }
                        if (a) {
                            copy_rows(b.batch.a_data(), a->data(), static_cast<int>(b.nv()),
                                static_cast<int>(b.robots()), cuda_stream);
                        }
                        if (tau) {
                            copy_rows(b.batch.tau_data(), tau->data(), static_cast<int>(b.nv()),
                                static_cast<int>(b.robots()), cuda_stream);
                        }
                        if (q || v || a) {
                            // No synchronize: every kernel this batch launches is enqueued on
                            // `cuda_stream`, so stream order alone guarantees correctness against
                            // whatever else the caller has also enqueued there (the whole point
                            // of threading a stream through at all).
                            b.batch.invalidate_body_state();
                        }
                    },
                    "q"_a = none, "v"_a = none, "a"_a = none, "tau"_a = none, nb::kw_only(),
                    "stream"_a = 0,
                    "Upload CUDA-resident (batch, dims) tensors directly into the batch's own "
                    "device buffers (device-to-device copy, no host round trip), enqueued "
                    "on `stream` (a raw cudaStream_t, e.g. "
                    "torch.cuda.current_stream().cuda_stream; 0 = the null/legacy stream).")
                .def(
                    "upload_tangents_cuda",
                    [](B& b, const std::optional<CudaIn2<T>>& da,
                        const std::optional<CudaIn2<T>>& dtau, const std::optional<CudaIn2<T>>& dq,
                        const std::optional<CudaIn2<T>>& dv, std::uintptr_t stream) {
                        const cudaStream_t cuda_stream = to_stream(stream);
                        if (dq) {
                            require_cuda_device(*dq, b.model.device_id, "dq");
                            require(dq->shape(0) == b.robots() && dq->shape(1) == b.nv(),
                                "dq must have shape (batch, nv)");
                        }
                        if (dv) {
                            require_cuda_device(*dv, b.model.device_id, "dv");
                            require(dv->shape(0) == b.robots() && dv->shape(1) == b.nv(),
                                "dv must have shape (batch, nv)");
                        }
                        if (da) {
                            require_cuda_device(*da, b.model.device_id, "da");
                            require(da->shape(0) == b.robots() && da->shape(1) == b.nv(),
                                "da must have shape (batch, nv)");
                        }
                        if (dtau) {
                            require_cuda_device(*dtau, b.model.device_id, "dtau");
                            require(dtau->shape(0) == b.robots() && dtau->shape(1) == b.nv(),
                                "dtau must have shape (batch, nv)");
                        }
                        const DeviceGuard device_guard(b.model.device_id);
                        const auto lock = b.lock_call();
                        if (dq) {
                            copy_rows(b.batch.dq_data(), dq->data(), static_cast<int>(b.nv()),
                                static_cast<int>(b.robots()), cuda_stream);
                        }
                        if (dv) {
                            copy_rows(b.batch.dv_data(), dv->data(), static_cast<int>(b.nv()),
                                static_cast<int>(b.robots()), cuda_stream);
                        }
                        if (da) {
                            copy_rows(b.batch.da_data(), da->data(), static_cast<int>(b.nv()),
                                static_cast<int>(b.robots()), cuda_stream);
                        }
                        if (dtau) {
                            copy_rows(b.batch.dtau_data(), dtau->data(), static_cast<int>(b.nv()),
                                static_cast<int>(b.robots()), cuda_stream);
                        }
                    },
                    "da"_a = none, "dtau"_a = none, "dq"_a = none, "dv"_a = none, nb::kw_only(),
                    "stream"_a = 0,
                    "Tangent inputs, CUDA-resident, enqueued on `stream`: dq, dv and da for the "
                    "JVPs, "
                    "da also being mass_matvec_cuda's x and dtau inverse_mass_matvec_cuda's x.")
                .def(
                    "upload_cotangents_cuda",
                    [](B& b, const std::optional<CudaIn2<T>>& tau_bar,
                        const std::optional<CudaIn2<T>>& a_bar,
                        const std::optional<CudaIn2<T>>& y_bar, std::uintptr_t stream) {
                        const cudaStream_t cuda_stream = to_stream(stream);
                        const auto check_shape = [&](const CudaIn2<T>& array, const char* name) {
                            require_cuda_device(array, b.model.device_id, name);
                            require(array.shape(0) == b.robots() && array.shape(1) == b.nv(),
                                std::string(name) + " must have shape (batch, nv)");
                        };
                        if (tau_bar) {
                            check_shape(*tau_bar, "tau_bar");
                        }
                        if (a_bar) {
                            check_shape(*a_bar, "a_bar");
                        }
                        if (y_bar) {
                            check_shape(*y_bar, "y_bar");
                        }
                        const DeviceGuard device_guard(b.model.device_id);
                        const auto lock = b.lock_call();
                        if (tau_bar) {
                            copy_rows(b.batch.vjp_tau_bar_data(), tau_bar->data(),
                                static_cast<int>(b.nv()), static_cast<int>(b.robots()),
                                cuda_stream);
                        }
                        if (a_bar) {
                            copy_rows(b.batch.vjp_a_bar_data(), a_bar->data(),
                                static_cast<int>(b.nv()), static_cast<int>(b.robots()),
                                cuda_stream);
                        }
                        if (y_bar) {
                            copy_rows(b.batch.inverse_mass_matvec_vjp_y_bar_data(), y_bar->data(),
                                static_cast<int>(b.nv()), static_cast<int>(b.robots()),
                                cuda_stream);
                        }
                    },
                    "tau_bar"_a = none, "a_bar"_a = none, "y_bar"_a = none, nb::kw_only(),
                    "stream"_a = 0,
                    "Cotangent inputs for the VJP (reverse-mode) calls (CUDA-resident, "
                    "(batch, nv), no host round trip), enqueued on `stream`: tau_bar for "
                    "rnea_vjp_cuda, a_bar for aba_vjp_cuda, y_bar for mass_matvec_vjp_cuda "
                    "(cotangent on M(q) @ x) and inverse_mass_matvec_vjp_cuda (cotangent on "
                    "M(q)^-1 @ x).")
                .def(
                    "upload_external_forces",
                    [](B& b, const In3<T>& forces, bool release_gil) {
                        run_on_device(b, release_gil, [&] {
                            std::vector<T> values(forces.data(), forces.data() + forces.size());
                            b.batch.upload_external_forces(values);
                        });
                    },
                    "forces"_a, nb::kw_only(), "release_gil"_a = true,
                    "Body-local wrenches (moment, force) of shape (batch, num_bodies, 6).")
                .def(
                    "upload_external_forces_cuda",
                    [](B& b, const std::optional<CudaIn2<T>>& forces,
                        const std::optional<CudaIn2<T>>& tangents, std::uintptr_t stream) {
                        const std::size_t dims = b.bodies() * 6;
                        for (const auto* array : { &forces, &tangents }) {
                            if (*array) {
                                require_cuda_device(**array, b.model.device_id, "external_forces");
                            }
                            require(!*array
                                    || ((*array)->shape(0) == b.robots()
                                        && (*array)->shape(1) == dims),
                                "external forces must have shape (batch, num_bodies * 6)");
                        }
                        const cudaStream_t cuda_stream = to_stream(stream);
                        const DeviceGuard device_guard(b.model.device_id);
                        const auto lock = b.lock_call();
                        if (forces) {
                            copy_rows(b.batch.external_forces_upload_device(), forces->data(),
                                static_cast<int>(dims), static_cast<int>(b.robots()), cuda_stream);
                        } else {
                            b.batch.clear_external_forces();
                        }
                        if (tangents) {
                            copy_rows(b.batch.external_force_tangent_upload_device(),
                                tangents->data(), static_cast<int>(dims),
                                static_cast<int>(b.robots()), cuda_stream);
                        } else {
                            b.batch.clear_external_force_tangent();
                        }
                    },
                    "forces"_a.none(), "tangents"_a = nb::none(), nb::kw_only(), "stream"_a = 0,
                    "Body-local wrenches (moment, force) as a CUDA (batch, num_bodies * 6) tensor, "
                    "and optionally their tangents, enqueued on `stream`; None clears them.")
                .def("clear_external_forces",
                    [](B& b) {
                        std::lock_guard<std::mutex> lock(b.mutex);
                        b.batch.clear_external_forces();
                    })
                .def(
                    "upload_contacts",
                    [](B& b, const articulus::ContactSet<T>& contacts, bool reallocate) {
                        const DeviceGuard device_guard(b.model.device_id);
                        const auto lock = b.lock_call();
                        b.batch.upload_contacts(contacts, reallocate);
                        forget_contact_bindings(b);
                    },
                    "contacts"_a, nb::kw_only(), "reallocate"_a = false,
                    "Attach a contact set: rnea, aba, their JVPs, VJPs and derivatives, and "
                    "nonlinear_effects then take its forces (zero until uploaded), and the VJPs "
                    "write lambda_bar (download_contact_force_bar). The contact arrays are kept "
                    "across sets and grow only for a set larger than any before; reallocate=True "
                    "frees them first and allocates them for this set, to give back what a "
                    "larger earlier set took.")
                .def("clear_contacts",
                    [](B& b) {
                        const DeviceGuard device_guard(b.model.device_id);
                        const auto lock = b.lock_call();
                        b.batch.clear_contacts();
                        forget_contact_bindings(b);
                    })
                .def_prop_ro("has_contacts", [](B& b) { return b.batch.has_contacts(); })
                .def(
                    "download_constraint_status",
                    [](B& b, bool release_gil) {
                        std::vector<int> iterations;
                        std::vector<T> residuals;
                        run_on_device(b, release_gil, [&] {
                            synchronize();
                            b.batch.download_constraint_status(iterations, residuals);
                        });
                        return nb::make_tuple(iterations, residuals);
                    },
                    nb::kw_only(), "release_gil"_a = true,
                    "(iterations, residuals): each robot's refinements and final residual in the "
                    "last constrained call, as lists.")
                .def_prop_ro("contact_force_dimension",
                    [](B& b) { return b.batch.contact_force_dimension(); })
                .def(
                    "upload_contact_forces",
                    [](B& b, const In2<T>& forces, bool release_gil) {
                        run_on_device(b, release_gil, [&] {
                            b.batch.upload_contact_forces(
                                std::vector<T>(forces.data(), forces.data() + forces.size()));
                        });
                    },
                    "forces"_a, nb::kw_only(), "release_gil"_a = true,
                    "The contact forces, (batch, force_dimension).")
                .def(
                    "upload_contact_force_tangents",
                    [](B& b, const In2<T>& tangents, bool release_gil) {
                        run_on_device(b, release_gil, [&] {
                            b.batch.upload_contact_force_tangent(
                                std::vector<T>(tangents.data(), tangents.data() + tangents.size()));
                        });
                    },
                    "tangents"_a, nb::kw_only(), "release_gil"_a = true,
                    "The JVPs' contact force tangents, (batch, force_dimension).")
                .def("clear_contact_force_tangents",
                    [](B& b) {
                        std::lock_guard<std::mutex> lock(b.mutex);
                        b.batch.clear_contact_force_tangent();
                    })
                .def(
                    "download_contact_force_bar",
                    [](B& b, bool release_gil) {
                        const std::size_t dimension
                            = static_cast<std::size_t>(b.batch.contact_force_dimension());
                        Owned<T> d(dimension * b.robots());
                        run_on_device(b, release_gil,
                            [&] { b.batch.download_contact_force_bar(*d.storage); });
                        return rows_by_batch(d, dimension, b.robots());
                    },
                    nb::kw_only(), "release_gil"_a = true,
                    "The last VJP's lambda_bar, (batch, force_dimension).")
                .def(
                    "upload_contact_forces_cuda",
                    [](B& b, const std::optional<CudaIn2<T>>& forces,
                        const std::optional<CudaIn2<T>>& tangents, std::uintptr_t stream) {
                        const std::size_t dimension
                            = static_cast<std::size_t>(b.batch.contact_force_dimension());
                        require(b.batch.has_contacts(), "upload_contacts first");
                        for (const auto* array :
                            { forces ? &*forces : nullptr, tangents ? &*tangents : nullptr }) {
                            if (array != nullptr) {
                                require_cuda_device(*array, b.model.device_id, "contact_forces");
                            }
                            require(array == nullptr
                                    || (array->shape(0) == b.robots()
                                        && array->shape(1) == dimension),
                                "contact arrays must have shape (batch, force_dimension)");
                        }
                        const cudaStream_t cuda_stream = to_stream(stream);
                        const DeviceGuard device_guard(b.model.device_id);
                        const auto lock = b.lock_call();
                        if (forces) {
                            copy_rows(b.batch.contact_forces_data(), forces->data(),
                                static_cast<int>(dimension), static_cast<int>(b.robots()),
                                cuda_stream);
                        }
                        if (tangents) {
                            copy_rows(b.batch.contact_force_tangent_data(), tangents->data(),
                                static_cast<int>(dimension), static_cast<int>(b.robots()),
                                cuda_stream);
                        }
                    },
                    "forces"_a = none, "tangents"_a = none, nb::kw_only(), "stream"_a = 0,
                    "CUDA-resident (batch, force_dimension) contact forces and their tangents, "
                    "enqueued on `stream`.")
                .def(
                    "contact_force_bar_cuda",
                    [](B& b, std::uintptr_t stream, nb::handle out) {
                        const DeviceGuard device_guard(b.model.device_id);
                        const auto lock = b.lock_call();
                        const Outputs<T> outputs(
                            out, 1, b.robots(), b.model.device_id, to_stream(stream));
                        return outputs.to_batch(0, b.batch.contact_force_bar_device(),
                            static_cast<std::size_t>(b.batch.contact_force_dimension()),
                            to_stream(stream));
                    },
                    nb::kw_only(), "stream"_a = 0, nb::arg("out").none() = nb::none(),
                    "The last VJP's lambda_bar as a fresh CUDA (batch, force_dimension) tensor.")
                .def(
                    "upload_tangents",
                    [](B& b, const std::optional<In2<T>>& dq, const std::optional<In2<T>>& dv,
                        const std::optional<In2<T>>& da, const std::optional<In2<T>>& dtau,
                        bool release_gil) {
                        run_on_device(b, release_gil, [&] {
                            if (dq) {
                                b.batch.upload_dq(
                                    std::vector<T>(dq->data(), dq->data() + dq->size()));
                            }
                            if (dv) {
                                b.batch.upload_dv(
                                    std::vector<T>(dv->data(), dv->data() + dv->size()));
                            }
                            if (da) {
                                b.batch.upload_da(
                                    std::vector<T>(da->data(), da->data() + da->size()));
                            }
                            if (dtau) {
                                b.batch.upload_dtau(
                                    std::vector<T>(dtau->data(), dtau->data() + dtau->size()));
                            }
                        });
                    },
                    "dq"_a = none, "dv"_a = none, "da"_a = none, "dtau"_a = none, nb::kw_only(),
                    "release_gil"_a = true,
                    "Tangent directions for the JVP (forward-mode) calls below: dq/dv for "
                    "rnea_jvp/aba_jvp; da is also mass_matvec's own x; dtau is also "
                    "inverse_mass_matvec's own "
                    "x. The others keep their last uploaded values.")
                .def(
                    "upload_external_force_tangents",
                    [](B& b, const In3<T>& forces, bool release_gil) {
                        run_on_device(b, release_gil, [&] {
                            b.batch.upload_external_force_tangent(
                                std::vector<T>(forces.data(), forces.data() + forces.size()));
                        });
                    },
                    "forces"_a, nb::kw_only(), "release_gil"_a = true,
                    "Tangent direction for the external wrenches, shape (batch, num_bodies, 6) "
                    "(used by rnea_jvp/aba_jvp when external_forces are also uploaded).")
                .def(
                    "upload_cotangents",
                    [](B& b, const std::optional<In2<T>>& tau_bar,
                        const std::optional<In2<T>>& a_bar, const std::optional<In2<T>>& y_bar,
                        bool release_gil) {
                        run_on_device(b, release_gil, [&] {
                            if (tau_bar) {
                                b.batch.upload_tau_bar(std::vector<T>(
                                    tau_bar->data(), tau_bar->data() + tau_bar->size()));
                            }
                            if (a_bar) {
                                b.batch.upload_a_bar(
                                    std::vector<T>(a_bar->data(), a_bar->data() + a_bar->size()));
                            }
                            if (y_bar) {
                                b.batch.upload_inverse_mass_matvec_vjp_y_bar(
                                    std::vector<T>(y_bar->data(), y_bar->data() + y_bar->size()));
                            }
                        });
                    },
                    "tau_bar"_a = none, "a_bar"_a = none, "y_bar"_a = none, nb::kw_only(),
                    "release_gil"_a = true,
                    "Cotangent inputs for the VJP (reverse-mode) calls below: tau_bar for "
                    "rnea_vjp, a_bar for aba_vjp, y_bar for mass_matvec_vjp (cotangent on "
                    "M(q) @ x) and inverse_mass_matvec_vjp (cotangent on M(q)^-1 @ x). The others "
                    "keep their "
                    "last uploaded values.");

            // Downloads as methods of the batch (results kept on the device by download=False).
            const auto download_method = [&](const char* method, auto fetch, const char* doc) {
                cls.def(
                    method,
                    [=](B& b, bool release) {
                        cuda_sync(b, release);
                        return fetch(b, release);
                    },
                    nb::kw_only(), "release_gil"_a = true, doc);
            };
            download_method(
                "download_tau", fetch_tau<T>, "Joint torques of the last rnea, (batch, nv).");
            download_method("download_accelerations", fetch_acc<T>,
                "Accelerations of the last aba / aba_derivatives, (batch, nv).");
            download_method(
                "download_mass_matrix", fetch_mass<T>, "Mass matrices, (batch, nv, nv).");
            download_method("download_inverse_mass_matrix", fetch_minv<T>,
                "Inverse mass matrices, (batch, nv, nv).");
            download_method(
                "download_rnea_derivatives", fetch_rnea_derivatives<T>, "(dtau/dq, dtau/dv).");
            download_method(
                "download_rnea_jvp_dtau", fetch_rnea_jvp_dtau<T>, "rnea_jvp's dtau, (batch, nv).");
            download_method("download_mass_matvec", fetch_mass_matvec_Mx<T>,
                "mass_matvec's M(q) @ x, (batch, nv).");
            download_method(
                "download_aba_jvp_da", fetch_aba_jvp_da<T>, "aba_jvp's da, (batch, nv).");
            download_method("download_inverse_mass_matvec", fetch_inverse_mass_matvec_z<T>,
                "inverse_mass_matvec's M(q)^-1 @ x, (batch, nv).");
            download_method(
                "download_jacobian", fetch_jac<T>, "The last body/frame Jacobian, (batch, 6, nv).");
            download_method("download_jacobian_time_derivative", fetch_jdot<T>,
                "The last Jacobian time derivative, (batch, 6, nv).");
            download_method("download_center_of_mass", fetch_com<T>, "(batch, 3).");
            download_method("download_center_of_mass_velocity", fetch_vcom<T>, "(batch, 3).");
            download_method("download_center_of_mass_acceleration", fetch_acom<T>, "(batch, 3).");
            download_method(
                "download_center_of_mass_jacobian", fetch_com_jac<T>, "(batch, 3, nv).");
            download_method("download_center_of_mass_jacobian_time_derivative", fetch_com_jdot<T>,
                "(batch, 3, nv).");
            cls.def(
                   "download_body_poses",
                   [](B& b, bool release) {
                       cuda_sync(b, release);
                       return download_poses(b, release);
                   },
                   nb::kw_only(), "release_gil"_a = true, "Body poses, (batch, num_bodies, 4, 4).")
                .def(
                    "download_body_velocities",
                    [](B& b, ReferenceFrame reference, bool release) {
                        cuda_sync(b, release);
                        return download_motions(b, false, reference, release);
                    },
                    "reference"_a = local, nb::kw_only(), "release_gil"_a = true)
                .def(
                    "download_body_accelerations",
                    [](B& b, ReferenceFrame reference, bool release) {
                        cuda_sync(b, release);
                        return download_motions(b, true, reference, release);
                    },
                    "reference"_a = local, nb::kw_only(), "release_gil"_a = true);
        }

    } // namespace

#ifdef ARTICULUS_PYTHON_HAS_JAX_FFI
    namespace jax_ffi
    {
        void bind_jax_ffi_cuda(nb::module_& m);
    }
#endif

    void bind_cuda(nb::module_& m)
    {
        m.def(
            "device_count",
            [] {
                int count = 0;
                return cudaGetDeviceCount(&count) == cudaSuccess ? count : 0;
            },
            "Number of CUDA devices (0 when there is no usable driver or device).");
        m.def("is_available", [] {
            int count = 0;
            return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
        });
        m.def(
            "synchronize",
            [](bool release_gil) {
                if (release_gil) {
                    nb::gil_scoped_release release;
                    synchronize();
                } else {
                    synchronize();
                }
            },
            nb::kw_only(), "release_gil"_a = true,
            "Wait for every launched kernel to finish (the GIL is released meanwhile).");

        m.def(
            "set_regime_config",
            [](const std::string& regime, int cooperative_batch_limit,
                int cooperative_block_threads) {
                require(cooperative_batch_limit >= 0, "cooperative_batch_limit must be >= 0");
                require(cooperative_block_threads >= 0, "cooperative_block_threads must be >= 0");
                cu::DefaultRegimeConfig cfg;
                cfg.regime = PyCudaBatch<double>::parse_regime(regime);
                cfg.cooperative_batch_limit = cooperative_batch_limit;
                cfg.cooperative_block_threads = cooperative_block_threads;
                cu::set_default_regime_config(cfg);
            },
            "regime"_a = "auto", "cooperative_batch_limit"_a = 0, "cooperative_block_threads"_a = 0,
            "Set the process-wide default CUDA multi-regime policy used whenever a Batch (or "
            "PyTorch / JAX CUDA op) leaves its fields at automatic defaults.");
        m.def(
            "get_regime_config",
            []() {
                const cu::DefaultRegimeConfig cfg = cu::default_regime_config();
                nb::dict d;
                d["regime"] = PyCudaBatch<double>::regime_name(cfg.regime);
                d["cooperative_batch_limit"] = cfg.cooperative_batch_limit;
                d["cooperative_block_threads"] = cfg.cooperative_block_threads;
                return d;
            },
            "Return the process-wide default CUDA multi-regime policy as a dict.");
        m.def(
            "reset_regime_config", []() { cu::reset_default_regime_config(); },
            "Reset the process-wide default CUDA multi-regime policy to automatic.");

        bind_cuda_batch_precision<double>(m, "");
        bind_cuda_batch_precision<float>(m, "32");
        bind_cuda_dynamics(m);
        bind_cuda_contacts(m);
        bind_cuda_kinematics(m);
        bind_cuda_manifold(m);
#ifdef ARTICULUS_PYTHON_HAS_JAX_FFI
        jax_ffi::bind_jax_ffi_cuda(m);
#endif
    }

} // namespace articulus_py

NB_MODULE(_cuda, m)
{
    namespace nb = nanobind;
    nb::module_::import_("articulus._core"); // the Model and ReferenceFrame types live there
    m.doc() = "Articulus CUDA batch algorithms (GPU-resident batches; the batch is the first array "
              "axis).";
    articulus_py::bind_cuda(m);
}
