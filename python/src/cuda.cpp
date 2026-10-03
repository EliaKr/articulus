#include "common.hpp"

#include <articulus/cuda.hpp>

#include <cuda_runtime_api.h>

// The CUDA batch API. Same conventions as `articulus.batch`: the batch is the LAST axis of every
// array ((dim, batch), which is the device layout). State is uploaded from numpy arrays into
// device memory, algorithms run there, and results are either downloaded (`download=True`, the
// default: the call synchronizes and returns numpy arrays) or kept on the device and fetched later
// with the Batch.download_* methods.

namespace articulus_py
{

    namespace
    {

        namespace cu = articulus::cuda;
        using articulus::ReferenceFrame;

        void synchronize() { cu::detail::check(cudaDeviceSynchronize(), "cudaDeviceSynchronize"); }

        // The device copy of a model.
        template <class T> struct PyDeviceModel
        {
            cu::DeviceModel<T> device;
            int nq, nv, bodies, frames;

            explicit PyDeviceModel(PyModel<T>& model) :
                device(model.model),
                nq(model.model.nq()),
                nv(model.model.nv()),
                bodies(model.model.num_bodies()),
                frames(model.model.num_frames())
            { }

            PyDeviceModel(const PyDeviceModel&) = delete;
            PyDeviceModel& operator=(const PyDeviceModel&) = delete;
        };

        // A batch of robots resident on the GPU, with a host mirror of its state for transfers.
        template <class T> struct PyCudaBatch
        {
            PyDeviceModel<T>& model;
            int batch_size;
            cu::Batch<T> batch;
            articulus::BatchState<T> state;
            std::mutex mutex; // serializes concurrent use of this batch (see run_native)

            PyCudaBatch(PyDeviceModel<T>& device_model, int size, int threads_per_block,
                articulus::Model<T>& host_model) :
                model(device_model),
                batch_size(size),
                batch(device_model.device, size, cu::LaunchConfig { threads_per_block }),
                state(host_model, size)
            { }

            PyCudaBatch(const PyCudaBatch&) = delete;
            PyCudaBatch& operator=(const PyCudaBatch&) = delete;
            std::size_t robots() const { return static_cast<std::size_t>(batch_size); }
            std::size_t nq() const { return static_cast<std::size_t>(model.nq); }
            std::size_t nv() const { return static_cast<std::size_t>(model.nv); }
            std::size_t bodies() const { return static_cast<std::size_t>(model.bodies); }
        };

        template <class T>
        nb::object rows_by_batch(Owned<T>& d, std::size_t rows, std::size_t batch)
        {
            return nb::cast(
                nb::ndarray<nb::numpy, T, nb::ndim<2>>(d.data(), { rows, batch }, d.owner));
        }

        // Entry (r, c) of robot k at (rows * c + r) * batch + k: (rows, cols, batch) strided view.
        template <class T>
        nb::object column_major_batch(
            Owned<T>& d, std::size_t rows, std::size_t cols, std::size_t batch)
        {
            return nb::cast(nb::ndarray<nb::numpy, T, nb::ndim<3>>(d.data(), { rows, cols, batch },
                d.owner,
                { static_cast<std::int64_t>(batch), static_cast<std::int64_t>(rows * batch), 1 }));
        }

        // Entry (r, c) of robot k at (r * cols + c) * batch + k: C-contiguous (rows, cols, batch).
        template <class T>
        nb::object row_major_batch(
            Owned<T>& d, std::size_t rows, std::size_t cols, std::size_t batch)
        {
            return nb::cast(nb::ndarray<nb::numpy, T, nb::ndim<3>>(d.data(), { rows, cols, batch },
                d.owner,
                { static_cast<std::int64_t>(cols * batch), static_cast<std::int64_t>(batch), 1 }));
        }

        template <class T> void copy_into(std::vector<T>& target, const In2<T>& source)
        {
            std::copy(source.data(), source.data() + target.size(), target.begin());
        }

        template <class T> nb::object download_poses(PyCudaBatch<T>& b, bool release)
        {
            std::vector<articulus::SE3<T>> poses(b.bodies() * b.robots());
            run_native(b.mutex, release, [&] { b.batch.download_body_poses(poses); });
            return pack_poses(b.bodies(), b.robots(), poses);
        }

        template <class T>
        nb::object download_motions(
            PyCudaBatch<T>& b, bool accelerations, ReferenceFrame reference, bool release)
        {
            static_assert(
                sizeof(articulus::SpatialMotion<T>) == 6 * sizeof(T), "SpatialMotion layout");
            Owned<articulus::SpatialMotion<T>> d(b.bodies() * b.robots());
            run_native(b.mutex, release, [&] {
                if (accelerations) {
                    b.batch.download_body_accelerations(*d.storage, reference);
                } else {
                    b.batch.download_body_velocities(*d.storage, reference);
                }
            });
            const auto batch = static_cast<std::int64_t>(b.robots());
            return nb::cast(nb::ndarray<nb::numpy, T, nb::ndim<3>>(reinterpret_cast<T*>(d.data()),
                { b.bodies(), 6, b.robots() }, d.owner, { 6 * batch, 1, 6 }));
        }

        template <class T> void bind_cuda_precision(nb::module_& m, const char* suffix)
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
            const auto sync
                = [](B& b, bool release) { run_native(b.mutex, release, [] { synchronize(); }); };

            nb::class_<DM>(m, name("DeviceModel").c_str(),
                "A model copied to the GPU. It is a snapshot: later changes to the host Model are "
                "not seen.")
                .def(nb::init<PyModel<T>&>(), "model"_a)
                .def_prop_ro("nq", [](const DM& self) { return self.nq; })
                .def_prop_ro("nv", [](const DM& self) { return self.nv; });

            nb::class_<B> cls(m, name("Batch").c_str(),
                "A batch of robots resident on the GPU. Arrays have the batch as their LAST axis: "
                "q is "
                "(nq, batch), v and tau (nv, batch). Upload the state, run algorithms "
                "(asynchronous until a "
                "download or synchronize()), and download results. Calls that transfer, launch or "
                "wait take "
                "release_gil=True: the GIL is released meanwhile (use one batch per thread).");
            cls.def(
                   "__init__",
                   [](B* self, DM& model, PyModel<T>& host, int batch_size, int threads_per_block) {
                       new (self) B(model, batch_size, threads_per_block, host.model);
                   },
                   "device_model"_a, "model"_a, "batch_size"_a, "threads_per_block"_a = 0,
                   nb::keep_alive<1, 2>(),
                   "`model` is the host Model the DeviceModel was made from (for the state "
                   "dimensions). "
                   "threads_per_block: 0 = choose by occupancy.")
                .def_prop_ro("batch_size", [](const B& self) { return self.batch_size; })
                .def(
                    "upload",
                    [](B& b, const std::optional<In2<T>>& q, const std::optional<In2<T>>& v,
                        const std::optional<In2<T>>& a, const std::optional<In2<T>>& tau,
                        bool release_gil) {
                        run_native(b.mutex, release_gil, [&] {
                            if (q) {
                                copy_into(b.state.q, *q);
                            }
                            if (v) {
                                copy_into(b.state.v, *v);
                            }
                            if (a) {
                                copy_into(b.state.a, *a);
                            }
                            if (tau) {
                                copy_into(b.state.tau, *tau);
                            }
                            if (q || v || a) {
                                b.batch.upload_state(b.state);
                            }
                            if (tau) {
                                b.batch.upload_tau(b.state);
                            }
                        });
                    },
                    "q"_a = none, "v"_a = none, "a"_a = none, "tau"_a = none, nb::kw_only(),
                    "release_gil"_a = true,
                    "Upload the given arrays; the others keep their last uploaded values (zero at "
                    "first). "
                    "Uploading q, v or a invalidates the computed state.")
                .def(
                    "upload_external_forces",
                    [](B& b, const In3<T>& forces, bool release_gil) {
                        run_native(b.mutex, release_gil, [&] {
                            std::vector<T> values(forces.data(), forces.data() + forces.size());
                            b.batch.upload_external_forces(values);
                        });
                    },
                    "forces"_a, nb::kw_only(), "release_gil"_a = true,
                    "Body-local wrenches (moment, force) of shape (num_bodies, 6, batch).")
                .def("clear_external_forces", [](B& b) { b.batch.clear_external_forces(); })
                .def(
                    "upload_tangents",
                    [](B& b, const std::optional<In2<T>>& dq, const std::optional<In2<T>>& dv,
                        const std::optional<In2<T>>& da, const std::optional<In2<T>>& dtau,
                        bool release_gil) {
                        run_native(b.mutex, release_gil, [&] {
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
                    "rnea_jvp/aba_jvp; da is also crba_mvp's own x; dtau is also crba_jvp's own "
                    "x. The others keep their last uploaded values.")
                .def(
                    "upload_external_force_tangents",
                    [](B& b, const In3<T>& forces, bool release_gil) {
                        run_native(b.mutex, release_gil, [&] {
                            b.batch.upload_external_force_tangent(
                                std::vector<T>(forces.data(), forces.data() + forces.size()));
                        });
                    },
                    "forces"_a, nb::kw_only(), "release_gil"_a = true,
                    "Tangent direction for the external wrenches, shape (num_bodies, 6, batch) "
                    "(used by rnea_jvp/aba_jvp when external_forces are also uploaded).")
                .def(
                    "upload_cotangents",
                    [](B& b, const std::optional<In2<T>>& tau_bar,
                        const std::optional<In2<T>>& a_bar, const std::optional<In2<T>>& y_bar,
                        bool release_gil) {
                        run_native(b.mutex, release_gil, [&] {
                            if (tau_bar) {
                                b.batch.upload_tau_bar(std::vector<T>(
                                    tau_bar->data(), tau_bar->data() + tau_bar->size()));
                            }
                            if (a_bar) {
                                b.batch.upload_a_bar(
                                    std::vector<T>(a_bar->data(), a_bar->data() + a_bar->size()));
                            }
                            if (y_bar) {
                                b.batch.upload_crba_vjp_y_bar(
                                    std::vector<T>(y_bar->data(), y_bar->data() + y_bar->size()));
                            }
                        });
                    },
                    "tau_bar"_a = none, "a_bar"_a = none, "y_bar"_a = none, nb::kw_only(),
                    "release_gil"_a = true,
                    "Cotangent inputs for the VJP (reverse-mode) calls below: tau_bar for "
                    "rnea_vjp, a_bar for aba_vjp, y_bar for crba_mvp_vjp (cotangent on "
                    "M(q) @ x) and crba_vjp (cotangent on M(q)^-1 @ x). The others keep their "
                    "last uploaded values.");

            // ---- result fetchers: allocate (GIL), download (native, GIL released), wrap (GIL)
            // ---- Each raises RuntimeError if its result was not computed.
            const auto fetch_tau = [](B& b, bool release) {
                Owned<T> d(b.state.tau.size());
                run_native(b.mutex, release, [&] {
                    b.batch.download_tau(b.state);
                    *d.storage = b.state.tau;
                });
                return rows_by_batch(d, b.nv(), b.robots());
            };
            const auto fetch_acc = [](B& b, bool release) {
                Owned<T> d(b.state.a.size());
                run_native(b.mutex, release, [&] {
                    b.batch.download_accelerations(b.state);
                    *d.storage = b.state.a;
                });
                return rows_by_batch(d, b.nv(), b.robots());
            };
            const auto fetch_mass = [](B& b, bool release) {
                Owned<T> d(b.nv() * b.nv() * b.robots());
                run_native(b.mutex, release, [&] { b.batch.download_mass_matrix(*d.storage); });
                return row_major_batch(d, b.nv(), b.nv(), b.robots());
            };
            const auto fetch_minv = [](B& b, bool release) {
                Owned<T> d(b.nv() * b.nv() * b.robots());
                run_native(
                    b.mutex, release, [&] { b.batch.download_crba_derivatives(*d.storage); });
                return row_major_batch(d, b.nv(), b.nv(), b.robots());
            };
            const auto fetch_jac = [](B& b, bool release) {
                Owned<T> d(6 * b.nv() * b.robots());
                run_native(b.mutex, release, [&] { b.batch.download_jacobian(*d.storage); });
                return column_major_batch(d, 6, b.nv(), b.robots());
            };
            const auto fetch_jdot = [](B& b, bool release) {
                Owned<T> d(6 * b.nv() * b.robots());
                run_native(b.mutex, release,
                    [&] { b.batch.download_jacobian_time_derivative(*d.storage); });
                return column_major_batch(d, 6, b.nv(), b.robots());
            };
            const auto fetch_com_jac = [](B& b, bool release) {
                Owned<T> d(3 * b.nv() * b.robots());
                run_native(b.mutex, release,
                    [&] { b.batch.download_center_of_mass_jacobian(*d.storage); });
                return column_major_batch(d, 3, b.nv(), b.robots());
            };
            const auto fetch_com_jdot = [](B& b, bool release) {
                Owned<T> d(3 * b.nv() * b.robots());
                run_native(b.mutex, release,
                    [&] { b.batch.download_center_of_mass_jacobian_time_derivative(*d.storage); });
                return column_major_batch(d, 3, b.nv(), b.robots());
            };
            const auto fetch_com = [](B& b, bool release) {
                Owned<T> d(3 * b.robots());
                run_native(b.mutex, release, [&] { b.batch.download_center_of_mass(*d.storage); });
                return rows_by_batch(d, 3, b.robots());
            };
            const auto fetch_vcom = [](B& b, bool release) {
                Owned<T> d(3 * b.robots());
                run_native(b.mutex, release,
                    [&] { b.batch.download_center_of_mass_velocity(*d.storage); });
                return rows_by_batch(d, 3, b.robots());
            };
            const auto fetch_acom = [](B& b, bool release) {
                Owned<T> d(3 * b.robots());
                run_native(b.mutex, release,
                    [&] { b.batch.download_center_of_mass_acceleration(*d.storage); });
                return rows_by_batch(d, 3, b.robots());
            };
            const auto fetch_rnea_derivatives = [](B& b, bool release) {
                Owned<T> dq(b.nv() * b.nv() * b.robots()), dv(b.nv() * b.nv() * b.robots());
                run_native(b.mutex, release,
                    [&] { b.batch.download_rnea_derivatives(*dq.storage, *dv.storage); });
                return nb::make_tuple(row_major_batch(dq, b.nv(), b.nv(), b.robots()),
                    row_major_batch(dv, b.nv(), b.nv(), b.robots()));
            };
            const auto fetch_rnea_jvp_dtau = [](B& b, bool release) {
                Owned<T> d(b.nv() * b.robots());
                run_native(b.mutex, release,
                    [&] { b.batch.download(b.batch.rnea_jvp_dtau_device(), *d.storage); });
                return rows_by_batch(d, b.nv(), b.robots());
            };
            const auto fetch_crba_mvp_Mx = [](B& b, bool release) {
                Owned<T> d(b.nv() * b.robots());
                run_native(b.mutex, release,
                    [&] { b.batch.download(b.batch.crba_mvp_Mx_device(), *d.storage); });
                return rows_by_batch(d, b.nv(), b.robots());
            };
            const auto fetch_aba_jvp_dqddot = [](B& b, bool release) {
                Owned<T> d(b.nv() * b.robots());
                run_native(b.mutex, release,
                    [&] { b.batch.download(b.batch.aba_jvp_dqddot_device(), *d.storage); });
                return rows_by_batch(d, b.nv(), b.robots());
            };
            const auto fetch_crba_jvp_Mx = [](B& b, bool release) {
                Owned<T> d(b.nv() * b.robots());
                run_native(b.mutex, release,
                    [&] { b.batch.download(b.batch.crba_jvp_Mx_device(), *d.storage); });
                return rows_by_batch(d, b.nv(), b.robots());
            };

            // Downloads as methods of the batch (results kept on the device by download=False).
            const auto download_method = [&](const char* method, auto fetch, const char* doc) {
                cls.def(
                    method,
                    [=](B& b, bool release) {
                        sync(b, release);
                        return fetch(b, release);
                    },
                    nb::kw_only(), "release_gil"_a = true, doc);
            };
            download_method(
                "download_tau", fetch_tau, "Joint torques of the last rnea, (nv, batch).");
            download_method("download_accelerations", fetch_acc,
                "Accelerations of the last aba / aba_derivatives, (nv, batch).");
            download_method("download_mass_matrix", fetch_mass, "Mass matrices, (nv, nv, batch).");
            download_method(
                "download_crba_derivatives", fetch_minv, "Inverse mass matrices, (nv, nv, batch).");
            download_method(
                "download_rnea_derivatives", fetch_rnea_derivatives, "(dtau/dq, dtau/dv).");
            download_method(
                "download_rnea_jvp_dtau", fetch_rnea_jvp_dtau, "rnea_jvp's dtau, (nv, batch).");
            download_method(
                "download_crba_mvp", fetch_crba_mvp_Mx, "crba_mvp's M(q) @ x, (nv, batch).");
            download_method(
                "download_aba_jvp_dqddot", fetch_aba_jvp_dqddot, "aba_jvp's dqddot, (nv, batch).");
            download_method(
                "download_crba_jvp", fetch_crba_jvp_Mx, "crba_jvp's M(q)^-1 @ x, (nv, batch).");
            download_method(
                "download_jacobian", fetch_jac, "The last body/frame Jacobian, (6, nv, batch).");
            download_method("download_jacobian_time_derivative", fetch_jdot,
                "The last Jacobian time derivative, (6, nv, batch).");
            download_method("download_center_of_mass", fetch_com, "(3, batch).");
            download_method("download_center_of_mass_velocity", fetch_vcom, "(3, batch).");
            download_method("download_center_of_mass_acceleration", fetch_acom, "(3, batch).");
            download_method("download_center_of_mass_jacobian", fetch_com_jac, "(3, nv, batch).");
            download_method("download_center_of_mass_jacobian_time_derivative", fetch_com_jdot,
                "(3, nv, batch).");
            cls.def(
                   "download_body_poses",
                   [sync](B& b, bool release) {
                       sync(b, release);
                       return download_poses(b, release);
                   },
                   nb::kw_only(), "release_gil"_a = true, "Body poses, (num_bodies, 4, 4, batch).")
                .def(
                    "download_body_velocities",
                    [sync](B& b, ReferenceFrame reference, bool release) {
                        sync(b, release);
                        return download_motions(b, false, reference, release);
                    },
                    "reference"_a = local, nb::kw_only(), "release_gil"_a = true)
                .def(
                    "download_body_accelerations",
                    [sync](B& b, ReferenceFrame reference, bool release) {
                        sync(b, release);
                        return download_motions(b, true, reference, release);
                    },
                    "reference"_a = local, nb::kw_only(), "release_gil"_a = true);

            // ---- algorithms: launch, and download the result unless download=False --------
            const auto launch = [](B& b, bool release, auto&& function) {
                run_native(b.mutex, release, [&] { function(); });
            };
            const auto simple = [&](const char* fn, auto launcher, auto fetch, const char* doc) {
                m.def(
                    fn,
                    [=](B& b, bool download, bool release) -> nb::object {
                        launch(b, release, [&] { launcher(b); });
                        if (!download) {
                            return nb::none();
                        }
                        sync(b, release);
                        return fetch(b, release);
                    },
                    "batch"_a, "download"_a = true, nb::kw_only(), "release_gil"_a = true, doc);
            };
            simple(
                "rnea", [](B& b) { cu::rnea(b.model.device, b.batch); }, fetch_tau,
                "Inverse dynamics (uses q, v, a and any uploaded external forces): torques (nv, "
                "batch).");
            simple(
                "aba", [](B& b) { cu::aba(b.model.device, b.batch); }, fetch_acc,
                "Forward dynamics (uses q, v, tau and any external forces): accelerations (nv, "
                "batch).");
            simple(
                "crba", [](B& b) { cu::crba(b.model.device, b.batch); }, fetch_mass,
                "Mass matrices, (nv, nv, batch).");
            simple(
                "crba_derivatives", [](B& b) { cu::crba_derivatives(b.model.device, b.batch); },
                fetch_minv, "Inverse mass matrices, (nv, nv, batch).");
            simple(
                "rnea_derivatives", [](B& b) { cu::rnea_derivatives(b.model.device, b.batch); },
                fetch_rnea_derivatives, "(dtau/dq, dtau/dv), each (nv, nv, batch).");
            m.def(
                "aba_derivatives",
                [=](B& b, bool download, bool release) -> nb::object {
                    launch(b, release, [&] { cu::aba_derivatives(b.model.device, b.batch); });
                    if (!download) {
                        return nb::none();
                    }
                    sync(b, release);
                    Owned<T> dq(b.nv() * b.nv() * b.robots()), dv(b.nv() * b.nv() * b.robots()),
                        dtau(b.nv() * b.nv() * b.robots());
                    run_native(b.mutex, release, [&] {
                        b.batch.download_aba_derivatives(*dq.storage, *dv.storage, *dtau.storage);
                    });
                    return nb::make_tuple(row_major_batch(dq, b.nv(), b.nv(), b.robots()),
                        row_major_batch(dv, b.nv(), b.nv(), b.robots()),
                        row_major_batch(dtau, b.nv(), b.nv(), b.robots()), fetch_acc(b, release));
                },
                "batch"_a, "download"_a = true, nb::kw_only(), "release_gil"_a = true,
                "(da/dq, da/dv, da/dtau, a): each matrix (nv, nv, batch), a (nv, batch).");

            // ---- forward-mode (JVP) and reverse-mode (VJP) companions ----------------------
            m.def(
                "rnea_jvp",
                [=](B& b, bool download, bool release) -> nb::object {
                    launch(b, release, [&] { cu::rnea_jvp(b.model.device, b.batch); });
                    if (!download) {
                        return nb::none();
                    }
                    sync(b, release);
                    return nb::make_tuple(fetch_tau(b, release), fetch_rnea_jvp_dtau(b, release));
                },
                "batch"_a, "download"_a = true, nb::kw_only(), "release_gil"_a = true,
                "Forward-mode (JVP) companion to rnea: (tau, dtau). Needs dq/dv/da uploaded via "
                "upload_tangents (and optionally external_force_tangents); overwrites tau the "
                "same way rnea() itself does.");
            simple(
                "crba_mvp", [](B& b) { cu::crba_mvp(b.model.device, b.batch); }, fetch_crba_mvp_Mx,
                "M(q) @ x directly, without assembling M, (nv, batch). Needs x uploaded via "
                "upload_tangents(da=...).");
            m.def(
                "aba_jvp",
                [=](B& b, bool download, bool release) -> nb::object {
                    launch(b, release, [&] { cu::aba_jvp(b.model.device, b.batch); });
                    if (!download) {
                        return nb::none();
                    }
                    sync(b, release);
                    return nb::make_tuple(fetch_acc(b, release), fetch_aba_jvp_dqddot(b, release));
                },
                "batch"_a, "download"_a = true, nb::kw_only(), "release_gil"_a = true,
                "Forward-mode (JVP) companion to aba: (qddot, dqddot). Needs dq/dv/dtau "
                "uploaded via upload_tangents; overwrites the accelerations the same way aba() "
                "itself does.");
            simple(
                "crba_jvp", [](B& b) { cu::crba_jvp(b.model.device, b.batch); }, fetch_crba_jvp_Mx,
                "M(q)^-1 @ x directly, without assembling the inverse mass matrix, (nv, batch). "
                "Needs x uploaded via upload_tangents(dtau=...).");
            m.def(
                "rnea_vjp",
                [=](B& b, bool download, bool release) -> nb::object {
                    launch(b, release, [&] { cu::rnea_vjp(b.model.device, b.batch); });
                    if (!download) {
                        return nb::none();
                    }
                    sync(b, release);
                    Owned<T> q_bar(b.nv() * b.robots()), v_bar(b.nv() * b.robots()),
                        a_bar(b.nv() * b.robots());
                    run_native(b.mutex, release, [&] {
                        b.batch.download(b.batch.rnea_vjp_q_bar_device(), *q_bar.storage);
                        b.batch.download(b.batch.rnea_vjp_v_bar_device(), *v_bar.storage);
                        b.batch.download(b.batch.rnea_vjp_a_bar_device(), *a_bar.storage);
                    });
                    return nb::make_tuple(fetch_tau(b, release),
                        rows_by_batch(q_bar, b.nv(), b.robots()),
                        rows_by_batch(v_bar, b.nv(), b.robots()),
                        rows_by_batch(a_bar, b.nv(), b.robots()));
                },
                "batch"_a, "download"_a = true, nb::kw_only(), "release_gil"_a = true,
                "Reverse-mode (VJP) companion to rnea: (tau, q_bar, v_bar, a_bar). Needs "
                "tau_bar uploaded via upload_cotangents; overwrites tau the same way rnea() "
                "itself does.");
            m.def(
                "aba_vjp",
                [=](B& b, bool download, bool release) -> nb::object {
                    launch(b, release, [&] { cu::aba_vjp(b.model.device, b.batch); });
                    if (!download) {
                        return nb::none();
                    }
                    sync(b, release);
                    Owned<T> tau_bar(b.nv() * b.robots()), q_bar(b.nv() * b.robots()),
                        v_bar(b.nv() * b.robots());
                    run_native(b.mutex, release, [&] {
                        b.batch.download(b.batch.aba_vjp_tau_bar_device(), *tau_bar.storage);
                        b.batch.download(b.batch.aba_vjp_q_bar_device(), *q_bar.storage);
                        b.batch.download(b.batch.aba_vjp_v_bar_device(), *v_bar.storage);
                    });
                    return nb::make_tuple(fetch_acc(b, release),
                        rows_by_batch(tau_bar, b.nv(), b.robots()),
                        rows_by_batch(q_bar, b.nv(), b.robots()),
                        rows_by_batch(v_bar, b.nv(), b.robots()));
                },
                "batch"_a, "download"_a = true, nb::kw_only(), "release_gil"_a = true,
                "Reverse-mode (VJP) companion to aba: (qddot, tau_bar, q_bar, v_bar). Needs "
                "a_bar uploaded via upload_cotangents; overwrites the accelerations the same "
                "way aba() itself does.");
            m.def(
                "crba_mvp_vjp",
                [=](B& b, bool download, bool release) -> nb::object {
                    launch(b, release, [&] { cu::crba_mvp_vjp(b.model.device, b.batch); });
                    if (!download) {
                        return nb::none();
                    }
                    sync(b, release);
                    Owned<T> q_bar(b.nv() * b.robots()), x_bar(b.nv() * b.robots());
                    run_native(b.mutex, release, [&] {
                        b.batch.download(b.batch.crba_mvp_vjp_q_bar_device(), *q_bar.storage);
                        b.batch.download(b.batch.crba_mvp_vjp_x_bar_device(), *x_bar.storage);
                    });
                    return nb::make_tuple(fetch_crba_mvp_Mx(b, release),
                        rows_by_batch(q_bar, b.nv(), b.robots()),
                        rows_by_batch(x_bar, b.nv(), b.robots()));
                },
                "batch"_a, "download"_a = true, nb::kw_only(), "release_gil"_a = true,
                "Reverse-mode (VJP) companion to crba_mvp: (y, q_bar, x_bar) for y = M(q) @ x. "
                "Needs x uploaded via upload_tangents(da=...) and the cotangent via "
                "upload_cotangents(y_bar=...).");
            m.def(
                "crba_vjp",
                [=](B& b, bool download, bool release) -> nb::object {
                    launch(b, release, [&] { cu::crba_vjp(b.model.device, b.batch); });
                    if (!download) {
                        return nb::none();
                    }
                    sync(b, release);
                    Owned<T> q_bar(b.nv() * b.robots()), x_bar(b.nv() * b.robots());
                    run_native(b.mutex, release, [&] {
                        b.batch.download(b.batch.crba_vjp_q_bar_device(), *q_bar.storage);
                        b.batch.download(b.batch.crba_vjp_x_bar_device(), *x_bar.storage);
                    });
                    return nb::make_tuple(fetch_crba_jvp_Mx(b, release),
                        rows_by_batch(q_bar, b.nv(), b.robots()),
                        rows_by_batch(x_bar, b.nv(), b.robots()));
                },
                "batch"_a, "download"_a = true, nb::kw_only(), "release_gil"_a = true,
                "Reverse-mode (VJP) companion to crba_jvp: (z, q_bar, x_bar) for "
                "z = M(q)^-1 @ x. Needs x uploaded via upload_tangents(dtau=...) and the "
                "cotangent via upload_cotangents(y_bar=...).");

            simple(
                "forward_kinematics", [](B& b) { cu::forward_kinematics(b.model.device, b.batch); },
                [](B& b, bool release) { return download_poses(b, release); },
                "Body poses, (num_bodies, 4, 4, batch).");
            m.def(
                "forward_velocities",
                [=](B& b, ReferenceFrame reference, bool download, bool release) -> nb::object {
                    launch(b, release, [&] { cu::forward_velocities(b.model.device, b.batch); });
                    if (!download) {
                        return nb::none();
                    }
                    sync(b, release);
                    return download_motions(b, false, reference, release);
                },
                "batch"_a, "reference"_a = local, "download"_a = true, nb::kw_only(),
                "release_gil"_a = true, "Body spatial velocities, (num_bodies, 6, batch).");
            m.def(
                "forward_accelerations",
                [=](B& b, ReferenceFrame reference, bool download, bool release) -> nb::object {
                    launch(b, release, [&] { cu::forward_accelerations(b.model.device, b.batch); });
                    if (!download) {
                        return nb::none();
                    }
                    sync(b, release);
                    return download_motions(b, true, reference, release);
                },
                "batch"_a, "reference"_a = local, "download"_a = true, nb::kw_only(),
                "release_gil"_a = true, "Body spatial accelerations, (num_bodies, 6, batch).");

            // Jacobians and their time derivatives. Like the C++ API, a call reuses the poses (and
            // velocities) the batch already holds and otherwise computes them from the state.
            m.def(
                "body_jacobian",
                [=](B& b, int body, ReferenceFrame reference, bool download,
                    bool release) -> nb::object {
                    launch(b, release,
                        [&] { cu::body_jacobian(b.model.device, b.batch, body, reference); });
                    if (!download) {
                        return nb::none();
                    }
                    sync(b, release);
                    return fetch_jac(b, release);
                },
                "batch"_a, "body"_a, "reference"_a = local, "download"_a = true, nb::kw_only(),
                "release_gil"_a = true, "Body Jacobians, (6, nv, batch).");
            m.def(
                "frame_jacobian",
                [=](B& b, int frame, ReferenceFrame reference, bool download,
                    bool release) -> nb::object {
                    launch(b, release,
                        [&] { cu::frame_jacobian(b.model.device, b.batch, frame, reference); });
                    if (!download) {
                        return nb::none();
                    }
                    sync(b, release);
                    return fetch_jac(b, release);
                },
                "batch"_a, "frame"_a, "reference"_a = local, "download"_a = true, nb::kw_only(),
                "release_gil"_a = true, "Frame Jacobians, (6, nv, batch).");
            m.def(
                "compute_jacobians",
                [=](B& b, bool release) {
                    launch(b, release, [&] { cu::compute_jacobians(b.model.device, b.batch); });
                },
                "batch"_a, nb::kw_only(), "release_gil"_a = true,
                "Cache the world-frame columns of every joint on the device (computing the poses "
                "first if "
                "needed); later body_jacobian / frame_jacobian calls only transform the support "
                "path.");
            m.def(
                "body_jacobian_time_derivative",
                [=](B& b, int body, ReferenceFrame reference, bool download,
                    bool release) -> nb::object {
                    launch(b, release, [&] {
                        cu::body_jacobian_time_derivative(b.model.device, b.batch, body, reference);
                    });
                    if (!download) {
                        return nb::none();
                    }
                    sync(b, release);
                    return fetch_jdot(b, release);
                },
                "batch"_a, "body"_a, "reference"_a = local, "download"_a = true, nb::kw_only(),
                "release_gil"_a = true,
                "Time derivative of the body Jacobians, (6, nv, batch); uses q and v of the "
                "batch.");
            m.def(
                "frame_jacobian_time_derivative",
                [=](B& b, int frame, ReferenceFrame reference, bool download,
                    bool release) -> nb::object {
                    launch(b, release, [&] {
                        cu::frame_jacobian_time_derivative(
                            b.model.device, b.batch, frame, reference);
                    });
                    if (!download) {
                        return nb::none();
                    }
                    sync(b, release);
                    return fetch_jdot(b, release);
                },
                "batch"_a, "frame"_a, "reference"_a = local, "download"_a = true, nb::kw_only(),
                "release_gil"_a = true, "Time derivative of the frame Jacobians, (6, nv, batch).");
            m.def(
                "compute_jacobians_time_derivative",
                [=](B& b, bool release) {
                    launch(b, release,
                        [&] { cu::compute_jacobians_time_derivative(b.model.device, b.batch); });
                },
                "batch"_a, nb::kw_only(), "release_gil"_a = true,
                "Cache every joint column and its time derivative (from the batch's q and v); "
                "later "
                "Jacobian-derivative calls (any target, and the center of mass) reuse it while the "
                "state "
                "is unchanged.");
            simple(
                "center_of_mass_jacobian",
                [](B& b) { cu::center_of_mass_jacobian(b.model.device, b.batch); }, fetch_com_jac,
                "Center-of-mass Jacobians, (3, nv, batch).");
            simple(
                "center_of_mass_jacobian_time_derivative",
                [](B& b) { cu::center_of_mass_jacobian_time_derivative(b.model.device, b.batch); },
                fetch_com_jdot, "Time derivative of the center-of-mass Jacobians, (3, nv, batch).");
            m.def(
                "center_of_mass",
                [=](B& b, bool velocity, bool acceleration, bool download,
                    bool release) -> nb::object {
                    require(!acceleration || velocity, "the acceleration needs the velocity too");
                    launch(b, release, [&] {
                        if (acceleration) {
                            cu::center_of_mass_acceleration(b.model.device, b.batch);
                        } else if (velocity) {
                            cu::center_of_mass_velocity(b.model.device, b.batch);
                        } else {
                            cu::center_of_mass(b.model.device, b.batch);
                        }
                    });
                    if (!download) {
                        return nb::none();
                    }
                    sync(b, release);
                    if (acceleration) {
                        return nb::make_tuple(
                            fetch_com(b, release), fetch_vcom(b, release), fetch_acom(b, release));
                    }
                    if (velocity) {
                        return nb::make_tuple(fetch_com(b, release), fetch_vcom(b, release));
                    }
                    return fetch_com(b, release);
                },
                "batch"_a, nb::kw_only(), "velocity"_a = false, "acceleration"_a = false,
                "download"_a = true, "release_gil"_a = true,
                "World center of mass (3, batch): com, (com, velocity) with velocity=True, or "
                "(com, "
                "velocity, classical acceleration) with acceleration=True.");
        }

    } // namespace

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
        bind_cuda_precision<double>(m, "");
        bind_cuda_precision<float>(m, "32");
    }

} // namespace articulus_py

NB_MODULE(_cuda, m)
{
    namespace nb = nanobind;
    nb::module_::import_("articulus._core"); // the Model and ReferenceFrame types live there
    m.doc() = "Articulus CUDA batch algorithms (GPU-resident batches; the batch is the last array "
              "axis).";
    articulus_py::bind_cuda(m);
}
