#include "model.hpp"

#include <articulus/viz/geometry.hpp>
#include <articulus/viz/viewer.hpp>

#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#include <cmath>

namespace articulus_py
{
    namespace
    {
        using ViewerModel = articulus::viz::ViewerModel;
        using ViewerObject = articulus::viz::ViewerObject;
        using VisualShape = articulus::viz::VisualShape;
        using ShapeKind = articulus::viz::ShapeKind;

        template <class Array> void require_finite(const Array& array, const char* name)
        {
            for (std::size_t i = 0; i < array.size(); ++i) {
                require(std::isfinite(array.data()[i]),
                    std::string(name) + " must contain only finite values");
            }
        }

        void require_positive(const In1<double>& value, const char* name)
        {
            require_finite(value, name);
            for (std::size_t i = 0; i < value.size(); ++i) {
                require(value.data()[i] > 0.0, std::string(name) + " must contain positive values");
            }
        }

        articulus::SE3<double> checked_pose(
            const std::optional<In2<double>>& pose, const char* name = "pose")
        {
            if (!pose) {
                return articulus::SE3<double>::identity();
            }
            require_finite(*pose, name);
            return to_se3(*pose, name);
        }

        std::vector<articulus::viz::BodyVisuals> load_visuals(
            PyModel<double>& model, const std::optional<std::string>& urdf, bool collision)
        {
            if (!urdf) {
                return { };
            }
            return collision ? articulus::viz::load_urdf_collision_geometry(*urdf, model.model)
                             : articulus::viz::load_urdf_visual_geometry(*urdf, model.model);
        }

        struct PyModelInstance
        {
            ViewerModel value;

            PyModelInstance(PyModel<double>& model, const std::optional<std::string>& urdf,
                bool collision, std::string name, const std::optional<In2<double>>& pose) :
                value { name.empty() ? "model" : std::move(name), model.model,
                    load_visuals(model, urdf, collision), checked_pose(pose) }

            { }
        };

        struct PySceneObject
        {
            ViewerObject value;

            PySceneObject(std::string name, std::string kind,
                const std::optional<In1<double>>& size, double radius, double length,
                const std::optional<std::string>& mesh, const std::optional<In1<double>>& scale,
                const std::optional<In2<double>>& pose, const std::optional<In1<double>>& color) :
                value { name.empty() ? "object" : std::move(name), checked_pose(pose), { } }

            {
                VisualShape shape;
                if (kind == "box") {
                    require(size.has_value(), "box objects require size=(x, y, z)");
                    check_size(*size, 3, "size");
                    require_positive(*size, "size");
                    shape.kind = ShapeKind::Box;
                    shape.box_size = to_vec3(*size, "size");
                } else if (kind == "cylinder") {
                    require(std::isfinite(radius) && std::isfinite(length) && radius > 0.0
                            && length > 0.0,
                        "cylinder objects require finite positive radius and length");
                    shape.kind = ShapeKind::Cylinder;
                    shape.radius = radius;
                    shape.length = length;
                } else if (kind == "cone") {
                    require(std::isfinite(radius) && std::isfinite(length) && radius > 0.0
                            && length > 0.0,
                        "cone objects require finite positive radius and length");
                    shape.kind = ShapeKind::Cone;
                    shape.radius = radius;
                    shape.length = length;
                } else if (kind == "sphere") {
                    require(std::isfinite(radius) && radius > 0.0,
                        "sphere objects require a finite positive radius");
                    shape.kind = ShapeKind::Sphere;
                    shape.radius = radius;
                } else if (kind == "mesh") {
                    require(mesh.has_value() && !mesh->empty(),
                        "mesh objects require mesh='path/to/file'");
                    shape.kind = ShapeKind::Mesh;
                    shape.mesh_path = *mesh;
                    if (scale) {
                        check_size(*scale, 3, "scale");
                        require_positive(*scale, "scale");
                        shape.mesh_scale = to_vec3(*scale, "scale");
                    }
                } else {
                    throw nb::value_error(
                        "kind must be 'box', 'cylinder', 'cone', 'sphere' or 'mesh'");
                }
                if (color) {
                    require(color->size() == 3 || color->size() == 4,
                        "color must have three RGB or four RGBA entries");
                    require_finite(*color, "color");
                    for (std::size_t i = 0; i < color->size(); ++i) {
                        require(color->data()[i] >= 0.0 && color->data()[i] <= 1.0,
                            "color components must be in [0, 1]");
                    }
                    shape.has_color = true;
                    shape.color = { color->data()[0], color->data()[1], color->data()[2],
                        color->size() == 4 ? color->data()[3] : 1.0 };
                }
                value.shapes.push_back(std::move(shape));
            }
        };

        struct PyViewer
        {
            // Each model instance's nq: Viewer::update_model reads that many values from q.
            // Before `viewer`, which the scene constructor builds after filling it.
            std::vector<std::size_t> nq;
            articulus::viz::Viewer viewer;

            PyViewer(const articulus::Model<double>& model,
                std::vector<articulus::viz::BodyVisuals> visuals,
                articulus::viz::ViewerOptions options) :
                nq { static_cast<std::size_t>(model.nq()) },
                viewer(model, std::move(visuals), options)
            { }

            PyViewer(articulus::viz::ViewerScene scene, articulus::viz::ViewerOptions options) :
                viewer(scene_nq(scene, nq), options)
            { }

            // q for model instance `model`, checked against its nq.
            const double* configuration(std::size_t model, const In1<double>& q) const
            {
                if (model >= nq.size()) {
                    throw nb::index_error("viewer model index out of range");
                }
                if (q.size() != nq[model]) {
                    throw nb::value_error(("q must have " + std::to_string(nq[model])
                        + " entries (the model's nq); got " + std::to_string(q.size()))
                            .c_str());
                }
                return q.data();
            }

        private:
            static articulus::viz::ViewerScene scene_nq(
                articulus::viz::ViewerScene& scene, std::vector<std::size_t>& nq)
            {
                for (const auto& instance : scene.models) {
                    nq.push_back(static_cast<std::size_t>(instance.model.nq()));
                }
                return std::move(scene);
            }
        };

        using Poses = nb::ndarray<const double, nb::ndim<3>, nb::device::cpu, nb::c_contig>;

        articulus::SE3<double> checked_pose_required(const In2<double>& pose, const char* name)
        {
            require_finite(pose, name);
            return to_se3(pose, name);
        }

        std::vector<articulus::SE3<double>> checked_poses(const Poses& poses)
        {
            require(poses.shape(1) == 4 && poses.shape(2) == 4, "poses must have shape (n, 4, 4)");
            require_finite(poses, "poses");
            std::vector<articulus::SE3<double>> values(poses.shape(0));
            for (std::size_t i = 0; i < values.size(); ++i) {
                const double* p = poses.data() + 16 * i;
                values[i] = { articulus::SO3<double>(articulus::Mat3<double> {
                                  p[0], p[1], p[2], p[4], p[5], p[6], p[8], p[9], p[10] }),
                    { p[3], p[7], p[11] } };
            }
            return values;
        }

        struct PyViewerUpdate
        {
            articulus::viz::Viewer::Update value;
        };

        // Path of the bundled viewer.html: next to this extension's package.
        std::string bundled_frontend()
        {
            const nb::object module = nb::module_::import_("articulus");
            const nb::object directory
                = nb::module_::import_("os.path").attr("dirname")(module.attr("__file__"));
            const nb::object path
                = nb::module_::import_("os.path").attr("join")(directory, "viewer.html");
            return nb::cast<std::string>(path);
        }
    } // namespace

    void bind_viz(nb::module_& m)
    {
        using Model = PyModel<double>;
        nb::class_<PyModelInstance>(m, "ModelInstance",
            "A named robot/model instance for a multi-model Viewer scene. The model is copied; "
            "pass its URDF path to load visual or collision geometry.")
            .def(
                "__init__",
                [](PyModelInstance* self, Model& model, const std::optional<std::string>& urdf,
                    bool collision, std::string name, const std::optional<In2<double>>& pose) {
                    new (self) PyModelInstance(model, urdf, collision, std::move(name), pose);
                },
                "model"_a, "urdf"_a = nb::none(), nb::kw_only(), "collision"_a = false,
                "name"_a = "model", "pose"_a = nb::none())
            .def_prop_ro("nq", [](const PyModelInstance& self) { return self.value.model.nq(); })
            .def_prop_ro("num_bodies",
                [](const PyModelInstance& self) { return self.value.model.num_bodies(); });

        nb::class_<PySceneObject>(m, "SceneObject",
            "One independent box, cylinder, cone, sphere or mesh in a Viewer scene. The pose is a "
            "4x4 row-major homogeneous matrix; update_object can move it later.")
            .def(
                "__init__",
                [](PySceneObject* self, std::string name, std::string kind,
                    const std::optional<In1<double>>& size, double radius, double length,
                    const std::optional<std::string>& mesh, const std::optional<In1<double>>& scale,
                    const std::optional<In2<double>>& pose,
                    const std::optional<In1<double>>& color) {
                    new (self) PySceneObject(std::move(name), std::move(kind), size, radius, length,
                        mesh, scale, pose, color);
                },
                "name"_a = "object", "kind"_a = "box", nb::kw_only(), "size"_a = nb::none(),
                "radius"_a = 0.0, "length"_a = 0.0, "mesh"_a = nb::none(), "scale"_a = nb::none(),
                "pose"_a = nb::none(), "color"_a = nb::none());

        nb::class_<PyViewerUpdate>(m, "Update",
            "A batch of scene changes staged with the chaining methods below and applied together "
            "by Viewer.apply(), which runs forward kinematics and publishes once instead of once "
            "per change. If a model has both a configuration and body poses staged, the body "
            "poses win.")
            .def(nb::init<>())
            .def(
                "model",
                [](PyViewerUpdate& self, std::size_t model,
                    const In1<double>& q) -> PyViewerUpdate& {
                    self.value.model(model, std::vector<double>(q.data(), q.data() + q.size()));
                    return self;
                },
                "model"_a, "q"_a, nb::rv_policy::reference_internal,
                "Stage a configuration update for one model.")
            .def(
                "model_poses",
                [](PyViewerUpdate& self, std::size_t model, const Poses& poses) -> PyViewerUpdate& {
                    self.value.model_poses(model, checked_poses(poses));
                    return self;
                },
                "model"_a, "poses"_a, nb::rv_policy::reference_internal,
                "Stage a world-frame body pose update for one model.")
            .def(
                "model_pose",
                [](PyViewerUpdate& self, std::size_t model,
                    const In2<double>& pose) -> PyViewerUpdate& {
                    self.value.model_pose(model, checked_pose_required(pose, "pose"));
                    return self;
                },
                "model"_a, "pose"_a, nb::rv_policy::reference_internal,
                "Stage a world pose update for one whole model instance.")
            .def(
                "object_pose",
                [](PyViewerUpdate& self, std::size_t object,
                    const In2<double>& pose) -> PyViewerUpdate& {
                    self.value.object_pose(object, checked_pose_required(pose, "pose"));
                    return self;
                },
                "object"_a, "pose"_a, nb::rv_policy::reference_internal,
                "Stage a world pose update for one independent scene object.");

        nb::class_<PyViewer>(m, "Viewer",
            "A live 3D view in the browser. It supports one model with the simple constructor or "
            "multiple ModelInstance objects plus independent SceneObjects. Updates are dropped for "
            "slow tabs, never queued, and perform no network work when no browser is connected. "
            "Pose and primitive inputs are validated before they reach the viewer server.")
            .def(
                "__init__",
                [](PyViewer* self, Model& model, const std::optional<std::string>& urdf,
                    bool collision, int port, bool open_browser) {
                    std::vector<articulus::viz::BodyVisuals> visuals;
                    if (urdf) {
                        visuals = collision
                            ? articulus::viz::load_urdf_collision_geometry(*urdf, model.model)
                            : articulus::viz::load_urdf_visual_geometry(*urdf, model.model);
                    }
                    articulus::viz::ViewerOptions options;
                    options.port = port;
                    options.open_browser = open_browser;
                    options.frontend_path = bundled_frontend();
                    new (self) PyViewer(model.model, std::move(visuals), options);
                },
                "model"_a, "urdf"_a = nb::none(), nb::kw_only(), "collision"_a = false,
                "port"_a = 8765, "open_browser"_a = false,
                "The viewer keeps its own copy of the model. port=0 picks a free port; "
                "collision=True shows "
                "the collision geometry instead of the visual meshes.")
            .def(
                "__init__",
                [](PyViewer* self, const nb::sequence& instances, const nb::object& objects,
                    int port, bool open_browser) {
                    articulus::viz::ViewerScene scene;
                    for (nb::handle item : instances) {
                        auto* instance = nb::cast<PyModelInstance*>(item);
                        require(instance != nullptr,
                            "models must contain only viz.ModelInstance objects");
                        scene.models.push_back(instance->value);
                    }
                    if (!objects.is_none()) {
                        const nb::sequence object_sequence = nb::cast<nb::sequence>(objects);
                        for (nb::handle item : object_sequence) {
                            auto* object = nb::cast<PySceneObject*>(item);
                            require(object != nullptr,
                                "objects must contain only viz.SceneObject objects");
                            scene.objects.push_back(object->value);
                        }
                    }
                    articulus::viz::ViewerOptions options;
                    options.port = port;
                    options.open_browser = open_browser;
                    options.frontend_path = bundled_frontend();
                    new (self) PyViewer(std::move(scene), options);
                },
                "models"_a, "objects"_a = nb::none(), nb::kw_only(), "port"_a = 8765,
                "open_browser"_a = false,
                "Build a scene from viz.ModelInstance and viz.SceneObject values.")
            .def(
                "update",
                [](PyViewer& self, const In1<double>& q) {
                    self.viewer.update(self.configuration(0, q));
                },
                "q"_a, "Show the configuration q (nq entries).")
            .def(
                "update_poses",
                [](PyViewer& self, const Poses& poses) {
                    self.viewer.update_poses(checked_poses(poses));
                },
                "poses"_a,
                "Show world poses (num_bodies, 4, 4), e.g. from forward_kinematics. "
                "Inputs are normalized to C-contiguous form; malformed shapes or non-finite values "
                "raise ValueError.")
            .def(
                "update_model",
                [](PyViewer& self, std::size_t model, const In1<double>& q) {
                    self.viewer.update_model(model, self.configuration(model, q));
                },
                "model"_a, "q"_a, "Update one model instance from q.")
            .def(
                "update_model_poses",
                [](PyViewer& self, std::size_t model, const Poses& poses) {
                    self.viewer.update_model_poses(model, checked_poses(poses));
                },
                "model"_a, "poses"_a,
                "Update one model instance from finite (num_bodies, 4, 4) poses. Inputs are "
                "normalized to C-contiguous form; malformed shapes or values raise ValueError.")
            .def(
                "update_model_pose",
                [](PyViewer& self, std::size_t model, const In2<double>& pose) {
                    self.viewer.update_model_pose(model, checked_pose(pose));
                },
                "model"_a, "pose"_a, "Update one model instance's world pose.")
            .def(
                "update_object",
                [](PyViewer& self, std::size_t object, const In2<double>& pose) {
                    self.viewer.update_object_pose(object, checked_pose(pose));
                },
                "object"_a, "pose"_a, "Update an independent object's 4x4 pose.")
            .def(
                "apply",
                [](PyViewer& self, const PyViewerUpdate& update) {
                    self.viewer.apply(update.value);
                },
                "update"_a,
                "Apply every change staged on a viz.Update and publish one resulting frame.")
            .def_prop_ro(
                "model_count", [](const PyViewer& self) { return self.viewer.model_count(); })
            .def_prop_ro(
                "object_count", [](const PyViewer& self) { return self.viewer.object_count(); })
            .def_prop_ro("port", [](PyViewer& self) { return self.viewer.port(); })
            .def_prop_ro("url", [](PyViewer& self) { return self.viewer.url(); })
            .def_prop_ro(
                "loaded_clients", [](PyViewer& self) { return self.viewer.loaded_clients(); },
                "Currently connected tabs that have finished loading the meshes (the page shows a "
                "progress bar meanwhile).")
            .def(
                "wait_until_loaded",
                [](PyViewer& self, double timeout) {
                    nb::gil_scoped_release release;
                    return self.viewer.wait_until_loaded(timeout);
                },
                "timeout"_a = 60.0,
                "Block until every connected tab has loaded its meshes; False on timeout or when "
                "no tab is connected.")
            .def_prop_ro("connected_clients",
                [](PyViewer& self) { return self.viewer.connected_clients(); });
    }

} // namespace articulus_py

NB_MODULE(_viz, m)
{
    namespace nb = nanobind;
    nb::module_::import_("articulus._core"); // the Model type lives there
    m.doc() = "Articulus browser viewer (optional).";
    articulus_py::bind_viz(m);
}
