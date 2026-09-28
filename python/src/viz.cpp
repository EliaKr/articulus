#include "model.hpp"

#include <articulus/viz/geometry.hpp>
#include <articulus/viz/viewer.hpp>

#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

namespace articulus_py
{
    namespace
    {
        struct PyViewer
        {
            articulus::viz::Viewer viewer;
            std::size_t nq;
            std::size_t bodies;
            PyViewer(const articulus::Model<double>& model,
                std::vector<articulus::viz::BodyVisuals> visuals,
                articulus::viz::ViewerOptions options) :
                viewer(model, std::move(visuals), options),
                nq(static_cast<std::size_t>(model.nq())),
                bodies(static_cast<std::size_t>(model.num_bodies()))
            { }
        };

        using Poses = nb::ndarray<const double, nb::ndim<3>, nb::device::cpu, nb::c_contig>;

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
        nb::class_<PyViewer>(m, "Viewer",
            "A live 3D view in the browser. It serves a page (open .url) and pushes the body poses "
            "of the "
            "model on every update; updates are dropped for slow tabs, never queued, and cost "
            "nothing when "
            "no browser is connected. Pass the URDF file the model was loaded from to see its "
            "meshes; "
            "without it (or when a mesh is missing) bodies are drawn as axis triads.")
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
                "update",
                [](PyViewer& self, const In1<double>& q) { self.viewer.update(q.data()); }, "q"_a,
                "Show the configuration q (nq entries).")
            .def(
                "update_poses",
                [](PyViewer& self, const Poses& poses) {
                    require(poses.shape(1) == 4 && poses.shape(2) == 4,
                        "poses must have shape (n, 4, 4)");
                    std::vector<articulus::SE3<double>> values(poses.shape(0));
                    for (std::size_t i = 0; i < values.size(); ++i) {
                        const double* p = poses.data() + 16 * i;
                        values[i] = { articulus::SO3<double>(articulus::Mat3<double> {
                                          p[0], p[1], p[2], p[4], p[5], p[6], p[8], p[9], p[10] }),
                            { p[3], p[7], p[11] } };
                    }
                    self.viewer.update_poses(values);
                },
                "poses"_a, "Show world poses (num_bodies, 4, 4), e.g. from forward_kinematics.")
            .def_prop_ro("port", [](PyViewer& self) { return self.viewer.port(); })
            .def_prop_ro("url", [](PyViewer& self) { return self.viewer.url(); })
            .def_prop_ro(
                "loaded_clients", [](PyViewer& self) { return self.viewer.loaded_clients(); },
                "Tabs that have finished loading the meshes (the page shows a progress bar "
                "meanwhile).")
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
