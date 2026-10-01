#pragma once

#include <articulus/model/model.hpp>
#include <articulus/spatial/transform.hpp>
#include <articulus/viz/geometry.hpp>

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace articulus::viz
{

    // One named robot/model instance in a ViewerScene. The model is copied into
    // the viewer, so the source Model may be changed or destroyed afterwards.
    struct ViewerModel
    {
        std::string name { "model" };
        Model<double> model;
        std::vector<BodyVisuals> visuals;
        SE3<double> pose { SE3<double>::identity() };
    };

    // One independent object in a ViewerScene. Shapes are expressed in the
    // object's local frame and `pose` places that frame in world coordinates.
    struct ViewerObject
    {
        std::string name { "object" };
        SE3<double> pose { SE3<double>::identity() };
        std::vector<VisualShape> shapes;
    };

    struct ViewerScene
    {
        std::vector<ViewerModel> models;
        std::vector<ViewerObject> objects;
    };

    struct ViewerOptions
    {
        // 0 asks the OS for an ephemeral free port; Viewer::port() then
        // reports the port actually bound.
        int port { 8765 };

        // Best-effort: attempts to open the viewer URL in the system's
        // default browser (a platform-specific "open"/"xdg-open" call). A
        // failure to launch a browser is not an error; the URL still works
        // if opened manually.
        bool open_browser { false };

        // Path of the viewer.html page to serve. Empty uses the copy in the source tree that the
        // library was built from (packaged builds, such as the Python wheel, ship the page and pass
        // its path).
        std::string frontend_path;
    };

    // A live, browser-based 3D view of a Model's forward kinematics, served
    // over a small embedded HTTP/WebSocket server (see src/viz/net). Intended
    // as a development/debugging tool ("does this model look right"), not
    // part of the dependency-free core: it links TinyXML2 (for
    // load_urdf_visual_geometry) and uses POSIX sockets directly, and is only
    // built when ARTICULUS_BUILD_VIEWER is enabled.
    class Viewer
    {
    public:
        // `visuals` describes the static scene sent to every browser tab
        // that connects; bodies with no entry (or an empty shape list) in
        // `visuals` render as a small axis triad, so a model with no
        // geometry at all - or a mesh file that could not be found on disk -
        // still shows something rather than nothing.
        Viewer(const Model<double>& model, std::vector<BodyVisuals> visuals,
            ViewerOptions options = { });
        explicit Viewer(ViewerScene scene, ViewerOptions options = { });
        ~Viewer();

        Viewer(const Viewer&) = delete;
        Viewer& operator=(const Viewer&) = delete;

        // Runs forward kinematics for `q` (model.nq() entries) and pushes
        // the resulting body poses to every connected browser tab. A no-op,
        // including skipping the forward-kinematics call, when nobody is
        // connected. Non-blocking: a slow tab's previous frame is dropped
        // rather than queued, so this never throttles the caller's loop.
        void update(const double* q);

        // Pushes already-computed world-frame body poses (model.num_bodies()
        // entries, same order as Model's body indices) instead of running
        // forward kinematics again - e.g. to reuse an existing Workspace.
        void update_poses(const std::vector<SE3<double>>& body_poses);

        // Update one model in a multi-model scene. The next frame sent to the
        // browser contains the latest pose of every model and object.
        void update_model(std::size_t model, const double* q);
        void update_model_poses(
            std::size_t model, const std::vector<SE3<double>>& body_poses);
        void update_model_pose(std::size_t model, const SE3<double>& pose);

        // Move one independent scene object. Object geometry is static, but
        // its world pose may be updated at any time.
        void update_object_pose(std::size_t object, const SE3<double>& pose);

        std::size_t model_count() const;
        std::size_t object_count() const;

        // Number of browser tabs that have finished loading the scene's meshes (each tab reports
        // once per load), and a wait until every connected tab has. The page shows a progress bar
        // while it loads; waiting keeps a simulation from starting before the robot is visible.
        // Returns false on timeout or when no tab is connected by then.
        int loaded_clients() const;
        bool wait_until_loaded(double timeout_seconds) const;

        int port() const;
        int connected_clients() const;

        std::string url() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

} // namespace articulus::viz
