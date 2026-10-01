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

    /** One named robot/model instance in a ViewerScene.
     *
     * The model is copied into the viewer, so the source Model may be changed
     * or destroyed afterwards.
     */
    struct ViewerModel
    {
        std::string name { "model" };
        Model<double> model;
        std::vector<BodyVisuals> visuals;
        SE3<double> pose { SE3<double>::identity() };
    };

    /** One independent object in a ViewerScene.
     *
     * Shapes are expressed in the object's local frame and `pose` places that
     * frame in world coordinates.
     */
    struct ViewerObject
    {
        std::string name { "object" };
        SE3<double> pose { SE3<double>::identity() };
        std::vector<VisualShape> shapes;
    };

    /**
     * A collection of robot instances and independent scene objects.
     *
     * A scene may contain only objects; model update methods then have no
     * valid model index to update.
     */
    struct ViewerScene
    {
        std::vector<ViewerModel> models;
        std::vector<ViewerObject> objects;
    };

    /** Options controlling the embedded viewer server and browser launch. */
    struct ViewerOptions
    {
        /** 0 asks the OS for an ephemeral free port. */
        int port { 8765 };

        /** Best-effort launch of the viewer URL in the system browser. */
        bool open_browser { false };

        /**
         * Path of the `viewer.html` page to serve. Empty uses the copy in the
         * source tree that the library was built from.
         */
        std::string frontend_path;
    };

    /**
     * A live, browser-based 3D view of model forward kinematics.
     *
     * The viewer owns its copied scene and serves it over an embedded
     * HTTP/WebSocket server. It is intended as a development/debugging tool,
     * not as part of the dependency-free core. It is built only when
     * `ARTICULUS_BUILD_VIEWER` is enabled. Viewer operations synchronize with
     * one another; the object must remain alive while they are called.
     */
    class Viewer
    {
    public:
        /**
         * Construct a viewer for one model.
         *
         * `visuals` describes the static scene sent to every browser tab that
         * connects. Bodies with no entry (or an empty shape list) render as a
         * small axis triad.
         */
        Viewer(const Model<double>& model, std::vector<BodyVisuals> visuals,
            ViewerOptions options = { });

        /** Construct a viewer from multiple model instances and objects. */
        explicit Viewer(ViewerScene scene, ViewerOptions options = { });
        ~Viewer();

        Viewer(const Viewer&) = delete;
        Viewer& operator=(const Viewer&) = delete;

        /**
         * Run forward kinematics for `q` and publish the resulting body poses.
         *
         * `q` must contain the selected model's `nq()` entries. The latest
         * state is retained even when no browser is connected; a slow tab's
         * pending frame is replaced rather than queued.
         */
        void update(const double* q);

        /**
         * Publish already-computed world-frame body poses.
         *
         * `body_poses` must contain `model.num_bodies()` entries in Model body
         * order. This avoids running forward kinematics again.
         */
        void update_poses(const std::vector<SE3<double>>& body_poses);

        /** Update one model from its generalized configuration. */
        void update_model(std::size_t model, const double* q);

        /** Update one model from world-frame body poses. */
        void update_model_poses(
            std::size_t model, const std::vector<SE3<double>>& body_poses);

        /** Move one complete model instance in world coordinates. */
        void update_model_pose(std::size_t model, const SE3<double>& pose);

        /** Move one independent scene object in world coordinates. */
        void update_object_pose(std::size_t object, const SE3<double>& pose);

        /** Return the number of model instances in the scene. */
        std::size_t model_count() const;

        /** Return the number of independent objects in the scene. */
        std::size_t object_count() const;

        /**
         * Return the number of currently connected tabs that reported loading
         * their scene assets.
         */
        int loaded_clients() const;

        /**
         * Wait until every currently connected tab reports its scene loaded.
         * Returns false on timeout or when no tab is connected by then.
         */
        bool wait_until_loaded(double timeout_seconds) const;

        /** Return the TCP port served by this viewer. */
        int port() const;

        /** Return the number of currently connected browser tabs. */
        int connected_clients() const;

        /** Return the loopback URL served by this viewer. */
        std::string url() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

} // namespace articulus::viz
