#include <articulus/viz/viewer.hpp>

#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/workspace.hpp>

#include "net/ws_server.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <thread>
#include <unordered_map>

namespace articulus::viz
{
    namespace
    {

        namespace fs = std::filesystem;

        void json_append_escaped(std::string& out, const std::string& text)
        {
            out.push_back('"');
            for (const char c : text) {
                switch (c) {
                case '"':
                    out += "\\\"";
                    break;
                case '\\':
                    out += "\\\\";
                    break;
                case '\n':
                    out += "\\n";
                    break;
                default:
                    if (static_cast<unsigned char>(c) < 0x20) {
                        char buffer[8];
                        std::snprintf(buffer, sizeof(buffer), "\\u%04x", c);
                        out += buffer;
                    } else {
                        out.push_back(c);
                    }
                }
            }
            out.push_back('"');
        }

        void json_append_number(std::string& out, double value)
        {
            char buffer[64];
            std::snprintf(buffer, sizeof(buffer), "%.9g", value);
            out += buffer;
        }

        void json_append_pose(std::string& out, const SE3<double>& pose)
        {
            const Quaternion<double> q = pose.rotation.quaternion();
            out.push_back('[');
            json_append_number(out, pose.translation.x);
            out.push_back(',');
            json_append_number(out, pose.translation.y);
            out.push_back(',');
            json_append_number(out, pose.translation.z);
            out.push_back(',');
            json_append_number(out, q.x);
            out.push_back(',');
            json_append_number(out, q.y);
            out.push_back(',');
            json_append_number(out, q.z);
            out.push_back(',');
            json_append_number(out, q.w);
            out.push_back(']');
        }

        std::optional<std::string> read_file(const fs::path& path)
        {
            std::ifstream file(path, std::ios::binary);
            if (!file) {
                return std::nullopt;
            }
            std::ostringstream buffer;
            buffer << file.rdbuf();
            return buffer.str();
        }

        // Serves anything under `root` at "/mesh/<relative path>", so a
        // mesh's own relative references (e.g. a Collada file's embedded
        // texture paths) resolve the same way a browser would resolve them
        // against the mesh's URL. Escaping `root` via ".." is rejected.
        struct MeshRoot
        {
            fs::path root;

            bool resolve(
                const std::string& relative, std::string& body, std::string& content_type) const
            {
                std::error_code error;
                const fs::path canonical_root = fs::weakly_canonical(root, error);
                if (error) {
                    return false;
                }
                const fs::path candidate = fs::weakly_canonical(root / relative, error);
                if (error) {
                    return false;
                }
                const std::string root_text = canonical_root.string();
                const std::string candidate_text = candidate.string();
                if (candidate_text.compare(0, root_text.size(), root_text) != 0) {
                    return false; // escaped the mesh root
                }
                const auto contents = read_file(candidate);
                if (!contents) {
                    return false;
                }
                body = *contents;
                const std::string extension = candidate.extension().string();
                if (extension == ".glb") {
                    content_type = "model/gltf-binary";
                } else if (extension == ".gltf") {
                    content_type = "model/gltf+json";
                } else if (extension == ".stl" || extension == ".STL") {
                    content_type = "model/stl";
                } else if (extension == ".dae") {
                    content_type = "model/vnd.collada+xml";
                } else if (extension == ".png") {
                    content_type = "image/png";
                } else if (extension == ".jpg" || extension == ".jpeg") {
                    content_type = "image/jpeg";
                } else {
                    content_type = "application/octet-stream";
                }
                return true;
            }
        };

        std::string shape_kind_name(ShapeKind kind)
        {
            switch (kind) {
            case ShapeKind::Mesh:
                return "mesh";
            case ShapeKind::Box:
                return "box";
            case ShapeKind::Cylinder:
                return "cylinder";
            case ShapeKind::Sphere:
                return "sphere";
            }
            return "box";
        }

    } // namespace

    struct Viewer::Impl
    {
        Model<double> model;
        Workspace<double> workspace;
        std::vector<SE3<double>> pose_buffer;
        fs::path mesh_root;
        // Tabs that finished loading their meshes report it with a GET of /ready.
        std::shared_ptr<std::atomic<int>> loaded { std::make_shared<std::atomic<int>>(0) };
        net::HttpWsServer server;

        Impl(const Model<double>& model_, std::vector<BodyVisuals> visuals,
            const ViewerOptions& options) :
            model(model_),
            workspace(model),
            pose_buffer(static_cast<std::size_t>(model.num_bodies())),
            mesh_root(compute_mesh_root(visuals)),
            server(options.port, build_scene_message(model, visuals, mesh_root),
                build_file_resolver(mesh_root, options.frontend_path, loaded))
        { }

        // Component-wise common prefix (not a raw string prefix, so
        // "/a/barn" and "/a/bar" correctly share only "/a", not "/a/bar").
        static fs::path common_ancestor(const fs::path& a, const fs::path& b)
        {
            fs::path result;
            auto ai = a.begin();
            auto bi = b.begin();
            for (; ai != a.end() && bi != b.end() && *ai == *bi; ++ai, ++bi) {
                result /= *ai;
            }
            return result;
        }

        static fs::path compute_mesh_root(const std::vector<BodyVisuals>& visuals)
        {
            // Real robot description packages commonly split meshes across
            // several subdirectories (e.g. talos_description/meshes/{arm,
            // head,torso,...}); the root has to be their common ancestor; a
            // single mesh's own directory is only right by coincidence and
            // silently drops every mesh that lives elsewhere.
            std::optional<fs::path> root;
            for (const BodyVisuals& body : visuals) {
                for (const VisualShape& shape : body.shapes) {
                    if (shape.kind != ShapeKind::Mesh || shape.mesh_path.empty()) {
                        continue;
                    }
                    std::error_code error;
                    const fs::path directory
                        = fs::weakly_canonical(fs::path(shape.mesh_path).parent_path(), error);
                    if (error) {
                        continue;
                    }
                    root = root ? common_ancestor(*root, directory) : directory;
                }
            }
            return root.value_or(fs::current_path());
        }

        static net::StaticFileResolver build_file_resolver(fs::path mesh_root,
            const std::string& frontend_path, std::shared_ptr<std::atomic<int>> loaded)
        {
            const fs::path page
                = frontend_path.empty() ? frontend_html_path() : fs::path(frontend_path);
            auto frontend = read_file(page);
            // The logo shown by the page sits next to it.
            auto logo = std::make_shared<std::optional<std::string>>(
                read_file(page.parent_path() / "logo.png"));
            auto index_html = std::make_shared<std::string>(
                frontend.value_or(std::string("<html><body>"
                                              "articulus viewer: could not find viewer.html"
                                              "</body></html>")));
            auto root = std::make_shared<MeshRoot>(MeshRoot { std::move(mesh_root) });
            return [index_html, root, loaded, logo](
                       const std::string& path, std::string& body, std::string& content_type) {
                if (path == "/logo.png" && logo->has_value()) {
                    body = **logo;
                    content_type = "image/png";
                    return true;
                }
                if (path == "/ready") {
                    ++*loaded;
                    body = "ok";
                    content_type = "text/plain";
                    return true;
                }
                if (path == "/" || path == "/index.html") {
                    body = *index_html;
                    content_type = "text/html; charset=utf-8";
                    return true;
                }
                constexpr const char* prefix = "/mesh/";
                if (path.rfind(prefix, 0) == 0) {
                    return root->resolve(
                        path.substr(std::string(prefix).size()), body, content_type);
                }
                return false;
            };
        }

        static fs::path frontend_html_path()
        {
#if defined(ARTICULUS_VIEWER_FRONTEND_DIR)
            return fs::path(ARTICULUS_VIEWER_FRONTEND_DIR) / "viewer.html";
#else
            return fs::path("src/viz/frontend/viewer.html");
#endif
        }

        static std::string mesh_url(const fs::path& mesh_root, const std::string& mesh_path)
        {
            std::error_code error;
            const fs::path relative = fs::relative(fs::path(mesh_path), mesh_root, error);
            if (error || relative.empty() || relative.native().substr(0, 2) == "..") {
                return { };
            }
            return "/mesh/" + relative.generic_string();
        }

        static std::string build_scene_message(const Model<double>& model,
            const std::vector<BodyVisuals>& visuals, const fs::path& mesh_root)
        {
            std::unordered_map<int, const BodyVisuals*> by_body;
            for (const BodyVisuals& body : visuals) {
                by_body[body.body] = &body;
            }

            std::string out = "{\"type\":\"scene\",\"bodies\":[";
            for (int body = 0; body < model.num_bodies(); ++body) {
                if (body > 0) {
                    out.push_back(',');
                }
                const auto it = by_body.find(body);
                out += "{\"index\":";
                out += std::to_string(body);
                out += ",\"name\":";
                json_append_escaped(
                    out, it != by_body.end() ? it->second->name : "body" + std::to_string(body));
                out += ",\"shapes\":[";
                if (it != by_body.end()) {
                    bool first = true;
                    for (const VisualShape& shape : it->second->shapes) {
                        std::string url;
                        if (shape.kind == ShapeKind::Mesh) {
                            url = mesh_url(mesh_root, shape.mesh_path);
                            if (url.empty() || !fs::exists(shape.mesh_path)) {
                                continue; // no file on disk: render as a placeholder instead
                            }
                        }
                        if (!first) {
                            out.push_back(',');
                        }
                        first = false;
                        out += "{\"kind\":\"";
                        out += shape_kind_name(shape.kind);
                        out += "\"";
                        if (shape.kind == ShapeKind::Mesh) {
                            out += ",\"url\":";
                            json_append_escaped(out, url);
                            out += ",\"scale\":[";
                            json_append_number(out, shape.mesh_scale.x);
                            out.push_back(',');
                            json_append_number(out, shape.mesh_scale.y);
                            out.push_back(',');
                            json_append_number(out, shape.mesh_scale.z);
                            out.push_back(']');
                        } else if (shape.kind == ShapeKind::Box) {
                            out += ",\"size\":[";
                            json_append_number(out, shape.box_size.x);
                            out.push_back(',');
                            json_append_number(out, shape.box_size.y);
                            out.push_back(',');
                            json_append_number(out, shape.box_size.z);
                            out.push_back(']');
                        } else if (shape.kind == ShapeKind::Cylinder) {
                            out += ",\"radius\":";
                            json_append_number(out, shape.radius);
                            out += ",\"length\":";
                            json_append_number(out, shape.length);
                        } else if (shape.kind == ShapeKind::Sphere) {
                            out += ",\"radius\":";
                            json_append_number(out, shape.radius);
                        }
                        if (shape.has_color) {
                            out += ",\"color\":[";
                            json_append_number(out, shape.color[0]);
                            out.push_back(',');
                            json_append_number(out, shape.color[1]);
                            out.push_back(',');
                            json_append_number(out, shape.color[2]);
                            out.push_back(',');
                            json_append_number(out, shape.color[3]);
                            out.push_back(']');
                        }
                        out += ",\"origin\":";
                        json_append_pose(out, shape.origin);
                        out.push_back('}');
                    }
                }
                out += "]}";
            }
            out += "]}";
            return out;
        }
    };

    Viewer::Viewer(
        const Model<double>& model, std::vector<BodyVisuals> visuals, ViewerOptions options) :
        impl_(std::make_unique<Impl>(model, std::move(visuals), options))
    {
        if (options.open_browser) {
            const std::string command =
#if defined(__APPLE__)
                "open "
#else
                "xdg-open "
#endif
                + url();
            if (std::system((command + " > /dev/null 2>&1").c_str()) != 0) {
                std::cerr << "articulus::viz::Viewer: could not launch a browser automatically; "
                             "open "
                          << url() << " manually.\n";
            }
        }
    }

    Viewer::~Viewer() = default;

    void Viewer::update(const double* q)
    {
        if (impl_->server.connected_clients() == 0) {
            return;
        }
        forward_kinematics(impl_->model, impl_->workspace, q, impl_->pose_buffer.data());
        update_poses(impl_->pose_buffer);
    }

    void Viewer::update_poses(const std::vector<SE3<double>>& body_poses)
    {
        if (impl_->server.connected_clients() == 0) {
            return;
        }
        std::string message = "{\"type\":\"frame\",\"poses\":[";
        for (std::size_t i = 0; i < body_poses.size(); ++i) {
            if (i > 0) {
                message.push_back(',');
            }
            json_append_pose(message, body_poses[i]);
        }
        message += "]}";
        impl_->server.broadcast(message);
    }

    int Viewer::loaded_clients() const { return impl_->loaded->load(); }

    bool Viewer::wait_until_loaded(double timeout_seconds) const
    {
        const auto deadline = std::chrono::steady_clock::now()
            + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                std::chrono::duration<double>(timeout_seconds));
        while (true) {
            const int connected = impl_->server.connected_clients();
            if (connected > 0 && impl_->loaded->load() >= connected) {
                return true;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    }

    int Viewer::port() const { return impl_->server.port(); }

    int Viewer::connected_clients() const { return impl_->server.connected_clients(); }

    std::string Viewer::url() const { return "http://localhost:" + std::to_string(port()) + "/"; }

} // namespace articulus::viz
