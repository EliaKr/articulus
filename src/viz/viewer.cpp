#include <articulus/viz/viewer.hpp>

#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/workspace.hpp>

#include "frontend_assets.hpp"
#include "net/ws_server.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>

#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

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
                        std::snprintf(buffer, sizeof(buffer), "\\u%04x",
                            static_cast<unsigned int>(static_cast<unsigned char>(c)));
                        out += buffer;
                    } else {
                        out.push_back(c);
                    }
                }
            }
            out.push_back('"');
        }

        // Locale-independent (always a '.' decimal point), 9 significant digits.
        void json_append_number(std::string& out, double value)
        {
            char buffer[64];
            const std::to_chars_result result = std::to_chars(
                buffer, buffer + sizeof(buffer), value, std::chars_format::general, 9);
            out.append(buffer, result.ptr);
        }

        bool finite(const Vec3<double>& value)
        {
            return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
        }

        bool finite(const SE3<double>& pose)
        {
            const Quaternion<double> q = pose.rotation.quaternion();
            return finite(pose.translation) && std::isfinite(q.x) && std::isfinite(q.y)
                && std::isfinite(q.z) && std::isfinite(q.w);
        }

        void validate_pose(const SE3<double>& pose, const char* name)
        {
            if (!finite(pose)) {
                throw std::invalid_argument(
                    std::string("articulus::viz: ") + name + " contains non-finite values");
            }
        }

        void validate_shape(const VisualShape& shape)
        {
            validate_pose(shape.origin, "shape origin");
            switch (shape.kind) {
            case ShapeKind::Mesh:
                if (!finite(shape.mesh_scale) || shape.mesh_scale.x <= 0.0
                    || shape.mesh_scale.y <= 0.0 || shape.mesh_scale.z <= 0.0) {
                    throw std::invalid_argument(
                        "articulus::viz: mesh scale must contain finite positive values");
                }
                break;
            case ShapeKind::Box:
                if (!finite(shape.box_size) || shape.box_size.x <= 0.0 || shape.box_size.y <= 0.0
                    || shape.box_size.z <= 0.0) {
                    throw std::invalid_argument(
                        "articulus::viz: box dimensions must contain finite positive values");
                }
                break;
            case ShapeKind::Cylinder:
                if (!std::isfinite(shape.radius) || !std::isfinite(shape.length)
                    || shape.radius <= 0.0 || shape.length <= 0.0) {
                    throw std::invalid_argument(
                        "articulus::viz: cylinder radius and length must be finite and positive");
                }
                break;
            case ShapeKind::Cone:
                if (!std::isfinite(shape.radius) || !std::isfinite(shape.length)
                    || shape.radius <= 0.0 || shape.length <= 0.0) {
                    throw std::invalid_argument(
                        "articulus::viz: cone radius and length must be finite and positive");
                }
                break;
            case ShapeKind::Sphere:
                if (!std::isfinite(shape.radius) || shape.radius <= 0.0) {
                    throw std::invalid_argument(
                        "articulus::viz: sphere radius must be finite and positive");
                }
                break;
            default:
                throw std::invalid_argument("articulus::viz: unknown shape kind");
            }
            if (shape.has_color) {
                for (const double component : shape.color) {
                    if (!std::isfinite(component) || component < 0.0 || component > 1.0) {
                        throw std::invalid_argument(
                            "articulus::viz: shape color components must be finite and in [0, 1]");
                    }
                }
            }
        }

        void validate_scene(const ViewerScene& scene)
        {
            for (const ViewerModel& model : scene.models) {
                validate_pose(model.pose, "model pose");
                for (const BodyVisuals& body : model.visuals) {
                    for (const VisualShape& shape : body.shapes) {
                        validate_shape(shape);
                    }
                }
            }
            for (const ViewerObject& object : scene.objects) {
                validate_pose(object.pose, "object pose");
                for (const VisualShape& shape : object.shapes) {
                    validate_shape(shape);
                }
            }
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

        std::optional<std::string> read_file(
            const fs::path& path, std::uintmax_t max_bytes = std::uintmax_t(256) << 20)
        {
            std::error_code error;
            if (!fs::is_regular_file(path, error) || error) {
                return std::nullopt;
            }
            const std::uintmax_t reported_size = fs::file_size(path, error);
            if (!error && reported_size > max_bytes) {
                return std::nullopt;
            }
            std::ifstream file(path, std::ios::binary);
            if (!file) {
                return std::nullopt;
            }
            std::string contents;
            if (!error && reported_size > 0) {
                contents.reserve(static_cast<std::size_t>(reported_size));
            }
            char chunk[65536];
            while (file.read(chunk, sizeof(chunk)) || file.gcount() > 0) {
                const std::size_t got = static_cast<std::size_t>(file.gcount());
                if (contents.size() + got > max_bytes) {
                    return std::nullopt;
                }
                contents.append(chunk, got);
            }
            if (file.bad()) {
                return std::nullopt;
            }
            return contents;
        }

        // Serves the regular files under `root` at "/mesh/<relative path>" whose
        // type the frontend's loaders read (meshes, glTF buffers, textures).
        // Relative dependencies are allowed only inside one of the original
        // asset directories, while escaping `root` via ".." is rejected; this
        // keeps the embedded server from exposing unrelated filesystem content.
        struct MeshRoot
        {
            static constexpr std::uintmax_t max_file_bytes = std::uintmax_t(256) << 20;

            fs::path root;
            std::vector<fs::path> allowed_roots;

            static bool is_within(const fs::path& candidate, const fs::path& parent)
            {
                auto candidate_it = candidate.begin();
                auto parent_it = parent.begin();
                for (; parent_it != parent.end(); ++parent_it, ++candidate_it) {
                    if (candidate_it == candidate.end() || *candidate_it != *parent_it) {
                        return false;
                    }
                }
                return true;
            }

            bool resolve(
                const std::string& relative, std::string& body, std::string& content_type) const
            {
                const std::size_t query = relative.find_first_of("?#");
                const fs::path request_path = fs::path(relative.substr(0, query));
                if (request_path.empty() || request_path.is_absolute()) {
                    return false;
                }
                std::error_code error;
                const fs::path canonical_root = fs::weakly_canonical(root, error);
                if (error) {
                    return false;
                }
                const fs::path candidate = fs::weakly_canonical(root / request_path, error);
                if (error) {
                    return false;
                }
                if (!is_within(candidate, canonical_root)) {
                    return false; // escaped the mesh root
                }
                bool allowed = false;
                for (const fs::path& asset_root : allowed_roots) {
                    if (is_within(candidate, asset_root)) {
                        allowed = true;
                        break;
                    }
                }
                if (!allowed) {
                    return false;
                }
                std::string extension = candidate.extension().string();
                std::transform(extension.begin(), extension.end(), extension.begin(),
                    [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                const char* type = nullptr;
                if (extension == ".glb") {
                    type = "model/gltf-binary";
                } else if (extension == ".gltf") {
                    type = "model/gltf+json";
                } else if (extension == ".bin") {
                    type = "application/octet-stream";
                } else if (extension == ".stl") {
                    type = "model/stl";
                } else if (extension == ".dae") {
                    type = "model/vnd.collada+xml";
                } else if (extension == ".png") {
                    type = "image/png";
                } else if (extension == ".jpg" || extension == ".jpeg") {
                    type = "image/jpeg";
                } else if (extension == ".tga") {
                    type = "image/x-tga";
                } else {
                    return false;
                }
                if (!fs::is_regular_file(candidate, error) || error) {
                    return false;
                }
                const std::uintmax_t size = fs::file_size(candidate, error);
                if (error || size > max_file_bytes) {
                    return false;
                }
                const auto contents = read_file(candidate, max_file_bytes);
                if (!contents) {
                    return false;
                }
                body = *contents;
                content_type = type;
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
            case ShapeKind::Cone:
                return "cone";
            case ShapeKind::Sphere:
                return "sphere";
            }
            return "box";
        }

    } // namespace

    struct Viewer::Impl
    {
        struct ModelState
        {
            ViewerModel scene;
            std::unique_ptr<Workspace<double>> workspace;
            std::vector<SE3<double>> pose_buffer;

            explicit ModelState(ViewerModel value) :
                scene(std::move(value)),
                workspace(std::make_unique<Workspace<double>>(scene.model)),
                pose_buffer(
                    static_cast<std::size_t>(scene.model.num_bodies()), SE3<double>::identity())
            { }
        };

        std::vector<std::unique_ptr<ModelState>> models;
        std::vector<ViewerObject> objects;
        MeshRoot mesh_root;
        mutable std::mutex state_mutex;
        net::HttpWsServer server;

        Impl(ViewerScene scene, const ViewerOptions& options) :
            models(make_model_states(std::move(scene.models))),
            objects(std::move(scene.objects)),
            mesh_root(compute_mesh_root(models, objects)),
            server(options.port, build_scene_message(models, objects, mesh_root),
                build_frame_message(models, objects),
                build_file_resolver(mesh_root, options.frontend_path))
        { }

        static std::vector<std::unique_ptr<ModelState>> make_model_states(
            std::vector<ViewerModel> values)
        {
            std::vector<std::unique_ptr<ModelState>> result;
            result.reserve(values.size());
            for (ViewerModel& value : values) {
                result.push_back(std::make_unique<ModelState>(std::move(value)));
            }
            return result;
        }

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

        static MeshRoot compute_mesh_root(const std::vector<std::unique_ptr<ModelState>>& models,
            const std::vector<ViewerObject>& objects)
        {
            // Real robot description packages commonly split meshes across
            // several subdirectories (e.g. talos_description/meshes/{arm,
            // head,torso,...}); the root has to be their common ancestor; a
            // single mesh's own directory is only right by coincidence and
            // silently drops every mesh that lives elsewhere.
            std::optional<fs::path> root;
            std::vector<fs::path> asset_roots;
            const auto add_allowed_dir = [&](const fs::path& directory) {
                if (directory.empty()) {
                    return;
                }
                root = root ? common_ancestor(*root, directory) : directory;
                if (std::find(asset_roots.begin(), asset_roots.end(), directory)
                    == asset_roots.end()) {
                    asset_roots.push_back(directory);
                }
            };
            const auto visit = [&](const std::vector<VisualShape>& shapes) {
                for (const VisualShape& shape : shapes) {
                    if (shape.kind != ShapeKind::Mesh || shape.mesh_path.empty()) {
                        continue;
                    }
                    std::error_code error;
                    const fs::path canonical_mesh
                        = fs::weakly_canonical(fs::path(shape.mesh_path), error);
                    if (error) {
                        continue;
                    }
                    const fs::path directory = canonical_mesh.parent_path();
                    add_allowed_dir(directory);

                    // Collada (.dae) and glTF (.gltf) assets commonly reference textures in a
                    // sibling textures/ directory (e.g. "../textures/albedo.png" or ".tga").
                    std::string ext = canonical_mesh.extension().string();
                    std::transform(ext.begin(), ext.end(), ext.begin(),
                        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                    if ((ext == ".dae" || ext == ".gltf") && directory.has_parent_path()) {
                        const fs::path sibling_textures = directory.parent_path() / "textures";
                        std::error_code tex_error;
                        if (fs::is_directory(sibling_textures, tex_error) && !tex_error) {
                            const fs::path canonical_textures
                                = fs::weakly_canonical(sibling_textures, tex_error);
                            if (!tex_error) {
                                add_allowed_dir(canonical_textures);
                            }
                        }
                    }
                }
            };
            for (const auto& model : models) {
                for (const BodyVisuals& body : model->scene.visuals) {
                    visit(body.shapes);
                }
            }
            for (const ViewerObject& object : objects) {
                visit(object.shapes);
            }
            return { root.value_or(fs::current_path()), std::move(asset_roots) };
        }

        static net::StaticFileResolver build_file_resolver(
            MeshRoot mesh_root, const std::string& frontend_path)
        {
            std::optional<std::string> frontend;
            auto logo = std::make_shared<std::optional<std::string>>();
            if (frontend_path.empty()) {
                frontend = std::string(reinterpret_cast<const char*>(detail::viewer_html_data),
                    detail::viewer_html_size);
                *logo = std::string(reinterpret_cast<const char*>(detail::viewer_logo_data),
                    detail::viewer_logo_size);
            } else {
                const fs::path page(frontend_path);
                frontend = read_file(page);
                // The logo shown by the page sits next to it.
                *logo = read_file(page.parent_path() / "logo.png");
            }
            auto index_html = std::make_shared<std::string>(
                frontend.value_or(std::string("<html><body>"
                                              "articulus viewer: could not find viewer.html"
                                              "</body></html>")));
            auto root = std::make_shared<MeshRoot>(std::move(mesh_root));
            return [index_html, root, logo](
                       const std::string& path, std::string& body, std::string& content_type) {
                if (path == "/logo.png" && logo->has_value()) {
                    body = **logo;
                    content_type = "image/png";
                    return true;
                }
                if (path == "/" || path == "/index.html") {
                    body = *index_html;
                    content_type = "text/html; charset=utf-8";
                    return true;
                }
                // three.js always comes from the library, also for a page read from disk.
                for (std::size_t i = 0; i < detail::vendor_file_count; ++i) {
                    const detail::FrontendFile& file = detail::vendor_files[i];
                    if (path == file.path) {
                        body.assign(reinterpret_cast<const char*>(file.data), file.size);
                        content_type = "text/javascript; charset=utf-8";
                        return true;
                    }
                }
                constexpr const char* prefix = "/mesh/";
                if (path.rfind(prefix, 0) == 0) {
                    return root->resolve(
                        path.substr(std::string(prefix).size()), body, content_type);
                }
                return false;
            };
        }

        static std::string mesh_url(const fs::path& mesh_root, const std::string& mesh_path)
        {
            std::error_code error;
            const fs::path absolute = fs::weakly_canonical(fs::path(mesh_path), error);
            if (error) {
                return { };
            }
            const fs::path relative = fs::relative(absolute, mesh_root, error);
            if (error || relative.empty() || *relative.begin() == "..") {
                return { };
            }
            // Percent-encoded, as the server decodes the request path.
            std::string url = "/mesh/";
            for (const char c : relative.generic_string()) {
                const unsigned char byte = static_cast<unsigned char>(c);
                if (std::isalnum(byte) || c == '/' || c == '-' || c == '_' || c == '.'
                    || c == '~') {
                    url.push_back(c);
                } else {
                    constexpr const char* digits = "0123456789ABCDEF";
                    url.push_back('%');
                    url.push_back(digits[byte >> 4]);
                    url.push_back(digits[byte & 0xF]);
                }
            }
            std::error_code size_error;
            const auto size = fs::file_size(absolute, size_error);
            std::error_code stamp_error;
            const auto stamp = fs::last_write_time(absolute, stamp_error);
            if (!size_error && !stamp_error) {
                url += "?v=" + std::to_string(size) + "-"
                    + std::to_string(static_cast<long long>(stamp.time_since_epoch().count()));
            }
            return url;
        }

        static void append_shapes(
            std::string& out, const std::vector<VisualShape>& shapes, const fs::path& mesh_root)
        {
            out.push_back('[');
            bool first = true;
            for (const VisualShape& shape : shapes) {
                std::string url;
                if (shape.kind == ShapeKind::Mesh) {
                    url = mesh_url(mesh_root, shape.mesh_path);
                    std::error_code error;
                    if (url.empty() || !fs::is_regular_file(shape.mesh_path, error) || error) {
                        continue; // no file on disk: let the frontend show its placeholder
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
                } else if (shape.kind == ShapeKind::Cylinder || shape.kind == ShapeKind::Cone) {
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
            out.push_back(']');
        }

        static void append_body(
            std::string& out, int body, const BodyVisuals* visuals, const fs::path& mesh_root)
        {
            out += "{\"index\":";
            out += std::to_string(body);
            out += ",\"name\":";
            json_append_escaped(
                out, visuals != nullptr ? visuals->name : "body" + std::to_string(body));
            out += ",\"shapes\":";
            append_shapes(out, visuals != nullptr ? visuals->shapes : std::vector<VisualShape> { },
                mesh_root);
            out.push_back('}');
        }

        static std::string build_scene_message(
            const std::vector<std::unique_ptr<ModelState>>& models,
            const std::vector<ViewerObject>& objects, const MeshRoot& mesh_root)
        {
            std::string out = "{\"type\":\"scene\",\"models\":[";
            for (std::size_t model_index = 0; model_index < models.size(); ++model_index) {
                if (model_index > 0) {
                    out.push_back(',');
                }
                const ModelState& model = *models[model_index];
                std::unordered_map<int, const BodyVisuals*> by_body;
                for (const BodyVisuals& body : model.scene.visuals) {
                    by_body[body.body] = &body;
                }
                out += "{\"index\":";
                out += std::to_string(model_index);
                out += ",\"name\":";
                json_append_escaped(out,
                    model.scene.name.empty() ? "model" + std::to_string(model_index)
                                             : model.scene.name);
                out += ",\"pose\":";
                json_append_pose(out, model.scene.pose);
                out += ",\"bodies\":[";
                for (int body = 0; body < model.scene.model.num_bodies(); ++body) {
                    if (body > 0) {
                        out.push_back(',');
                    }
                    const auto it = by_body.find(body);
                    append_body(
                        out, body, it == by_body.end() ? nullptr : it->second, mesh_root.root);
                }
                out += "]}";
            }
            out += "],\"objects\":[";
            for (std::size_t object_index = 0; object_index < objects.size(); ++object_index) {
                if (object_index > 0) {
                    out.push_back(',');
                }
                const ViewerObject& object = objects[object_index];
                out += "{\"index\":";
                out += std::to_string(object_index);
                out += ",\"name\":";
                json_append_escaped(out,
                    object.name.empty() ? "object" + std::to_string(object_index) : object.name);
                out += ",\"pose\":";
                json_append_pose(out, object.pose);
                out += ",\"shapes\":";
                append_shapes(out, object.shapes, mesh_root.root);
                out.push_back('}');
            }
            out += "]}";
            return out;
        }

        static std::string build_frame_message(
            const std::vector<std::unique_ptr<ModelState>>& models,
            const std::vector<ViewerObject>& objects)
        {
            std::string out = "{\"type\":\"frame\",\"models\":[";
            for (std::size_t model_index = 0; model_index < models.size(); ++model_index) {
                if (model_index > 0) {
                    out.push_back(',');
                }
                out += "{\"index\":";
                out += std::to_string(model_index);
                out += ",\"pose\":";
                json_append_pose(out, models[model_index]->scene.pose);
                out += ",\"poses\":[";
                const auto& poses = models[model_index]->pose_buffer;
                for (std::size_t body = 0; body < poses.size(); ++body) {
                    if (body > 0) {
                        out.push_back(',');
                    }
                    json_append_pose(out, poses[body]);
                }
                out += "]}";
            }
            out += "],\"objects\":[";
            for (std::size_t object_index = 0; object_index < objects.size(); ++object_index) {
                if (object_index > 0) {
                    out.push_back(',');
                }
                out += "{\"index\":";
                out += std::to_string(object_index);
                out += ",\"pose\":";
                json_append_pose(out, objects[object_index].pose);
                out.push_back('}');
            }
            out += "]}";
            return out;
        }

        std::string frame_message() const { return build_frame_message(models, objects); }

        void publish_frame_locked()
        {
            for (const auto& model : models) {
                validate_pose(model->scene.pose, "model pose");
                for (const SE3<double>& pose : model->pose_buffer) {
                    validate_pose(pose, "body pose");
                }
            }
            for (const ViewerObject& object : objects) {
                validate_pose(object.pose, "object pose");
            }
            const std::string message = frame_message();
            server.set_frame_message(message);
            if (server.connected_clients() > 0) {
                server.broadcast(message);
            }
        }
    };

    Viewer::Viewer(
        const Model<double>& model, std::vector<BodyVisuals> visuals, ViewerOptions options) :
        Viewer(ViewerScene { { ViewerModel { "model", model, std::move(visuals) } }, { } }, options)
    { }

    Viewer::Viewer(ViewerScene scene, ViewerOptions options)
    {
        validate_scene(scene);
        impl_ = std::make_unique<Impl>(std::move(scene), options);
        if (options.open_browser) {
            std::string target_url = url();
#if defined(__APPLE__)
            char program[] = "open";
#else
            char program[] = "xdg-open";
#endif
            char* argv[] = { program, target_url.data(), nullptr };
            posix_spawn_file_actions_t actions;
            bool spawned = false;
            if (posix_spawn_file_actions_init(&actions) == 0) {
                posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
                posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);
                posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
                pid_t pid = 0;
                if (posix_spawnp(&pid, program, &actions, nullptr, argv, environ) == 0) {
                    spawned = true;
                    std::thread([pid] {
                        int status = 0;
                        while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
                        }
                    }).detach();
                }
                posix_spawn_file_actions_destroy(&actions);
            }
            if (!spawned) {
                std::cerr << "articulus::viz::Viewer: could not launch a browser automatically; "
                             "open "
                          << target_url << " manually.\n";
            }
        }
    }

    Viewer::~Viewer() = default;

    void Viewer::update(const double* q) { update_model(0, q); }

    void Viewer::update_poses(const std::vector<SE3<double>>& body_poses)
    {
        update_model_poses(0, body_poses);
    }

    void Viewer::update_model(std::size_t model, const double* q)
    {
        std::lock_guard<std::mutex> lock(impl_->state_mutex);
        if (model >= impl_->models.size()) {
            throw std::out_of_range("articulus::viz::Viewer: model index out of range");
        }
        auto& state = *impl_->models[model];
        if (q == nullptr && state.scene.model.nq() > 0) {
            throw std::invalid_argument(
                "articulus::viz::Viewer: configuration pointer must not be null");
        }
        std::vector<SE3<double>> next_poses(state.pose_buffer.size());
        forward_kinematics(state.scene.model, *state.workspace, q, next_poses.data());
        for (const SE3<double>& pose : next_poses) {
            validate_pose(pose, "body pose");
        }
        state.pose_buffer = std::move(next_poses);
        impl_->publish_frame_locked();
    }

    void Viewer::update_model_poses(std::size_t model, const std::vector<SE3<double>>& body_poses)
    {
        std::lock_guard<std::mutex> lock(impl_->state_mutex);
        if (model >= impl_->models.size()) {
            throw std::out_of_range("articulus::viz::Viewer: model index out of range");
        }
        auto& state = *impl_->models[model];
        if (body_poses.size() != state.pose_buffer.size()) {
            throw std::invalid_argument(
                "articulus::viz::Viewer: body pose count does not match the model");
        }
        for (const SE3<double>& pose : body_poses) {
            validate_pose(pose, "body pose");
        }
        state.pose_buffer = body_poses;
        impl_->publish_frame_locked();
    }

    void Viewer::update_model_pose(std::size_t model, const SE3<double>& pose)
    {
        std::lock_guard<std::mutex> lock(impl_->state_mutex);
        if (model >= impl_->models.size()) {
            throw std::out_of_range("articulus::viz::Viewer: model index out of range");
        }
        validate_pose(pose, "model pose");
        impl_->models[model]->scene.pose = pose;
        impl_->publish_frame_locked();
    }

    void Viewer::update_object_pose(std::size_t object, const SE3<double>& pose)
    {
        std::lock_guard<std::mutex> lock(impl_->state_mutex);
        if (object >= impl_->objects.size()) {
            throw std::out_of_range("articulus::viz::Viewer: object index out of range");
        }
        validate_pose(pose, "object pose");
        impl_->objects[object].pose = pose;
        impl_->publish_frame_locked();
    }

    Viewer::Update& Viewer::Update::model(std::size_t model, std::vector<double> q)
    {
        configurations_.push_back({ model, std::move(q) });
        return *this;
    }

    Viewer::Update& Viewer::Update::model_poses(
        std::size_t model, std::vector<SE3<double>> body_poses)
    {
        body_poses_.push_back({ model, std::move(body_poses) });
        return *this;
    }

    Viewer::Update& Viewer::Update::model_pose(std::size_t model, const SE3<double>& pose)
    {
        model_poses_.push_back({ model, pose });
        return *this;
    }

    Viewer::Update& Viewer::Update::object_pose(std::size_t object, const SE3<double>& pose)
    {
        object_poses_.push_back({ object, pose });
        return *this;
    }

    void Viewer::apply(const Update& update)
    {
        std::lock_guard<std::mutex> lock(impl_->state_mutex);
        // Validate every entry and compute kinematics into staging buffers before mutating state.
        std::vector<std::vector<SE3<double>>> staged_poses;
        staged_poses.reserve(update.configurations_.size());
        for (const Update::Configuration& entry : update.configurations_) {
            if (entry.model >= impl_->models.size()) {
                throw std::out_of_range("articulus::viz::Viewer: model index out of range");
            }
            auto& state = *impl_->models[entry.model];
            if (entry.q.size() != static_cast<std::size_t>(state.scene.model.nq())) {
                throw std::invalid_argument(
                    "articulus::viz::Viewer: configuration size does not match the model");
            }
            std::vector<SE3<double>> poses(state.pose_buffer.size());
            forward_kinematics(state.scene.model, *state.workspace, entry.q.data(), poses.data());
            for (const SE3<double>& pose : poses) {
                validate_pose(pose, "body pose");
            }
            staged_poses.push_back(std::move(poses));
        }
        for (const Update::BodyPoses& entry : update.body_poses_) {
            if (entry.model >= impl_->models.size()) {
                throw std::out_of_range("articulus::viz::Viewer: model index out of range");
            }
            const auto& state = *impl_->models[entry.model];
            if (entry.body_poses.size() != state.pose_buffer.size()) {
                throw std::invalid_argument(
                    "articulus::viz::Viewer: body pose count does not match the model");
            }
            for (const SE3<double>& pose : entry.body_poses) {
                validate_pose(pose, "body pose");
            }
        }
        for (const Update::IndexedPose& entry : update.model_poses_) {
            if (entry.index >= impl_->models.size()) {
                throw std::out_of_range("articulus::viz::Viewer: model index out of range");
            }
            validate_pose(entry.pose, "model pose");
        }
        for (const Update::IndexedPose& entry : update.object_poses_) {
            if (entry.index >= impl_->objects.size()) {
                throw std::out_of_range("articulus::viz::Viewer: object index out of range");
            }
            validate_pose(entry.pose, "object pose");
        }

        for (std::size_t i = 0; i < update.configurations_.size(); ++i) {
            impl_->models[update.configurations_[i].model]->pose_buffer
                = std::move(staged_poses[i]);
        }
        for (const Update::BodyPoses& entry : update.body_poses_) {
            impl_->models[entry.model]->pose_buffer = entry.body_poses;
        }
        for (const Update::IndexedPose& entry : update.model_poses_) {
            impl_->models[entry.index]->scene.pose = entry.pose;
        }
        for (const Update::IndexedPose& entry : update.object_poses_) {
            impl_->objects[entry.index].pose = entry.pose;
        }
        impl_->publish_frame_locked();
    }

    std::size_t Viewer::model_count() const
    {
        std::lock_guard<std::mutex> lock(impl_->state_mutex);
        return impl_->models.size();
    }

    std::size_t Viewer::object_count() const
    {
        std::lock_guard<std::mutex> lock(impl_->state_mutex);
        return impl_->objects.size();
    }

    int Viewer::loaded_clients() const { return impl_->server.loaded_clients(); }

    bool Viewer::wait_until_loaded(double timeout_seconds) const
    {
        if (!std::isfinite(timeout_seconds) || timeout_seconds < 0.0) {
            throw std::invalid_argument(
                "articulus::viz::Viewer: timeout_seconds must be finite and non-negative");
        }
        constexpr double max_timeout_seconds = 1e9;
        const double clamped_seconds = std::min(timeout_seconds, max_timeout_seconds);
        const auto deadline = std::chrono::steady_clock::now()
            + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                std::chrono::duration<double>(clamped_seconds));
        while (true) {
            const int connected = impl_->server.connected_clients();
            if (connected > 0 && impl_->server.loaded_clients() >= connected) {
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

    std::string Viewer::url() const { return "http://127.0.0.1:" + std::to_string(port()) + "/"; }

} // namespace articulus::viz
