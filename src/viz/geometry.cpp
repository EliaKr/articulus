#include <articulus/viz/geometry.hpp>

#include <tinyxml2.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>

namespace articulus::viz
{
    namespace
    {

        using tinyxml2::XMLElement;
        using MaterialMap = std::unordered_map<std::string, std::array<double, 4>>;

        // Small, deliberate duplicate of the numeric/origin helpers in
        // src/urdf.cpp: that file's helpers live in an anonymous namespace
        // and are not exported, and this parser's needs (geometry only, no
        // inertia/joint-limit validation) are different enough that sharing
        // code would couple two things that should stay independent (see
        // articulus/io/urdf.hpp: geometry is deliberately outside the core
        // model).

        // One number, read in the classic locale (a decimal point whatever the process locale is)
        // and with nothing after it: "1,5" and "2kg" are rejected, not read as 1 and 2.
        bool parse_double(const char* text, double& value)
        {
            std::istringstream stream(text);
            stream.imbue(std::locale::classic());
            std::string extra;
            return (stream >> value) && !(stream >> extra) && std::isfinite(value);
        }

        bool optional_attribute(const XMLElement* element, const char* name, double& value)
        {
            if (element == nullptr || element->Attribute(name) == nullptr) {
                return false;
            }
            if (!parse_double(element->Attribute(name), value)) {
                throw std::invalid_argument(std::string("Malformed URDF numeric attribute: <")
                    + element->Name() + " " + name + "=\"" + element->Attribute(name) + "\">");
            }
            return true;
        }

        Vec3<double> vector_attribute(
            const XMLElement* element, const char* name, Vec3<double> fallback)
        {
            if (element == nullptr) {
                return fallback;
            }
            const char* text = element->Attribute(name);
            if (text == nullptr) {
                return fallback;
            }
            std::istringstream stream(text);
            stream.imbue(std::locale::classic());
            Vec3<double> result;
            std::string extra;
            if (!(stream >> result.x >> result.y >> result.z) || (stream >> extra)
                || !std::isfinite(result.x) || !std::isfinite(result.y)
                || !std::isfinite(result.z)) {
                throw std::invalid_argument(
                    std::string("Malformed URDF vector attribute: ") + name);
            }
            return result;
        }

        SE3<double> origin_pose(const XMLElement* element)
        {
            if (element == nullptr) {
                return SE3<double>::identity();
            }
            const Vec3<double> xyz = vector_attribute(element, "xyz", { });
            const Vec3<double> rpy = vector_attribute(element, "rpy", { });
            const Mat3<double> rotation = Mat3<double>::rotation_z(rpy.z)
                * Mat3<double>::rotation_y(rpy.y) * Mat3<double>::rotation_x(rpy.x);
            return { SO3<double>(rotation), xyz };
        }

        std::string directory_of(const std::string& path)
        {
            const std::size_t slash = path.find_last_of("/\\");
            return slash == std::string::npos ? std::string(".") : path.substr(0, slash);
        }

        // package:// and model:// URIs stay as they are (resolved later); a file:// URI is
        // converted to its path; an absolute path is used as-is; a relative path is resolved
        // relative to the URDF directory.
        std::string resolve_mesh_path(const std::string& urdf_directory, std::string filename)
        {
            if (filename.rfind("package://", 0) == 0 || filename.rfind("model://", 0) == 0) {
                return filename;
            }
            constexpr const char* file_scheme = "file://";
            if (filename.rfind(file_scheme, 0) == 0) {
                filename.erase(0, std::char_traits<char>::length(file_scheme));
            }
            if (!filename.empty() && filename.front() == '/') {
                return filename;
            }
            return urdf_directory + "/" + filename;
        }

        bool parse_color(const XMLElement* color_element, std::array<double, 4>& out)
        {
            if (color_element == nullptr) {
                return false;
            }
            const char* rgba = color_element->Attribute("rgba");
            if (rgba == nullptr) {
                return false;
            }
            std::istringstream stream(rgba);
            stream.imbue(std::locale::classic());
            // Exactly four finite components in [0, 1]; anything else is not a color.
            std::array<double, 4> value { 1.0, 1.0, 1.0, 1.0 };
            if (!(stream >> value[0] >> value[1] >> value[2] >> value[3])) {
                return false;
            }
            std::string rest;
            if (stream >> rest) {
                return false;
            }
            for (const double component : value) {
                if (!std::isfinite(component) || component < 0.0 || component > 1.0) {
                    return false;
                }
            }
            out = value;
            return true;
        }

        // <material> may declare its color inline, or only carry a `name`
        // that refers to a <material> declared once at the <robot> level
        // (URDF's "named material" indirection); this covers both forms.
        MaterialMap parse_top_level_materials(const XMLElement* robot)
        {
            MaterialMap materials;
            for (const XMLElement* material = robot->FirstChildElement("material");
                material != nullptr; material = material->NextSiblingElement("material")) {
                const char* name = material->Attribute("name");
                std::array<double, 4> color { };
                if (name != nullptr && *name != '\0'
                    && parse_color(material->FirstChildElement("color"), color)) {
                    materials[name] = color;
                }
            }
            return materials;
        }

        void apply_material(
            const XMLElement* element, const MaterialMap& materials, VisualShape& shape)
        {
            const XMLElement* material = element->FirstChildElement("material");
            if (material == nullptr) {
                return;
            }
            std::array<double, 4> color { };
            if (parse_color(material->FirstChildElement("color"), color)) {
                shape.has_color = true;
                shape.color = color;
                return;
            }
            const char* name = material->Attribute("name");
            if (name != nullptr) {
                const auto it = materials.find(name);
                if (it != materials.end()) {
                    shape.has_color = true;
                    shape.color = it->second;
                }
            }
        }

        // `element` is one <visual> or <collision> entry. `materials` is
        // only ever populated for <visual> (URDF has no <material> under
        // <collision>); passing it in unconditionally keeps this one
        // function shared instead of forking visual/collision parsing.
        bool parse_shape(const XMLElement* element, const std::string& urdf_directory,
            const MaterialMap& materials, VisualShape& shape)
        {
            const XMLElement* geometry = element->FirstChildElement("geometry");
            if (geometry == nullptr) {
                return false;
            }
            shape.origin = origin_pose(element->FirstChildElement("origin"));
            apply_material(element, materials, shape);

            if (const XMLElement* mesh = geometry->FirstChildElement("mesh")) {
                const char* filename = mesh->Attribute("filename");
                if (filename == nullptr || *filename == '\0') {
                    return false;
                }
                shape.kind = ShapeKind::Mesh;
                shape.mesh_path = resolve_mesh_path(urdf_directory, filename);
                shape.mesh_scale = vector_attribute(mesh, "scale", { 1.0, 1.0, 1.0 });
                if (shape.mesh_scale.x == 0.0 || shape.mesh_scale.y == 0.0
                    || shape.mesh_scale.z == 0.0) {
                    throw std::invalid_argument("URDF <mesh> scale components must be non-zero");
                }
                return true;
            }
            if (const XMLElement* box = geometry->FirstChildElement("box")) {
                shape.kind = ShapeKind::Box;
                shape.box_size = vector_attribute(box, "size", { 1.0, 1.0, 1.0 });
                if (shape.box_size.x <= 0.0 || shape.box_size.y <= 0.0 || shape.box_size.z <= 0.0) {
                    throw std::invalid_argument(
                        "URDF <box> size components must be finite and positive");
                }
                return true;
            }
            if (const XMLElement* cylinder = geometry->FirstChildElement("cylinder")) {
                double radius = 0.0;
                double length = 0.0;
                const bool has_radius = optional_attribute(cylinder, "radius", radius);
                const bool has_length = optional_attribute(cylinder, "length", length);
                if (!has_radius || !has_length || radius <= 0.0 || length <= 0.0) {
                    throw std::invalid_argument(
                        "URDF <cylinder> requires finite positive radius and length");
                }
                shape.kind = ShapeKind::Cylinder;
                shape.radius = radius;
                shape.length = length;
                return true;
            }
            if (const XMLElement* sphere = geometry->FirstChildElement("sphere")) {
                double radius = 0.0;
                if (!optional_attribute(sphere, "radius", radius) || radius <= 0.0) {
                    throw std::invalid_argument("URDF <sphere> requires a finite positive radius");
                }
                shape.kind = ShapeKind::Sphere;
                shape.radius = radius;
                return true;
            }
            return false;
        }

        struct FixedNeighbor
        {
            int link;
            // Transform from this neighbor's own frame into `link`'s frame.
            SE3<double> neighbor_to_current;
        };

        std::string read_urdf_file_bounded(const std::string& urdf_path)
        {
            constexpr std::uintmax_t max_file_bytes = std::uintmax_t(64) << 20;
            const std::filesystem::path path(urdf_path);
            std::error_code ec;
            if (!std::filesystem::is_regular_file(path, ec) || ec) {
                throw std::invalid_argument("Could not open URDF file: " + urdf_path);
            }
            const std::uintmax_t reported_size = std::filesystem::file_size(path, ec);
            if (!ec && reported_size > max_file_bytes) {
                throw std::invalid_argument(
                    "URDF file exceeds maximum supported size (64 MiB): " + urdf_path);
            }
            std::ifstream file(urdf_path, std::ios::binary);
            if (!file) {
                throw std::invalid_argument("Could not open URDF file: " + urdf_path);
            }
            std::string xml;
            if (!ec && reported_size > 0) {
                xml.reserve(static_cast<std::size_t>(reported_size));
            }
            char chunk[65536];
            while (file.read(chunk, sizeof(chunk)) || file.gcount() > 0) {
                const std::size_t got = static_cast<std::size_t>(file.gcount());
                if (xml.size() + got > max_file_bytes) {
                    throw std::invalid_argument(
                        "URDF file exceeds maximum supported size (64 MiB): " + urdf_path);
                }
                xml.append(chunk, got);
            }
            if (file.bad()) {
                throw std::invalid_argument("Error reading URDF file: " + urdf_path);
            }
            return xml;
        }

        std::vector<BodyVisuals> load_shapes(
            const std::string& urdf_path, const Model<double>& model, const char* element_name)
        {
            const std::string xml = read_urdf_file_bounded(urdf_path);

            tinyxml2::XMLDocument document;
            if (document.Parse(xml.data(), xml.size()) != tinyxml2::XML_SUCCESS) {
                throw std::invalid_argument(
                    std::string("Could not parse URDF XML: ") + document.ErrorStr());
            }
            const XMLElement* robot = document.FirstChildElement("robot");
            if (robot == nullptr) {
                throw std::invalid_argument("URDF is missing its robot element");
            }
            const std::string urdf_directory = directory_of(urdf_path);
            const MaterialMap materials = parse_top_level_materials(robot);

            std::vector<std::string> link_names;
            std::unordered_map<std::string, int> link_index;
            std::vector<std::vector<VisualShape>> link_shapes;
            for (const XMLElement* link = robot->FirstChildElement("link"); link != nullptr;
                link = link->NextSiblingElement("link")) {
                const char* name = link->Attribute("name");
                if (name == nullptr || *name == '\0') {
                    continue;
                }
                link_index.emplace(name, static_cast<int>(link_names.size()));
                link_names.emplace_back(name);
                std::vector<VisualShape> shapes;
                for (const XMLElement* element = link->FirstChildElement(element_name);
                    element != nullptr; element = element->NextSiblingElement(element_name)) {
                    VisualShape shape;
                    if (parse_shape(element, urdf_directory, materials, shape)) {
                        shapes.push_back(std::move(shape));
                    }
                }
                link_shapes.push_back(std::move(shapes));
            }

            // A link maps directly onto a body when it was not absorbed by a
            // fixed-joint merge; that is exactly the set of links for which
            // model.body_index() succeeds.
            std::vector<int> direct_body(link_names.size(), -1);
            for (std::size_t i = 0; i < link_names.size(); ++i) {
                try {
                    direct_body[i] = model.body_index(link_names[i]);
                } catch (const std::out_of_range&) {
                    direct_body[i] = -1;
                }
            }

            // Fixed-joint adjacency, mirroring articulus::urdf::parse's own
            // component discovery, so a merged link's geometry lands in the
            // same body with the same accumulated transform that the real
            // loader used for its frames.
            std::vector<std::vector<FixedNeighbor>> fixed_neighbors(link_names.size());
            for (const XMLElement* joint = robot->FirstChildElement("joint"); joint != nullptr;
                joint = joint->NextSiblingElement("joint")) {
                const char* type = joint->Attribute("type");
                if (type == nullptr || std::string_view(type) != "fixed") {
                    continue;
                }
                const XMLElement* parent = joint->FirstChildElement("parent");
                const XMLElement* child = joint->FirstChildElement("child");
                if (parent == nullptr || child == nullptr) {
                    continue;
                }
                const char* parent_name = parent->Attribute("link");
                const char* child_name = child->Attribute("link");
                if (parent_name == nullptr || child_name == nullptr) {
                    continue;
                }
                const auto parent_it = link_index.find(parent_name);
                const auto child_it = link_index.find(child_name);
                if (parent_it == link_index.end() || child_it == link_index.end()) {
                    continue;
                }
                const SE3<double> origin = origin_pose(joint->FirstChildElement("origin"));
                fixed_neighbors[parent_it->second].push_back({ child_it->second, origin });
                fixed_neighbors[child_it->second].push_back(
                    { parent_it->second, origin.inverse() });
            }

            // Traverse outward (DFS) from every directly-resolved (anchor) link through
            // fixed joints only, accumulating each reached link's transform
            // into its anchor's body frame.
            std::vector<int> resolved_body(link_names.size(), -1);
            std::vector<SE3<double>> link_to_body(link_names.size(), SE3<double>::identity());
            std::vector<bool> visited(link_names.size(), false);
            for (std::size_t anchor = 0; anchor < link_names.size(); ++anchor) {
                if (direct_body[anchor] < 0 || visited[anchor]) {
                    continue;
                }
                std::vector<int> pending { static_cast<int>(anchor) };
                visited[anchor] = true;
                resolved_body[anchor] = direct_body[anchor];
                link_to_body[anchor] = SE3<double>::identity();
                while (!pending.empty()) {
                    const int link = pending.back();
                    pending.pop_back();
                    for (const FixedNeighbor& neighbor : fixed_neighbors[link]) {
                        if (visited[neighbor.link]) {
                            continue;
                        }
                        visited[neighbor.link] = true;
                        resolved_body[neighbor.link] = resolved_body[link];
                        link_to_body[neighbor.link]
                            = link_to_body[link] * neighbor.neighbor_to_current;
                        pending.push_back(neighbor.link);
                    }
                }
            }

            std::unordered_map<int, std::size_t> visuals_index_of_body;
            std::vector<BodyVisuals> result;
            for (std::size_t link = 0; link < link_names.size(); ++link) {
                if (resolved_body[link] < 0 || link_shapes[link].empty()) {
                    continue;
                }
                const auto [it, inserted]
                    = visuals_index_of_body.emplace(resolved_body[link], result.size());
                if (inserted) {
                    result.push_back({ resolved_body[link], link_names[link], { } });
                }
                BodyVisuals& visuals = result[it->second];
                for (VisualShape shape : link_shapes[link]) {
                    shape.origin = link_to_body[link] * shape.origin;
                    visuals.shapes.push_back(std::move(shape));
                }
            }
            return result;
        }

    } // namespace

    std::vector<BodyVisuals> load_urdf_visual_geometry(
        const std::string& urdf_path, const Model<double>& model)
    {
        return load_shapes(urdf_path, model, "visual");
    }

    std::vector<BodyVisuals> load_urdf_collision_geometry(
        const std::string& urdf_path, const Model<double>& model)
    {
        return load_shapes(urdf_path, model, "collision");
    }

} // namespace articulus::viz
