#include <articulus/algorithm/joint_space_inertia.hpp>
#include <articulus/io/mjcf.hpp>

#include <tinyxml2.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <locale>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace articulus::mjcf
{
    namespace
    {

        constexpr double kPi = 3.141592653589793238462643383279502884;
        constexpr double kDegToRad = kPi / 180.0;

        struct CompilerConfig
        {
            bool angle_degree { true }; // MuJoCo default is degrees
            std::string eulerseq { "xyz" };
            bool autolimits { true };
            std::string inertiafromgeom { "auto" }; // "auto", "true", "false"
        };

        using AttrMap = std::unordered_map<std::string, std::string>;

        struct DefaultClass
        {
            std::unordered_map<std::string, AttrMap> by_tag;
        };

        struct GeomRecord
        {
            std::string name;
            std::string type { "sphere" };
            SE3<double> origin { SE3<double>::identity() };
            std::vector<double> size;
            std::optional<double> mass;
            double density { 1000.0 };
            bool has_fromto { false };
            std::array<double, 6> fromto { };
        };

        struct SiteRecord
        {
            std::string name;
            SE3<double> origin { SE3<double>::identity() };
        };

        struct JointRecord
        {
            std::string name;
            std::string type { "hinge" }; // hinge, slide, ball, free
            Vec3<double> pos { 0.0, 0.0, 0.0 };
            Vec3<double> axis { 0.0, 0.0, 1.0 };
            double ref { 0.0 };
            double armature { 0.0 };
            JointInfo<double> info;
            std::string mimic_source;
            double mimic_multiplier { 1.0 };
            double mimic_offset { 0.0 };
        };

        struct BodyRecord
        {
            std::string name;
            int parent { -1 };
            SE3<double> origin { SE3<double>::identity() };
            bool has_explicit_inertial { false };
            SE3<double> inertial_origin { SE3<double>::identity() };
            SpatialInertia<double> inertia { };
            std::vector<JointRecord> joints;
            std::vector<GeomRecord> geoms;
            std::vector<SiteRecord> sites;
            std::vector<int> children;
        };

        struct MimicEquality
        {
            std::string joint1;
            std::string joint2;
            double offset { 0.0 };
            double multiplier { 1.0 };
        };

        std::string to_lower(std::string s)
        {
            for (char& c : s) {
                c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            }
            return s;
        }

        std::vector<double> parse_doubles(const std::string& text, const char* context)
        {
            std::istringstream stream(text);
            stream.imbue(std::locale::classic());
            std::vector<double> values;
            double v = 0.0;
            while (stream >> v) {
                if (!std::isfinite(v)) {
                    throw std::invalid_argument(
                        std::string("Non-finite numeric value in MJCF attribute ") + context);
                }
                values.push_back(v);
            }
            if (!stream.eof()) {
                throw std::invalid_argument(std::string("Malformed numeric list in MJCF attribute ")
                    + context + ": " + text);
            }
            return values;
        }

        double parse_double(const std::string& text, const char* context)
        {
            const auto vals = parse_doubles(text, context);
            if (vals.size() != 1) {
                throw std::invalid_argument(
                    std::string("Expected 1 number in MJCF attribute ") + context + ": " + text);
            }
            return vals[0];
        }

        Vec3<double> parse_vec3(const std::string& text, const char* context)
        {
            const auto vals = parse_doubles(text, context);
            if (vals.size() != 3) {
                throw std::invalid_argument(
                    std::string("Expected 3 numbers in MJCF attribute ") + context + ": " + text);
            }
            return { vals[0], vals[1], vals[2] };
        }

        bool parse_bool(const std::string& text, const char* context)
        {
            const std::string low = to_lower(text);
            if (low == "true" || low == "1") {
                return true;
            }
            if (low == "false" || low == "0") {
                return false;
            }
            throw std::invalid_argument(
                std::string("Expected boolean in MJCF attribute ") + context + ": " + text);
        }

        double angle_to_rad(double value, const CompilerConfig& compiler)
        {
            return compiler.angle_degree ? value * kDegToRad : value;
        }

        std::optional<std::string> resolve_attr(const tinyxml2::XMLElement* elem,
            const char* tag_name, const char* attr_name,
            const std::unordered_map<std::string, DefaultClass>& defaults,
            const std::string& child_class)
        {
            if (const char* raw = elem->Attribute(attr_name)) {
                return std::string(raw);
            }
            std::string cls = child_class;
            if (const char* own_cls = elem->Attribute("class")) {
                cls = own_cls;
            }
            auto it = defaults.find(cls);
            if (it == defaults.end()) {
                it = defaults.find("");
            }
            if (it != defaults.end()) {
                const auto tag_it = it->second.by_tag.find(tag_name);
                if (tag_it != it->second.by_tag.end()) {
                    const auto attr_it = tag_it->second.find(attr_name);
                    if (attr_it != tag_it->second.end()) {
                        return attr_it->second;
                    }
                }
            }
            return std::nullopt;
        }

        SO3<double> axis_rotation(char axis_char, double angle_rad)
        {
            const char c = static_cast<char>(std::tolower(static_cast<unsigned char>(axis_char)));
            Vec3<double> axis { 0.0, 0.0, 0.0 };
            if (c == 'x') {
                axis = { 1.0, 0.0, 0.0 };
            } else if (c == 'y') {
                axis = { 0.0, 1.0, 0.0 };
            } else if (c == 'z') {
                axis = { 0.0, 0.0, 1.0 };
            } else {
                throw std::invalid_argument(
                    std::string("Invalid MJCF eulerseq axis character: ") + axis_char);
            }
            return SO3<double>::exp(axis * angle_rad);
        }

        SO3<double> rotation_from_euler(const Vec3<double>& angles, const CompilerConfig& compiler)
        {
            const std::string& seq = compiler.eulerseq;
            if (seq.size() != 3) {
                throw std::invalid_argument("MJCF eulerseq must have length 3: " + seq);
            }
            const bool upper0 = std::isupper(static_cast<unsigned char>(seq[0])) != 0;
            const bool upper1 = std::isupper(static_cast<unsigned char>(seq[1])) != 0;
            const bool upper2 = std::isupper(static_cast<unsigned char>(seq[2])) != 0;
            if (upper0 != upper1 || upper0 != upper2) {
                throw std::invalid_argument(
                    "MJCF eulerseq must not mix uppercase (extrinsic) and lowercase (intrinsic): "
                    + seq);
            }
            const bool extrinsic = upper0;
            const double a0 = angle_to_rad(angles.x, compiler);
            const double a1 = angle_to_rad(angles.y, compiler);
            const double a2 = angle_to_rad(angles.z, compiler);
            const SO3<double> r0 = axis_rotation(seq[0], a0);
            const SO3<double> r1 = axis_rotation(seq[1], a1);
            const SO3<double> r2 = axis_rotation(seq[2], a2);
            return extrinsic ? (r2 * r1 * r0) : (r0 * r1 * r2);
        }

        double vec_dot(const Vec3<double>& a, const Vec3<double>& b)
        {
            return a.x * b.x + a.y * b.y + a.z * b.z;
        }

        Vec3<double> vec_cross(const Vec3<double>& a, const Vec3<double>& b)
        {
            return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x };
        }

        double vec_norm(const Vec3<double>& v) { return std::sqrt(vec_dot(v, v)); }

        SO3<double> rotation_from_zaxis(const Vec3<double>& z_in)
        {
            const double n = vec_norm(z_in);
            if (!(n > 1e-12)) {
                throw std::invalid_argument("MJCF zaxis must be non-zero");
            }
            const Vec3<double> z = z_in * (1.0 / n);
            const Vec3<double> ez { 0.0, 0.0, 1.0 };
            const double d = vec_dot(ez, z);
            if (d > 1.0 - 1e-12) {
                return SO3<double>::identity();
            }
            if (d < -1.0 + 1e-12) {
                return SO3<double>::exp(Vec3<double> { kPi, 0.0, 0.0 });
            }
            const Vec3<double> axis = vec_cross(ez, z);
            const double axis_norm = vec_norm(axis);
            const double angle = std::atan2(axis_norm, d);
            return SO3<double>::exp(axis * (angle / axis_norm));
        }

        SO3<double> parse_orientation(const tinyxml2::XMLElement* elem, const char* tag_name,
            const std::unordered_map<std::string, DefaultClass>& defaults,
            const std::string& child_class, const CompilerConfig& compiler)
        {
            auto own_attr = [&](const char* name) -> std::optional<std::string> {
                if (const char* raw = elem->Attribute(name)) {
                    return std::string(raw);
                }
                return std::nullopt;
            };
            std::optional<std::string> quat_s = own_attr("quat");
            std::optional<std::string> aa_s = own_attr("axisangle");
            std::optional<std::string> euler_s = own_attr("euler");
            std::optional<std::string> xy_s = own_attr("xyaxes");
            std::optional<std::string> z_s = own_attr("zaxis");

            int count = (quat_s ? 1 : 0) + (aa_s ? 1 : 0) + (euler_s ? 1 : 0) + (xy_s ? 1 : 0)
                + (z_s ? 1 : 0);
            if (count == 0) {
                // Only fall back to <default> orientation attributes when the element itself does
                // not specify one (otherwise an element's quat would falsely conflict with a
                // default's euler).
                quat_s = resolve_attr(elem, tag_name, "quat", defaults, child_class);
                aa_s = resolve_attr(elem, tag_name, "axisangle", defaults, child_class);
                euler_s = resolve_attr(elem, tag_name, "euler", defaults, child_class);
                xy_s = resolve_attr(elem, tag_name, "xyaxes", defaults, child_class);
                z_s = resolve_attr(elem, tag_name, "zaxis", defaults, child_class);
                count = (quat_s ? 1 : 0) + (aa_s ? 1 : 0) + (euler_s ? 1 : 0) + (xy_s ? 1 : 0)
                    + (z_s ? 1 : 0);
            }
            if (count > 1) {
                throw std::invalid_argument(
                    std::string("Conflicting orientation attributes on MJCF <") + tag_name + ">");
            }
            if (quat_s) {
                const auto q = parse_doubles(*quat_s, "quat");
                if (q.size() != 4) {
                    throw std::invalid_argument("MJCF quat must have 4 values (w x y z)");
                }
                const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
                if (!(n > 1e-12)) {
                    throw std::invalid_argument("MJCF quat must have non-zero norm");
                }
                return SO3<double>(Quaternion<double> { q[0] / n, q[1] / n, q[2] / n, q[3] / n });
            }
            if (aa_s) {
                const auto v = parse_doubles(*aa_s, "axisangle");
                if (v.size() != 4) {
                    throw std::invalid_argument(
                        "MJCF axisangle must have 4 values (ax ay az angle)");
                }
                const Vec3<double> ax { v[0], v[1], v[2] };
                const double n = vec_norm(ax);
                if (!(n > 1e-12)) {
                    throw std::invalid_argument("MJCF axisangle axis must be non-zero");
                }
                return SO3<double>::exp(ax * (angle_to_rad(v[3], compiler) / n));
            }
            if (euler_s) {
                return rotation_from_euler(parse_vec3(*euler_s, "euler"), compiler);
            }
            if (xy_s) {
                const auto v = parse_doubles(*xy_s, "xyaxes");
                if (v.size() != 6) {
                    throw std::invalid_argument("MJCF xyaxes must have 6 values");
                }
                Vec3<double> x { v[0], v[1], v[2] };
                Vec3<double> y { v[3], v[4], v[5] };
                const double nx = vec_norm(x);
                if (!(nx > 1e-12)) {
                    throw std::invalid_argument("MJCF xyaxes x-axis must be non-zero");
                }
                x = x * (1.0 / nx);
                y = y - x * vec_dot(x, y);
                const double ny = vec_norm(y);
                if (!(ny > 1e-12)) {
                    throw std::invalid_argument("MJCF xyaxes x and y axes must be independent");
                }
                y = y * (1.0 / ny);
                const Vec3<double> z = vec_cross(x, y);
                Mat3<double> R { };
                R(0, 0) = x.x;
                R(1, 0) = x.y;
                R(2, 0) = x.z;
                R(0, 1) = y.x;
                R(1, 1) = y.y;
                R(2, 1) = y.z;
                R(0, 2) = z.x;
                R(1, 2) = z.y;
                R(2, 2) = z.z;
                return SO3<double>(R);
            }
            if (z_s) {
                return rotation_from_zaxis(parse_vec3(*z_s, "zaxis"));
            }
            return SO3<double>::identity();
        }

        SE3<double> parse_pose(const tinyxml2::XMLElement* elem, const char* tag_name,
            const std::unordered_map<std::string, DefaultClass>& defaults,
            const std::string& child_class, const CompilerConfig& compiler)
        {
            Vec3<double> pos { 0.0, 0.0, 0.0 };
            if (const auto pos_s = resolve_attr(elem, tag_name, "pos", defaults, child_class)) {
                pos = parse_vec3(*pos_s, "pos");
            }
            const SO3<double> rot
                = parse_orientation(elem, tag_name, defaults, child_class, compiler);
            return SE3<double>(rot, pos);
        }

        SpatialInertia<double> transform_inertia(
            const SpatialInertia<double>& inertia, const SE3<double>& child_to_parent)
        {
            const Mat3<double> R = child_to_parent.rotation.matrix();
            const Vec3<double> center = child_to_parent.act(inertia.center);
            const Mat3<double> inertia_com = R * inertia.inertia_com * R.transpose();
            return SpatialInertia<double>::from_com(inertia.mass, center, inertia_com);
        }

        SpatialInertia<double> combine_inertia(
            const SpatialInertia<double>& a, const SpatialInertia<double>& b)
        {
            const double mass = a.mass + b.mass;
            if (mass == 0.0) {
                return SpatialInertia<double>::from_com(
                    0.0, Vec3<double> { }, a.inertia_com + b.inertia_com);
            }
            const Vec3<double> center = (a.center * a.mass + b.center * b.mass) * (1.0 / mass);
            const Vec3<double> da = a.center - center;
            const Vec3<double> db = b.center - center;
            const auto shift = [](double m, const Vec3<double>& d) {
                const Mat3<double> s = Mat3<double>::skew(d);
                return (s * s) * (-m);
            };
            const Mat3<double> ic
                = a.inertia_com + shift(a.mass, da) + b.inertia_com + shift(b.mass, db);
            return SpatialInertia<double>::from_com(mass, center, ic);
        }

        SpatialInertia<double> geom_inertia(const GeomRecord& g)
        {
            if (g.type == "plane") {
                return { };
            }
            SE3<double> frame = g.origin;
            double half_len = 0.0;
            if (g.has_fromto) {
                const Vec3<double> p1 { g.fromto[0], g.fromto[1], g.fromto[2] };
                const Vec3<double> p2 { g.fromto[3], g.fromto[4], g.fromto[5] };
                const Vec3<double> diff = p2 - p1;
                const double len = vec_norm(diff);
                if (!(len > 1e-12)) {
                    throw std::invalid_argument("MJCF geom fromto endpoints must be distinct");
                }
                half_len = 0.5 * len;
                frame = SE3<double>(rotation_from_zaxis(diff), (p1 + p2) * 0.5);
            }

            double vol = 0.0;
            double m = 0.0;
            Mat3<double> Ic = Mat3<double>::zero();

            if (g.type == "sphere") {
                if (g.size.empty()) {
                    throw std::invalid_argument("MJCF sphere geom requires size");
                }
                const double r = g.size[0];
                vol = (4.0 / 3.0) * kPi * r * r * r;
                m = g.mass ? *g.mass : g.density * vol;
                const double i = 0.4 * m * r * r;
                Ic(0, 0) = i;
                Ic(1, 1) = i;
                Ic(2, 2) = i;
            } else if (g.type == "box") {
                double a = 0.0, b = 0.0, c = 0.0;
                if (g.has_fromto) {
                    if (g.size.empty()) {
                        throw std::invalid_argument("MJCF box geom with fromto requires size");
                    }
                    a = g.size[0];
                    b = g.size.size() >= 2 ? g.size[1] : g.size[0];
                    c = half_len;
                } else {
                    if (g.size.size() < 3) {
                        throw std::invalid_argument("MJCF box geom requires 3 half-extents");
                    }
                    a = g.size[0];
                    b = g.size[1];
                    c = g.size[2];
                }
                vol = 8.0 * a * b * c;
                m = g.mass ? *g.mass : g.density * vol;
                Ic(0, 0) = (m / 3.0) * (b * b + c * c);
                Ic(1, 1) = (m / 3.0) * (a * a + c * c);
                Ic(2, 2) = (m / 3.0) * (a * a + b * b);
            } else if (g.type == "cylinder") {
                if (g.size.empty()) {
                    throw std::invalid_argument("MJCF cylinder geom requires size");
                }
                const double r = g.size[0];
                const double h = g.has_fromto ? half_len : (g.size.size() >= 2 ? g.size[1] : 0.0);
                const double L = 2.0 * h;
                vol = kPi * r * r * L;
                m = g.mass ? *g.mass : g.density * vol;
                const double ixy = m * (0.25 * r * r + (L * L) / 12.0);
                const double iz = 0.5 * m * r * r;
                Ic(0, 0) = ixy;
                Ic(1, 1) = ixy;
                Ic(2, 2) = iz;
            } else if (g.type == "capsule") {
                if (g.size.empty()) {
                    throw std::invalid_argument("MJCF capsule geom requires size");
                }
                const double r = g.size[0];
                const double h = g.has_fromto ? half_len : (g.size.size() >= 2 ? g.size[1] : 0.0);
                const double L = 2.0 * h;
                const double v_cyl = kPi * r * r * L;
                const double v_sph = (4.0 / 3.0) * kPi * r * r * r;
                vol = v_cyl + v_sph;
                m = g.mass ? *g.mass : g.density * vol;
                const double m_cyl = (vol > 0.0) ? m * (v_cyl / vol) : 0.0;
                const double m_sph = m - m_cyl;
                const double iz = 0.5 * m_cyl * r * r + 0.4 * m_sph * r * r;
                const double ixy = m_cyl * (0.25 * r * r + (L * L) / 12.0)
                    + m_sph * (0.4 * r * r + h * h + 0.75 * h * r);
                Ic(0, 0) = ixy;
                Ic(1, 1) = ixy;
                Ic(2, 2) = iz;
            } else if (g.type == "ellipsoid") {
                double a = 0.0, b = 0.0, c = 0.0;
                if (g.has_fromto) {
                    if (g.size.empty()) {
                        throw std::invalid_argument(
                            "MJCF ellipsoid geom with fromto requires size");
                    }
                    a = g.size[0];
                    b = g.size.size() >= 2 ? g.size[1] : g.size[0];
                    c = half_len;
                } else {
                    if (g.size.size() < 3) {
                        throw std::invalid_argument("MJCF ellipsoid geom requires 3 semi-axes");
                    }
                    a = g.size[0];
                    b = g.size[1];
                    c = g.size[2];
                }
                vol = (4.0 / 3.0) * kPi * a * b * c;
                m = g.mass ? *g.mass : g.density * vol;
                Ic(0, 0) = 0.2 * m * (b * b + c * c);
                Ic(1, 1) = 0.2 * m * (a * a + c * c);
                Ic(2, 2) = 0.2 * m * (a * a + b * b);
            } else {
                // Meshes / hfields without explicit <inertial>: ignore unless mass is given.
                return { };
            }
            if (!(m > 0.0)) {
                return { };
            }
            return transform_inertia(
                SpatialInertia<double>::from_com(m, Vec3<double> { 0.0, 0.0, 0.0 }, Ic), frame);
        }

        std::string read_text_file(const std::filesystem::path& path)
        {
            constexpr std::uintmax_t max_file_bytes = std::uintmax_t(64) << 20;
            std::error_code error;
            if (!std::filesystem::is_regular_file(path, error) || error) {
                throw std::runtime_error(
                    "Could not open MJCF file (not a regular file): " + path.string());
            }
            const std::uintmax_t size = std::filesystem::file_size(path, error);
            if (error || size > max_file_bytes) {
                throw std::runtime_error("MJCF file exceeds size limit: " + path.string());
            }
            std::ifstream in(path, std::ios::binary);
            if (!in) {
                throw std::runtime_error("Could not open MJCF file: " + path.string());
            }
            std::string contents;
            contents.reserve(static_cast<std::size_t>(size));
            std::array<char, 65536> buffer { };
            while (in.read(buffer.data(), static_cast<std::streamsize>(buffer.size()))
                || in.gcount() > 0) {
                const auto got = static_cast<std::size_t>(in.gcount());
                if (contents.size() + got > max_file_bytes) {
                    throw std::runtime_error("MJCF file exceeds size limit: " + path.string());
                }
                contents.append(buffer.data(), got);
            }
            if (in.bad()) {
                throw std::runtime_error("Could not read MJCF file: " + path.string());
            }
            return contents;
        }

        bool is_path_within(
            const std::filesystem::path& candidate, const std::filesystem::path& root_dir)
        {
            auto root_it = root_dir.begin();
            auto cand_it = candidate.begin();
            for (; root_it != root_dir.end(); ++root_it, ++cand_it) {
                if (cand_it == candidate.end() || *cand_it != *root_it) {
                    return false;
                }
            }
            return true;
        }

        // The smallest eigenvalue of a symmetric 3x3 matrix (the trigonometric closed form).
        double smallest_eigenvalue(const Mat3<double>& m)
        {
            const double off = m(0, 1) * m(0, 1) + m(0, 2) * m(0, 2) + m(1, 2) * m(1, 2);
            const double mean = (m(0, 0) + m(1, 1) + m(2, 2)) / 3.0;
            if (off == 0.0) {
                return std::min({ m(0, 0), m(1, 1), m(2, 2) });
            }
            const double a = m(0, 0) - mean;
            const double b = m(1, 1) - mean;
            const double c = m(2, 2) - mean;
            const double p = std::sqrt((a * a + b * b + c * c + 2.0 * off) / 6.0);
            const double det = a * (b * c - m(1, 2) * m(1, 2))
                - m(0, 1) * (m(0, 1) * c - m(1, 2) * m(0, 2))
                + m(0, 2) * (m(0, 1) * m(1, 2) - b * m(0, 2));
            const double r = std::clamp(det / (2.0 * p * p * p), -1.0, 1.0);
            const double phi = std::acos(r) / 3.0;
            constexpr double two_thirds_pi = 2.0943951023931954923;
            return mean + 2.0 * p * std::cos(phi + two_thirds_pi);
        }

        void resolve_includes(tinyxml2::XMLDocument& doc, tinyxml2::XMLElement* parent,
            const std::optional<std::filesystem::path>& base_dir,
            const std::optional<std::filesystem::path>& root_dir,
            std::unordered_set<std::string>& active_files)
        {
            std::vector<tinyxml2::XMLElement*> children;
            for (tinyxml2::XMLElement* c = parent->FirstChildElement(); c != nullptr;
                c = c->NextSiblingElement()) {
                children.push_back(c);
            }
            for (tinyxml2::XMLElement* elem : children) {
                if (std::string_view(elem->Name()) == "include") {
                    if (!base_dir.has_value() || !root_dir.has_value()) {
                        throw std::invalid_argument(
                            "MJCF <include> is not allowed when parsing from a string; use "
                            "load_file()");
                    }
                    const char* file_attr = elem->Attribute("file");
                    if (file_attr == nullptr || *file_attr == '\0') {
                        throw std::invalid_argument("MJCF <include> requires a file attribute");
                    }
                    const std::filesystem::path rel_path(file_attr);
                    if (rel_path.is_absolute()) {
                        throw std::invalid_argument(
                            "MJCF <include> path must be relative: " + std::string(file_attr));
                    }
                    const std::filesystem::path inc_path = *base_dir / rel_path;
                    std::error_code ec;
                    const std::filesystem::path canon_inc
                        = std::filesystem::weakly_canonical(inc_path, ec);
                    if (ec || !is_path_within(canon_inc, *root_dir)) {
                        throw std::invalid_argument("MJCF <include> path escapes base directory: "
                            + std::string(file_attr));
                    }
                    const std::string key = canon_inc.string();
                    if (!active_files.insert(key).second) {
                        throw std::invalid_argument(
                            "Cyclic MJCF <include> detected: " + inc_path.string());
                    }
                    const std::string inc_xml = read_text_file(canon_inc);
                    tinyxml2::XMLDocument inc_doc;
                    if (inc_doc.Parse(inc_xml.data(), inc_xml.size()) != tinyxml2::XML_SUCCESS) {
                        throw std::invalid_argument(
                            "Failed to parse included MJCF file: " + inc_path.string());
                    }
                    tinyxml2::XMLElement* inc_root = inc_doc.FirstChildElement("mujoco");
                    if (inc_root == nullptr) {
                        inc_root = inc_doc.RootElement();
                    }
                    if (inc_root != nullptr) {
                        resolve_includes(
                            inc_doc, inc_root, canon_inc.parent_path(), root_dir, active_files);
                        tinyxml2::XMLNode* anchor = elem;
                        for (tinyxml2::XMLNode* n = inc_root->FirstChild(); n != nullptr;
                            n = n->NextSibling()) {
                            tinyxml2::XMLNode* cloned = n->DeepClone(&doc);
                            anchor = parent->InsertAfterChild(anchor, cloned);
                        }
                    }
                    active_files.erase(key);
                    parent->DeleteChild(elem);
                } else {
                    resolve_includes(doc, elem, base_dir, root_dir, active_files);
                }
            }
        }

        void parse_defaults(const tinyxml2::XMLElement* default_elem, const DefaultClass& inherited,
            std::unordered_map<std::string, DefaultClass>& out)
        {
            DefaultClass cur = inherited;
            std::string cls;
            if (const char* name = default_elem->Attribute("class")) {
                cls = name;
            }
            // Merge into any previously defined <default class="..."> block of the same name.
            if (const auto existing = out.find(cls); existing != out.end()) {
                for (const auto& [tag, existing_attrs] : existing->second.by_tag) {
                    AttrMap& merged = cur.by_tag[tag];
                    for (const auto& [k, v] : existing_attrs) {
                        merged[k] = v;
                    }
                }
            }
            for (const tinyxml2::XMLElement* c = default_elem->FirstChildElement(); c != nullptr;
                c = c->NextSiblingElement()) {
                const std::string tag = c->Name();
                if (tag == "default") {
                    continue;
                }
                AttrMap& attrs = cur.by_tag[tag];
                for (const tinyxml2::XMLAttribute* a = c->FirstAttribute(); a != nullptr;
                    a = a->Next()) {
                    attrs[a->Name()] = a->Value();
                }
            }
            out[cls] = cur;
            for (const tinyxml2::XMLElement* sub = default_elem->FirstChildElement("default");
                sub != nullptr; sub = sub->NextSiblingElement("default")) {
                parse_defaults(sub, cur, out);
            }
        }

        std::string unique_name(const std::string& base, std::unordered_set<std::string>& used)
        {
            if (used.insert(base).second) {
                return base;
            }
            for (int i = 1;; ++i) {
                std::string candidate = base + "#" + std::to_string(i);
                if (used.insert(candidate).second) {
                    return candidate;
                }
            }
        }

        void parse_body_tree(const tinyxml2::XMLElement* elem, int parent_idx,
            const std::string& inherited_class,
            const std::unordered_map<std::string, DefaultClass>& defaults,
            const CompilerConfig& compiler, std::vector<BodyRecord>& bodies,
            std::unordered_set<std::string>& used_body_names, int& auto_joint_id)
        {
            BodyRecord rec;
            rec.parent = parent_idx;
            if (const char* name = elem->Attribute("name")) {
                rec.name = unique_name(name, used_body_names);
            } else {
                rec.name = unique_name("body_" + std::to_string(bodies.size()), used_body_names);
            }
            rec.origin = parse_pose(elem, "body", defaults, inherited_class, compiler);

            std::string child_class = inherited_class;
            if (const char* cc = elem->Attribute("childclass")) {
                child_class = cc;
            }

            // Explicit <inertial>
            if (const tinyxml2::XMLElement* inert = elem->FirstChildElement("inertial")) {
                rec.has_explicit_inertial = true;
                rec.inertial_origin
                    = parse_pose(inert, "inertial", defaults, child_class, compiler);
                const char* mass_s = inert->Attribute("mass");
                if (mass_s == nullptr) {
                    throw std::invalid_argument(
                        "MJCF <inertial> on body '" + rec.name + "' requires mass");
                }
                const double mass = parse_double(mass_s, "inertial/@mass");
                if (mass < 0.0) {
                    throw std::invalid_argument(
                        "MJCF <inertial> mass on body '" + rec.name + "' must be non-negative");
                }
                Mat3<double> I_local = Mat3<double>::zero();
                if (const char* diag_s = inert->Attribute("diaginertia")) {
                    const Vec3<double> d = parse_vec3(diag_s, "diaginertia");
                    I_local(0, 0) = d.x;
                    I_local(1, 1) = d.y;
                    I_local(2, 2) = d.z;
                } else if (const char* full_s = inert->Attribute("fullinertia")) {
                    // MuJoCo fullinertia order: ixx iyy izz ixy ixz iyz
                    const auto f = parse_doubles(full_s, "fullinertia");
                    if (f.size() != 6) {
                        throw std::invalid_argument(
                            "MJCF fullinertia must have 6 values (ixx iyy izz ixy ixz iyz)");
                    }
                    I_local(0, 0) = f[0];
                    I_local(1, 1) = f[1];
                    I_local(2, 2) = f[2];
                    I_local(0, 1) = f[3];
                    I_local(1, 0) = f[3];
                    I_local(0, 2) = f[4];
                    I_local(2, 0) = f[4];
                    I_local(1, 2) = f[5];
                    I_local(2, 1) = f[5];
                }
                if (I_local(0, 0) < 0.0 || I_local(1, 1) < 0.0 || I_local(2, 2) < 0.0) {
                    throw std::invalid_argument(
                        "MJCF <inertial> diagonal on body '" + rec.name + "' must be non-negative");
                }
                double largest = 0.0;
                for (int row = 0; row < 3; ++row) {
                    for (int col = 0; col < 3; ++col) {
                        largest = std::max(largest, std::abs(I_local(row, col)));
                    }
                }
                if (smallest_eigenvalue(I_local) < -1e-6 * largest) {
                    throw std::invalid_argument("MJCF <inertial> tensor on body '" + rec.name
                        + "' must be positive semi-definite");
                }
                rec.inertia = transform_inertia(
                    SpatialInertia<double>::from_com(mass, Vec3<double> { 0.0, 0.0, 0.0 }, I_local),
                    rec.inertial_origin);
            }

            // <geom> elements
            for (const tinyxml2::XMLElement* g = elem->FirstChildElement("geom"); g != nullptr;
                g = g->NextSiblingElement("geom")) {
                GeomRecord gr;
                if (const char* nm = g->Attribute("name")) {
                    gr.name = nm;
                }
                if (const auto t = resolve_attr(g, "geom", "type", defaults, child_class)) {
                    gr.type = to_lower(*t);
                }
                if (const auto ft = resolve_attr(g, "geom", "fromto", defaults, child_class)) {
                    const auto vals = parse_doubles(*ft, "fromto");
                    if (vals.size() != 6) {
                        throw std::invalid_argument("MJCF geom fromto must have 6 values");
                    }
                    gr.has_fromto = true;
                    for (int i = 0; i < 6; ++i) {
                        gr.fromto[i] = vals[i];
                    }
                    const Vec3<double> p1 { vals[0], vals[1], vals[2] };
                    const Vec3<double> p2 { vals[3], vals[4], vals[5] };
                    const Vec3<double> diff = p2 - p1;
                    if (!(vec_norm(diff) > 1e-12)) {
                        throw std::invalid_argument("MJCF geom fromto endpoints must be distinct");
                    }
                    gr.origin = SE3<double>(rotation_from_zaxis(diff), (p1 + p2) * 0.5);
                } else {
                    gr.origin = parse_pose(g, "geom", defaults, child_class, compiler);
                }
                if (const auto sz = resolve_attr(g, "geom", "size", defaults, child_class)) {
                    gr.size = parse_doubles(*sz, "geom/@size");
                    for (const double s : gr.size) {
                        if (s < 0.0) {
                            throw std::invalid_argument("MJCF geom size must be non-negative");
                        }
                    }
                }
                if (const auto m = resolve_attr(g, "geom", "mass", defaults, child_class)) {
                    gr.mass = parse_double(*m, "geom/@mass");
                    if (*gr.mass < 0.0) {
                        throw std::invalid_argument("MJCF geom mass must be non-negative");
                    }
                }
                if (const auto d = resolve_attr(g, "geom", "density", defaults, child_class)) {
                    gr.density = parse_double(*d, "geom/@density");
                    if (gr.density < 0.0) {
                        throw std::invalid_argument("MJCF geom density must be non-negative");
                    }
                }
                rec.geoms.push_back(std::move(gr));
            }

            // Compute inertia from geoms if requested or missing explicit <inertial>
            const bool compute_from_geom = (compiler.inertiafromgeom == "true")
                || (compiler.inertiafromgeom == "auto" && !rec.has_explicit_inertial);
            if (compute_from_geom && !rec.geoms.empty()) {
                SpatialInertia<double> total { };
                for (const GeomRecord& gr : rec.geoms) {
                    total = combine_inertia(total, geom_inertia(gr));
                }
                if (total.mass > 0.0 || !rec.has_explicit_inertial) {
                    rec.inertia = total;
                }
            }

            // <site> elements
            for (const tinyxml2::XMLElement* s = elem->FirstChildElement("site"); s != nullptr;
                s = s->NextSiblingElement("site")) {
                SiteRecord sr;
                if (const char* nm = s->Attribute("name")) {
                    sr.name = nm;
                }
                sr.origin = parse_pose(s, "site", defaults, child_class, compiler);
                rec.sites.push_back(std::move(sr));
            }

            // <freejoint> and <joint> elements (in XML declaration order)
            for (const tinyxml2::XMLElement* c = elem->FirstChildElement(); c != nullptr;
                c = c->NextSiblingElement()) {
                const std::string_view tag = c->Name();
                if (tag == "freejoint") {
                    JointRecord jr;
                    jr.type = "free";
                    if (const char* nm = c->Attribute("name")) {
                        jr.name = nm;
                    } else {
                        jr.name = rec.name + "_freejoint";
                    }
                    jr.info.name = jr.name;
                    rec.joints.push_back(std::move(jr));
                } else if (tag == "joint") {
                    JointRecord jr;
                    if (const char* nm = c->Attribute("name")) {
                        jr.name = nm;
                    } else {
                        jr.name = "joint_" + std::to_string(auto_joint_id++);
                    }
                    jr.info.name = jr.name;
                    if (const auto t = resolve_attr(c, "joint", "type", defaults, child_class)) {
                        jr.type = to_lower(*t);
                    }
                    if (const auto p = resolve_attr(c, "joint", "pos", defaults, child_class)) {
                        jr.pos = parse_vec3(*p, "joint/@pos");
                    }
                    if (const auto ax = resolve_attr(c, "joint", "axis", defaults, child_class)) {
                        const Vec3<double> a = parse_vec3(*ax, "joint/@axis");
                        const double n = vec_norm(a);
                        if (!(n > 1e-12)) {
                            throw std::invalid_argument(
                                "MJCF joint '" + jr.name + "' has zero axis");
                        }
                        jr.axis = a * (1.0 / n);
                    }
                    if (const auto r = resolve_attr(c, "joint", "ref", defaults, child_class)) {
                        const double rv = parse_double(*r, "joint/@ref");
                        jr.ref = (jr.type == "hinge") ? angle_to_rad(rv, compiler) : rv;
                    }
                    if (const auto arm
                        = resolve_attr(c, "joint", "armature", defaults, child_class)) {
                        jr.armature = parse_double(*arm, "joint/@armature");
                        if (jr.armature < 0.0) {
                            throw std::invalid_argument(
                                "MJCF joint '" + jr.name + "' armature must be non-negative");
                        }
                    }
                    if (const auto d = resolve_attr(c, "joint", "damping", defaults, child_class)) {
                        jr.info.has_damping = true;
                        jr.info.damping = parse_double(*d, "joint/@damping");
                        if (jr.info.damping < 0.0) {
                            throw std::invalid_argument(
                                "MJCF joint '" + jr.name + "' damping must be non-negative");
                        }
                    }
                    if (const auto fl
                        = resolve_attr(c, "joint", "frictionloss", defaults, child_class)) {
                        jr.info.has_friction = true;
                        jr.info.friction = parse_double(*fl, "joint/@frictionloss");
                        if (jr.info.friction < 0.0) {
                            throw std::invalid_argument(
                                "MJCF joint '" + jr.name + "' frictionloss must be non-negative");
                        }
                    }
                    const auto range_s = resolve_attr(c, "joint", "range", defaults, child_class);
                    const auto lim_s = resolve_attr(c, "joint", "limited", defaults, child_class);
                    bool is_limited = false;
                    if (lim_s) {
                        const std::string low = to_lower(*lim_s);
                        if (low == "auto") {
                            is_limited = range_s.has_value();
                        } else {
                            is_limited = parse_bool(*lim_s, "joint/@limited");
                        }
                    } else if (compiler.autolimits && range_s.has_value()) {
                        is_limited = true;
                    }
                    if (is_limited && range_s) {
                        const auto rng = parse_doubles(*range_s, "joint/@range");
                        if (rng.size() != 2) {
                            throw std::invalid_argument(
                                "MJCF joint range must have 2 values (lo hi)");
                        }
                        double lo = rng[0];
                        double hi = rng[1];
                        if (jr.type == "hinge") {
                            lo = angle_to_rad(lo, compiler);
                            hi = angle_to_rad(hi, compiler);
                        }
                        if (lo > hi) {
                            throw std::invalid_argument(
                                "MJCF joint '" + jr.name + "' lower limit exceeds upper limit");
                        }
                        jr.info.limits.has_position_limits = true;
                        jr.info.limits.position_lower = lo;
                        jr.info.limits.position_upper = hi;
                    }
                    rec.joints.push_back(std::move(jr));
                }
            }

            const int my_idx = static_cast<int>(bodies.size());
            bodies.push_back(std::move(rec));
            if (parent_idx >= 0) {
                bodies[parent_idx].children.push_back(my_idx);
            }

            for (const tinyxml2::XMLElement* child = elem->FirstChildElement("body");
                child != nullptr; child = child->NextSiblingElement("body")) {
                parse_body_tree(child, my_idx, child_class, defaults, compiler, bodies,
                    used_body_names, auto_joint_id);
            }
        }

        JointModel<double> make_joint_model(const JointRecord& jr)
        {
            if (jr.type == "hinge") {
                return JointModel<double>::revolute(jr.axis);
            }
            if (jr.type == "slide") {
                return JointModel<double>::prismatic(jr.axis);
            }
            if (jr.type == "ball") {
                return JointModel<double>::so3();
            }
            if (jr.type == "free") {
                return JointModel<double>::se3();
            }
            throw std::invalid_argument("Unsupported MJCF joint type: " + jr.type);
        }

        SE3<double> ref_shift(const JointRecord& jr)
        {
            if (jr.ref == 0.0) {
                return SE3<double>::identity();
            }
            if (jr.type == "hinge") {
                return SE3<double>(SO3<double>::exp(jr.axis * (-jr.ref)), Vec3<double> { });
            }
            if (jr.type == "slide") {
                return SE3<double>(SO3<double>::identity(), jr.axis * (-jr.ref));
            }
            return SE3<double>::identity();
        }

        Model<double> parse_impl(std::string_view xml,
            const std::optional<std::filesystem::path>& base_dir,
            const std::optional<std::filesystem::path>& root_file, const MjcfOptions& options)
        {
            tinyxml2::XMLDocument doc;
            if (doc.Parse(xml.data(), xml.size()) != tinyxml2::XML_SUCCESS) {
                throw std::invalid_argument("Failed to parse MJCF XML document");
            }
            tinyxml2::XMLElement* root = doc.FirstChildElement("mujoco");
            if (root == nullptr) {
                throw std::invalid_argument("MJCF document is missing <mujoco> root element");
            }

            std::unordered_set<std::string> active_files;
            if (root_file.has_value()) {
                active_files.insert(root_file->string());
            }
            resolve_includes(doc, root, base_dir, base_dir, active_files);

            // 1. <compiler>
            CompilerConfig compiler;
            if (const tinyxml2::XMLElement* comp = root->FirstChildElement("compiler")) {
                if (const char* angle = comp->Attribute("angle")) {
                    const std::string low = to_lower(angle);
                    if (low == "degree") {
                        compiler.angle_degree = true;
                    } else if (low == "radian") {
                        compiler.angle_degree = false;
                    } else {
                        throw std::invalid_argument("Unsupported MJCF compiler/@angle: " + low);
                    }
                }
                if (const char* seq = comp->Attribute("eulerseq")) {
                    compiler.eulerseq = seq;
                }
                if (const char* coord = comp->Attribute("coordinate")) {
                    if (to_lower(coord) != "local") {
                        throw std::invalid_argument(
                            "Unsupported MJCF compiler/@coordinate (only 'local' is supported): "
                            + std::string(coord));
                    }
                }
                if (const char* al = comp->Attribute("autolimits")) {
                    compiler.autolimits = parse_bool(al, "compiler/@autolimits");
                }
                if (const char* ifg = comp->Attribute("inertiafromgeom")) {
                    compiler.inertiafromgeom = to_lower(ifg);
                }
            }

            // 2. <option> (gravity)
            Vec3<double> gravity { 0.0, 0.0, -9.81 };
            if (const tinyxml2::XMLElement* opt = root->FirstChildElement("option")) {
                if (const char* g = opt->Attribute("gravity")) {
                    gravity = parse_vec3(g, "option/@gravity");
                }
            }

            // 3. <default> hierarchy
            std::unordered_map<std::string, DefaultClass> defaults;
            defaults[""] = DefaultClass { };
            for (const tinyxml2::XMLElement* def = root->FirstChildElement("default");
                def != nullptr; def = def->NextSiblingElement("default")) {
                parse_defaults(def, defaults[""], defaults);
            }

            // 4. <worldbody>
            const tinyxml2::XMLElement* worldbody = root->FirstChildElement("worldbody");
            if (worldbody == nullptr) {
                throw std::invalid_argument("MJCF document is missing <worldbody>");
            }

            std::vector<BodyRecord> bodies;
            std::unordered_set<std::string> used_body_names;
            int auto_joint_id = 0;

            // Body 0 is always "world"
            BodyRecord world_rec;
            world_rec.name = "world";
            used_body_names.insert("world");
            for (const tinyxml2::XMLElement* s = worldbody->FirstChildElement("site"); s != nullptr;
                s = s->NextSiblingElement("site")) {
                SiteRecord sr;
                if (const char* nm = s->Attribute("name")) {
                    sr.name = nm;
                }
                sr.origin = parse_pose(s, "site", defaults, "", compiler);
                world_rec.sites.push_back(std::move(sr));
            }
            bodies.push_back(std::move(world_rec));

            for (const tinyxml2::XMLElement* b = worldbody->FirstChildElement("body"); b != nullptr;
                b = b->NextSiblingElement("body")) {
                parse_body_tree(
                    b, 0, "", defaults, compiler, bodies, used_body_names, auto_joint_id);
            }

            // 5. <actuator>: extract effort limits onto matching joints
            std::unordered_map<std::string, double> joint_efforts;
            if (const tinyxml2::XMLElement* act = root->FirstChildElement("actuator")) {
                for (const tinyxml2::XMLElement* a = act->FirstChildElement(); a != nullptr;
                    a = a->NextSiblingElement()) {
                    const char* jname = a->Attribute("joint");
                    if (jname == nullptr) {
                        continue;
                    }
                    const char* tag = a->Name();
                    double gear = 1.0;
                    if (const auto g = resolve_attr(a, tag, "gear", defaults, "")) {
                        const auto vals = parse_doubles(*g, "actuator/@gear");
                        if (!vals.empty()) {
                            gear = std::abs(vals[0]);
                        }
                    }
                    double max_effort = 0.0;
                    if (const auto fr = resolve_attr(a, tag, "forcerange", defaults, "")) {
                        const auto vals = parse_doubles(*fr, "actuator/@forcerange");
                        if (vals.size() == 2) {
                            max_effort = std::max(std::abs(vals[0]), std::abs(vals[1]));
                        }
                    } else if (std::string_view(tag) == "motor") {
                        if (const auto cr = resolve_attr(a, tag, "ctrlrange", defaults, "")) {
                            const auto vals = parse_doubles(*cr, "actuator/@ctrlrange");
                            if (vals.size() == 2) {
                                max_effort = gear * std::max(std::abs(vals[0]), std::abs(vals[1]));
                            }
                        }
                    }
                    if (max_effort > 0.0) {
                        auto& cur = joint_efforts[jname];
                        cur = std::max(cur, max_effort);
                    }
                }
            }

            // 6. <equality><joint>: linear mimic constraints
            std::vector<MimicEquality> mimics;
            if (const tinyxml2::XMLElement* eq = root->FirstChildElement("equality")) {
                for (const tinyxml2::XMLElement* je = eq->FirstChildElement("joint"); je != nullptr;
                    je = je->NextSiblingElement("joint")) {
                    const char* j1 = je->Attribute("joint1");
                    const char* j2 = je->Attribute("joint2");
                    if (j1 == nullptr || j2 == nullptr) {
                        continue;
                    }
                    double a0 = 0.0, a1 = 1.0;
                    if (const char* pc = je->Attribute("polycoef")) {
                        const auto c = parse_doubles(pc, "equality/joint/@polycoef");
                        if (c.size() >= 1) {
                            a0 = c[0];
                        }
                        if (c.size() >= 2) {
                            a1 = c[1];
                        }
                        for (std::size_t i = 2; i < c.size(); ++i) {
                            if (std::abs(c[i]) > 1e-12) {
                                throw std::invalid_argument(
                                    "Nonlinear MJCF <equality><joint> polycoef is not supported");
                            }
                        }
                    }
                    if (!options.constrain_mimic_joints && !options.allow_mimic_joints) {
                        throw std::invalid_argument(
                            std::string("MJCF defines linear joint equality between '") + j1
                            + "' and '" + j2
                            + "'; set constrain_mimic_joints=true or allow_mimic_joints=true");
                    }
                    if (options.constrain_mimic_joints) {
                        mimics.push_back({ j1, j2, a0, a1 });
                    }
                }
            }

            // Attach actuator effort limits and mimic metadata to JointRecords
            std::unordered_map<std::string, std::pair<int, int>> joint_loc;
            for (int bi = 0; bi < static_cast<int>(bodies.size()); ++bi) {
                for (int ji = 0; ji < static_cast<int>(bodies[bi].joints.size()); ++ji) {
                    JointRecord& jr = bodies[bi].joints[ji];
                    if (!joint_loc.emplace(jr.name, std::pair<int, int> { bi, ji }).second) {
                        throw std::invalid_argument("Duplicate MJCF joint name: " + jr.name);
                    }
                    if (const auto it = joint_efforts.find(jr.name); it != joint_efforts.end()) {
                        jr.info.limits.has_effort_limit = true;
                        jr.info.limits.effort = it->second;
                    }
                }
            }
            auto is_scalar_joint
                = [](const std::string& type) { return type == "hinge" || type == "slide"; };
            for (const MimicEquality& me : mimics) {
                if (me.joint1 == me.joint2) {
                    throw std::invalid_argument(
                        "MJCF <equality><joint> cannot mimic itself: " + me.joint1);
                }
                const auto it1 = joint_loc.find(me.joint1);
                const auto it2 = joint_loc.find(me.joint2);
                if (it1 == joint_loc.end() || it2 == joint_loc.end()) {
                    throw std::invalid_argument("MJCF <equality><joint> references unknown joint");
                }
                JointRecord& dep = bodies[it1->second.first].joints[it1->second.second];
                const JointRecord& src = bodies[it2->second.first].joints[it2->second.second];
                if (!is_scalar_joint(dep.type) || !is_scalar_joint(src.type)) {
                    throw std::invalid_argument(
                        "MJCF <equality><joint> mimic requires scalar (hinge or slide) joints: '"
                        + me.joint1 + "' and '" + me.joint2 + "'");
                }
                if (!dep.mimic_source.empty()) {
                    throw std::invalid_argument(
                        "Duplicate MJCF <equality><joint> constraint on joint: " + me.joint1);
                }
                dep.mimic_source = me.joint2;
                dep.mimic_multiplier = me.multiplier;
                dep.mimic_offset = me.offset;
            }

            // Optional free_floating_base: if requested and the first top-level body has no
            // explicit freejoint, prepend a free joint on it.
            if (options.free_floating_base && !bodies[0].children.empty()) {
                BodyRecord& top = bodies[bodies[0].children[0]];
                const bool has_free = !top.joints.empty() && top.joints[0].type == "free";
                if (!has_free) {
                    JointRecord fj;
                    fj.name = "root_joint";
                    fj.type = "free";
                    fj.info.name = "root_joint";
                    top.joints.insert(top.joints.begin(), std::move(fj));
                }
            }

            // 7. Build Articulus Model<double> via a fixed-point loop (so mimic sources precede
            // dependents) while handling fixed-body merging and multi-joint body chains.
            //
            // First, collapse fixed-connected MJCF bodies (0 joints) when merge_fixed_joints=true:
            // each body maps to an owning "component" body (either world=0 or a body with >=1
            // joint) and a rigid transform `body_to_comp`.
            const int n_mjcf = static_cast<int>(bodies.size());
            std::vector<int> owner(n_mjcf, 0);
            std::vector<SE3<double>> body_to_owner(n_mjcf, SE3<double>::identity());
            std::vector<SpatialInertia<double>> comp_inertia(n_mjcf);

            for (int bi = 0; bi < n_mjcf; ++bi) {
                if (bi == 0 || !bodies[bi].joints.empty() || !options.merge_fixed_joints) {
                    owner[bi] = bi;
                    body_to_owner[bi] = SE3<double>::identity();
                } else {
                    const int p = bodies[bi].parent;
                    owner[bi] = owner[p];
                    body_to_owner[bi] = body_to_owner[p] * bodies[bi].origin;
                }
            }
            for (int bi = 0; bi < n_mjcf; ++bi) {
                const int o = owner[bi];
                comp_inertia[o] = combine_inertia(
                    comp_inertia[o], transform_inertia(bodies[bi].inertia, body_to_owner[bi]));
            }

            Model<double> result;
            const int world_body = result.add_root("world", comp_inertia[0]);

            // For each owning MJCF body `o`, record the final Articulus body index and the shift
            // from MJCF body `o`'s origin to that Articulus body frame (due to final joint `pos`).
            std::vector<int> comp_body(n_mjcf, -1);
            std::vector<Vec3<double>> comp_pivot_shift(n_mjcf, Vec3<double> { 0.0, 0.0, 0.0 });
            comp_body[0] = world_body;

            std::unordered_map<std::string, int> joint_to_body;
            std::vector<std::pair<int, double>> body_armatures;
            std::unordered_set<std::string> used_frame_names;
            used_frame_names.insert("world");

            std::vector<int> owned_comps;
            for (int bi = 1; bi < n_mjcf; ++bi) {
                if (owner[bi] == bi) {
                    owned_comps.push_back(bi);
                }
            }

            std::size_t added = 0;
            while (added < owned_comps.size()) {
                bool progress = false;
                for (const int bi : owned_comps) {
                    if (comp_body[bi] >= 0) {
                        continue;
                    }
                    const int parent_mjcf = bodies[bi].parent;
                    const int parent_owner = owner[parent_mjcf];
                    if (comp_body[parent_owner] < 0) {
                        continue;
                    }
                    // Check mimic dependencies for all joints on this body (allow a joint to mimic
                    // an earlier joint on the same body, which is added before it in the loop).
                    bool mimic_ready = true;
                    for (std::size_t ji = 0; ji < bodies[bi].joints.size(); ++ji) {
                        const JointRecord& jr = bodies[bi].joints[ji];
                        if (jr.mimic_source.empty()
                            || joint_to_body.find(jr.mimic_source) != joint_to_body.end()) {
                            continue;
                        }
                        bool earlier_on_same_body = false;
                        for (std::size_t prev = 0; prev < ji; ++prev) {
                            if (bodies[bi].joints[prev].name == jr.mimic_source) {
                                earlier_on_same_body = true;
                                break;
                            }
                        }
                        if (!earlier_on_same_body) {
                            mimic_ready = false;
                            break;
                        }
                    }
                    if (!mimic_ready) {
                        continue;
                    }

                    // Transform from parent's Articulus body frame to MJCF body `bi`'s origin:
                    // parent_body_frame -> parent_owner_origin is
                    // Trans(+comp_pivot_shift[parent_owner]) so parent_owner_origin ->
                    // parent_body_frame is Trans(-comp_pivot_shift[parent_owner]).
                    const SE3<double> parent_origin_to_parent_body(
                        SO3<double>::identity(), -comp_pivot_shift[parent_owner]);
                    const SE3<double> bi_to_parent_body = parent_origin_to_parent_body
                        * body_to_owner[parent_mjcf] * bodies[bi].origin;

                    if (bodies[bi].joints.empty()) {
                        // Unmerged fixed body
                        const int b_idx = result.add_body(bodies[bi].name, comp_body[parent_owner],
                            JointModel<double>::fixed(), bi_to_parent_body, comp_inertia[bi]);
                        comp_body[bi] = b_idx;
                        comp_pivot_shift[bi] = { 0.0, 0.0, 0.0 };
                        used_frame_names.insert(bodies[bi].name);
                    } else {
                        const int nj = static_cast<int>(bodies[bi].joints.size());
                        int cur_parent = comp_body[parent_owner];
                        Vec3<double> prev_pivot { 0.0, 0.0, 0.0 };
                        for (int j = 0; j < nj; ++j) {
                            const JointRecord& jr = bodies[bi].joints[j];
                            const bool is_last = (j == nj - 1);
                            SE3<double> mount;
                            if (j == 0) {
                                mount = bi_to_parent_body
                                    * SE3<double>(SO3<double>::identity(), jr.pos) * ref_shift(jr);
                            } else {
                                mount = SE3<double>(SO3<double>::identity(), jr.pos - prev_pivot)
                                    * ref_shift(jr);
                            }
                            SpatialInertia<double> b_inert { };
                            if (is_last) {
                                const SE3<double> shift_in_body(SO3<double>::identity(), -jr.pos);
                                b_inert = transform_inertia(comp_inertia[bi], shift_in_body);
                            }
                            const std::string b_name = is_last
                                ? bodies[bi].name
                                : unique_name(bodies[bi].name + "#joint_" + std::to_string(j),
                                      used_body_names);
                            int b_idx = -1;
                            if (!jr.mimic_source.empty()) {
                                const int src_body = joint_to_body.at(jr.mimic_source);
                                b_idx = result.add_mimic_body(b_name, cur_parent,
                                    make_joint_model(jr), mount, src_body, jr.mimic_multiplier,
                                    jr.mimic_offset, b_inert, jr.info);
                            } else {
                                b_idx = result.add_body(b_name, cur_parent, make_joint_model(jr),
                                    mount, b_inert, jr.info);
                            }
                            joint_to_body[jr.name] = b_idx;
                            if (jr.armature > 0.0) {
                                body_armatures.push_back({ b_idx, jr.armature });
                            }
                            cur_parent = b_idx;
                            prev_pivot = jr.pos;
                            if (is_last) {
                                comp_body[bi] = b_idx;
                                comp_pivot_shift[bi] = jr.pos;
                                used_frame_names.insert(bodies[bi].name);
                            }
                        }
                    }
                    ++added;
                    progress = true;
                }
                if (!progress) {
                    throw std::invalid_argument(
                        "MJCF body/equality graph has a cyclic or descendant mimic dependency");
                }
            }

            // 8. Register merged body frames, <site> frames, <geom> frames, and <inertial> frames
            for (int bi = 0; bi < n_mjcf; ++bi) {
                const int o = owner[bi];
                const int b_idx = comp_body[o];
                const SE3<double> bi_to_art_body
                    = SE3<double>(SO3<double>::identity(), -comp_pivot_shift[o])
                    * body_to_owner[bi];
                if (bi != o) {
                    result.add_frame(
                        unique_name(bodies[bi].name, used_frame_names), b_idx, bi_to_art_body);
                }
                if (options.add_site_frames) {
                    for (std::size_t si = 0; si < bodies[bi].sites.size(); ++si) {
                        const SiteRecord& sr = bodies[bi].sites[si];
                        const std::string fname = sr.name.empty()
                            ? (bodies[bi].name + "_site_" + std::to_string(si))
                            : sr.name;
                        result.add_frame(unique_name(fname, used_frame_names), b_idx,
                            bi_to_art_body * sr.origin);
                    }
                }
                if (options.add_geom_frames) {
                    for (std::size_t gi = 0; gi < bodies[bi].geoms.size(); ++gi) {
                        const GeomRecord& gr = bodies[bi].geoms[gi];
                        if (gr.name.empty()) {
                            continue;
                        }
                        result.add_frame(unique_name(gr.name, used_frame_names), b_idx,
                            bi_to_art_body * gr.origin);
                    }
                }
                if (options.add_inertial_frames && bodies[bi].has_explicit_inertial) {
                    result.add_frame(unique_name(bodies[bi].name + "_inertial", used_frame_names),
                        b_idx, bi_to_art_body * bodies[bi].inertial_origin);
                }
            }

            // 9. Apply gravity, armature, and optional joint dynamics
            result = result.with_gravity(gravity);
            if (options.apply_armature && !body_armatures.empty() && result.nv() > 0) {
                const ModelView<double> mv = result.view();
                std::vector<double> arm(static_cast<std::size_t>(result.nv()), 0.0);
                bool any_arm = false;
                for (const auto& [b_idx, val] : body_armatures) {
                    const int v_off = mv.v_index[b_idx];
                    const int nv_b = mv.joint_nv[b_idx];
                    if (v_off >= 0 && nv_b > 0) {
                        for (int k = 0; k < nv_b; ++k) {
                            arm[static_cast<std::size_t>(v_off + k)] = val;
                        }
                        any_arm = true;
                    }
                }
                if (any_arm) {
                    result = result.with_armature(arm);
                }
            }
            if (options.apply_joint_dynamics && result.nv() > 0) {
                result = result.with_joint_info_dynamics(options.friction_velocity_scale);
            }

            if (options.check_inertia) {
                double total_m = 0.0;
                for (const SpatialInertia<double>& inert : result.inertia()) {
                    total_m += inert.mass;
                }
                if (!(total_m > 0.0)) {
                    throw std::invalid_argument(
                        "MJCF model has zero total mass; set check_inertia=false to load a "
                        "massless kinematics-only model");
                }
                check_joint_space_inertia(result);
            }
            return result;
        }

    } // namespace

    Model<double> parse(std::string_view xml, const MjcfOptions& options)
    {
        return parse_impl(xml, std::nullopt, std::nullopt, options);
    }

    Model<double> load_file(const std::string& path, const MjcfOptions& options)
    {
        const std::filesystem::path file_path(path);
        const std::string contents = read_text_file(file_path);
        std::error_code ec;
        const std::filesystem::path canon_file = std::filesystem::weakly_canonical(file_path, ec);
        if (ec) {
            throw std::runtime_error("Could not resolve MJCF file path: " + path);
        }
        const std::filesystem::path canon_dir = canon_file.parent_path();
        return parse_impl(contents, canon_dir, canon_file, options);
    }

} // namespace articulus::mjcf
