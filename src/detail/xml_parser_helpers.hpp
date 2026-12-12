#pragma once

#include <articulus/manifold/se3.hpp>
#include <articulus/math/mat3.hpp>
#include <articulus/math/vec3.hpp>
#include <articulus/spatial/inertia.hpp>

#include <tinyxml2.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace articulus::io_detail
{

    // One number, read in the classic locale (a decimal point whatever the process locale is)
    // and with nothing after it: "1,5" and "2kg" are rejected, not read as 1 and 2.
    inline bool parse_double(const char* text, double& value)
    {
        std::istringstream stream(text);
        stream.imbue(std::locale::classic());
        std::string extra;
        return (stream >> value) && !(stream >> extra) && std::isfinite(value);
    }

    inline bool optional_urdf_attribute(
        const tinyxml2::XMLElement* element, const char* name, double& value)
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

    inline Vec3<double> urdf_vector_attribute(
        const tinyxml2::XMLElement* element, const char* name, Vec3<double> fallback)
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
            || !std::isfinite(result.x) || !std::isfinite(result.y) || !std::isfinite(result.z)) {
            throw std::invalid_argument(std::string("Malformed URDF vector attribute: ") + name);
        }
        return result;
    }

    inline SE3<double> urdf_origin_pose(const tinyxml2::XMLElement* element)
    {
        if (element == nullptr) {
            return SE3<double>::identity();
        }
        const Vec3<double> xyz = urdf_vector_attribute(element, "xyz", { });
        const Vec3<double> rpy = urdf_vector_attribute(element, "rpy", { });
        const Mat3<double> rotation = Mat3<double>::rotation_z(rpy.z)
            * Mat3<double>::rotation_y(rpy.y) * Mat3<double>::rotation_x(rpy.x);
        return { SO3<double>(rotation), xyz };
    }

    // The smallest eigenvalue of a symmetric 3x3 matrix (the trigonometric closed form).
    inline double smallest_eigenvalue(const Mat3<double>& m)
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
        // det((m - mean I) / p) / 2, clamped to the cosine's range against roundoff.
        const double det = a * (b * c - m(1, 2) * m(1, 2))
            - m(0, 1) * (m(0, 1) * c - m(1, 2) * m(0, 2))
            + m(0, 2) * (m(0, 1) * m(1, 2) - b * m(0, 2));
        const double r = std::clamp(det / (2.0 * p * p * p), -1.0, 1.0);
        const double phi = std::acos(r) / 3.0;
        constexpr double two_thirds_pi = 2.0943951023931954923;
        return mean + 2.0 * p * std::cos(phi + two_thirds_pi);
    }

    inline SpatialInertia<double> transform_inertia(
        const SpatialInertia<double>& inertia, const SE3<double>& object_to_reference)
    {
        const Mat3<double> rotation = object_to_reference.rotation.matrix();
        return SpatialInertia<double>::from_com(inertia.mass,
            object_to_reference.act(inertia.center),
            rotation * inertia.inertia_com * rotation.transpose());
    }

    inline SpatialInertia<double> combine_inertia(
        const SpatialInertia<double>& first, const SpatialInertia<double>& second)
    {
        const double mass = first.mass + second.mass;
        const Vec3<double> center = mass > 0.0
            ? (first.center * first.mass + second.center * second.mass) / mass
            : Vec3<double> { };

        const Mat3<double> first_shift = Mat3<double>::skew(first.center - center);
        const Mat3<double> second_shift = Mat3<double>::skew(second.center - center);
        const Mat3<double> inertia = first.inertia_com - first_shift * first_shift * first.mass
            + second.inertia_com - second_shift * second_shift * second.mass;
        return SpatialInertia<double>::from_com(mass, center, inertia);
    }

    inline std::string unique_name(
        const std::string& requested, std::unordered_set<std::string>& used_names)
    {
        if (used_names.emplace(requested).second) {
            return requested;
        }
        for (int suffix = 1;; ++suffix) {
            const std::string candidate = requested + "#" + std::to_string(suffix);
            if (used_names.emplace(candidate).second) {
                return candidate;
            }
        }
    }

    template <class Exception = std::runtime_error>
    inline std::string read_text_file_bounded(const std::filesystem::path& path,
        const char* file_kind, std::uintmax_t max_bytes = std::uintmax_t(64) << 20)
    {
        std::error_code error;
        if (!std::filesystem::is_regular_file(path, error) || error) {
            throw Exception(std::string("Could not open ") + file_kind
                + " file (not a regular file): " + path.string());
        }
        const std::uintmax_t size = std::filesystem::file_size(path, error);
        if (error || size > max_bytes) {
            throw Exception(std::string(file_kind) + " file exceeds size limit: " + path.string());
        }
        std::ifstream stream(path, std::ios::binary);
        if (!stream) {
            throw Exception(std::string("Could not open ") + file_kind + " file: " + path.string());
        }
        std::string contents;
        contents.reserve(static_cast<std::size_t>(size));
        std::array<char, 65536> buffer { };
        while (stream.read(buffer.data(), static_cast<std::streamsize>(buffer.size()))
            || stream.gcount() > 0) {
            const auto got = static_cast<std::size_t>(stream.gcount());
            if (contents.size() + got > max_bytes) {
                throw Exception(
                    std::string(file_kind) + " file exceeds size limit: " + path.string());
            }
            contents.append(buffer.data(), got);
        }
        if (stream.bad()) {
            throw Exception(std::string("Could not read ") + file_kind + " file: " + path.string());
        }
        return contents;
    }

} // namespace articulus::io_detail
