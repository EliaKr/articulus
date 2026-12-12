#include <articulus/algorithm/joint_space_inertia.hpp>
#include <articulus/io/urdf.hpp>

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
#include <unordered_map>
#include <unordered_set>

namespace articulus::urdf
{
    namespace
    {

        using tinyxml2::XMLElement;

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

        double required_attribute(const XMLElement* element, const char* name)
        {
            double value = 0.0;
            if (!optional_attribute(element, name, value)) {
                throw std::invalid_argument(
                    std::string("URDF element is missing attribute: ") + name);
            }
            return value;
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
            // det((m - mean I) / p) / 2, clamped to the cosine's range against roundoff.
            const double det = a * (b * c - m(1, 2) * m(1, 2))
                - m(0, 1) * (m(0, 1) * c - m(1, 2) * m(0, 2))
                + m(0, 2) * (m(0, 1) * m(1, 2) - b * m(0, 2));
            const double r = std::clamp(det / (2.0 * p * p * p), -1.0, 1.0);
            const double phi = std::acos(r) / 3.0;
            constexpr double two_thirds_pi = 2.0943951023931954923;
            return mean + 2.0 * p * std::cos(phi + two_thirds_pi);
        }

        SpatialInertia<double> link_inertia(const XMLElement* link)
        {
            const XMLElement* inertial = link->FirstChildElement("inertial");
            if (inertial == nullptr) {
                return { };
            }

            const XMLElement* mass_element = inertial->FirstChildElement("mass");
            const XMLElement* inertia_element = inertial->FirstChildElement("inertia");
            const double mass = required_attribute(mass_element, "value");
            if (mass < 0.0) {
                throw std::invalid_argument("URDF link mass must be non-negative");
            }
            if (inertia_element == nullptr) {
                throw std::invalid_argument("URDF inertial element is missing its inertia tensor");
            }

            const Mat3<double> inertia_inertial(required_attribute(inertia_element, "ixx"),
                required_attribute(inertia_element, "ixy"),
                required_attribute(inertia_element, "ixz"),
                required_attribute(inertia_element, "ixy"),
                required_attribute(inertia_element, "iyy"),
                required_attribute(inertia_element, "iyz"),
                required_attribute(inertia_element, "ixz"),
                required_attribute(inertia_element, "iyz"),
                required_attribute(inertia_element, "izz"));
            if (inertia_inertial(0, 0) < 0.0 || inertia_inertial(1, 1) < 0.0
                || inertia_inertial(2, 2) < 0.0) {
                throw std::invalid_argument("URDF link inertia diagonal must be non-negative");
            }
            // Positive semi-definite, up to the rounding of the file's printed values.
            double largest = 0.0;
            for (int row = 0; row < 3; ++row) {
                for (int column = 0; column < 3; ++column) {
                    largest = std::max(largest, std::abs(inertia_inertial(row, column)));
                }
            }
            if (smallest_eigenvalue(inertia_inertial) < -1e-6 * largest) {
                throw std::invalid_argument(
                    "URDF link inertia must be positive semi-definite (link "
                    + std::string(link->Attribute("name") != nullptr ? link->Attribute("name") : "")
                    + ")");
            }
            const SE3<double> inertial_origin = origin_pose(inertial->FirstChildElement("origin"));
            const Mat3<double> rotation = inertial_origin.rotation.matrix();
            const Mat3<double> inertia_link = rotation * inertia_inertial * rotation.transpose();
            return SpatialInertia<double>::from_com(
                mass, inertial_origin.translation, inertia_link);
        }

        struct LinkFrameRecord
        {
            std::string name;
            SE3<double> frame_to_link;
        };

        struct LinkRecord
        {
            std::string name;
            SpatialInertia<double> inertia;
            std::vector<LinkFrameRecord> frames;
        };

        void append_link_frames(std::vector<LinkFrameRecord>& frames, const XMLElement* link,
            const char* element_name, const char* frame_kind, bool enabled)
        {
            if (!enabled) {
                return;
            }
            const char* link_name = link->Attribute("name");
            int ordinal = 0;
            for (const XMLElement* element = link->FirstChildElement(element_name);
                element != nullptr;
                element = element->NextSiblingElement(element_name), ++ordinal) {
                std::string frame_name = std::string(link_name) + "::" + frame_kind;
                const char* name = element->Attribute("name");
                if (name != nullptr && *name != '\0') {
                    frame_name += "::";
                    frame_name += name;
                } else {
                    frame_name += "[" + std::to_string(ordinal) + "]";
                }
                frames.push_back(
                    { std::move(frame_name), origin_pose(element->FirstChildElement("origin")) });
            }
        }

        void append_link_frames(
            LinkRecord& record, const XMLElement* link, const UrdfOptions& options)
        {
            append_link_frames(record.frames, link, "visual", "visual", options.add_visual_frames);
            append_link_frames(
                record.frames, link, "collision", "collision", options.add_collision_frames);
            append_link_frames(
                record.frames, link, "inertial", "inertial", options.add_inertial_frames);
        }

        SpatialInertia<double> transform_inertia(
            const SpatialInertia<double>& inertia, const SE3<double>& object_to_reference)
        {
            const Mat3<double> rotation = object_to_reference.rotation.matrix();
            return SpatialInertia<double>::from_com(inertia.mass,
                object_to_reference.act(inertia.center),
                rotation * inertia.inertia_com * rotation.transpose());
        }

        SpatialInertia<double> combine_inertia(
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

        std::string unique_frame_name(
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

        bool scalar_joint_type(const std::string& type)
        {
            return type == "revolute" || type == "continuous" || type == "prismatic";
        }

        JointLimits<double> joint_limits(const XMLElement* joint, const std::string& type)
        {
            JointLimits<double> result;
            const XMLElement* limit = joint->FirstChildElement("limit");
            if (limit == nullptr) {
                return result;
            }

            double lower = 0.0;
            double upper = 0.0;
            double velocity = 0.0;
            double effort = 0.0;
            const bool has_lower = optional_attribute(limit, "lower", lower);
            const bool has_upper = optional_attribute(limit, "upper", upper);
            const bool has_velocity = optional_attribute(limit, "velocity", velocity);
            const bool has_effort = optional_attribute(limit, "effort", effort);

            if (has_lower != has_upper) {
                throw std::invalid_argument(
                    "URDF joint position limits require both lower and upper");
            }
            if ((has_lower || has_velocity || has_effort) && !scalar_joint_type(type)) {
                throw std::invalid_argument(
                    "URDF position, velocity, and effort limits require a scalar joint");
            }
            if (type == "continuous" && has_lower) {
                throw std::invalid_argument("URDF continuous joints cannot have position limits");
            }
            if (has_lower && lower > upper) {
                throw std::invalid_argument("URDF joint lower limit exceeds its upper limit");
            }
            if (has_velocity && velocity < 0.0) {
                throw std::invalid_argument("URDF joint velocity limit must be non-negative");
            }
            if (has_effort && effort < 0.0) {
                throw std::invalid_argument("URDF joint effort limit must be non-negative");
            }

            result.has_position_limits = has_lower;
            result.position_lower = lower;
            result.position_upper = upper;
            result.has_velocity_limit = has_velocity;
            result.velocity = velocity;
            result.has_effort_limit = has_effort;
            result.effort = effort;
            return result;
        }

        void joint_dynamics(const XMLElement* joint, JointInfo<double>& info)
        {
            const XMLElement* dynamics = joint->FirstChildElement("dynamics");
            if (dynamics == nullptr) {
                return;
            }

            double damping = 0.0;
            double friction = 0.0;
            info.has_damping = optional_attribute(dynamics, "damping", damping);
            info.has_friction = optional_attribute(dynamics, "friction", friction);
            if (info.has_damping && damping < 0.0) {
                throw std::invalid_argument("URDF joint damping must be non-negative");
            }
            if (info.has_friction && friction < 0.0) {
                throw std::invalid_argument("URDF joint friction must be non-negative");
            }
            info.damping = damping;
            info.friction = friction;
        }

        struct JointRecord
        {
            std::string name;
            std::string parent;
            std::string child;
            std::string type;
            SE3<double> origin;
            Vec3<double> axis { 1.0, 0.0, 0.0 };
            JointInfo<double> info;
            // Set when the joint carries a <mimic> tag and the options ask for
            // it to be enforced.
            std::string mimic_joint;
            double mimic_multiplier { 1.0 };
            double mimic_offset { 0.0 };
        };

        JointModel<double> joint_model(const JointRecord& joint)
        {
            if (joint.type == "fixed") {
                return JointModel<double>::fixed();
            }
            if (joint.type == "revolute") {
                return JointModel<double>::revolute(joint.axis);
            }
            if (joint.type == "continuous") {
                return JointModel<double>::continuous_rotation(joint.axis);
            }
            if (joint.type == "prismatic") {
                return JointModel<double>::prismatic(joint.axis);
            }
            if (joint.type == "planar") {
                return JointModel<double>::se2(joint.axis);
            }
            if (joint.type == "spherical") {
                return JointModel<double>::so3();
            }
            if (joint.type == "floating") {
                return JointModel<double>::se3();
            }
            throw std::invalid_argument("Unsupported URDF joint type: " + joint.type);
        }

    } // namespace

    Model<double> parse(std::string_view xml, const UrdfOptions& options)
    {
        tinyxml2::XMLDocument document;
        const auto status = document.Parse(xml.data(), xml.size());
        if (status != tinyxml2::XML_SUCCESS) {
            throw std::invalid_argument(
                std::string("Could not parse URDF XML: ") + document.ErrorStr());
        }

        const XMLElement* robot = document.FirstChildElement("robot");
        if (robot == nullptr) {
            throw std::invalid_argument("URDF is missing its robot element");
        }

        std::vector<LinkRecord> links;
        std::unordered_map<std::string, int> link_index;
        for (const XMLElement* link = robot->FirstChildElement("link"); link != nullptr;
            link = link->NextSiblingElement("link")) {
            const char* name = link->Attribute("name");
            if (name == nullptr || *name == '\0') {
                throw std::invalid_argument("URDF link is missing its name");
            }
            if (!link_index.emplace(name, static_cast<int>(links.size())).second) {
                throw std::invalid_argument(std::string("Duplicate URDF link: ") + name);
            }
            LinkRecord record { name, link_inertia(link), { } };
            append_link_frames(record, link, options);
            links.push_back(std::move(record));
        }
        if (links.empty()) {
            throw std::invalid_argument("URDF contains no links");
        }

        std::vector<JointRecord> joints;
        std::vector<bool> is_child(links.size(), false);
        std::unordered_map<std::string, int> joint_index;
        for (const XMLElement* joint = robot->FirstChildElement("joint"); joint != nullptr;
            joint = joint->NextSiblingElement("joint")) {
            JointRecord record;
            const char* name = joint->Attribute("name");
            const char* type = joint->Attribute("type");
            const XMLElement* parent = joint->FirstChildElement("parent");
            const XMLElement* child = joint->FirstChildElement("child");
            if (name == nullptr || type == nullptr || parent == nullptr || child == nullptr) {
                throw std::invalid_argument("URDF joint is missing name, type, parent, or child");
            }
            if (*name == '\0' || *type == '\0') {
                throw std::invalid_argument("URDF joint name and type must not be empty");
            }
            record.name = name;
            record.type = type;
            if (!joint_index.emplace(record.name, static_cast<int>(joints.size())).second) {
                throw std::invalid_argument("Duplicate URDF joint: " + record.name);
            }
            const char* parent_name = parent->Attribute("link");
            const char* child_name = child->Attribute("link");
            if (parent_name == nullptr || child_name == nullptr || *parent_name == '\0'
                || *child_name == '\0') {
                throw std::invalid_argument("URDF joint parent/child is missing a link name");
            }
            record.parent = parent_name;
            record.child = child_name;
            if (link_index.find(record.parent) == link_index.end()
                || link_index.find(record.child) == link_index.end()) {
                throw std::invalid_argument("URDF joint references an unknown link");
            }
            if (record.parent == record.child) {
                throw std::invalid_argument("URDF joint cannot connect a link to itself");
            }
            const int child_index = link_index.at(record.child);
            if (is_child[child_index]) {
                throw std::invalid_argument(
                    "URDF link has multiple parent joints: " + record.child);
            }
            record.origin = origin_pose(joint->FirstChildElement("origin"));
            const bool has_scalar_axis = scalar_joint_type(record.type);
            const bool has_planar_axis = record.type == "planar";
            record.axis = vector_attribute(joint->FirstChildElement("axis"), "xyz",
                has_scalar_axis || has_planar_axis ? Vec3<double> { 1.0, 0.0, 0.0 }
                                                   : Vec3<double> { })
                              .normalized();
            if (record.axis.squared_norm() == 0.0 && (has_scalar_axis || has_planar_axis)) {
                throw std::invalid_argument("Non-fixed URDF joint has a zero axis");
            }
            record.info.name = record.name;
            record.info.limits = joint_limits(joint, record.type);
            if (record.type != "fixed") { // a fixed joint has no motion to damp: not read
                joint_dynamics(joint, record.info);
            }
            if (const auto* mimic = joint->FirstChildElement("mimic")) {
                if (!options.allow_mimic_joints && !options.constrain_mimic_joints) {
                    throw std::invalid_argument(
                        "URDF mimic joints require the allow_mimic_joints or "
                        "constrain_mimic_joints option");
                }
                if (options.constrain_mimic_joints) {
                    if (!scalar_joint_type(record.type)) {
                        throw std::invalid_argument(
                            "URDF mimic joints must be revolute, continuous, or prismatic");
                    }
                    const char* source = mimic->Attribute("joint");
                    if (source == nullptr || *source == '\0') {
                        throw std::invalid_argument("URDF mimic tag has no joint attribute");
                    }
                    record.mimic_joint = source;
                    optional_attribute(mimic, "multiplier", record.mimic_multiplier);
                    optional_attribute(mimic, "offset", record.mimic_offset);
                }
            }
            is_child[child_index] = true;
            joints.push_back(std::move(record));
        }

        for (const JointRecord& joint : joints) {
            if (joint.mimic_joint.empty()) {
                continue;
            }
            const auto source = joint_index.find(joint.mimic_joint);
            if (source == joint_index.end() || joint.mimic_joint == joint.name
                || !scalar_joint_type(joints[source->second].type)) {
                throw std::invalid_argument(
                    "URDF mimic joint " + joint.name + " has an invalid source joint");
            }
        }

        int root = -1;
        for (int i = 0; i < static_cast<int>(links.size()); ++i) {
            if (!is_child[i]) {
                if (root >= 0) {
                    throw std::invalid_argument("URDF contains multiple root links");
                }
                root = i;
            }
        }
        if (root < 0) {
            throw std::invalid_argument("URDF contains no root link");
        }

        struct Component
        {
            int anchor_link { -1 };
            SpatialInertia<double> inertia;
        };

        std::vector<Component> components;
        std::vector<int> component_of(links.size(), -1);
        std::vector<SE3<double>> link_to_component(links.size(), SE3<double>::identity());

        struct FixedNeighbor
        {
            int link;
            // Transform from the neighbor link frame into the current link frame.
            SE3<double> neighbor_to_current;
        };
        std::vector<std::vector<FixedNeighbor>> fixed_neighbors(links.size());
        if (options.merge_fixed_joints) {
            for (const JointRecord& joint : joints) {
                if (joint.type != "fixed") {
                    continue;
                }
                const int parent = link_index.at(joint.parent);
                const int child = link_index.at(joint.child);
                fixed_neighbors[parent].push_back({ child, joint.origin });
                fixed_neighbors[child].push_back({ parent, joint.origin.inverse() });
            }
        }

        // Discover fixed-connected components independently of XML link order.
        // Some URDF generators emit a fixed child link before the dynamic link
        // that anchors that component; a directed traversal from each link
        // would otherwise create a false disconnected-graph error.
        const auto discover_component = [&](int anchor, int component) {
            std::vector<int> pending { anchor };
            component_of[anchor] = component;
            link_to_component[anchor] = SE3<double>::identity();
            while (!pending.empty()) {
                const int link = pending.back();
                pending.pop_back();
                components[component].inertia = combine_inertia(components[component].inertia,
                    transform_inertia(links[link].inertia, link_to_component[link]));
                for (const FixedNeighbor& neighbor : fixed_neighbors[link]) {
                    if (component_of[neighbor.link] >= 0) {
                        continue;
                    }
                    component_of[neighbor.link] = component;
                    link_to_component[neighbor.link]
                        = link_to_component[link] * neighbor.neighbor_to_current;
                    pending.push_back(neighbor.link);
                }
            }
        };

        components.push_back({ root, { } });
        discover_component(root, 0);
        for (int link = 0; link < static_cast<int>(links.size()); ++link) {
            if (component_of[link] >= 0) {
                continue;
            }
            const int component = static_cast<int>(components.size());
            components.push_back({ link, { } });
            discover_component(link, component);
        }

        std::vector<int> incoming_joint(components.size(), -1);
        for (int i = 0; i < static_cast<int>(joints.size()); ++i) {
            const int parent_link = link_index.at(joints[i].parent);
            const int child_link = link_index.at(joints[i].child);
            const int parent_component = component_of[parent_link];
            const int child_component = component_of[child_link];
            if (parent_component == child_component) {
                continue;
            }
            if (incoming_joint[child_component] >= 0) {
                throw std::invalid_argument("URDF component graph has multiple parent joints");
            }
            incoming_joint[child_component] = i;
        }

        // A component's body frame must be the frame of the link its incoming
        // joint names as child: the joint's axis and rotation centre live in
        // that frame. Discovery anchors a component at whichever member comes
        // first in the XML, which for a fixed decoration link declared before
        // the joint's own child would move the rotation axis to the wrong
        // point (and shift the merged inertia's frame with it). Re-anchor such
        // components at the incoming joint's child.
        for (int component = 0; component < static_cast<int>(components.size()); ++component) {
            if (incoming_joint[component] < 0) {
                continue;
            }
            const int child_link = link_index.at(joints[incoming_joint[component]].child);
            if (components[component].anchor_link == child_link) {
                continue;
            }
            components[component].anchor_link = child_link;
            components[component].inertia = { };
            std::vector<int> pending { child_link };
            std::vector<bool> visited(links.size(), false);
            visited[child_link] = true;
            link_to_component[child_link] = SE3<double>::identity();
            while (!pending.empty()) {
                const int link = pending.back();
                pending.pop_back();
                components[component].inertia = combine_inertia(components[component].inertia,
                    transform_inertia(links[link].inertia, link_to_component[link]));
                for (const FixedNeighbor& neighbor : fixed_neighbors[link]) {
                    if (visited[neighbor.link] || component_of[neighbor.link] != component) {
                        continue;
                    }
                    visited[neighbor.link] = true;
                    link_to_component[neighbor.link]
                        = link_to_component[link] * neighbor.neighbor_to_current;
                    pending.push_back(neighbor.link);
                }
            }
        }

        // A floating joint out of the root's component (the root link itself, or with merged
        // fixed joints a link fixed to it) already frees the base.
        bool has_explicit_root_floating_joint = false;
        for (const JointRecord& joint : joints) {
            if (joint.type == "floating"
                && component_of[link_index.at(joint.parent)] == component_of[root]) {
                has_explicit_root_floating_joint = true;
                break;
            }
        }

        Model<double> result;
        std::vector<int> component_body(components.size(), -1);
        int root_body = -1;
        if (options.free_floating_base && !has_explicit_root_floating_joint) {
            std::string universe_name = "universe";
            while (link_index.find(universe_name) != link_index.end()) {
                universe_name += "#";
            }
            const int universe = result.add_root(std::move(universe_name));
            JointInfo<double> floating_base_info;
            // Match the conventional name used by the corresponding
            // free-flyer model in comparison backends.
            floating_base_info.name = "root_joint";
            root_body = result.add_body(links[root].name, universe, JointModel<double>::se3(),
                SE3<double>::identity(), components[component_of[root]].inertia,
                std::move(floating_base_info));
        } else {
            root_body = result.add_root(links[root].name, components[component_of[root]].inertia);
        }
        component_body[component_of[root]] = root_body;

        std::unordered_set<std::string> used_frame_names;
        for (const LinkRecord& link : links) {
            used_frame_names.emplace(link.name);
        }

        std::size_t added_components = 1;
        while (added_components < components.size()) {
            bool progress = false;
            // A joint whose parent is in but whose mimic source is not: if nothing else can be
            // added, the source is its descendant or the mimic joints form a cycle.
            const JointRecord* waiting_on_mimic = nullptr;
            for (int component = 0; component < static_cast<int>(components.size()); ++component) {
                if (component_body[component] >= 0 || incoming_joint[component] < 0) {
                    continue;
                }
                const JointRecord& joint = joints[incoming_joint[component]];
                const int parent_link = link_index.at(joint.parent);
                const int parent_component = component_of[parent_link];
                if (component_body[parent_component] < 0) {
                    continue;
                }

                // joint.origin places the joint's XML child link relative to its
                // parent link. The body is anchored at that child link (see the
                // re-anchoring above), so link_to_component[child] is the
                // identity; the general form stays correct regardless.
                const int incoming_child_link = link_index.at(joint.child);
                const SE3<double> child_to_parent = link_to_component[parent_link] * joint.origin
                    * link_to_component[incoming_child_link].inverse();
                int mimic_source_body = -1;
                if (!joint.mimic_joint.empty()) {
                    const JointRecord& source = joints[joint_index.at(joint.mimic_joint)];
                    mimic_source_body = component_body[component_of[link_index.at(source.child)]];
                    if (mimic_source_body < 0) {
                        // The source joint's body is added first (a mimic body needs it).
                        waiting_on_mimic = &joint;
                        continue;
                    }
                }
                const std::string& body_name = links[components[component].anchor_link].name;
                const int body = mimic_source_body >= 0
                    ? result.add_mimic_body(body_name, component_body[parent_component],
                          joint_model(joint), child_to_parent, mimic_source_body,
                          joint.mimic_multiplier, joint.mimic_offset, components[component].inertia,
                          joint.info)
                    : result.add_body(body_name, component_body[parent_component],
                          joint_model(joint), child_to_parent, components[component].inertia,
                          joint.info);
                component_body[component] = body;
                ++added_components;
                progress = true;

                for (int link = 0; link < static_cast<int>(links.size()); ++link) {
                    if (component_of[link] != component) {
                        continue;
                    }
                    if (link != components[component].anchor_link) {
                        result.add_frame(links[link].name, body, link_to_component[link]);
                    }
                    for (const LinkFrameRecord& frame : links[link].frames) {
                        const SE3<double> frame_to_body
                            = link_to_component[link] * frame.frame_to_link;
                        result.add_frame(
                            unique_frame_name(frame.name, used_frame_names), body, frame_to_body);
                    }
                }
            }
            if (!progress && waiting_on_mimic != nullptr) {
                throw std::invalid_argument("URDF mimic joint " + waiting_on_mimic->name
                    + " follows joint " + waiting_on_mimic->mimic_joint
                    + ", which is its descendant or follows it in turn: a mimic joint's source "
                      "must come before it in the tree");
            }
            if (!progress) {
                throw std::invalid_argument("URDF joint graph is disconnected or cyclic");
            }
        }

        // The root component is added before the loop above, so it needs the
        // same attached-frame treatment as every other component.
        for (int link = 0; link < static_cast<int>(links.size()); ++link) {
            if (component_of[link] != component_of[root]) {
                continue;
            }
            if (link != root) {
                result.add_frame(links[link].name, root_body, link_to_component[link]);
            }
            for (const LinkFrameRecord& frame : links[link].frames) {
                const SE3<double> frame_to_body = link_to_component[link] * frame.frame_to_link;
                result.add_frame(
                    unique_frame_name(frame.name, used_frame_names), root_body, frame_to_body);
            }
        }
        if (options.check_inertia) {
            double total_m = 0.0;
            for (const SpatialInertia<double>& inert : result.inertia()) {
                total_m += inert.mass;
            }
            if (!(total_m > 0.0)) {
                throw std::invalid_argument(
                    "URDF model has zero total mass; set check_inertia=false to load a massless "
                    "kinematics-only model");
            }
            check_joint_space_inertia(result);
        }
        return result;
    }

    Model<double> load_file(const std::string& path, const UrdfOptions& options)
    {
        constexpr std::uintmax_t max_file_bytes = std::uintmax_t(64) << 20;
        std::error_code error;
        if (!std::filesystem::is_regular_file(path, error) || error) {
            throw std::runtime_error("Could not open URDF file (not a regular file): " + path);
        }
        const std::uintmax_t size = std::filesystem::file_size(path, error);
        if (error || size > max_file_bytes) {
            throw std::runtime_error("URDF file is too large (over 64 MiB): " + path);
        }
        std::ifstream stream(path, std::ios::binary);
        if (!stream) {
            throw std::runtime_error("Could not open URDF file: " + path);
        }
        std::string contents;
        contents.reserve(static_cast<std::size_t>(size));
        std::array<char, 65536> buffer { };
        while (stream.read(buffer.data(), static_cast<std::streamsize>(buffer.size()))
            || stream.gcount() > 0) {
            const auto got = static_cast<std::size_t>(stream.gcount());
            if (contents.size() + got > max_file_bytes) {
                throw std::runtime_error("URDF file is too large (over 64 MiB): " + path);
            }
            contents.append(buffer.data(), got);
        }
        if (stream.bad()) {
            throw std::runtime_error("Could not read URDF file: " + path);
        }
        return parse(contents, options);
    }

} // namespace articulus::urdf
