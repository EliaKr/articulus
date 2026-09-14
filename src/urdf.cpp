#include <articulus/io/urdf.hpp>

#include <tinyxml2.h>

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace articulus::urdf {
    namespace {

        using tinyxml2::XMLElement;

        double attribute_or(const XMLElement* element, const char* name, double fallback)
        {
            double value = fallback;
            if (element != nullptr && element->QueryDoubleAttribute(name, &value) != tinyxml2::XML_SUCCESS) {
                return fallback;
            }
            return value;
        }

        Vec3<double> vector_attribute(const XMLElement* element, const char* name, Vec3<double> fallback)
        {
            if (element == nullptr) {
                return fallback;
            }
            const char* text = element->Attribute(name);
            if (text == nullptr) {
                return fallback;
            }
            std::istringstream stream(text);
            Vec3<double> result;
            if (!(stream >> result.x >> result.y >> result.z)) {
                throw std::runtime_error(std::string("Malformed URDF vector attribute: ") + name);
            }
            return result;
        }

        SE3<double> origin_pose(const XMLElement* element)
        {
            if (element == nullptr) {
                return SE3<double>::identity();
            }
            const Vec3<double> xyz = vector_attribute(element, "xyz", {});
            const Vec3<double> rpy = vector_attribute(element, "rpy", {});
            const Mat3<double> rotation = Mat3<double>::rotation_z(rpy.z)
                * Mat3<double>::rotation_y(rpy.y)
                * Mat3<double>::rotation_x(rpy.x);
            return {SO3<double>(rotation), xyz};
        }

        SpatialInertia<double> link_inertia(const XMLElement* link)
        {
            const XMLElement* inertial = link->FirstChildElement("inertial");
            if (inertial == nullptr) {
                return {};
            }

            const XMLElement* mass_element = inertial->FirstChildElement("mass");
            const XMLElement* inertia_element = inertial->FirstChildElement("inertia");
            const double mass = attribute_or(mass_element, "value", 0.0);
            if (inertia_element == nullptr) {
                throw std::runtime_error("URDF inertial element is missing its inertia tensor");
            }

            const Mat3<double> inertia_inertial(
                attribute_or(inertia_element, "ixx", 0.0),
                attribute_or(inertia_element, "ixy", 0.0),
                attribute_or(inertia_element, "ixz", 0.0),
                attribute_or(inertia_element, "ixy", 0.0),
                attribute_or(inertia_element, "iyy", 0.0),
                attribute_or(inertia_element, "iyz", 0.0),
                attribute_or(inertia_element, "ixz", 0.0),
                attribute_or(inertia_element, "iyz", 0.0),
                attribute_or(inertia_element, "izz", 0.0));
            const SE3<double> inertial_origin = origin_pose(inertial->FirstChildElement("origin"));
            const Mat3<double> rotation = inertial_origin.rotation.matrix();
            const Mat3<double> inertia_link = rotation * inertia_inertial * rotation.transpose();
            return SpatialInertia<double>::from_com(mass, inertial_origin.translation, inertia_link);
        }

        struct LinkRecord {
            std::string name;
            SpatialInertia<double> inertia;
        };

        struct JointRecord {
            std::string name;
            std::string parent;
            std::string child;
            std::string type;
            SE3<double> origin;
            Vec3<double> axis{1.0, 0.0, 0.0};
        };

        JointType joint_type(const JointRecord& joint)
        {
            if (joint.type == "fixed") {
                return JointType::Fixed;
            }
            if (joint.type == "revolute" || joint.type == "continuous") {
                return JointType::Revolute;
            }
            if (joint.type == "prismatic") {
                return JointType::Prismatic;
            }
            if (joint.type == "spherical") {
                return JointType::Spherical;
            }
            if (joint.type == "floating") {
                return JointType::Free;
            }
            throw std::runtime_error("Unsupported URDF joint type: " + joint.type);
        }

    } // namespace

    Model<double> parse(std::string_view xml)
    {
        tinyxml2::XMLDocument document;
        const auto status = document.Parse(xml.data(), xml.size());
        if (status != tinyxml2::XML_SUCCESS) {
            throw std::runtime_error(std::string("Could not parse URDF XML: ") + document.ErrorStr());
        }

        const XMLElement* robot = document.FirstChildElement("robot");
        if (robot == nullptr) {
            throw std::runtime_error("URDF is missing its robot element");
        }

        std::vector<LinkRecord> links;
        std::unordered_map<std::string, int> link_index;
        for (const XMLElement* link = robot->FirstChildElement("link");
            link != nullptr;
            link = link->NextSiblingElement("link")) {
            const char* name = link->Attribute("name");
            if (name == nullptr || *name == '\0') {
                throw std::runtime_error("URDF link is missing its name");
            }
            if (!link_index.emplace(name, static_cast<int>(links.size())).second) {
                throw std::runtime_error(std::string("Duplicate URDF link: ") + name);
            }
            links.push_back({name, link_inertia(link)});
        }
        if (links.empty()) {
            throw std::runtime_error("URDF contains no links");
        }

        std::vector<JointRecord> joints;
        std::vector<bool> is_child(links.size(), false);
        for (const XMLElement* joint = robot->FirstChildElement("joint");
            joint != nullptr;
            joint = joint->NextSiblingElement("joint")) {
            JointRecord record;
            const char* name = joint->Attribute("name");
            const char* type = joint->Attribute("type");
            const XMLElement* parent = joint->FirstChildElement("parent");
            const XMLElement* child = joint->FirstChildElement("child");
            if (name == nullptr || type == nullptr || parent == nullptr || child == nullptr) {
                throw std::runtime_error("URDF joint is missing name, type, parent, or child");
            }
            record.name = name;
            record.type = type;
            const char* parent_name = parent->Attribute("link");
            const char* child_name = child->Attribute("link");
            if (parent_name == nullptr || child_name == nullptr) {
                throw std::runtime_error("URDF joint parent/child is missing a link name");
            }
            record.parent = parent_name;
            record.child = child_name;
            if (link_index.find(record.parent) == link_index.end()
                || link_index.find(record.child) == link_index.end()) {
                throw std::runtime_error("URDF joint references an unknown link");
            }
            record.origin = origin_pose(joint->FirstChildElement("origin"));
            const bool has_scalar_axis = record.type == "revolute"
                || record.type == "continuous" || record.type == "prismatic";
            record.axis = vector_attribute(
                joint->FirstChildElement("axis"), "xyz",
                has_scalar_axis ? Vec3<double>{1.0, 0.0, 0.0} : Vec3<double>{})
                              .normalized();
            if (record.axis.squared_norm() == 0.0 && has_scalar_axis) {
                throw std::runtime_error("Non-fixed URDF joint has a zero axis");
            }
            is_child[link_index.at(record.child)] = true;
            joints.push_back(std::move(record));
        }

        int root = -1;
        for (int i = 0; i < static_cast<int>(links.size()); ++i) {
            if (!is_child[i]) {
                if (root >= 0) {
                    throw std::runtime_error("URDF contains multiple root links");
                }
                root = i;
            }
        }
        if (root < 0) {
            throw std::runtime_error("URDF contains no root link");
        }

        Model<double> result;
        result.add_root(links[root].name, links[root].inertia);
        std::unordered_map<std::string, int> body_index;
        body_index.emplace(links[root].name, 0);

        std::vector<bool> added(joints.size(), false);
        std::size_t added_count = 0;
        while (added_count < joints.size()) {
            bool progress = false;
            for (std::size_t i = 0; i < joints.size(); ++i) {
                if (added[i] || body_index.find(joints[i].parent) == body_index.end()) {
                    continue;
                }
                const JointRecord& joint = joints[i];
                const int index = result.add_body(
                    joint.child,
                    body_index.at(joint.parent),
                    joint_type(joint),
                    joint.origin,
                    joint.axis,
                    links[link_index.at(joint.child)].inertia);
                body_index.emplace(joint.child, index);
                added[i] = true;
                ++added_count;
                progress = true;
            }
            if (!progress) {
                throw std::runtime_error("URDF joint graph is disconnected or cyclic");
            }
        }

        if (body_index.size() != links.size()) {
            throw std::runtime_error("URDF contains a link not connected to the root");
        }
        return result;
    }

    Model<double> load_file(const std::string& path)
    {
        std::ifstream stream(path);
        if (!stream) {
            throw std::runtime_error("Could not open URDF file: " + path);
        }
        std::ostringstream contents;
        contents << stream.rdbuf();
        return parse(contents.str());
    }

} // namespace articulus::urdf
