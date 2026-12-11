#include <articulus/algorithm/configuration.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/viz/geometry.hpp>
#include <articulus/viz/viewer.hpp>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::viz_viewer {

    namespace {

        articulus::Model<double> make_two_link_arm()
        {
            articulus::Model<double> model;
            model.add_root();
            const auto inertia = articulus::SpatialInertia<double>::from_com(
                1.0, {0.0, 0.0, 0.1}, articulus::Mat3<double>::identity() * 0.02);
            model.add_body("base_link", 0, articulus::JointModel<double>::revolute({0.0, 0.0, 1.0}),
                articulus::SE3<double>::identity(), inertia);
            articulus::SE3<double> offset = articulus::SE3<double>::identity();
            offset.translation = {0.0, 0.0, 0.3};
            model.add_body("tip_link", 1, articulus::JointModel<double>::revolute({0.0, 1.0, 0.0}),
                offset, inertia);
            return model;
        }

        std::string http_get(int port, const std::string& path)
        {
            const int fd = socket(AF_INET, SOCK_STREAM, 0);
            expect(fd >= 0, "socket() succeeded");
            sockaddr_in address{};
            address.sin_family = AF_INET;
            address.sin_port = htons(static_cast<std::uint16_t>(port));
            address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            std::string reply;
            if (connect(fd, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == 0) {
                const std::string request = "GET " + path + " HTTP/1.1\r\nHost: localhost:"
                    + std::to_string(port) + "\r\nConnection: close\r\n\r\n";
                const ssize_t sent = write(fd, request.data(), request.size());
                if (sent == static_cast<ssize_t>(request.size())) {
                    char buffer[4096];
                    ssize_t count = 0;
                    while ((count = read(fd, buffer, sizeof(buffer))) > 0) {
                        reply.append(buffer, static_cast<std::size_t>(count));
                    }
                }
            }
            close(fd);
            return reply;
        }

        struct TempDir {
            std::filesystem::path path;
            explicit TempDir(const std::string& name) : path(std::filesystem::temp_directory_path()
                                                            / (name + "_" + std::to_string(static_cast<long>(getpid()))))
            {
                std::filesystem::create_directories(path);
            }
            ~TempDir()
            {
                std::error_code ec;
                std::filesystem::remove_all(path, ec);
            }
        };

        void test_urdf_visual_and_collision_geometry()
        {
            TempDir dir("articulus_viz_test_geom");
            const std::filesystem::path mesh_file = dir.path / "link.stl";
            {
                std::ofstream out(mesh_file, std::ios::binary);
                out << "solid link\nendsolid link\n";
            }
            const std::filesystem::path urdf_file = dir.path / "robot.urdf";
            {
                std::ofstream out(urdf_file);
                out << R"(<?xml version="1.0"?>
<robot name="test_viz">
  <material name="blue"><color rgba="0.1 0.2 0.8 1.0"/></material>
  <link name="base_link">
    <visual>
      <origin xyz="0.1 0.2 0.3" rpy="0 0 0"/>
      <geometry><box size="0.4 0.5 0.6"/></geometry>
      <material name="blue"/>
    </visual>
    <visual>
      <origin xyz="0 0 0.1" rpy="0 0 0"/>
      <geometry><cylinder radius="0.05" length="0.25"/></geometry>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><sphere radius="0.15"/></geometry>
    </collision>
  </link>
  <link name="tip_link">
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="link.stl" scale="2 2 2"/></geometry>
    </visual>
  </link>
  <link name="unmatched_link">
    <visual><geometry><box size="1 1 1"/></geometry></visual>
  </link>
</robot>
)";
            }

            const articulus::Model<double> model = make_two_link_arm();
            const auto visuals = articulus::viz::load_urdf_visual_geometry(urdf_file.string(), model);
            expect(visuals.size() == 2, "matched 2 visual links (skipped unmatched_link)");

            expect(visuals[0].name == "base_link", "first link name");
            expect(visuals[0].shapes.size() == 2, "base_link has 2 visual shapes");
            const auto& box = visuals[0].shapes[0];
            expect(box.kind == articulus::viz::ShapeKind::Box, "box kind");
            expect_near(box.box_size.x, 0.4, 1e-12, "box x");
            expect_near(box.box_size.y, 0.5, 1e-12, "box y");
            expect_near(box.box_size.z, 0.6, 1e-12, "box z");
            expect_near(box.origin.translation.x, 0.1, 1e-12, "box origin x");
            expect_near(box.origin.translation.z, 0.3, 1e-12, "box origin z");
            expect(box.has_color, "box resolved material color");
            expect_near(box.color[2], 0.8, 1e-12, "box blue channel");

            const auto& cyl = visuals[0].shapes[1];
            expect(cyl.kind == articulus::viz::ShapeKind::Cylinder, "cylinder kind");
            expect_near(cyl.radius, 0.05, 1e-12, "cylinder radius");
            expect_near(cyl.length, 0.25, 1e-12, "cylinder length");

            expect(visuals[1].name == "tip_link", "second link name");
            expect(visuals[1].shapes.size() == 1, "tip_link has 1 visual shape");
            const auto& mesh = visuals[1].shapes[0];
            expect(mesh.kind == articulus::viz::ShapeKind::Mesh, "mesh kind");
            expect(std::filesystem::equivalent(mesh.mesh_path, mesh_file), "mesh path resolved");
            expect_near(mesh.mesh_scale.x, 2.0, 1e-12, "mesh scale");

            const auto collisions
                = articulus::viz::load_urdf_collision_geometry(urdf_file.string(), model);
            expect(collisions.size() == 1, "matched 1 collision link");
            expect(collisions[0].shapes.size() == 1, "base_link has 1 collision shape");
            expect(collisions[0].shapes[0].kind == articulus::viz::ShapeKind::Sphere,
                "collision sphere kind");
            expect_near(collisions[0].shapes[0].radius, 0.15, 1e-12, "collision sphere radius");
            expect(!collisions[0].shapes[0].has_color, "collision shape has no color");
        }

        void test_viewer_multi_model_objects_and_updates()
        {
            const articulus::Model<double> model = make_two_link_arm();
            articulus::viz::ViewerScene scene;

            articulus::viz::ViewerModel left;
            left.name = "left";
            left.model = model;
            scene.models.push_back(left);

            articulus::viz::ViewerModel right;
            right.name = "right";
            right.model = model;
            right.pose.translation = {0.0, -0.5, 0.0};
            scene.models.push_back(right);

            articulus::viz::ViewerObject box;
            box.name = "table";
            articulus::viz::VisualShape shape;
            shape.kind = articulus::viz::ShapeKind::Box;
            shape.box_size = {0.4, 0.3, 0.2};
            shape.has_color = true;
            shape.color = {0.8, 0.2, 0.1, 1.0};
            box.shapes.push_back(shape);
            scene.objects.push_back(box);

            articulus::viz::ViewerOptions options;
            options.port = 0;
            articulus::viz::Viewer viewer(scene, options);

            expect(viewer.model_count() == 2, "two models registered");
            expect(viewer.object_count() == 1, "one scene object registered");
            expect(viewer.port() > 0, "ephemeral port assigned");
            expect(viewer.url().find("http://") == 0, "loopback URL formatted");
            expect(viewer.connected_clients() == 0, "no clients initially");
            expect(viewer.loaded_clients() == 0, "no loaded clients initially");
            expect(!viewer.wait_until_loaded(0.05), "wait_until_loaded times out with no tab");

            std::vector<double> q(static_cast<std::size_t>(model.nq()), 0.0);
            articulus::neutral(model, q.data());
            q[0] = 0.25;
            q[1] = -0.35;

            viewer.update(q.data());
            viewer.update_model(1, q.data());

            articulus::Workspace<double> ws(model);
            std::vector<articulus::SE3<double>> poses(
                static_cast<std::size_t>(model.num_bodies()), articulus::SE3<double>::identity());
            articulus::forward_kinematics(model, ws, q.data(), poses.data());
            viewer.update_poses(poses);
            viewer.update_model_poses(1, poses);

            articulus::SE3<double> shifted = articulus::SE3<double>::identity();
            shifted.translation = {1.0, 0.5, 0.0};
            viewer.update_model_pose(0, shifted);
            viewer.update_object_pose(0, shifted);

            // Batched Update chaining & apply
            articulus::viz::Viewer::Update batch;
            batch.model(0, q).model_poses(1, poses).model_pose(1, shifted).object_pose(0, shifted);
            viewer.apply(batch);

            // Invalid inputs rejected cleanly
            expect_throws([&] { viewer.update_model(5, q.data()); }, "out-of-range model index");
            expect_throws(
                [&] { viewer.update_object_pose(3, shifted); }, "out-of-range object index");
            expect_throws(
                [&] { viewer.update_model_poses(0, std::vector<articulus::SE3<double>>(1)); },
                "wrong body_poses count");
            expect_throws(
                [&] {
                    articulus::viz::Viewer::Update bad;
                    bad.model(0, std::vector<double>(1, 0.0));
                    viewer.apply(bad);
                },
                "wrong q size in Update::model");
            expect_throws(
                [&] {
                    articulus::viz::Viewer::Update bad;
                    bad.model(9, q);
                    viewer.apply(bad);
                },
                "out-of-range model in Update");
        }

        void test_viewer_http_endpoints_and_cache_headers()
        {
            TempDir dir("articulus_viz_test_http");
            const std::filesystem::path mesh_file = dir.path / "cached_test.stl";
            const std::string stl_payload = "solid cached\nendsolid cached\n";
            {
                std::ofstream out(mesh_file, std::ios::binary);
                out << stl_payload;
            }

            articulus::viz::ViewerScene scene;
            articulus::viz::ViewerModel robot;
            robot.name = "arm";
            robot.model = make_two_link_arm();
            scene.models.push_back(robot);

            articulus::viz::ViewerObject mesh_obj;
            mesh_obj.name = "prop";
            articulus::viz::VisualShape mesh_shape;
            mesh_shape.kind = articulus::viz::ShapeKind::Mesh;
            mesh_shape.mesh_path = mesh_file.string();
            mesh_obj.shapes.push_back(mesh_shape);
            scene.objects.push_back(mesh_obj);

            articulus::viz::ViewerOptions options;
            options.port = 0;
            const articulus::viz::Viewer viewer(scene, options);

            const std::string page = http_get(viewer.port(), "/");
            expect(page.find("200 OK") != std::string::npos, "GET / returns 200 OK");
            expect(page.find("</html>") != std::string::npos, "GET / serves complete HTML");

            const std::string logo = http_get(viewer.port(), "/logo.png");
            expect(logo.find("200 OK") != std::string::npos, "GET /logo.png returns 200 OK");
            expect(logo.find("PNG") != std::string::npos, "GET /logo.png serves PNG");

            const std::string unversioned = http_get(viewer.port(), "/mesh/cached_test.stl");
            expect(unversioned.find("200 OK") != std::string::npos, "GET /mesh/ returns 200 OK");
            expect(unversioned.find("Cache-Control: no-cache") != std::string::npos,
                "unversioned mesh has Cache-Control: no-cache");
            expect(unversioned.find(stl_payload) != std::string::npos, "mesh body matches");

            const std::string versioned = http_get(viewer.port(), "/mesh/cached_test.stl?v=1");
            expect(versioned.find("200 OK") != std::string::npos, "versioned mesh returns 200 OK");
            expect(versioned.find("Cache-Control: public, max-age=31536000, immutable")
                    != std::string::npos,
                "versioned mesh has immutable Cache-Control");

            // Invalid /ready token must not crash or mark any client loaded
            const std::string bad_ready = http_get(viewer.port(), "/ready?token=invalid");
            expect(!bad_ready.empty(), "GET /ready returns HTTP response");
            expect(viewer.loaded_clients() == 0, "invalid /ready token does not mark loaded");
        }

    } // namespace

    TestCases cases()
    {
        return {
            {"urdf_visual_and_collision_geometry", &test_urdf_visual_and_collision_geometry},
            {"multi_model_objects_and_updates", &test_viewer_multi_model_objects_and_updates},
            {"http_endpoints_and_cache_headers", &test_viewer_http_endpoints_and_cache_headers},
        };
    }

} // namespace articulus_test::viz_viewer
