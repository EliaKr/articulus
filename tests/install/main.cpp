// Uses each installed library enough to pull its archive into the link: a missing archive or a
// missing private dependency fails to link, and a page or a model that did not ship fails here.
#include <articulus/articulus.hpp>
#include <articulus/simd.hpp>

#if defined(CONSUMER_HAS_IO)
#include <articulus/io/mjcf.hpp>
#include <articulus/io/urdf.hpp>
#endif
#if defined(CONSUMER_HAS_VIEWER)
#include <articulus/viz/viewer.hpp>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include <cmath>
#include <cstdio>
#include <string>

namespace
{

    int failures = 0;

    void check(bool condition, const char* what)
    {
        if (!condition) {
            std::printf("FAILED: %s\n", what);
            ++failures;
        }
    }

    articulus::Model<double> pendulum()
    {
        articulus::Model<double> model;
        model.add_root();
        const auto inertia = articulus::SpatialInertia<double>::from_com(
            1.0, { 0.5, 0.0, 0.0 }, articulus::Mat3<double>::identity());
        model.add_body("link", 0, articulus::JointModel<double>::revolute({ 0.0, 1.0, 0.0 }),
            articulus::SE3<double>::identity(), inertia);
        return model;
    }

    void check_dynamics()
    {
        const articulus::Model<double> model = pendulum();
        articulus::Workspace<double> workspace(model);
        const double q[] = { 0.3 }, v[] = { 0.2 }, a[] = { 1.5 };
        double tau[1], recovered[1];
        articulus::rnea(model, workspace, q, v, a, tau);
        articulus::aba(model, workspace, q, v, tau, recovered);
        check(std::abs(recovered[0] - a[0]) < 1e-9, "ABA inverts RNEA");
    }

    void check_simd_math()
    {
        // With SLEEF, this is the call that needs the SIMD math helper and the SLEEF archive.
        using Pack = articulus::simd::Pack<double, articulus::simd::native_width_v<double>>;
        const Pack value = articulus::simd::sin(Pack(0.5));
        check(std::abs(value.lane(0) - std::sin(0.5)) < 1e-12, "SIMD sine");
    }

#if defined(CONSUMER_HAS_IO)
    void check_io()
    {
        const articulus::Model<double> model = articulus::urdf::parse(R"(
            <robot name="r">
              <link name="base"/>
              <link name="tip"><inertial><mass value="1"/>
                <inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial></link>
              <joint name="j" type="continuous"><parent link="base"/><child link="tip"/>
                <axis xyz="0 0 1"/></joint>
            </robot>)");
        check(model.nv() == 1, "URDF model dimension");

        const articulus::Model<double> mjcf_model = articulus::mjcf::parse(R"(
            <mujoco model="r">
              <worldbody>
                <body name="tip" pos="0 0 1">
                  <inertial pos="0 0 -0.5" mass="1" diaginertia="1 1 1"/>
                  <joint name="j" type="hinge" axis="0 0 1"/>
                </body>
              </worldbody>
            </mujoco>)");
        check(mjcf_model.nv() == 1, "MJCF model dimension");
    }
#endif

#if defined(CONSUMER_HAS_VIEWER)
    std::string http_get(int port, const std::string& path)
    {
        const int fd = socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in address { };
        address.sin_family = AF_INET;
        address.sin_port = htons(static_cast<std::uint16_t>(port));
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        std::string reply;
        if (connect(fd, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == 0) {
            const std::string request = "GET " + path + " HTTP/1.1\r\nHost: localhost:"
                + std::to_string(port) + "\r\nConnection: close\r\n\r\n";
            if (write(fd, request.data(), request.size()) == static_cast<ssize_t>(request.size())) {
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

    void check_viewer()
    {
        articulus::viz::ViewerOptions options;
        options.port = 0;
        const articulus::viz::Viewer viewer(pendulum(), { }, options);
        const std::string page = http_get(viewer.port(), "/");
        check(page.find("200 OK") != std::string::npos, "viewer serves its page");
        check(page.find("could not find viewer.html") == std::string::npos,
            "viewer page is embedded");
        check(page.find("</html>") != std::string::npos, "viewer page is complete");
        check(http_get(viewer.port(), "/logo.png").find("PNG") != std::string::npos, "viewer logo");
        check(http_get(viewer.port(), "/vendor/three-0.160.0/build/three.module.min.js")
                    .find("Three.js Authors")
                != std::string::npos,
            "viewer serves three.js");
    }
#endif

} // namespace

int main()
{
    check_dynamics();
    check_simd_math();
#if defined(CONSUMER_HAS_IO)
    check_io();
#endif
#if defined(CONSUMER_HAS_VIEWER)
    check_viewer();
#endif
    return failures == 0 ? 0 : 1;
}
