// Tutorial 10: looking at a robot in the browser viewer. Run from the repository root.
// --8<-- [start:open]
#include <articulus/articulus.hpp>
#include <articulus/viz/viewer.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <thread>
#include <vector>

int main()
{
    const char* path = "assets/urdf/go2/go2.urdf";
    articulus::urdf::UrdfOptions urdf_options;
    urdf_options.free_floating_base = true;
    const auto model = articulus::urdf::load_file(path, urdf_options);

    articulus::viz::ViewerOptions options;
    options.port = 0; // any free port
    articulus::viz::Viewer viewer(
        model, articulus::viz::load_urdf_visual_geometry(path, model), options);
    std::printf("open %s\n", viewer.url().c_str());
    // --8<-- [end:open]

    // --8<-- [start:animate]
    std::vector<double> q(model.nq());
    articulus::neutral(model, q.data());
    q[6] = 0.35; // lift the base 35 cm (q[4..6] is its position)
    const auto start = std::chrono::steady_clock::now();
    for (double t = 0.0; t < 30.0;) {
        t = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        for (int leg = 0; leg < 4; ++leg) { // every leg's thigh and calf joints
            q[7 + 3 * leg + 1] = 0.9 + 0.3 * std::sin(2.0 * t + leg);
            q[7 + 3 * leg + 2] = -1.8 + 0.3 * std::sin(2.0 * t + leg);
        }
        viewer.update(q.data()); // cheap: call it every simulation step
        std::this_thread::sleep_for(std::chrono::milliseconds(16));
    }
    // --8<-- [end:animate]
}
