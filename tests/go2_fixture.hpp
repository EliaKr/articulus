#pragma once

#include <array>
#include <string>

namespace articulus_test
{

    inline std::string go2_urdf_path()
    {
        return std::string(ARTICULUS_ASSET_URDF_DIR) + "/go2/go2.urdf";
    }

    inline constexpr std::array<const char*, 29> go2_links = {
        "base",
        "Head_upper",
        "Head_lower",
        "FL_hip",
        "FL_thigh",
        "FL_calf",
        "FL_calflower",
        "FL_calflower1",
        "FL_foot",
        "FR_hip",
        "FR_thigh",
        "FR_calf",
        "FR_calflower",
        "FR_calflower1",
        "FR_foot",
        "RL_hip",
        "RL_thigh",
        "RL_calf",
        "RL_calflower",
        "RL_calflower1",
        "RL_foot",
        "RR_hip",
        "RR_thigh",
        "RR_calf",
        "RR_calflower",
        "RR_calflower1",
        "RR_foot",
        "imu",
        "radar",
    };

    inline constexpr std::array<const char*, 12> go2_actuated_links = {
        "FL_hip",
        "FL_thigh",
        "FL_calf",
        "FR_hip",
        "FR_thigh",
        "FR_calf",
        "RL_hip",
        "RL_thigh",
        "RL_calf",
        "RR_hip",
        "RR_thigh",
        "RR_calf",
    };

} // namespace articulus_test
