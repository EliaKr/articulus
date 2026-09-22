#pragma once

// Base64 encoding only (the WebSocket handshake never needs to decode).

#include <cstddef>
#include <cstdint>
#include <string>

namespace articulus::viz::net
{

    inline std::string base64_encode(const std::uint8_t* data, std::size_t size)
    {
        static constexpr char table[]
            = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string result;
        result.reserve(((size + 2) / 3) * 4);
        std::size_t i = 0;
        for (; i + 3 <= size; i += 3) {
            const std::uint32_t chunk = (static_cast<std::uint32_t>(data[i]) << 16)
                | (static_cast<std::uint32_t>(data[i + 1]) << 8)
                | static_cast<std::uint32_t>(data[i + 2]);
            result.push_back(table[(chunk >> 18) & 0x3F]);
            result.push_back(table[(chunk >> 12) & 0x3F]);
            result.push_back(table[(chunk >> 6) & 0x3F]);
            result.push_back(table[chunk & 0x3F]);
        }
        const std::size_t remaining = size - i;
        if (remaining == 1) {
            const std::uint32_t chunk = static_cast<std::uint32_t>(data[i]) << 16;
            result.push_back(table[(chunk >> 18) & 0x3F]);
            result.push_back(table[(chunk >> 12) & 0x3F]);
            result.push_back('=');
            result.push_back('=');
        } else if (remaining == 2) {
            const std::uint32_t chunk = (static_cast<std::uint32_t>(data[i]) << 16)
                | (static_cast<std::uint32_t>(data[i + 1]) << 8);
            result.push_back(table[(chunk >> 18) & 0x3F]);
            result.push_back(table[(chunk >> 12) & 0x3F]);
            result.push_back(table[(chunk >> 6) & 0x3F]);
            result.push_back('=');
        }
        return result;
    }

} // namespace articulus::viz::net
