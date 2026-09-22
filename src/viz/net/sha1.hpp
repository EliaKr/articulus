#pragma once

// A small, self-contained SHA-1 implementation. Used only for the WebSocket
// handshake (RFC 6455), which requires SHA-1 by specification; not exposed
// outside the optional viewer target and not intended for any cryptographic
// use.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace articulus::viz::net
{

    inline std::array<std::uint8_t, 20> sha1(const std::string& message)
    {
        std::uint32_t h0 = 0x67452301;
        std::uint32_t h1 = 0xEFCDAB89;
        std::uint32_t h2 = 0x98BADCFE;
        std::uint32_t h3 = 0x10325476;
        std::uint32_t h4 = 0xC3D2E1F0;

        std::string data = message;
        const std::uint64_t bit_length = static_cast<std::uint64_t>(data.size()) * 8;
        data.push_back(static_cast<char>(0x80));
        while (data.size() % 64 != 56) {
            data.push_back(static_cast<char>(0x00));
        }
        for (int shift = 56; shift >= 0; shift -= 8) {
            data.push_back(static_cast<char>((bit_length >> shift) & 0xFF));
        }

        const auto rotate_left = [](std::uint32_t value, int bits) {
            return (value << bits) | (value >> (32 - bits));
        };

        for (std::size_t offset = 0; offset < data.size(); offset += 64) {
            std::array<std::uint32_t, 80> w { };
            for (int i = 0; i < 16; ++i) {
                const auto byte = [&](int index) {
                    return static_cast<std::uint32_t>(static_cast<std::uint8_t>(
                        data[offset + static_cast<std::size_t>(i) * 4 + index]));
                };
                w[static_cast<std::size_t>(i)]
                    = (byte(0) << 24) | (byte(1) << 16) | (byte(2) << 8) | byte(3);
            }
            for (int i = 16; i < 80; ++i) {
                w[static_cast<std::size_t>(i)] = rotate_left(w[static_cast<std::size_t>(i - 3)]
                        ^ w[static_cast<std::size_t>(i - 8)] ^ w[static_cast<std::size_t>(i - 14)]
                        ^ w[static_cast<std::size_t>(i - 16)],
                    1);
            }

            std::uint32_t a = h0;
            std::uint32_t b = h1;
            std::uint32_t c = h2;
            std::uint32_t d = h3;
            std::uint32_t e = h4;

            for (int i = 0; i < 80; ++i) {
                std::uint32_t f = 0;
                std::uint32_t k = 0;
                if (i < 20) {
                    f = (b & c) | ((~b) & d);
                    k = 0x5A827999;
                } else if (i < 40) {
                    f = b ^ c ^ d;
                    k = 0x6ED9EBA1;
                } else if (i < 60) {
                    f = (b & c) | (b & d) | (c & d);
                    k = 0x8F1BBCDC;
                } else {
                    f = b ^ c ^ d;
                    k = 0xCA62C1D6;
                }
                const std::uint32_t temp
                    = rotate_left(a, 5) + f + e + k + w[static_cast<std::size_t>(i)];
                e = d;
                d = c;
                c = rotate_left(b, 30);
                b = a;
                a = temp;
            }

            h0 += a;
            h1 += b;
            h2 += c;
            h3 += d;
            h4 += e;
        }

        std::array<std::uint8_t, 20> digest { };
        const std::array<std::uint32_t, 5> words { h0, h1, h2, h3, h4 };
        for (std::size_t i = 0; i < 5; ++i) {
            digest[i * 4 + 0] = static_cast<std::uint8_t>((words[i] >> 24) & 0xFF);
            digest[i * 4 + 1] = static_cast<std::uint8_t>((words[i] >> 16) & 0xFF);
            digest[i * 4 + 2] = static_cast<std::uint8_t>((words[i] >> 8) & 0xFF);
            digest[i * 4 + 3] = static_cast<std::uint8_t>(words[i] & 0xFF);
        }
        return digest;
    }

} // namespace articulus::viz::net
