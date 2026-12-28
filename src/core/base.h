// base.h - error type, string formatting and fp16 conversion helpers.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace yolo {

// ---------------------------------------------------------------- errors
struct Error : std::runtime_error {
    explicit Error(const std::string& m) : std::runtime_error(m) {}
};
[[noreturn]] inline void fail(const std::string& m) { throw Error(m); }

std::string strfmt(const char* fmt, ...);

// fp16 <-> fp32
inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {  // subnormal
            int e = -1;
            uint32_t m = mant;
            do { m <<= 1; e--; } while ((m & 0x400u) == 0);
            out = sign | ((uint32_t)(127 - 15 + e + 2) << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (exp == 0x1f) {
        out = sign | 0x7f800000u | (mant << 13);
    } else {
        out = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

// IEEE 754 binary16, round-to-nearest-even; subnormals are preserved, overflow becomes +-inf.
inline uint16_t fp32_to_fp16(float value) {
    uint32_t x;
    std::memcpy(&x, &value, sizeof(x));
    const uint16_t sign = (uint16_t)((x >> 31) << 15);
    const int32_t exp = (int32_t)((x >> 23) & 0xffu) - 127;
    const uint32_t mant = x & 0x7fffffu;
    if (((x >> 23) & 0xffu) == 0xffu)
        return (uint16_t)(sign | 0x7c00u | (mant ? 0x200u : 0u));
    if (exp > 15) return (uint16_t)(sign | 0x7c00u);
    if (exp >= -14) {
        uint32_t mh = mant >> 13;
        const uint32_t rem = mant & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (mh & 1u))) ++mh;
        uint32_t h = ((uint32_t)(exp + 15) << 10) + mh;
        if ((h & 0x7c00u) >= 0x7c00u) return (uint16_t)(sign | 0x7c00u);
        return (uint16_t)(sign | h);
    }
    if (exp >= -25) {
        const uint32_t mm = mant | 0x800000u;
        const int shift = -1 - exp;
        uint32_t h = mm >> shift;
        const uint32_t rem = mm & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (h & 1u))) ++h;
        return (uint16_t)(sign | h);
    }
    return sign;
}


}  // namespace yolo
