// core.h - minimal zip reader + pickle VM + torch .pt loader (no external deps)
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <map>
#include <memory>
#include <stdexcept>
#include <fstream>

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

// ---------------------------------------------------------------- zip
struct ZipEntry {
    std::string name;
    uint32_t method = 0;
    uint64_t comp_size = 0, uncomp_size = 0, local_offset = 0;
};

class Zip {
public:
    void open(const std::string& path);
    bool has(const std::string& name) const;
    // returns uncompressed bytes (STORE only)
    std::vector<uint8_t> read(const std::string& name) const;
    const std::vector<ZipEntry>& entries() const { return entries_; }
    const std::string& path() const { return path_; }

private:
    std::string path_;
    std::vector<uint8_t> data_;
    std::vector<ZipEntry> entries_;
    const ZipEntry* find(const std::string& name) const;
};

// ---------------------------------------------------------------- pickle
struct PValue;
using P = std::shared_ptr<PValue>;

struct PValue {
    enum Kind { NONE, BOOL, INT, FLOAT, STR, BYTES, TUPLE, LIST, DICT, GLOBAL, OBJ, STORAGE, TENSOR } kind = NONE;
    bool b = false;
    int64_t i = 0;
    double f = 0;
    std::string s;                            // STR / BYTES / GLOBAL("module.name") / STORAGE dtype
    std::vector<P> items;                     // TUPLE / LIST / OBJ args
    std::vector<std::pair<P, P>> map;         // DICT
    std::string cls;                          // OBJ class ("module.Class")
    P state;                                  // OBJ __dict__ after BUILD
    P params;                                 // OBJ ctor kwargs
    // STORAGE
    int64_t storage_id = -1;
    // TENSOR
    P storage;
    int64_t offset = 0;
    std::vector<int64_t> sizes, strides;
};

P pickle_load(const std::vector<uint8_t>& buf);

// dict helpers
const P* pdict_get(const P& d, const char* key);
P pdict_get2(const P& d, const char* key);
std::string pstr(const P& v);
int64_t pint(const P& v, int64_t def = 0);
double pfloat(const P& v, double def = 0.0);
bool pbool(const P& v, bool def = false);
std::string ptype_name(const P& v);

// ---------------------------------------------------------------- torch .pt
struct PtTensor {
    std::string name;            // parameter path, e.g. "model.0.conv.weight"
    std::vector<int64_t> shape;  // contiguous (strides materialized at load)
    std::vector<float> data;     // always fp32 on host
};

struct PtStorage {
    std::vector<uint8_t> bytes;
    std::string dtype;   // "HalfStorage" / "FloatStorage" / "LongStorage" / ...
    int64_t numel = 0;
};

class PtFile {
public:
    void load(const std::string& path);

    const P& root() const { return root_; }        // top-level dict
    const P& model_obj() const { return model_; }  // DetectionModel object

    // materialize a TENSOR value to fp32 contiguous
    std::vector<float> tensor_f32(const P& t) const;

    const std::vector<PtStorage>& storages() const { return storages_; }

private:
    Zip zip_;
    std::vector<PtStorage> storages_;
    P root_, model_;
    void load_storages(const P& value, int depth);
};

}  // namespace yolo
