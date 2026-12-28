// pickle.h - tiny pickle VM used by the torch .pt loader.
#pragma once
#include "core/base.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace yolo {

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

}  // namespace yolo
