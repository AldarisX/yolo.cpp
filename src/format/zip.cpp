// zip.cpp - minimal zip reader (STORED entries only).
#include "format/zip.h"
#include "core/base.h"

#include <cstring>
#include <fstream>

namespace yolo {

static uint16_t rd16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }
static uint32_t rd32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static uint64_t rd64(const uint8_t* p) { return (uint64_t)rd32(p) | ((uint64_t)rd32(p + 4) << 32); }

void Zip::open(const std::string& path) {
    path_ = path;
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) fail("cannot open " + path);
    const std::streamoff sz = f.tellg();
    f.seekg(0);
    data_.resize((size_t)sz);
    if (!f.read((char*)data_.data(), sz)) fail("read failed " + path);

    // locate end-of-central-directory
    size_t eocd = SIZE_MAX;
    const size_t lo = data_.size() > 66000 ? data_.size() - 66000 : 0;
    for (size_t i = data_.size() >= 22 ? data_.size() - 22 : 0;; i--) {
        if (rd32(&data_[i]) == 0x06054b50u) { eocd = i; break; }
        if (i == lo) break;
    }
    if (eocd == SIZE_MAX) fail("not a zip file: " + path);
    const uint32_t n = rd16(&data_[eocd + 10]);
    const uint32_t cd_size = rd32(&data_[eocd + 12]);
    const uint32_t cd_off = rd32(&data_[eocd + 16]);
    size_t p = cd_off;
    for (uint32_t k = 0; k < n; k++) {
        if (p + 46 > data_.size() || rd32(&data_[p]) != 0x02014b50u) fail("bad central directory");
        ZipEntry e;
        e.method = rd16(&data_[p + 10]);
        e.comp_size = rd32(&data_[p + 20]);
        e.uncomp_size = rd32(&data_[p + 24]);
        const uint16_t nlen = rd16(&data_[p + 28]);
        const uint16_t elen = rd16(&data_[p + 30]);
        const uint16_t clen = rd16(&data_[p + 32]);
        e.local_offset = rd32(&data_[p + 42]);
        e.name.assign((const char*)&data_[p + 46], nlen);
        entries_.push_back(std::move(e));
        p += 46 + nlen + elen + clen;
    }
    (void)cd_size;
}

bool Zip::has(const std::string& name) const { return find(name) != nullptr; }

const ZipEntry* Zip::find(const std::string& name) const {
    for (auto& e : entries_)
        if (e.name == name) return &e;
    return nullptr;
}

std::vector<uint8_t> Zip::read(const std::string& name) const {
    const ZipEntry* e = find(name);
    if (!e) fail("zip entry not found: " + name);
    if (e->method != 0)
        fail(strfmt("zip entry '%s' is compressed (method=%u); only STORED is supported", name.c_str(), e->method));
    const size_t lo = (size_t)e->local_offset;
    if (lo + 30 > data_.size() || rd32(&data_[lo]) != 0x04034b50u) fail("bad local header: " + name);
    const uint16_t nlen = rd16(&data_[lo + 26]);
    const uint16_t elen = rd16(&data_[lo + 28]);
    const size_t off = lo + 30 + nlen + elen;
    if (off + e->uncomp_size > data_.size()) fail("truncated entry: " + name);
    return std::vector<uint8_t>(data_.begin() + off, data_.begin() + off + e->uncomp_size);
}

}  // namespace yolo
