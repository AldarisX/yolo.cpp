// zip.h - minimal zip reader (STORED entries only).
#pragma once
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

namespace yolo {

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

}  // namespace yolo
