// pt.h - torch .pt (zip + pickle) tensor loader.
#pragma once
#include "core/base.h"
#include "format/pickle.h"
#include "format/zip.h"

#include <cstdint>
#include <string>
#include <vector>

namespace yolo {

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
