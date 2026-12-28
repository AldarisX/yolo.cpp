// tensor.h - logical tensor shapes and host-side tensor metadata.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace yolo {

inline int64_t nelem(int n, int c, int h, int w) { return (int64_t)n * c * h * w; }

struct TensorDesc {
    int n = 1, c = 0, h = 0, w = 0;
    int64_t elems() const { return nelem(n, c, h, w); }
    std::string str() const;
};

enum class TensorKind { Weight, Bias, Activation, Input, Output };

struct Tensor {
    TensorDesc desc;
    TensorKind kind = TensorKind::Activation;
    std::vector<float> host;   // valid for Weight/Bias always; for Activation after run (CPU) or download
};

}  // namespace yolo
