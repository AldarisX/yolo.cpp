// graph.h - the logical model IR: nodes, graphs, tensors, metadata.
#pragma once
#include "yolo/tensor.h"
#include "yolo/op.h"

#include <string>
#include <vector>

namespace yolo {

struct Node {
    Op op = Op::Identity;
    std::vector<int> in;
    std::vector<int> out;
    ConvAttrs conv;
    int k = 0, s = 1, p = 0;      // MaxPool
    int axis = 1;                 // Concat/Split/Softmax
    int scale_shift = 0;
    float scale = 1.f;            // Mul/Div by scalar
    std::vector<int> sizes;       // Split sizes / Reshape dims / Transpose perm
    std::string name;
};

struct Graph {
    std::vector<Node> nodes;
    std::vector<TensorDesc> descs;
    std::vector<int> inputs;
    std::vector<int> outputs;

    int add_tensor(TensorDesc d) {
        descs.push_back(d);
        return (int)descs.size() - 1;
    }
};

struct Meta {
    std::string family;      // "yolov8" / "yolo11" / "yolo26"
    int nc = 80;
    int imgsz = 640;
    int reg_max = 16;
    int nl = 3;
    std::vector<int> strides;
    std::vector<std::string> names;
    int max_det = 300;
    bool fp16 = false;      // half tensor storage/operator I/O; accumulation remains fp32 by default
    bool end2end = false;    // YOLO26-style NMS-free head (one2one)
};

struct Model {
    Graph g;
    std::vector<Tensor> tensors;
    Meta meta;
    std::vector<int> layer_out;  // tensor id of each layer output (index = layer index)
    int input_tid = -1;

    int add_weight(const TensorDesc& d) {
        Tensor t;
        t.desc = d;
        t.kind = TensorKind::Weight;
        tensor_host_ref().push_back(t);
        return (int)tensors.size() - 1;
    }
    std::vector<Tensor>& tensor_host_ref() { return tensors; }
    Tensor& T(int id) { return tensors[(size_t)id]; }
    const Tensor& T(int id) const { return tensors[(size_t)id]; }
    const TensorDesc& D(int id) const { return g.descs[(size_t)id]; }
};

}  // namespace yolo
