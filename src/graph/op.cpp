#include "yolo/op.h"

namespace yolo {

const char* op_name(Op op) {
    switch (op) {
        case Op::Conv: return "Conv";
        case Op::Silu: return "Silu";
        case Op::Add: return "Add";
        case Op::Concat: return "Concat";
        case Op::Split: return "Split";
        case Op::MaxPool: return "MaxPool";
        case Op::Upsample: return "Upsample";
        case Op::Transpose: return "Transpose";
        case Op::MatMul: return "MatMul";
        case Op::Softmax: return "Softmax";
        case Op::Reshape: return "Reshape";
        case Op::Sigmoid: return "Sigmoid";
        case Op::Mul: return "Mul";
        case Op::Sub: return "Sub";
        case Op::Div: return "Div";
        case Op::Identity: return "Identity";
    }
    return "?";
}

}  // namespace yolo
