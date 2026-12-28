// op.h - operator ids and convolution attributes.
#pragma once

namespace yolo {

enum class Op {
    Conv,       // x -> conv(w,b) ; attrs: kh,kw,sh,sw,ph,pw,dh,dw,groups,bias
    Silu,
    Add,
    Concat,     // axis (1)
    Split,      // axis, sizes (multi-output)
    MaxPool,    // k,s,p
    Upsample,   // nearest, scale
    Transpose,  // perm[4]
    MatMul,     // batched [B,H,M,K] @ [B,H,K,N]
    Softmax,    // last dim
    Reshape,    // target dims (pure reinterpret, same element count)
    Sigmoid,
    Mul,        // elementwise, or by scalar when `scale` used and second input absent
    Sub,
    Div,
    Identity,
};

const char* op_name(Op op);

struct ConvAttrs {
    int kh = 1, kw = 1, sh = 1, sw = 1, ph = 0, pw = 0, dh = 1, dw = 1, groups = 1;
    bool bias = false;
    int act = 0;  // 0 = none, 1 = SiLU (fused into the conv epilogue)
};

}  // namespace yolo
