// graph.h - IR, model container, backend interface
#pragma once
#include "core.h"

#include <memory>
#include <string>
#include <vector>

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
    // Concat sink: a Conv whose only consumer is a channel-wise Concat writes straight into
    // the Concat buffer instead of into its own tensor, which removes one full copy per
    // fused input. The producer records the destination, the Concat records which of its
    // inputs are already in place.
    int sink_tid = -1;
    int sink_off = 0;
    std::vector<int> skip_in;
    std::string name;
};

inline int64_t nelem(int n, int c, int h, int w) { return (int64_t)n * c * h * w; }

struct TensorDesc {
    int n = 1, c = 0, h = 0, w = 0;
    int64_t elems() const { return nelem(n, c, h, w); }
    std::string str() const { return strfmt("[%d,%d,%d,%d]", n, c, h, w); }
};

enum class TensorKind { Weight, Bias, Activation, Input, Output };

struct Tensor {
    TensorDesc desc;
    TensorKind kind = TensorKind::Activation;
    std::vector<float> host;   // valid for Weight/Bias always; for Activation after run (CPU) or download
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
    bool fp16 = false;      // half tensor storage/operator I/O; accumulation is backend-specific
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

// ---------------------------------------------------------------- backend
//
// A backend is the whole execution side of the IR, not an operator table: prepare() may
// rewrite/repack weights, pick algorithms, size scratch memory and lower every node into
// its own command form. The IR itself is frozen once built, and a backend must not rely
// on Model::tensors host storage for activations -- weights/biases are read-only inputs,
// everything else lives in backend-private storage and is only observable through get().
struct Timing {
    std::string op;    // op_name(node.op); the CLI aggregates by this field
    std::string node;  // node.name
    double ms = 0;
};

class Backend {
public:
    virtual ~Backend() = default;
    virtual const char* name() const = 0;
    // allocate device/activation storage, upload & pack weights
    virtual void prepare(Model& m) = 0;
    // copy an input image tensor (host, NCHW fp32) into the backend
    virtual void set_input(int tid, const float* data) = 0;
    // execute the whole graph
    virtual void run() = 0;
    // copy a tensor back to host
    virtual void get(int tid, float* dst) = 0;
    // opt in to per-node timings before prepare(); backends that cannot collect them
    // leave timings() empty instead of inventing numbers
    virtual void request_timings(bool) {}
    // per-node timing (ms), one entry per graph node that actually ran
    virtual std::vector<Timing> timings() const { return {}; }
};

// cpu_target for the built-in CPU backend: -1=auto; explicit targets are architecture specific
// (x86: 0=AVX-512, 1=AVX2, 2=SSE4.2; AArch64: 0=NEON) and can be enumerated with
// cpu_target_count()/cpu_target_name()/cpu_target_isa() in cpu_kernels.h.
// fp16 selects the half-storage CPU path (AArch64 only). AArch64 targets Armv8.2-A + FEAT_FP16
// (minimum Cortex-A55) and uses native fp16 FMA accumulation (YOLO_CPU_F16_ACC=0 falls back to
// fp32 accumulation). Other architectures keep running fp32.
std::unique_ptr<Backend> make_cpu_backend(int threads, int cpu_target = -1, bool fp16 = false);
#ifdef YOLO_ONEDNN
std::unique_ptr<Backend> make_onednn_backend(int threads);
#endif
#ifdef YOLO_HIP
std::unique_ptr<Backend> make_hip_backend();
#endif
#ifdef YOLO_VULKAN
// device_index < 0 means "pick automatically" (discrete GPU when present, otherwise the first
// compute-capable device); YOLO_VK_DEVICE=<index|name substring> overrides it.
std::unique_ptr<Backend> make_vulkan_backend(int device_index = -1);

struct VulkanDeviceInfo {
    int index = 0;
    std::string name;
    std::string type;  // discrete / integrated / virtual / cpu / other
    uint32_t api = 0;
    uint32_t subgroup = 0;
    double vram_gb = 0;
    bool cooperative_matrix = false;
    bool shader_float16 = false;
    bool storage_16bit = false;
    bool subgroup_rotate = false;
    bool memory_priority = false;
};
// every Vulkan device the loader can see, with the capabilities this backend cares about
std::vector<VulkanDeviceInfo> vulkan_devices();
#endif
#ifdef YOLO_RKNPU
// AXRKNPU backend. The RK356x NPU only has an FP16 compute path, so this backend always runs
// FP16 regardless of Meta::fp16 / --fp16; weights and activations are converted at the host
// boundary and every operator computes in FP16. YOLO_RKNPU_NODE selects an explicit DRM node.
std::unique_ptr<Backend> make_rknpu_backend();
#endif

// build the IR from a .pt module tree; loads weights into model
void build_model_from_pt(const PtFile& pt, Model& model, int imgsz, bool dump_graph);

}  // namespace yolo
