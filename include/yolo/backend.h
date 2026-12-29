// backend.h - backend / device abstraction, registry and options.
//
// Inspired by ggml-backend: core IR is backend-agnostic, a backend is described by a
// descriptor registered in BackendRegistry, and devices are enumerated generically instead
// of exposing per-backend factory functions and device structs from the IR header.
#pragma once
#include "yolo/graph.h"

#include <memory>
#include <string>
#include <vector>

namespace yolo {

// Activation/weight quantisation selector.  W8A8 selects the dynamic int8 convolution path
// on CPU8 and Vulkan; it is backend capability-gated and never silently falls back to float.
enum class QuantMode { None, W8A8 };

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

// ---------------------------------------------------------------- devices / registry
struct DeviceInfo {
    std::string backend;   // "cpu" / "onednn" / "hip" / "vulkan"
    int index = 0;
    std::string name;
    std::string type;      // discrete / integrated / virtual / cpu / other
    std::string isa;       // CPU only: avx512 / avx2 / sse4.2
    uint32_t api = 0;
    uint32_t subgroup = 0;
    double vram_gb = 0;
    bool cooperative_matrix = false;
    bool shader_float16 = false;
    bool storage_16bit = false;
    bool subgroup_rotate = false;
    bool memory_priority = false;
};

struct BackendOptions {
    int threads = 0;       // <= 0 means automatic (CPU backend: physical cores)
    int device = -1;       // GPU index; -1 = auto. Ignored by CPU-only backends.
    int cpu_target = -1;   // CPU ISA target: -1=auto, 0=AVX-512, 1=AVX2, 2=SSE4.2
    bool fp16 = false;     // AArch64 CPU fp16 storage (other CPU paths ignore it)
    QuantMode quant = QuantMode::None;  // W8A8 enables the protected-head policy on CPU8
};

struct BackendDescriptor {
    std::string name;
    std::vector<std::string> aliases;
    std::vector<DeviceInfo> (*list_devices)() = nullptr;
    std::unique_ptr<Backend> (*create)(const BackendOptions&) = nullptr;
};

class BackendRegistry {
public:
    void add(BackendDescriptor desc);
    const BackendDescriptor* find(const std::string& name_or_alias) const;
    std::vector<std::string> names() const;
    std::vector<DeviceInfo> list_devices() const;
    std::vector<DeviceInfo> list_devices(const std::string& backend) const;
    std::unique_ptr<Backend> create(const std::string& name, const BackendOptions& options) const;

private:
    std::vector<BackendDescriptor> backends_;
};

// Process-wide registry, populated once by register_builtin_backends().
BackendRegistry& backend_registry();

// Implemented by each backend in its own translation unit.
void register_cpu_backend(BackendRegistry& registry);
void register_cpu_int8_backend(BackendRegistry& registry);
void register_onednn_backend(BackendRegistry& registry);
void register_hip_backend(BackendRegistry& registry);
void register_vulkan_backend(BackendRegistry& registry);
void register_rknpu_backend(BackendRegistry& registry);

}  // namespace yolo
