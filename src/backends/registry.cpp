// registry.cpp - the single place where compile-time backend switches are consulted.
#include "yolo/backend.h"
#include "core/base.h"

namespace yolo {

void BackendRegistry::add(BackendDescriptor desc) {
    for (auto& b : backends_) {
        if (b.name == desc.name) {
            b = std::move(desc);
            return;
        }
    }
    backends_.push_back(std::move(desc));
}

const BackendDescriptor* BackendRegistry::find(const std::string& name_or_alias) const {
    for (const auto& b : backends_) {
        if (b.name == name_or_alias) return &b;
        for (const auto& a : b.aliases)
            if (a == name_or_alias) return &b;
    }
    return nullptr;
}

std::vector<std::string> BackendRegistry::names() const {
    std::vector<std::string> out;
    out.reserve(backends_.size());
    for (const auto& b : backends_) out.push_back(b.name);
    return out;
}

std::vector<DeviceInfo> BackendRegistry::list_devices() const {
    std::vector<DeviceInfo> out;
    for (const auto& b : backends_) {
        if (!b.list_devices) continue;
        auto d = b.list_devices();
        out.insert(out.end(), d.begin(), d.end());
    }
    return out;
}

std::vector<DeviceInfo> BackendRegistry::list_devices(const std::string& backend) const {
    const BackendDescriptor* b = find(backend);
    if (!b || !b->list_devices) return {};
    return b->list_devices();
}

std::unique_ptr<Backend> BackendRegistry::create(const std::string& name, const BackendOptions& options) const {
    const BackendDescriptor* b = find(name);
    if (!b) {
        if (name == "onednn" || name == "dnnl") fail("this build has no oneDNN backend");
        if (name == "hip") fail("this build has no HIP backend");
        if (name == "vulkan" || name == "vk") fail("this build has no Vulkan backend");
        if (name == "rknpu" || name == "rknn") fail("this build has no RKNPU backend");
        std::string avail;
        for (const auto& x : backends_) {
            if (!avail.empty()) avail += ", ";
            avail += x.name;
        }
        fail("unsupported backend: " + name + " (available: " + avail + ")");
    }
    if (!b->create) fail("backend '" + name + "' cannot create a backend instance");
    return b->create(options);
}

static void register_builtin_backends(BackendRegistry& reg) {
    register_cpu_backend(reg);
#ifdef YOLO_ONEDNN
    register_onednn_backend(reg);
#endif
#ifdef YOLO_HAS_CPU_INT8
    register_cpu_int8_backend(reg);
#endif
#ifdef YOLO_HIP
    register_hip_backend(reg);
#endif
#ifdef YOLO_VULKAN
    register_vulkan_backend(reg);
#endif
#ifdef YOLO_RKNPU
    register_rknpu_backend(reg);
#endif
}

BackendRegistry& backend_registry() {
    static BackendRegistry* reg = [] {
        auto* r = new BackendRegistry();
        register_builtin_backends(*r);
        return r;
    }();
    return *reg;
}

}  // namespace yolo
