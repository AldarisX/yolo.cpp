// session.h - loads a model, creates a backend through the registry and prepares it.
#pragma once
#include "yolo/backend.h"

#include <memory>
#include <string>
#include <vector>

namespace yolo {

struct SessionOptions {
    std::string backend = "cpu";
    int threads = 0;
    bool fp16 = false;
    QuantMode quant = QuantMode::None;
    int device = -1;        // Vulkan device index (-1 = auto)
    int cpu_target = -1;    // CPU ISA target: -1=auto, 0=AVX-512, 1=AVX2, 2=SSE4.2
    bool dump_graph = false;
    bool request_timings = false;
};

class Session {
public:
    ~Session();
    static std::unique_ptr<Session> open(const std::string& model_path, const SessionOptions& options);

    Model& model() { return model_; }
    const Model& model() const { return model_; }
    Backend& backend() { return *backend_; }
    const Backend& backend() const { return *backend_; }

    void set_input(const float* data) { backend_->set_input(model_.input_tid, data); }
    void run() { backend_->run(); }
    // Copy every graph output head to host, in graph output order.
    void read_heads(std::vector<std::vector<float>>& heads) const;

private:
    Session() = default;
    Model model_;
    std::unique_ptr<Backend> backend_;
};

}  // namespace yolo
