#include "engine/session.h"
#include "format/pt.h"
#include "model/model_builder.h"

namespace yolo {

Session::~Session() = default;

std::unique_ptr<Session> Session::open(const std::string& model_path, const SessionOptions& options) {
    PtFile pt;
    pt.load(model_path);
    std::unique_ptr<Session> s(new Session());
    build_model_from_pt(pt, s->model_, 640, options.dump_graph);
    s->model_.meta.fp16 = options.fp16;

    BackendOptions bo;
    bo.threads = options.threads;
    bo.device = options.device;
    bo.cpu_target = options.cpu_target;
    bo.fp16 = options.fp16;
    bo.quant = options.quant;
    std::string backend_name = options.backend;
    if (options.quant == QuantMode::W8A8) {
        const BackendDescriptor* desc = backend_registry().find(backend_name);
        if (!desc || (desc->name != "cpu" && desc->name != "cpu8" &&
                      desc->name != "vulkan" && desc->name != "rknpu"))
            fail("W8A8 is available only on the experimental CPU int8 backend (cpu/cpu8), "
                 "the Vulkan backend and the experimental RKNPU W8A8 path; requested backend: " +
                 backend_name);
        if (desc->name != "vulkan" && desc->name != "rknpu") backend_name = "cpu8";
    } else if (options.quant != QuantMode::None) {
        fail("unknown quantisation mode");
    }
    s->backend_ = backend_registry().create(backend_name, bo);
    s->backend_->request_timings(options.request_timings);
    s->backend_->prepare(s->model_);
    return s;
}

void Session::read_heads(std::vector<std::vector<float>>& heads) const {
    heads.resize(model_.g.outputs.size());
    for (size_t i = 0; i < model_.g.outputs.size(); i++) {
        const int tid = model_.g.outputs[(size_t)i];
        heads[i].resize((size_t)model_.D(tid).elems());
        backend_->get(tid, heads[i].data());
    }
}

}  // namespace yolo
