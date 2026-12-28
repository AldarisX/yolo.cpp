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
    s->backend_ = backend_registry().create(options.backend, bo);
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
