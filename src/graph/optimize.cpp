// optimize.cpp - optional layout hints produced from the logical graph.
#include "graph/optimize.h"

#include <cstdlib>
#include <cstdio>

namespace yolo {

PlanHints plan_concat_sink(const Model& m, const std::vector<int>& keep_tids) {
    PlanHints out;
    if (getenv("YOLO_SINK") && *getenv("YOLO_SINK") == '0') return out;

    std::vector<int> uses(m.g.descs.size(), 0), producer(m.g.descs.size(), -1);
    for (size_t i = 0; i < m.g.nodes.size(); i++) {
        for (int t : m.g.nodes[i].in) uses[(size_t)t]++;
        for (int t : m.g.nodes[i].out) producer[(size_t)t] = (int)i;
    }
    for (int o : m.g.outputs) uses[(size_t)o]++;  // graph outputs are consumers too
    // `--dump-layers` / the regression harness read these per-layer tensors, so they must
    // stay materialised: sinking them would leave the tensor at zero and silently blind
    // the layer-wise check.
    std::vector<char> keep(m.g.descs.size(), 0);
    for (int t : keep_tids)
        if (t >= 0) keep[(size_t)t] = 1;

    int sunk = 0;
    for (const auto& nd : m.g.nodes) {
        if (nd.op != Op::Concat || nd.axis != 1) continue;
        const TensorDesc& od = m.D(nd.out[0]);
        PlanHints::ConcatSkip skip;
        skip.concat_out = nd.out[0];
        int c_off = 0;
        for (int k = 0; k < (int)nd.in.size(); k++) {
            const int tid = nd.in[(size_t)k];
            const TensorDesc& s = m.D(tid);
            const int pn = producer[(size_t)tid];
            if (pn >= 0 && uses[(size_t)tid] == 1 && !keep[(size_t)tid] &&
                m.g.nodes[(size_t)pn].op == Op::Conv && m.g.nodes[(size_t)pn].out.size() == 1 && s.n == od.n &&
                s.h == od.h && s.w == od.w) {
                PlanHints::ConvSink sink;
                sink.conv_out = tid;
                sink.target_tid = nd.out[0];
                sink.channel_offset = c_off;
                out.conv_sinks.push_back(sink);
                skip.inputs.push_back(k);
                sunk++;
            }
            c_off += s.c;
        }
        if (!skip.inputs.empty()) out.concat_skips.push_back(std::move(skip));
    }
    if (getenv("YOLO_INFO")) fprintf(stderr, "concat sink: %d conv inputs written in place\n", sunk);
    return out;
}

}  // namespace yolo
