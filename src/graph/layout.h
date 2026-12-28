// lowering.h - backend-independent lowering plans shared by every Backend.
//
// The graph builder marks cross-op decisions in the IR (conv act fusion, Concat sink).
// Every backend has to honour the same semantics for those, and Concat/Split copy
// geometry is identical no matter whether it is a memcpy, a HIP kernel or a Vulkan
// dispatch. Keeping the geometry here means a new backend cannot get it subtly wrong.
#pragma once
#include "yolo/graph.h"
#include "core/base.h"
#include "graph/optimize.h"

#include <algorithm>
#include <vector>

namespace yolo {

// A strided copy plan: `outer` runs of `count` contiguous elements each.
//   for q in [0, outer):
//       dst[dst_base + q*dst_stride + i] = src[src_base + q*src_stride + i]  (i < count)
// `axis` and `inner` describe the same run split the kernels use:
// count == axis * inner, and the axis is the one being concatenated/split.
struct CopyRun {
    int src = -1;
    int dst = -1;
    int64_t outer = 1;
    int64_t count = 0;
    int64_t axis = 0;
    int64_t inner = 1;
    int64_t src_base = 0, dst_base = 0;
    int64_t src_stride = 0, dst_stride = 0;
};

inline bool has_index(const std::vector<int>& v, int x) {
    return std::find(v.begin(), v.end(), x) != v.end();
}

// Where a Conv must write: its own tensor, or straight into the Concat buffer when the
// backend's PlanHints sink it. Units are elements.
struct WriteTarget {
    int tid = -1;
    int64_t elem_off = 0;
};

inline WriteTarget conv_write_target(const Model& m, const Node& nd, const PlanHints& hints) {
    if (!nd.out.empty()) {
        if (const PlanHints::ConvSink* s = hints.sink_for(nd.out[0])) {
            const TensorDesc od = m.D(nd.out[0]);
            return {s->target_tid, (int64_t)s->channel_offset * od.h * od.w};
        }
    }
    return {nd.out[0], 0};
}

// Concat on the channel axis: each input is one contiguous run per batch item. Inputs the
// backend plan wrote in place produce no run.
inline std::vector<CopyRun> concat_runs(const Model& m, const Node& nd, const PlanHints& hints) {
    if (nd.op != Op::Concat) fail("concat_runs: node is not a Concat");
    if (nd.axis != 1) fail("concat_runs: only channel-axis Concat is supported");
    const TensorDesc od = m.D(nd.out[0]);
    const int64_t hw = (int64_t)od.h * od.w;
    std::vector<CopyRun> runs;
    int64_t c0 = 0;
    for (int k = 0; k < (int)nd.in.size(); k++) {
        const int tid = nd.in[(size_t)k];
        const TensorDesc s = m.D(tid);
        if (s.n != od.n || s.h != od.h || s.w != od.w)
            fail("concat_runs: inputs must agree on N/H/W");
        if (!hints.skips_input(nd.out[0], k)) {
            CopyRun r;
            r.src = tid;
            r.dst = nd.out[0];
            r.outer = s.n;
            r.axis = s.c;
            r.inner = hw;
            r.count = (int64_t)s.c * hw;
            r.dst_base = c0 * hw;
            r.src_stride = (int64_t)s.c * hw;
            r.dst_stride = (int64_t)od.c * hw;
            runs.push_back(r);
        }
        c0 += s.c;
    }
    return runs;
}

// Split on any axis: one run per output (and per batch item).
inline std::vector<CopyRun> split_runs(const Model& m, const Node& nd) {
    if (nd.op != Op::Split) fail("split_runs: node is not a Split");
    const TensorDesc in = m.D(nd.in[0]);
    const int dims[4] = {in.n, in.c, in.h, in.w};
    const int ax = std::max(0, std::min(3, nd.axis));
    int64_t outer = 1, inner = 1;
    for (int i = 0; i < ax; i++) outer *= dims[i];
    for (int i = ax + 1; i < 4; i++) inner *= dims[i];
    std::vector<CopyRun> runs;
    int64_t off = 0;
    for (int o = 0; o < (int)nd.out.size(); o++) {
        const TensorDesc od = m.D(nd.out[(size_t)o]);
        const int odims[4] = {od.n, od.c, od.h, od.w};
        const int64_t asz = odims[ax];
        CopyRun r;
        r.src = nd.in[0];
        r.dst = nd.out[(size_t)o];
        r.outer = outer;
        r.axis = asz;
        r.inner = inner;
        r.count = asz * inner;
        r.src_base = off * inner;
        r.src_stride = (int64_t)dims[ax] * inner;
        r.dst_stride = asz * inner;
        runs.push_back(r);
        off += asz;
    }
    return runs;
}

}  // namespace yolo
