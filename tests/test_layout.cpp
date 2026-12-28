// test_layout.cpp - unit tests for shared copy geometry and optional PlanHints.
#include "yolo/graph.h"
#include "graph/layout.h"
#include "graph/optimize.h"

#include <cstdio>
#include <cstdlib>

using namespace yolo;

static int g_fail = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            g_fail++;                                                            \
        }                                                                        \
    } while (0)

int main() {
    // split_runs: channel-axis split of [1,6,2,2] into 2 and 4 channels
    {
        Model m;
        const int in = m.g.add_tensor({1, 6, 2, 2});
        const int a = m.g.add_tensor({1, 2, 2, 2});
        const int b = m.g.add_tensor({1, 4, 2, 2});
        Node sp;
        sp.op = Op::Split;
        sp.in = {in};
        sp.out = {a, b};
        sp.axis = 1;
        sp.name = "split";
        m.g.nodes.push_back(sp);
        const auto runs = split_runs(m, m.g.nodes[0]);
        CHECK(runs.size() == 2);
        CHECK(runs[0].src_base == 0 && runs[0].count == 8);
        CHECK(runs[1].src_base == 8 && runs[1].count == 16);
        CHECK(runs[0].dst_stride == 8 && runs[1].dst_stride == 16);
    }

    // concat_runs: channel-axis concat of [4ch] + [2ch], with and without a skipped input
    {
        Model m;
        const int c4 = m.g.add_tensor({1, 4, 2, 2});
        const int c2 = m.g.add_tensor({1, 2, 2, 2});
        const int out = m.g.add_tensor({1, 6, 2, 2});
        Node cc;
        cc.op = Op::Concat;
        cc.in = {c4, c2};
        cc.out = {out};
        cc.axis = 1;
        cc.name = "concat";
        m.g.nodes.push_back(cc);

        PlanHints none;
        const auto runs = concat_runs(m, m.g.nodes[0], none);
        CHECK(runs.size() == 2);
        CHECK(runs[0].dst_base == 0 && runs[0].count == 16);
        CHECK(runs[1].dst_base == 16 && runs[1].count == 8);
        CHECK(runs[2 - 2].src_stride == 16);

        PlanHints skip;
        skip.concat_skips.push_back({out, {1}});
        const auto skipped = concat_runs(m, m.g.nodes[0], skip);
        CHECK(skipped.size() == 1);
        CHECK(skipped[0].src == c4 && skipped[0].dst_base == 0 && skipped[0].count == 16);
    }

    // plan_concat_sink + conv_write_target: Conv writing directly into Concat buffer
    Model s;
    const int x = s.g.add_tensor({1, 2, 4, 4});
    const int w = s.g.add_tensor({1, 2, 1, 1});
    const int b = s.g.add_tensor({1});
    const int ct = s.g.add_tensor({1, 1, 4, 4});
    Node conv;
    conv.op = Op::Conv;
    conv.in = {x, w, b};
    conv.out = {ct};
    conv.conv.kh = 1;
    conv.conv.kw = 1;
    conv.conv.bias = true;
    conv.name = "conv";
    s.g.nodes.push_back(conv);
    const int other = s.g.add_tensor({1, 3, 4, 4});
    const int out = s.g.add_tensor({1, 4, 4, 4});
    Node cat;
    cat.op = Op::Concat;
    cat.in = {other, ct};
    cat.out = {out};
    cat.axis = 1;
    cat.name = "cat";
    s.g.nodes.push_back(cat);
    s.g.outputs = {out};
    s.tensors.resize((size_t)s.g.descs.size());

    const PlanHints hints = plan_concat_sink(s, {});
    CHECK(hints.conv_sinks.size() == 1);
    CHECK(hints.conv_sinks[0].conv_out == ct);
    CHECK(hints.conv_sinks[0].target_tid == out);
    CHECK(hints.conv_sinks[0].channel_offset == 3);
    CHECK(hints.skips_input(out, 1));
    CHECK(!hints.skips_input(out, 0));
    CHECK(hints.sink_for(ct) != nullptr);

    const WriteTarget wt = conv_write_target(s, s.g.nodes[0], hints);
    CHECK(wt.tid == out);
    CHECK(wt.elem_off == 3 * 16);
    const WriteTarget plain = conv_write_target(s, s.g.nodes[0], PlanHints{});
    CHECK(plain.tid == ct && plain.elem_off == 0);

    // keep_tids (layer outputs) prevents sinking
    const PlanHints kept = plan_concat_sink(s, {ct});
    CHECK(kept.conv_sinks.empty());
    CHECK(kept.concat_skips.empty());

    // YOLO_SINK=0 disables the pass
#if defined(_WIN32)
    _putenv_s("YOLO_SINK", "0");
#else
    setenv("YOLO_SINK", "0", 1);
#endif
    const PlanHints off = plan_concat_sink(s, {});
    CHECK(off.conv_sinks.empty());
#if defined(_WIN32)
    _putenv_s("YOLO_SINK", "");
#else
    unsetenv("YOLO_SINK");
#endif

    if (g_fail) {
        std::fprintf(stderr, "%d layout checks failed\n", g_fail);
        return 1;
    }
    std::printf("test_layout: all checks passed\n");
    return 0;
}
