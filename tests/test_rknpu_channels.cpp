// test_rknpu_channels.cpp - dense Conv outputs whose channel count is not a
// multiple of four stay visible with their logical width while the RKNPU
// backend runs them on hardware-aligned channels.  The Detect-style graph here
// has a 64-channel box branch and a 14-channel class branch concatenated into
// a 78-channel graph output (assembled by the backend's host concat path).
#include "yolo/backend.h"
#include "yolo/graph.h"
#include "core/base.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <vector>

using namespace yolo;

static int g_fail = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            g_fail++;                                                            \
        }                                                                        \
    } while (0)

static Model make_model(int* xid, int* outid) {
    constexpr int IC = 64, IH = 8, IW = 8, BOX = 64, CLS = 14, OUT = BOX + CLS;
    Model m;
    const int x = m.g.add_tensor({1, IC, IH, IW});
    const int wb = m.g.add_tensor({1, BOX, IC, 1});
    const int bb = m.g.add_tensor({1, BOX, 1, 1});
    const int wc = m.g.add_tensor({1, CLS, IC, 1});
    const int bc = m.g.add_tensor({1, CLS, 1, 1});
    const int yb = m.g.add_tensor({1, BOX, IH, IW});
    const int yc = m.g.add_tensor({1, CLS, IH, IW});
    const int out = m.g.add_tensor({1, OUT, IH, IW});
    m.g.inputs = {x};
    m.g.outputs = {out};
    m.input_tid = x;
    m.tensors.resize((size_t)m.g.descs.size());
    for (size_t i = 0; i < m.tensors.size(); i++) m.tensors[i].desc = m.g.descs[i];
    m.tensors[(size_t)x].kind = TensorKind::Input;
    m.tensors[(size_t)wb].kind = TensorKind::Weight;
    m.tensors[(size_t)wc].kind = TensorKind::Weight;
    m.tensors[(size_t)bb].kind = TensorKind::Bias;
    m.tensors[(size_t)bc].kind = TensorKind::Bias;
    m.tensors[(size_t)yb].kind = TensorKind::Activation;
    m.tensors[(size_t)yc].kind = TensorKind::Activation;
    m.tensors[(size_t)out].kind = TensorKind::Activation;

    m.tensors[(size_t)x].host.resize((size_t)IC * IH * IW);
    for (size_t i = 0; i < m.tensors[(size_t)x].host.size(); i++)
        m.tensors[(size_t)x].host[i] = (float)((int)(i % 19u) - 9) * 0.0625f;
    auto fill_w = [&](int tid, int n) {
        m.tensors[(size_t)tid].host.resize((size_t)n * IC);
        for (size_t i = 0; i < m.tensors[(size_t)tid].host.size(); i++)
            m.tensors[(size_t)tid].host[i] = (float)((int)(i * 7u % 23u) - 11) * 0.015625f;
    };
    fill_w(wb, BOX);
    fill_w(wc, CLS);
    m.tensors[(size_t)bb].host.resize(BOX);
    m.tensors[(size_t)bc].host.resize(CLS);
    for (int i = 0; i < BOX; i++) m.tensors[(size_t)bb].host[(size_t)i] = 0.03125f * (float)(i % 5);
    for (int i = 0; i < CLS; i++) m.tensors[(size_t)bc].host[(size_t)i] = 0.03125f * (float)(i % 3);

    Node cbox;
    cbox.op = Op::Conv;
    cbox.in = {x, wb, bb};
    cbox.out = {yb};
    cbox.conv.kh = cbox.conv.kw = 1;
    cbox.conv.sh = cbox.conv.sw = 1;
    cbox.conv.groups = 1;
    cbox.conv.bias = true;
    cbox.name = "box-head";
    Node ccls = cbox;
    ccls.in = {x, wc, bc};
    ccls.out = {yc};
    ccls.name = "cls-head";
    Node cat;
    cat.op = Op::Concat;
    cat.in = {yb, yc};
    cat.out = {out};
    cat.axis = 1;
    cat.name = "detect-concat";
    m.g.nodes = {cbox, ccls, cat};
    *xid = x;
    *outid = out;
    m.meta.fp16 = false;
    return m;
}

static std::vector<float> reference(const Model& m, int xid) {
    const TensorDesc xd = m.D(xid);
    const int plane = xd.h * xd.w;
    auto conv = [&](int wid, int bid, int n) {
        const Tensor& W = m.T(wid);
        const Tensor& B = m.T(bid);
        std::vector<float> y((size_t)n * plane);
        for (int o = 0; o < n; o++) {
            for (int p = 0; p < plane; p++) {
                float s = B.host[(size_t)o];
                for (int c = 0; c < xd.c; c++)
                    s += W.host[(size_t)o * xd.c + (size_t)c] *
                         m.T(xid).host[(size_t)c * plane + (size_t)p];
                y[(size_t)o * plane + (size_t)p] = s;
            }
        }
        return y;
    };
    auto yb = conv(1, 2, 64);
    auto yc = conv(3, 4, 14);
    std::vector<float> out((size_t)78 * plane);
    std::copy(yb.begin(), yb.end(), out.begin());
    std::copy(yc.begin(), yc.end(), out.begin() + (size_t)64 * plane);
    return out;
}

int main() {
    int x = -1, out = -1;
    Model m = make_model(&x, &out);
    const std::vector<float> ref = reference(m, x);
    BackendOptions bo;
    std::unique_ptr<Backend> backend;
    try {
        backend = backend_registry().create("rknpu", bo);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "rknpu-channels: no RKNPU device, skipping (%s)\n", e.what());
        return 77;
    }
    try {
        backend->prepare(m);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "rknpu-channels: prepare failed: %s\n", e.what());
        return 1;
    }
    std::vector<float> got(ref.size(), 0.0f);
    backend->set_input(x, m.T(x).host.data());
    backend->run();
    backend->get(out, got.data());
    float max_diff = 0.0f, ref_max = 0.0f;
    int bad = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        if (!std::isfinite(got[i])) bad++;
        max_diff = std::max(max_diff, std::fabs(got[i] - ref[i]));
        ref_max = std::max(ref_max, std::fabs(ref[i]));
    }
    const float limit = 5e-3f * std::max(1.0f, ref_max);
    std::fprintf(stderr, "rknpu-channels max|diff|=%.6g max|ref|=%.4g limit=%.4g finite=%d\n",
                 max_diff, ref_max, limit, bad == 0);
    CHECK(bad == 0);
    CHECK(max_diff <= limit);
    if (g_fail) {
        std::fprintf(stderr, "rknpu-channels: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::fprintf(stderr, "rknpu-channels: passed\n");
    return 0;
}
