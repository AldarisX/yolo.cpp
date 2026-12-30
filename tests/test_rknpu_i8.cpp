// test_rknpu_i8.cpp - end-to-end numeric check of the experimental RKNPU W8A8 path.
//
// The model has one eligible 3x3 dense convolution (plus an optional residual Add kept in
// FP16). The input values lie on the dynamic UINT8 grid and every weight row has max |w| =
// 127, so the quantised result must agree with a scalar UINT8 x INT8 reference.
#include "yolo/backend.h"
#include "yolo/graph.h"
#include "core/base.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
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

struct Case {
    int ic, oc, ih, iw, stride;
    bool silu;
    bool residual = false;
};

static Model make_model(const Case& c, int* xid, int* yid) {
    Model m;
    const int oh = (c.ih + 2 - 3) / c.stride + 1;
    const int ow = (c.iw + 2 - 3) / c.stride + 1;
    const int x = m.g.add_tensor({1, c.ic, c.ih, c.iw});
    const int w = m.g.add_tensor({1, c.oc, c.ic, 9});
    const int b = m.g.add_tensor({1, c.oc, 1, 1});
    const int y = m.g.add_tensor({1, c.oc, oh, ow});
    const int r = c.residual ? m.g.add_tensor({1, c.oc, oh, ow}) : -1;
    const int out = c.residual ? m.g.add_tensor({1, c.oc, oh, ow}) : y;
    m.g.inputs = {x};
    if (c.residual) m.g.inputs.push_back(r);
    m.g.outputs = {out};
    m.tensors.resize((size_t)m.g.descs.size());
    for (size_t i = 0; i < m.tensors.size(); i++) m.tensors[i].desc = m.g.descs[i];
    m.tensors[(size_t)x].kind = TensorKind::Input;
    m.tensors[(size_t)w].kind = TensorKind::Weight;
    m.tensors[(size_t)b].kind = TensorKind::Bias;
    m.tensors[(size_t)y].kind = TensorKind::Activation;
    if (c.residual) {
        m.tensors[(size_t)r].kind = TensorKind::Input;
        m.tensors[(size_t)r].host.resize((size_t)c.oc * oh * ow);
        for (size_t i = 0; i < m.tensors[(size_t)r].host.size(); i++)
            m.tensors[(size_t)r].host[i] = 0.2f * std::sin((float)i * 0.19f) + 0.1f;
        m.tensors[(size_t)out].kind = TensorKind::Activation;
    }

    const int plane = c.ih * c.iw;
    m.tensors[(size_t)x].host.resize((size_t)c.ic * plane);
    for (int ch = 0; ch < c.ic; ch++)
        for (int i = 0; i < plane; i++) {
            int q = (ch * 37 + i * 53 + ch * i * 3 + 7) & 255;
            if (ch == 0 && i == 0) q = 0;
            if (ch == 0 && i == 1) q = 255;
            m.tensors[(size_t)x].host[(size_t)ch * plane + i] =
                ((float)q - 64.0f) * (2.0f / 255.0f);
        }
    const int K = c.ic * 9;
    m.tensors[(size_t)w].host.resize((size_t)c.oc * K);
    for (int o = 0; o < c.oc; o++)
        for (int i = 0; i < K; i++) {
            int v = ((o * 13 + i * 7 + 11) % 255) - 127;
            if (i == 0) v = (o & 1) ? -127 : 127;
            m.tensors[(size_t)w].host[(size_t)o * K + i] = (float)v;
        }
    for (int o = 0; o < c.oc; o++) m.tensors[(size_t)b].host.push_back(0.125f * (float)(o - 1));
    Node nd;
    nd.op = Op::Conv;
    nd.in = {x, w, b};
    nd.out = {y};
    nd.conv.kh = 3;
    nd.conv.kw = 3;
    nd.conv.sh = c.stride;
    nd.conv.sw = c.stride;
    nd.conv.ph = 1;
    nd.conv.pw = 1;
    nd.conv.bias = true;
    nd.conv.act = c.silu ? 1 : 0;
    nd.name = "i8-exact-grid";
    m.g.nodes.push_back(nd);
    if (c.residual) {
        Node add;
        add.op = Op::Add;
        add.in = {y, r};
        add.out = {out};
        add.name = "residual";
        m.g.nodes.push_back(add);
    }
    *xid = x;
    *yid = out;
    m.input_tid = x;
    m.meta.fp16 = false;
    return m;
}

static std::vector<float> reference_quant(const Model& m, int xid, int yid) {
    const Tensor& X = m.T(xid);
    const Node& nd = m.g.nodes[0];
    const Tensor& W = m.T(nd.in[1]);
    const Tensor& B = m.T(nd.in[2]);
    const TensorDesc od = m.D(yid);
    const int stride = nd.conv.sh, pad = nd.conv.ph;
    float mn = X.host[0], mx = X.host[0];
    for (float v : X.host) { mn = std::min(mn, v); mx = std::max(mx, v); }
    const float lo = std::min(0.0f, mn), hi = std::max(0.0f, mx);
    float ascale = (hi - lo) / 255.0f;
    if (!(ascale > 1e-20f)) ascale = 1.0f;
    const float ainv = 1.0f / ascale;
    int azp = (int)std::lround(-lo * ainv);
    azp = std::max(0, std::min(255, azp));
    const int K = X.desc.c * 9;
    std::vector<int> qx(X.host.size());
    for (size_t i = 0; i < X.host.size(); i++) {
        const int q = (int)std::nearbyintf(X.host[i] * ainv + (float)azp);
        qx[i] = std::max(0, std::min(255, q));
    }
    std::vector<int8_t> qw((size_t)od.c * K);
    std::vector<float> ws((size_t)od.c);
    std::vector<int32_t> wsum((size_t)od.c);
    for (int o = 0; o < od.c; o++) {
        float amax = 0.0f;
        for (int k = 0; k < K; k++) amax = std::max(amax, std::fabs(W.host[(size_t)o * K + k]));
        ws[(size_t)o] = amax > 0.0f ? amax / 127.0f : 1.0f;
        int sum = 0;
        for (int k = 0; k < K; k++) {
            long q = std::lround(W.host[(size_t)o * K + k] / ws[(size_t)o]);
            q = std::max<long>(-127, std::min<long>(127, q));
            qw[(size_t)o * K + k] = (int8_t)q;
            sum += (int)q;
        }
        wsum[(size_t)o] = sum;
    }
    std::vector<float> out((size_t)od.elems());
    for (int o = 0; o < od.c; o++)
        for (int oy = 0; oy < od.h; oy++)
            for (int ox = 0; ox < od.w; ox++) {
                int32_t acc = 0;
                for (int ic = 0; ic < X.desc.c; ic++)
                    for (int ky = 0; ky < 3; ky++)
                        for (int kx = 0; kx < 3; kx++) {
                            const int iy = oy * stride - pad + ky;
                            const int ix = ox * stride - pad + kx;
                            if (iy < 0 || iy >= X.desc.h || ix < 0 || ix >= X.desc.w) {
                                acc += azp * (int)qw[((size_t)o * X.desc.c + ic) * 9 + ky * 3 + kx];
                            } else {
                                const int xq = qx[(size_t)ic * X.desc.h * X.desc.w +
                                                  (size_t)iy * X.desc.w + ix];
                                acc += xq * (int)qw[((size_t)o * X.desc.c + ic) * 9 + ky * 3 + kx];
                            }
                        }
                float v = (float)(acc - azp * wsum[(size_t)o]) * ws[(size_t)o] * ascale +
                          B.host[(size_t)o];
                if (nd.conv.act != 0) v = v / (1.0f + std::exp(-v));
                out[(size_t)o * od.h * od.w + (size_t)oy * od.w + ox] = v;
            }
    if (m.g.nodes.size() > 1 && m.g.nodes[1].op == Op::Add) {
        const std::vector<float>& res = m.T(m.g.inputs[1]).host;
        for (size_t i = 0; i < out.size(); i++) out[i] += res[i];
    }
    return out;
}

static bool run_case(const char* name, const Case& cs, float tolerance) {
    int x = -1, y = -1;
    Model m = make_model(cs, &x, &y);
    std::vector<float> ref = reference_quant(m, x, m.g.nodes[0].out[0]);

    BackendOptions bo;
    bo.quant = QuantMode::W8A8;
    std::unique_ptr<Backend> backend;
    try {
        backend = backend_registry().create("rknpu", bo);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "rknpu-i8: no RKNPU device, skipping (%s)\n", e.what());
        return false;
    }
    try {
        backend->prepare(m);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL %s: prepare: %s\n", name, e.what());
        g_fail++;
        return true;
    }
    std::vector<float> got(ref.size(), 0.0f);
    backend->set_input(x, m.T(x).host.data());
    if (m.g.inputs.size() > 1) backend->set_input(m.g.inputs[1], m.T(m.g.inputs[1]).host.data());
    backend->run();
    backend->get(y, got.data());

    float mx = 0.0f, refmax = 0.0f;
    int bad = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        const float d = std::fabs(got[i] - ref[i]);
        if (!std::isfinite(got[i])) bad++;
        mx = std::max(mx, d);
        refmax = std::max(refmax, std::fabs(ref[i]));
    }
    const float limit = tolerance * std::max(1.0f, refmax);
    std::fprintf(stderr, "rknpu-i8 %-18s max|diff|=%.6g max|ref|=%.4g limit=%.4g finite=%d\n",
                 name, mx, refmax, limit, bad == 0);
    CHECK(bad == 0);
    CHECK(mx <= limit);
    return true;
}

int main() {
    // If no device can be opened, the create call reports it; the first case turns that into
    // SKIP 77 rather than a failure.
    bool any = false;
    bool skip = false;
    auto run = [&](const char* name, const Case& cs, float tol) {
        if (skip) return;
        const bool attempted = run_case(name, cs, tol);
        if (!attempted) {
            skip = true;
            return;
        }
        any = true;
    };
    run("stride1-tail", Case{8, 8, 8, 8, 1, false}, 5e-3f);
    if (skip) return 77;
    run("stride2-silu", Case{8, 16, 9, 9, 2, true}, 5e-3f);
    run("stride1-silu", Case{16, 8, 8, 8, 1, true}, 5e-3f);
    run("wide-48", Case{48, 48, 8, 8, 1, true}, 5e-3f);
    if (g_fail) {
        std::fprintf(stderr, "rknpu-i8: %d check(s) failed\n", g_fail);
        return 1;
    }
    if (!any) {
        std::fprintf(stderr, "rknpu-i8: no checks ran\n");
        return 77;
    }
    std::fprintf(stderr, "rknpu-i8: all exact-grid checks passed\n");
    return 0;
}
