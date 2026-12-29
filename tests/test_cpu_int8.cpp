// test_cpu_int8.cpp - exact-grid check for the experimental CPU INT8 convolution backend.
#include "yolo/backend.h"
#include "yolo/graph.h"
#include "backends/cpu/cpu_kernels.h"
#include <cmath>
#include <cstdio>
#include <algorithm>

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
    // The values below are exactly representable on the dynamic UINT8 / per-channel INT8
    // grids: activations are k/255 in [0,1], and each weight channel has max |w| = 127.
    // Any disagreement with the FP32 backend therefore comes from packing or accumulation.
    const int IC = 8, OC = 4, IH = 5, IW = 5, KH = 3, KW = 3, OH = 5, OW = 5;
    Model m;
    const int x = m.g.add_tensor({1, IC, IH, IW});
    const int w = m.g.add_tensor({OC, IC, KH, KW});
    const int b = m.g.add_tensor({OC});
    const int y = m.g.add_tensor({1, OC, OH, OW});
    m.g.inputs = {x};
    m.g.outputs = {y};
    m.tensors.resize((size_t)m.g.descs.size());
    for (size_t i = 0; i < m.tensors.size(); i++) m.tensors[i].desc = m.g.descs[i];
    m.tensors[(size_t)x].kind = TensorKind::Input;
    m.tensors[(size_t)w].kind = TensorKind::Weight;
    m.tensors[(size_t)b].kind = TensorKind::Bias;
    m.tensors[(size_t)y].kind = TensorKind::Activation;
    m.tensors[(size_t)x].host.resize((size_t)IC * IH * IW);
    for (int c = 0; c < IC; c++)
        for (int i = 0; i < IH * IW; i++)
            m.tensors[(size_t)x].host[(size_t)c * IH * IW + i] = (float)((c * 37 + i * 53 + 7) & 255) / 255.f;
    m.tensors[(size_t)w].host.resize((size_t)OC * IC * KH * KW);
    for (int o = 0; o < OC; o++)
        for (int i = 0; i < IC * KH * KW; i++) {
            int v = ((o * 13 + i * 7) % 251) - 125;
            if (i == 0) v = (o & 1) ? 127 : -127;
            m.tensors[(size_t)w].host[(size_t)o * IC * KH * KW + i] = (float)v;
        }
    for (int o = 0; o < OC; o++) m.tensors[(size_t)b].host.push_back(0.125f * (float)(o - 1));
    Node nd;
    nd.op = Op::Conv;
    nd.in = {x, w, b};
    nd.out = {y};
    nd.conv.kh = KH;
    nd.conv.kw = KW;
    nd.conv.ph = 1;
    nd.conv.pw = 1;
    nd.conv.bias = true;
    nd.name = "exact-grid";
    m.g.nodes.push_back(nd);

    std::vector<float> ref((size_t)m.D(y).elems()), got(ref.size());
    const auto& xin = m.T(x).host;
    const auto& win = m.T(w).host;
    const auto& bin = m.T(b).host;
    for (int o = 0; o < OC; o++)
        for (int oy = 0; oy < OH; oy++)
            for (int ox = 0; ox < OW; ox++) {
                float sum = bin[(size_t)o];
                for (int i = 0; i < IC; i++)
                    for (int ky = 0; ky < KH; ky++)
                        for (int kx = 0; kx < KW; kx++) {
                            const int iy = oy - 1 + ky, ix = ox - 1 + kx;
                            if (iy < 0 || iy >= IH || ix < 0 || ix >= IW) continue;
                            sum += xin[(size_t)i * IH * IW + iy * IW + ix] *
                                   win[((size_t)o * IC + i) * KH * KW + ky * KW + kx];
                        }
                ref[((size_t)o * OH + oy) * OW + ox] = sum;
            }
    const CpuFeatures features = cpu_detect_features();
    std::vector<int> targets = {kCpuTargetAuto, kCpuTargetSse42};
    if (features.avx2) targets.push_back(kCpuTargetAvx2);
    if (features.avx512) targets.push_back(kCpuTargetAvx512);
    for (int target : targets) {
        BackendOptions bo;
        bo.threads = 2;
        bo.cpu_target = target;
        auto q = backend_registry().create("cpu8", bo);
        q->prepare(m);
        q->set_input(x, m.T(x).host.data());
        q->run();
        q->get(y, got.data());
        float max_diff = 0.f;
        for (size_t i = 0; i < ref.size(); i++) max_diff = std::max(max_diff, std::fabs(ref[i] - got[i]));
        std::printf("cpu8 target=%d exact-grid max|diff| = %.6g\n", target, max_diff);
        CHECK(std::isfinite(max_diff));
        CHECK(max_diff < 2e-3f);
    }
    return g_fail ? 1 : 0;
}
