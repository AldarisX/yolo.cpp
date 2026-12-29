// Offline oneDNN W8A8 convolution probe for the yolo.cpp quantization decision.
//
// It is not part of the inference engine.  The benchmark compares an FP32 convolution
// primitive with an INT8-weight / UINT8-activation primitive (FP32 destination and int32
// accumulation) on shapes taken from the native YOLOv8n graph.  The "full" timing includes
// plain-layout reorders around the primitive; the "conv" timing is the packed primitive only.

#include "oneapi/dnnl/dnnl.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace dnnl;

namespace {

struct Shape {
    const char* name;
    int n, ic, ih, iw, oc, kh, kw, sh, sw, ph, pw;
};

double now_ms(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

bool all_ones(std::vector<float>& v, float value) {
    std::fill(v.begin(), v.end(), value);
    return true;
}

struct Timed {
    double conv_ms = 0.0;
    double full_ms = 0.0;
    bool prepared = true;
};

Timed bench_fp32(const engine& eng, stream& strm, const Shape& s, int reps) {
    const memory::dims src_dims = {s.n, s.ic, s.ih, s.iw};
    const memory::dims wei_dims = {s.oc, s.ic, s.kh, s.kw};
    const memory::dims dst_dims = {s.n, s.oc, (s.ih + 2 * s.ph - s.kh) / s.sh + 1,
        (s.iw + 2 * s.pw - s.kw) / s.sw + 1};
    auto plain_src = memory::desc(src_dims, memory::data_type::f32, memory::format_tag::nchw);
    auto plain_dst = memory::desc(dst_dims, memory::data_type::f32, memory::format_tag::nchw);
    auto plain_wei = memory::desc(wei_dims, memory::data_type::f32, memory::format_tag::oihw);
    auto bias_md = memory::desc({s.oc}, memory::data_type::f32, memory::format_tag::a);
    auto src_any = memory::desc(src_dims, memory::data_type::f32, memory::format_tag::any);
    auto dst_any = memory::desc(dst_dims, memory::data_type::f32, memory::format_tag::any);
    auto wei_any = memory::desc(wei_dims, memory::data_type::f32, memory::format_tag::any);
    const memory::dims strides = {s.sh, s.sw};
    const memory::dims dilates = {0, 0};
    const memory::dims pad_l = {s.ph, s.pw};
    const memory::dims pad_r = {s.ph, s.pw};
    auto pd = convolution_forward::primitive_desc(eng, prop_kind::forward_inference,
            algorithm::convolution_direct, src_any, wei_any, bias_md, dst_any, strides, dilates,
            pad_l, pad_r);
    std::vector<char> src_storage(pd.src_desc().get_size(), 0);
    std::vector<char> wei_storage(pd.weights_desc().get_size(), 0);
    std::vector<char> dst_storage(pd.dst_desc().get_size(), 0);
    std::vector<char> bias_storage(pd.bias_desc().get_size(), 0);
    std::vector<char> plain_src_storage(plain_src.get_size(), 0);
    std::vector<char> plain_dst_storage(plain_dst.get_size(), 0);
    std::vector<char> plain_wei_storage(plain_wei.get_size(), 0);

    memory src_in(plain_src, eng, plain_src_storage.data());
    memory src_packed(pd.src_desc(), eng, src_storage.data());
    memory wei_in(plain_wei, eng, plain_wei_storage.data());
    memory wei_packed(pd.weights_desc(), eng, wei_storage.data());
    memory bias(pd.bias_desc(), eng, bias_storage.data());
    memory dst_packed(pd.dst_desc(), eng, dst_storage.data());
    memory dst_out(plain_dst, eng, plain_dst_storage.data());
    reorder r_src(src_in, src_packed);
    reorder r_wei(wei_in, wei_packed);
    reorder r_dst(dst_packed, dst_out);
    convolution_forward conv(pd);
    const auto args = [&] {
        return std::unordered_map<int, memory>{{DNNL_ARG_SRC, src_packed},
            {DNNL_ARG_WEIGHTS, wei_packed}, {DNNL_ARG_BIAS, bias}, {DNNL_ARG_DST, dst_packed}};
    }();

    r_src.execute(strm, src_in, src_packed);
    r_wei.execute(strm, wei_in, wei_packed);
    for (int i = 0; i < 3; ++i) conv.execute(strm, args);
    strm.wait();
    Timed out;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) conv.execute(strm, args);
    out.conv_ms = now_ms(t0) / reps;

    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) {
        r_src.execute(strm, src_in, src_packed);
        conv.execute(strm, args);
        r_dst.execute(strm, dst_packed, dst_out);
    }
    out.full_ms = now_ms(t0) / reps;
    return out;
}

Timed bench_int8(const engine& eng, stream& strm, const Shape& s, int reps) {
    const memory::dims src_dims = {s.n, s.ic, s.ih, s.iw};
    const memory::dims wei_dims = {s.oc, s.ic, s.kh, s.kw};
    const memory::dims dst_dims = {s.n, s.oc, (s.ih + 2 * s.ph - s.kh) / s.sh + 1,
        (s.iw + 2 * s.pw - s.kw) / s.sw + 1};
    auto plain_src = memory::desc(src_dims, memory::data_type::u8, memory::format_tag::nchw);
    auto plain_dst = memory::desc(dst_dims, memory::data_type::f32, memory::format_tag::nchw);
    auto plain_wei = memory::desc(wei_dims, memory::data_type::s8, memory::format_tag::oihw);
    auto bias_md = memory::desc({s.oc}, memory::data_type::f32, memory::format_tag::a);
    auto src_any = memory::desc(src_dims, memory::data_type::u8, memory::format_tag::any);
    auto dst_any = memory::desc(dst_dims, memory::data_type::f32, memory::format_tag::any);
    auto wei_any = memory::desc(wei_dims, memory::data_type::s8, memory::format_tag::any);
    const memory::dims strides = {s.sh, s.sw};
    const memory::dims dilates = {0, 0};
    const memory::dims pad_l = {s.ph, s.pw};
    const memory::dims pad_r = {s.ph, s.pw};
    primitive_attr attr;
    attr.set_scales_mask(DNNL_ARG_SRC, 0);
    attr.set_scales_mask(DNNL_ARG_WEIGHTS, 1);  // per output channel (dimension 0)
    attr.set_scales_mask(DNNL_ARG_DST, 0);
    attr.set_zero_points_mask(DNNL_ARG_SRC, 0);
    auto pd = convolution_forward::primitive_desc(eng, prop_kind::forward_inference,
            algorithm::convolution_direct, src_any, wei_any, bias_md, dst_any, strides, dilates,
            pad_l, pad_r, attr);
    std::vector<char> src_storage(pd.src_desc().get_size(), 0);
    std::vector<char> wei_storage(pd.weights_desc().get_size(), 0);
    std::vector<char> dst_storage(pd.dst_desc().get_size(), 0);
    std::vector<char> bias_storage(pd.bias_desc().get_size(), 0);
    std::vector<char> plain_src_storage(plain_src.get_size(), 0);
    std::vector<char> plain_dst_storage(plain_dst.get_size(), 0);
    std::vector<char> plain_wei_storage(plain_wei.get_size(), 0);
    for (auto& b : {&plain_src_storage, &plain_wei_storage}) {
        for (size_t i = 0; i < b->size(); ++i) (*b)[i] = static_cast<char>((i * 37) & 0x7f);
    }
    std::vector<float> src_scale = {0.02f};
    std::vector<float> wei_scale((size_t)s.oc, 0.01f);
    std::vector<float> dst_scale = {0.0002f};
    std::vector<int32_t> src_zp = {128};
    auto scale_md = [](size_t n) { return memory::desc({(long)n}, memory::data_type::f32, memory::format_tag::a); };
    auto zp_md = [](size_t n) { return memory::desc({(long)n}, memory::data_type::s32, memory::format_tag::a); };
    memory src_scales(scale_md(1), eng, src_scale.data());
    memory wei_scales(scale_md((size_t)s.oc), eng, wei_scale.data());
    memory dst_scales(scale_md(1), eng, dst_scale.data());
    memory src_zero(zp_md(1), eng, src_zp.data());

    memory src_in(plain_src, eng, plain_src_storage.data());
    memory src_packed(pd.src_desc(), eng, src_storage.data());
    memory wei_in(plain_wei, eng, plain_wei_storage.data());
    memory wei_packed(pd.weights_desc(), eng, wei_storage.data());
    memory bias(pd.bias_desc(), eng, bias_storage.data());
    memory dst_packed(pd.dst_desc(), eng, dst_storage.data());
    memory dst_out(plain_dst, eng, plain_dst_storage.data());
    reorder r_src(src_in, src_packed);
    reorder r_wei(wei_in, wei_packed);
    reorder r_dst(dst_packed, dst_out);
    convolution_forward conv(pd);
    const auto args = [&] {
        return std::unordered_map<int, memory>{{DNNL_ARG_SRC, src_packed},
            {DNNL_ARG_WEIGHTS, wei_packed}, {DNNL_ARG_BIAS, bias}, {DNNL_ARG_DST, dst_packed},
            {DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC, src_scales},
            {DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, wei_scales},
            {DNNL_ARG_ATTR_SCALES | DNNL_ARG_DST, dst_scales},
            {DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_SRC, src_zero}};
    }();

    r_src.execute(strm, src_in, src_packed);
    r_wei.execute(strm, wei_in, wei_packed);
    for (int i = 0; i < 3; ++i) conv.execute(strm, args);
    strm.wait();
    Timed out;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) conv.execute(strm, args);
    out.conv_ms = now_ms(t0) / reps;

    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) {
        r_src.execute(strm, src_in, src_packed);
        conv.execute(strm, args);
        r_dst.execute(strm, dst_packed, dst_out);
    }
    out.full_ms = now_ms(t0) / reps;
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    int reps = argc > 1 ? std::atoi(argv[1]) : 20;
    const Shape shapes[] = {
        {"stem_3x3_s2", 1, 3, 640, 640, 16, 3, 3, 2, 2, 1, 1},
        {"c2f_3x3", 1, 16, 160, 160, 16, 3, 3, 1, 1, 1, 1},
        {"stage_3x3_s2", 1, 32, 160, 160, 64, 3, 3, 2, 2, 1, 1},
        {"stage_1x1", 1, 128, 40, 40, 128, 1, 1, 1, 1, 0, 0},
        {"neck_3x3", 1, 128, 40, 40, 128, 3, 3, 1, 1, 1, 1},
    };
    try {
        engine eng(engine::kind::cpu, 0);
        stream strm(eng);
        const dnnl_version_t* ver = dnnl_version();
        std::printf("oneDNN version %d.%d.%d, reps=%d\n", ver->major, ver->minor, ver->patch, reps);
        std::printf("%-16s %8s %8s %8s %8s %8s\n", "shape", "fp32conv", "fp32full", "int8conv", "int8full", "speedup");
        for (const Shape& s : shapes) {
            const Timed f = bench_fp32(eng, strm, s, reps);
            Timed q;
            try {
                q = bench_int8(eng, strm, s, reps);
            } catch (const std::exception& e) {
                std::printf("%-16s fp32 %.2f/%.2f, int8 unavailable: %s\n", s.name, f.conv_ms, f.full_ms, e.what());
                continue;
            }
            std::printf("%-16s %8.2f %8.2f %8.2f %8.2f %7.2fx\n", s.name, f.conv_ms, f.full_ms,
                    q.conv_ms, q.full_ms, f.full_ms / std::max(q.full_ms, 1e-9));
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
