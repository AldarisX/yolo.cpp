#include "backends/onednn/onednn_backend.h"
#include "backends/onednn/onednn_common.h"
#include "core/base.h"

#include <oneapi/dnnl/dnnl.hpp>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sched.h>
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace yolo {

void OneDnnBackend::build_conv(Model& m, const Node& nd, size_t node_index) {
        if (fp16_ && build_conv_f16(m, nd, node_index)) return;
        build_conv_f32(m, nd, node_index);
    }

bool OneDnnBackend::build_conv_f16(Model& m, const Node& nd, size_t node_index) {
        const ConvAttrs& a = nd.conv;
        const TensorDesc in = m.D(nd.in[0]);
        const TensorDesc out = m.D(nd.out[0]);
        const int oc = out.c;
        const int icg = in.c / a.groups;

        const memory::desc plain_src_md = md4(in, format_tag::nchw, data_type::f16);
        const memory::desc plain_dst_md = md4(out, format_tag::nchw, data_type::f16);
        const memory::desc src_md = md4(in, format_tag::any, data_type::f16);
        const memory::desc dst_md = md4(out, format_tag::any, data_type::f16);
        const memory::desc wei_src_md = a.groups == 1
                ? memory::desc({oc, icg, a.kh, a.kw}, data_type::f16, format_tag::oihw)
                : memory::desc({a.groups, oc / a.groups, icg, a.kh, a.kw},
                               data_type::f16, format_tag::goihw);
        const memory::desc wei_any_md = a.groups == 1
                ? memory::desc({oc, icg, a.kh, a.kw}, data_type::f16, format_tag::any)
                : memory::desc({a.groups, oc / a.groups, icg, a.kh, a.kw},
                               data_type::f16, format_tag::any);
        const memory::desc bias_md({oc}, data_type::f32, format_tag::x);

        primitive_attr attr;
        if (a.act == 1) {
            dnnl::post_ops ops;
            ops.append_eltwise(algorithm::eltwise_swish, 1.0f, 0.0f);
            attr.set_post_ops(ops);
        }

        dnnl::convolution_forward::primitive_desc pd;
        try {
            pd = dnnl::convolution_forward::primitive_desc(
                    engine_, prop_kind::forward_inference, algorithm::convolution_direct,
                    src_md, wei_any_md, bias_md, dst_md, {a.sh, a.sw}, {a.dh - 1, a.dw - 1},
                    {a.ph, a.pw}, {a.ph, a.pw}, attr);
        } catch (const std::exception&) {
            return false;
        }

        const memory::desc wei_dst_md = pd.weights_desc();
        if (wei_dst_md.get_size() % sizeof(uint16_t) != 0
                || pd.bias_desc().get_size() % sizeof(float) != 0)
            return false;
        packed_h_[nd.in[1]].assign((size_t)(wei_dst_md.get_size() / sizeof(uint16_t)), 0);
        packed_bias_f16_[nd.in[2]].assign((size_t)(pd.bias_desc().get_size() / sizeof(float)), 0.0f);

        memory wei_src(wei_src_md, engine_, const_cast<uint16_t*>(weights_h_.at(nd.in[1]).data()));
        memory wei_dst(wei_dst_md, engine_, packed_h_[nd.in[1]].data());
        dnnl::reorder(wei_src, wei_dst).execute(stream_, wei_src, wei_dst);
        memory bias_src(bias_md, engine_, const_cast<float*>(m.T(nd.in[2]).host.data()));
        memory bias_dst(pd.bias_desc(), engine_, packed_bias_f16_[nd.in[2]].data());
        dnnl::reorder(bias_src, bias_dst).execute(stream_, bias_src, bias_dst);

        const memory::desc conv_src_md = pd.src_desc();
        const memory::desc conv_dst_md = pd.dst_desc();
        if (conv_src_md.get_size() % sizeof(uint16_t) != 0
                || conv_dst_md.get_size() % sizeof(uint16_t) != 0)
            return false;
        conv_src_h_tmp_[node_index].assign((size_t)(conv_src_md.get_size() / sizeof(uint16_t)), 0);
        conv_dst_h_tmp_[node_index].assign((size_t)(conv_dst_md.get_size() / sizeof(uint16_t)), 0);

        memory src_plain(plain_src_md, engine_, half_[(size_t)nd.in[0]].data());
        memory dst_plain(plain_dst_md, engine_, half_[(size_t)nd.out[0]].data());
        memory src_conv(conv_src_md, engine_, conv_src_h_tmp_[node_index].data());
        memory dst_conv(conv_dst_md, engine_, conv_dst_h_tmp_[node_index].data());
        dnnl::reorder rin(src_plain, src_conv);
        dnnl::reorder rout(dst_conv, dst_plain);
        direct_half_out_[node_index] = 1;
        dnnl::convolution_forward prim(pd);
        steps_[node_index].run = [this, rin, rout, prim, src_plain, src_conv,
                                  wei_dst, bias_dst, dst_conv, dst_plain]() mutable {
            rin.execute(stream_, src_plain, src_conv);
            prim.execute(stream_, {{DNNL_ARG_SRC, src_conv}, {DNNL_ARG_WEIGHTS, wei_dst},
                                   {DNNL_ARG_BIAS, bias_dst}, {DNNL_ARG_DST, dst_conv}});
            rout.execute(stream_, dst_conv, dst_plain);
        };
        return true;
    }

void OneDnnBackend::build_conv_f32(Model& m, const Node& nd, size_t node_index) {
        const ConvAttrs& a = nd.conv;
        const TensorDesc in = m.D(nd.in[0]);
        const TensorDesc out = m.D(nd.out[0]);
        const int oc = out.c;
        const int icg = in.c / a.groups;

        const data_type io_dt = data_type::f32;
        const memory::desc plain_src_md = md4(in, format_tag::nchw, io_dt);
        const memory::desc plain_dst_md = md4(out, format_tag::nchw, io_dt);
        const memory::desc src_md = md4(in, format_tag::any);
        const memory::desc dst_md = md4(out, format_tag::any);
        const memory::desc wei_src_md = a.groups == 1
                ? memory::desc({oc, icg, a.kh, a.kw}, io_dt, format_tag::oihw)
                : memory::desc({a.groups, oc / a.groups, icg, a.kh, a.kw},
                               io_dt, format_tag::goihw);
        const memory::desc wei_any_md = a.groups == 1
                ? memory::desc({oc, icg, a.kh, a.kw}, data_type::f32, format_tag::any)
                : memory::desc({a.groups, oc / a.groups, icg, a.kh, a.kw},
                               data_type::f32, format_tag::any);
        const memory::desc bias_md = memory::desc({oc}, data_type::f32, format_tag::x);

        primitive_attr attr;
        if (a.act == 1) {
            dnnl::post_ops ops;
            ops.append_eltwise(algorithm::eltwise_swish, 1.0f, 0.0f);
            attr.set_post_ops(ops);
        }

        const memory::dims strides = {a.sh, a.sw};
        const memory::dims dilates = {a.dh - 1, a.dw - 1};
        const memory::dims pad_l = {a.ph, a.pw};
        const memory::dims pad_r = {a.ph, a.pw};

        dnnl::convolution_forward::primitive_desc pd;
        try {
            pd = dnnl::convolution_forward::primitive_desc(
                    engine_, prop_kind::forward_inference, algorithm::convolution_direct,
                    src_md, wei_any_md, bias_md, dst_md, strides, dilates, pad_l, pad_r, attr);
        } catch (const std::exception& e) {
            throw std::runtime_error(strfmt("oneDNN conv '%s' in=%s out=%s k=%dx%d s=%dx%d p=%dx%d g=%d: %s",
                    nd.name.c_str(), in.str().c_str(), out.str().c_str(), a.kh, a.kw, a.sh, a.sw,
                    a.ph, a.pw, a.groups, e.what()));
        }

        const memory::desc wei_dst_md = pd.weights_desc();
        if (wei_dst_md.get_size() % sizeof(float) != 0)
            throw std::runtime_error("oneDNN conv: packed weights are not float sized");
        packed_[nd.in[1]].assign((size_t)(wei_dst_md.get_size() / sizeof(float)), 0.0f);
        packed_[nd.in[2]].assign((size_t)(pd.bias_desc().get_size() / sizeof(float)), 0.0f);

        memory wei_src(wei_src_md, engine_, const_cast<float*>(weight_data(m, nd.in[1])));
        memory wei_dst(wei_dst_md, engine_, packed_[nd.in[1]].data());
        dnnl::reorder(wei_src, wei_dst).execute(stream_, wei_src, wei_dst);

        memory bias_src(bias_md, engine_, const_cast<float*>(m.T(nd.in[2]).host.data()));
        memory bias_dst(pd.bias_desc(), engine_, packed_[nd.in[2]].data());
        dnnl::reorder(bias_src, bias_dst).execute(stream_, bias_src, bias_dst);

        const memory::desc conv_src_md = pd.src_desc();
        const memory::desc conv_dst_md = pd.dst_desc();
        conv_src_tmp_[node_index].assign((size_t)(conv_src_md.get_size() / sizeof(float)), 0.0f);
        conv_dst_tmp_[node_index].assign((size_t)(conv_dst_md.get_size() / sizeof(float)), 0.0f);

        memory src_plain(plain_src_md, engine_, act(nd.in[0]));
        memory dst_plain(plain_dst_md, engine_, act(nd.out[0]));
        memory src_conv(conv_src_md, engine_, conv_src_tmp_[node_index].data());
        memory dst_conv(conv_dst_md, engine_, conv_dst_tmp_[node_index].data());
        dnnl::reorder rin(src_plain, src_conv);
        dnnl::reorder rout(dst_conv, dst_plain);
        dnnl::convolution_forward prim(pd);
        steps_[node_index].run = [this, rin, rout, prim,
                                  src_plain, src_conv, wei_dst, bias_dst, dst_conv, dst_plain]() mutable {
            rin.execute(stream_, src_plain, src_conv);
            prim.execute(stream_, {{DNNL_ARG_SRC, src_conv}, {DNNL_ARG_WEIGHTS, wei_dst},
                                   {DNNL_ARG_BIAS, bias_dst}, {DNNL_ARG_DST, dst_conv}});
            rout.execute(stream_, dst_conv, dst_plain);
        };
    }

}  // namespace yolo
