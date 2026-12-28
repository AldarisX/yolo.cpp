// onednn_common.h - small helpers shared by the oneDNN backend / conv translation units.
#pragma once
#include "yolo/graph.h"
#include "core/base.h"

#include <oneapi/dnnl/dnnl.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace yolo {

using dnnl::algorithm;
using dnnl::engine;
using dnnl::memory;
using data_type = memory::data_type;
using format_tag = memory::format_tag;
using dnnl::primitive;
using dnnl::primitive_attr;
using dnnl::prop_kind;
using dnnl::stream;

uint64_t parse_cpu_mask(const char* text, bool& ok);
void apply_cpu_mask(uint64_t mask);
uint16_t f32_to_f16(float value);
void floats_to_half(const float* src, uint16_t* dst, int64_t n);
void halves_to_floats(const uint16_t* src, float* dst, int64_t n);
memory::dims dims4(const TensorDesc& d);
memory::desc md4(const TensorDesc& d, format_tag tag = format_tag::nchw, data_type dt = data_type::f32);
int64_t index4(int n, int c, int h, int w, const int dims[4]);
void copy_4d(const float* src, const TensorDesc& sd, float* dst, const TensorDesc& dd);
void copy_concat(const Model& m, const Node& nd, const std::vector<std::vector<float>>& act);
void copy_split(const Model& m, const Node& nd, const std::vector<std::vector<float>>& act);
void copy_transpose(const Model& m, const Node& nd, const std::vector<std::vector<float>>& act);
void upsample_nearest(const Model& m, const Node& nd, const std::vector<std::vector<float>>& act);
void maxpool_local(const Model& m, const Node& nd, const std::vector<std::vector<float>>& act);
void local_unary(const Model& m, const Node& nd, const std::vector<std::vector<float>>& act, int kind);
void local_binary(const Model& m, const Node& nd, const std::vector<std::vector<float>>& act, int kind);

}  // namespace yolo
