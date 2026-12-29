// cpu_int8_avx512.h - AVX-512 VNNI dot products for the CPU INT8 test backend.
#pragma once
#include <cstdint>

namespace yolo {

void cpu_int8_minmax_avx512(const float* x, int64_t n, float* mn, float* mx);
void cpu_int8_quant_avx512(const float* x, uint8_t* q, int64_t n, float inv_scale, float zero);

// col is packed as [mpad/16][K/4][16 outputs][4 k], UINT8; w is INT8 with K padded to 4.
void cpu_int8_dot_vnni(const uint8_t* col, int kpad, int mpad, const int8_t* w, int32_t* out);
// Same, for four output channels at once: reuses each activation block four times.
void cpu_int8_dot_vnni4(const uint8_t* col, int kpad, int mpad, const int8_t* const* w, int32_t* const* out);
void cpu_int8_dot_vnni2(const uint8_t* col, int kpad, int mpad, const int8_t* const* w, int32_t* const* out);
void cpu_int8_dot_vnni8(const uint8_t* col, int kpad, int mpad, const int8_t* const* w, int32_t* const* out);
void cpu_int8_dot_vnni16(const uint8_t* col, int kpad, int mpad, const int8_t* const* w, int32_t* const* out);
// Direct 3x3 stride-1 pad-1 convolution over a padded UINT8 NCHW input.  w3 stores, for each
// 16-channel output block and (ic, ky), 16 lanes x 4 horizontal int8 taps (the fourth tap is 0).
void cpu_int8_conv3x3_vnni(const uint8_t* qpad, int in_h, int in_w, int out_h, int out_w,
                           int stride, int c, int oc, const int8_t* w3, int32_t* out,
                           int tile_begin, int tile_end);
// Direct 1x1 stride-1 pad-0 convolution over UINT8 NCHW input.  w1 stores, for each
// 16-channel output block and 4-channel input group, 16 lanes x 4 int8 taps.
void cpu_int8_conv1x1_vnni(const uint8_t* qx, int c, int m, int oc,
                           const int8_t* w1, int32_t* out, int tile_begin, int tile_end);

}  // namespace yolo
