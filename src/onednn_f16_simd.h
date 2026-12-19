#pragma once

#include <cstdint>

namespace yolo {

// Runtime-dispatched F16C/AVX2 conversion helpers used only by the oneDNN backend.
// SIMD entry points process a multiple of eight elements; callers handle the scalar tail.
bool onednn_f16_simd_available();
void onednn_f16_f32_to_half(const float* src, uint16_t* dst, int64_t n);
void onednn_f16_half_to_f32(const uint16_t* src, float* dst, int64_t n);
void onednn_f16_f32_roundtrip(const float* src, uint16_t* half, float* rounded, int64_t n);
void onednn_f16_round_f32(float* data, int64_t n);

}  // namespace yolo
