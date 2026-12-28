// image.h - PPM IO, letterbox, drawing (no external deps)
#pragma once
#include "yolo/graph.h"

#include <string>
#include <vector>

namespace yolo {

struct Image {
    int w = 0, h = 0;
    std::vector<uint8_t> rgb;  // HWC, 3 bytes per pixel
    uint8_t* at(int x, int y) { return &rgb[((size_t)y * w + x) * 3]; }
};

Image load_ppm(const std::string& path);
void save_ppm(const std::string& path, const Image& img);

struct LetterboxInfo {
    float scale = 1.f;
    int pad_x = 0, pad_y = 0;
    int in_w = 0, in_h = 0;
};

// returns NCHW fp32 (1,3,S,S), pad value 114 like ultralytics
LetterboxInfo letterbox(const Image& src, int size, std::vector<float>& out);

void draw_box(Image& img, float x1, float y1, float x2, float y2, uint8_t r, uint8_t g, uint8_t b, int thickness = 2);

}  // namespace yolo
