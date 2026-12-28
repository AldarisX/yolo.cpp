// image.cpp - PPM IO, letterbox, drawing
#include "frontend/image.h"
#include "core/base.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace yolo {

static void skip_ws(FILE* f) {
    int c;
    for (;;) {
        c = fgetc(f);
        if (c == '#') {
            while (c != '\n' && c != EOF) c = fgetc(f);
            continue;
        }
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        break;
    }
    if (c != EOF) ungetc(c, f);
}

Image load_ppm(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) fail("cannot open image " + path);
    char magic[3] = {0, 0, 0};
    if (fread(magic, 1, 2, f) != 2) fail("bad image header");
    skip_ws(f);
    int maxv = 255;
    if (magic[0] == 'P' && magic[1] == '6') {
        int w = 0, h = 0;
        if (fscanf(f, "%d %d %d", &w, &h, &maxv) != 3) fail("bad PPM header");
        fgetc(f);
        Image img;
        img.w = w;
        img.h = h;
        img.rgb.resize((size_t)w * h * 3);
        if (fread(img.rgb.data(), 1, img.rgb.size(), f) != img.rgb.size()) fail("truncated PPM");
        fclose(f);
        return img;
    }
    fclose(f);
    fail("only binary PPM (P6) is supported; convert with: ffmpeg -i in.jpg in.ppm");
    return Image{};
}

void save_ppm(const std::string& path, const Image& img) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) fail("cannot write " + path);
    fprintf(f, "P6\n%d %d\n255\n", img.w, img.h);
    fwrite(img.rgb.data(), 1, img.rgb.size(), f);
    fclose(f);
}

LetterboxInfo letterbox(const Image& src, int size, std::vector<float>& out) {
    LetterboxInfo info;
    info.scale = std::min((float)size / src.w, (float)size / src.h);
    info.in_w = (int)std::lround(src.w * info.scale);
    info.in_h = (int)std::lround(src.h * info.scale);
    info.in_w = std::min(info.in_w, size);
    info.in_h = std::min(info.in_h, size);
    info.pad_x = (size - info.in_w) / 2;
    info.pad_y = (size - info.in_h) / 2;

    // Only the padding cells need the 114/255 background: every in_w x in_h cell is written
    // below by whichever path runs, so a full 4.9 MB fill per frame is pure waste when the
    // image is not padded (the common case for 4:3/16:9 sources letterboxed to 640).
    if (out.size() != (size_t)3 * size * size) out.assign((size_t)3 * size * size, 114.f / 255.f);
    else if (info.pad_x || info.pad_y) std::fill(out.begin(), out.end(), 114.f / 255.f);
    // Fast path: the source already has the target size, so the bilinear weights below are
    // exactly (1,0) and the result is p00/255. Skipping the resample loop matters because this
    // runs on every frame of every backend (the batch benchmarks feed pre-resized input).
    if (info.in_w == src.w && info.in_h == src.h) {
        for (int y = 0; y < info.in_h; y++) {
            const uint8_t* row = &src.rgb[(size_t)y * src.w * 3];
            float* d0 = &out[((size_t)0 * size + (y + info.pad_y)) * size + info.pad_x];
            float* d1 = &out[((size_t)1 * size + (y + info.pad_y)) * size + info.pad_x];
            float* d2 = &out[((size_t)2 * size + (y + info.pad_y)) * size + info.pad_x];
            for (int x = 0; x < info.in_w; x++) {
                d0[x] = row[x * 3 + 0] * (1.f / 255.f);
                d1[x] = row[x * 3 + 1] * (1.f / 255.f);
                d2[x] = row[x * 3 + 2] * (1.f / 255.f);
            }
        }
        return info;
    }
    const float sx = (float)src.w / info.in_w;
    const float sy = (float)src.h / info.in_h;
    // X geometry is identical on every row; precompute offsets and weights per thread.
    thread_local std::vector<int> xo0, xo1;
    thread_local std::vector<float> wx, iwx;
    xo0.resize((size_t)info.in_w); xo1.resize((size_t)info.in_w);
    wx.resize((size_t)info.in_w); iwx.resize((size_t)info.in_w);
    for (int x = 0; x < info.in_w; x++) {
        const float fx = std::max(0.f, (x + 0.5f) * sx - 0.5f);
        const int x0 = (int)fx;
        xo0[x] = x0 * 3;
        xo1[x] = std::min(src.w - 1, x0 + 1) * 3;
        wx[x] = fx - x0;
        iwx[x] = 1.f - wx[x];
    }
    const float iwy_scale = 1.f / 255.f;
    for (int y = 0; y < info.in_h; y++) {
        const float fy = std::max(0.f, (y + 0.5f) * sy - 0.5f);
        const int y0 = (int)fy;
        const int y1 = std::min(src.h - 1, y0 + 1);
        const float wyv = fy - y0;
        const float iwy = 1.f - wyv;
        const uint8_t* r0 = &src.rgb[(size_t)y0 * src.w * 3];
        const uint8_t* r1 = &src.rgb[(size_t)y1 * src.w * 3];
        float* out0 = &out[((size_t)0 * size + (y + info.pad_y)) * size + info.pad_x];
        float* out1 = &out[((size_t)1 * size + (y + info.pad_y)) * size + info.pad_x];
        float* out2 = &out[((size_t)2 * size + (y + info.pad_y)) * size + info.pad_x];
        for (int x = 0; x < info.in_w; x++) {
            const uint8_t* p00 = r0 + xo0[x];
            const uint8_t* p01 = r0 + xo1[x];
            const uint8_t* p10 = r1 + xo0[x];
            const uint8_t* p11 = r1 + xo1[x];
            const float w = wx[x], iw = iwx[x];
            const float top0 = p00[0] * iw + p01[0] * w;
            const float bot0 = p10[0] * iw + p11[0] * w;
            out0[x] = (top0 * iwy + bot0 * wyv) * iwy_scale;
            const float top1 = p00[1] * iw + p01[1] * w;
            const float bot1 = p10[1] * iw + p11[1] * w;
            out1[x] = (top1 * iwy + bot1 * wyv) * iwy_scale;
            const float top2 = p00[2] * iw + p01[2] * w;
            const float bot2 = p10[2] * iw + p11[2] * w;
            out2[x] = (top2 * iwy + bot2 * wyv) * iwy_scale;
        }
    }
    return info;
}

void draw_box(Image& img, float x1, float y1, float x2, float y2, uint8_t r, uint8_t g, uint8_t b, int t) {
    int ix1 = (int)std::round(x1), iy1 = (int)std::round(y1);
    int ix2 = (int)std::round(x2), iy2 = (int)std::round(y2);
    ix1 = std::max(0, std::min(img.w - 1, ix1));
    iy1 = std::max(0, std::min(img.h - 1, iy1));
    ix2 = std::max(0, std::min(img.w - 1, ix2));
    iy2 = std::max(0, std::min(img.h - 1, iy2));
    for (int i = 0; i < t; i++) {
        for (int x = ix1; x <= ix2; x++) {
            if (iy1 + i < img.h) { uint8_t* p = img.at(x, iy1 + i); p[0] = r; p[1] = g; p[2] = b; }
            if (iy2 - i >= 0) { uint8_t* p = img.at(x, iy2 - i); p[0] = r; p[1] = g; p[2] = b; }
        }
        for (int y = iy1; y <= iy2; y++) {
            if (ix1 + i < img.w) { uint8_t* p = img.at(ix1 + i, y); p[0] = r; p[1] = g; p[2] = b; }
            if (ix2 - i >= 0) { uint8_t* p = img.at(ix2 - i, y); p[0] = r; p[1] = g; p[2] = b; }
        }
    }
}

}  // namespace yolo
