// post.h - detection head decode + NMS
#pragma once
#include "yolo/graph.h"
#include "frontend/image.h"

#include <vector>

namespace yolo {

struct Box {
    float x1 = 0, y1 = 0, x2 = 0, y2 = 0;
    float score = 0;
    int cls = -1;
};

struct Head {
    const float* data = nullptr;
    TensorDesc desc;  // [1, no, h, w]
    int stride = 8;
};

// decode ultralytics-style heads into boxes in *original image* coordinates
std::vector<Box> decode_heads(const std::vector<Head>& heads, const Meta& meta, const LetterboxInfo& lb, float conf);

std::vector<Box> nms(std::vector<Box> boxes, float iou_thr);

}  // namespace yolo
