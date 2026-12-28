// post.cpp - head decode (DFL / direct xywh, or end2end xyxy) + NMS
#include "frontend/post.h"
#include "core/base.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace yolo {

static inline float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

static inline void to_original(Box& b, const LetterboxInfo& lb) {
    b.x1 = (b.x1 - (float)lb.pad_x) / lb.scale;
    b.y1 = (b.y1 - (float)lb.pad_y) / lb.scale;
    b.x2 = (b.x2 - (float)lb.pad_x) / lb.scale;
    b.y2 = (b.y2 - (float)lb.pad_y) / lb.scale;
}

// One-to-many head: DFL (reg_max>1) or direct distances, output is centre/size (xywh).
static std::vector<Box> decode_one2many(const std::vector<Head>& heads, const Meta& meta, const LetterboxInfo& lb,
                                        float conf) {
    std::vector<Box> out;
    const int nc = meta.nc;
    const int reg_max = meta.reg_max > 0 ? meta.reg_max : 1;

    for (size_t hi = 0; hi < heads.size(); hi++) {
        const Head& h = heads[hi];
        if (!h.data) continue;
        const int no = h.desc.c;
        const int oh = h.desc.h, ow = h.desc.w;
        const int hw = oh * ow;
        const int nbox = reg_max * 4;
        if (no != nbox + nc) fail(strfmt("head %zu: channels %d != %d+%d", hi, no, nbox, nc));
        const float stride = (float)(meta.strides.empty() ? (8 << hi) : meta.strides[hi]);

        for (int y = 0; y < oh; y++) {
            for (int x = 0; x < ow; x++) {
                const int idx = y * ow + x;
                int best = -1;
                float bestv = -INFINITY;
                for (int c = 0; c < nc; c++) {
                    const float v = h.data[(size_t)(nbox + c) * hw + idx];
                    if (v > bestv) { bestv = v; best = c; }
                }
                const float score = sigmoid(bestv);
                if (score < conf) continue;

                float d[4];
                if (reg_max > 1) {
                    for (int s = 0; s < 4; s++) {
                        float mx = -INFINITY;
                        for (int b = 0; b < reg_max; b++) mx = std::max(mx, h.data[(size_t)(s * reg_max + b) * hw + idx]);
                        float sum = 0, acc = 0;
                        for (int b = 0; b < reg_max; b++) {
                            const float e = std::exp(h.data[(size_t)(s * reg_max + b) * hw + idx] - mx);
                            sum += e;
                            acc += e * (float)b;
                        }
                        d[s] = acc / sum;
                    }
                } else {
                    for (int s = 0; s < 4; s++) d[s] = h.data[(size_t)s * hw + idx];
                }

                const float ax = (float)x + 0.5f, ay = (float)y + 0.5f;
                const float cx = ((ax - d[0]) + (ax + d[2])) * 0.5f * stride;
                const float cy = ((ay - d[1]) + (ay + d[3])) * 0.5f * stride;
                const float bw = (d[0] + d[2]) * stride;
                const float bh = (d[1] + d[3]) * stride;

                Box b;
                b.x1 = cx - bw * 0.5f;
                b.y1 = cy - bh * 0.5f;
                b.x2 = cx + bw * 0.5f;
                b.y2 = cy + bh * 0.5f;
                b.score = score;
                b.cls = best;
                to_original(b, lb);
                out.push_back(b);
            }
        }
    }
    return out;
}

// One-to-one (end2end) head: xyxy relative to the anchor, top-k, no NMS.
static std::vector<Box> decode_end2end(const std::vector<Head>& heads, const Meta& meta, const LetterboxInfo& lb,
                                       float conf) {
    struct Cand {
        float score;
        Box b;
    };
    std::vector<Cand> cands;
    const int nc = meta.nc;
    for (size_t hi = 0; hi < heads.size(); hi++) {
        const Head& h = heads[hi];
        if (!h.data) continue;
        const int no = h.desc.c;
        const int oh = h.desc.h, ow = h.desc.w;
        const int hw = oh * ow;
        if (no != 4 + nc) fail(strfmt("end2end head %zu: channels %d != %d", hi, no, 4 + nc));
        const float stride = (float)(meta.strides.empty() ? (8 << hi) : meta.strides[hi]);
        for (int y = 0; y < oh; y++) {
            for (int x = 0; x < ow; x++) {
                const int idx = y * ow + x;
                int best = -1;
                float bestv = -INFINITY;
                for (int c = 0; c < nc; c++) {
                    const float v = h.data[(size_t)(4 + c) * hw + idx];
                    if (v > bestv) { bestv = v; best = c; }
                }
                const float score = sigmoid(bestv);
                if (score < conf) continue;
                const float ax = (float)x + 0.5f, ay = (float)y + 0.5f;
                Cand cd;
                cd.score = score;
                cd.b.x1 = (ax - h.data[(size_t)0 * hw + idx]) * stride;
                cd.b.y1 = (ay - h.data[(size_t)1 * hw + idx]) * stride;
                cd.b.x2 = (ax + h.data[(size_t)2 * hw + idx]) * stride;
                cd.b.y2 = (ay + h.data[(size_t)3 * hw + idx]) * stride;
                cd.b.score = score;
                cd.b.cls = best;
                to_original(cd.b, lb);
                cands.push_back(cd);
            }
        }
    }
    if (getenv("YOLO_STATS")) {
        float mxb = 0, mxs = 0, mnd = 1e9f, mxd = -1e9f;
        for (auto& cd : cands) { mxs = std::max(mxs, cd.score); }
        for (size_t hi = 0; hi < heads.size(); hi++) {
            const Head& h = heads[hi];
            for (int c = 0; c < nc; c++)
                for (int i = 0; i < h.desc.h * h.desc.w; i++) mxs = std::max(mxs, h.data[(size_t)(4 + c) * h.desc.h * h.desc.w + i]);
        }
        for (size_t hi = 0; hi < heads.size(); hi++) {
            const Head& h = heads[hi];
            for (int s = 0; s < 4; s++)
                for (int i = 0; i < h.desc.h * h.desc.w; i++) {
                    const float v = h.data[(size_t)s * h.desc.h * h.desc.w + i];
                    mnd = std::min(mnd, v); mxd = std::max(mxd, v);
                }
        }
        fprintf(stderr, "stats: n_cand=%zu max_logit=%.4f max_sigmoid=%.4f box[min=%.3f max=%.3f]\n", cands.size(), mxs,
                sigmoid(mxs), mnd, mxd);
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.score > b.score; });
    const size_t keep = std::min<size_t>(cands.size(), (size_t)std::max(1, meta.max_det));
    std::vector<Box> out;
    out.reserve(keep);
    for (size_t i = 0; i < keep; i++) out.push_back(cands[i].b);
    return out;
}

std::vector<Box> decode_heads(const std::vector<Head>& heads, const Meta& meta, const LetterboxInfo& lb, float conf) {
    return meta.end2end ? decode_end2end(heads, meta, lb, conf) : decode_one2many(heads, meta, lb, conf);
}

std::vector<Box> nms(std::vector<Box> boxes, float iou_thr) {
    std::sort(boxes.begin(), boxes.end(), [](const Box& a, const Box& b) { return a.score > b.score; });

    auto iou = [](const Box& a, const Box& b) {
        const float x1 = std::max(a.x1, b.x1), y1 = std::max(a.y1, b.y1);
        const float x2 = std::min(a.x2, b.x2), y2 = std::min(a.y2, b.y2);
        const float w = x2 - x1, h = y2 - y1;
        if (w <= 0 || h <= 0) return 0.f;
        const float inter = w * h;
        const float ua = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
        return ua > 0 ? inter / ua : 0.f;
    };

    // Suppression is class-local, so group by class before the quadratic pass. This keeps the
    // full cross-class NMS scan off the worst-case path (thousands of low-confidence boxes).
    std::unordered_map<int, std::vector<size_t>> groups;
    groups.reserve(64);
    for (size_t i = 0; i < boxes.size(); i++) groups[boxes[i].cls].push_back(i);

    std::vector<char> keep_mask(boxes.size(), 0);
    for (auto& kv : groups) {
        std::vector<size_t>& group = kv.second;
        std::vector<char> dead(group.size(), 0);
        for (size_t gi = 0; gi < group.size(); gi++) {
            if (dead[gi]) continue;
            keep_mask[group[gi]] = 1;
            for (size_t gj = gi + 1; gj < group.size(); gj++)
                if (!dead[gj] && iou(boxes[group[gi]], boxes[group[gj]]) > iou_thr) dead[gj] = 1;
        }
    }

    // Preserve the pre-existing globally score-sorted order.
    std::vector<Box> keep;
    keep.reserve(boxes.size());
    for (size_t i = 0; i < boxes.size(); i++)
        if (keep_mask[i]) keep.push_back(boxes[i]);
    return keep;
}

}  // namespace yolo
