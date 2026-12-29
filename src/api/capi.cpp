// capi.cpp - flat C ABI for the Python (ctypes) binding.
//
// The Python side deliberately needs nothing but ctypes: no pybind11, no Python headers, no
// build-time coupling to a specific interpreter. One opaque handle owns the model and the
// backend; yolo_detect() takes a raw uint8 image buffer so the caller keeps using PIL/cv2 for
// decoding (the engine itself only ever parses PPM, and Python already has better decoders).
#include "yolo/backend.h"
#include "engine/session.h"
#include "model/model_builder.h"
#include "format/pt.h"
#include "core/base.h"
#include "frontend/image.h"
#include "frontend/post.h"
#include "backends/cpu/cpu_kernels.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#ifdef _WIN32
#define YOLO_API __declspec(dllexport)
#else
#define YOLO_API __attribute__((visibility("default")))
#endif

namespace {

using namespace yolo;

struct Handle {
    std::unique_ptr<Session> session;
    std::vector<std::vector<float>> head_buf;
    std::vector<Head> heads;
    std::string names_joined;
};

thread_local std::string g_error;

void set_error(const std::string& msg) { g_error = msg; }

}  // namespace

extern "C" {

YOLO_API const char* yolo_last_error(void) { return g_error.c_str(); }

YOLO_API const char* yolo_version(void) { return "yolo.cpp capi 1"; }

// One line per explicit CPU target of this binary, tab separated:
//   index  name  isa
// name is the display name (e.g. "CPU (AVX-512)") and isa the lowercase key accepted by the
// CLI. Example (x86): "0\tCPU (AVX-512)\tavx512\n". Returns the number of bytes written
// (excluding the terminator).
YOLO_API int yolo_cpu_targets(char* buf, int buflen) {
    std::string out;
    for (int i = 0; i < cpu_target_count(); i++)
        out += strfmt("%d\tCPU (%s)\t%s\n", i, cpu_target_name(i), cpu_target_isa(i));
    if (buf && buflen > 0) {
        const int n = std::min<int>((int)out.size(), buflen - 1);
        std::memcpy(buf, out.data(), (size_t)n);
        buf[n] = '\0';
        return n;
    }
    return (int)out.size();
}

// backend: "cpu", "onednn", "hip", "vulkan" or "rknpu"; threads <= 0 means hardware concurrency.
// rknpu always computes in FP16 (the RK356x NPU has no FP32 path); the fp16 flag is ignored there.
// For backend="cpu", device selects the CPU target: -1=auto, otherwise an index from
// yolo_cpu_targets() (x86: 0=AVX-512, 1=AVX2, 2=SSE4.2; AArch64: 0=NEON). fp16 selects the
// fp16-storage CPU path on AArch64.
YOLO_API void* yolo_open_ex3(const char* model_path, const char* backend, int threads, int fp16, int device,
                             int quant) {
    g_error.clear();
    Handle* h = nullptr;
    try {
        h = new Handle();
        SessionOptions opt;
        opt.backend = backend ? backend : "cpu";
        opt.threads = threads;
        opt.fp16 = fp16 != 0;
        if (quant == 0) opt.quant = QuantMode::None;
        else if (quant == 1) opt.quant = QuantMode::W8A8;
        else fail("unknown quantisation mode");
        if (opt.backend == "cpu" || opt.backend == "cpu8" ||
            opt.backend == "cpu-int8" || opt.backend == "int8") {
            opt.cpu_target = device;   // C ABI: CPU device = ISA target (-1/0/1/2)
            opt.device = -1;
        } else {
            opt.device = device;       // Vulkan device index; other backends ignore it
        }
        h->session = Session::open(model_path, opt);

        // class names, newline separated, for the Python side
        const auto& names = h->session->model().meta.names;
        h->names_joined.clear();
        for (size_t i = 0; i < names.size(); i++) {
            if (i) h->names_joined += '\n';
            h->names_joined += names[i];
        }
        return h;
    } catch (const std::exception& e) {
        set_error(e.what());
        delete h;
        return nullptr;
    }
}

YOLO_API void* yolo_open_ex2(const char* model_path, const char* backend, int threads, int fp16, int device) {
    return yolo_open_ex3(model_path, backend, threads, fp16, device, 0);
}

YOLO_API void* yolo_open_ex(const char* model_path, const char* backend, int threads, int fp16, int device) {
    return yolo_open_ex2(model_path, backend, threads, fp16, device);
}

YOLO_API void* yolo_open(const char* model_path, const char* backend, int threads, int fp16) {
    return yolo_open_ex(model_path, backend, threads, fp16, -1);
}

// One line per Vulkan device, tab separated:
//   index  name  type  api  subgroup  vram_gb  coopmat f16 16bit rotate memprio
// Returns the number of bytes written (excluding the terminator); yolo_list_devices must be
// called once per process before yolo_open_ex.
YOLO_API int yolo_list_devices(char* buf, int buflen) {
    g_error.clear();
    try {
        const BackendDescriptor* vk = backend_registry().find("vulkan");
        if (!vk || !vk->list_devices) {
            set_error("this build has no Vulkan backend");
            return -1;
        }
        std::string out;
        for (const auto& d : vk->list_devices()) {
            out += strfmt("%d\t%s\t%s\t%u.%u.%u\t%u\t%.1f\t%d %d %d %d %d\n", d.index, d.name.c_str(),
                          d.type.c_str(), (d.api >> 22) & 0x7f, (d.api >> 12) & 0x3ff, d.api & 0xfff, d.subgroup,
                          d.vram_gb, (int)d.cooperative_matrix, (int)d.shader_float16, (int)d.storage_16bit,
                          (int)d.subgroup_rotate, (int)d.memory_priority);
        }
        if (buf && buflen > 0) {
            const int n = std::min<int>((int)out.size(), buflen - 1);
            std::memcpy(buf, out.data(), (size_t)n);
            buf[n] = '\0';
            return n;
        }
        return (int)out.size();
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    }
}

YOLO_API void yolo_close(void* handle) { delete static_cast<Handle*>(handle); }

YOLO_API const char* yolo_names(void* handle) {
    Handle* h = static_cast<Handle*>(handle);
    return h ? h->names_joined.c_str() : "";
}

// meta: [ncls, imgsz, max_det_default, end2end] as ints
YOLO_API void yolo_meta(void* handle, int* out4) {
    Handle* h = static_cast<Handle*>(handle);
    if (!h || !out4) return;
    out4[0] = h->session->model().meta.nc;
    out4[1] = h->session->model().meta.imgsz;
    out4[2] = h->session->model().meta.max_det;
    out4[3] = h->session->model().meta.end2end ? 1 : 0;
}

// Raw graph outputs from the most recent yolo_detect() call. Shapes use TensorDesc's
// [n,c,h,w] convention. These are the tensors before box decoding/NMS.
YOLO_API int yolo_output_count(void* handle) {
    Handle* h = static_cast<Handle*>(handle);
    return h ? (int)h->session->model().g.outputs.size() : 0;
}

YOLO_API int yolo_output_shape(void* handle, int index, int* out4) {
    Handle* h = static_cast<Handle*>(handle);
    if (!h || !out4 || index < 0 || index >= (int)h->session->model().g.outputs.size()) return 0;
    const TensorDesc d = h->session->model().D(h->session->model().g.outputs[(size_t)index]);
    out4[0] = d.n;
    out4[1] = d.c;
    out4[2] = d.h;
    out4[3] = d.w;
    return 1;
}

YOLO_API int yolo_output_data(void* handle, int index, float* out, int cap) {
    Handle* h = static_cast<Handle*>(handle);
    if (!h || !out || index < 0 || index >= (int)h->head_buf.size()) return -1;
    const auto& src = h->head_buf[(size_t)index];
    if (cap < (int)src.size()) return -1;
    std::memcpy(out, src.data(), src.size() * sizeof(float));
    return (int)src.size();
}

// data: HWC uint8, 3 bytes per pixel, RGB unless bgr != 0.
// out: capacity >= 6 * (number of returned detections): x1,y1,x2,y2,score,cls
// returns the detection count, or -1 on error.
YOLO_API int yolo_detect(void* handle, const unsigned char* data, int w, int h, int bgr, float conf, float iou,
                         int max_det, float* out, int cap) {
    g_error.clear();
    Handle* hd = static_cast<Handle*>(handle);
    if (!hd || !data || !out || w <= 0 || h <= 0) {
        set_error("bad arguments");
        return -1;
    }
    try {
        Model& m = hd->session->model();

        Image img;
        img.w = w;
        img.h = h;
        img.rgb.resize((size_t)w * h * 3);
        if (bgr) {
            for (size_t i = 0; i < img.rgb.size(); i += 3) {
                img.rgb[i + 0] = data[i + 2];
                img.rgb[i + 1] = data[i + 1];
                img.rgb[i + 2] = data[i + 0];
            }
        } else {
            std::memcpy(img.rgb.data(), data, img.rgb.size());
        }

        std::vector<float> input;
        const LetterboxInfo lb = letterbox(img, m.meta.imgsz, input);

        hd->session->backend().set_input(m.input_tid, input.data());
        hd->session->backend().run();

        hd->head_buf.resize(m.g.outputs.size());
        hd->heads.clear();
        for (size_t i = 0; i < m.g.outputs.size(); i++) {
            const int tid = m.g.outputs[i];
            hd->head_buf[i].resize((size_t)m.D(tid).elems());
            hd->session->backend().get(tid, hd->head_buf[i].data());
            Head h;
            h.data = hd->head_buf[i].data();
            h.desc = m.D(tid);
            h.stride = m.meta.strides.empty() ? 8 << i : m.meta.strides[i];
            hd->heads.push_back(h);
        }

        std::vector<Box> boxes = decode_heads(hd->heads, m.meta, lb, conf);
        if (!m.meta.end2end) boxes = nms(boxes, iou);
        if (max_det > 0 && (int)boxes.size() > max_det) boxes.resize((size_t)max_det);
        if ((int)boxes.size() > cap) boxes.resize((size_t)cap);

        for (size_t i = 0; i < boxes.size(); i++) {
            out[i * 6 + 0] = boxes[i].x1;
            out[i * 6 + 1] = boxes[i].y1;
            out[i * 6 + 2] = boxes[i].x2;
            out[i * 6 + 3] = boxes[i].y2;
            out[i * 6 + 4] = boxes[i].score;
            out[i * 6 + 5] = (float)boxes[i].cls;
        }
        return (int)boxes.size();
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    }
}

// Measures backend->run() only. Input setup, readback and NMS are intentionally excluded.
YOLO_API double yolo_bench(void* handle, const unsigned char* data, int w, int h, int bgr, int reps, int warmup) {
    g_error.clear();
    Handle* hd = static_cast<Handle*>(handle);
    if (!hd || !data || w <= 0 || h <= 0 || reps <= 0) {
        set_error("bad arguments");
        return -1.0;
    }
    try {
        Model& m = hd->session->model();
        Image img;
        img.w = w;
        img.h = h;
        img.rgb.resize((size_t)w * h * 3);
        if (bgr) {
            for (size_t i = 0; i < img.rgb.size(); i += 3) {
                img.rgb[i + 0] = data[i + 2];
                img.rgb[i + 1] = data[i + 1];
                img.rgb[i + 2] = data[i + 0];
            }
        } else {
            std::memcpy(img.rgb.data(), data, img.rgb.size());
        }
        std::vector<float> input;
        letterbox(img, m.meta.imgsz, input);
        hd->session->backend().set_input(m.input_tid, input.data());
        for (int i = 0; i < std::max(0, warmup); i++) hd->session->backend().run();
        const auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < reps; i++) hd->session->backend().run();
        const auto t1 = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1.0;
    }
}

// Same as yolo_detect but renders the boxes into the caller's RGB buffer (HWC, 3 bytes/px).
YOLO_API int yolo_detect_draw(void* handle, unsigned char* data, int w, int h, int bgr, float conf, float iou,
                              int max_det, float* out, int cap) {
    const int n = yolo_detect(handle, data, w, h, bgr, conf, iou, max_det, out, cap);
    if (n <= 0) return n;
    Handle* hd = static_cast<Handle*>(handle);
    Image img;
    img.w = w;
    img.h = h;
    img.rgb.assign(data, data + (size_t)w * h * 3);
    // to RGB for drawing when the caller handed us BGR
    if (bgr) {
        for (size_t i = 0; i < img.rgb.size(); i += 3) std::swap(img.rgb[i], img.rgb[i + 2]);
    }
    static const uint8_t pal[8][3] = {{0, 255, 0},   {255, 128, 0}, {0, 128, 255}, {255, 0, 255},
                                      {255, 255, 0}, {0, 255, 255}, {128, 0, 255}, {255, 0, 0}};
    (void)hd;
    for (int i = 0; i < n; i++) {
        const float* b = out + i * 6;
        const int c = (int)b[5] & 7;
        draw_box(img, b[0], b[1], b[2], b[3], pal[c][0], pal[c][1], pal[c][2], 2);
    }
    if (bgr) {
        for (size_t i = 0; i < img.rgb.size(); i += 3) std::swap(img.rgb[i], img.rgb[i + 2]);
    }
    std::memcpy(data, img.rgb.data(), img.rgb.size());
    return n;
}

}  // extern "C"
