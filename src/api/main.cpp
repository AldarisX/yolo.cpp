// main.cpp - yolo.cpp CLI
#include "yolo/backend.h"
#include "engine/session.h"
#include "model/model_builder.h"
#include "format/pt.h"
#include "core/base.h"
#include "backends/cpu/cpu_kernels.h"
#include "frontend/image.h"
#include "frontend/post.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using namespace yolo;

static void usage() {
    printf(
        "yolo.cpp - multi-backend YOLO inference\n"
        "\n"
        "usage: yolo --model <model.pt> [options]\n"
        "\n"
        "  --image <file.ppm>      input image (P6 PPM; convert with ffmpeg)\n"
        "  --backend <name>        compute backend: cpu | cpu8 | onednn | hip | vulkan | rknpu (default cpu)\n"
        "                          cpu8 is an experimental CPU INT8 backend for quantisation testing\n"
        "  --quant <mode>          loading-time quantisation: none | w8a8 (default none)\n"
        "                          w8a8 quantises 3x3 convs in CPU8, Vulkan or experimental RK3588 RKNPU;\n"
        "                          1x1, depthwise and Detect head stay high precision\n"
        "  --backends              list the backends this binary was built with, then exit\n"
        "  --vk-device <n|name>    pick the Vulkan device by index or name substring\n"
        "  --list-devices          list the Vulkan devices and exit\n"
        "  --threads <n>           CPU threads (built-in CPU default: physical cores)\n"
        "  --cpu-mask <hex|dec>    oneDNN CPU affinity mask; overrides oneDNN --threads\n"
        "  --conf <f>              confidence threshold (default 0.25)\n"
        "  --iou <f>               NMS IoU threshold (default 0.45)\n"
        "  --max <n>               max detections to print (default 20)\n"
        "  --out <file.ppm>        write image with boxes drawn\n"
        "  --bench <n>             benchmark: run n times after one warmup\n"
        "  --top <k>               print k slowest nodes and per-op totals (default 0)\n"
        "  --dump-graph            print the layer summary while building\n"
        "  --compare               run cpu and the selected backend, diff graph outputs\n"
        "  --fp16                  fp16 storage: AArch64 CPU, oneDNN, HIP, Vulkan (default fp32 accumulation);\n"
        "                          x86 CPU falls back to fp32; rknpu always computes in fp16\n"
        "  --cpu <auto|isa>        CPU target: auto (default) or an ISA of this build\n"
        "                          (x86: avx512, avx2, sse4.2; AArch64: neon); explicit x86 tiers fall back\n"
        "  --avx512 <0|1>          x86 alias: 1=AVX-512 (default), 0=AVX2; falls back to lower SIMD\n"
        "  --no-avx512             alias for --avx512 0 (x86 only)\n"
        "  --dump-input <file>     dump the letterboxed NCHW fp32 input\n"
        "  --dump-node <name>      dump a named graph node (requires --dump-node-out)\n"
        "  --dump-node-out <file>  output path for --dump-node\n"
        "  --dump-layers <dir>     dump every layer output as layer_<n>.f32\n"
        "  --json <file>           save all detections as JSON\n"
        "  --quiet                 suppress metadata/progress, print detections only\n"
        "  -h, --help              show this help\n");
}

static int run(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::string model_path, image_path, out_path, backend_name = "cpu", dump_input, dump_node, dump_node_path,
        dump_layers, json_path, vk_device, cpu_mask, cpu_name = "auto";
    int threads = 0, bench = 0, topk = 0, maxdet = 20;
    float conf = 0.25f, iou = 0.45f;
    QuantMode quant = QuantMode::None;
    bool dump_graph = false, quiet = false, compare = false, fp16 = false, avx512 = true, avx512_explicit = false,
         list_devices = false, list_backends = false;

    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> std::string {
            if (i + 1 >= argc) fail(std::string("missing value for ") + what);
            return argv[++i];
        };
        if (a == "--model") model_path = next("--model");
        else if (a == "--image") image_path = next("--image");
        else if (a == "--backend") backend_name = next("--backend");
        else if (a == "--threads") threads = atoi(next("--threads").c_str());
        else if (a == "--cpu-mask") cpu_mask = next("--cpu-mask");
        else if (a == "--conf") conf = (float)atof(next("--conf").c_str());
        else if (a == "--iou") iou = (float)atof(next("--iou").c_str());
        else if (a == "--max") maxdet = atoi(next("--max").c_str());
        else if (a == "--out") out_path = next("--out");
        else if (a == "--bench") bench = atoi(next("--bench").c_str());
        else if (a == "--top") topk = atoi(next("--top").c_str());
        else if (a == "--dump-graph") dump_graph = true;
        else if (a == "--quiet") quiet = true;
        else if (a == "--compare") compare = true;
        else if (a == "--fp16") fp16 = true;
        else if (a == "--quant") {
            const std::string q = next("--quant");
            if (q == "none") quant = QuantMode::None;
            else if (q == "w8a8") quant = QuantMode::W8A8;
            else fail("unknown --quant mode '" + q + "' (available: none, w8a8)");
        }
        else if (a == "--cpu") cpu_name = next("--cpu");
        else if (a == "--avx512") {
            avx512 = next("--avx512") != "0";
            avx512_explicit = true;
        } else if (a == "--no-avx512") {
            avx512 = false;
            avx512_explicit = true;
        }
        else if (a == "--dump-input") dump_input = next("--dump-input");
        else if (a == "--dump-node") dump_node = next("--dump-node");
        else if (a == "--dump-node-out") dump_node_path = next("--dump-node-out");
        else if (a == "--dump-layers") dump_layers = next("--dump-layers");
        else if (a == "--json") json_path = next("--json");
        else if (a == "--vk-device") vk_device = next("--vk-device");
        else if (a == "--list-devices") list_devices = true;
        else if (a == "--backends") list_backends = true;
        else if (a == "-h" || a == "--help") { usage(); return 0; }
        else fail("unknown argument: " + a);
    }

    if (list_backends) {
        const auto names = backend_registry().names();
        for (size_t i = 0; i < names.size(); i++) {
            if (i) printf(" ");
            printf("%s", names[i].c_str());
        }
        printf("\n");
        return 0;
    }

    if (list_devices) {
        const BackendDescriptor* vk = backend_registry().find("vulkan");
        if (!vk || !vk->list_devices) {
            printf("this build has no Vulkan backend (configure with -DYOLO_VULKAN=ON)\n");
            return 1;
        }
        const auto devs = vk->list_devices();
        if (devs.empty()) {
            printf("no Vulkan devices found\n");
            return 1;
        }
        printf("%-3s %-34s %-10s %-10s %-4s %-8s %s\n", "#", "name", "type", "api", "sgs", "vram", "capabilities");
        for (const auto& d : devs) {
            char caps[160];
            snprintf(caps, sizeof(caps), "cooperative_matrix=%s shader_float16=%s 16bit_storage=%s "
                     "subgroup_rotate=%s memory_priority=%s",
                     d.cooperative_matrix ? "yes" : "no", d.shader_float16 ? "yes" : "no",
                     d.storage_16bit ? "yes" : "no", d.subgroup_rotate ? "yes" : "no",
                     d.memory_priority ? "yes" : "no");
            printf("%-3d %-34s %-10s %u.%u.%-3u %-4u %5.1f GiB %s\n", d.index, d.name.c_str(), d.type.c_str(),
                   (d.api >> 22) & 0x7f, (d.api >> 12) & 0x3ff, d.api & 0xfff, d.subgroup, d.vram_gb, caps);
        }
        return 0;
    }
    if (model_path.empty()) { usage(); return 1; }

    if (!cpu_mask.empty()) {
#if defined(_WIN32)
        _putenv_s("YOLO_CPU_MASK", cpu_mask.c_str());
#else
        setenv("YOLO_CPU_MASK", cpu_mask.c_str(), 1);
#endif
    }
    // --cpu names an ISA of this build; --avx512 stays an x86 compatibility alias.
    int cpu_target = kCpuTargetAuto;
    if (cpu_name != "auto") {
        cpu_target = cpu_target_from_name(cpu_name.c_str());
        if (cpu_target < 0) {
            std::string known;
            for (int i = 0; i < cpu_target_count(); i++) {
                if (!known.empty()) known += ", ";
                known += cpu_target_isa(i);
            }
            fail("unknown CPU target '" + cpu_name + "' (available: auto, " + known + ")");
        }
    } else if (avx512_explicit) {
#if defined(__aarch64__) || defined(_M_ARM64) || defined(__arm64__)
        (void)avx512;
        fail("--avx512 / --no-avx512 are x86-only; use --cpu neon on AArch64");
#else
        cpu_target = avx512 ? kCpuTargetAvx512 : kCpuTargetAvx2;
#endif
    }

    try {
        int vk_dev = -1;
        if (backend_name == "vulkan" || backend_name == "vk") {
            if (!vk_device.empty()) {
                char* end = nullptr;
                const long v = std::strtol(vk_device.c_str(), &end, 10);
                if (end && *end == '\0') {
                    vk_dev = (int)v;
                } else {
                    const auto devs = backend_registry().list_devices("vulkan");
                    for (const auto& d : devs)
                        if (d.name.find(vk_device) != std::string::npos) {
                            vk_dev = d.index;
                            break;
                        }
                    if (vk_dev < 0) fail("no Vulkan device matches: " + vk_device);
                }
            }
        }
        SessionOptions so;
        so.backend = backend_name;
        so.threads = threads;
        so.fp16 = fp16;
        so.quant = quant;
        so.device = vk_dev;
        so.cpu_target = (backend_name == "cpu" || backend_name == "cpu8" ||
                         backend_name == "cpu-int8" || backend_name == "int8") ? cpu_target : -1;
        so.dump_graph = dump_graph;
        so.request_timings = topk > 0;
        const auto t_load0 = std::chrono::high_resolution_clock::now();
        auto session = Session::open(model_path, so);
        Model& m = session->model();
        Backend& be = session->backend();
        const auto t_load1 = std::chrono::high_resolution_clock::now();
        if (!quiet)
            printf("model: %s family=%s nc=%d reg_max=%d nodes=%zu weights=%.1f MB (load %.0f ms)\n", model_path.c_str(),
                   m.meta.family.c_str(), m.meta.nc, m.meta.reg_max, m.g.nodes.size(),
                   [&] {
                       size_t b = 0;
                       for (auto& t : m.tensors)
                           if (t.kind == TensorKind::Weight || t.kind == TensorKind::Bias) b += t.host.size() * 4;
                       return (double)b / 1e6;
                   }(),
                   std::chrono::duration<double, std::milli>(t_load1 - t_load0).count());
        if (!quiet) printf("backend: %s\n", be.name());

        std::vector<float> input;
        LetterboxInfo lb;
        Image img;
        if (!image_path.empty()) {
            img = load_ppm(image_path);
            lb = letterbox(img, m.meta.imgsz, input);
            if (!quiet) printf("image: %s %dx%d -> %dx%d (scale %.4f, pad %d,%d)\n", image_path.c_str(), img.w, img.h,
                               lb.in_w, lb.in_h, lb.scale, lb.pad_x, lb.pad_y);
        } else {
            img.w = img.h = m.meta.imgsz;
            img.rgb.assign((size_t)img.w * img.h * 3, 114);
            lb = letterbox(img, m.meta.imgsz, input);
        }

        if (compare) {
            BackendOptions cpu_bo;
            cpu_bo.threads = threads;
            cpu_bo.cpu_target = cpu_target;
            auto be_cpu = backend_registry().create("cpu", cpu_bo);
            be_cpu->prepare(m);
            be_cpu->set_input(m.input_tid, input.data());
            be_cpu->run();
            be.set_input(m.input_tid, input.data());
            be.run();
            double worst = 0;
            std::string worst_name;
            for (size_t i = 0; i < m.g.outputs.size(); i++) {
                const int tid = m.g.outputs[i];
                std::vector<float> a((size_t)m.D(tid).elems()), b((size_t)m.D(tid).elems());
                be_cpu->get(tid, a.data());
                be.get(tid, b.data());
                double maxd = 0, sum = 0, na = 0, nb = 0, sq = 0, amax = 0;
                for (size_t k = 0; k < a.size(); k++) {
                    const double d = (double)a[k] - b[k];
                    maxd = std::max(maxd, std::fabs(d));
                    sq += d * d;
                    amax = std::max(amax, (double)std::fabs(a[k]));
                    sum += (double)a[k] * b[k];
                    na += (double)a[k] * a[k];
                    nb += (double)b[k] * b[k];
                }
                const double cos = (na > 0 && nb > 0) ? sum / std::sqrt(na * nb) : 0;
                const double rms = a.empty() ? 0 : std::sqrt(sq / (double)a.size());
                // max|ref| and rms put max|diff| in context: 0.5 on a logit of 30 is 1.7%,
                // and the detection stage only sees the argmax / sigmoid of these values.
                printf("output %zu%s: max|diff|=%.3e  rms=%.3e  max|ref|=%.3f  cos=%.6f\n", i,
                       m.D(tid).str().c_str(), maxd, rms, amax, cos);
                if (maxd > worst) { worst = maxd; worst_name = m.D(tid).str(); }
            }
            printf("worst output %s: max|diff|=%.3e\n", worst_name.c_str(), worst);
            return worst < 1e-2 ? 0 : 2;
        }

        if (!dump_input.empty()) {
            FILE* f = fopen(dump_input.c_str(), "wb");
            if (!f) fail("cannot write " + dump_input);
            fwrite(input.data(), sizeof(float), input.size(), f);
            fclose(f);
            if (!quiet) printf("wrote %s (%zu floats)\n", dump_input.c_str(), input.size());
        }

        be.set_input(m.input_tid, input.data());
        be.run();  // warmup

        double run_ms = 0;
        const int reps = bench > 0 ? bench : 1;
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < reps; i++) be.run();
        auto t1 = std::chrono::high_resolution_clock::now();
        run_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;

        std::vector<std::vector<float>> head_data;
        std::vector<Head> heads;
        for (size_t i = 0; i < m.g.outputs.size(); i++) {
            const int tid = m.g.outputs[i];
            head_data.emplace_back((size_t)m.D(tid).elems());
            be.get(tid, head_data.back().data());
            Head h;
            h.data = head_data.back().data();
            h.desc = m.D(tid);
            h.stride = m.meta.strides.empty() ? 8 << i : m.meta.strides[i];
            heads.push_back(h);
        }

        if (!dump_layers.empty()) {
            std::filesystem::create_directories(dump_layers);
            for (size_t i = 0; i < m.layer_out.size(); i++) {
                const int tid = m.layer_out[i];
                if (tid < 0) continue;
                std::vector<float> buf((size_t)m.D(tid).elems());
                be.get(tid, buf.data());
                const std::string path = dump_layers + "/layer_" + std::to_string(i) + ".f32";
                FILE* f = fopen(path.c_str(), "wb");
                if (!f) fail("cannot write " + path);
                fwrite(buf.data(), sizeof(float), buf.size(), f);
                fclose(f);
                printf("layer %zu %s\n", i, m.D(tid).str().c_str());
            }
        }

        if (!dump_node.empty()) {
            bool found = false;
            for (auto& nd : m.g.nodes) {
                if (nd.name != dump_node) continue;
                const int tid = nd.out[0];
                std::vector<float> buf((size_t)m.D(tid).elems());
                be.get(tid, buf.data());
                FILE* f = fopen(dump_node_path.c_str(), "wb");
                if (!f) fail("cannot write " + dump_node_path);
                fwrite(buf.data(), sizeof(float), buf.size(), f);
                fclose(f);
                printf("dumped node %s %s -> %s (%zu floats)\n", dump_node.c_str(), m.D(tid).str().c_str(),
                       dump_node_path.c_str(), buf.size());
                found = true;
                break;
            }
            if (!found) fail("no node named " + dump_node);
        }

        const auto t2 = std::chrono::high_resolution_clock::now();
        auto boxes = decode_heads(heads, m.meta, lb, conf);
        const size_t raw = boxes.size();
        if (!m.meta.end2end) boxes = nms(boxes, iou);
        const auto t3 = std::chrono::high_resolution_clock::now();
        const double post_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

        if (!quiet) {
            printf("inference: %.2f ms (%.1f FPS)  post: %.2f ms  raw=%zu kept=%zu\n", run_ms, 1000.0 / run_ms,
                   post_ms, raw, boxes.size());
        }
        std::sort(boxes.begin(), boxes.end(), [](const Box& a, const Box& b) { return a.score > b.score; });
        for (int i = 0; i < (int)boxes.size() && i < maxdet; i++) {
            const Box& b = boxes[(size_t)i];
            const char* name = (b.cls >= 0 && b.cls < (int)m.meta.names.size()) ? m.meta.names[(size_t)b.cls].c_str() : "?";
            printf("  %-14s %.3f  [%.1f, %.1f, %.1f, %.1f]\n", name, b.score, b.x1, b.y1, b.x2, b.y2);
        }

        if (!json_path.empty()) {
            FILE* f = fopen(json_path.c_str(), "w");
            if (!f) fail("cannot write " + json_path);
            std::string model_escaped;
            for (char ch : model_path) {
                if (ch == '\\' || ch == '"') model_escaped += '\\';
                model_escaped += ch;
            }
            fprintf(f, "{\n \"model\": \"%s\",\n \"family\": \"%s\",\n \"width\": %d,\n \"height\": %d,\n", model_escaped.c_str(),
                    m.meta.family.c_str(), img.w, img.h);
            fprintf(f, " \"imgsz\": %d,\n \"scale\": %.9f,\n \"pad_x\": %d,\n \"pad_y\": %d,\n", m.meta.imgsz, lb.scale,
                    lb.pad_x, lb.pad_y);
            fprintf(f, " \"detections\": [\n");
            for (size_t i = 0; i < boxes.size(); i++) {
                const Box& b = boxes[i];
                const char* name = (b.cls >= 0 && b.cls < (int)m.meta.names.size()) ? m.meta.names[(size_t)b.cls].c_str() : "?";
                fprintf(f, "  {\"cls\": %d, \"name\": \"%s\", \"score\": %.6f, \"x1\": %.3f, \"y1\": %.3f, \"x2\": %.3f, \"y2\": %.3f}%s\n",
                        b.cls, name, b.score, b.x1, b.y1, b.x2, b.y2, (i + 1 < boxes.size()) ? "," : "");
            }
            fprintf(f, " ]\n}\n");
            fclose(f);
            if (!quiet) printf("wrote %s (%zu detections)\n", json_path.c_str(), boxes.size());
        }

        if (!out_path.empty()) {
            for (auto& b : boxes) {
                draw_box(img, b.x1, b.y1, b.x2, b.y2, 255, 0, 0, 3);
            }
            save_ppm(out_path, img);
            if (!quiet) printf("wrote %s\n", out_path.c_str());
        }

        if (topk > 0) {
            auto tm = be.timings();
            std::sort(tm.begin(), tm.end(), [](const Timing& a, const Timing& b) { return a.ms > b.ms; });
            double total = 0;
            for (auto& t : tm) total += t.ms;
            printf("\ntop %d ops (total %.2f ms):\n", topk, total);
            if (tm.empty()) printf("  (backend reported no timings)\n");
            for (int i = 0; i < topk && i < (int)tm.size(); i++)
                printf("  %10.6f ms  %5.1f%%  %-10s %s\n", tm[(size_t)i].ms,
                       total > 0 ? 100.0 * tm[(size_t)i].ms / total : 0.0, tm[(size_t)i].op.c_str(),
                       tm[(size_t)i].node.c_str());
            // group by op type
            std::vector<std::pair<std::string, double>> bytype;
            for (auto& t : tm) {
                bool found = false;
                for (auto& x : bytype)
                    if (x.first == t.op) { x.second += t.ms; found = true; break; }
                if (!found) bytype.emplace_back(t.op, t.ms);
            }
            std::sort(bytype.begin(), bytype.end(), [](auto& a, auto& b) { return a.second > b.second; });
            printf("by op type:\n");
            for (auto& x : bytype)
                printf("  %10.6f ms  %5.1f%%  %s\n", x.second, total > 0 ? 100.0 * x.second / total : 0.0,
                       x.first.c_str());
        }
    } catch (const std::exception& e) {
        printf("error: %s\n", e.what());
        return 1;
    }
    return 0;
}

int main(int argc, char** argv) {
    // the argument parser throws on an unknown flag; without this wrapper that exception
    // leaves main uncaught, which on Windows aborts (0xC0000409) with no message at all
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
