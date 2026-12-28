// cpu_backend.h - CpuBackend declaration (implementations live in cpu_backend/cpu_conv/cpu_ops).
#pragma once
#include "yolo/backend.h"
#include "backends/cpu/cpu_kernels.h"
#include "backends/cpu/cpu_thread_pool.h"
#include "graph/layout.h"
#include "graph/optimize.h"
#include "core/base.h"

#include <chrono>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace yolo {

class CpuBackend : public Backend {
public:explicit CpuBackend(int threads, int cpu_target);
const char* name() const override;
void prepare(Model& m) override;
bool wino_ok(const ConvAttrs& a, const TensorDesc& in, const TensorDesc& od, int ntiles);
static void wino_weight(const float* g, int oc, int ic, float* u);
static void wino_weight4(const float* g, int oc, int ic, float* u);
void prepare_winograd(Model& m);
void do_conv_winograd(Model& m, const Node& nd, const TensorDesc& in, const TensorDesc& od);
void do_conv_winograd4(Model& m, const Node& nd, const TensorDesc& in, const TensorDesc& od);
void set_input(int tid, const float* data) override;
void run() override;
void get(int tid, float* dst) override;
std::vector<Timing> timings() const override;
private:static double now_ms();
static size_t max_col_elems(const Model& m);
void par(int count, const std::function<void(int)>& fn);
float* act(int tid);
int64_t n(int tid) const;
void compute(Model& m, const Node& nd);
void do_conv(Model& m, const Node& nd);
void do_act(Model& m, const Node& nd, int kind);
void do_add(Model& m, const Node& nd);
void do_mul(Model& m, const Node& nd);
void do_binary(Model& m, const Node& nd, int kind);
void do_copy(Model& m, const Node& nd);
int copy_chunks(int64_t elems) const;
void do_copy_runs(Model& m, const std::vector<CopyRun>& runs);
void do_concat(Model& m, const Node& nd);
void do_split(Model& m, const Node& nd);
void do_upsample(Model& m, const Node& nd);
void do_maxpool(Model& m, const Node& nd);
void do_transpose(Model& m, const Node& nd);
void do_matmul(Model& m, const Node& nd);
void do_softmax(Model& m, const Node& nd);
Model* model_ = nullptr; PlanHints hints_;const CpuKernels* kernels_ = nullptr;std::unique_ptr<Pool> pool_;std::string name_ = "cpu";std::vector<std::vector<float>> act_;std::vector<float> col_;std::vector<float> xp_;std::vector<int> koff_;bool xp_valid = false;bool wino_on_ = false;std::map<int, std::vector<float>> wu_;std::map<int, std::vector<float>> wu4_;std::vector<float> wv_, wm_, wzero_;std::vector<Timing> timings_;
struct CpuView { int base = -1; int64_t off = 0; };std::map<int, CpuView> view_;};

}  // namespace yolo
