// OneDnnBackend declaration.
#pragma once
#include "yolo/backend.h"
#include "backends/onednn/onednn_common.h"

#include <chrono>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>
namespace yolo {

class OneDnnBackend : public Backend {
public:explicit OneDnnBackend(int threads);
const char* name() const override;
void prepare(Model& m) override;
void set_input(int tid, const float* data) override;
void run() override;
void get(int tid, float* dst) override;
void request_timings(bool on) override;
std::vector<Timing> timings() const override;
private:struct Step {
        std::function<void()> run;
    };static double now_ms();
float* act(int tid);
const float* act(int tid) const;
const float* weight_data(const Model& m, int tid) const;
void sync_inputs(const Node& nd);
void store_outputs(const Node& nd);
void build_conv(Model& m, const Node& nd, size_t node_index);
bool build_conv_f16(Model& m, const Node& nd, size_t node_index);
void build_conv_f32(Model& m, const Node& nd, size_t node_index);
void build_matmul(Model& m, const Node& nd, size_t node_index);
void build_softmax(Model& m, const Node& nd, size_t node_index);
void build_local(Model& m, const Node& nd, size_t node_index, int kind);
void build_binary(Model& m, const Node& nd, size_t node_index, int kind);
void build_concat(Model& m, const Node& nd, size_t node_index);
void build_split(Model& m, const Node& nd, size_t node_index);
void build_maxpool(Model& m, const Node& nd, size_t node_index);
void build_upsample(Model& m, const Node& nd, size_t node_index);
void build_transpose(Model& m, const Node& nd, size_t node_index);
void build_reshape(Model& m, const Node& nd, size_t node_index);
void build_identity(size_t node_index);
Model* model_ = nullptr;int threads_ = 0;std::string cpu_mask_;engine engine_;stream stream_;std::string name_ = "onednn";bool fp16_ = false;std::vector<std::vector<float>> act_;std::vector<std::vector<uint16_t>> half_;std::map<int, std::vector<float>> quant_weights_;std::map<int, std::vector<uint16_t>> weights_h_;std::map<int, std::vector<float>> packed_;std::map<int, std::vector<uint16_t>> packed_h_;std::map<int, std::vector<float>> packed_bias_f16_;std::map<size_t, std::vector<float>> conv_src_tmp_;std::map<size_t, std::vector<float>> conv_dst_tmp_;std::map<size_t, std::vector<uint16_t>> conv_src_h_tmp_;std::map<size_t, std::vector<uint16_t>> conv_dst_h_tmp_;std::vector<char> direct_half_out_;std::vector<Step> steps_;std::vector<Timing> timings_;bool want_timings_ = false;};

}  // namespace yolo
