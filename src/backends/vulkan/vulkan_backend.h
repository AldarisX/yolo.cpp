// vulkan_backend.h - VkBackend declaration.
#pragma once
#include "backends/vulkan/vulkan_common.h"
#include "graph/optimize.h"

namespace yolo {

class VkBackend : public Backend {
public:
    explicit VkBackend(int dev, QuantMode quant = QuantMode::None) : want_dev_(dev), quant_(quant) {}
    ~VkBackend() override { teardown(); }

    const char* name() const override { return name_.c_str(); }
    void prepare(Model& m) override;
    void set_input(int tid, const float* data) override;
    void run() override;
    void get(int tid, float* dst) override;
    void record_output_copies();
    void request_timings(bool on) override { want_time_ = on; }
    std::vector<Timing> timings() const override { return timings_; }

private:
    uint32_t esz() const { return fp16_ ? 2u : 4u; }
    const TensorDesc& D(int tid) const { return model_->D(tid); }
    static VkDeviceSize align_up(VkDeviceSize v, VkDeviceSize a) { return a ? ((v + a - 1) / a) * a : v; }

    void create_device();
    void create_cmd();
    void create_layouts();
    VkBuffer make_buffer(VkDeviceSize bytes, VkDeviceSize* off_out = nullptr);
    VkPipeline pipeline(ShId id);
    void probe_fp16_rounding();
    VkDescriptorSet alloc_ds();
    void write_ds(VkDescriptorSet ds, std::initializer_list<VkBuffer> bufs, int output_binding = -1);
    bool find_memory(VkDeviceSize bytes, VkMemoryPropertyFlags flags, uint32_t* out) const;
    void alloc_stage(VkDeviceSize cap);

    void stage_begin();
    void stage_submit();
    void stage_push(const void* src, VkDeviceSize bytes, VkBuffer dst);
    void download(VkBuffer src, void* dst, VkDeviceSize bytes);

    void upload_weights();
    void plan_int8(Model& m);
    void allocate_int8();
    void pack_int8_weights();
    void lower_conv_i8(const Node& nd, int ni);
    void ensure_quantized(int qidx);
    void build_wino_plan(Model& m);
    void upload_wino_weight(const Node& nd, int ni);
    void build_concat_alias();
    void build_views();
    void build_add_fusion();
    void build_reshape_views();
    void build_transpose_matmul_fusion();
    void build_maxpool_chain_fusion();
    bool resolve_view(int tid, VkBuffer& buf, int64_t& off) const;
    void build_commands();
    Cmd& new_cmd(ShId id, const std::string& label);
    void lower(const Node& nd, int ni);
    void lower_conv(const Node& nd, int ni);
    void lower_maxpool_chain(const Node& nd, const std::vector<int>& outputs);
    void lower_matmul(const Node& nd, int ni);
    void emit_copy(const Node& nd, const CopyRun& r);
    void teardown();

    Model* model_ = nullptr;
    int want_dev_ = -1;
    std::string name_ = "vulkan", info_;
    bool fp16_ = false;
    QuantMode quant_ = QuantMode::None;
    bool fp16_native_rne_ = false;
    bool cm_conv_ = false;
    ShId cm_sh_ = S_CONV_CM;
    int cm_tile_oc_ = 64;
    int cm_tile_pq_ = 128;
    bool cm_auto_tile_ = true;
    bool cm_wino_ = false;      // YOLO_VK_COOPMAT=1: cooperative-matrix Winograd GEMM
    bool wino_cm16_ = false;    // use 16x16x16 (else 8x8x16)
    bool f32_shared_ = false;
    bool f16_acc_supported_ = false;
    std::vector<char> f16_acc_node_;  // per graph node: 1 = packed fp16 accumulation
    bool narrow_conv_ = false;
    bool conv_bk32_ = false;
    bool conv_direct_1x1_ = true;
    bool conv_patch_ = true;
    bool conv_patch_s2_ = false;
    int conv_patch_chb_ = 0;
    int conv_threads_ = 0;
    int conv_patch_threads_ = 0;
    uint32_t required_subgroup_ = 0;
    int narrow_max_oc_ = 32;
    bool scalar_elem_ = false;
    int elem2_threads_ = 256;
    int matmul_tile_ = 32;
    bool matmul_half_shared_ = true;
    bool upsample_vec4_ = true;
    bool softmax_subgroup_ = true;
    bool dw_vec4_ = true;
    bool dw_k3s1_ = false;
    bool conv_vec_store_ = false;
    bool maxpool_vec4_ = true;
    int maxpool_chain_threads_ = 0;
    uint32_t nsub_ = 1;
    bool want_time_ = false;
    int cur_node_ = -1;  // node currently being lowered; new_cmd() tags commands with it
    Cmd* cur_cmd_ = nullptr;  // last command created; write_ds() records its read/write buffers
    // A channel-axis Split output is just a slice of its input, so it does not need a buffer of its
    // own: consumers read the source buffer at an element offset instead. This removes the copy
    // commands (and the barrier pair each one dragged in) for every C2f/C3k2 chunk.
    struct View {
        int base = -1;
        int64_t off = 0;
    };
    std::map<int, View> view_;
    struct FusedAdd {
        int target = -1;
        int residual = -1;
    };
    std::map<int, FusedAdd> fused_add_;
    std::map<int, std::vector<int>> fused_maxpool_chain_;
    std::map<int, int> transpose_matmul_b_;
    std::vector<char> skip_node_;
    PlanHints hints_;


    VkInstance inst_ = VK_NULL_HANDLE;
    Probe probe_;
    VkDevice dev_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    VkCommandPool cmdpool_ = VK_NULL_HANDLE;
    VkCommandBuffer cb_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    VkCommandBuffer frame_cb_ = VK_NULL_HANDLE;
    VkFence frame_fence_ = VK_NULL_HANDLE;
    bool frame_recorded_ = false;
    VkDescriptorSetLayout dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout playout_ = VK_NULL_HANDLE;
    VkDescriptorPool dpool_ = VK_NULL_HANDLE;
    VkQueryPool qpool_ = VK_NULL_HANDLE;

    VkDeviceMemory mem_ = VK_NULL_HANDLE;
    VkDeviceSize mem_size_ = 0;
    bool uma_mem_ = false;
    char* arena_map_ = nullptr;
    VkDeviceSize granularity_ = 256;
    std::vector<std::pair<VkBuffer, VkDeviceSize>> binds_;
    std::vector<VkBuffer> owned_;
    std::vector<VkBuffer> tensor_buf_;
    // One buffer spanning the whole device-local allocation. Every tensor already lives inside
    // it, so reading a Concat through this buffer with per-channel offsets makes the copy that
    // used to materialise it unnecessary (see build_concat_alias).
    VkBuffer arena_ = VK_NULL_HANDLE;
    std::vector<VkDeviceSize> tensor_off_;  // byte offset of each tensor inside that allocation
    std::map<int, std::vector<int32_t>> cat_base_;  // concat tensor -> absolute plane offset per channel
    std::map<int, std::vector<int>> cat_src_;       // concat tensor -> the tensors it really reads
    std::map<int, std::vector<uint8_t>> cat_up2_;   // concat tensor -> channel comes from a virtual 2x upsample
    std::map<int, int> virtual_upsample_;           // upsample output -> real source tensor
    bool fuse_upsample_ = false;
    VkBuffer dummy_ = VK_NULL_HANDLE;

    VkDeviceMemory stage_mem_ = VK_NULL_HANDLE;
    VkBuffer stage_ = VK_NULL_HANDLE;
    char* stage_map_ = nullptr;
    VkDeviceSize stage_cap_ = 0, stage_used_ = 0;
    VkDeviceSize output_stage_base_ = 0, input_stage_bytes_ = 0;
    int input_stage_tid_ = -1;
    bool fuse_input_ = false;

    std::map<int, VkPipeline> pipes_;
    std::map<int, VkBuffer> wt_, kof_;
    // W8A8 (dynamic, calibration-free) state.  One entry per logical activation tensor
    // consumed by an int8 convolution, plus one weight/meta pair per participating node.
    struct I8Quant {
        int tid = -1;
        int h = 0, w = 0, c = 0, c4 = 0;
        int64_t elems = 0;
        int blocks = 0;
        VkBuffer qact = VK_NULL_HANDLE;
        VkBuffer partial = VK_NULL_HANDLE;
        VkBuffer params = VK_NULL_HANDLE;
        bool emitted = false;
    };
    struct I8Conv {
        bool on = false;
        int qidx = -1;
        int oc_pad = 0;
        VkBuffer weights = VK_NULL_HANDLE;
        VkBuffer meta = VK_NULL_HANDLE;
    };
    std::vector<I8Quant> i8q_;
    std::map<int, int> i8_qidx_;
    std::vector<I8Conv> i8c_;
    struct WinoInfo {
        int t = 0;   // tiles = ceil(OH/k) * ceil(OW/k), k=2 for F(2,3), k=4 for F(4,3)
        int tx = 0;  // tiles along x
        int ic = 0, oc = 0;
        bool cm = false;  // cooperative-matrix GEMM variant
        int tp = 0;       // stride of the tile dimension (padded to 16 for CM)
        bool f23 = false; // use F(2,3) instead of F(4,3)
        int p = 36;       // transform planes (16 for F(2,3), 36 for F(4,3))
    };
    std::vector<WinoInfo> wino_info_;
    std::map<int, VkBuffer> wino_w_;
    VkBuffer wino_v_ = VK_NULL_HANDLE, wino_m_ = VK_NULL_HANDLE;
    int wino_mode_ = 1;  // 0 = off, 1 = auto (F(2,3) small / F(4,3) large), 2 = force F(4,3), 3 = force F(2,3)
    int wino_min_ic_ = 16, wino_min_oc_ = 16, wino_min_t_ = 16;
    std::map<std::string, std::string> simt_node_tiles_;
    std::vector<Cmd> cmds_;
    bool staged_ok_ = false;
    std::map<int, VkDeviceSize> stage_off_;
    double acc_set_ = 0, acc_run_ = 0, acc_get_ = 0;
    int nfr_ = 0;
    int nget_ = 0;  // get() calls this frame, to tell 'few slow calls' from 'many fast ones'
    std::vector<Timing> timings_;
    std::vector<double> timing_sum_;
    std::vector<int> timing_count_;
};

}  // namespace yolo
