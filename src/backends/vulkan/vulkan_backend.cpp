// vulkan_backend.cpp - VkBackend orchestration: prepare() and command-list construction.
#include "backends/vulkan/vulkan_backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <utility>
#include <vector>

namespace yolo {

void VkBackend::build_commands() {
    // views are built in prepare(), before build_concat_alias() needs them
    cmds_.clear();
    Model& m = *model_;
    for (size_t ni = 0; ni < m.g.nodes.size(); ni++) {
        if (!skip_node_.empty() && skip_node_[ni]) continue;
        cur_node_ = (int)ni;
        lower(m.g.nodes[ni], (int)ni);
    }
    // Diagnostic: N tiny dispatches that all write the same tensor, so each one is separated by
    // the same dependency the real layers have. time/N is what one dispatch costs this driver.
    if (const char* probe = getenv("YOLO_VK_NOP")) {
        const int n = std::atoi(probe);
        const int tid = m.g.nodes.empty() ? -1 : m.g.nodes.front().out[0];
        if (tid >= 0) {
            for (int i = 0; i < n; i++) {
                cur_node_ = -1;
                Cmd& c = new_cmd(S_ELEM1, "nop");
                c.gx = 1;
                c.push[0] = 1024;
                c.push[1] = 0;
                write_ds(c.ds, {tensor_buf_[(size_t)tid], tensor_buf_[(size_t)tid]});
            }
            cur_node_ = -1;
        }
    }
    cur_node_ = -1;

    // Preserve buffer-level RAW/WAR/WAW edges, then schedule the longest remaining dependency
    // chain first. This interleaves independent detection branches without weakening ordering.
    const char* reorder_env = getenv("YOLO_VK_REORDER");
    if (!reorder_env || std::string(reorder_env) != "0") {
        const size_t n = cmds_.size();
        std::vector<std::vector<int>> succ(n);
        std::vector<int> indeg(n, 0), depth(n, 1);
        std::map<VkBuffer, int> last_writer;
        std::map<VkBuffer, std::vector<int>> readers;
        auto add_edge = [&](int a, int b) {
            if (a < 0 || b < 0 || a == b) return;
            succ[(size_t)a].push_back(b);
            indeg[(size_t)b]++;
        };
        for (size_t ci = 0; ci < n; ci++) {
            const Cmd& c = cmds_[ci];
            for (VkBuffer b : c.reads) {
                auto w = last_writer.find(b);
                if (w != last_writer.end()) add_edge(w->second, (int)ci);
                readers[b].push_back((int)ci);
            }
            for (VkBuffer b : c.writes) {
                auto w = last_writer.find(b);
                if (w != last_writer.end()) add_edge(w->second, (int)ci);
                for (int r : readers[b]) add_edge(r, (int)ci);
                readers[b].clear();
                last_writer[b] = (int)ci;
            }
        }
        for (size_t ri = n; ri-- > 0;)
            for (int s : succ[ri]) depth[ri] = std::max(depth[ri], depth[(size_t)s] + 1);
        std::vector<char> used(n, 0);
        std::vector<int> order;
        order.reserve(n);
        for (size_t step = 0; step < n; step++) {
            int best = -1;
            for (size_t ci = 0; ci < n; ci++) {
                if (used[ci] || indeg[ci] != 0) continue;
                if (best < 0 || depth[ci] > depth[(size_t)best] ||
                    (depth[ci] == depth[(size_t)best] && ci < (size_t)best))
                    best = (int)ci;
            }
            if (best < 0) {
                order.clear();
                break;
            }
            used[(size_t)best] = 1;
            order.push_back(best);
            for (int s : succ[(size_t)best]) indeg[(size_t)s]--;
        }
        if (order.size() == n) {
            std::vector<Cmd> ordered;
            ordered.reserve(n);
            for (int ci : order) ordered.push_back(std::move(cmds_[(size_t)ci]));
            cmds_ = std::move(ordered);
        } else fprintf(stderr, "vk: command reorder skipped (cycle)\\n");
    }
}

// ---------------------------------------------------------------- prepare
void VkBackend::prepare(Model& m) {
    model_ = &m;
    // A quantised activation must come from one materialised buffer.  Concat sinking writes
    // channels into a shared target without a per-tensor copy, so disable it for W8A8.
    hints_ = quant_ == QuantMode::W8A8 ? PlanHints{} : plan_concat_sink(m, m.layer_out);
    want_time_ = want_time_ || getenv("YOLO_VK_TIME") != nullptr;

    create_device();
    // fp16 storage needs storageBuffer16BitAccess in every shader variant; without it the
    // pipelines would fail to create, so degrade to fp32 and say so instead of crashing.
    fp16_ = m.meta.fp16 && probe_.s16;
    const bool large_amd_igpu =
        probe_.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU &&
        probe_.props.vendorID == 0x1002 && probe_.compute_units >= 8;
    f32_shared_ = fp16_ && getenv("YOLO_VK_F32_SHARED") != nullptr &&
                  std::string(getenv("YOLO_VK_F32_SHARED")) != "0";
    // --fp16 opts into half storage. fp16 activations/weights are stored as half, but
    // convolution accumulation stays fp32 by default: packed half2 accumulation produced
    // large detection-box errors (up to ~18 px on the 80-image regression set) in the
    // DFL-sensitive detection head. YOLO_VK_F16_ACC=1 opts back into the legacy packed
    // fp16 accumulation (faster, less accurate); =0 is the same as the default.
    f16_acc_supported_ = fp16_ && probe_.f16;
    f16_acc_node_.assign(m.g.nodes.size(), 0);
    if (f16_acc_supported_) {
        const char* f16_acc_env = getenv("YOLO_VK_F16_ACC");
        if (f16_acc_env && std::string(f16_acc_env) == "1") f16_acc_node_.assign(m.g.nodes.size(), 1);
    }
    const char* narrow_env = getenv("YOLO_VK_NARROW_CONV");
    narrow_conv_ = narrow_env ? std::string(narrow_env) != "0"
                             : probe_.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    if (const char* uv = getenv("YOLO_VK_UPSAMPLE_VEC4")) upsample_vec4_ = std::string(uv) != "0";
    fuse_upsample_ = probe_.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    if (const char* fu = getenv("YOLO_VK_FUSE_UPSAMPLE")) fuse_upsample_ = std::string(fu) != "0";
    if (const char* dv = getenv("YOLO_VK_DW_VEC4")) dw_vec4_ = std::string(dv) != "0";
    if (const char* dk = getenv("YOLO_VK_DW_K3S1")) dw_k3s1_ = std::string(dk) != "0";
    if (const char* cp = getenv("YOLO_VK_CONV_PATCH")) conv_patch_ = std::string(cp) != "0";
    conv_patch_s2_ = probe_.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
    if (const char* cp2 = getenv("YOLO_VK_CONV_PATCH_S2")) conv_patch_s2_ = std::string(cp2) != "0";
    if (const char* cpb = getenv("YOLO_VK_CONV_PATCH_CHB")) {
        const int v = std::atoi(cpb);
        if (v == 4 || v == 16) conv_patch_chb_ = v;
    }
    if (const char* vs = getenv("YOLO_VK_CONV_VEC_STORE")) conv_vec_store_ = std::string(vs) != "0";
    else conv_vec_store_ = probe_.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
                           (large_amd_igpu && fp16_);
    if (const char* mv = getenv("YOLO_VK_MAXPOOL_VEC4")) maxpool_vec4_ = std::string(mv) != "0";
    maxpool_chain_threads_ = probe_.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 128 : 256;
    if (const char* mt = getenv("YOLO_VK_MAXPOOL_CHAIN_THREADS")) {
        const int v = std::atoi(mt);
        if (v == 64 || v == 128 || v == 256) maxpool_chain_threads_ = v;
    }
    if (const char* ss = getenv("YOLO_VK_SOFTMAX_SUBGROUP"))
        softmax_subgroup_ = std::string(ss) != "0";
    if (const char* mh = getenv("YOLO_VK_MATMUL_HALF_SHARED"))
        matmul_half_shared_ = std::string(mh) != "0";
    if (const char* mt = getenv("YOLO_VK_MATMUL_TILE")) {
        const int v = std::atoi(mt);
        if (v == 16 || v == 32) matmul_tile_ = v;
    }
    if (const char* et = getenv("YOLO_VK_ELEM2_THREADS")) {
        const int v = std::atoi(et);
        if (v == 128 || v == 256 || v == 512) elem2_threads_ = v;
    }
    if (const char* max_oc = getenv("YOLO_VK_NARROW_MAX_OC")) narrow_max_oc_ = std::max(0, std::atoi(max_oc));
    // AMD integrated GPUs with >=8 CUs use 256-lane generic fp16 blocks; the 3x3s1 patch
    // kernel keeps 128 lanes. Small/other integrated targets and fp32 keep the old default.
    const bool old_igpu_default =
        probe_.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU &&
        (!large_amd_igpu || !fp16_);
    conv_threads_ = old_igpu_default ? -1 : 0;
    conv_patch_threads_ = large_amd_igpu ? 128 : (conv_threads_ == 0 ? 256 : 128);
    simt_node_tiles_.clear();
    if (const char* node_tiles = getenv("YOLO_VK_SIMT_NODE_TILES")) {
        std::string spec = node_tiles;
        size_t pos = 0;
        while (pos <= spec.size()) {
            const size_t end = spec.find_first_of(";,", pos);
            const std::string item = spec.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
            const size_t eq = item.find('=');
            if (eq != std::string::npos && eq > 0 && eq + 1 < item.size())
                simt_node_tiles_[item.substr(0, eq)] = item.substr(eq + 1);
            if (end == std::string::npos) break;
            pos = end + 1;
        }
    }    if (const char* ct = getenv("YOLO_VK_CONV_THREADS")) {
        const int v = std::atoi(ct);
        if (v == 0 || v == 64 || v == 128) {
            conv_threads_ = v;
            conv_patch_threads_ = v == 128 ? 128 : 256;
        }
    }
    // The 2-CU integrated path hides staging latency better with a deeper K tile; discrete
    // GPUs prefer the original 16-deep block. YOLO_VK_CONV_BK=16|32 overrides the choice.
    conv_bk32_ = false;
    if (const char* d1 = getenv("YOLO_VK_CONV_DIRECT_1X1"))
        conv_direct_1x1_ = std::string(d1) != "0";
    if (const char* bk = getenv("YOLO_VK_CONV_BK")) {
        const int v = std::atoi(bk);
        if (v == 16 || v == 32) conv_bk32_ = v == 32;
    }
    scalar_elem_ = getenv("YOLO_VK_SCALAR_ELEM") != nullptr && std::string(getenv("YOLO_VK_SCALAR_ELEM")) != "0";
    if (m.meta.fp16 && !probe_.s16)
        fprintf(stderr, "note: %s lacks 16-bit storage; --fp16 ignored, running fp32\n", probe_.props.deviceName);
    create_cmd();
    create_layouts();
    // Views depend only on the graph.  Build them before arena planning so W8A8 can decide
    // which logical tensors are directly quantisable and size their buffers.
    build_views();
    plan_int8(m);
    if (fp16_) fp16_native_rne_ = true;  // optimistic: probe corrects RTZ devices below
    // KHR cooperative-matrix remains an explicit opt-in: its win is highly shape and
    // driver dependent, and on the current RTX target it is slower than the tuned SIMT
    // convolution. gfx1036 (64-lane subgroup) always stays on SIMT.
    cm_conv_ = false;
    cm_wino_ = false;
    wino_cm16_ = false;
    // Per-hardware tile selection was measured and dropped: an interleaved A/B with cooldowns
    // showed the same 64x64 SIMT shape wins on both GPUs here - RTX 5070 8.28 vs 12.2..13.8 ms
    // for 64x128/128x64, and the 2-CU 610M iGPU 67.5 vs 79 ms (the earlier "wide wins on the
    // iGPU" was run-to-run noise on a part that shares DRAM with the desktop compositor).
    // The remaining knobs are the queried capabilities below; nothing is chosen by device name.
    if (getenv("YOLO_INFO"))
        fprintf(stderr, "vk: compute_units=%u shared=%uKiB subgroup=%u required_subgroup=%u f16=%d cm=%d\n",
                probe_.compute_units, probe_.props.limits.maxComputeSharedMemorySize / 1024, probe_.subgroup,
                required_subgroup_, (int)probe_.f16, (int)probe_.coopmat);
    const char* cm_env = getenv("YOLO_VK_COOPMAT");
    const bool want_cm = cm_env && *cm_env && std::string(cm_env) != "0";
    const bool legacy_f16acc =
        std::find(f16_acc_node_.begin(), f16_acc_node_.end(), (char)1) != f16_acc_node_.end();
    if (want_cm && fp16_ && probe_.coopmat) {
        if (probe_.cm_f16acc && legacy_f16acc) {
            cm_conv_ = true;
        }
        // Winograd GEMM cooperative-matrix path: fp32 accumulation only (accuracy policy).
        const uint32_t cm_eff = required_subgroup_ ? required_subgroup_ : probe_.subgroup;
        if (cm_eff == 32 && (probe_.cm_f32acc || probe_.cm_f32acc8)) {
            cm_wino_ = true;
            wino_cm16_ = probe_.cm_f32acc;
            if (getenv("YOLO_INFO"))
                fprintf(stderr, "vk: winograd CM enabled (%s, fp32 accumulate)\n",
                        wino_cm16_ ? "16x16x16" : "8x8x16");
        } else if (!cm_conv_) {
            fprintf(stderr,
                    "note: %s has no usable fp32-accumulator cooperative matrix for a 32-lane subgroup "
                    "(cm16=%d cm8=%d); CM disabled\n",
                    probe_.props.deviceName, (int)probe_.cm_f32acc, (int)probe_.cm_f32acc8);
        }
    }
    if (cm_conv_) {
        const auto& lim = probe_.props.limits;
        cm_auto_tile_ = getenv("YOLO_VK_CM_TILE") == nullptr;
        if (const char* tile = getenv("YOLO_VK_CM_TILE")) {
            const std::string t = tile;
            if (t == "32x256") { cm_sh_ = S_CONV_CM_32X256; cm_tile_oc_ = 32; cm_tile_pq_ = 256; }
            else if (t == "64x128") { cm_sh_ = S_CONV_CM; cm_tile_oc_ = 64; cm_tile_pq_ = 128; }
            else if (t == "128x128") { cm_sh_ = S_CONV_CM_128X128; cm_tile_oc_ = 128; cm_tile_pq_ = 128; }
            else if (t == "256x128") { cm_sh_ = S_CONV_CM_256X128; cm_tile_oc_ = 256; cm_tile_pq_ = 128; }
        }
        auto cm_shared_bytes = [](int oc, int pq) {
            return (uint32_t)(oc * 24 * 2 + 16 * (pq + 8) * 2 + oc * (pq + 8) * 2 + 2 * pq * sizeof(int));
        };
        const uint32_t cm_subgroup = required_subgroup_ ? required_subgroup_ : probe_.subgroup;
        if (cm_subgroup != 32) {
            fprintf(stderr, "note: %s subgroup is %u (required %u); the KHR CM block requires a 32-lane subgroup\n",
                    probe_.props.deviceName, probe_.subgroup, cm_subgroup);
            cm_conv_ = false;
        } else if (256 > lim.maxComputeWorkGroupInvocations || 256 > lim.maxComputeWorkGroupSize[0]) {
            fprintf(stderr, "note: %s cannot run a 256-thread KHR CM block\n", probe_.props.deviceName);
            cm_conv_ = false;
        } else {
            uint32_t cm_bytes = cm_shared_bytes(cm_tile_oc_, cm_tile_pq_);
            if (cm_bytes > lim.maxComputeSharedMemorySize) {
                fprintf(stderr, "note: %s cannot fit KHR CM %dx%d (%u KiB shared), falling back to 64x128\n",
                        probe_.props.deviceName, cm_tile_oc_, cm_tile_pq_, cm_bytes / 1024);
                cm_sh_ = S_CONV_CM;
                cm_tile_oc_ = 64;
                cm_tile_pq_ = 128;
                cm_bytes = cm_shared_bytes(cm_tile_oc_, cm_tile_pq_);
            }
            if (cm_bytes > lim.maxComputeSharedMemorySize) {
                fprintf(stderr, "note: %s cannot fit the KHR CM fallback either\n", probe_.props.deviceName);
                cm_conv_ = false;
            }
        }
    }
    // Must run after the fp16/accumulation and CM decisions, before any buffer is created:
    // it decides which convolutions use Winograd and allocates the shared scratch buffers.
    build_wino_plan(m);
    // ---- one VkBuffer per tensor, plus the transposed weights and offset tables
    const size_t nt = m.tensors.size();
    tensor_buf_.assign(nt, VK_NULL_HANDLE);
    tensor_off_.assign(nt, 0);
    dummy_ = make_buffer(16);
    VkDeviceSize max_single = 0, weight_bytes = 0;
    for (size_t i = 0; i < nt; i++) {
        const VkDeviceSize bytes = (VkDeviceSize)m.tensors[i].desc.elems() * esz();
        tensor_buf_[i] = make_buffer(bytes, &tensor_off_[i]);
        max_single = std::max(max_single, bytes);
        if (m.tensors[i].kind == TensorKind::Weight || m.tensors[i].kind == TensorKind::Bias)
            weight_bytes += align_up(bytes, 4);
    }

    for (size_t ni = 0; ni < m.g.nodes.size(); ni++) {
        const Node& nd = m.g.nodes[ni];
        if (nd.op != Op::Conv) continue;
        const TensorDesc in = D(nd.in[0]), od = D(nd.out[0]);
        const ConvAttrs a = nd.conv;
        if (a.groups == in.c && a.groups == od.c) continue;  // depthwise keeps the raw layout
        const int icg = in.c / a.groups, ocg = od.c / a.groups;
        const int64_t K = (int64_t)icg * a.kh * a.kw;
        const int KpadW = ((K + 63) / 64) * 64 + 64;  // slack for the 16x16 k-tiles the CM path loads directly
        // The SIMT and patch kernels load weights as vec4, so the transposed [K][OC] rows must
        // start on a 4-element boundary. A detect head with nc not a multiple of 4 (e.g. 14
        // classes -> 4*16+14 = 78 output channels) would otherwise misalign every odd row.
        const int oc_pad = (ocg + 3) & ~3;
        const VkDeviceSize wbytes = (VkDeviceSize)KpadW * oc_pad * esz();
        const VkDeviceSize kbytes = (VkDeviceSize)K * 8;
        wt_[ni] = make_buffer(wbytes);
        kof_[ni] = make_buffer(kbytes);
        VkDeviceSize wino_bytes = 0;
        if (!wino_info_.empty() && wino_info_[ni].t > 0) {
            const WinoInfo& wi = wino_info_[ni];
            wino_bytes = (VkDeviceSize)wi.p * (VkDeviceSize)wi.ic * (VkDeviceSize)wi.oc * (wi.cm ? 2 : 4);
            wino_w_[ni] = make_buffer(wino_bytes);
        }
        max_single = std::max(max_single, std::max(wbytes, std::max(kbytes, wino_bytes)));
        weight_bytes += wbytes + kbytes + wino_bytes;
    }
    allocate_int8();

    // ---- one device-local allocation for everything
    // On UMA/integrated devices, prefer a coherent device-local memory type that the CPU can
    // map directly. This removes the per-frame input and output staging copies; discrete GPUs
    // keep staging so shaders never read or write over PCIe.
    uint32_t mt = 0;
    const VkMemoryPropertyFlags uma_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const bool want_uma = !getenv("YOLO_VK_UMA") || std::string(getenv("YOLO_VK_UMA")) != "0";
    const VkMemoryPropertyFlags cached_flags = uma_flags | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    const bool cached_ok = find_memory(mem_size_, cached_flags, &mt);
    if (want_uma && probe_.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU &&
        (cached_ok || find_memory(mem_size_, uma_flags, &mt))) {
        uma_mem_ = true;
    } else if (!find_memory(mem_size_, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &mt)) {
        fail(strfmt("vulkan: no device-local heap large enough (%.1f MiB)", mem_size_ / 1048576.0));
    }
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mem_size_;
    ai.memoryTypeIndex = mt;
    VkMemoryPriorityAllocateInfoEXT mpi{VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT};
    if (probe_.memprio) {
        mpi.priority = 1.0f;
        ai.pNext = &mpi;
    }
    VkResult ar = vkAllocateMemory(dev_, &ai, nullptr, &mem_);
    if (ar != VK_SUCCESS) fail(std::string("vulkan: vkAllocateMemory(device) -> ") + vk_str(ar));
    for (auto& b : binds_) VK_CHECK(vkBindBufferMemory(dev_, b.first, mem_, b.second));
    if (uma_mem_) VK_CHECK(vkMapMemory(dev_, mem_, 0, VK_WHOLE_SIZE, 0, (void**)&arena_map_));
    {
        // A second view of the same memory, spanning all of it: convolution reads go through
        // this one so that a channel can come from any tensor (concat without the copy).
        VkBufferCreateInfo abi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        abi.size = mem_size_;
        abi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        abi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(vkCreateBuffer(dev_, &abi, nullptr, &arena_));
        VK_CHECK(vkBindBufferMemory(dev_, arena_, mem_, 0));
        owned_.push_back(arena_);
    }

    {
        // Must hold every head at once: the readback is staged in one go (11.06 MB for the
        // three fp32 heads of yolov8n, which is why the earlier 8 MB buffer silently disabled
        // the batched path - README 4.17).
        const char* fuse_input_env = getenv("YOLO_VK_FUSE_INPUT");
        fuse_input_ = (!fuse_input_env || std::string(fuse_input_env) != "0") && m.g.inputs.size() == 1 && !uma_mem_;
        input_stage_tid_ = fuse_input_ ? m.g.inputs[0] : -1;
        input_stage_bytes_ = fuse_input_ ? (VkDeviceSize)m.D(input_stage_tid_).elems() * esz() : 0;
        output_stage_base_ = align_up(input_stage_bytes_, 4);
        VkDeviceSize out_bytes = 0;
        for (int t : m.g.outputs) out_bytes += (VkDeviceSize)m.D(t).elems() * esz();
        alloc_stage(std::max<VkDeviceSize>(std::max<VkDeviceSize>(max_single + 256, output_stage_base_ + out_bytes + 256), 8u << 20));
    }

    // ---- descriptor pool: one set per command, and Split/Concat lower into several commands
    // per node, so budget generously (a set is 6 storage-buffer descriptors)
    const uint32_t max_sets = (uint32_t)m.g.nodes.size() * 6 + 64;
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, max_sets * 6};
    VkDescriptorPoolCreateInfo pci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pci.maxSets = max_sets;
    pci.poolSizeCount = 1;
    pci.pPoolSizes = &ps;
    VK_CHECK(vkCreateDescriptorPool(dev_, &pci, nullptr, &dpool_));
    build_concat_alias();  // before upload_weights: the koff tables depend on it
    build_add_fusion();
    build_reshape_views();
    build_transpose_matmul_fusion();
    build_maxpool_chain_fusion();
    upload_weights();
    build_commands();
    if (fp16_) {
        if (getenv("YOLO_INFO"))
            fprintf(stderr, "vk: fp16 RTE decorations = %s\n", probe_.rte_f16 ? "on" : "off (probe/helper)");
        if (!probe_.rte_f16) {
            probe_fp16_rounding();
            if (!fp16_native_rne_) {
                // The native conversion is RTZ: recreate the pipelines with the software RNE helper.
                for (auto& c : cmds_) c.pipe = VK_NULL_HANDLE;
                for (auto& kv : pipes_)
                    if (kv.second) vkDestroyPipeline(dev_, kv.second, nullptr);
                pipes_.clear();
                for (auto& c : cmds_)
                    if (c.gx != 0) c.pipe = pipeline(c.sh);
            }
        }
    }
    (void)weight_bytes;
    if (want_time_ && probe_.timestamps) {
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        // one begin/end pair per lowered command, not per node: Concat/Split and grouped
        // convolution expand a single node into several dispatches
        qi.queryCount = (uint32_t)cmds_.size() * 2;
        VK_CHECK(vkCreateQueryPool(dev_, &qi, nullptr, &qpool_));
    }

    const bool f16_acc_any = std::find(f16_acc_node_.begin(), f16_acc_node_.end(), (char)1) != f16_acc_node_.end();
    name_ = std::string("vulkan (") + probe_.props.deviceName + ", " + (fp16_ ? "fp16" : "fp32") + " storage, " +
            (cm_conv_ ? "cooperative_matrix 16x16x16 f16acc"
                      : (!fp16_ ? "simt gemm"
                                : (f16_acc_any ? "simt gemm packed fp16 acc"
                                           : (f32_shared_ ? "simt gemm fp32 shared" : "simt gemm fp16 shared")))) + ")";
    info_ = strfmt("%s | %s | subgroup=%u | coopmat=%s | f16=%s | 16bit_storage=%s | subgroup_rotate=%s | "
                   "memory_priority=%s | vram=%.1f GiB | storage=%s | conv=%s",
                   probe_.props.deviceName,
                   probe_.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? "discrete" : "integrated",
                   probe_.subgroup, probe_.coopmat ? "yes" : "no", probe_.f16 ? "yes" : "no",
                   probe_.s16 ? "yes" : "no", probe_.rotate ? "yes" : "no", probe_.memprio ? "yes" : "no",
                   probe_.vram, fp16_ ? "fp16" : "fp32",
                   shader_name(cm_conv_ ? S_CONV_CM
                                      : (f16_acc_any ? S_CONV_SIMT_F16ACC
                                                 : (f32_shared_ ? S_CONV_SIMT_F32SHARED : S_CONV_SIMT))));
    if (getenv("YOLO_INFO")) fprintf(stderr, "vulkan: %s\n", info_.c_str());
}


}  // namespace yolo
