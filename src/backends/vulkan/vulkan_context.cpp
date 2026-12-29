// vulkan_context.cpp - device resources, memory, staging, descriptor sets and pipeline cache.
#include "backends/vulkan/vulkan_backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace yolo {

VkDescriptorSet VkBackend::alloc_ds() {
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = dpool_;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &dsl_;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(dev_, &ai, &ds));
    return ds;
}

void VkBackend::alloc_stage(VkDeviceSize cap) {
    stage_cap_ = align_up(std::max<VkDeviceSize>(cap, 4u << 20), 4096);
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = stage_cap_;
    bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(dev_, &bi, nullptr, &stage_));
    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(dev_, stage_, &mr);
    uint32_t mt = 0;
    // HOST_CACHED first, and therefore *system* memory rather than the device-local ReBAR heap:
    // staging is read by the CPU (readback memcpy), and uncached VRAM reads run at a few hundred
    // MB/s - that alone made a 4.6 MB readback cost ~19 ms and sent me chasing synchronisation
    // bugs for several rounds (README 4.17).
    if (!find_memory(mr.size,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                         VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                     &mt)) {
        if (!find_memory(mr.size, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &mt))
            fail("vulkan: no host-visible memory type for the staging buffer");
    }
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = mt;
    VK_CHECK(vkAllocateMemory(dev_, &ai, nullptr, &stage_mem_));
    VK_CHECK(vkBindBufferMemory(dev_, stage_, stage_mem_, 0));
    VK_CHECK(vkMapMemory(dev_, stage_mem_, 0, VK_WHOLE_SIZE, 0, (void**)&stage_map_));
}

void VkBackend::create_cmd() {
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = probe_.qfam;
    VK_CHECK(vkCreateCommandPool(dev_, &pci, nullptr, &cmdpool_));
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = cmdpool_;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 2;
    VkCommandBuffer cbs[2]{};
    VK_CHECK(vkAllocateCommandBuffers(dev_, &ai, cbs));
    cb_ = cbs[0];
    frame_cb_ = cbs[1];
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VK_CHECK(vkCreateFence(dev_, &fci, nullptr, &fence_));
    VK_CHECK(vkCreateFence(dev_, &fci, nullptr, &frame_fence_));
}

// ---------------------------------------------------------------- device setup
void VkBackend::create_device() {
    inst_ = create_instance(getenv("YOLO_VK_VALIDATION") != nullptr);

    uint32_t n = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(inst_, &n, nullptr));
    if (n == 0) fail("vulkan: no Vulkan device found");
    std::vector<VkPhysicalDevice> pds(n);
    VK_CHECK(vkEnumeratePhysicalDevices(inst_, &n, pds.data()));

    std::vector<Probe> probes(n);
    for (uint32_t i = 0; i < n; i++) probe_device(inst_, pds[i], probes[i]);

    int pick = -1;
    if (want_dev_ >= 0) {
        if ((uint32_t)want_dev_ >= n) fail(strfmt("vulkan: device index %d out of range (%u device(s))", want_dev_, n));
        pick = want_dev_;
    } else if (const char* e = getenv("YOLO_VK_DEVICE")) {
        const std::string want = e;
        char* end = nullptr;
        const long idx = std::strtol(want.c_str(), &end, 10);
        if (end && *end == '\0' && idx >= 0 && (uint32_t)idx < n) {
            pick = (int)idx;
        } else {
            for (uint32_t i = 0; i < n; i++)
                if (std::string(probes[i].props.deviceName).find(want) != std::string::npos) {
                    pick = (int)i;
                    break;
                }
            if (pick < 0) fail("vulkan: no device matches YOLO_VK_DEVICE=" + want);
        }
    }
    if (pick < 0) {
        int best = -1;
        for (uint32_t i = 0; i < n; i++) {
            if (probes[i].qfam == UINT32_MAX) continue;
            if (best < 0) {
                best = (int)i;
                continue;
            }
            const bool dgpu = probes[i].props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
            const bool best_dgpu = probes[best].props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
            if (dgpu && !best_dgpu) best = (int)i;
        }
        pick = best < 0 ? 0 : best;
    }
    probe_ = probes[(size_t)pick];
    if (probe_.qfam == UINT32_MAX) fail("vulkan: the selected device exposes no compute queue");

    // Prefer wave32 on every vendor when the driver allows it. AMD is moving to wave32 and
    // wave64 may be deprecated; forcing 32 on RX 6800 XT also measured ~5% faster. Devices
    // that cannot force 32 keep their native width (including wave64-only hardware); only the
    // 16x16x16 cooperative-matrix path requires 32 lanes and is disabled there.
    //
    // Only request a non-native width. Intel's 32.0.101.9261 driver has native subgroup 32
    // but becomes ~4x slower when VkPipelineShaderStageCreateInfo::requiredSubgroupSize is
    // set to the same 32 (Arc A380 best.pt fp16: 11.06 ms native vs 44.33 ms requested), so
    // the request is reserved for devices whose native width differs from the target.
    // YOLO_VK_SUBGROUP=0 restores the native width; 32|64 forces an explicit width when
    // supported, even when it equals the native width, for experiments.
    const char* sub_env = getenv("YOLO_VK_SUBGROUP");
    uint32_t want_subgroup = 32;
    if (sub_env) want_subgroup = (uint32_t)std::max(0, std::atoi(sub_env));
    const bool need_request = sub_env || probe_.subgroup != want_subgroup;
    if (want_subgroup && need_request && probe_.subgroup_size_control &&
        (probe_.subgroup_stages & VK_SHADER_STAGE_COMPUTE_BIT) && want_subgroup >= probe_.min_subgroup &&
        want_subgroup <= probe_.max_subgroup) {
        required_subgroup_ = want_subgroup;
    } else if (want_subgroup && probe_.subgroup_size_control && sub_env) {
        fprintf(stderr, "note: %s cannot force subgroup %u (supported %u..%u)\n", probe_.props.deviceName,
                want_subgroup, probe_.min_subgroup, probe_.max_subgroup);
    }

    std::vector<const char*> exts;
    if (probe_.ext_coopmat) exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    if (probe_.ext_rotate) exts.push_back("VK_KHR_shader_subgroup_rotate");
    if (probe_.ext_memprio) exts.push_back(VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME);
    if (probe_.subgroup_size_control) exts.push_back("VK_EXT_subgroup_size_control");

    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    f11.storageBuffer16BitAccess = probe_.s16 ? VK_TRUE : VK_FALSE;
    f11.uniformAndStorageBuffer16BitAccess = probe_.s16 ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.shaderFloat16 = probe_.f16 ? VK_TRUE : VK_FALSE;
    f12.vulkanMemoryModel = probe_.memmodel ? VK_TRUE : VK_FALSE;
    f12.vulkanMemoryModelDeviceScope = probe_.device_scope ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceShaderIntegerDotProductFeatures dotf{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES};
    dotf.shaderIntegerDotProduct = probe_.dot ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceShaderFloat16Int8Features sf16{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
    sf16.shaderInt8 = probe_.i8 ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    cm.cooperativeMatrix = VK_TRUE;
    VkPhysicalDeviceShaderSubgroupRotateFeatures rot{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES};
    rot.shaderSubgroupRotate = VK_TRUE;
    VkPhysicalDeviceMemoryPriorityFeaturesEXT mp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT};
    mp.memoryPriority = VK_TRUE;
    VkPhysicalDeviceSubgroupSizeControlFeaturesEXT ssf{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT};
    ssf.subgroupSizeControl = probe_.compute_full_subgroups || probe_.subgroup_size_control ? VK_TRUE : VK_FALSE;
    ssf.computeFullSubgroups = probe_.compute_full_subgroups ? VK_TRUE : VK_FALSE;

    // build the pNext chain in the order the structs were chained during the probe
    void* chain = nullptr;
    if (probe_.subgroup_size_control) {
        ssf.pNext = chain;
        chain = &ssf;
    }
    if (probe_.memprio) {
        mp.pNext = chain;
        chain = &mp;
    }
    if (probe_.rotate) {
        rot.pNext = chain;
        chain = &rot;
    }
    if (probe_.coopmat) {
        cm.pNext = chain;
        chain = &cm;
    }
    if (probe_.dot) {
        dotf.pNext = chain;
        chain = &dotf;
    }
    f11.pNext = chain;
    f12.pNext = &sf16;
    sf16.pNext = &f11;

    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &f12;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    q.queueFamilyIndex = probe_.qfam;
    q.queueCount = 1;
    q.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &q;
    dci.enabledExtensionCount = (uint32_t)exts.size();
    dci.ppEnabledExtensionNames = exts.data();
    VkResult r = vkCreateDevice(probe_.pd, &dci, nullptr, &dev_);
    if (r != VK_SUCCESS) {
        // retry with the bare minimum so a partial driver still runs
        exts.clear();
        dci.enabledExtensionCount = 0;
        dci.ppEnabledExtensionNames = nullptr;
        dci.pNext = nullptr;
        required_subgroup_ = 0;
        probe_.dot = probe_.dot_accel_i8 = probe_.i8 = false;
        r = vkCreateDevice(probe_.pd, &dci, nullptr, &dev_);
        if (r != VK_SUCCESS) fail(std::string("vulkan: vkCreateDevice -> ") + vk_str(r));
    }
    vkGetDeviceQueue(dev_, probe_.qfam, 0, &queue_);
    granularity_ = std::max<VkDeviceSize>(256, probe_.props.limits.bufferImageGranularity);
    nsub_ = probe_.subgroup ? std::max(1u, 128u / probe_.subgroup) : 1u;
}

void VkBackend::create_layouts() {
    VkDescriptorSetLayoutBinding b[6]{};
    for (uint32_t i = 0; i < 6; i++) {
        b[i].binding = i;
        b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[i].descriptorCount = 1;
        b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.bindingCount = 6;
    li.pBindings = b;
    VK_CHECK(vkCreateDescriptorSetLayout(dev_, &li, nullptr, &dsl_));

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = kPushInts * 4;
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &dsl_;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    VK_CHECK(vkCreatePipelineLayout(dev_, &pli, nullptr, &playout_));
}

void VkBackend::download(VkBuffer src, void* dst, VkDeviceSize bytes) {
    if (bytes == 0) return;
    if (bytes > stage_cap_) fail("vulkan: readback larger than the staging buffer");
    stage_begin();
    VkBufferCopy bc{};
    bc.srcOffset = 0;
    bc.dstOffset = 0;
    bc.size = bytes;
    vkCmdCopyBuffer(cb_, src, stage_, 1, &bc);
    {
        const double tw = now_ms();
        stage_submit();  // <-- the suspect: submit + vkWaitForFences for ONE small copy
        if (getenv("YOLO_INFO"))
            fprintf(stderr, "vk download %.2f MB: submit+wait = %.2f ms\n", bytes / 1048576.0, now_ms() - tw);
    }
    std::memcpy(dst, stage_map_, (size_t)bytes);
}

bool VkBackend::find_memory(VkDeviceSize bytes, VkMemoryPropertyFlags flags, uint32_t* out) const {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(probe_.pd, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((mp.memoryTypes[i].propertyFlags & flags) != flags) continue;
        if (mp.memoryHeaps[mp.memoryTypes[i].heapIndex].size < bytes) continue;
        *out = i;
        return true;
    }
    return false;
}

;

// ---------------------------------------------------------------- memory
VkBuffer VkBackend::make_buffer(VkDeviceSize bytes, VkDeviceSize* off_out) {
    if (bytes < 4) bytes = 4;
    // Elementwise shaders use vec4 SSBOs. Padding every tensor to 16 bytes lets the final
    // partial vector be loaded/stored safely; the predicates below only operate on live lanes.
    bytes = align_up(bytes, 16);
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = bytes;
    bi.usage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buf = VK_NULL_HANDLE;
    VK_CHECK(vkCreateBuffer(dev_, &bi, nullptr, &buf));
    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(dev_, buf, &mr);
    const VkDeviceSize off = align_up(mem_size_, std::max<VkDeviceSize>(mr.alignment, granularity_));
    mem_size_ = off + mr.size;
    binds_.push_back({buf, off});
    owned_.push_back(buf);
    if (off_out) *off_out = off;
    return buf;
}

// Add FPRoundingMode RTE decorations to the final half stores of an embedded module.
// Unlike the global RoundingModeRTE execution mode (which also slows all other fp16
// conversions on RDNA2), this only asks the hardware for RNE on conversions whose only
// use is a direct OpStore into the fp16 result buffer.
static std::vector<uint32_t> add_spirv_fp16_rte_decorations(const Blob& b) {
    const size_t n = b.n / sizeof(uint32_t);
    const uint32_t* w = (const uint32_t*)b.p;
    if (n < 5) return {};
    std::vector<uint32_t> s(w, w + n);
    auto has = [](const std::vector<uint32_t>& v, uint32_t x) {
        return std::find(v.begin(), v.end(), x) != v.end();
    };
    std::vector<uint32_t> half_scalar, half_types, stored;
    std::unordered_map<uint32_t, uint32_t> ptr_storage, id_type;
    size_t cap_pos = 5, ext_pos = 5, type_pos = 0;
    for (size_t pos = 5; pos < n;) {
        const uint32_t first = s[pos];
        const uint32_t op = first & 0xffffu;
        const uint32_t len = first >> 16;
        if (len == 0 || pos + len > n) return {};
        if (op == 17) {  // OpCapability
            cap_pos = pos + len;
            ext_pos = std::max(ext_pos, pos + len);
        } else if (op == 10) {  // OpExtension
            ext_pos = std::max(ext_pos, pos + len);
        } else if (op >= 19 && op <= 39 && type_pos == 0) {  // OpType*
            type_pos = pos;
        } else if (op == 22 && len >= 3 && s[pos + 2] == 16) {  // OpTypeFloat 16
            half_scalar.push_back(s[pos + 1]);
        } else if (op == 32 && len >= 4) {  // OpTypePointer: result id, storage class, pointee
            ptr_storage[s[pos + 1]] = s[pos + 2];
        } else if ((op == 55 || op == 59) && len >= 3) {  // OpFunctionParameter / OpVariable
            id_type[s[pos + 2]] = s[pos + 1];
        } else if ((op == 65 || op == 66 || op == 67) && len >= 3) {  // OpAccessChain variants
            id_type[s[pos + 2]] = s[pos + 1];
        } else if (op == 62 && len >= 3) {  // OpStore: object is operand 2
            const auto it = id_type.find(s[pos + 1]);
            if (it != id_type.end()) {
                const auto ps = ptr_storage.find(it->second);
                if (ps != ptr_storage.end() && ps->second == 12u)  // StorageBuffer
                    stored.push_back(s[pos + 2]);
            }
        }
        pos += len;
    }
    half_types = half_scalar;
    for (size_t pos = 5; pos < n;) {
        const uint32_t first = s[pos];
        const uint32_t op = first & 0xffffu;
        const uint32_t len = first >> 16;
        if (len == 0 || pos + len > n) return {};
        if (op == 23 && len >= 4 && has(half_scalar, s[pos + 2]))  // OpTypeVector of half
            half_types.push_back(s[pos + 1]);
        pos += len;
    }
    std::vector<uint32_t> dec_ids;
    for (size_t pos = 5; pos < n;) {
        const uint32_t first = s[pos];
        const uint32_t op = first & 0xffffu;
        const uint32_t len = first >> 16;
        if (len == 0 || pos + len > n) return {};
        if (op == 115 && len >= 4) {  // OpFConvert
            const uint32_t ty = s[pos + 1];
            const uint32_t id = s[pos + 2];
            if (has(half_types, ty) && has(stored, id)) dec_ids.push_back(id);
        }
        pos += len;
    }
    if (dec_ids.empty()) return s;
    std::sort(dec_ids.begin(), dec_ids.end());
    dec_ids.erase(std::unique(dec_ids.begin(), dec_ids.end()), dec_ids.end());
    if (type_pos == 0) return {};
    // Decorations come after debug/annotations and before the type section.
    std::vector<uint32_t> decs;
    decs.reserve(dec_ids.size() * 4);
    for (uint32_t id : dec_ids) {
        decs.push_back((4u << 16) | 71u);  // OpDecorate
        decs.push_back(id);
        decs.push_back(39u);  // FPRoundingMode decoration
        decs.push_back(0u);   // FPRoundingModeRTE
    }
    s.insert(s.begin() + (ptrdiff_t)type_pos, decs.begin(), decs.end());
    // OpExtension "SPV_KHR_float_controls"
    const char ext_str[] = "SPV_KHR_float_controls";
    const size_t ext_words = (sizeof(ext_str) + 3) / 4;
    std::vector<uint32_t> ext(1 + ext_words, 0);
    ext[0] = (uint32_t)((1 + ext_words) << 16) | 10u;
    std::memcpy(&ext[1], ext_str, sizeof(ext_str));
    s.insert(s.begin() + (ptrdiff_t)ext_pos, ext.begin(), ext.end());
    // OpCapability RoundingModeRTE
    const uint32_t cap[] = {(2u << 16) | 17u, 4467u};
    s.insert(s.begin() + (ptrdiff_t)cap_pos, cap, cap + 2);
    return s;
}

VkPipeline VkBackend::pipeline(ShId id) {
    auto it = pipes_.find((int)id);
    if (it != pipes_.end()) return it->second;
    const Blob b = shader_blob(id, fp16_);
    // Max of half values is already exactly representable, and maxpool_chain reuses
    // one conversion for both SSBO and shared-memory stores (where the decoration
    // would be invalid), so these shaders need no RNE decoration.
    const bool exact_pool = id == S_MAXPOOL_CHAIN_64 || id == S_MAXPOOL_CHAIN_128 ||
                            id == S_MAXPOOL_CHAIN_256 || id == S_MAXPOOL || id == S_MAXPOOL_VEC4;
    const bool want_rte = fp16_ && probe_.rte_f16 && !exact_pool;
    std::vector<uint32_t> patched;
    if (want_rte) patched = add_spirv_fp16_rte_decorations(b);
    if (want_rte && patched.empty()) fail("vulkan: failed to add fp16 RTE decorations to shader");
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = patched.empty() ? b.n : patched.size() * sizeof(uint32_t);
    smi.pCode = patched.empty() ? (const uint32_t*)b.p : patched.data();
    VkShaderModule mod = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(dev_, &smi, nullptr, &mod));
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT rss{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT};
    rss.requiredSubgroupSize = required_subgroup_;
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = mod;
    ci.stage.pName = "main";
    ci.stage.pNext = required_subgroup_ ? &rss : nullptr;
    VkBool32 native_rne = (want_rte || fp16_native_rne_) ? VK_TRUE : VK_FALSE;
    VkSpecializationMapEntry spec_entry{0u, 0u, sizeof(native_rne)};
    VkSpecializationInfo spec_info{1u, &spec_entry, sizeof(native_rne), &native_rne};
    ci.stage.pSpecializationInfo = &spec_info;
    ci.layout = playout_;
    VkPipeline p = VK_NULL_HANDLE;
    const VkResult r = vkCreateComputePipelines(dev_, VK_NULL_HANDLE, 1, &ci, nullptr, &p);
    vkDestroyShaderModule(dev_, mod, nullptr);
    if (r != VK_SUCCESS)
        fail(std::string("vulkan: vkCreateComputePipelines(") + shader_name(id) + (fp16_ ? ", f16" : ", f32") +
             ") -> " + vk_str(r) + " (" + std::to_string((int)r) + ")");
    pipes_[(int)id] = p;
    return p;
}

// Run a tiny compute shader once to check whether the device's default float -> half
// conversion rounds to nearest even. If it does, the fp16 store helpers specialize to a
// plain conversion (no extra ALU); otherwise they keep the software RNE implementation.
void VkBackend::probe_fp16_rounding() {
    fp16_native_rne_ = false;
    if (!fp16_) return;
    const uint16_t expected[8] = {0x3c02u, 0xbc02u, 0x3c02u, 0x3c01u,
                                  0x0001u, 0x7c00u, 0x7c00u, 0xbc02u};
    if (stage_ == VK_NULL_HANDLE || !stage_map_ || stage_cap_ < 144) return;
    Cmd* target = nullptr;
    for (auto& c : cmds_)
        if (c.ds != VK_NULL_HANDLE) {
            target = &c;
            break;
        }
    if (!target) return;
    VkDescriptorSet ds = target->ds;
    VkBuffer saved[6];
    for (int i = 0; i < 6; i++) saved[i] = target->ds_bufs[i] ? target->ds_bufs[i] : dummy_;
    VkDescriptorBufferInfo inf[6]{};
    for (auto& d : inf) {
        d.buffer = dummy_;
        d.offset = 0;
        d.range = VK_WHOLE_SIZE;
    }
    inf[1].buffer = stage_;
    inf[1].offset = 128;
    inf[1].range = stage_cap_ - 128;
    VkWriteDescriptorSet w[6]{};
    for (int i = 0; i < 6; i++) {
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = ds;
        w[i].dstBinding = (uint32_t)i;
        w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[i].pBufferInfo = &inf[i];
    }
    vkUpdateDescriptorSets(dev_, 6, w, 0, nullptr);
    VkPipeline p = pipeline(S_FP16_PROBE);
    VK_CHECK(vkResetCommandBuffer(cb_, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cb_, &bi));
    vkCmdBindPipeline(cb_, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    vkCmdBindDescriptorSets(cb_, VK_PIPELINE_BIND_POINT_COMPUTE, playout_, 0, 1, &ds, 0, nullptr);
    vkCmdDispatch(cb_, 8, 1, 1);
    VK_CHECK(vkEndCommandBuffer(cb_));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb_;
    VK_CHECK(vkResetFences(dev_, 1, &fence_));
    VK_CHECK(vkQueueSubmit(queue_, 1, &si, fence_));
    VK_CHECK(vkWaitForFences(dev_, 1, &fence_, VK_TRUE, UINT64_MAX));
    uint16_t out[8] = {};
    std::memcpy(out, stage_map_ + 128, sizeof(out));
    bool ok = true;
    for (int i = 0; i < 8; i++) ok = ok && (out[i] == expected[i]);
    fp16_native_rne_ = ok;
    VkDescriptorBufferInfo rinf[6]{};
    VkWriteDescriptorSet rw[6]{};
    for (int i = 0; i < 6; i++) {
        rinf[i].buffer = saved[i];
        rinf[i].offset = 0;
        rinf[i].range = VK_WHOLE_SIZE;
        rw[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        rw[i].dstSet = ds;
        rw[i].dstBinding = (uint32_t)i;
        rw[i].descriptorCount = 1;
        rw[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        rw[i].pBufferInfo = &rinf[i];
    }
    vkUpdateDescriptorSets(dev_, 6, rw, 0, nullptr);
    pipes_.erase((int)S_FP16_PROBE);
    vkDestroyPipeline(dev_, p, nullptr);
    if (getenv("YOLO_INFO"))
        fprintf(stderr, "vk: fp16 native RNE conversion = %s\n", ok ? "yes (native)" : "no (software helper)");
}

void VkBackend::stage_begin() {
    VK_CHECK(vkResetCommandBuffer(cb_, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cb_, &bi));
    stage_used_ = 0;
}

void VkBackend::stage_push(const void* src, VkDeviceSize bytes, VkBuffer dst) {
    if (bytes == 0) return;
    const VkDeviceSize need = align_up(bytes, 4);
    if (stage_used_ + need > stage_cap_) {
        if (need > stage_cap_) fail("vulkan: single upload larger than the staging buffer");
        stage_submit();
        stage_begin();
    }
    std::memcpy(stage_map_ + stage_used_, src, (size_t)bytes);
    VkBufferCopy bc{};
    bc.srcOffset = stage_used_;
    bc.dstOffset = 0;
    bc.size = bytes;
    vkCmdCopyBuffer(cb_, stage_, dst, 1, &bc);
    stage_used_ += need;
}

void VkBackend::stage_submit() {
    VK_CHECK(vkEndCommandBuffer(cb_));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb_;
    VK_CHECK(vkResetFences(dev_, 1, &fence_));
    VK_CHECK(vkQueueSubmit(queue_, 1, &si, fence_));
    VK_CHECK(vkWaitForFences(dev_, 1, &fence_, VK_TRUE, UINT64_MAX));
}

void VkBackend::teardown() {
    if (dev_ != VK_NULL_HANDLE) vkDeviceWaitIdle(dev_);
    for (auto& kv : pipes_)
        if (kv.second) vkDestroyPipeline(dev_, kv.second, nullptr);
    pipes_.clear();
    if (qpool_) vkDestroyQueryPool(dev_, qpool_, nullptr);
    if (dpool_) vkDestroyDescriptorPool(dev_, dpool_, nullptr);
    if (playout_) vkDestroyPipelineLayout(dev_, playout_, nullptr);
    if (dsl_) vkDestroyDescriptorSetLayout(dev_, dsl_, nullptr);
    if (stage_mem_) vkFreeMemory(dev_, stage_mem_, nullptr);
    if (stage_) vkDestroyBuffer(dev_, stage_, nullptr);
    if (arena_map_) {
        vkUnmapMemory(dev_, mem_);
        arena_map_ = nullptr;
    }
    if (mem_) vkFreeMemory(dev_, mem_, nullptr);
    for (VkBuffer b : owned_)
        if (b) vkDestroyBuffer(dev_, b, nullptr);
    if (fence_) vkDestroyFence(dev_, fence_, nullptr);
    if (frame_fence_) vkDestroyFence(dev_, frame_fence_, nullptr);
    if (cmdpool_) vkDestroyCommandPool(dev_, cmdpool_, nullptr);
    if (dev_) vkDestroyDevice(dev_, nullptr);
    if (inst_) vkDestroyInstance(inst_, nullptr);
}

void VkBackend::write_ds(VkDescriptorSet ds, std::initializer_list<VkBuffer> bufs, int output_binding) {
    VkDescriptorBufferInfo inf[6];
    VkWriteDescriptorSet w[6];
    int i = 0;
    for (VkBuffer b : bufs) {
        inf[i].buffer = b ? b : dummy_;
        inf[i].offset = 0;
        inf[i].range = VK_WHOLE_SIZE;
        i++;
    }
    // the lowering convention is "all bindings read except the last one, which is the output";
    // the few commands with more than one output patch `writes` right after this call
    if (cur_cmd_) {
        cur_cmd_->reads.clear();
        cur_cmd_->writes.clear();
        const int outb = output_binding >= 0 ? output_binding : i - 1;
        int k = 0;
        for (VkBuffer b : bufs) {
            if (k != outb) cur_cmd_->reads.push_back(b);
            else cur_cmd_->writes.push_back(b);
            k++;
        }
    }
    for (; i < 6; i++) {
        inf[i].buffer = dummy_;
        inf[i].offset = 0;
        inf[i].range = VK_WHOLE_SIZE;
    }
    if (cur_cmd_)
        for (int b = 0; b < 6; b++) cur_cmd_->ds_bufs[b] = inf[b].buffer;
    for (i = 0; i < 6; i++) {
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].pNext = nullptr;
        w[i].dstSet = ds;
        w[i].dstBinding = (uint32_t)i;
        w[i].dstArrayElement = 0;
        w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[i].pImageInfo = nullptr;
        w[i].pBufferInfo = &inf[i];
        w[i].pTexelBufferView = nullptr;
    }
    vkUpdateDescriptorSets(dev_, 6, w, 0, nullptr);
}


}  // namespace yolo
