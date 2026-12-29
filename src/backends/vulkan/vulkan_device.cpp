// vulkan_device.cpp - physical device probing, instance creation and backend registration.
#include "backends/vulkan/vulkan_backend.h"

namespace yolo {

bool ext_present(VkPhysicalDevice pd, const char* name) {
    uint32_t n = 0;
    if (vkEnumerateDeviceExtensionProperties(pd, nullptr, &n, nullptr) != VK_SUCCESS || n == 0) return false;
    std::vector<VkExtensionProperties> props(n);
    if (vkEnumerateDeviceExtensionProperties(pd, nullptr, &n, props.data()) != VK_SUCCESS) return false;
    for (auto& e : props)
        if (std::strcmp(e.extensionName, name) == 0) return true;
    return false;
}

void probe_device(VkInstance inst, VkPhysicalDevice pd, Probe& p) {
    p.pd = pd;
    vkGetPhysicalDeviceProperties(pd, &p.props);

    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceShaderFloat16Int8Features sf16{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceShaderSubgroupRotateFeatures rot{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES};
    VkPhysicalDeviceMemoryPriorityFeaturesEXT mp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT};
    VkPhysicalDeviceSubgroupSizeControlFeaturesEXT ssf{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT};
    VkPhysicalDeviceSubgroupProperties sg{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceSubgroupSizeControlPropertiesEXT ssp{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT};
    VkPhysicalDeviceFloatControlsProperties fc{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES};
    VkPhysicalDeviceShaderIntegerDotProductFeatures idf{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES};
    VkPhysicalDeviceShaderIntegerDotProductProperties idp{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &f11;
    f11.pNext = &f12;
    f12.pNext = &sf16;
    sf16.pNext = &idf;
    idf.pNext = &cm;
    cm.pNext = &rot;
    rot.pNext = &mp;
    mp.pNext = &ssf;
    vkGetPhysicalDeviceFeatures2(pd, &f2);
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &sg;
    sg.pNext = &ssp;
    ssp.pNext = &fc;
    fc.pNext = &idp;
    vkGetPhysicalDeviceProperties2(pd, &p2);

    p.subgroup = sg.subgroupSize;
    p.ext_coopmat = ext_present(pd, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    p.ext_rotate = ext_present(pd, "VK_KHR_shader_subgroup_rotate");
    p.ext_memprio = ext_present(pd, VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME);
    p.ext_subgroup_size = ext_present(pd, "VK_EXT_subgroup_size_control");
    p.f16 = f12.shaderFloat16 != 0;
    p.dot = idf.shaderIntegerDotProduct != 0;
    p.i8 = sf16.shaderInt8 != 0;
    p.dot_accel_i8 = idp.integerDotProduct4x8BitPackedMixedSignednessAccelerated != 0;
    p.s16 = f11.storageBuffer16BitAccess != 0;
    p.memmodel = f12.vulkanMemoryModel != 0;
    p.device_scope = f12.vulkanMemoryModelDeviceScope != 0;
    p.coopmat = p.ext_coopmat && cm.cooperativeMatrix != 0;
    p.rotate = p.ext_rotate && rot.shaderSubgroupRotate != 0;
    p.memprio = p.ext_memprio && mp.memoryPriority != 0;
    p.subgroup_size_control = p.ext_subgroup_size && ssf.subgroupSizeControl != 0;
    p.compute_full_subgroups = p.subgroup_size_control && ssf.computeFullSubgroups != 0;
    p.min_subgroup = ssp.minSubgroupSize;
    p.max_subgroup = ssp.maxSubgroupSize;
    p.subgroup_stages = ssp.requiredSubgroupSizeStages;
    p.subgroup_arithmetic = (sg.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
    p.rte_f16 = fc.shaderRoundingModeRTEFloat16 != 0;

    // CU count is reported as a capability diagnostic when the vendor exposes it. The
    // convolution tile is selected from integrated/discrete memory behavior instead.
    p.ext_coreprops = ext_present(pd, "VK_AMD_shader_core_properties");
    if (p.ext_coreprops) {
        VkPhysicalDeviceShaderCorePropertiesAMD sc{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_AMD};
        VkPhysicalDeviceProperties2 p2c{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p2c.pNext = &sc;
        vkGetPhysicalDeviceProperties2(pd, &p2c);
        p.compute_units = sc.shaderEngineCount * sc.shaderArraysPerEngineCount * sc.computeUnitsPerShaderArray;
    } else if (ext_present(pd, "VK_NV_shader_sm_builtins")) {
        VkPhysicalDeviceShaderSMBuiltinsPropertiesNV sm{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_PROPERTIES_NV};
        VkPhysicalDeviceProperties2 p2n{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p2n.pNext = &sm;
        vkGetPhysicalDeviceProperties2(pd, &p2n);
        p.compute_units = sm.shaderSMCount;
    }

    if (p.coopmat) {
        auto get_cm_props = (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)
            vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
        uint32_t nc = 0;
        if (get_cm_props && get_cm_props(pd, &nc, nullptr) == VK_SUCCESS && nc) {
            std::vector<VkCooperativeMatrixPropertiesKHR> cmprops(nc);
            for (auto& c : cmprops) c.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
            if (get_cm_props(pd, &nc, cmprops.data()) == VK_SUCCESS) {
                for (const auto& c : cmprops) {
                    if (c.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && c.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                        c.MSize == 16 && c.NSize == 16 && c.KSize == 16 && c.scope == VK_SCOPE_SUBGROUP_KHR) {
                        if (c.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && c.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR)
                            p.cm_f32acc = true;
                        if (c.CType == VK_COMPONENT_TYPE_FLOAT16_KHR && c.ResultType == VK_COMPONENT_TYPE_FLOAT16_KHR)
                            p.cm_f16acc = true;
                    }
                    if (c.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && c.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                        c.MSize == 8 && c.NSize == 8 && c.KSize == 16 && c.scope == VK_SCOPE_SUBGROUP_KHR &&
                        c.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && c.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR)
                        p.cm_f32acc8 = true;
                }
            }
        }
    }

    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> q(nq);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, q.data());
    for (uint32_t i = 0; i < nq; i++)
        if ((q[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && q[i].queueCount > 0) {
            p.qfam = i;
            p.timestamps = q[i].timestampValidBits > 0;
            break;
        }

    VkPhysicalDeviceMemoryProperties mm{};
    vkGetPhysicalDeviceMemoryProperties(pd, &mm);
    for (uint32_t i = 0; i < mm.memoryHeapCount; i++)
        if (mm.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
            p.vram += (double)mm.memoryHeaps[i].size / (1024.0 * 1024.0 * 1024.0);
}

VkInstance create_instance(bool validation) {
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.pApplicationName = "yolo.cpp";
    ai.pEngineName = "yolo.cpp";
    ai.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo = &ai;
    std::vector<const char*> layers;
    if (validation) layers.push_back("VK_LAYER_KHRONOS_validation");
    ci.enabledLayerCount = (uint32_t)layers.size();
    ci.ppEnabledLayerNames = layers.data();
    VkInstance inst = VK_NULL_HANDLE;
    VkResult r = vkCreateInstance(&ci, nullptr, &inst);
    if (r != VK_SUCCESS && validation) {  // the layer may simply not be installed
        ci.enabledLayerCount = 0;
        ci.ppEnabledLayerNames = nullptr;
        r = vkCreateInstance(&ci, nullptr, &inst);
    }
    if (r != VK_SUCCESS) fail(std::string("vulkan: vkCreateInstance -> ") + vk_str(r));
    return inst;
}


// ---------------------------------------------------------------- public API
static std::vector<VulkanDeviceInfo> vulkan_devices() {
    std::vector<VulkanDeviceInfo> out;
    VkInstance inst = VK_NULL_HANDLE;
    try {
        inst = create_instance(false);
    } catch (const std::exception&) {
        return out;
    }
    uint32_t n = 0;
    if (vkEnumeratePhysicalDevices(inst, &n, nullptr) == VK_SUCCESS && n) {
        std::vector<VkPhysicalDevice> pds(n);
        vkEnumeratePhysicalDevices(inst, &n, pds.data());
        for (uint32_t i = 0; i < n; i++) {
            Probe p;
            probe_device(inst, pds[i], p);
            VulkanDeviceInfo d;
            d.index = (int)i;
            d.name = p.props.deviceName;
            switch (p.props.deviceType) {
                case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: d.type = "discrete"; break;
                case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: d.type = "integrated"; break;
                case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: d.type = "virtual"; break;
                case VK_PHYSICAL_DEVICE_TYPE_CPU: d.type = "cpu"; break;
                default: d.type = "other"; break;
            }
            d.api = p.props.apiVersion;
            d.subgroup = p.subgroup;
            d.vram_gb = p.vram;
            d.cooperative_matrix = p.coopmat;
            d.shader_float16 = p.f16;
            d.storage_16bit = p.s16;
            d.subgroup_rotate = p.rotate;
            d.memory_priority = p.memprio;
            out.push_back(d);
        }
    }
    vkDestroyInstance(inst, nullptr);
    return out;
}

static std::unique_ptr<Backend> create_vulkan_backend(const BackendOptions& o) {
    return std::unique_ptr<Backend>(new VkBackend(o.device, o.quant));
}

static std::vector<DeviceInfo> list_vulkan_devices() {
    std::vector<DeviceInfo> out;
    for (const auto& v : vulkan_devices()) {
        DeviceInfo d;
        d.backend = "vulkan";
        d.index = v.index;
        d.name = v.name;
        d.type = v.type;
        d.api = v.api;
        d.subgroup = v.subgroup;
        d.vram_gb = v.vram_gb;
        d.cooperative_matrix = v.cooperative_matrix;
        d.shader_float16 = v.shader_float16;
        d.storage_16bit = v.storage_16bit;
        d.subgroup_rotate = v.subgroup_rotate;
        d.memory_priority = v.memory_priority;
        out.push_back(std::move(d));
    }
    return out;
}

void register_vulkan_backend(BackendRegistry& reg) {
    reg.add(BackendDescriptor{"vulkan", {"vk"}, list_vulkan_devices, create_vulkan_backend});
}

}  // namespace yolo
