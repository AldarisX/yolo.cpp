// vkprobe.cpp - enumerate Vulkan devices and report the capabilities the yolo.cpp
// Vulkan backend cares about (fp16 shader math, 16-bit storage, cooperative matrix).
#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static const char* comp_name(VkComponentTypeKHR t) {
    switch (t) {
        case VK_COMPONENT_TYPE_FLOAT16_KHR: return "f16";
        case VK_COMPONENT_TYPE_FLOAT32_KHR: return "f32";
        case VK_COMPONENT_TYPE_FLOAT64_KHR: return "f64";
        case VK_COMPONENT_TYPE_SINT8_KHR: return "s8";
        case VK_COMPONENT_TYPE_SINT16_KHR: return "s16";
        case VK_COMPONENT_TYPE_SINT32_KHR: return "s32";
        case VK_COMPONENT_TYPE_SINT64_KHR: return "s64";
        case VK_COMPONENT_TYPE_UINT8_KHR: return "u8";
        case VK_COMPONENT_TYPE_UINT16_KHR: return "u16";
        case VK_COMPONENT_TYPE_UINT32_KHR: return "u32";
        case VK_COMPONENT_TYPE_UINT64_KHR: return "u64";
        default: return "?";
    }
}

static const char* scope_name(VkScopeKHR s) {
    switch (s) {
        case VK_SCOPE_DEVICE_KHR: return "device";
        case VK_SCOPE_WORKGROUP_KHR: return "workgroup";
        case VK_SCOPE_SUBGROUP_KHR: return "subgroup";
        case VK_SCOPE_QUEUE_FAMILY_KHR: return "queue";
        default: return "?";
    }
}

static std::vector<std::string> device_exts(VkPhysicalDevice pd) {
    uint32_t n = 0;
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> p(n);
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &n, p.data());
    std::vector<std::string> out;
    for (auto& e : p) out.push_back(e.extensionName);
    return out;
}

static bool has(const std::vector<std::string>& v, const char* s) {
    for (auto& x : v)
        if (x == s) return true;
    return false;
}

int main() {
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.pApplicationName = "vkprobe";
    ai.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo = &ai;
    VkInstance inst = nullptr;
    if (vkCreateInstance(&ci, nullptr, &inst) != VK_SUCCESS) {
        printf("vkCreateInstance failed\n");
        return 1;
    }
    uint32_t nd = 0;
    vkEnumeratePhysicalDevices(inst, &nd, nullptr);
    std::vector<VkPhysicalDevice> devs(nd);
    vkEnumeratePhysicalDevices(inst, &nd, devs.data());
    printf("devices: %u\n", nd);

    auto pfnEnumerateCoop = (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)vkGetInstanceProcAddr(
        inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");

    for (uint32_t d = 0; d < nd; d++) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(devs[d], &p);
        printf("\n=== GPU%u: %s ===\n", d, p.deviceName);
        printf("  api=%u.%u.%u driver=%u.%u.%u type=%d\n", VK_VERSION_MAJOR(p.apiVersion),
               VK_VERSION_MINOR(p.apiVersion), VK_VERSION_PATCH(p.apiVersion),
               VK_VERSION_MAJOR(p.driverVersion), VK_VERSION_MINOR(p.driverVersion),
               VK_VERSION_PATCH(p.driverVersion), (int)p.deviceType);

        VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        VkPhysicalDevice16BitStorageFeatures s16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
        VkPhysicalDeviceShaderFloat16Int8Features sf16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
        VkPhysicalDevice8BitStorageFeatures s8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES};
        VkPhysicalDeviceSubgroupProperties sg{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
        VkPhysicalDeviceSubgroupSizeControlProperties ssc{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        f2.pNext = &s16;
        s16.pNext = &sf16;
        sf16.pNext = &s8;
        vkGetPhysicalDeviceFeatures2(devs[d], &f2);
        p2.pNext = &sg;
        sg.pNext = &ssc;
        vkGetPhysicalDeviceProperties2(devs[d], &p2);
        printf("  shaderFloat16=%d shaderInt8=%d storageBuffer16BitAccess=%d uniformAndStorage16=%d\n",
               (int)sf16.shaderFloat16, (int)sf16.shaderInt8, (int)s16.storageBuffer16BitAccess,
               (int)s16.uniformAndStorageBuffer16BitAccess);
        printf("  storageBuffer8BitAccess=%d\n", (int)s8.storageBuffer8BitAccess);

        printf("  subgroupSize=%u min=%u max=%u stages=0x%x ops=0x%x maxComputeSharedMemory=%u maxInvocations=%u\n",
               sg.subgroupSize, ssc.minSubgroupSize, ssc.maxSubgroupSize, sg.supportedStages, sg.supportedOperations,
               p.limits.maxComputeSharedMemorySize, p.limits.maxComputeWorkGroupInvocations);
        printf("  maxWorkGroupSize=%u,%u,%u maxStorageBufferRange=%u\n", p.limits.maxComputeWorkGroupSize[0],
               p.limits.maxComputeWorkGroupSize[1], p.limits.maxComputeWorkGroupSize[2],
               p.limits.maxStorageBufferRange);

        auto exts = device_exts(devs[d]);
        printf("  VK_KHR_cooperative_matrix=%d VK_KHR_shader_float16_int8=%d VK_KHR_16bit_storage=%d\n",
               (int)has(exts, "VK_KHR_cooperative_matrix"), (int)has(exts, "VK_KHR_shader_float16_int8"),
               (int)has(exts, "VK_KHR_16bit_storage"));

        // subgroup rotate: core in Vulkan 1.4, otherwise the KHR extension must be enabled
        {
            VkPhysicalDeviceVulkan14Features f14{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES};
            VkPhysicalDeviceShaderSubgroupRotateFeatures srf{
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES};
            VkPhysicalDeviceFeatures2 q{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            const bool core14 = p.apiVersion >= VK_API_VERSION_1_4;
            q.pNext = &f14;
            vkGetPhysicalDeviceFeatures2(devs[d], &q);
            // clang-format off
            const bool rotate = core14 ? (bool)f14.shaderSubgroupRotate : (bool)srf.shaderSubgroupRotate;
            const bool clustered = core14 ? (bool)f14.shaderSubgroupRotateClustered
                                          : (bool)srf.shaderSubgroupRotateClustered;
            // clang-format on
            printf("  VK_KHR_shader_subgroup_rotate: ext=%d core1.4=%d subgroupRotate=%d clustered=%d\n",
                   (int)has(exts, "VK_KHR_shader_subgroup_rotate"), (int)core14, (int)rotate, (int)clustered);
        }
        // memory priority
        {
            VkPhysicalDeviceMemoryPriorityFeaturesEXT mpf{
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT};
            VkPhysicalDeviceFeatures2 q{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            q.pNext = &mpf;
            vkGetPhysicalDeviceFeatures2(devs[d], &q);
            printf("  VK_EXT_memory_priority: ext=%d memoryPriority=%d\n",
                   (int)has(exts, "VK_EXT_memory_priority"), (int)mpf.memoryPriority);
        }
        printf("  extensions=%zu\n", exts.size());

        if (pfnEnumerateCoop && has(exts, "VK_KHR_cooperative_matrix")) {
            uint32_t nc = 0;
            VkResult r = pfnEnumerateCoop(devs[d], &nc, nullptr);
            if (r == VK_SUCCESS && nc) {
                std::vector<VkCooperativeMatrixPropertiesKHR> props(nc);
                for (auto& x : props) {
                    x = VkCooperativeMatrixPropertiesKHR{VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR};
                }
                pfnEnumerateCoop(devs[d], &nc, props.data());
                printf("  cooperativeMatrixProperties: %u\n", nc);
                // one line per shape/type combination
                for (uint32_t i = 0; i < nc; i++) {
                    auto& x = props[i];
                    printf("    M=%u N=%u K=%u A=%s B=%s C=%s R=%s sat=%d scope=%s\n", x.MSize, x.NSize, x.KSize,
                           comp_name(x.AType), comp_name(x.BType), comp_name(x.CType), comp_name(x.ResultType),
                           (int)x.saturatingAccumulation, scope_name(x.scope));
                }
            } else {
                printf("  cooperativeMatrixProperties: query returned %d\n", (int)r);
            }
        }

        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(devs[d], &mp);
        printf("  memory heaps=%u types=%u\n", mp.memoryHeapCount, mp.memoryTypeCount);
        for (uint32_t i = 0; i < mp.memoryHeapCount; i++)
            printf("    heap%u size=%.2f GiB flags=0x%x\n", i, mp.memoryHeaps[i].size / (1024.0 * 1024 * 1024),
                   mp.memoryHeaps[i].flags);
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
            printf("    type%u heap=%u flags=0x%x\n", i, mp.memoryTypes[i].heapIndex, mp.memoryTypes[i].propertyFlags);
    }
    vkDestroyInstance(inst, nullptr);
    return 0;
}
