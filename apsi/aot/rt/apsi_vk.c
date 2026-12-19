/* Vulkan for Apsi: GPU kernels written in Apsi (compiled by Apsi to SPIR-V) on any vendor's card -- AMD, NVIDIA,
   Intel, Apple (MoltenVK), phones -- and on the processor with Mesa's lavapipe when there is no card.

   The loader is opened at run time; nothing about Vulkan is needed to build. One context per process: the fastest
   device (discrete > integrated > others; APSI_VK_DEVICE=k picks the k-th), a compute vk_queue (a compute-only family
   when the device has one: AMD's asynchronous compute queues), pipelines cached by their SPIR-V, buffers reused
   by size, device-local memory with a staging copy on cards whose fast memory the processor cannot see, and
   direct host-visible memory where it can (integrated GPUs, ReBAR, lavapipe). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "apsi_vkdefs.h"
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#define VKF(name) static PFN_##name name
typedef VkResult (VKAPI_PTR *PFN_vkCreateInstance)(const VkInstanceCreateInfo *, const VkAllocationCallbacks *, VkInstance *);
typedef VkResult (VKAPI_PTR *PFN_vkEnumeratePhysicalDevices)(VkInstance, uint32_t *, VkPhysicalDevice *);
typedef void (VKAPI_PTR *PFN_vkGetPhysicalDeviceProperties)(VkPhysicalDevice, VkPhysicalDeviceProperties *);
typedef void (VKAPI_PTR *PFN_vkGetPhysicalDeviceQueueFamilyProperties)(VkPhysicalDevice, uint32_t *, VkQueueFamilyProperties *);
typedef void (VKAPI_PTR *PFN_vkGetPhysicalDeviceMemoryProperties)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties *);
typedef VkResult (VKAPI_PTR *PFN_vkCreateDevice)(VkPhysicalDevice, const VkDeviceCreateInfo *, const VkAllocationCallbacks *, VkDevice *);
typedef void (VKAPI_PTR *PFN_vkGetDeviceQueue)(VkDevice, uint32_t, uint32_t, VkQueue *);
typedef VkResult (VKAPI_PTR *PFN_vkCreateBuffer)(VkDevice, const VkBufferCreateInfo *, const VkAllocationCallbacks *, VkBuffer *);
typedef void (VKAPI_PTR *PFN_vkDestroyBuffer)(VkDevice, VkBuffer, const VkAllocationCallbacks *);
typedef void (VKAPI_PTR *PFN_vkGetBufferMemoryRequirements)(VkDevice, VkBuffer, VkMemoryRequirements *);
typedef VkResult (VKAPI_PTR *PFN_vkAllocateMemory)(VkDevice, const VkMemoryAllocateInfo *, const VkAllocationCallbacks *, VkDeviceMemory *);
typedef void (VKAPI_PTR *PFN_vkFreeMemory)(VkDevice, VkDeviceMemory, const VkAllocationCallbacks *);
typedef VkResult (VKAPI_PTR *PFN_vkBindBufferMemory)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
typedef VkResult (VKAPI_PTR *PFN_vkMapMemory)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void **);
typedef void (VKAPI_PTR *PFN_vkUnmapMemory)(VkDevice, VkDeviceMemory);
typedef VkResult (VKAPI_PTR *PFN_vkCreateShaderModule)(VkDevice, const VkShaderModuleCreateInfo *, const VkAllocationCallbacks *, VkShaderModule *);
typedef VkResult (VKAPI_PTR *PFN_vkCreateDescriptorSetLayout)(VkDevice, const VkDescriptorSetLayoutCreateInfo *, const VkAllocationCallbacks *, VkDescriptorSetLayout *);
typedef VkResult (VKAPI_PTR *PFN_vkCreatePipelineLayout)(VkDevice, const VkPipelineLayoutCreateInfo *, const VkAllocationCallbacks *, VkPipelineLayout *);
typedef VkResult (VKAPI_PTR *PFN_vkCreateComputePipelines)(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo *, const VkAllocationCallbacks *, VkPipeline *);
typedef VkResult (VKAPI_PTR *PFN_vkCreateDescriptorPool)(VkDevice, const VkDescriptorPoolCreateInfo *, const VkAllocationCallbacks *, VkDescriptorPool *);
typedef VkResult (VKAPI_PTR *PFN_vkAllocateDescriptorSets)(VkDevice, const VkDescriptorSetAllocateInfo *, VkDescriptorSet *);
typedef VkResult (VKAPI_PTR *PFN_vkFreeDescriptorSets)(VkDevice, VkDescriptorPool, uint32_t, const VkDescriptorSet *);
typedef void (VKAPI_PTR *PFN_vkUpdateDescriptorSets)(VkDevice, uint32_t, const VkWriteDescriptorSet *, uint32_t, const void *);
typedef VkResult (VKAPI_PTR *PFN_vkCreateCommandPool)(VkDevice, const VkCommandPoolCreateInfo *, const VkAllocationCallbacks *, VkCommandPool *);
typedef VkResult (VKAPI_PTR *PFN_vkAllocateCommandBuffers)(VkDevice, const VkCommandBufferAllocateInfo *, VkCommandBuffer *);
typedef VkResult (VKAPI_PTR *PFN_vkBeginCommandBuffer)(VkCommandBuffer, const VkCommandBufferBeginInfo *);
typedef VkResult (VKAPI_PTR *PFN_vkEndCommandBuffer)(VkCommandBuffer);
typedef VkResult (VKAPI_PTR *PFN_vkResetCommandBuffer)(VkCommandBuffer, VkFlags);
typedef void (VKAPI_PTR *PFN_vkCmdBindPipeline)(VkCommandBuffer, int32_t, VkPipeline);
typedef void (VKAPI_PTR *PFN_vkCmdBindDescriptorSets)(VkCommandBuffer, int32_t, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet *, uint32_t, const uint32_t *);
typedef void (VKAPI_PTR *PFN_vkCmdPushConstants)(VkCommandBuffer, VkPipelineLayout, VkFlags, uint32_t, uint32_t, const void *);
typedef void (VKAPI_PTR *PFN_vkCmdDispatch)(VkCommandBuffer, uint32_t, uint32_t, uint32_t);
typedef void (VKAPI_PTR *PFN_vkCmdCopyBuffer)(VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy *);
typedef void (VKAPI_PTR *PFN_vkCmdPipelineBarrier)(VkCommandBuffer, VkFlags, VkFlags, VkFlags, uint32_t, const VkMemoryBarrier *, uint32_t, const void *, uint32_t, const void *);
typedef VkResult (VKAPI_PTR *PFN_vkQueueSubmit)(VkQueue, uint32_t, const VkSubmitInfo *, VkFence);
typedef VkResult (VKAPI_PTR *PFN_vkCreateFence)(VkDevice, const VkFenceCreateInfo *, const VkAllocationCallbacks *, VkFence *);
typedef VkResult (VKAPI_PTR *PFN_vkWaitForFences)(VkDevice, uint32_t, const VkFence *, VkBool32, uint64_t);
typedef VkResult (VKAPI_PTR *PFN_vkResetFences)(VkDevice, uint32_t, const VkFence *);

VKF(vkCreateInstance); VKF(vkEnumeratePhysicalDevices); VKF(vkGetPhysicalDeviceProperties);
VKF(vkGetPhysicalDeviceQueueFamilyProperties); VKF(vkGetPhysicalDeviceMemoryProperties); VKF(vkCreateDevice);
VKF(vkGetDeviceQueue); VKF(vkCreateBuffer); VKF(vkDestroyBuffer); VKF(vkGetBufferMemoryRequirements);
VKF(vkAllocateMemory); VKF(vkFreeMemory); VKF(vkBindBufferMemory); VKF(vkMapMemory); VKF(vkUnmapMemory);
VKF(vkCreateShaderModule); VKF(vkCreateDescriptorSetLayout); VKF(vkCreatePipelineLayout);
VKF(vkCreateComputePipelines); VKF(vkCreateDescriptorPool); VKF(vkAllocateDescriptorSets); VKF(vkFreeDescriptorSets);
VKF(vkUpdateDescriptorSets); VKF(vkCreateCommandPool); VKF(vkAllocateCommandBuffers); VKF(vkBeginCommandBuffer);
VKF(vkEndCommandBuffer); VKF(vkResetCommandBuffer); VKF(vkCmdBindPipeline); VKF(vkCmdBindDescriptorSets);
VKF(vkCmdPushConstants); VKF(vkCmdDispatch); VKF(vkCmdCopyBuffer); VKF(vkCmdPipelineBarrier); VKF(vkQueueSubmit);
VKF(vkCreateFence); VKF(vkWaitForFences); VKF(vkResetFences);

static char vk_err[256];
static int vk_state;                                  /* 0 not tried, 1 ready, -1 no Vulkan */
static VkInstance vk_inst;
static VkPhysicalDevice vk_phys;
static VkDevice vk_dev;
static VkQueue vk_queue;
static uint32_t vk_qfam;
static int vk_gfam = -1;                              /* the graphics family (-1: the device cannot draw) */
static VkQueue vk_gqueue;
static VkPhysicalDeviceProperties vk_props;
static VkPhysicalDeviceMemoryProperties vk_memp;
static VkCommandPool vk_cpool;
static VkCommandBuffer vk_cbuf;
static VkFence vk_fence;
static int mem_direct = -1;                           /* a type both device-local and host-visible (or any host-visible on UMA) */
static int mem_device = -1, mem_host = -1;            /* device-local; host-visible+coherent (staging) */

const char *apsi_vk_error(void) { return vk_err; }

static void *vk_lib;
static PFN_vkGetInstanceProcAddr vk_gipa;
static float vk_aniso;                               /* the sampler's anisotropy (0: none) */
static int vk_wsi;                                    /* the instance and device can present to windows */
#if defined(_WIN32)
#define VK_PLATFORM_SURFACE "VK_KHR_win32_surface"
#elif defined(__APPLE__)
#define VK_PLATFORM_SURFACE "VK_EXT_metal_surface"
#else
#define VK_PLATFORM_SURFACE "VK_KHR_xlib_surface"
#endif

static int load_loader(void) {
#ifdef _WIN32
    vk_lib = (void *)LoadLibraryA("vulkan-1.dll");
    if (!vk_lib) return 0;
    vk_gipa = (PFN_vkGetInstanceProcAddr)(void *)GetProcAddress((HMODULE)vk_lib, "vkGetInstanceProcAddr");
#else
    const char *names[] = {"libvulkan.so.1", "libvulkan.so", "libvulkan.1.dylib", "libMoltenVK.dylib", NULL};
    for (int i = 0; names[i] && !vk_lib; i++) vk_lib = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
    if (!vk_lib) return 0;
    vk_gipa = (PFN_vkGetInstanceProcAddr)dlsym(vk_lib, "vkGetInstanceProcAddr");
#endif
    return vk_gipa != NULL;
}

#define LOADI(n) n = (PFN_##n)vk_gipa(vk_inst, #n); if (!n) { snprintf(vk_err, sizeof vk_err, "Vulkan: no %s", #n); return 0; }

static int load_instance_fns(void) {
    LOADI(vkEnumeratePhysicalDevices) LOADI(vkGetPhysicalDeviceProperties) LOADI(vkGetPhysicalDeviceQueueFamilyProperties)
    LOADI(vkGetPhysicalDeviceMemoryProperties) LOADI(vkCreateDevice) LOADI(vkGetDeviceQueue) LOADI(vkCreateBuffer)
    LOADI(vkDestroyBuffer) LOADI(vkGetBufferMemoryRequirements) LOADI(vkAllocateMemory) LOADI(vkFreeMemory)
    LOADI(vkBindBufferMemory) LOADI(vkMapMemory) LOADI(vkUnmapMemory) LOADI(vkCreateShaderModule)
    LOADI(vkCreateDescriptorSetLayout) LOADI(vkCreatePipelineLayout) LOADI(vkCreateComputePipelines)
    LOADI(vkCreateDescriptorPool) LOADI(vkAllocateDescriptorSets) LOADI(vkFreeDescriptorSets)
    LOADI(vkUpdateDescriptorSets) LOADI(vkCreateCommandPool) LOADI(vkAllocateCommandBuffers)
    LOADI(vkBeginCommandBuffer) LOADI(vkEndCommandBuffer) LOADI(vkResetCommandBuffer) LOADI(vkCmdBindPipeline)
    LOADI(vkCmdBindDescriptorSets) LOADI(vkCmdPushConstants) LOADI(vkCmdDispatch) LOADI(vkCmdCopyBuffer)
    LOADI(vkCmdPipelineBarrier) LOADI(vkQueueSubmit) LOADI(vkCreateFence) LOADI(vkWaitForFences) LOADI(vkResetFences)
    return 1;
}

static int vk_find_mem(uint32_t bits, VkFlags want, VkFlags avoid) {
    for (uint32_t i = 0; i < vk_memp.memoryTypeCount; i++)
        if ((bits >> i & 1) && (vk_memp.memoryTypes[i].propertyFlags & want) == want &&
            !(vk_memp.memoryTypes[i].propertyFlags & avoid)) return (int)i;
    return -1;
}

static int vk_rank(int t) {
    return t == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 0 : t == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 1 :
           t == VK_PHYSICAL_DEVICE_TYPE_CPU ? 3 : 2;
}

int apsi_vk_init(void) {
    if (vk_state) return vk_state > 0;
    vk_state = -1;
    if (!load_loader()) { snprintf(vk_err, sizeof vk_err, "Vulkan: no loader (install the GPU driver)"); return 0; }
    vkCreateInstance = (PFN_vkCreateInstance)vk_gipa(NULL, "vkCreateInstance");
    if (!vkCreateInstance) { snprintf(vk_err, sizeof vk_err, "Vulkan: no vkCreateInstance"); return 0; }
    VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, NULL, "apsi", 1, "apsi", 1, VK_API_VERSION_1_1};
    /* windows (gfx.window): the surface extensions, when the driver has them (offscreen and compute need none) */
    const char *iext[2];
    uint32_t niext = 0;
    PFN_vkEnumerateInstanceExtensionProperties enum_iext =
        (PFN_vkEnumerateInstanceExtensionProperties)vk_gipa(NULL, "vkEnumerateInstanceExtensionProperties");
    if (enum_iext && !getenv("APSI_VK_NO_WINDOW")) {
        uint32_t ne = 0;
        enum_iext(NULL, &ne, NULL);
        VkExtensionProperties *ep = (VkExtensionProperties *)calloc(ne ? ne : 1, sizeof *ep);
        enum_iext(NULL, &ne, ep);
        int has_surface = 0, has_platform = 0;
        for (uint32_t i = 0; i < ne; i++) {
            if (!strcmp(ep[i].extensionName, "VK_KHR_surface")) has_surface = 1;
            if (!strcmp(ep[i].extensionName, VK_PLATFORM_SURFACE)) has_platform = 1;
        }
        free(ep);
        if (has_surface && has_platform) { iext[0] = "VK_KHR_surface"; iext[1] = VK_PLATFORM_SURFACE; niext = 2; vk_wsi = 1; }
    }
    VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, NULL, 0, &app, 0, NULL, niext, iext};
    if (vkCreateInstance(&ici, NULL, &vk_inst) != VK_SUCCESS) { snprintf(vk_err, sizeof vk_err, "Vulkan: no instance"); return 0; }
    if (!load_instance_fns()) return 0;
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(vk_inst, &n, NULL);
    if (!n) { snprintf(vk_err, sizeof vk_err, "Vulkan: no device"); return 0; }
    VkPhysicalDevice *ds = (VkPhysicalDevice *)calloc(n, sizeof *ds);
    vkEnumeratePhysicalDevices(vk_inst, &n, ds);
    const char *pick = getenv("APSI_VK_DEVICE");
    int best = -1, br = 99;
    for (uint32_t i = 0; i < n; i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(ds[i], &p);
        if (p.apiVersion < VK_API_VERSION_1_1) continue;
        int r = vk_rank(p.deviceType);
        if (pick && *pick) { if ((int)i == atoi(pick)) { best = (int)i; break; } continue; }
        if (r < br) { br = r; best = (int)i; }
    }
    if (best < 0) { free(ds); snprintf(vk_err, sizeof vk_err, "Vulkan: no Vulkan 1.1 device"); return 0; }
    vk_phys = ds[best];
    free(ds);
    vkGetPhysicalDeviceProperties(vk_phys, &vk_props);
    vkGetPhysicalDeviceMemoryProperties(vk_phys, &vk_memp);
    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(vk_phys, &nq, NULL);
    VkQueueFamilyProperties *qs = (VkQueueFamilyProperties *)calloc(nq, sizeof *qs);
    vkGetPhysicalDeviceQueueFamilyProperties(vk_phys, &nq, qs);
    int fam = -1;
    for (uint32_t i = 0; i < nq; i++)               /* a compute-only family first (asynchronous compute) */
        if ((qs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(qs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) { fam = (int)i; break; }
    if (fam < 0)
        for (uint32_t i = 0; i < nq; i++) if (qs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { fam = (int)i; break; }
    int gfam = -1;                                  /* drawing: a family with graphics (it also computes) */
    for (uint32_t i = 0; i < nq; i++) if (qs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) { gfam = (int)i; break; }
    free(qs);
    if (fam < 0) { snprintf(vk_err, sizeof vk_err, "Vulkan: no compute vk_queue"); return 0; }
    vk_qfam = (uint32_t)fam;
    vk_gfam = gfam;
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci[2] = {{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, NULL, 0, vk_qfam, 1, &prio},
                                      {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, NULL, 0, (uint32_t)gfam, 1, &prio}};
    uint32_t nqci = gfam >= 0 && (uint32_t)gfam != vk_qfam ? 2 : 1;
    const char *dext[1];
    uint32_t ndext = 0;
    if (vk_wsi) {                                     /* presenting to a window: VK_KHR_swapchain */
        PFN_vkEnumerateDeviceExtensionProperties enum_dext =
            (PFN_vkEnumerateDeviceExtensionProperties)vk_gipa(vk_inst, "vkEnumerateDeviceExtensionProperties");
        uint32_t ne = 0;
        if (enum_dext) enum_dext(vk_phys, NULL, &ne, NULL);
        VkExtensionProperties *ep = (VkExtensionProperties *)calloc(ne ? ne : 1, sizeof *ep);
        if (enum_dext) enum_dext(vk_phys, NULL, &ne, ep);
        for (uint32_t i = 0; i < ne; i++) if (!strcmp(ep[i].extensionName, "VK_KHR_swapchain")) { dext[0] = "VK_KHR_swapchain"; ndext = 1; }
        free(ep);
        if (!ndext) vk_wsi = 0;
    }
    /* anisotropic filtering when the card has it (textures on the ground stay sharp at a slant): the features
       struct is 55 VkBool32 in the specification's order, samplerAnisotropy the 20th */
    VkBool32 feats[55], want[55];
    memset(feats, 0, sizeof feats); memset(want, 0, sizeof want);
    typedef void (VKAPI_PTR *PFN_feats)(VkPhysicalDevice, VkBool32 *);
    PFN_feats get_feats = (PFN_feats)vk_gipa(vk_inst, "vkGetPhysicalDeviceFeatures");
    if (get_feats) get_feats(vk_phys, feats);
    if (feats[19]) {
        float mx;
        memcpy(&mx, (const char *)&vk_props.limits + 272, 4);     /* limits.maxSamplerAnisotropy */
        if (mx >= 1.0f && mx <= 64.0f) { want[19] = 1; vk_aniso = mx > 16.0f ? 16.0f : mx; }
    }
    if (getenv("APSI_VK_INFO")) fprintf(stderr, "apsi vulkan: %s, anisotropy %s (%.0fx)\n", vk_props.deviceName,
                                        want[19] ? "on" : "off", (double)vk_aniso);
    VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, NULL, 0, nqci, qci, 0, NULL, ndext, dext,
                              want[19] ? (const void *)want : NULL};
    if (vkCreateDevice(vk_phys, &dci, NULL, &vk_dev) != VK_SUCCESS) { snprintf(vk_err, sizeof vk_err, "Vulkan: no device"); return 0; }
    vkGetDeviceQueue(vk_dev, vk_qfam, 0, &vk_queue);
    if (gfam >= 0) vkGetDeviceQueue(vk_dev, (uint32_t)gfam, 0, &vk_gqueue);
    VkCommandPoolCreateInfo pci = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL,
                                   VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, vk_qfam};
    vkCreateCommandPool(vk_dev, &pci, NULL, &vk_cpool);
    VkCommandBufferAllocateInfo cai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, vk_cpool,
                                       VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    vkAllocateCommandBuffers(vk_dev, &cai, &vk_cbuf);
    VkFenceCreateInfo fci = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, NULL, 0};
    vkCreateFence(vk_dev, &fci, NULL, &vk_fence);
    mem_direct = vk_find_mem(~0u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    mem_device = vk_find_mem(~0u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    mem_host = vk_find_mem(~0u, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                        VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0);
    if (mem_host < 0) mem_host = vk_find_mem(~0u, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    /* a discrete card's "device-local + host-visible" heap is often only 256 MB (no ReBAR): direct use only on
       integrated / processor devices, or when APSI_VK_DIRECT=1 */
    if (vk_props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && !(getenv("APSI_VK_DIRECT") && *getenv("APSI_VK_DIRECT") == '1'))
        mem_direct = -1;
    if (mem_direct < 0 && mem_device < 0) mem_direct = mem_host;
    vk_state = 1;
    return 1;
}

const char *apsi_vk_device(void) { return apsi_vk_init() ? vk_props.deviceName : ""; }
uint32_t apsi_vk_vendor(void) { return apsi_vk_init() ? vk_props.vendorID : 0; }    /* 0x1002 AMD, 0x10DE NVIDIA, 0x8086 Intel */

/* ---- buffers, reused by size (a kernel called in a loop allocates nothing after the first call) */
typedef struct { VkBuffer buf; VkDeviceMemory mem; void *map; VkDeviceSize size; int kind; int busy; } VBuf;
static VBuf vk_pool[64];
static int vk_npool;

static int vbuf_get(VkDeviceSize size, int kind, VBuf **out) {   /* kind 0: direct/host-visible, 1: device-local, 2: staging */
    if (size < 256) size = 256;
    for (int i = 0; i < vk_npool; i++)
        if (!vk_pool[i].busy && vk_pool[i].kind == kind && vk_pool[i].size >= size && vk_pool[i].size <= size * 2) {
            vk_pool[i].busy = 1; *out = &vk_pool[i]; return 1;
        }
    if (vk_npool == 64) {                                 /* drop an idle one */
        for (int i = 0; i < vk_npool; i++) if (!vk_pool[i].busy) {
            if (vk_pool[i].map) vkUnmapMemory(vk_dev, vk_pool[i].mem);
            vkDestroyBuffer(vk_dev, vk_pool[i].buf, NULL); vkFreeMemory(vk_dev, vk_pool[i].mem, NULL);
            vk_pool[i] = vk_pool[--vk_npool]; break;
        }
        if (vk_npool == 64) { snprintf(vk_err, sizeof vk_err, "Vulkan: too many buffers"); return 0; }
    }
    VBuf *b = &vk_pool[vk_npool];
    memset(b, 0, sizeof *b);
    VkBufferCreateInfo bci = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, size,
                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                              VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, NULL};
    if (vkCreateBuffer(vk_dev, &bci, NULL, &b->buf) != VK_SUCCESS) { snprintf(vk_err, sizeof vk_err, "Vulkan: buffer"); return 0; }
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(vk_dev, b->buf, &mr);
    int t = kind == 1 ? vk_find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0)
          : kind == 2 ? vk_find_mem(mr.memoryTypeBits, vk_memp.memoryTypes[mem_host].propertyFlags, 0)
          : vk_find_mem(mr.memoryTypeBits, vk_memp.memoryTypes[mem_direct].propertyFlags, 0);
    if (t < 0) { vkDestroyBuffer(vk_dev, b->buf, NULL); snprintf(vk_err, sizeof vk_err, "Vulkan: no memory type"); return 0; }
    VkMemoryAllocateInfo mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, mr.size, (uint32_t)t};
    if (vkAllocateMemory(vk_dev, &mai, NULL, &b->mem) != VK_SUCCESS) {
        vkDestroyBuffer(vk_dev, b->buf, NULL); snprintf(vk_err, sizeof vk_err, "Vulkan: out of GPU memory"); return 0;
    }
    vkBindBufferMemory(vk_dev, b->buf, b->mem, 0);
    if (kind != 1 && vkMapMemory(vk_dev, b->mem, 0, VK_WHOLE_SIZE, 0, &b->map) != VK_SUCCESS) {
        snprintf(vk_err, sizeof vk_err, "Vulkan: map"); return 0;
    }
    b->size = size; b->kind = kind; b->busy = 1;
    vk_npool++;
    *out = b;
    return 1;
}

/* ---- pipelines, cached by their SPIR-V */
typedef struct { uint64_t h; size_t n; int nbuf; uint32_t pcsize; VkShaderModule mod; VkDescriptorSetLayout dsl;
                 VkPipelineLayout pl; VkPipeline pipe; VkDescriptorPool dpool; } VPipe;
static VPipe vk_pipes[128];
static int vk_npipes;

static uint64_t vk_fnv(const void *p, size_t n) {
    const unsigned char *s = (const unsigned char *)p; uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++) { h ^= s[i]; h *= 1099511628211ULL; }
    return h;
}

static VPipe *get_pipe(const uint32_t *code, size_t nbytes, int nbuf, uint32_t pcsize) {
    uint64_t h = vk_fnv(code, nbytes);
    for (int i = 0; i < vk_npipes; i++)
        if (vk_pipes[i].h == h && vk_pipes[i].n == nbytes && vk_pipes[i].nbuf == nbuf && vk_pipes[i].pcsize == pcsize) return &vk_pipes[i];
    if (vk_npipes == 128) { snprintf(vk_err, sizeof vk_err, "Vulkan: too many kernels"); return NULL; }
    VPipe *p = &vk_pipes[vk_npipes];
    memset(p, 0, sizeof *p);
    p->h = h; p->n = nbytes; p->nbuf = nbuf; p->pcsize = pcsize;
    VkShaderModuleCreateInfo smi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, nbytes, code};
    if (vkCreateShaderModule(vk_dev, &smi, NULL, &p->mod) != VK_SUCCESS) { snprintf(vk_err, sizeof vk_err, "Vulkan: shader"); return NULL; }
    VkDescriptorSetLayoutBinding bs[64];
    for (int i = 0; i < nbuf; i++) {
        bs[i].binding = (uint32_t)i; bs[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; bs[i].descriptorCount = 1;
        bs[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; bs[i].pImmutableSamplers = NULL;
    }
    VkDescriptorSetLayoutCreateInfo dli = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, (uint32_t)nbuf, bs};
    vkCreateDescriptorSetLayout(vk_dev, &dli, NULL, &p->dsl);
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, (pcsize + 3) & ~3u};
    VkPipelineLayoutCreateInfo pli = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &p->dsl,
                                      pcsize ? 1u : 0u, pcsize ? &pr : NULL};
    vkCreatePipelineLayout(vk_dev, &pli, NULL, &p->pl);
    VkComputePipelineCreateInfo cpi;
    memset(&cpi, 0, sizeof cpi);
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = p->mod;
    cpi.stage.pName = "main";
    cpi.layout = p->pl;
    cpi.basePipelineIndex = -1;
    if (vkCreateComputePipelines(vk_dev, 0, 1, &cpi, NULL, &p->pipe) != VK_SUCCESS) {
        snprintf(vk_err, sizeof vk_err, "Vulkan: the kernel did not compile for this device"); return NULL;
    }
    VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, (uint32_t)(nbuf ? nbuf : 1) * 4};
    VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL,
                                      VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT, 4, 1, &ps};
    vkCreateDescriptorPool(vk_dev, &dpi, NULL, &p->dpool);
    vk_npipes++;
    return p;
}

/* Run a kernel: groups gx*gy*gz, push constants pc (the grid first), buffers in binding order. Buffers marked
   written are copied back into ptrs. 0 on success, else -1 (apsi_vk_error says why). */
int apsi_vk_run(const uint32_t *code, size_t nbytes, uint32_t gx, uint32_t gy, uint32_t gz, const void *pc,
                uint32_t pcsize, int nbuf, void *const *ptrs, const size_t *sizes, const int *written) {
    if (!apsi_vk_init()) return -1;
    if (nbuf > 64) { snprintf(vk_err, sizeof vk_err, "Vulkan: more than 64 buffers"); return -1; }
    VPipe *p = get_pipe(code, nbytes, nbuf, pcsize);
    if (!p) return -1;
    VBuf *dbuf[64], *sbuf[64];
    int staged = mem_direct < 0;
    for (int i = 0; i < nbuf; i++) {
        sbuf[i] = NULL;
        if (!vbuf_get(sizes[i], staged ? 1 : 0, &dbuf[i])) goto fail;
        if (staged) { if (!vbuf_get(sizes[i], 2, &sbuf[i])) goto fail; memcpy(sbuf[i]->map, ptrs[i], sizes[i]); }
        else memcpy(dbuf[i]->map, ptrs[i], sizes[i]);
    }
    VkDescriptorSet set;
    VkDescriptorSetAllocateInfo dai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, p->dpool, 1, &p->dsl};
    if (vkAllocateDescriptorSets(vk_dev, &dai, &set) != VK_SUCCESS) { snprintf(vk_err, sizeof vk_err, "Vulkan: descriptors"); goto fail; }
    VkDescriptorBufferInfo bi[64];
    VkWriteDescriptorSet ws[64];
    for (int i = 0; i < nbuf; i++) {
        bi[i].buffer = dbuf[i]->buf; bi[i].offset = 0; bi[i].range = sizes[i] ? sizes[i] : VK_WHOLE_SIZE;
        memset(&ws[i], 0, sizeof ws[i]);
        ws[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; ws[i].dstSet = set; ws[i].dstBinding = (uint32_t)i;
        ws[i].descriptorCount = 1; ws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; ws[i].pBufferInfo = &bi[i];
    }
    if (nbuf) vkUpdateDescriptorSets(vk_dev, (uint32_t)nbuf, ws, 0, NULL);
    vkResetCommandBuffer(vk_cbuf, 0);
    VkCommandBufferBeginInfo cbi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL,
                                    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, NULL};
    vkBeginCommandBuffer(vk_cbuf, &cbi);
    VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, 0, 0};
    if (staged) {
        for (int i = 0; i < nbuf; i++) { VkBufferCopy c = {0, 0, sizes[i]}; if (sizes[i]) vkCmdCopyBuffer(vk_cbuf, sbuf[i]->buf, dbuf[i]->buf, 1, &c); }
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(vk_cbuf, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    }
    vkCmdBindPipeline(vk_cbuf, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    vkCmdBindDescriptorSets(vk_cbuf, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &set, 0, NULL);
    if (pcsize) vkCmdPushConstants(vk_cbuf, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (pcsize + 3) & ~3u, pc);
    vkCmdDispatch(vk_cbuf, gx, gy, gz);
    if (staged) {
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(vk_cbuf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
        for (int i = 0; i < nbuf; i++) if (written[i] && sizes[i]) { VkBufferCopy c = {0, 0, sizes[i]}; vkCmdCopyBuffer(vk_cbuf, dbuf[i]->buf, sbuf[i]->buf, 1, &c); }
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(vk_cbuf, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    } else {
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(vk_cbuf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    }
    vkEndCommandBuffer(vk_cbuf);
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, 1, &vk_cbuf, 0, NULL};
    vkResetFences(vk_dev, 1, &vk_fence);
    if (vkQueueSubmit(vk_queue, 1, &si, vk_fence) != VK_SUCCESS) { snprintf(vk_err, sizeof vk_err, "Vulkan: submit"); goto fail_set; }
    if (vkWaitForFences(vk_dev, 1, &vk_fence, 1, ~0ULL) != VK_SUCCESS) { snprintf(vk_err, sizeof vk_err, "Vulkan: the device was lost"); goto fail_set; }
    for (int i = 0; i < nbuf; i++)
        if (written[i]) memcpy(ptrs[i], staged ? sbuf[i]->map : dbuf[i]->map, sizes[i]);
    vkFreeDescriptorSets(vk_dev, p->dpool, 1, &set);
    for (int i = 0; i < nbuf; i++) { dbuf[i]->busy = 0; if (sbuf[i]) sbuf[i]->busy = 0; }
    return 0;
fail_set:
    vkFreeDescriptorSets(vk_dev, p->dpool, 1, &set);
fail:
    for (int i = 0; i < vk_npool; i++) vk_pool[i].busy = 0;
    return -1;
}
