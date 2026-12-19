#include <math.h>
#include <time.h>
/* Drawing with Vulkan: @vertex / @fragment stages written in Apsi (compiled by Apsi to SPIR-V) rendered offscreen
   into a float RGBA image (HDR: values above 1 are kept) and a depth image, on any vendor's card or on the processor
   with lavapipe. Included after apsi_vk.c (one context per process).

   Conventions (docs/SHADERS.md): clip-space y points up and depth runs 0..1 (Vulkan's range, see gfx.perspective);
   row 0 of the result is the top of the picture; counter-clockwise triangles face the camera; the vertex data is
   one float array, the attributes of each vertex one after another (location 0 first). */

typedef VkResult (VKAPI_PTR *PFN_vkCreateImage)(VkDevice, const VkImageCreateInfo *, const VkAllocationCallbacks *, VkImage *);
typedef void (VKAPI_PTR *PFN_vkDestroyImage)(VkDevice, VkImage, const VkAllocationCallbacks *);
typedef void (VKAPI_PTR *PFN_vkGetImageMemoryRequirements)(VkDevice, VkImage, VkMemoryRequirements *);
typedef VkResult (VKAPI_PTR *PFN_vkBindImageMemory)(VkDevice, VkImage, VkDeviceMemory, VkDeviceSize);
typedef VkResult (VKAPI_PTR *PFN_vkCreateImageView)(VkDevice, const VkImageViewCreateInfo *, const VkAllocationCallbacks *, VkImageView *);
typedef void (VKAPI_PTR *PFN_vkDestroyImageView)(VkDevice, VkImageView, const VkAllocationCallbacks *);
typedef VkResult (VKAPI_PTR *PFN_vkCreateSampler)(VkDevice, const VkSamplerCreateInfo *, const VkAllocationCallbacks *, VkSampler *);
typedef VkResult (VKAPI_PTR *PFN_vkCreateRenderPass)(VkDevice, const VkRenderPassCreateInfo *, const VkAllocationCallbacks *, VkRenderPass *);
typedef VkResult (VKAPI_PTR *PFN_vkCreateFramebuffer)(VkDevice, const VkFramebufferCreateInfo *, const VkAllocationCallbacks *, VkFramebuffer *);
typedef void (VKAPI_PTR *PFN_vkDestroyFramebuffer)(VkDevice, VkFramebuffer, const VkAllocationCallbacks *);
typedef VkResult (VKAPI_PTR *PFN_vkCreateGraphicsPipelines)(VkDevice, VkPipelineCache, uint32_t, const VkGraphicsPipelineCreateInfo *, const VkAllocationCallbacks *, VkPipeline *);
typedef void (VKAPI_PTR *PFN_vkCmdBeginRenderPass)(VkCommandBuffer, const VkRenderPassBeginInfo *, int32_t);
typedef void (VKAPI_PTR *PFN_vkCmdEndRenderPass)(VkCommandBuffer);
typedef void (VKAPI_PTR *PFN_vkCmdBindVertexBuffers)(VkCommandBuffer, uint32_t, uint32_t, const VkBuffer *, const VkDeviceSize *);
typedef void (VKAPI_PTR *PFN_vkCmdDraw)(VkCommandBuffer, uint32_t, uint32_t, uint32_t, uint32_t);
typedef void (VKAPI_PTR *PFN_vkCmdCopyImageToBuffer)(VkCommandBuffer, VkImage, int32_t, VkBuffer, uint32_t, const VkBufferImageCopy *);
typedef void (VKAPI_PTR *PFN_vkCmdCopyBufferToImage)(VkCommandBuffer, VkBuffer, VkImage, int32_t, uint32_t, const VkBufferImageCopy *);
typedef void (VKAPI_PTR *PFN_vkCmdSetViewport)(VkCommandBuffer, uint32_t, uint32_t, const VkViewport *);
typedef void (VKAPI_PTR *PFN_vkCmdSetScissor)(VkCommandBuffer, uint32_t, uint32_t, const VkRect2D *);
typedef void (VKAPI_PTR *PFN_vkGetPhysicalDeviceFormatProperties)(VkPhysicalDevice, int32_t, VkFormatProperties *);
VKF(vkCreateImage); VKF(vkDestroyImage); VKF(vkGetImageMemoryRequirements); VKF(vkBindImageMemory);
VKF(vkCreateImageView); VKF(vkDestroyImageView); VKF(vkCreateSampler); VKF(vkCreateRenderPass);
VKF(vkCreateFramebuffer); VKF(vkDestroyFramebuffer); VKF(vkCreateGraphicsPipelines); VKF(vkCmdBeginRenderPass);
VKF(vkCmdEndRenderPass); VKF(vkCmdBindVertexBuffers); VKF(vkCmdDraw); VKF(vkCmdCopyImageToBuffer);
VKF(vkCmdCopyBufferToImage); VKF(vkCmdSetViewport); VKF(vkCmdSetScissor); VKF(vkGetPhysicalDeviceFormatProperties);

static int gfx_state;                                  /* 0 not tried, 1 ready, -1 cannot draw */
static VkCommandPool gfx_pool;
static VkCommandBuffer gfx_cbuf, gfx_cbuf_main;    /* (gfx_cbuf: the one being recorded) */

/* frames in flight: a window's frame, and a draw kept on the card (keep=), is submitted without waiting for it; its
   buffers, descriptor set and uploaded textures stay alive until the slot comes round again */
#define GFX_FRAMES 4                                    /* (a frame may submit twice: a shadow map, then the picture) */
typedef struct { VkCommandBuffer cb; VkFence fence; int pending; void *bufs[72]; int nbufs; VkDescriptorSet set;
                 VkDescriptorPool pool; void *tex; int ntex; } GFrame;
static GFrame gfx_fr[GFX_FRAMES];
static int gfx_fr_next;
static VkFence gfx_fence;
static VkSampler gfx_sampler, gfx_sampler_near;
static VkSampler gfx_sampler_mip[2];   /* textures with mipmaps: [0] clamped, [1] repeating; trilinear, anisotropic */   /* (near: depth textures, whose formats need not filter) */
static int32_t gfx_depth_fmt = VK_FORMAT_D32_SFLOAT;

static int gfx_init(void) {
    if (gfx_state) return gfx_state > 0;
    if (!apsi_vk_init()) return 0;
    gfx_state = -1;
    if (vk_gfam < 0) { snprintf(vk_err, sizeof vk_err, "Vulkan: %.120s has no graphics queue (compute only)", vk_props.deviceName); return 0; }
    LOADI(vkCreateImage) LOADI(vkDestroyImage) LOADI(vkGetImageMemoryRequirements) LOADI(vkBindImageMemory)
    LOADI(vkCreateImageView) LOADI(vkDestroyImageView) LOADI(vkCreateSampler) LOADI(vkCreateRenderPass)
    LOADI(vkCreateFramebuffer) LOADI(vkDestroyFramebuffer) LOADI(vkCreateGraphicsPipelines)
    LOADI(vkCmdBeginRenderPass) LOADI(vkCmdEndRenderPass) LOADI(vkCmdBindVertexBuffers) LOADI(vkCmdDraw)
    LOADI(vkCmdCopyImageToBuffer) LOADI(vkCmdCopyBufferToImage) LOADI(vkCmdSetViewport) LOADI(vkCmdSetScissor)
    LOADI(vkGetPhysicalDeviceFormatProperties)
    VkCommandPoolCreateInfo pci = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL,
                                   VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, (uint32_t)vk_gfam};
    if (vkCreateCommandPool(vk_dev, &pci, NULL, &gfx_pool) != VK_SUCCESS) { snprintf(vk_err, sizeof vk_err, "Vulkan: command pool"); return 0; }
    VkCommandBufferAllocateInfo cai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, gfx_pool,
                                       VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    vkAllocateCommandBuffers(vk_dev, &cai, &gfx_cbuf_main);
    gfx_cbuf = gfx_cbuf_main;
    for (int k = 0; k < GFX_FRAMES; k++) {
        vkAllocateCommandBuffers(vk_dev, &cai, &gfx_fr[k].cb);
        VkFenceCreateInfo ffi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, NULL, 0};
        vkCreateFence(vk_dev, &ffi, NULL, &gfx_fr[k].fence);
    }
    VkFenceCreateInfo fci = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, NULL, 0};
    vkCreateFence(vk_dev, &fci, NULL, &gfx_fence);
    VkSamplerCreateInfo sci;
    memset(&sci, 0, sizeof sci);
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxAnisotropy = 1.0f;
    sci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    if (vkCreateSampler(vk_dev, &sci, NULL, &gfx_sampler) != VK_SUCCESS) { snprintf(vk_err, sizeof vk_err, "Vulkan: sampler"); return 0; }
    for (int rep = 0; rep < 2; rep++) {
        VkSamplerCreateInfo m = sci;
        m.mipmapMode = 1 /* LINEAR */; m.maxLod = 1000.0f;
        m.addressModeU = m.addressModeV = m.addressModeW = rep ? 0 /* REPEAT */ : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (vk_aniso >= 1.0f) { m.anisotropyEnable = 1; m.maxAnisotropy = vk_aniso; }
        if (vkCreateSampler(vk_dev, &m, NULL, &gfx_sampler_mip[rep]) != VK_SUCCESS) { snprintf(vk_err, sizeof vk_err, "Vulkan: sampler"); return 0; }
    }
    sci.magFilter = sci.minFilter = VK_FILTER_NEAREST;
    if (vkCreateSampler(vk_dev, &sci, NULL, &gfx_sampler_near) != VK_SUCCESS) { snprintf(vk_err, sizeof vk_err, "Vulkan: sampler"); return 0; }
    VkFormatProperties fp;
    vkGetPhysicalDeviceFormatProperties(vk_phys, VK_FORMAT_D32_SFLOAT, &fp);
    if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)) gfx_depth_fmt = VK_FORMAT_D16_UNORM;
    gfx_state = 1;
    return 1;
}

/* the vertex stage's inputs, by location: number of floats each (0 when not a float / vector of floats) */
static int spv_vertex_inputs(const uint32_t *w, size_t nwords, uint32_t *comps, int maxin) {
    if (nwords < 5 || w[0] != 0x07230203u) return -1;
    size_t bound = w[3];
    if (bound > 1u << 20) return -1;
    int32_t *loc = (int32_t *)malloc(bound * sizeof *loc);
    uint32_t *ptr_to = (uint32_t *)calloc(bound, sizeof *ptr_to), *ptr_sc = (uint32_t *)calloc(bound, sizeof *ptr_sc);
    uint32_t *ncomp = (uint32_t *)calloc(bound, sizeof *ncomp);
    unsigned char *isfloat = (unsigned char *)calloc(bound, 1);
    if (!loc || !ptr_to || !ptr_sc || !ncomp || !isfloat) { free(loc); free(ptr_to); free(ptr_sc); free(ncomp); free(isfloat); return -1; }
    for (size_t i = 0; i < bound; i++) loc[i] = -1;
    int n = 0;
    for (int pass = 0; pass < 2; pass++)
        for (size_t i = 5; i < nwords;) {
            uint32_t op = w[i] & 0xFFFF, wc = w[i] >> 16;
            if (!wc || i + wc > nwords) break;
            if (pass == 0) {
                if (op == 71 && wc >= 4 && w[i + 2] == 30 && w[i + 1] < bound) loc[w[i + 1]] = (int32_t)w[i + 3];
                else if (op == 22 && w[i + 1] < bound) { isfloat[w[i + 1]] = 1; ncomp[w[i + 1]] = 1; }
                else if (op == 23 && w[i + 1] < bound && w[i + 2] < bound && isfloat[w[i + 2]]) { isfloat[w[i + 1]] = 1; ncomp[w[i + 1]] = w[i + 3]; }
                else if (op == 32 && w[i + 1] < bound) { ptr_sc[w[i + 1]] = w[i + 2]; ptr_to[w[i + 1]] = w[i + 3]; }
            } else if (op == 59 && wc >= 4 && w[i + 2] < bound && w[i + 3] == 1 && w[i + 1] < bound) {   /* Input */
                int32_t l = loc[w[i + 2]];
                if (l >= 0 && l < maxin) {
                    uint32_t t = ptr_to[w[i + 1]];
                    comps[l] = t < bound && isfloat[t] ? ncomp[t] : 0;
                    if (l + 1 > n) n = l + 1;
                }
            }
            i += wc;
        }
    free(loc); free(ptr_to); free(ptr_sc); free(ncomp); free(isfloat);
    return n;
}

/* draw flags (the `cull` argument) */
#define GFX_CULL 1          /* drop triangles facing away */
#define GFX_REVERSE_Z 2     /* depth 1 near .. 0 far, cleared to 0: far more precision far away */
#define GFX_BLEND 4         /* alpha blending (src * a + dst * (1 - a)) */
#define GFX_ADD 8           /* additive blending (lights) */
#define GFX_NO_DEPTH 16     /* no depth test or write (2D in drawing order) */
#define GFX_HALF (1 << 18)  /* the picture in 16-bit floats (a window's frame: half the memory and bandwidth of
                               32-bit, still HDR; nothing is read back from it) */
#define GFX_DDIRECT (1 << 19) /* a depth-only draw kept on the card: drawn straight into the texture that is then
                               sampled (no copy, no second image, no staging memory) */
#define GFX_MSAA 32         /* several samples a pixel, resolved into the picture: smooth edges (anti-aliasing);
                               the count in bits 8..12 (2, 4, 8 or 16; none: 4), at most what the card draws */

/* the samples a pixel a draw with these flags uses: the count asked for, lowered to one the card has for both
   color and depth (limits.framebufferColorSampleCounts / DepthSampleCounts, at bytes 376 and 380) */
static uint32_t gfx_samples(int cull) {
    if (!(cull & GFX_MSAA)) return 1;
    uint32_t want = (uint32_t)(cull >> 8) & 31u;
    if (!want) want = 4;
    const unsigned char *lim = (const unsigned char *)&vk_props.limits;
    uint32_t cc, dc;
    memcpy(&cc, lim + 376, 4); memcpy(&dc, lim + 380, 4);
    uint32_t ok = cc & dc;
    if (!ok) ok = 1 | 4;                              /* (4 is required of every Vulkan device) */
    uint32_t asked = want;
    while (want > 1 && !(ok & want)) want >>= 1;
    if (want <= 1)                                     /* none as low: the fewest the card has above one */
        for (want = 2; want <= 64 && !(ok & want); want <<= 1) {}
    (void)asked;
    return want <= 64 ? want : 1;
}
typedef struct { uint64_t hv, hf; size_t nv, nf; uint32_t vfloats; int nres; int kinds[32]; int cull, color;
                 VkShaderModule vm, fm; VkDescriptorSetLayout dsl; VkPipelineLayout pl; VkRenderPass rp;
                 VkPipeline pipe; VkDescriptorPool dpool; VkFramebuffer fb; uint64_t fb_gen; } GPipe;
static GPipe gfx_pipes[64];
static int gfx_npipes;

static GPipe *gfx_pipe(const uint32_t *vs, size_t vsn, const uint32_t *fs, size_t fsn, uint32_t vfloats,
                       const uint32_t *comps, int nin, int nres, const int *kinds, int cull) {
    uint64_t hv = vk_fnv(vs, vsn), hf = fs ? vk_fnv(fs, fsn) : 0;
    for (int i = 0; i < gfx_npipes; i++) {
        GPipe *g = &gfx_pipes[i];
        if (g->hv == hv && g->hf == hf && g->nv == vsn && g->nf == fsn && g->vfloats == vfloats && g->nres == nres &&
            g->cull == cull && !memcmp(g->kinds, kinds, sizeof(int) * (size_t)nres)) return g;
    }
    if (gfx_npipes == 64) { snprintf(vk_err, sizeof vk_err, "Vulkan: more than 64 graphics pipelines"); return NULL; }
    GPipe *g = &gfx_pipes[gfx_npipes];
    memset(g, 0, sizeof *g);
    g->hv = hv; g->hf = hf; g->nv = vsn; g->nf = fsn; g->vfloats = vfloats; g->nres = nres; g->cull = cull;
    g->color = fs != NULL;
    memcpy(g->kinds, kinds, sizeof(int) * (size_t)nres);
    VkShaderModuleCreateInfo smi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, vsn, vs};
    if (vkCreateShaderModule(vk_dev, &smi, NULL, &g->vm) != VK_SUCCESS) { snprintf(vk_err, sizeof vk_err, "Vulkan: vertex shader"); return NULL; }
    if (fs) {
        smi.codeSize = fsn; smi.pCode = fs;
        if (vkCreateShaderModule(vk_dev, &smi, NULL, &g->fm) != VK_SUCCESS) { snprintf(vk_err, sizeof vk_err, "Vulkan: fragment shader"); return NULL; }
    }
    VkDescriptorSetLayoutBinding bs[32];
    uint32_t nb = 0;
    for (int i = 0; i < nres; i++) {
        if (kinds[i] < 0) continue;                    /* a number another pair of stages uses */
        bs[nb].binding = (uint32_t)i;
        bs[nb].descriptorType = kinds[i] ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        bs[nb].descriptorCount = 1; bs[nb].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
        bs[nb].pImmutableSamplers = NULL;
        nb++;
    }
    VkDescriptorSetLayoutCreateInfo dli = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, nb, bs};
    vkCreateDescriptorSetLayout(vk_dev, &dli, NULL, &g->dsl);
    VkPipelineLayoutCreateInfo pli = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &g->dsl, 0, NULL};
    vkCreatePipelineLayout(vk_dev, &pli, NULL, &g->pl);
    /* the render pass: a float RGBA color target (when there is a fragment stage) and a depth target, both kept
       for reading back */
    VkAttachmentDescription at[3];
    memset(at, 0, sizeof at);
    uint32_t na = 0;
    uint32_t samples = g->color ? gfx_samples(cull) : 1u;
    int ms4 = samples > 1;
    VkAttachmentReference cref = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}, dref, rref = {2, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    if (g->color) {
        at[0].format = (cull & GFX_HALF) ? 97 /* R16G16B16A16_SFLOAT */ : VK_FORMAT_R32G32B32A32_SFLOAT; at[0].samples = samples;
        at[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        at[0].storeOp = ms4 ? 1 /* DONT_CARE: resolved */ : VK_ATTACHMENT_STORE_OP_STORE;
        at[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE; at[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        at[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        at[0].finalLayout = ms4 ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        na = 1;
    }
    at[na].format = gfx_depth_fmt; at[na].samples = samples;
    at[na].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; at[na].storeOp = ms4 ? 1 : VK_ATTACHMENT_STORE_OP_STORE;
    at[na].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE; at[na].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    at[na].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    at[na].finalLayout = ms4 ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    if (cull & GFX_DDIRECT) at[na].finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;   /* sampled next */
    dref.attachment = na; dref.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    na++;
    if (ms4) {                                         /* the picture: the samples averaged at the end of the pass */
        at[2].format = at[0].format; at[2].samples = VK_SAMPLE_COUNT_1_BIT;
        at[2].loadOp = 2 /* DONT_CARE */; at[2].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        at[2].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE; at[2].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        at[2].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; at[2].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        na = 3;
    }
    VkSubpassDescription sub;
    memset(&sub, 0, sizeof sub);
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = g->color ? 1 : 0; sub.pColorAttachments = g->color ? &cref : NULL;
    sub.pResolveAttachments = ms4 ? &rref : NULL;
    sub.pDepthStencilAttachment = &dref;
    VkSubpassDependency dep = {0, ~0u, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                               VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                               VK_ACCESS_TRANSFER_READ_BIT, 0};
    VkSubpassDependency deps[2] = {dep, {~0u, 0, VK_PIPELINE_STAGE_TRANSFER_BIT,      /* the previous frame's copies */
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT, 0,
        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, 0}};
    if (cull & GFX_DDIRECT) {                          /* written depth -> read by later fragment stages; and the
                                                         frame before may still read it when this one clears it */
        deps[0].dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT; deps[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        deps[1].srcStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    }
    VkRenderPassCreateInfo rpi = {VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, NULL, 0, na, at, 1, &sub, 2, deps};
    if (vkCreateRenderPass(vk_dev, &rpi, NULL, &g->rp) != VK_SUCCESS) { snprintf(vk_err, sizeof vk_err, "Vulkan: render pass"); return NULL; }
    VkPipelineShaderStageCreateInfo st[2];
    memset(st, 0, sizeof st);
    st[0].sType = st[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st[0].stage = VK_SHADER_STAGE_VERTEX_BIT; st[0].module = g->vm; st[0].pName = "main";
    st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT; st[1].module = g->fm; st[1].pName = "main";
    VkVertexInputBindingDescription vb = {0, vfloats * 4u, VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription va[16];
    uint32_t off = 0;
    static const int32_t fmts[5] = {0, VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32G32_SFLOAT, VK_FORMAT_R32G32B32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT};
    for (int i = 0; i < nin; i++) {
        va[i].location = (uint32_t)i; va[i].binding = 0; va[i].format = fmts[comps[i]]; va[i].offset = off * 4u;
        off += comps[i];
    }
    VkPipelineVertexInputStateCreateInfo vis = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, NULL, 0,
                                                nin ? 1u : 0u, nin ? &vb : NULL, (uint32_t)nin, va};
    VkPipelineInputAssemblyStateCreateInfo ias = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, NULL, 0,
                                                  VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, 0};
    VkPipelineViewportStateCreateInfo vps = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, NULL, 0, 1, NULL, 1, NULL};
    VkPipelineRasterizationStateCreateInfo rs;
    memset(&rs, 0, sizeof rs);
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = (cull & GFX_CULL) ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE; rs.lineWidth = 1.0f;
    if (cull & GFX_DDIRECT) rs.frontFace = 1 /* CLOCKWISE */;   /* (drawn with y not flipped: the winding turns) */
    VkPipelineMultisampleStateCreateInfo ms;
    memset(&ms, 0, sizeof ms);
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO; ms.rasterizationSamples = samples;
    VkPipelineDepthStencilStateCreateInfo ds;
    memset(&ds, 0, sizeof ds);
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = !(cull & GFX_NO_DEPTH); ds.depthWriteEnable = !(cull & GFX_NO_DEPTH);
    ds.depthCompareOp = (cull & GFX_REVERSE_Z) ? 6 /* GREATER_OR_EQUAL */ : VK_COMPARE_OP_LESS_OR_EQUAL;
    ds.maxDepthBounds = 1.0f;
    VkPipelineColorBlendAttachmentState cba;
    memset(&cba, 0, sizeof cba);
    cba.colorWriteMask = VK_COLOR_COMPONENT_RGBA;
    if (cull & (GFX_BLEND | GFX_ADD)) {                /* 2D: sprites over the picture, or lights added up */
        cba.blendEnable = 1;
        cba.srcColorBlendFactor = (cull & GFX_ADD) ? 1 /* ONE */ : 6 /* SRC_ALPHA */;
        cba.dstColorBlendFactor = (cull & GFX_ADD) ? 1 : 7 /* ONE_MINUS_SRC_ALPHA */;
        cba.srcAlphaBlendFactor = 1; cba.dstAlphaBlendFactor = (cull & GFX_ADD) ? 1 : 7;
        cba.colorBlendOp = cba.alphaBlendOp = 0;       /* ADD */
    }
    VkPipelineColorBlendStateCreateInfo cbs;
    memset(&cbs, 0, sizeof cbs);
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = g->color ? 1 : 0; cbs.pAttachments = &cba;
    static const int32_t dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dys = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, NULL, 0, 2, dyn};
    VkGraphicsPipelineCreateInfo gpi;
    memset(&gpi, 0, sizeof gpi);
    gpi.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpi.stageCount = g->color ? 2 : 1; gpi.pStages = st;
    gpi.pVertexInputState = &vis; gpi.pInputAssemblyState = &ias; gpi.pViewportState = &vps;
    gpi.pRasterizationState = &rs; gpi.pMultisampleState = &ms; gpi.pDepthStencilState = &ds;
    gpi.pColorBlendState = &cbs; gpi.pDynamicState = &dys;
    gpi.layout = g->pl; gpi.renderPass = g->rp; gpi.basePipelineIndex = -1;
    if (vkCreateGraphicsPipelines(vk_dev, 0, 1, &gpi, NULL, &g->pipe) != VK_SUCCESS) {
        snprintf(vk_err, sizeof vk_err, "Vulkan: the shaders did not compile into a pipeline on %.120s", vk_props.deviceName); return NULL;
    }
    VkDescriptorPoolSize ps[2] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 32}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 32}};
    VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL,
                                      VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT, 4, 2, ps};
    vkCreateDescriptorPool(vk_dev, &dpi, NULL, &g->dpool);
    gfx_npipes++;
    return g;
}

typedef struct { VkImage img; VkDeviceMemory mem; VkImageView view; } GImg;

static int gimg_new_ms(uint32_t w, uint32_t h, int32_t fmt, VkFlags usage, VkFlags aspect, uint32_t samples, GImg *o);
static int gimg_new(uint32_t w, uint32_t h, int32_t fmt, VkFlags usage, VkFlags aspect, GImg *o) {
    return gimg_new_ms(w, h, fmt, usage, aspect, VK_SAMPLE_COUNT_1_BIT, o);
}
static uint32_t gimg_levels = 1;                    /* mip levels of the next image made (then back to 1) */
static int gimg_new_ms(uint32_t w, uint32_t h, int32_t fmt, VkFlags usage, VkFlags aspect, uint32_t samples, GImg *o) {
    uint32_t levels = gimg_levels; gimg_levels = 1;
    memset(o, 0, sizeof *o);
    VkImageCreateInfo ici;
    memset(&ici, 0, sizeof ici);
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO; ici.imageType = VK_IMAGE_TYPE_2D; ici.format = fmt;
    ici.extent.width = w; ici.extent.height = h; ici.extent.depth = 1; ici.mipLevels = levels; ici.arrayLayers = 1;
    ici.samples = samples; ici.tiling = VK_IMAGE_TILING_OPTIMAL; ici.usage = usage;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE; ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(vk_dev, &ici, NULL, &o->img) != VK_SUCCESS) { snprintf(vk_err, sizeof vk_err, "Vulkan: a %ux%u image", w, h); return 0; }
    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(vk_dev, o->img, &mr);
    int t = vk_find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    if (t < 0) t = vk_find_mem(mr.memoryTypeBits, 0, 0);
    VkMemoryAllocateInfo mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, mr.size, (uint32_t)t};
    if (t < 0 || vkAllocateMemory(vk_dev, &mai, NULL, &o->mem) != VK_SUCCESS) {
        vkDestroyImage(vk_dev, o->img, NULL); o->img = 0;
        snprintf(vk_err, sizeof vk_err, "Vulkan: out of GPU memory for a %ux%u image", w, h); return 0;
    }
    vkBindImageMemory(vk_dev, o->img, o->mem, 0);
    VkImageViewCreateInfo vci;
    memset(&vci, 0, sizeof vci);
    vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO; vci.image = o->img; vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = fmt; vci.subresourceRange.aspectMask = aspect; vci.subresourceRange.levelCount = levels;
    vci.subresourceRange.layerCount = 1;
    if (vkCreateImageView(vk_dev, &vci, NULL, &o->view) != VK_SUCCESS) { snprintf(vk_err, sizeof vk_err, "Vulkan: image view"); return 0; }
    return 1;
}

static void gimg_free(GImg *o) {
    if (o->view) vkDestroyImageView(vk_dev, o->view, NULL);
    if (o->img) vkDestroyImage(vk_dev, o->img, NULL);
    if (o->mem) vkFreeMemory(vk_dev, o->mem, NULL);
    memset(o, 0, sizeof *o);
}

static void gfx_layout(VkImage img, VkFlags aspect, int32_t from, int32_t to, VkFlags src_access, VkFlags dst_access,
                       VkFlags src_stage, VkFlags dst_stage) {
    VkImageMemoryBarrier b;
    memset(&b, 0, sizeof b);
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER; b.srcAccessMask = src_access; b.dstAccessMask = dst_access;
    b.oldLayout = from; b.newLayout = to; b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img; b.subresourceRange.aspectMask = aspect; b.subresourceRange.levelCount = 1; b.subresourceRange.layerCount = 1;
    vkCmdPipelineBarrier(gfx_cbuf, src_stage, dst_stage, 0, 0, NULL, 0, NULL, 1, &b);
}

/* APSI_GFX_PROFILE=1: where a frame's time goes, averaged each second, to stderr and apsi_gfx_profile.txt:
   the program between presents, the drawing calls (packing, recording, submitting), waiting for the card,
   acquiring the window's image, presenting, and how often the swap chain was rebuilt */
static int64_t gfx_ns(void) {
#ifdef _WIN32
    static LARGE_INTEGER f; LARGE_INTEGER c; if (!f.QuadPart) QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c);
    return (int64_t)((double)c.QuadPart * 1e9 / (double)f.QuadPart);
#else
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
#endif
}
static int gfx_prof_on = -1;
static int64_t gfx_prof_wait, gfx_prof_acq, gfx_prof_pres, gfx_prof_draw, gfx_prof_prog, gfx_prof_t0, gfx_prof_last;
static int gfx_prof_frames, gfx_prof_rebuilds, gfx_prof_draws;
static int gfx_prof(void) {
    if (gfx_prof_on < 0) { const char *e = getenv("APSI_GFX_PROFILE"); gfx_prof_on = e && e[0] && e[0] != '0'; }
    return gfx_prof_on;
}
static void gfx_prof_frame(void) {                    /* (after each present) */
    int64_t now = gfx_ns();
    gfx_prof_frames++;
    if (!gfx_prof_t0) gfx_prof_t0 = now;
    if (now - gfx_prof_t0 < 1000000000LL) return;
    double n = gfx_prof_frames, ms = 1e-6;
    char line[400];
    snprintf(line, sizeof line, "gfx: %d frames/s  frame %.2f ms = program %.2f + draw calls %.2f (%d a frame) + wait for card %.2f + acquire %.2f + present %.2f ms;  swap chain rebuilt %d\n",
             gfx_prof_frames, (double)(now - gfx_prof_t0) * ms / n, (double)gfx_prof_prog * ms / n, (double)gfx_prof_draw * ms / n,
             (int)(gfx_prof_draws / n + 0.5), (double)gfx_prof_wait * ms / n, (double)gfx_prof_acq * ms / n, (double)gfx_prof_pres * ms / n, gfx_prof_rebuilds);
    fputs(line, stderr);
    FILE *f = fopen("apsi_gfx_profile.txt", "a");
    if (f) { fputs(line, f); fclose(f); }
    gfx_prof_t0 = now; gfx_prof_frames = 0; gfx_prof_wait = gfx_prof_acq = gfx_prof_pres = gfx_prof_draw = gfx_prof_prog = 0;
    gfx_prof_rebuilds = gfx_prof_draws = 0;
}

static void gfx_frame_retire(GFrame *f) {
    if (!f->pending) return;
    int64_t tw = gfx_prof() ? gfx_ns() : 0;
    vkWaitForFences(vk_dev, 1, &f->fence, 1, ~0ULL);
    if (tw) gfx_prof_wait += gfx_ns() - tw;
    for (int i = 0; i < f->nbufs; i++) ((VBuf *)f->bufs[i])->busy = 0;
    if (f->set) vkFreeDescriptorSets(vk_dev, f->pool, 1, &f->set);
    GImg *t = (GImg *)f->tex;
    for (int i = 0; i < f->ntex; i++) gimg_free(&t[i]);
    free(f->tex);
    memset(f->bufs, 0, sizeof f->bufs);
    f->nbufs = 0; f->set = 0; f->tex = NULL; f->ntex = 0; f->pending = 0;
}

static void gfx_drain(void) { for (int k = 0; k < GFX_FRAMES; k++) gfx_frame_retire(&gfx_fr[k]); }

/* ---- the render targets (float color, depth; the many-sample ones for anti-aliasing), kept per size: a frame that
   draws a shadow map (2048 x 2048) and then the picture (the window's size) switches between kept sets, nothing is
   made again, nothing waits (before: a new size freed and remade the targets, after waiting for every frame) */
typedef struct { GImg color, depth, msc, msd; uint32_t w, h, ms; int32_t fmt; uint64_t gen, last; } GTargets;
#define GFX_TSETS 4
static GTargets gfx_ts[GFX_TSETS];
static int gfx_ts_cur = -1;
static uint64_t gfx_ts_clock, gfx_gen_next = 1;
static GImg gfx_rt_color, gfx_rt_depth, gfx_rt_mscolor, gfx_rt_msdepth;
static uint32_t gfx_rt_ms_samples;
static uint32_t gfx_rt_w, gfx_rt_h;
static int32_t gfx_rt_fmt = VK_FORMAT_R32G32B32A32_SFLOAT;
static uint64_t gfx_rt_gen;

static void gfx_ts_save(void) {
    if (gfx_ts_cur < 0) return;
    GTargets *t = &gfx_ts[gfx_ts_cur];
    t->color = gfx_rt_color; t->depth = gfx_rt_depth; t->msc = gfx_rt_mscolor; t->msd = gfx_rt_msdepth;
    t->ms = gfx_rt_ms_samples; t->w = gfx_rt_w; t->h = gfx_rt_h; t->gen = gfx_rt_gen; t->fmt = gfx_rt_fmt;
}

static void gfx_ts_load(int k) {
    GTargets *t = &gfx_ts[k];
    gfx_ts_cur = k;
    gfx_rt_color = t->color; gfx_rt_depth = t->depth; gfx_rt_mscolor = t->msc; gfx_rt_msdepth = t->msd;
    gfx_rt_ms_samples = t->ms; gfx_rt_w = t->w; gfx_rt_h = t->h; gfx_rt_gen = t->gen; gfx_rt_fmt = t->fmt;
    t->last = ++gfx_ts_clock;
}

/* the many-sample color and depth targets (anti-aliasing) of the current size: made the first time a draw asks */
static int gfx_ms_targets(uint32_t samples) {
    if (gfx_rt_mscolor.img && gfx_rt_ms_samples == samples) return 1;
    if (gfx_rt_mscolor.img) {                          /* another count: the frames in flight finish first */
        gfx_drain();
        gimg_free(&gfx_rt_mscolor); gimg_free(&gfx_rt_msdepth);
    }
    gfx_rt_gen = gfx_gen_next++;                      /* (the framebuffers made with the old ones go) */
    gfx_rt_ms_samples = samples;
    if (!gimg_new_ms(gfx_rt_w, gfx_rt_h, gfx_rt_fmt,
                     VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | 0x80 /* TRANSIENT */, VK_IMAGE_ASPECT_COLOR_BIT, samples,
                     &gfx_rt_mscolor) ||
        !gimg_new_ms(gfx_rt_w, gfx_rt_h, gfx_depth_fmt, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | 0x80,
                     VK_IMAGE_ASPECT_DEPTH_BIT, samples, &gfx_rt_msdepth)) {
        gimg_free(&gfx_rt_mscolor); gimg_free(&gfx_rt_msdepth);
        gfx_rt_ms_samples = 0;
        gfx_ts_save();
        snprintf(vk_err, sizeof vk_err, "Vulkan: %u-sample targets (anti-aliasing) on %.120s", samples, vk_props.deviceName);
        return 0;
    }
    gfx_ts_save();
    return 1;
}

static int gfx_targets(uint32_t w, uint32_t h, int32_t fmt) {
    /* fmt 0: depth only (a shadow map read back): no color image at all */
    if (gfx_ts_cur >= 0 && gfx_rt_depth.img && gfx_rt_w == w && gfx_rt_h == h && gfx_rt_fmt == fmt) { gfx_ts[gfx_ts_cur].last = ++gfx_ts_clock; return 1; }
    gfx_ts_save();
    for (int k = 0; k < GFX_TSETS; k++)
        if (gfx_ts[k].depth.img && gfx_ts[k].w == w && gfx_ts[k].h == h && gfx_ts[k].fmt == fmt) { gfx_ts_load(k); return 1; }
    int k = 0;                                        /* a free set, else the one used longest ago */
    for (int i = 0; i < GFX_TSETS; i++) {
        if (!gfx_ts[i].depth.img) { k = i; break; }
        if (gfx_ts[i].last < gfx_ts[k].last) k = i;
    }
    GTargets *t = &gfx_ts[k];
    if (t->depth.img) {                               /* (frames in flight may still draw into it) */
        gfx_drain();
        gimg_free(&t->color); gimg_free(&t->depth); gimg_free(&t->msc); gimg_free(&t->msd);
    }
    memset(t, 0, sizeof *t);
    t->fmt = fmt;
    gfx_ts_load(k);
    if ((fmt && !gimg_new(w, h, fmt, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                          VK_IMAGE_ASPECT_COLOR_BIT, &gfx_rt_color)) ||
        !gimg_new(w, h, gfx_depth_fmt, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                  VK_IMAGE_ASPECT_DEPTH_BIT, &gfx_rt_depth)) {
        gimg_free(&gfx_rt_color); gimg_free(&gfx_rt_depth);
        gfx_rt_w = gfx_rt_h = 0;
        gfx_ts_save();
        return 0;
    }
    gfx_rt_w = w; gfx_rt_h = h; gfx_rt_gen = gfx_gen_next++;
    gfx_ts_save();
    return 1;
}

/* ---- textures kept on the card (handles): uploaded once, or a draw's color / depth kept without a trip to the
   processor. Rows are stored bottom-up so that v points up (v = 0 is the bottom row), as clip-space y does. */
typedef struct { GImg im; uint32_t w, h; int fmt; int used; VkFramebuffer fb; VkRenderPass fb_rp; int levels, repeat; } GTex;
/* (fb: a depth texture drawn into directly, its framebuffer for the render pass fb_rp) */
static GTex gfx_tex[256];

static int gtex_slot(void) {
    for (int i = 1; i < 256; i++) if (!gfx_tex[i].used) return i;
    snprintf(vk_err, sizeof vk_err, "Vulkan: more than 255 textures kept on the card (free some)");
    return -1;
}

/* buffer (row 0 = top, w x h texels of bpp bytes) -> image rows bottom-up; the image goes from `from` to
   SHADER_READ_ONLY. cb: the command buffer being recorded. */
static int gtex_fill(VkCommandBuffer cb, VkBuffer src, VkImage img, uint32_t w, uint32_t h, uint32_t bpp, int32_t from) {
    (void)cb;
    VkBufferImageCopy *rg = (VkBufferImageCopy *)calloc(h, sizeof *rg);
    if (!rg) { snprintf(vk_err, sizeof vk_err, "out of memory"); return 0; }
    for (uint32_t r = 0; r < h; r++) {
        rg[r].bufferOffset = (VkDeviceSize)r * w * bpp;
        rg[r].imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT; rg[r].imageSubresource.layerCount = 1;
        rg[r].imageOffset.y = (int32_t)(h - 1 - r);
        rg[r].imageExtent.width = w; rg[r].imageExtent.height = 1; rg[r].imageExtent.depth = 1;
    }
    gfx_layout(img, VK_IMAGE_ASPECT_COLOR_BIT, from, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
               0, VK_ACCESS_TRANSFER_WRITE_BIT, 0x00010000 /* ALL_COMMANDS: a frame before may still sample it */,
               VK_PIPELINE_STAGE_TRANSFER_BIT);
    vkCmdCopyBufferToImage(gfx_cbuf, src, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, h, rg);
    free(rg);
    gfx_layout(img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
               VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
               VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    return 1;
}

static int gfx_submit_wait(const char *what) {
    vkEndCommandBuffer(gfx_cbuf);
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, 1, &gfx_cbuf, 0, NULL};
    vkResetFences(vk_dev, 1, &gfx_fence);
    if (vkQueueSubmit(vk_gqueue, 1, &si, gfx_fence) != VK_SUCCESS) { snprintf(vk_err, sizeof vk_err, "Vulkan: submit (%s)", what); return 0; }
    if (vkWaitForFences(vk_dev, 1, &gfx_fence, 1, ~0ULL) != VK_SUCCESS) { snprintf(vk_err, sizeof vk_err, "Vulkan: the device was lost (%s)", what); return 0; }
    return 1;
}

static void gfx_begin(void) {
    vkResetCommandBuffer(gfx_cbuf, 0);
    VkCommandBufferBeginInfo cbi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, NULL};
    vkBeginCommandBuffer(gfx_cbuf, &cbi);
}

/* a texture on the card from float texels (channels 1 or 4 per texel, row 0 the top): its handle (> 0), or -1 */
int apsi_vk_texture(const float *texels, uint32_t w, uint32_t h, int channels) {
    if (!gfx_init()) return -1;
    if (!w || !h || w > 16384 || h > 16384 || (channels != 1 && channels != 4)) {
        snprintf(vk_err, sizeof vk_err, "texture: %ux%u with %d channels (1..16384 a side, 1 or 4 channels)", w, h, channels); return -1;
    }
    int k = gtex_slot();
    if (k < 0) return -1;
    GTex *t = &gfx_tex[k];
    int32_t fmt = channels == 1 ? VK_FORMAT_R32_SFLOAT : VK_FORMAT_R32G32B32A32_SFLOAT;
    if (!gimg_new(w, h, fmt, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT, &t->im)) { gimg_free(&t->im); return -1; }
    size_t bytes = (size_t)w * h * 4 * (size_t)channels;
    VBuf *sb;
    if (!vbuf_get(bytes, 2, &sb)) { gimg_free(&t->im); return -1; }
    memcpy(sb->map, texels, bytes);
    gfx_begin();
    gtex_fill(gfx_cbuf, sb->buf, t->im.img, w, h, 4u * (uint32_t)channels, VK_IMAGE_LAYOUT_UNDEFINED);
    int ok = gfx_submit_wait("texture upload");
    sb->busy = 0;
    if (!ok) { gimg_free(&t->im); return -1; }
    t->w = w; t->h = h; t->fmt = fmt; t->used = 1;
    return k;
}

/* a texture with its whole mipmap chain (made here: each level the 2 x 2 average of the one above), stored as 8 bits a channel (fmt8, values 0..1) or 32-bit floats; repeat: u and v wrap round. Sampled
   trilinearly, and anisotropically when the card can. Its handle (> 0), or -1 */
int apsi_vk_texture_mips(const float *rgba, uint32_t w, uint32_t h, int fmt8, int repeat) {
    if (!gfx_init()) return -1;
    if (!w || !h || w > 16384 || h > 16384) { snprintf(vk_err, sizeof vk_err, "texture: %ux%u (1..16384 a side)", w, h); return -1; }
    uint32_t levels = 1;
    for (uint32_t m = w > h ? w : h; m > 1; m >>= 1) levels++;
    int k = gtex_slot();
    if (k < 0) return -1;
    GTex *t = &gfx_tex[k];
    int32_t fmt = fmt8 ? 37 /* VK_FORMAT_R8G8B8A8_UNORM */ : VK_FORMAT_R32G32B32A32_SFLOAT;
    uint32_t bpp = fmt8 ? 4 : 16;
    gimg_levels = levels;
    if (!gimg_new(w, h, fmt, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT, &t->im)) { gimg_free(&t->im); return -1; }
    size_t total = 0;
    { uint32_t lw = w, lh = h; for (uint32_t l = 0; l < levels; l++) { total += (size_t)lw * lh * bpp; lw = lw > 1 ? lw / 2 : 1; lh = lh > 1 ? lh / 2 : 1; } }
    VBuf *sb;
    if (!vbuf_get(total, 2, &sb)) { gimg_free(&t->im); return -1; }
    float *cur = (float *)malloc((size_t)w * h * 16), *nxt = (float *)malloc((size_t)(w / 2 + 1) * (h / 2 + 1) * 16);
    VkBufferImageCopy *rg = (VkBufferImageCopy *)calloc((size_t)h * 2 + 8, sizeof *rg);
    if (!cur || !nxt || !rg) { free(cur); free(nxt); free(rg); sb->busy = 0; gimg_free(&t->im); snprintf(vk_err, sizeof vk_err, "out of memory"); return -1; }
    memcpy(cur, rgba, (size_t)w * h * 16);
    gfx_begin();
    VkImageMemoryBarrier b;
    memset(&b, 0, sizeof b);
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER; b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; b.image = t->im.img;
    b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT; b.subresourceRange.levelCount = levels; b.subresourceRange.layerCount = 1;
    vkCmdPipelineBarrier(gfx_cbuf, 0x00010000, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &b);
    size_t off = 0;
    uint32_t lw = w, lh = h;
    for (uint32_t l = 0; l < levels; l++) {
        uint8_t *dst = (uint8_t *)sb->map + off;
        if (fmt8) {
            for (size_t i = 0; i < (size_t)lw * lh * 4; i++) {
                float v = cur[i] < 0.0f ? 0.0f : cur[i] > 1.0f ? 1.0f : cur[i];
                dst[i] = (uint8_t)(v * 255.0f + 0.5f);
            }
        } else memcpy(dst, cur, (size_t)lw * lh * 16);
        for (uint32_t r = 0; r < lh; r++) {               /* rows bottom-up, as every texture here */
            VkBufferImageCopy *c = &rg[r];
            memset(c, 0, sizeof *c);
            c->bufferOffset = off + (VkDeviceSize)r * lw * bpp;
            c->imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT; c->imageSubresource.mipLevel = l;
            c->imageSubresource.layerCount = 1;
            c->imageOffset.y = (int32_t)(lh - 1 - r);
            c->imageExtent.width = lw; c->imageExtent.height = 1; c->imageExtent.depth = 1;
        }
        vkCmdCopyBufferToImage(gfx_cbuf, sb->buf, t->im.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, lh, rg);
        off += (size_t)lw * lh * bpp;
        if (l + 1 == levels) break;
        uint32_t nw = lw > 1 ? lw / 2 : 1, nh = lh > 1 ? lh / 2 : 1;
        for (uint32_t y = 0; y < nh; y++)
            for (uint32_t x = 0; x < nw; x++)
                for (int c = 0; c < 4; c++) {
                    uint32_t x0 = x * 2 < lw ? x * 2 : lw - 1, x1 = x * 2 + 1 < lw ? x * 2 + 1 : lw - 1;
                    uint32_t y0 = y * 2 < lh ? y * 2 : lh - 1, y1 = y * 2 + 1 < lh ? y * 2 + 1 : lh - 1;
                    nxt[((size_t)y * nw + x) * 4 + c] = 0.25f * (cur[((size_t)y0 * lw + x0) * 4 + c] + cur[((size_t)y0 * lw + x1) * 4 + c] +
                                                                 cur[((size_t)y1 * lw + x0) * 4 + c] + cur[((size_t)y1 * lw + x1) * 4 + c]);
                }
        float *sw = cur; cur = nxt; nxt = sw;
        lw = nw; lh = nh;
    }
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    vkCmdPipelineBarrier(gfx_cbuf, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, NULL, 0, NULL, 1, &b);
    int ok = gfx_submit_wait("texture upload");
    sb->busy = 0;
    free(cur); free(nxt); free(rg);
    if (!ok) { gimg_free(&t->im); return -1; }
    t->w = w; t->h = h; t->fmt = fmt; t->used = 1; t->levels = (int)levels; t->repeat = repeat != 0;
    return k;
}

/* ---- meshes kept on the card: uploaded once (to the card's own memory), drawn every frame without being sent again.
   A draw takes its uploaded vertices (if any) and then every mesh named by apsi_vk_meshes, with the same stages and
   resources: the world that does not move costs nothing to send. */
typedef struct { VkBuffer buf; VkDeviceMemory mem; uint32_t nverts, vfloats; int used, dead; uint64_t dead_at; } GMesh;
static GMesh gfx_mesh[1024];
static uint64_t gfx_serial;                           /* frames presented */
static int gfx_draw_mesh_ids[256], gfx_draw_nmesh;

int apsi_vk_mesh(const float *v, uint32_t nverts, uint32_t vfloats) {
    if (!gfx_init()) return -1;
    if (!nverts || !vfloats || nverts % 3) { snprintf(vk_err, sizeof vk_err, "mesh: %u vertices are not whole triangles", nverts); return -1; }
    int k = 0;
    for (int i = 1; i < 1024; i++) if (!gfx_mesh[i].used) { k = i; break; }
    if (!k) { snprintf(vk_err, sizeof vk_err, "mesh: more than 1023 meshes on the card (free some)"); return -1; }
    GMesh *m = &gfx_mesh[k];
    VkDeviceSize bytes = (VkDeviceSize)nverts * vfloats * 4;
    VkBufferCreateInfo bci = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, bytes,
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, NULL};
    if (vkCreateBuffer(vk_dev, &bci, NULL, &m->buf) != VK_SUCCESS) { snprintf(vk_err, sizeof vk_err, "mesh: buffer"); return -1; }
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(vk_dev, m->buf, &mr);
    int t = vk_find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    if (t < 0) t = vk_find_mem(mr.memoryTypeBits, 0, 0);
    VkMemoryAllocateInfo mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, mr.size, (uint32_t)t};
    if (t < 0 || vkAllocateMemory(vk_dev, &mai, NULL, &m->mem) != VK_SUCCESS) {
        vkDestroyBuffer(vk_dev, m->buf, NULL); snprintf(vk_err, sizeof vk_err, "mesh: out of GPU memory"); return -1;
    }
    vkBindBufferMemory(vk_dev, m->buf, m->mem, 0);
    VBuf *sb;
    if (!vbuf_get(bytes, 2, &sb)) { vkDestroyBuffer(vk_dev, m->buf, NULL); vkFreeMemory(vk_dev, m->mem, NULL); return -1; }
    memcpy(sb->map, v, (size_t)bytes);
    gfx_drain();
    gfx_cbuf = gfx_cbuf_main;
    gfx_begin();
    VkBufferCopy c = {0, 0, bytes};
    vkCmdCopyBuffer(gfx_cbuf, sb->buf, m->buf, 1, &c);
    int ok = gfx_submit_wait("mesh");
    sb->busy = 0;
    if (!ok) { vkDestroyBuffer(vk_dev, m->buf, NULL); vkFreeMemory(vk_dev, m->mem, NULL); return -1; }
    m->nverts = nverts; m->vfloats = vfloats; m->used = 1;
    return k;
}

static void gfx_mesh_destroy(int k) {
    vkDestroyBuffer(vk_dev, gfx_mesh[k].buf, NULL); vkFreeMemory(vk_dev, gfx_mesh[k].mem, NULL);
    memset(&gfx_mesh[k], 0, sizeof gfx_mesh[k]);
}
/* freed while a window is presenting: kept until every frame that may still draw it has come round (no wait for
   the card, so a display rebuilt each time its text changes costs nothing); otherwise freed at once */
void apsi_vk_mesh_free(int k) {
    if (k > 0 && k < 1024 && gfx_mesh[k].used && !gfx_mesh[k].dead) {
        if (gfx_serial) { gfx_mesh[k].dead = 1; gfx_mesh[k].dead_at = gfx_serial; return; }
        gfx_drain();
        gfx_mesh_destroy(k);
    }
}
static void gfx_mesh_sweep(void) {
    for (int k = 1; k < 1024; k++)
        if (gfx_mesh[k].dead && gfx_serial >= gfx_mesh[k].dead_at + GFX_FRAMES + 1) gfx_mesh_destroy(k);
}

/* the meshes the next draw takes after its own vertices (cleared by the draw) */
void apsi_vk_meshes(const int *ids, int n) {
    gfx_draw_nmesh = n < 0 ? 0 : n > 256 ? 256 : n;
    for (int i = 0; i < gfx_draw_nmesh; i++) gfx_draw_mesh_ids[i] = ids[i];
}

void apsi_vk_texture_free(int k) {
    if (k > 0 && k < 256 && gfx_tex[k].used) {
        if (vk_gqueue) { vkWaitForFences(vk_dev, 1, &gfx_fence, 1, ~0ULL); gfx_drain(); }   /* (frames in flight may
                                                                                                 still read it) */
        if (gfx_tex[k].fb) vkDestroyFramebuffer(vk_dev, gfx_tex[k].fb, NULL);
        gimg_free(&gfx_tex[k].im);
        memset(&gfx_tex[k], 0, sizeof gfx_tex[k]);
    }
}

int apsi_vk_texture_size(int k, uint32_t *w, uint32_t *h) {
    if (k <= 0 || k >= 256 || !gfx_tex[k].used) return -1;
    *w = gfx_tex[k].w; *h = gfx_tex[k].h;
    return 0;
}

#include "apsi_vkwin.c"

/* Draw nverts vertices (triangles) with a vertex stage and a fragment stage (fs NULL: depth only).
   verts: vfloats floats per vertex. Resources in binding order: kind 0 a uniform block (res_data, res_size bytes,
   std140), kind 1 a texture (res_data float RGBA, tex_w x tex_h). Results: color_out w*h*4 floats (may be NULL),
   depth_out w*h floats 0..1 (may be NULL); row 0 is the top. 0 on success, else -1 (apsi_vk_error says why). */
static int apsi_vk_draw_(const uint32_t *vs, size_t vsn, const uint32_t *fs, size_t fsn, const float *verts, uint32_t nverts,
                 uint32_t vfloats, int nres, const int *kinds, const void *const *res_data, const size_t *res_size,
                 const uint32_t *tex_w, const uint32_t *tex_h, uint32_t w, uint32_t h, const float *clear, int cull,
                 float *color_out, float *depth_out, int *color_keep, int *depth_keep);
static int gfx_draw_depth;
int apsi_vk_draw(const uint32_t *vs, size_t vsn, const uint32_t *fs, size_t fsn, const float *verts, uint32_t nverts,
                 uint32_t vfloats, int nres, const int *kinds, const void *const *res_data, const size_t *res_size,
                 const uint32_t *tex_w, const uint32_t *tex_h, uint32_t w, uint32_t h, const float *clear, int cull,
                 float *color_out, float *depth_out, int *color_keep, int *depth_keep) {
    if (!gfx_prof() || gfx_draw_depth)
        return apsi_vk_draw_(vs, vsn, fs, fsn, verts, nverts, vfloats, nres, kinds, res_data, res_size, tex_w, tex_h, w, h,
                             clear, cull, color_out, depth_out, color_keep, depth_keep);
    int64_t t = gfx_ns(), w0 = gfx_prof_wait + gfx_prof_pres + gfx_prof_acq;
    if (gfx_prof_last) gfx_prof_prog += t - gfx_prof_last;
    gfx_draw_depth = 1;
    int rc = apsi_vk_draw_(vs, vsn, fs, fsn, verts, nverts, vfloats, nres, kinds, res_data, res_size, tex_w, tex_h, w, h,
                           clear, cull, color_out, depth_out, color_keep, depth_keep);
    gfx_draw_depth = 0;
    int64_t e = gfx_ns();
    gfx_prof_draw += (e - t) - (gfx_prof_wait + gfx_prof_pres + gfx_prof_acq - w0);
    gfx_prof_draws++;
    gfx_prof_last = e;
    return rc;
}
static int apsi_vk_draw_(const uint32_t *vs, size_t vsn, const uint32_t *fs, size_t fsn, const float *verts, uint32_t nverts,
                 uint32_t vfloats, int nres, const int *kinds, const void *const *res_data, const size_t *res_size,
                 const uint32_t *tex_w, const uint32_t *tex_h, uint32_t w, uint32_t h, const float *clear, int cull,
                 float *color_out, float *depth_out, int *color_keep, int *depth_keep) {
    if (!gfx_init()) return -1;
    /* a kept depth texture is drawn into directly (no copy, no staging memory); APSI_GFX_DDIRECT=0: the copy */
    static int dd_on = -1;
    if (dd_on < 0) { const char *e = getenv("APSI_GFX_DDIRECT"); dd_on = !(e && e[0] == '0'); }
    if (dd_on && !fs && depth_keep && !depth_out) cull |= GFX_DDIRECT; else cull &= ~GFX_DDIRECT;
    if ((cull & GFX_HALF) && (color_out || color_keep || depth_out || depth_keep)) cull &= ~GFX_HALF;   /* (read back:
                                                                                                    32-bit floats) */
    int mesh_ids[256], nmesh = gfx_draw_nmesh;
    for (int i = 0; i < nmesh; i++) mesh_ids[i] = gfx_draw_mesh_ids[i];
    gfx_draw_nmesh = 0;                               /* (a mesh list is for one draw) */
    for (int i = 0; i < nmesh; i++) {
        int k = mesh_ids[i];
        if (k <= 0 || k >= 1024 || !gfx_mesh[k].used) { snprintf(vk_err, sizeof vk_err, "draw: mesh %d was freed", k); return -1; }
        if (gfx_mesh[k].vfloats != vfloats) {
            snprintf(vk_err, sizeof vk_err, "draw: a mesh has %u floats a vertex, the vertex stage takes %u", gfx_mesh[k].vfloats, vfloats);
            return -1;
        }
    }
    if ((cull & GFX_MSAA) && (!fs || (!color_out && !color_keep && !gfx_present_to)))
        cull &= ~GFX_MSAA;                             /* nothing anti-aliased to see: one sample is the same depth */
    if ((cull & GFX_MSAA) && (depth_out || depth_keep)) {
        /* the picture anti-aliased, then the depth of the same triangles at one sample a pixel (sample 0 of each
           pixel, as a resolve with SAMPLE_ZERO gives): no limit on what aa=4 hands back */
        apsi_vk_meshes(mesh_ids, nmesh);
        if (apsi_vk_draw(vs, vsn, fs, fsn, verts, nverts, vfloats, nres, kinds, res_data, res_size, tex_w, tex_h, w, h,
                         clear, cull, color_out, NULL, color_keep, NULL) != 0) return -1;
        void *present = gfx_present_to;
        gfx_present_to = 0;
        apsi_vk_meshes(mesh_ids, nmesh);              /* (the first draw used the list up) */
        int rc = apsi_vk_draw(vs, vsn, fs, fsn, verts, nverts, vfloats, nres, kinds, res_data, res_size, tex_w, tex_h,
                              w, h, clear, cull & ~GFX_MSAA, NULL, depth_out, NULL, depth_keep);
        gfx_present_to = present;
        return rc;
    }
    if (nres > 32) { snprintf(vk_err, sizeof vk_err, "Vulkan: more than 32 uniforms and textures"); return -1; }
    int pkinds[32];                                    /* (a texture handle is a texture to the pipeline) */
    for (int i = 0; i < nres; i++) {
        pkinds[i] = kinds[i] < 0 ? -1 : kinds[i] ? 1 : 0;
        if (kinds[i] == 2 && (res_size[i] <= 0 || res_size[i] >= 256 || !gfx_tex[res_size[i]].used)) {
            snprintf(vk_err, sizeof vk_err, "draw: resource %d is a texture that was freed", i); return -1;
        }
    }
    /* keep=: a handle given in *color_keep / *depth_keep (> 0) is drawn into again (same size: no new image, no
       waiting to free the old one); 0 makes a new texture */
    int reuse_c = color_keep ? *color_keep : 0, reuse_d = depth_keep ? *depth_keep : 0;
    if (color_keep) *color_keep = 0;
    if (depth_keep) *depth_keep = 0;
    /* a window's frame with nothing to read back goes without waiting (frames in flight); anything else waits for
       the frames before it and for itself */
    int async = !color_out && !depth_out && (gfx_present_to || color_keep || depth_keep);   /* nothing to read back */
    GFrame *fr = async ? &gfx_fr[gfx_fr_next] : NULL;
    if (fr) gfx_frame_retire(fr); else gfx_drain();
    gfx_cbuf = fr ? fr->cb : gfx_cbuf_main;
    if (!w || !h || w > 16384 || h > 16384) { snprintf(vk_err, sizeof vk_err, "draw: the size %ux%u is not 1..16384 on each side", w, h); return -1; }
    uint32_t comps[16] = {0};
    int nin = spv_vertex_inputs(vs, vsn / 4, comps, 16);
    if (nin < 0) { snprintf(vk_err, sizeof vk_err, "draw: the vertex stage is not SPIR-V"); return -1; }
    uint32_t need = 0;
    for (int i = 0; i < nin; i++) {
        if (comps[i] < 1 || comps[i] > 4) { snprintf(vk_err, sizeof vk_err, "draw: vertex input %d is not Float / Vec2..Vec4", i); return -1; }
        need += comps[i];
    }
    if (need != vfloats) {
        snprintf(vk_err, sizeof vk_err, "draw: the vertex stage takes %u floats per vertex but the vertices have %u", need, vfloats);
        return -1;
    }
    GPipe *g = gfx_pipe(vs, vsn, fs, fsn, vfloats, comps, nin, nres, pkinds, cull);
    if (!g) return -1;
    VBuf *vb = NULL, *ub[32] = {0}, *tb[32] = {0}, *cb = NULL, *db = NULL;
    GImg tex[32], color, depth;
    memset(tex, 0, sizeof tex); memset(&color, 0, sizeof color); memset(&depth, 0, sizeof depth);
    VkFramebuffer fb = 0;
    VkDescriptorSet set = 0;
    int ok = 0, ckslot = -1, dkslot = -1, ck_reused = 0, dk_reused = 0;
    VBuf *ck = NULL, *dk = NULL;
    size_t vbytes = (size_t)nverts * vfloats * 4;
    if (vbytes) { if (!vbuf_get(vbytes, 2, &vb)) goto done; memcpy(vb->map, verts, vbytes); }
    for (int i = 0; i < nres; i++) {
        if (kinds[i] == 0) {
            if (!vbuf_get(res_size[i], 2, &ub[i])) goto done;
            memcpy(ub[i]->map, res_data[i], res_size[i]);
        } else if (kinds[i] == 1) {
            size_t tbytes = (size_t)tex_w[i] * tex_h[i] * 16;
            if (!tbytes) { snprintf(vk_err, sizeof vk_err, "draw: texture %d is empty", i); goto done; }
            if (!vbuf_get(tbytes, 2, &tb[i])) goto done;
            memcpy(tb[i]->map, res_data[i], tbytes);
            if (!gimg_new(tex_w[i], tex_h[i], VK_FORMAT_R32G32B32A32_SFLOAT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                          VK_IMAGE_ASPECT_COLOR_BIT, &tex[i])) goto done;
        }
    }
    /* the render targets and the framebuffer are kept while the size stays the same (a game's frames) */
    int ddirect = (cull & GFX_DDIRECT) != 0;
    if (!ddirect && !gfx_targets(w, h, !g->color ? 0 : (cull & GFX_HALF) ? 97 : VK_FORMAT_R32G32B32A32_SFLOAT)) goto done;
    uint32_t nsamp = g->color ? gfx_samples(cull) : 1u;
    int ms4 = nsamp > 1;
    if (ms4 && !gfx_ms_targets(nsamp)) goto done;
    color = gfx_rt_color; depth = gfx_rt_depth;
    if (!ddirect && g->fb && g->fb_gen != gfx_rt_gen) { gfx_drain(); vkDestroyFramebuffer(vk_dev, g->fb, NULL); g->fb = 0; }
    if (!ddirect && !g->fb) {
        VkImageView views[3];
        uint32_t nview = 0;
        if (ms4) { views[0] = gfx_rt_mscolor.view; views[1] = gfx_rt_msdepth.view; views[2] = color.view; nview = 3; }
        else {
        if (g->color) views[nview++] = color.view;
        views[nview++] = depth.view;
        }
        VkFramebufferCreateInfo fci = {VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, NULL, 0, g->rp, nview, views, w, h, 1};
        if (vkCreateFramebuffer(vk_dev, &fci, NULL, &g->fb) != VK_SUCCESS) { snprintf(vk_err, sizeof vk_err, "Vulkan: framebuffer"); goto done; }
        g->fb_gen = gfx_rt_gen;
    }
    fb = g->fb;
    size_t dsize = (size_t)w * h * (gfx_depth_fmt == VK_FORMAT_D16_UNORM ? 2 : 4);
    if (color_out && !vbuf_get((size_t)w * h * 16, 2, &cb)) goto done;
    if (depth_out && !vbuf_get(dsize, 2, &db)) goto done;
    int kind_keep = mem_device >= 0 ? 1 : 2;
    if (color_keep) {
        if (!g->color) { snprintf(vk_err, sizeof vk_err, "draw: a depth-only draw has no color to keep"); goto done; }
        if (reuse_c > 0 && reuse_c < 256 && gfx_tex[reuse_c].used && gfx_tex[reuse_c].w == w && gfx_tex[reuse_c].h == h &&
            gfx_tex[reuse_c].fmt == VK_FORMAT_R32G32B32A32_SFLOAT) {
            ckslot = reuse_c; ck_reused = 1;
        } else {
        if ((ckslot = gtex_slot()) < 0) goto done;
        gfx_tex[ckslot].used = 1;
        if (!gimg_new(w, h, VK_FORMAT_R32G32B32A32_SFLOAT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                      VK_IMAGE_ASPECT_COLOR_BIT, &gfx_tex[ckslot].im)) goto done;
        }
        gfx_tex[ckslot].w = w; gfx_tex[ckslot].h = h; gfx_tex[ckslot].fmt = VK_FORMAT_R32G32B32A32_SFLOAT;
        if (cb) ck = cb; else if (!vbuf_get((size_t)w * h * 16, kind_keep, &ck)) goto done;
    }
    if (ddirect) {                                    /* the texture is the depth target itself */
        if (reuse_d > 0 && reuse_d < 256 && gfx_tex[reuse_d].used && gfx_tex[reuse_d].w == w && gfx_tex[reuse_d].h == h &&
            gfx_tex[reuse_d].fmt == gfx_depth_fmt && gfx_tex[reuse_d].fb) {
            dkslot = reuse_d; dk_reused = 1;
        } else {
            if ((dkslot = gtex_slot()) < 0) goto done;
            gfx_tex[dkslot].used = 1;
            if (!gimg_new(w, h, gfx_depth_fmt, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                          VK_IMAGE_ASPECT_DEPTH_BIT, &gfx_tex[dkslot].im)) goto done;
            gfx_tex[dkslot].w = w; gfx_tex[dkslot].h = h; gfx_tex[dkslot].fmt = gfx_depth_fmt;
        }
        GTex *dt = &gfx_tex[dkslot];
        if (dt->fb && dt->fb_rp != g->rp) { gfx_drain(); vkDestroyFramebuffer(vk_dev, dt->fb, NULL); dt->fb = 0; }
        if (!dt->fb) {
            VkFramebufferCreateInfo fci = {VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, NULL, 0, g->rp, 1, &dt->im.view, w, h, 1};
            if (vkCreateFramebuffer(vk_dev, &fci, NULL, &dt->fb) != VK_SUCCESS) { snprintf(vk_err, sizeof vk_err, "Vulkan: framebuffer"); goto done; }
            dt->fb_rp = g->rp;
        }
        fb = dt->fb;
    } else if (depth_keep) {
        int32_t tf = gfx_depth_fmt == VK_FORMAT_D16_UNORM ? 70 /* R16_UNORM */ : VK_FORMAT_R32_SFLOAT;
        if (reuse_d > 0 && reuse_d < 256 && gfx_tex[reuse_d].used && gfx_tex[reuse_d].w == w && gfx_tex[reuse_d].h == h &&
            gfx_tex[reuse_d].fmt == tf) {
            dkslot = reuse_d; dk_reused = 1;
        } else {
        if ((dkslot = gtex_slot()) < 0) goto done;
        gfx_tex[dkslot].used = 1;
        if (!gimg_new(w, h, tf, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
                      &gfx_tex[dkslot].im)) goto done;
        }
        gfx_tex[dkslot].w = w; gfx_tex[dkslot].h = h; gfx_tex[dkslot].fmt = tf;
        if (db) dk = db; else if (!vbuf_get(dsize, kind_keep, &dk)) goto done;
    }
    if (nres) {
        VkDescriptorSetAllocateInfo dai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, g->dpool, 1, &g->dsl};
        if (vkAllocateDescriptorSets(vk_dev, &dai, &set) != VK_SUCCESS) { snprintf(vk_err, sizeof vk_err, "Vulkan: descriptors"); goto done; }
        VkDescriptorBufferInfo bi[32];
        VkDescriptorImageInfo ii[32];
        VkWriteDescriptorSet ws[32];
        uint32_t nw = 0;
        for (int i = 0; i < nres; i++) {
            if (kinds[i] < 0) continue;
            VkWriteDescriptorSet *x = &ws[nw++];
            memset(x, 0, sizeof *x);
            x->sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; x->dstSet = set; x->dstBinding = (uint32_t)i;
            x->descriptorCount = 1;
            if (kinds[i] == 0) {
                bi[i].buffer = ub[i]->buf; bi[i].offset = 0; bi[i].range = res_size[i];
                x->descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; x->pBufferInfo = &bi[i];
            } else {
                int depth_tex = kinds[i] == 2 && (gfx_tex[res_size[i]].fmt == VK_FORMAT_D32_SFLOAT ||
                                                   gfx_tex[res_size[i]].fmt == VK_FORMAT_D16_UNORM);
                ii[i].sampler = depth_tex ? gfx_sampler_near : gfx_sampler;
                if (kinds[i] == 2 && gfx_tex[res_size[i]].levels > 1) ii[i].sampler = gfx_sampler_mip[gfx_tex[res_size[i]].repeat];
                ii[i].imageView = kinds[i] == 2 ? gfx_tex[res_size[i]].im.view : tex[i].view;
                ii[i].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                x->descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; x->pImageInfo = &ii[i];
            }
        }
        if (nw) vkUpdateDescriptorSets(vk_dev, nw, ws, 0, NULL);
    }
    if (gfx_present_to && (!g->color || !gwin_acquire(gfx_present_to))) {
        if (!g->color) snprintf(vk_err, sizeof vk_err, "window: present needs a @fragment stage");
        goto done;
    }
    gfx_begin();
    for (int i = 0; i < nres; i++) if (kinds[i] == 1)        /* textures from the processor: rows bottom-up */
        gtex_fill(gfx_cbuf, tb[i]->buf, tex[i].img, tex_w[i], tex_h[i], 16, VK_IMAGE_LAYOUT_UNDEFINED);
    VkClearValue cv[2];
    memset(cv, 0, sizeof cv);
    uint32_t ncv = 0;
    if (g->color) { for (int k = 0; k < 4; k++) cv[0].color[k] = clear ? clear[k] : (k == 3 ? 1.0f : 0.0f); ncv = 1; }
    cv[ncv].depthStencil.depth = (cull & GFX_REVERSE_Z) ? 0.0f : 1.0f; ncv++;
    VkRenderPassBeginInfo rbi = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, NULL, g->rp, fb, {{0, 0}, {w, h}}, ncv, cv};
    vkCmdBeginRenderPass(gfx_cbuf, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(gfx_cbuf, VK_PIPELINE_BIND_POINT_GRAPHICS, g->pipe);
    VkViewport vp = {0.0f, (float)h, (float)w, -(float)h, 0.0f, 1.0f};   /* y up, as in OpenGL; row 0 the top */
    if (cull & GFX_DDIRECT) { vp.y = 0.0f; vp.height = (float)h; }   /* a kept depth texture: rows bottom-up as
                                                                         every kept texture (v = 0 is the bottom) */
    VkRect2D sc = {{0, 0}, {w, h}};
    vkCmdSetViewport(gfx_cbuf, 0, 1, &vp);
    vkCmdSetScissor(gfx_cbuf, 0, 1, &sc);
    if (nres) vkCmdBindDescriptorSets(gfx_cbuf, VK_PIPELINE_BIND_POINT_GRAPHICS, g->pl, 0, 1, &set, 0, NULL);
    if (vb) { VkDeviceSize zero = 0; vkCmdBindVertexBuffers(gfx_cbuf, 0, 1, &vb->buf, &zero); }
    if (nverts) vkCmdDraw(gfx_cbuf, nverts, 1, 0, 0);
    for (int i = 0; i < nmesh; i++) {                 /* the meshes kept on the card: bound and drawn, nothing sent */
        GMesh *m = &gfx_mesh[mesh_ids[i]];
        VkDeviceSize zero = 0;
        vkCmdBindVertexBuffers(gfx_cbuf, 0, 1, &m->buf, &zero);
        vkCmdDraw(gfx_cbuf, m->nverts, 1, 0, 0);
    }
    vkCmdEndRenderPass(gfx_cbuf);
    if (gfx_present_to) gwin_record_blit(gfx_present_to, color.img, w, h);
    VkBufferImageCopy c;
    memset(&c, 0, sizeof c);
    c.imageSubresource.layerCount = 1; c.imageExtent.width = w; c.imageExtent.height = h; c.imageExtent.depth = 1;
    if (cb) { c.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT; vkCmdCopyImageToBuffer(gfx_cbuf, color.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, cb->buf, 1, &c); }
    if (db) { c.imageSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT; vkCmdCopyImageToBuffer(gfx_cbuf, depth.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, db->buf, 1, &c); }
    if (ck || dk) {                                   /* kept on the card: image -> buffer -> a texture (rows bottom-up) */
        if (ck && ck != cb) { c.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT; vkCmdCopyImageToBuffer(gfx_cbuf, color.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, ck->buf, 1, &c); }
        if (dk && dk != db) { c.imageSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT; vkCmdCopyImageToBuffer(gfx_cbuf, depth.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dk->buf, 1, &c); }
        VkMemoryBarrier tb2 = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
        vkCmdPipelineBarrier(gfx_cbuf, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &tb2, 0, NULL, 0, NULL);
        if (ck) gtex_fill(gfx_cbuf, ck->buf, gfx_tex[ckslot].im.img, w, h, 16, VK_IMAGE_LAYOUT_UNDEFINED);
        if (dk) gtex_fill(gfx_cbuf, dk->buf, gfx_tex[dkslot].im.img, w, h, gfx_depth_fmt == VK_FORMAT_D16_UNORM ? 2 : 4, VK_IMAGE_LAYOUT_UNDEFINED);
    }
    VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(gfx_cbuf, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    vkEndCommandBuffer(gfx_cbuf);
    VkFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    int slot = gfx_fr_next;
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, gfx_present_to ? 1u : 0u,
                       gfx_present_to ? &gfx_present_to->acquired[slot] : NULL, gfx_present_to ? &wait_stage : NULL, 1,
                       &gfx_cbuf, gfx_present_to ? 1u : 0u, gfx_present_to ? &gfx_present_to->done[gfx_present_idx] : NULL};
    VkFence fence = fr ? fr->fence : gfx_fence;
    vkResetFences(vk_dev, 1, &fence);
    if (vkQueueSubmit(vk_gqueue, 1, &si, fence) != VK_SUCCESS) { snprintf(vk_err, sizeof vk_err, "Vulkan: submit"); goto done; }
    if (fr) {                                         /* in flight: what it uses stays until the slot comes round */
        fr->pending = 1;
        if (vb) fr->bufs[fr->nbufs++] = vb;
        for (int i = 0; i < nres; i++) { if (ub[i]) fr->bufs[fr->nbufs++] = ub[i]; if (tb[i]) fr->bufs[fr->nbufs++] = tb[i]; }
        if (ck && ck != cb) { fr->bufs[fr->nbufs++] = ck; ck = NULL; }     /* (the copies to kept textures) */
        if (dk && dk != db) { fr->bufs[fr->nbufs++] = dk; dk = NULL; }
        fr->set = set; fr->pool = g->dpool;
        int nt = 0;
        for (int i = 0; i < nres; i++) if (tex[i].img) nt++;
        if (nt) {
            GImg *keep = (GImg *)calloc((size_t)nt, sizeof(GImg));
            for (int i = 0, k = 0; i < nres; i++) if (tex[i].img) { keep[k++] = tex[i]; memset(&tex[i], 0, sizeof tex[i]); }
            fr->tex = keep; fr->ntex = nt;
        }
        vb = NULL; set = 0;
        for (int i = 0; i < nres; i++) ub[i] = tb[i] = NULL;
        gfx_fr_next = (gfx_fr_next + 1) % GFX_FRAMES;
    } else {
        int64_t tw = gfx_prof() ? gfx_ns() : 0;
        if (vkWaitForFences(vk_dev, 1, &fence, 1, ~0ULL) != VK_SUCCESS) { snprintf(vk_err, sizeof vk_err, "Vulkan: the device was lost while drawing"); goto done; }
        if (tw) gfx_prof_wait += gfx_ns() - tw;
    }
    if (gfx_present_to) {
        int64_t tp = gfx_prof() ? gfx_ns() : 0;
        if (!gwin_present(gfx_present_to, slot)) goto done;
        if (tp) gfx_prof_pres += gfx_ns() - tp;
    }
    if (cb) memcpy(color_out, cb->map, (size_t)w * h * 16);
    if (db) {
        if (gfx_depth_fmt == VK_FORMAT_D16_UNORM) {
            const uint16_t *d = (const uint16_t *)db->map;
            for (size_t i = 0; i < (size_t)w * h; i++) depth_out[i] = (float)d[i] / 65535.0f;
        } else memcpy(depth_out, db->map, (size_t)w * h * 4);
    }
    ok = 1;
    if (color_keep) *color_keep = ckslot;
    if (depth_keep) *depth_keep = dkslot;
done:
    if (!ok) {                                        /* nothing half-made stays behind */
        if (ckslot > 0 && !ck_reused) { gimg_free(&gfx_tex[ckslot].im); memset(&gfx_tex[ckslot], 0, sizeof gfx_tex[ckslot]); }
        if (dkslot > 0 && !dk_reused) { gimg_free(&gfx_tex[dkslot].im); memset(&gfx_tex[dkslot], 0, sizeof gfx_tex[dkslot]); }
    }
    if (ck && ck != cb) ck->busy = 0;
    if (dk && dk != db) dk->busy = 0;
    gfx_cbuf = gfx_cbuf_main;
    if (set) vkFreeDescriptorSets(vk_dev, g->dpool, 1, &set);
    (void)fb;
    for (int i = 0; i < nres; i++) { gimg_free(&tex[i]); if (ub[i]) ub[i]->busy = 0; if (tb[i]) tb[i]->busy = 0; }
    if (vb) vb->busy = 0;
    if (cb) cb->busy = 0;
    if (db) db->busy = 0;
    return ok ? 0 : -1;
}

const char *apsi_vk_draw_device(void) { return gfx_init() ? vk_props.deviceName : ""; }

/* ---- the signed distance field of a mask (2D shadows): exact Euclidean distances in pixels (Felzenszwalb and
   Huttenlocher's two passes of 1D lower envelopes), positive outside the occluders, negative inside. Plain C: the
   same in both engines, no card needed. */
static void edt_1d(const double *f, int64_t n, double *d, int64_t *v, double *z) {
    int64_t k = 0;
    v[0] = 0; z[0] = -1e30; z[1] = 1e30;
    for (int64_t q = 1; q < n; q++) {
        double s = ((f[q] + (double)q * q) - (f[v[k]] + (double)v[k] * v[k])) / (2.0 * (double)(q - v[k]));
        while (s <= z[k]) {                            /* (z[0] is -inf: k stays >= 0) */
            k--;
            s = ((f[q] + (double)q * q) - (f[v[k]] + (double)v[k] * v[k])) / (2.0 * (double)(q - v[k]));
        }
        k++;
        v[k] = q; z[k] = s; z[k + 1] = 1e30;
    }
    k = 0;
    for (int64_t q = 0; q < n; q++) {
        while (z[k + 1] < (double)q) k++;
        d[q] = ((double)q - (double)v[k]) * ((double)q - (double)v[k]) + f[v[k]];
    }
}

static int edt_2d(double *g, int64_t w, int64_t h) {          /* g: 0 at sources, a big number elsewhere */
    int64_t n = w > h ? w : h;
    double *f = (double *)calloc((size_t)n, 8), *d = (double *)malloc((size_t)n * 8), *z = (double *)malloc((size_t)(n + 1) * 8);
    int64_t *v = (int64_t *)malloc((size_t)n * 8);
    if (!f || !d || !z || !v) { free(f); free(d); free(z); free(v); return 0; }
    for (int64_t x = 0; x < w; x++) {
        for (int64_t y = 0; y < h; y++) f[y] = g[y * w + x];
        edt_1d(f, h, d, v, z);
        for (int64_t y = 0; y < h; y++) g[y * w + x] = d[y];
    }
    for (int64_t y = 0; y < h; y++) {
        for (int64_t x = 0; x < w; x++) f[x] = g[y * w + x];
        edt_1d(f, w, d, v, z);
        for (int64_t x = 0; x < w; x++) g[y * w + x] = d[x];
    }
    free(f); free(d); free(z); free(v);
    return 1;
}

int apsi_sdf(const float *mask, int64_t w, int64_t h, float *out) {
    if (w < 1 || h < 1) return -1;
    double *in = (double *)malloc((size_t)(w * h) * 8), *outside = (double *)malloc((size_t)(w * h) * 8);
    if (!in || !outside) { free(in); free(outside); return -1; }
    const double big = 1e12;                          /* (above any squared distance, exact enough in double) */
    for (int64_t i = 0; i < w * h; i++) {
        int occ = mask[i] > 0.5f;
        outside[i] = occ ? 0.0 : big;                  /* distance to the nearest occluder pixel */
        in[i] = occ ? big : 0.0;                       /* inside: distance to the nearest free pixel */
    }
    int ok = edt_2d(outside, w, h) && edt_2d(in, w, h);
    if (ok)
        for (int64_t i = 0; i < w * h; i++)
            out[i] = mask[i] > 0.5f ? -(float)(sqrt(in[i]) - 0.5) : (float)(sqrt(outside[i]) - 0.5);
    free(in); free(outside);
    return ok ? 0 : -1;
}

/* draw a frame into window id at its size (same arguments as apsi_vk_draw, without the size and the outputs) */
int apsi_win_present(int id, const uint32_t *vs, size_t vsn, const uint32_t *fs, size_t fsn, const float *verts,
                     uint32_t nverts, uint32_t vfloats, int nres, const int *kinds, const void *const *res_data,
                     const size_t *res_size, const uint32_t *tex_w, const uint32_t *tex_h, const float *clear, int flags) {
    GWin *g = gwin_get(id);
    if (!g) { gfx_draw_nmesh = 0; snprintf(vk_err, sizeof vk_err, "window: closed"); return -1; }
    if (!fs) { gfx_draw_nmesh = 0; snprintf(vk_err, sizeof vk_err, "window: present needs a @fragment stage"); return -1; }
    if (!gwin_swapchain(g)) { gfx_draw_nmesh = 0; return g->w && g->h ? -1 : 0; }   /* (minimised: skip the frame) */
    gfx_present_to = g;
    /* supersampling: bits 13..17 hold the render scale in quarters (6 = 1.5x, 8 = 2x): the picture is drawn with
       that many more pixels each way and filtered down to the window (finer detail, edges inside textures and
       shaders smooth too); 0 or 4: the window's own pixels */
    uint32_t q = (uint32_t)(flags >> 13) & 31u, rw = g->sw, rh = g->sh;
    if (q > 4) {
        rw = g->sw * q / 4; rh = g->sh * q / 4;
        if (rw > 16384 || rh > 16384) { rw = g->sw; rh = g->sh; }
    }
    int rc = apsi_vk_draw(vs, vsn, fs, fsn, verts, nverts, vfloats, nres, kinds, res_data, res_size, tex_w, tex_h,
                          rw, rh, clear, (flags & ~(31 << 13)) | GFX_HALF, NULL, NULL, NULL, NULL);
    gfx_present_to = NULL;
    gfx_serial++;
    gfx_mesh_sweep();
    if (gfx_prof()) gfx_prof_frame();
    return rc;
}
