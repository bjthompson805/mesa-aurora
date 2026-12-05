/*
 * Copyright 2026 the m5-metal authors
 * SPDX-License-Identifier: MIT
 *
 * Rendering on the M5 for Metal (agx_metal_render.h): the steps metal_draw.c
 * proved on the GPU for one pass, with hk's sources cited there and here,
 * made into pipelines, passes and draws. hk: src/asahi/vulkan.
 */

#include "agx_metal_render.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <xf86drm.h>

#include "agx_metal.h"
#include "agx_metal_dispatch.h"
#include "agx3_graphics_program.h"
#include "agx_metal_dispatch.h"
#include "asahi/compiler/agx_nir.h"
#include "asahi/genxml/agx3_cmdstream.h"
#include "asahi/lib/agx3_compute_program_core.h"
#include "compiler/air/nir_air.h"
#include "asahi/layout/layout.h"
#include "asahi/lib/agx_abi.h"
#include "asahi/lib/agx_bg_eot.h"
#include "asahi/lib/agx_bg_eot_key.h"
#include "asahi/lib/agx_bo.h"
#include "asahi/lib/agx_device.h"
#include "asahi/lib/agx_helpers.h"
#include "asahi/lib/agx_ioto_program_core.h"
#include "asahi/lib/agx_linker.h"
#include "asahi/lib/agx_m5_va.h"
#include "asahi/lib/agx_ppp.h"
#include "asahi/lib/agx_ppp_hal200_graphics_core.h"
#include "asahi/lib/agx_ppp_hal300_depth_bias_scissor_core.h"
#include "asahi/lib/agx_ppp_hal300_depth_stencil_core.h"
#include "asahi/lib/agx_ppp_hal300_graphics_core.h"
#include "asahi/lib/agx_ppp_viewport_payload_core.h"
#include "asahi/lib/agx_ppp_w_clamp_cull2_core.h"
#include "asahi/lib/agx_tilebuffer.h"
#include "asahi/lib/agx_uvs.h"
#include "asahi/lib/agx_vdm_barrier_core.h"
#include "asahi/lib/agx_vdm_index_list_core.h"
#include "asahi/lib/agx_vdm_state_update_core.h"
#include "asahi/lib/agx_vdm_stream_terminate_core.h"
#include "asahi/vulkan/hk_drm_render_core.h"
#include "asahi/vulkan/hk_native_descriptor_pack.h"
#include "asahi/vulkan/hk_native_sampler.h"
#include "asahi/vulkan/hk_ppp_state.h"
#include "compiler/nir/nir_builder.h"
#include "drm-uapi/asahi_drm.h"
#include "util/format/u_format.h"
#include "util/ralloc.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"

#define CHIP AGX_CHIP_G17G

/* MTLDrawPrimitivesIndirectArguments and MTLDrawIndexedPrimitivesIndirectArguments
 * (the SDK's MTLRenderCommandEncoder.h), what an indirect draw's buffer holds */
struct mtl_draw_indirect {
   uint32_t vertexCount, instanceCount, vertexStart, baseInstance;
};
struct mtl_draw_indexed_indirect {
   uint32_t indexCount, instanceCount, indexStart;
   int32_t baseVertex;
   uint32_t baseInstance;
};
/* the vertex ABI's {first vertex, base instance} pair is read from them */
_Static_assert(offsetof(struct mtl_draw_indirect, baseInstance) ==
                  offsetof(struct mtl_draw_indirect, vertexStart) + 4 &&
               offsetof(struct mtl_draw_indexed_indirect, baseInstance) ==
                  offsetof(struct mtl_draw_indexed_indirect, baseVertex) + 4,
               "the base vertex and instance are adjacent");
_Static_assert(AIR_ICB_BASE_INSTANCE_OFFSET == AIR_ICB_FIRST_OFFSET + 4,
               "an indirect command buffer's base vertex and instance are adjacent");

#define REFUSE(...)                                                            \
   do {                                                                        \
      if (why)                                                                 \
         *why = __VA_ARGS__;                                                   \
      goto fail;                                                               \
   } while (0)

/* --- the render context ------------------------------------------------- */

struct agx_metal_render_context {
   struct agx_device *dev;
   struct agx_bg_eot_cache bg_eot;
   /* the texel-fetch sampler table a load reads through (hk_device.c:116-180) */
   struct agx_bo *txf_sampler;
   /* the occlusion query table (hk_device.c:1246-1248, hk_queue.c:357) */
   struct agx_bo *occlusion;
};

static struct agx_bo *
bo_map(struct agx_device *dev, size_t size, unsigned align, enum agx_bo_flags flags,
       const char *label, void **map)
{
   struct agx_bo *bo = agx_bo_create(dev, size, align, flags, label);
   if (!bo)
      return NULL;
   *map = agx_bo_map(bo);
   if (!*map || !bo->va) {
      agx_bo_unreference(dev, bo);
      return NULL;
   }
   memset(*map, 0, size);
   return bo;
}

struct agx_metal_render_context *
agx_metal_render_context_create(struct agx_device *dev, const char **why)
{
   struct agx_metal_render_context *ctx = calloc(1, sizeof(*ctx));
   if (!ctx) {
      *why = "out of memory";
      return NULL;
   }
   ctx->dev = dev;
   agx_bg_eot_init(&ctx->bg_eot, dev);

   const unsigned sampler_size = agx_chip_sampler_heap_element_size(CHIP);
   struct hk_native_sampler_descriptor txf;
   void *map;
   ctx->txf_sampler = sampler_size && hk_pack_native_txf_sampler(CHIP, &txf)
      ? bo_map(dev, sampler_size, 64, 0, "metal txf sampler", &map) : NULL;
   if (ctx->txf_sampler)
      memcpy(map, &txf, sampler_size);
   ctx->occlusion = bo_map(dev, AGX_MAX_OCCLUSION_QUERIES * sizeof(uint64_t), 64, 0,
                           "metal occlusion queries", &map);
   if (!ctx->txf_sampler || !ctx->occlusion) {
      *why = "render context allocation failed";
      agx_metal_render_context_destroy(ctx);
      return NULL;
   }
   return ctx;
}

struct agx_device *
agx_metal_render_context_device(const struct agx_metal_render_context *ctx)
{
   return ctx->dev;
}

void
agx_metal_render_context_destroy(struct agx_metal_render_context *ctx)
{
   if (!ctx)
      return;
   agx_bg_eot_cleanup(&ctx->bg_eot);
   if (ctx->txf_sampler)
      agx_bo_unreference(ctx->dev, ctx->txf_sampler);
   if (ctx->occlusion)
      agx_bo_unreference(ctx->dev, ctx->occlusion);
   free(ctx);
}

/* --- pipelines ---------------------------------------------------------- */

/* MTLVertexFormat (SDK MTLVertexDescriptor.h) -> the pipe format of the same
 * memory layout, as vk_format_to_pipe_format maps Vulkan's; the prolog
 * fetches any of these (agx_nir_lower_vbo) */
enum pipe_format
agx_metal_vertex_format(unsigned mtl)
{
   static const enum pipe_format formats[] = {
      [1] = PIPE_FORMAT_R8G8_UINT,           [2] = PIPE_FORMAT_R8G8B8_UINT,
      [3] = PIPE_FORMAT_R8G8B8A8_UINT,       [4] = PIPE_FORMAT_R8G8_SINT,
      [5] = PIPE_FORMAT_R8G8B8_SINT,         [6] = PIPE_FORMAT_R8G8B8A8_SINT,
      [7] = PIPE_FORMAT_R8G8_UNORM,          [8] = PIPE_FORMAT_R8G8B8_UNORM,
      [9] = PIPE_FORMAT_R8G8B8A8_UNORM,      [10] = PIPE_FORMAT_R8G8_SNORM,
      [11] = PIPE_FORMAT_R8G8B8_SNORM,       [12] = PIPE_FORMAT_R8G8B8A8_SNORM,
      [13] = PIPE_FORMAT_R16G16_UINT,        [14] = PIPE_FORMAT_R16G16B16_UINT,
      [15] = PIPE_FORMAT_R16G16B16A16_UINT,  [16] = PIPE_FORMAT_R16G16_SINT,
      [17] = PIPE_FORMAT_R16G16B16_SINT,     [18] = PIPE_FORMAT_R16G16B16A16_SINT,
      [19] = PIPE_FORMAT_R16G16_UNORM,       [20] = PIPE_FORMAT_R16G16B16_UNORM,
      [21] = PIPE_FORMAT_R16G16B16A16_UNORM, [22] = PIPE_FORMAT_R16G16_SNORM,
      [23] = PIPE_FORMAT_R16G16B16_SNORM,    [24] = PIPE_FORMAT_R16G16B16A16_SNORM,
      [25] = PIPE_FORMAT_R16G16_FLOAT,       [26] = PIPE_FORMAT_R16G16B16_FLOAT,
      [27] = PIPE_FORMAT_R16G16B16A16_FLOAT, [28] = PIPE_FORMAT_R32_FLOAT,
      [29] = PIPE_FORMAT_R32G32_FLOAT,       [30] = PIPE_FORMAT_R32G32B32_FLOAT,
      [31] = PIPE_FORMAT_R32G32B32A32_FLOAT, [32] = PIPE_FORMAT_R32_SINT,
      [33] = PIPE_FORMAT_R32G32_SINT,        [34] = PIPE_FORMAT_R32G32B32_SINT,
      [35] = PIPE_FORMAT_R32G32B32A32_SINT,  [36] = PIPE_FORMAT_R32_UINT,
      [37] = PIPE_FORMAT_R32G32_UINT,        [38] = PIPE_FORMAT_R32G32B32_UINT,
      [39] = PIPE_FORMAT_R32G32B32A32_UINT,  [40] = PIPE_FORMAT_R10G10B10A2_SNORM,
      [41] = PIPE_FORMAT_R10G10B10A2_UNORM,  [42] = PIPE_FORMAT_B8G8R8A8_UNORM,
      [45] = PIPE_FORMAT_R8_UINT,            [46] = PIPE_FORMAT_R8_SINT,
      [47] = PIPE_FORMAT_R8_UNORM,           [48] = PIPE_FORMAT_R8_SNORM,
      [49] = PIPE_FORMAT_R16_UINT,           [50] = PIPE_FORMAT_R16_SINT,
      [51] = PIPE_FORMAT_R16_UNORM,          [52] = PIPE_FORMAT_R16_SNORM,
      [53] = PIPE_FORMAT_R16_FLOAT,
   };
   return mtl < ARRAY_SIZE(formats) ? formats[mtl] : PIPE_FORMAT_NONE;
}

/* MTLBlendFactor (SDK MTLRenderPipeline.h) -> pipe_blendfactor, as
 * vk_blend_factor_to_pipe maps Vulkan's; the blend colour factors read the
 * draw's blend constant (agx_metal_draw::blend_constant). */
bool
agx_metal_blend_factor(unsigned mtl, unsigned *out)
{
   static const int factors[] = {
      [0] = PIPE_BLENDFACTOR_ZERO,           [1] = PIPE_BLENDFACTOR_ONE,
      [2] = PIPE_BLENDFACTOR_SRC_COLOR,      [3] = PIPE_BLENDFACTOR_INV_SRC_COLOR,
      [4] = PIPE_BLENDFACTOR_SRC_ALPHA,      [5] = PIPE_BLENDFACTOR_INV_SRC_ALPHA,
      [6] = PIPE_BLENDFACTOR_DST_COLOR,      [7] = PIPE_BLENDFACTOR_INV_DST_COLOR,
      [8] = PIPE_BLENDFACTOR_DST_ALPHA,      [9] = PIPE_BLENDFACTOR_INV_DST_ALPHA,
      [10] = PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE,
      [11] = PIPE_BLENDFACTOR_CONST_COLOR,   [12] = PIPE_BLENDFACTOR_INV_CONST_COLOR,
      [13] = PIPE_BLENDFACTOR_CONST_ALPHA,   [14] = PIPE_BLENDFACTOR_INV_CONST_ALPHA,
      [15] = PIPE_BLENDFACTOR_SRC1_COLOR,    [16] = PIPE_BLENDFACTOR_INV_SRC1_COLOR,
      [17] = PIPE_BLENDFACTOR_SRC1_ALPHA,    [18] = PIPE_BLENDFACTOR_INV_SRC1_ALPHA,
   };
   if (mtl >= ARRAY_SIZE(factors) || factors[mtl] < 0)
      return false;
   *out = factors[mtl];
   return true;
}

/* MTLBlendOperation -> pipe_blend_func (vk_blend_op_to_pipe) */
bool
agx_metal_blend_op(unsigned mtl, unsigned *out)
{
   static const enum pipe_blend_func ops[] = {
      PIPE_BLEND_ADD, PIPE_BLEND_SUBTRACT, PIPE_BLEND_REVERSE_SUBTRACT,
      PIPE_BLEND_MIN, PIPE_BLEND_MAX,
   };
   if (mtl >= ARRAY_SIZE(ops))
      return false;
   *out = ops[mtl];
   return true;
}

struct agx_metal_render_pipeline {
   struct agx_metal_render_context *ctx;
   const struct agx_metal_shader *vs, *fs;
   struct agx_metal_render_pipeline_desc desc;
   /* the main parts' own code, for their promoted constants (hk keeps each
    * shader's binary in the USC window, hk_shader.c:9813-9818) */
   struct agx_bo *vs_code, *fs_code;
   /* the stages' constant data (agx_metal_shader constant_data), or NULL */
   struct agx_bo *vs_constants, *fs_constants;
   struct agx_linked_shader linked_vs, linked_fs;
   struct agx_vdm_state_update_program_info vprogram;
   struct agx_tilebuffer_layout tib;
   struct agx_varyings_vs linked_varyings;
   /* the coefficient bindings (USC memory), 0 without */
   struct agx_bo *varyings_bo;
   bool generate_primitive_id;
   /* the provoking vertex the varyings were linked for */
   unsigned provoking;
   /* vertex attribute slots: the Metal attribute of each (the prolog's
    * slots, the attributes read in order) */
   unsigned nr_slots;
   uint8_t slot_attribute[AGX_MAX_VBUFS];
   /* a blend factor reads the blend constant: the epilog's four uniforms
    * from blend_constant_base (halves), loaded per draw */
   bool uses_blend_constant;
   uint16_t blend_constant_base;
};

static bool
blend_factor_is_constant(unsigned f)
{
   return f == PIPE_BLENDFACTOR_CONST_COLOR || f == PIPE_BLENDFACTOR_INV_CONST_COLOR ||
          f == PIPE_BLENDFACTOR_CONST_ALPHA || f == PIPE_BLENDFACTOR_INV_CONST_ALPHA;
}

/* A prolog or epilog part, as hk_get_prolog_epilog_locked
 * (hk_cmd_draw.c:6768-6852) builds it. */
static bool
compile_part(struct agx_device *dev, void (*builder)(nir_builder *, const void *),
             const void *key, bool preprocess_nir, bool stop, unsigned nr_samples,
             struct agx_shader_part *part)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &agx_nir_options, NULL);
   builder(&b, key);
   if (preprocess_nir) /* hk_cmd_draw.c:6771 */
      agx_preprocess_nir(b.shader);
   struct agx_shader_key backend_key = { /* 6793-6798 */
      .dev = agx_gather_device_key(dev),
      .fs.nr_samples = nr_samples,
      .secondary = true,
      .no_stop = !stop,
   };
   /* 6802-6809: an M5 multisample epilog after preprocessing unrolls it,
    * with the tile samples' native coverage operands */
   if (builder == agx_nir_fs_epilog && nr_samples > 1)
      NIR_PASS(_, b.shader, agx_nir_lower_g17p_tile_samples, nr_samples);
   if (b.shader->info.stage == MESA_SHADER_FRAGMENT) { /* 6838-6843 */
      backend_key.fs.cf_base = 0;
      if (b.shader->info.fs.uses_sample_shading)
         backend_key.fs.inside_sample_loop = true;
   }
   memset(part, 0, sizeof(*part));
   const bool compiled = agx_compile_shader_nir(b.shader, &backend_key, part);
   ralloc_free(b.shader);
   return compiled;
}

static struct agx_bo *
upload_code(struct agx_device *dev, const struct agx_shader_part *part, const char *label)
{
   void *map;
   /* a main part can be empty (a void fragment function: the epilog is the
    * whole program); its BO then only anchors rodata offsets, of which it
    * has none, and is one 64-byte block (my choice) */
   struct agx_bo *bo = bo_map(dev, MAX2(part->info.binary_size, 64), 64,
                              AGX_BO_EXEC | AGX_BO_LOW_VA, label, &map);
   if (bo)
      memcpy(map, part->binary, part->info.binary_size);
   return bo;
}

static unsigned
pipe_blend(unsigned v)
{
   return v;
}

/* hk_default_sample_positions (hk_cmd_draw.c:9231-9245): the standard
 * positions, prepacked as the PPP multisample control word. Whether Metal's
 * default positions (getDefaultSamplePositions) are the same is not
 * confirmed here: hk's are used (my choice) */
static uint64_t
default_sample_positions(unsigned nr_samples)
{
   switch (nr_samples) {
   case 2: return 0x44cc;
   case 4: return 0xeaa26e26;
   case 8: return UINT64_C(0x1ffb71d3359db759);
   default: return 0x88;
   }
}

/* hk_m5_has_color (hk_cmd_draw.c:1857-1864) */
static bool
tib_has_colour(const struct agx_tilebuffer_layout *tib)
{
   for (unsigned rt = 0; rt < AGX_MAX_RENDER_TARGETS; ++rt) {
      if (tib->logical_format[rt] != PIPE_FORMAT_NONE)
         return true;
   }
   return false;
}

/* hk_m5_empty_tile_layout_supported (hk_cmd_draw.c:1866-1881): the tile
 * allocation of a pass without colour, one sample of no bytes, or (several
 * samples) one eight-byte sample in the multisample tile shapes; not
 * layered here */
static bool
empty_tile_layout_supported(const struct agx_tilebuffer_layout *tib)
{
   if (tib_has_colour(tib) || agx_tilebuffer_spills(tib))
      return false;
   if (tib->nr_samples <= 1)
      return tib->sample_size_B == 0 && tib->tile_size == 32 * 32;
   return tib->sample_size_B == 8 &&
          ((tib->nr_samples == 2 && tib->tile_size == 32 * 32) ||
           (tib->nr_samples == 4 && tib->tile_size == 32 * 16) ||
           (tib->nr_samples == 8 && tib->tile_size == 16 * 16));
}

struct agx_metal_render_pipeline *
agx_metal_render_pipeline_create(struct agx_metal_render_context *ctx,
                                  const struct agx_metal_render_pipeline_desc *desc,
                                  const char **why)
{
   struct agx_device *dev = ctx->dev;
   struct agx_metal_render_pipeline *p = calloc(1, sizeof(*p));
   struct agx_shader_part prolog = {0}, epilog = {0};
   if (!p) {
      *why = "out of memory";
      return NULL;
   }
   p->ctx = ctx;
   p->desc = *desc;
   p->vs = desc->vs;
   p->fs = desc->fs;
   const struct agx_metal_shader *vs = desc->vs, *fs = desc->fs;
   if (!vs || vs->stage != MESA_SHADER_VERTEX)
      REFUSE("not a vertex function");
   if (!fs || fs->stage != MESA_SHADER_FRAGMENT)
      REFUSE("a render pipeline without a fragment function is not handled yet");
   /* the raster sample count; the tile layout check below decides what the
    * M5 takes with the formats (hk: 1, 2 and 4 in its layouts) */
   const unsigned samples = MAX2(desc->samples, 1);
   /* hk's M5 takes 8 as well (hk_physical_device.c:1136-1141), with the
    * sample positions' high word in its root (11396-11397), which the draw
    * words here do not carry yet */
   if (samples != 1 && samples != 2 && samples != 4)
      REFUSE("a sample count other than 1, 2 or 4");
   if (desc->fs && desc->fs->samples != samples)
      REFUSE("the fragment function was compiled for another sample count");
   if (desc->depth_format != PIPE_FORMAT_NONE && desc->depth_format != PIPE_FORMAT_Z32_FLOAT)
      REFUSE("depth formats other than Depth32Float are not handled yet");
   /* the colour targets: up to the last one given */
   unsigned nr_targets = 0;
   for (unsigned rt = 0; rt < AGX_METAL_MAX_COLOUR_TARGETS; ++rt) {
      if (desc->colour_formats[rt] != PIPE_FORMAT_NONE)
         nr_targets = rt + 1;
   }
   if (vs->uvs.relocatable)
      REFUSE("relocatable UVS layout not handled (hk_shader.c:9658-9664)");
   if (fs->epilog.sample_shading)
      REFUSE("sample shading is not handled yet");

   /* the tilebuffer: hk_tilebuffer_layout's M5 branch (hk_cmd_draw.c:3516-
    * 3548); the padded and scaled formats (hk_image.h:185-240) are the
    * caller's view format here */
   enum pipe_format formats[AGX_MAX_RENDER_TARGETS] = {0};
   memcpy(formats, desc->colour_formats, nr_targets * sizeof(formats[0]));
   p->tib = agx_build_tilebuffer_layout_resident(formats, nr_targets, samples, false,
                                                 AGX_MAX_RENDER_TARGETS * 16, 65536, 2048, 0);
   if (agx_tilebuffer_spills(&p->tib))
      REFUSE("spilled render targets are not handled yet");
   /* the tile layouts the M5's tile programs take (hk_cmd_draw.c:1062,
    * agx_g17p_rt0_tile_layout_supported), or without a colour target (a
    * depth or stencil only pipeline) the empty one (hk_build_m5_empty_bg_eot) */
   if (nr_targets ? !agx_g17p_rt0_tile_layout_supported(&p->tib)
                  : !empty_tile_layout_supported(&p->tib))
      REFUSE("colour targets outside the M5's tile layouts (agx_g17p_rt0_tile_layout_supported)");

   p->vs_code = upload_code(dev, &vs->part, "metal VS code");
   p->fs_code = upload_code(dev, &fs->part, "metal FS code");
   if (!p->vs_code || !p->fs_code)
      REFUSE("shader code allocation failed");
   /* the constant data the table's constant slot points at, as a kernel's
    * (agx_metal_kernel_upload) */
   void *map;
   if (vs->constant_data_size) {
      p->vs_constants = bo_map(dev, vs->constant_data_size, 16, 0, "metal VS constants", &map);
      if (!p->vs_constants)
         REFUSE("constant data allocation failed");
      memcpy(map, vs->constant_data, vs->constant_data_size);
   }
   if (fs->constant_data_size) {
      p->fs_constants = bo_map(dev, fs->constant_data_size, 16, 0, "metal FS constants", &map);
      if (!p->fs_constants)
         REFUSE("constant data allocation failed");
      memcpy(map, fs->constant_data, fs->constant_data_size);
   }

   /* the vertex prolog and the link: hk_vs_link_key_build
    * (hk_cmd_draw.c:10281-10341), hk_get_fast_linked_locked_vs (6903-6935) */
   struct agx_vs_prolog_key prolog_key;
   memset(&prolog_key, 0, sizeof(prolog_key));
   prolog_key.hw = true;
   prolog_key.uniform_base = AGX_METAL_VERTEX_UNIFORM_BASE;
   /* my choice: hk takes the level from the Vulkan robustness features
    * (10296-10302); Metal has none */
   prolog_key.robustness.level = AGX_ROBUSTNESS_DISABLED;
   prolog_key.robustness.soft_fault = agx_has_soft_fault(dev); /* 10303 */
   prolog_key.static_vi = false; /* 10304: agx_metal_compile uses the prolog */
   BITSET_COPY(prolog_key.component_mask, vs->attrib_components_read);
   u_foreach_bit64(a, vs->attribs_read) {
      const unsigned slot = util_bitcount64(vs->attribs_read & BITFIELD64_MASK(a));
      if (a >= AGX_METAL_MAX_VERTEX_ATTRIBS || slot >= AGX_MAX_VBUFS)
         REFUSE("vertex attribute out of range");
      const struct agx_metal_vertex_attribute *attr = &desc->attributes[a];
      if (attr->format == PIPE_FORMAT_NONE || attr->buffer >= AGX_METAL_MAX_VERTEX_BUFFERS)
         REFUSE("the vertex descriptor lacks an attribute the vertex function reads");
      const struct agx_metal_vertex_layout *layout = &desc->layouts[attr->buffer];
      /* agx_fill_velem_keys (10248-10279) */
      prolog_key.attribs[slot] = (struct agx_velem_key){
         .format = attr->format,
         .stride = layout->stride,
         .divisor = layout->per_instance ? MAX2(layout->step_rate, 1) : 0,
         .instanced = layout->per_instance,
      };
      p->slot_attribute[slot] = a;
      p->nr_slots = MAX2(p->nr_slots, slot + 1);
   }
   if (p->nr_slots != vs->nr_vbos)
      REFUSE("attribute slots disagree with the compiled vertex function");
   if (!compile_part(dev, agx_nir_vs_prolog_raw, &prolog_key, false, false, 0, &prolog))
      REFUSE("vertex prolog compile failed");
   if (!agx_fast_link(&p->linked_vs, dev, false, (struct agx_shader_part *)&vs->part,
                      &prolog, NULL, 0, NULL))
      REFUSE("vertex link failed");

   /* the vertex program variant: hk_shader.c:5683-5695, 4151-4172 */
   const struct agx_g17p_vertex_compile_info vinfo = {
      .hardware_vertex = true,
      .has_preamble = vs->part.info.has_preamble,
      /* graphics compile without a constant program (agx_metal_compile) */
      .constant_program_allowed = false,
      .preamble_staging_known = vs->part.info.agx3_preamble_staging_known,
      .preamble_staging_halfs = vs->part.info.agx3_preamble_staging_halfs,
      .nr_preamble_gprs = vs->part.info.nr_preamble_gprs,
      .preamble_scratch_size = vs->part.info.preamble_scratch_size,
      .uvs_written = vs->uvs.written,
      .position_off = vs->uvs.group_offs[UVS_POSITION],
      .varyings_off = vs->uvs.group_offs[UVS_VARYINGS],
      .psiz_off = vs->uvs.group_offs[UVS_PSIZ],
      .layer_viewport_off = vs->uvs.group_offs[UVS_LAYER_VIEWPORT],
      .clip_off = vs->uvs.group_offs[UVS_CLIP_DIST],
      .uvs_size = vs->uvs.size,
      .user_size = vs->uvs.user_size,
   };
   if (!agx_g17p_vertex_program_info(CHIP, &vinfo, &p->vprogram) ||
       p->vprogram.source_layout !=
          AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT)
      REFUSE("no vertex program variant (hk_cmd_buffer.c:2273-2277)");

   /* the fragment epilog and the link: hk_fs_link_key_build (10411-10619),
    * hk_get_fast_linked_locked_fs (7540-7708) */
   struct agx_fs_epilog_key epilog_key;
   memset(&epilog_key, 0, sizeof(epilog_key));
   epilog_key.link = fs->epilog;
   epilog_key.nr_samples = samples;
   /* 10416-10418: Metal's sample mask is all samples */
   epilog_key.api_sample_mask = BITFIELD_MASK(samples);
   agx_fs_epilog_apply_device_policy(CHIP, &epilog_key); /* 10511 */
   for (unsigned rt = 0; rt < 8; ++rt) /* 10542-10546: identity */
      epilog_key.remap[rt] = rt;
   epilog_key.native_imageblock = p->tib.native_imageblock; /* 10549-10553 */
   epilog_key.max_sample_size_B = p->tib.max_sample_size_B;
   epilog_key.resident_mask = p->tib.resident_mask;
   epilog_key.max_bytes_per_tile = p->tib.max_bytes_per_tile;
   epilog_key.max_samples_per_tile = p->tib.max_samples_per_tile;
   memcpy(epilog_key.rt_formats, formats, sizeof(formats));
   /* the blend constant: hk_g17p_relocated_blend_constant_base (hk_cmd_draw.c:
    * 10145-10163, applied 10533-10540): the epilog's four uniforms go after
    * every range of the main part, here also after the argument table's
    * (AGX_METAL_FRAGMENT_TABLE_UNIFORM + 4), as halves 0..7 hold the heaps */
   for (unsigned rt = 0; rt < nr_targets; ++rt) {
      const struct agx_metal_blend *bl = &desc->blend[rt];
      p->uses_blend_constant |=
         formats[rt] != PIPE_FORMAT_NONE && bl->enable &&
         (blend_factor_is_constant(bl->rgb_src) || blend_factor_is_constant(bl->rgb_dst) ||
          blend_factor_is_constant(bl->alpha_src) || blend_factor_is_constant(bl->alpha_dst));
   }
   if (p->uses_blend_constant) {
      unsigned base = MAX3(AGX_G17P_TXF_ROOT_HALFS, AGX_METAL_FRAGMENT_TABLE_UNIFORM + 4,
                           fs->part.info.push_count);
      if (fs->part.info.rodata.size_16)
         base = MAX2(base, fs->part.info.rodata.base_uniform + fs->part.info.rodata.size_16);
      base = ALIGN_POT(base, 2);
      if (base > 512 - 8)
         REFUSE("no uniforms left for the blend constant");
      p->blend_constant_base = base;
      epilog_key.blend_constant_base = base;
   }
   for (unsigned rt = 0; rt < nr_targets; ++rt) {
      const struct agx_metal_blend *bl = &desc->blend[rt];
      if (formats[rt] == PIPE_FORMAT_NONE)
         continue;
      epilog_key.blend.rt[rt] = (struct agx_blend_rt_key){ /* 10586-10618 */
         .colormask = bl->write_mask,
         .mode = bl->enable
                    ? agx_pack_blend_standard(pipe_blend(bl->rgb_func), pipe_blend(bl->rgb_src),
                                              pipe_blend(bl->rgb_dst), pipe_blend(bl->alpha_func),
                                              pipe_blend(bl->alpha_src), pipe_blend(bl->alpha_dst))
                    : agx_pack_blend_standard(PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE,
                                              PIPE_BLENDFACTOR_ZERO, PIPE_BLEND_ADD,
                                              PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO),
      };
   }
   if (!compile_part(dev, agx_nir_fs_epilog, &epilog_key, true, true, samples, &epilog))
      REFUSE("fragment epilog compile failed");
   if (!agx_fast_link(&p->linked_fs, dev, true, (struct agx_shader_part *)&fs->part,
                      NULL, &epilog, 0, NULL))
      REFUSE("fragment link failed");

   /* The varying layout: hk_flush_shaders (hk_cmd_draw.c:6553-6570) with the
    * FS's flat and linear inputs (hk_shader.c:5025-5027), read off the linked
    * FS's bindings */
   const struct agx_varyings_fs *cf = &p->linked_fs.cf;
   uint64_t perspective = 0, linear = 0;
   for (unsigned i = 0; i < cf->nr_bindings; ++i) {
      const struct agx_cf_binding *b = &cf->bindings[i];
      if (b->slot >= 64)
         continue;
      if (b->smooth && b->perspective)
         perspective |= BITFIELD64_BIT(b->slot);
      else if (b->smooth)
         linear |= BITFIELD64_BIT(b->slot);
   }
   agx_assign_uvs(&p->linked_varyings, &vs->uvs, ~(linear | perspective), linear);

   /* the coefficient bindings: hk_cmd_draw.c:11421-11462; provoking vertex
    * 0 (my choice: Metal's flat interpolation takes the first vertex) */
   p->provoking = 0;
   if (cf->nr_bindings) {
      const size_t size = AGX_CF_BINDING_HEADER_LENGTH + cf->nr_bindings * AGX_CF_BINDING_LENGTH;
      void *t;
      p->varyings_bo = bo_map(dev, size, 64, AGX_BO_LOW_VA, "metal varyings", &t);
      if (!p->varyings_bo)
         REFUSE("varying table allocation failed");
      agx_link_varyings_vs_fs(t, &p->linked_varyings, vs->uvs.user_size, &p->linked_fs.cf,
                              p->provoking, 0, &p->generate_primitive_id);
      /* 11445-11454: G17G perspective bindings take shade model 5 */
      struct agx_cf_binding_packed *packed =
         (void *)((uint8_t *)t + AGX_CF_BINDING_HEADER_LENGTH);
      for (unsigned i = 0; i < cf->nr_bindings; ++i) {
         const struct agx_cf_binding *b = &cf->bindings[i];
         if (b->smooth && b->perspective)
            packed[i].opaque[0] = (packed[i].opaque[0] & ~BITFIELD_RANGE(2, 3)) | (5u << 2);
      }
   }

   free(prolog.binary);
   free(epilog.binary);
   return p;

fail:
   free(prolog.binary);
   free(epilog.binary);
   agx_metal_render_pipeline_destroy(p);
   return NULL;
}

void
agx_metal_render_pipeline_draw_words(const struct agx_metal_render_pipeline *p, void *table,
                                     bool fragment)
{
   uint8_t *m = table;
   const struct agx_bo *constants = fragment ? p->fs_constants : p->vs_constants;
   const uint64_t constants_va = constants ? constants->va->addr : 0;
   memcpy(m + AGX_METAL_CONSTANT_DATA_OFFSET, &constants_va, 8);
   /* the draw words hk keeps in its root (hk_cmd_draw.c:11072-11172,
    * 11331-11400): no epilog discard nor read-only early reject
    * (11159-11160); all samples (my choice: Metal's default); the standard
    * sample positions (11371-11399, 9233-9238); the provoking vertex (11339);
    * the varyings' UVS indices, one byte per slot (6558-6570) */
   const uint16_t no_epilog_discard = UINT16_MAX, api_sample_mask = 0xffff;
   const uint32_t sample_positions = (uint32_t)default_sample_positions(p->tib.nr_samples);
   const uint16_t provoking = p->provoking;
   memcpy(m + AGX_METAL_DRAW_NO_EPILOG_DISCARD, &no_epilog_discard, 2);
   memcpy(m + AGX_METAL_DRAW_API_SAMPLE_MASK, &api_sample_mask, 2);
   memcpy(m + AGX_METAL_DRAW_SAMPLE_POSITIONS, &sample_positions, 4);
   memcpy(m + AGX_METAL_DRAW_PROVOKING, &provoking, 2);
   for (unsigned i = 0; i < 64 && i < VARYING_SLOT_MAX; ++i)
      m[AGX_METAL_DRAW_UVS_INDEX + i] = p->linked_varyings.slots[i];
}

void
agx_metal_render_pipeline_destroy(struct agx_metal_render_pipeline *p)
{
   if (!p)
      return;
   struct agx_device *dev = p->ctx->dev;
   if (p->vs_code)
      agx_bo_unreference(dev, p->vs_code);
   if (p->fs_code)
      agx_bo_unreference(dev, p->fs_code);
   if (p->vs_constants)
      agx_bo_unreference(dev, p->vs_constants);
   if (p->fs_constants)
      agx_bo_unreference(dev, p->fs_constants);
   if (p->linked_vs.bo)
      agx_bo_unreference(dev, p->linked_vs.bo);
   if (p->linked_fs.bo)
      agx_bo_unreference(dev, p->linked_fs.bo);
   if (p->varyings_bo)
      agx_bo_unreference(dev, p->varyings_bo);
   free(p);
}

/* --- passes -------------------------------------------------------------- */

struct tile_program {
   uint64_t usc;
   uint32_t primary_storage_B, staging_storage_B;
   uint64_t rsrc_spec;
};

struct agx_metal_pass {
   struct agx_metal_render_context *ctx;
   const struct agx_metal_allocator *alloc;
   struct agx_metal_pass_desc desc;
   struct agx_tilebuffer_layout tib;
   struct tile_program bg, eot, partial_bg, partial_eot;
   /* the VDM stream, built in host memory and copied out at the end */
   struct util_dynarray vdm;
   /* every draw's scissor and depth bias records (the ISP's arrays) */
   struct util_dynarray scissors, depth_biases;
   /* the render resources of the draws (hk_m5_note_render_resources) */
   struct drm_asahi_render_program vs_resources, fs_resources;
   unsigned draws;
   /* an upper bound of the pass's primitives (hk's g17p_primitive_bound) */
   uint64_t primitive_bound;
   /* indirect command buffers: every executed command's reserved slot in the
    * VDM stream (struct icb_slot) and every execution (struct icb_exec),
    * filled on the GPU before the pass (libagx_metal_icb_patch) */
   struct util_dynarray icb_slots, icb_execs;
   bool failed;
};

struct icb_slot {
   uint32_t vdm_offset; /* in the stream */
   uint32_t index;      /* the command's index in its buffer */
   uint64_t command;
};

struct icb_exec {
   unsigned first_slot, nr_slots;
   uint64_t range;
   uint32_t object_class;
};

static uint64_t
alloc_upload(const struct agx_metal_allocator *alloc, enum agx_metal_mem_kind kind,
             const void *data, size_t size, unsigned align)
{
   void *cpu;
   const uint64_t va = alloc->alloc(alloc->ctx, kind, size, align, &cpu);
   if (va)
      memcpy(cpu, data, size);
   return va;
}

/* The end-of-tile PBE of a one-level 2D colour attachment (or, with
 * RESOLVE, of its resolve target): hk_image_view.c pack_pbe (448-755) for
 * HK_DESC_USAGE_BG_EOT, one layer. */
static bool
pack_eot_pbe(const struct agx_metal_attachment *att, bool resolve,
             struct hk_native_pbe_descriptor *out)
{
   const unsigned generation = agx_chip_descriptor_generation(CHIP);
   if (!hk_native_pbe_hardware_supported(generation)) /* 457 */
      return false;
   const struct ail_layout *layout = resolve ? att->resolve_layout : att->layout;
   const uint64_t base = resolve ? att->resolve_base : att->base;
   const unsigned level = resolve ? att->resolve_level : att->level;
   const unsigned layer = resolve ? att->resolve_layer : att->layer;
   enum pipe_format p_format = util_format_linear(att->format); /* 483-484 */
   p_format = agx_rt0_pbe_format(CHIP, p_format);                  /* 486-488 */
   const struct util_format_description *desc = util_format_description(p_format);
   const bool msaa = layout->sample_count_sa > 1; /* 494 */

   struct AGX_PBE cfg = {AGX_PBE_header};
   /* 57-71, 510-512: BG/EOT, one layer */
   cfg.dimension = msaa ? AGX_TEXTURE_DIMENSION_2D_MULTISAMPLED : AGX_TEXTURE_DIMENSION_2D;
   if (msaa) /* 681-682 */
      cfg.samples = agx_translate_sample_count(layout->sample_count_sa);
   cfg.layout = agx_translate_layout(layout->tiling);
   cfg.channels = ail_pixel_format[p_format].channels;
   cfg.type = ail_pixel_format[p_format].type;
   cfg.srgb = util_format_is_srgb(p_format);
   for (unsigned i = 0; i < desc->nr_channels; ++i) { /* 577-586 */
      if (desc->swizzle[i] == 0)
         cfg.swizzle_r = i;
      else if (desc->swizzle[i] == 1)
         cfg.swizzle_g = i;
      else if (desc->swizzle[i] == 2)
         cfg.swizzle_b = i;
      else if (desc->swizzle[i] == 3)
         cfg.swizzle_a = i;
   }
   cfg.unk_mipmapped = layout->levels > 1;                          /* 589 */
   cfg.buffer = base + ail_get_layer_offset_B(layout, layer); /* 643 */
   cfg.width = layout->width_px;
   cfg.height = layout->height_px;
   cfg.level = level;
   cfg.layers = 1;
   cfg.levels = layout->levels; /* 665 */
   if (layout->tiling == AIL_TILING_LINEAR) {
      if (layout->levels != 1)
         return false;
      cfg.stride = ail_get_linear_stride_B(layout, level) - 4; /* 667-669 */
   } else if (layout->tiling == AIL_TILING_INTERCHANGE) {
      return false;
   } else {
      cfg.page_aligned_layers = layout->page_aligned_layers; /* 676-678 */
   }
   if (layout->compressed) /* 685-718: not handled here */
      return false;
   return hk_pack_native_pbe(generation, out, &cfg); /* 751 */
}

/* The background texture a load reads: hk_image_view.c pack_texture
 * (220-445) for HK_DESC_USAGE_BG_EOT of a one-level 2D view. */
static bool
pack_background(const struct agx_metal_attachment *att, struct hk_native_texture_descriptor *out)
{
   const struct ail_layout *layout = att->layout;
   const enum pipe_format format = att->format;
   const struct util_format_description *desc = util_format_description(format);
   struct AGX_TEXTURE cfg = {AGX_TEXTURE_header};
   const bool msaa = layout->sample_count_sa > 1;
   cfg.dimension = msaa ? AGX_TEXTURE_DIMENSION_2D_MULTISAMPLED /* 66-71 */
                        : AGX_TEXTURE_DIMENSION_2D;
   if (msaa) /* 426-428 */
      cfg.samples = agx_translate_sample_count(layout->sample_count_sa);
   cfg.layout = agx_translate_layout(layout->tiling);
   cfg.channels = ail_pixel_format[format].channels;
   cfg.type = ail_pixel_format[format].type;
   cfg.srgb = util_format_is_srgb(format);
   cfg.swizzle_r = agx_channel_from_pipe(desc->swizzle[0]);
   cfg.swizzle_g = agx_channel_from_pipe(desc->swizzle[1]);
   cfg.swizzle_b = agx_channel_from_pipe(desc->swizzle[2]);
   cfg.swizzle_a = agx_channel_from_pipe(desc->swizzle[3]);
   cfg.address = att->base + ail_get_layer_offset_B(layout, att->layer); /* 355 */
   cfg.width = layout->width_px;
   cfg.height = layout->height_px;
   cfg.first_level = att->level;
   cfg.last_level = att->level;
   cfg.unk_mipmapped = layout->levels > 1;
   cfg.depth = 1;
   if (layout->tiling == AIL_TILING_LINEAR)
      cfg.stride = ail_get_linear_stride_B(layout, 0) - 16;
   else if (layout->tiling == AIL_TILING_INTERCHANGE)
      return false;
   else
      cfg.page_aligned_layers = layout->page_aligned_layers;
   if (layout->compressed)
      return false;
   return hk_pack_native_texture(agx_chip_descriptor_generation(CHIP), out, &cfg);
}

/* The state-loader program of a tile shader with its uniform ranges
 * (hk_build_m5_bg_eot 2639-2675, hk_build_m5_mrt_bg_eot alike). */
static bool
finish_tile_program(struct agx_metal_pass *pass, const struct agx_bg_eot_shader *shader,
                    const struct agx_tilebuffer_layout *tib, struct agx3_ioto_uniform_range *ranges,
                    unsigned count, bool store, bool ms_load, struct tile_program *out,
                    const char **why)
{
   const struct agx_metal_allocator *alloc = pass->alloc;
   size_t capacity;
   if (!agx3_g17g_graphics_program_bound(CHIP, ranges, count, &capacity))
      REFUSE("tile program bound");
   void *map;
   const uint64_t program_va =
      alloc->alloc(alloc->ctx, AGX_METAL_MEM_PROGRAM, capacity, AGX_IOTO_PROGRAM_ALIGNMENT, &map);
   if (!program_va)
      REFUSE("out of program memory");
   const struct agx3_g17p_graphics_program_desc desc = {
      .program_va = program_va,
      .shader_va = shader->ptr + shader->info.main_offset,
      .shader_binary_size = shader->info.binary_size,
      .scratch_size = shader->info.scratch_size,
      .nr_gprs = shader->info.nr_gprs,
      .compiler_d_valid = shader->info.agx3_staging_known,
      .compiler_d = (uint32_t)shader->info.agx3_staging_halfs * 2,
      .fragment = true,
      .imageblock = {tib->sample_size_B, tib->nr_samples, tib->tile_size},
      .uniform_ranges = ranges,
      .uniform_range_count = count,
   };
   struct agx3_g17p_graphics_program program;
   if (!agx3_g17g_tile_program_generate(CHIP, &desc, store, &program) ||
       program.length > capacity)
      REFUSE("tile program generate refused");
   memcpy(map, program.bytes, program.length);
   *out = (struct tile_program){
      .usc = program_va,
      .primary_storage_B = desc.scratch_size,
      .staging_storage_B = desc.compiler_d,
      /* 2670-2672 (2409-2411 for several targets): a multisample load
       * takes the other resource specification */
      .rsrc_spec = store ? 0 : ms_load ? UINT64_C(0xffff800000000000)
                                       : UINT64_C(0xffff800000000040),
   };
   return true;
fail:
   return false;
}

static bool
has_resolve(const struct agx_metal_attachment *att)
{
   return att->store == AGX_METAL_RESOLVE || att->store == AGX_METAL_STORE_AND_RESOLVE;
}

/* A colour resolve the end of tile can do: hk resolves AVERAGE there for the
 * formats hk_agx3_format_needs_shader_resolve (hk_agx3_ioto_program_core.c:
 * 134-148) leaves out, 32-bit float and RGB9E5, whose tile words do not
 * average; those, and integer formats (hk's SAMPLE_ZERO, 2240-2246), hk
 * resolves after the pass, which is not written here yet. The resolve
 * target: one sample, the attachment's format. */
static bool
eot_resolve_supported(const struct agx_metal_attachment *att)
{
   const enum pipe_format format = att->format;
   if (util_format_is_pure_integer(format) || format == PIPE_FORMAT_R9G9B9E5_FLOAT ||
       (util_format_is_float(format) &&
        util_format_get_component_bits(format, UTIL_FORMAT_COLORSPACE_RGB, 0) == 32))
      return false;
   return att->layout->sample_count_sa > 1 && att->resolve_layout &&
      att->resolve_layout->sample_count_sa == 1 && att->resolve_layout->format == att->layout->format;
}

/* The clear, load or store program of a render with several colour
 * targets: hk_build_m5_mrt_bg_eot (hk_cmd_draw.c:2214-2433). OPS: each
 * target's operation (AGX_BG_EOT_NONE where there is no attachment). FINAL:
 * the pass's last end of tile, which resolves; a partial one keeps the
 * samples for the reload (2233, 2271-2272). */
static bool
build_mrt_tile_program(struct agx_metal_pass *pass, const enum agx_bg_eot_op *ops,
                       unsigned count, bool store, bool final, struct tile_program *out,
                       const char **why)
{
   const struct agx_metal_allocator *alloc = pass->alloc;
   struct agx_bg_eot_key key;
   memset(&key, 0, sizeof(key));
   key.tib = pass->tib;
   key.tib.layered = false;
   /* 2233-2250: the end of tile resolves when every target resolves, only
    * (my choice: STORE_AND_RESOLVE, which hk resolves after the pass,
    * refused like any resolve hk does not do at the end of tile) */
   bool resolving = false;
   if (store && final) {
      bool all = true;
      for (unsigned rt = 0; rt < count; ++rt) {
         const struct agx_metal_attachment *att = &pass->desc.colour[rt];
         if (!att->layout)
            continue;
         resolving |= has_resolve(att);
         all &= att->store == AGX_METAL_RESOLVE && eot_resolve_supported(att);
      }
      if (resolving && !all)
         REFUSE("a multi-target resolve the end of tile does not do (hk resolves it after "
                "the pass): not handled yet");
   }
   unsigned active[AGX_METAL_MAX_COLOUR_TARGETS], active_count = 0;
   bool loads = false, clears = false;
   for (unsigned rt = 0; rt < count; ++rt) {
      key.op[rt] = ops[rt];
      if (ops[rt] == AGX_BG_EOT_NONE)
         continue;
      if (store ? ops[rt] != AGX_EOT_STORE : ops[rt] != AGX_BG_LOAD && ops[rt] != AGX_BG_CLEAR)
         REFUSE("tile operation");
      active[active_count++] = rt;
      loads |= ops[rt] == AGX_BG_LOAD;
      clears |= ops[rt] == AGX_BG_CLEAR;
   }
   key.mixed_mrt = true;                    /* 2287 */
   key.multisample_store = store && !resolving && key.tib.nr_samples > 1; /* 2288 */
   const unsigned clear_base = loads ? 8 : 4; /* 2289-2291 */
   if (clears)
      key.reserved_preamble = clear_base + 8 * count;
   struct agx_bg_eot_shader *shader = agx_get_bg_eot_shader(&pass->ctx->bg_eot, &key);
   if (!shader || !shader->info.nr_gprs || !shader->info.agx3_staging_known ||
       shader->info.scratch_size || shader->info.has_preamble ||
       shader->info.push_count != key.reserved_preamble || shader->info.uses_txf != loads)
      REFUSE("multi-target tile shader refused");

   struct agx3_ioto_uniform_range ranges[3];
   unsigned range_count = 0;
   if (store) {
      /* 2302-2333: the stored targets' PBEs, contiguous; U0 their table,
       * U4 + 4i each one's tile offset */
      struct hk_native_pbe_descriptor descriptors[AGX_METAL_MAX_COLOUR_TARGETS];
      uint64_t arguments[1 + AGX_METAL_MAX_COLOUR_TARGETS] = {0};
      for (unsigned i = 0; i < active_count; ++i) {
         const struct agx_metal_attachment *att = &pass->desc.colour[active[i]];
         if (!pack_eot_pbe(att, resolving, &descriptors[i]))
            REFUSE("end-of-tile PBE refused");
         /* 2318-2321: an sRGB resolve averages linear values (Vulkan's
          * default; that Metal resolves sRGB the same way is my reading) */
         if (resolving && util_format_is_srgb(att->format))
            ((uint8_t *)&descriptors[i])[15] |= 0x20;
         arguments[1 + i] = agx_tilebuffer_offset_B(&key.tib, active[i]);
      }
      arguments[0] = alloc_upload(alloc, AGX_METAL_MEM_DATA, descriptors,
                                  active_count * sizeof(descriptors[0]), 32);
      const uint64_t table = arguments[0]
         ? alloc_upload(alloc, AGX_METAL_MEM_DATA, arguments, 8 * (1 + active_count), 16) : 0;
      if (!table)
         REFUSE("out of memory");
      ranges[range_count++] = (struct agx3_ioto_uniform_range){0, 4 * (1 + active_count), table};
   } else {
      if (loads) {
         /* 2335-2352: a background texture per loaded target, two
          * descriptor slots per target; the texel-fetch sampler table */
         struct hk_native_texture_descriptor descriptors[2 * AGX_METAL_MAX_COLOUR_TARGETS];
         memset(descriptors, 0, sizeof(descriptors));
         for (unsigned rt = 0; rt < count; ++rt) {
            if (ops[rt] == AGX_BG_LOAD && !pack_background(&pass->desc.colour[rt], &descriptors[2 * rt]))
               REFUSE("background texture refused");
         }
         const uint64_t textures = alloc_upload(alloc, AGX_METAL_MEM_DATA, descriptors,
                                                2 * count * sizeof(descriptors[0]), 32);
         const uint64_t pointers[] = {textures, pass->ctx->txf_sampler->va->addr};
         const uint64_t table =
            textures ? alloc_upload(alloc, AGX_METAL_MEM_DATA, pointers, sizeof(pointers), 16) : 0;
         if (!table)
            REFUSE("out of memory");
         ranges[range_count++] = (struct agx3_ioto_uniform_range){0, 4, table};
         ranges[range_count++] = (struct agx3_ioto_uniform_range){4, 4, table + 8};
      }
      if (clears) {
         /* 2354-2364: every target's clear colour, 16 bytes each */
         float colours[AGX_METAL_MAX_COLOUR_TARGETS][4];
         memset(colours, 0, sizeof(colours));
         for (unsigned rt = 0; rt < count; ++rt) {
            if (ops[rt] == AGX_BG_CLEAR)
               memcpy(colours[rt], pass->desc.colour[rt].clear_colour, sizeof(colours[rt]));
         }
         const uint64_t table = alloc_upload(alloc, AGX_METAL_MEM_DATA, colours, 16 * count, 16);
         if (!table)
            REFUSE("out of memory");
         ranges[range_count++] = (struct agx3_ioto_uniform_range){clear_base, 8 * count, table};
      }
   }
   return finish_tile_program(pass, shader, &key.tib, ranges, range_count, store,
                              loads && key.tib.nr_samples > 1, out, why);
fail:
   return false;
}

/* The tile program of a pass without colour (only depth and stencil, which
 * the render command's ZLS loads and stores): hk_build_m5_empty_bg_eot
 * (hk_cmd_draw.c:2418-2486), a STOP program with no image operation built
 * from the one-sample empty-key shader, launched with the pass's real tile
 * allocation. */
static bool
build_empty_tile_program(struct agx_metal_pass *pass, bool store, struct tile_program *out,
                         const char **why)
{
   if (!empty_tile_layout_supported(&pass->tib))
      REFUSE("a tile allocation without colour outside hk's M5 profile (1866-1881)");
   struct agx_bg_eot_key key;
   memset(&key, 0, sizeof(key));
   key.tib = pass->tib;
   key.tib.nr_samples = 1;
   key.tib.sample_size_B = 0;
   key.tib.tile_size = 32 * 32;
   key.tib.layered = false;
   struct agx_bg_eot_shader *shader = agx_get_bg_eot_shader(&pass->ctx->bg_eot, &key);
   if (!shader || shader->info.binary_size != 4 || shader->info.nr_gprs != 2 ||
       !shader->info.agx3_staging_known || shader->info.agx3_staging_halfs ||
       shader->info.scratch_size || shader->info.has_preamble || shader->info.push_count ||
       shader->info.uses_txf)
      REFUSE("empty tile shader outside hk's profile");
   struct agx_tilebuffer_layout tib = pass->tib;
   tib.nr_samples = MAX2(tib.nr_samples, 1);
   struct agx3_ioto_uniform_range none[1];
   return finish_tile_program(pass, shader, &tib, none, 0, store, false, out, why);
fail:
   return false;
}

/* A clear, load or store program of a one-target M5 render:
 * hk_build_bg_eot_program (hk_cmd_draw.c:2683-2877) into hk_build_m5_bg_eot
 * (2489-2678), the target compacted to slot 0 (2504-2525); several targets
 * go to build_mrt_tile_program (2509-2515). */
static bool
build_tile_program(struct agx_metal_pass *pass, const enum agx_bg_eot_op *ops,
                   bool store, bool final, struct tile_program *out, const char **why)
{
   if (!tib_has_colour(&pass->tib))
      return build_empty_tile_program(pass, store, out, why);
   const struct agx_metal_allocator *alloc = pass->alloc;
   /* the targets in the tile (agx_tilebuffer_compact's count, 2507-2509),
    * whatever their operation */
   unsigned count = 0, present = 0, logical = 0;
   for (unsigned rt = 0; rt < AGX_METAL_MAX_COLOUR_TARGETS; ++rt) {
      if (pass->desc.colour[rt].layout) {
         count = rt + 1;
         present++;
         logical = rt;
      }
   }
   /* 2509-2515: several targets, wide multisample samples, or a resolve the
    * RT0 program does not take go to the multi-target program */
   const struct agx_metal_attachment *att = &pass->desc.colour[logical];
   if (present > 1 || (pass->tib.nr_samples > 1 && pass->tib.sample_size_B > 8) ||
       (present == 1 && has_resolve(att) &&
        agx_g17p_mrt_eot_selector(att->format) != 0x75))
      return build_mrt_tile_program(pass, ops, count, store, final, out, why);
   const enum agx_bg_eot_op op = ops[logical];
   if (!present || op == AGX_BG_EOT_NONE)
      REFUSE("a tile program that touches no colour target is not handled yet");
   struct agx_bg_eot_key key;
   memset(&key, 0, sizeof(key));
   agx_tilebuffer_compact(&pass->tib, &key.tib, NULL);
   key.tib.layered = false;
   key.op[0] = op;
   if (op == AGX_BG_CLEAR) /* 2571-2572 */
      key.reserved_preamble = AGX3_G17P_RT0_CLEAR_PUSH_HALFS;

   const bool multisample = /* 2536-2539 */
      (key.tib.nr_samples == 2 && key.tib.tile_size == 32 * 32) ||
      (key.tib.nr_samples == 4 && key.tib.tile_size == 32 * 16) ||
      (key.tib.nr_samples == 8 && key.tib.tile_size == 16 * 16);
   const bool single_sample = key.tib.nr_samples == 1 && key.tib.tile_size == 32 * 32;
   const bool sample_stride = key.tib.sample_size_B == 8 ||
      (single_sample && key.tib.sample_size_B == 16);
   if (!sample_stride || (!single_sample && !multisample) ||
       agx_tilebuffer_offset_B(&key.tib, 0))
      REFUSE("tilebuffer outside hk's M5 RT0 profile (2538-2560)");
   /* 2546-2567: the final end of tile resolves (AVERAGE), keeping the
    * samples too when the attachment is stored; every other one keeps them.
    * DONT_CARE stores (pass_begin's choice). */
   const bool final_resolve = store && final && has_resolve(att);
   const bool store_source = att->store != AGX_METAL_RESOLVE;
   if (final_resolve && (!multisample || !eot_resolve_supported(att)))
      REFUSE("a colour resolve the end of tile does not do (hk resolves it after the pass): "
             "not handled yet");
   if (multisample)
      key.multisample_store = store && (!final_resolve || store_source);
   key.m5_store_and_resolve = final_resolve && store_source;
   struct agx_bg_eot_shader *shader = agx_get_bg_eot_shader(&pass->ctx->bg_eot, &key);
   if (!shader || !shader->info.nr_gprs || !shader->info.agx3_staging_known ||
       shader->info.scratch_size || shader->info.has_preamble) /* 2574-2576 */
      REFUSE("tile shader refused");

   struct agx3_ioto_uniform_range ranges[2];
   unsigned range_count = 1;
   if (store) {
      /* 2581-2610: the PBEs (32-byte aligned): the stored image (the
       * resolve target for a resolve only), then the resolve target when
       * both; the table {pbe, 0, pbe + 32} */
      struct hk_native_pbe_descriptor pbes[2];
      const bool both = key.m5_store_and_resolve;
      if (!pack_eot_pbe(att, final_resolve && !store_source, &pbes[0]) ||
          (both && !pack_eot_pbe(att, true, &pbes[1])))
         REFUSE("end-of-tile PBE refused");
      /* 2593-2596: an sRGB resolve averages linear values (Vulkan's
       * default; that Metal resolves sRGB the same way is my reading) */
      if (final_resolve && util_format_is_srgb(att->format))
         ((uint8_t *)&pbes[both ? 1 : 0])[15] |= 0x20;
      const unsigned nr_pbes = both ? 2 : 1;
      const uint64_t pbe_va =
         alloc_upload(alloc, AGX_METAL_MEM_DATA, pbes, nr_pbes * sizeof(pbes[0]), 32);
      const uint64_t arguments[] = {pbe_va, 0, pbe_va + sizeof(pbes[0])};
      const uint64_t table =
         pbe_va ? alloc_upload(alloc, AGX_METAL_MEM_DATA, arguments, (both ? 3 : 2) * 8, 16) : 0;
      if (!table)
         REFUSE("out of memory");
      ranges[0] = (struct agx3_ioto_uniform_range){0, both ? 12 : 6, table};
   } else if (op == AGX_BG_CLEAR) {
      /* 2611-2621: the clear colour at halves 4..11 */
      if (shader->info.push_count != AGX3_G17P_RT0_CLEAR_PUSH_HALFS || shader->info.uses_txf)
         REFUSE("clear shader push count");
      const uint64_t clear = alloc_upload(alloc, AGX_METAL_MEM_DATA, att->clear_colour,
                                          sizeof(att->clear_colour), 16);
      if (!clear)
         REFUSE("out of memory");
      ranges[0] = (struct agx3_ioto_uniform_range){4, 8, clear};
   } else {
      /* 2622-2638: the background texture and the texel-fetch sampler table */
      if (shader->info.push_count || !shader->info.uses_txf)
         REFUSE("load shader shape");
      struct hk_native_texture_descriptor background;
      if (!pack_background(att, &background))
         REFUSE("background texture refused");
      const uint64_t texture =
         alloc_upload(alloc, AGX_METAL_MEM_DATA, &background, sizeof(background), 32);
      const uint64_t pointers[] = {texture, pass->ctx->txf_sampler->va->addr};
      const uint64_t table =
         texture ? alloc_upload(alloc, AGX_METAL_MEM_DATA, pointers, sizeof(pointers), 8) : 0;
      if (!table)
         REFUSE("out of memory");
      ranges[0] = (struct agx3_ioto_uniform_range){0, 4, table};
      ranges[1] = (struct agx3_ioto_uniform_range){4, 4, table + 8};
      range_count = 2;
   }
   return finish_tile_program(pass, shader, &key.tib, ranges, range_count, store,
                              multisample && op == AGX_BG_LOAD, out, why);
fail:
   return false;
}

static bool
emit_ppp(struct agx_metal_pass *pass, const void *bytes, size_t length, const char **why)
{
   const uint64_t gpu =
      alloc_upload(pass->alloc, AGX_METAL_MEM_DATA, bytes, length, AGX_PPP_HEADER_ALIGN);
   uint8_t record[AGX_PPP_STATE_LENGTH];
   uint8_t *out = record;
   if (!gpu || !hk_ppp_emit_state(CHIP, &out, gpu, length)) {
      *why = "PPP state record";
      return false;
   }
   util_dynarray_append_array(&pass->vdm, uint8_t, record, (size_t)(out - record));
   return true;
}

struct agx_metal_pass *
agx_metal_pass_begin(struct agx_metal_render_context *ctx,
                     const struct agx_metal_allocator *alloc,
                     const struct agx_metal_pass_desc *desc, const char **why)
{
   struct agx_metal_pass *pass = calloc(1, sizeof(*pass));
   if (!pass) {
      *why = "out of memory";
      return NULL;
   }
   pass->ctx = ctx;
   pass->alloc = alloc;
   pass->desc = *desc;
   util_dynarray_init(&pass->vdm, NULL);
   util_dynarray_init(&pass->scissors, NULL);
   util_dynarray_init(&pass->depth_biases, NULL);
   util_dynarray_init(&pass->icb_slots, NULL);
   util_dynarray_init(&pass->icb_execs, NULL);

   /* every attachment has the pass's sample count (Metal's rule for a
    * render pass); a resolve target one sample */
   enum pipe_format formats[AGX_MAX_RENDER_TARGETS] = {0};
   unsigned nr_targets = 0, samples = 0;
   for (unsigned rt = 0; rt < AGX_METAL_MAX_COLOUR_TARGETS; ++rt) {
      const struct agx_metal_attachment *colour = &desc->colour[rt];
      if (!colour->layout)
         continue;
      if (samples && colour->layout->sample_count_sa != samples)
         REFUSE("colour attachments of different sample counts");
      samples = colour->layout->sample_count_sa;
      if (has_resolve(colour) && (samples == 1 || !colour->resolve_layout))
         REFUSE("a resolve of a one-sample attachment or without a resolve target");
      if (has_resolve(colour) &&
          (colour->resolve_layout->sample_count_sa != 1 ||
           colour->resolve_layout->format != colour->layout->format ||
           u_minify(colour->resolve_layout->width_px, colour->resolve_level) < desc->width ||
           u_minify(colour->resolve_layout->height_px, colour->resolve_level) < desc->height))
         REFUSE("a resolve target that is not a one-sample image of the format and size");
      formats[rt] = colour->format;
      nr_targets = rt + 1;
   }
   /* without colour, the depth or stencil attachment's sample count */
   if (!nr_targets) {
      const struct ail_layout *zs = desc->depth.layout ? desc->depth.layout : desc->stencil.layout;
      if (!zs)
         REFUSE("a pass without attachments is not handled yet");
      samples = zs->sample_count_sa;
   }
   if (desc->depth.layout && desc->depth.format != PIPE_FORMAT_Z32_FLOAT)
      REFUSE("depth formats other than Depth32Float are not handled yet");
   if (desc->stencil.layout && desc->stencil.layout->format != PIPE_FORMAT_S8_UINT)
      REFUSE("a stencil attachment other than an S8 plane");
   if ((desc->depth.layout && desc->depth.layout->sample_count_sa != samples) ||
       (desc->stencil.layout && desc->stencil.layout->sample_count_sa != samples))
      REFUSE("a depth or stencil attachment of another sample count");
   if (has_resolve(&desc->depth) || has_resolve(&desc->stencil))
      REFUSE("depth and stencil resolves are not handled yet");
   if (!desc->width || !desc->height)
      REFUSE("empty render area");

   /* hk_tilebuffer_layout's M5 branch (hk_cmd_draw.c:3516-3548), checked
    * against the tile layouts the M5's tile programs take (4695) */
   pass->tib = agx_build_tilebuffer_layout_resident(formats, nr_targets, samples, false,
                                                    AGX_MAX_RENDER_TARGETS * 16, 65536, 2048, 0);
   if (agx_tilebuffer_spills(&pass->tib) ||
       (nr_targets ? !agx_g17p_rt0_tile_layout_supported(&pass->tib)
                   : !empty_tile_layout_supported(&pass->tib)))
      REFUSE("colour attachments outside the M5's tile layouts");

   /* the tile programs: hk_begin_rendering (hk_cmd_draw.c:4754-4779),
    * hk_build_bg_eot_program (2737-2797): loadOp CLEAR (and DONT_CARE,
    * 2532-2534) clears, LOAD loads; the end of tile stores (my choice:
    * DONT_CARE stores too, which keeps the contents defined); a partial
    * render reloads what its partial end of tile stored (2741, 2749-2752) */
   enum agx_bg_eot_op bg_ops[AGX_MAX_RENDER_TARGETS] = {0};
   enum agx_bg_eot_op eot_ops[AGX_MAX_RENDER_TARGETS] = {0};
   enum agx_bg_eot_op reload_ops[AGX_MAX_RENDER_TARGETS] = {0};
   for (unsigned rt = 0; rt < nr_targets; ++rt) {
      if (!desc->colour[rt].layout)
         continue;
      bg_ops[rt] = desc->colour[rt].load == AGX_METAL_LOAD ? AGX_BG_LOAD : AGX_BG_CLEAR;
      eot_ops[rt] = AGX_EOT_STORE;
      reload_ops[rt] = AGX_BG_LOAD;
   }
   bool resolves = false;
   for (unsigned rt = 0; rt < nr_targets; ++rt)
      resolves |= desc->colour[rt].layout && has_resolve(&desc->colour[rt]);
   /* a partial end of tile keeps the samples for the reload; the final one
    * resolves (hk_build_m5_bg_eot partial_render, 2546-2567) */
   if (!build_tile_program(pass, bg_ops, false, true, &pass->bg, why) ||
       !build_tile_program(pass, eot_ops, true, true, &pass->eot, why) ||
       !build_tile_program(pass, reload_ops, false, false, &pass->partial_bg, why))
      goto fail;
   if (!resolves)
      pass->partial_eot = pass->eot;
   else if (!build_tile_program(pass, eot_ops, true, false, &pass->partial_eot, why))
      goto fail;

   /* hk_cs_init_graphics (hk_cmd_buffer.c:4463-4541): the barrier, then the
    * HAL300 depth/stencil and W clamp / cull 2 PPP state */
   struct agx_vdm_barrier_core barrier;
   if (!agx_vdm_barrier_core_pack(CHIP, &barrier))
      REFUSE("no VDM barrier");
   util_dynarray_append_array(&pass->vdm, uint8_t, barrier.bytes, barrier.length);
   struct agx_ppp_hal300_depth_stencil_core depth_stencil;
   const struct agx_ppp_hal300_depth_stencil_fields ds_fields = { /* 4504-4511 */
      .fragment_control_raw = UINT32_C(0x000007aa),
      .fragment_front_face_raw = UINT32_C(0xe2e00000),
      .fragment_back_face_raw = UINT32_C(0xf0c00000),
      .fragment_front_stencil_raw = UINT32_C(0x00023020),
      .fragment_back_stencil_raw = UINT32_C(0x0001ffff),
   };
   struct agx_ppp_w_clamp_cull2_core initial;
   const struct agx_ppp_w_clamp_cull2_fields wc_fields = {.w_clamp_raw = 0,
                                                          .cull2_raw = UINT32_C(0x80)};
   if (!agx_ppp_hal300_depth_stencil_core_pack(CHIP, &ds_fields, &depth_stencil) ||
       !agx_ppp_w_clamp_cull2_core_pack(CHIP, &wc_fields, &initial) ||
       !emit_ppp(pass, depth_stencil.bytes, depth_stencil.length, why) ||
       !emit_ppp(pass, initial.bytes, initial.length, why))
      REFUSE("initial PPP state");
   return pass;

fail:
   agx_metal_pass_abort(pass);
   return NULL;
}

unsigned
agx_metal_pass_draw_count(const struct agx_metal_pass *pass)
{
   return pass->draws;
}

void
agx_metal_pass_abort(struct agx_metal_pass *pass)
{
   if (!pass)
      return;
   util_dynarray_fini(&pass->vdm);
   util_dynarray_fini(&pass->scissors);
   util_dynarray_fini(&pass->depth_biases);
   util_dynarray_fini(&pass->icb_slots);
   util_dynarray_fini(&pass->icb_execs);
   free(pass);
}

/* hk_pack_stencil_face (hk_cmd_draw.c:7847-7875) for a disabled test */
static uint32_t
stencil_face_disabled(void)
{
   struct agx_fragment_stencil_packed packed;
   agx_pack(&packed, FRAGMENT_STENCIL, cfg) {
      cfg.compare = AGX_ZS_FUNC_ALWAYS;
      cfg.write_mask = 0xFF;
      cfg.read_mask = 0xFF;
      cfg.depth_pass = AGX_STENCIL_OP_KEEP;
      cfg.depth_fail = AGX_STENCIL_OP_KEEP;
      cfg.stencil_fail = AGX_STENCIL_OP_KEEP;
   }
   return packed.opaque[0];
}

/* hk_pack_stencil_face for an enabled test: Metal's compare functions and
 * stencil operations are numbered as Vulkan's, which hk_cmd_draw.c casts to
 * AGX_ZS_FUNC / AGX_STENCIL_OP (translate_compare_op, translate_stencil_op
 * with their static_asserts, 7820-7845) */
static uint32_t
stencil_face(const struct agx_metal_stencil_face *f)
{
   struct agx_fragment_stencil_packed packed;
   agx_pack(&packed, FRAGMENT_STENCIL, cfg) {
      cfg.compare = (enum agx_zs_func)f->compare;
      cfg.write_mask = f->write_mask;
      cfg.read_mask = f->read_mask;
      cfg.depth_pass = (enum agx_stencil_op)f->depth_pass;
      cfg.depth_fail = (enum agx_stencil_op)f->depth_fail;
      cfg.stencil_fail = (enum agx_stencil_op)f->stencil_fail;
   }
   return packed.opaque[0];
}

/* A vertex or fragment state-loader program: hk_m5_upload_graphics_program
 * (hk_cmd_buffer.c:3619-3674), hk_g17p_graphics_program_desc_init
 * (3424-3485), with the main part's promoted constants (2949-2957). */
static bool
build_graphics_program(struct agx_metal_pass *pass, const struct agx_linked_shader *linked,
                       const struct agx_metal_shader *sh, uint64_t code_va, bool fragment,
                       const struct agx_tilebuffer_layout *tib,
                       struct agx3_ioto_uniform_range *ranges, size_t count, uint64_t *out,
                       const char **why)
{
   const struct agx_shader_part *main = &sh->part;
   if (main->info.has_preamble || main->info.texture_state_count ||
       main->info.sampler_state_count || main->info.uses_sampler_heap || linked->uses_txf)
      REFUSE("preamble or bound texture state (hk_cmd_buffer.c:2236-2247)");
   if (main->info.rodata.size_16) {
      const struct agx_rodata *rodata = &main->info.rodata;
      const uint32_t loaded_halfs = ((uint32_t)rodata->size_16 + 1) & ~1u;
      const uint64_t address = code_va + rodata->offset;
      if ((rodata->base_uniform & 1) || loaded_halfs > 512 ||
          rodata->base_uniform > 512 - loaded_halfs || (address & 3))
         REFUSE("rodata range refused");
      ranges[count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = rodata->base_uniform, .size_halfs = loaded_halfs, .address = address};
   }
   const uint32_t pass_type = linked->fragment_control.opaque[0] >> 29;
   struct agx3_g17p_graphics_program_desc desc = {
      .shader_va = linked->bo->va->addr + linked->entry_offset,
      .uniform_ranges = ranges,
      .uniform_range_count = count,
      .shader_binary_size = linked->size,
      .scratch_size = MAX2(linked->scratch_size, linked->agx3_spectpr_scratch_size),
      .nr_gprs = linked->nr_gprs,
      .compiler_d_valid = linked->g17p_compiler_d_valid,
      .compiler_d = linked->g17p_compiler_d,
      .fragment = fragment,
      .writes_sample_mask = fragment && (pass_type == AGX_PASS_TYPE_PUNCH_THROUGH ||
                                         pass_type == AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH),
      .colour_classes = linked->g17p_colour_classes,
      .imageblock = {.sample_size_B = tib->sample_size_B,
                     .nr_samples = tib->nr_samples,
                     .tile_size_px = tib->tile_size},
   };
   /* scratch: on the M5 the program carries its size and the render
    * command's per-stage resources ask the firmware for that much
    * thread-private storage (primary_bytes, hk_m5_note_render_resources:
    * agx_metal_pass_draw records it); no helper program, which libagx does
    * not build for G17G */
   size_t capacity;
   if (!agx3_g17g_graphics_program_bound(CHIP, ranges, count, &capacity))
      REFUSE("graphics program bound");
   void *map;
   desc.program_va = pass->alloc->alloc(pass->alloc->ctx, AGX_METAL_MEM_PROGRAM, capacity,
                                        AGX_IOTO_PROGRAM_ALIGNMENT, &map);
   if (!desc.program_va)
      REFUSE("out of program memory");
   struct agx3_g17p_graphics_program program;
   if (!agx3_g17g_graphics_program_generate(CHIP, &desc, &program) || program.length > capacity)
      REFUSE("graphics program generate refused");
   memcpy(map, program.bytes, program.length);
   *out = desc.program_va;
   return true;
fail:
   return false;
}

/* hk_g17p_smooth_varyings_supported_uncached (hk_cmd_buffer.c:2032-2189),
 * hardware vertex shader, no mesh */
static bool
smooth_varyings_supported(const struct agx_varyings_fs *cf, const struct agx_unlinked_uvs_layout *uvs,
                          const struct agx_varyings_vs *linked_varyings, unsigned provoking)
{
   if (cf->nr_bindings == 0)
      return cf->nr_cf == 0;
   if (cf->nr_bindings > 127 || cf->nr_cf > 127 || uvs->user_size > 125)
      return false;
   unsigned next_cf = 0, user_bindings = 0;
   bool has_rhw = false, has_z = false;
   for (unsigned i = 0; i < cf->nr_bindings; ++i) {
      const struct agx_cf_binding *b = &cf->bindings[i];
      if (b->count == 0 || b->count > 4 || b->cf_base != next_cf)
         return false;
      if (!b->smooth && (b->perspective || (provoking != 0 && provoking != 2)))
         return false;
      if (b->slot == VARYING_SLOT_POS) {
         if (user_bindings || b->count != 1 || b->perspective || !b->smooth)
            return false;
         if (b->offset == 3) {
            if (i != 0 || has_rhw || has_z)
               return false;
            has_rhw = true;
         } else if (b->offset == 2) {
            if (has_z || !cf->reads_z)
               return false;
            has_z = true;
         } else {
            return false;
         }
      } else {
         const bool cull_slot = b->slot == VARYING_SLOT_CULL_PRIMITIVE ||
                                b->slot == VARYING_SLOT_CULL_PRIMITIVE + 1;
         const bool clip_slot = b->slot == VARYING_SLOT_CLIP_DIST0 ||
                                b->slot == VARYING_SLOT_CLIP_DIST1;
         if (b->slot == VARYING_SLOT_PRIMITIVE_ID) {
            if (linked_varyings->slots[VARYING_SLOT_PRIMITIVE_ID] || b->count != 1 ||
                b->offset != 0 || b->smooth || b->perspective)
               return false;
            ++user_bindings;
            next_cf += b->count;
            continue;
         }
         if (b->slot == VARYING_SLOT_PNTC) {
            if (b->offset != 0 || b->count > 2 || !b->smooth || (b->perspective && !has_rhw))
               return false;
            ++user_bindings;
            next_cf += b->count;
            continue;
         }
         const bool user_slot = (b->slot >= VARYING_SLOT_VAR0 && b->slot <= VARYING_SLOT_VAR31) ||
                                b->slot == VARYING_SLOT_LAYER || b->slot == VARYING_SLOT_VIEWPORT ||
                                clip_slot || cull_slot;
         if (!user_slot || (cull_slot && (b->perspective || !b->smooth)) ||
             (b->perspective && !has_rhw) || b->offset + b->count > uvs->components[b->slot])
            return false;
         ++user_bindings;
         unsigned slot = linked_varyings->slots[b->slot];
         if (slot && !b->smooth)
            slot += linked_varyings->flat_copy;
         if (slot < 4 || slot + b->offset + b->count > uvs->size)
            return false;
      }
      next_cf += b->count;
   }
   return (user_bindings || has_rhw || has_z) && has_z == cf->reads_z && next_cf == cf->nr_cf;
}

static enum agx_primitive
agx_primitive_of(enum agx_metal_primitive p)
{
   switch (p) {
   case AGX_METAL_PRIM_POINTS: return AGX_PRIMITIVE_POINTS;
   case AGX_METAL_PRIM_LINES: return AGX_PRIMITIVE_LINES;
   case AGX_METAL_PRIM_LINE_STRIP: return AGX_PRIMITIVE_LINE_STRIP;
   case AGX_METAL_PRIM_TRIANGLE_STRIP: return AGX_PRIMITIVE_TRIANGLE_STRIP;
   default: return AGX_PRIMITIVE_TRIANGLES;
   }
}

/* One draw. COMMAND: 0, or the GPU address of an indirect command buffer's
 * command (nir_air.h AIR_ICB_*, number INDEX in its buffer) that this draw
 * runs: D's state, the command's base vertex and instance, and in place of
 * the draw record a slot the GPU fills before the pass (icb_slots). */
static bool
pass_draw(struct agx_metal_pass *pass, const struct agx_metal_draw *d, uint64_t command,
          uint32_t index, const char **why)
{
   const struct agx_metal_render_pipeline *p = d->pipeline;
   const struct agx_metal_allocator *alloc = pass->alloc;
   const struct agx_metal_shader *vs = p->vs, *fs = p->fs;
   const struct agx_varyings_fs *cf = &p->linked_fs.cf;
   const unsigned W = pass->desc.width, H = pass->desc.height;

   if (pass->failed)
      REFUSE("the pass already failed");
   bool formats_match = (p->desc.depth_format != PIPE_FORMAT_NONE) == (pass->desc.depth.layout != NULL) &&
                        p->desc.stencil == (pass->desc.stencil.layout != NULL);
   for (unsigned rt = 0; rt < AGX_METAL_MAX_COLOUR_TARGETS; ++rt) {
      const enum pipe_format in_pass =
         pass->desc.colour[rt].layout ? pass->desc.colour[rt].format : PIPE_FORMAT_NONE;
      formats_match &= p->desc.colour_formats[rt] == in_pass;
   }
   if (!formats_match)
      REFUSE("the pipeline's attachment formats differ from the pass's");
   if (p->tib.nr_samples != pass->tib.nr_samples)
      REFUSE("the pipeline's sample count differs from the pass's");
   if (d->index_size && d->index_size != 2 && d->index_size != 4)
      REFUSE("index size");
   if (d->indirect && ((d->indirect & 3) || d->indirect >= (UINT64_C(1) << 48)))
      REFUSE("indirect arguments misaligned or out of range");
   if (!d->indirect && !command && !d->instance_count)
      return true; /* nothing to draw */
   if (!d->indirect && !command && (d->index_size ? d->index_count : d->vertex_count) == 0)
      return true;

   /* the uniform ranges: hk_g17p_graphics_uniform_ranges
    * (hk_cmd_buffer.c:2666-2973); the argument table stands where hk has
    * its root (2922-2933) */
   struct agx3_ioto_uniform_range vs_ranges[8], fs_ranges[8];
   size_t vs_count = 0, fs_count = 0;
   uint64_t heaps_va = 0;
   if (vs->indexed || fs->indexed) {
      const uint64_t heaps[2] = {d->texture_heap, d->sampler_heap};
      heaps_va = alloc_upload(alloc, AGX_METAL_MEM_DATA, heaps, sizeof(heaps), 8);
      if (!heaps_va)
         REFUSE("out of memory");
   }
   if (vs->indexed) /* 2906-2920 */
      vs_ranges[vs_count++] = (struct agx3_ioto_uniform_range){
         AGX_METAL_TEXTURE_HEAP_UNIFORM, 8, heaps_va};
   if (fs->indexed)
      fs_ranges[fs_count++] = (struct agx3_ioto_uniform_range){
         AGX_METAL_TEXTURE_HEAP_UNIFORM, 8, heaps_va};
   if (p->nr_slots) {
      /* each slot's base and clamp (hk_cmd_draw.c:11190-11240,
       * agx_calculate_vbo_clamp), published at the vertex ABI
       * (hk_cmd_buffer.c:2697-2725) */
      uint64_t bases[AGX_MAX_VBUFS];
      uint32_t clamps[AGX_MAX_VBUFS];
      for (unsigned slot = 0; slot < p->nr_slots; ++slot) {
         const struct agx_metal_vertex_attribute *attr =
            &p->desc.attributes[p->slot_attribute[slot]];
         const struct agx_metal_vertex_layout *layout = &p->desc.layouts[attr->buffer];
         const uint64_t buffer = d->vertex_buffer[attr->buffer];
         if (!buffer) {
            bases[slot] = AGX_ZERO_PAGE_ADDRESS;
            clamps[slot] = 0;
            continue;
         }
         clamps[slot] = agx_calculate_vbo_clamp(buffer, attr->format,
                                                d->vertex_buffer_size[attr->buffer],
                                                layout->stride, attr->offset, &bases[slot]);
      }
      vs_ranges[vs_count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = AGX_METAL_VERTEX_UNIFORM_BASE + AGX_ABI_VUNI_VBO_BASE(0),
         .size_halfs = 4 * p->nr_slots,
         .address = alloc_upload(alloc, AGX_METAL_MEM_DATA, bases, 8 * p->nr_slots, 8),
      };
      vs_ranges[vs_count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = AGX_METAL_VERTEX_UNIFORM_BASE + AGX_ABI_VUNI_VBO_CLAMP(p->nr_slots, 0),
         .size_halfs = 2 * p->nr_slots,
         .address = alloc_upload(alloc, AGX_METAL_MEM_DATA, clamps, 4 * p->nr_slots, 4),
      };
   }
   if (p->linked_vs.uses_base_param) {
      /* 2731-2739, hk_cmd_draw.c:11291-11310: {first vertex, first instance};
       * an indirect draw's are its arguments' last two words, which the
       * vertex program loads when it runs */
      const uint32_t params[] = {d->index_size ? (uint32_t)d->base_vertex : d->vertex_start,
                                 d->base_instance};
      const uint64_t address = command ? command + AIR_ICB_FIRST_OFFSET
                               : !d->indirect ? alloc_upload(alloc, AGX_METAL_MEM_DATA, params, sizeof(params), 4)
                               : d->index_size ? d->indirect + offsetof(struct mtl_draw_indexed_indirect, baseVertex)
                                               : d->indirect + offsetof(struct mtl_draw_indirect, vertexStart);
      vs_ranges[vs_count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = AGX_METAL_VERTEX_UNIFORM_BASE + AGX_ABI_VUNI_FIRST_VERTEX(p->nr_slots),
         .size_halfs = 4,
         .address = address,
      };
   }
   if (vs->part.info.uses_draw_id) {
      const uint32_t draw_id = 0; /* Metal has no multi-draw: always 0 */
      vs_ranges[vs_count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = AGX_METAL_VERTEX_UNIFORM_BASE + AGX_ABI_VUNI_DRAW_ID(p->nr_slots),
         .size_halfs = 2,
         .address = alloc_upload(alloc, AGX_METAL_MEM_DATA, &draw_id, sizeof(draw_id), 4),
      };
   }
   const uint64_t vs_table_ptr =
      alloc_upload(alloc, AGX_METAL_MEM_DATA, &d->vs_table, 8, 8);
   const uint64_t fs_table_ptr =
      alloc_upload(alloc, AGX_METAL_MEM_DATA, &d->fs_table, 8, 8);
   vs_ranges[vs_count++] = (struct agx3_ioto_uniform_range){vs->table_uniform, 4, vs_table_ptr};
   fs_ranges[fs_count++] = (struct agx3_ioto_uniform_range){fs->table_uniform, 4, fs_table_ptr};
   if (p->uses_blend_constant) {
      /* hk_cmd_buffer.c:2778-2794, hk_agx3_g17p_fragment_blend_constants_range */
      fs_ranges[fs_count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = p->blend_constant_base,
         .size_halfs = 8,
         .address = alloc_upload(alloc, AGX_METAL_MEM_DATA, d->blend_constant,
                                 sizeof(d->blend_constant), 4),
      };
   }
   for (unsigned i = 0; i < vs_count; ++i) {
      if (!vs_ranges[i].address)
         REFUSE("out of memory");
   }
   for (unsigned i = 0; i < fs_count; ++i) {
      if (!fs_ranges[i].address)
         REFUSE("out of memory");
   }

   uint64_t vertex_program, fragment_program;
   if (!build_graphics_program(pass, &p->linked_vs, vs, p->vs_code->va->addr, false, &p->tib,
                               vs_ranges, vs_count, &vertex_program, why) ||
       !build_graphics_program(pass, &p->linked_fs, fs, p->fs_code->va->addr, true, &p->tib,
                               fs_ranges, fs_count, &fragment_program, why))
      goto fail;

   /* the vertex state: hk_agx3_publish_vertex_state (hk_cmd_draw.c:10839-
    * 10982), the active context selector (hk_cmd_buffer.c:4407-4413) */
   if ((vertex_program & 0x3f) || vertex_program >= (UINT64_C(1) << 48))
      REFUSE("vertex program address");
   struct agx_vdm_state_update_draw_info info = {
      .source_layout = AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT,
      /* 10855-10860 */
      .draw_path = d->indirect ? (d->index_size ? AGX_VDM_STATE_UPDATE_DRAW_INDIRECT_INDEXED
                                                : AGX_VDM_STATE_UPDATE_DRAW_INDIRECT_NONINDEXED)
                               : (d->index_size ? AGX_VDM_STATE_UPDATE_DRAW_DIRECT_INDEXED
                                                : AGX_VDM_STATE_UPDATE_DRAW_DIRECT_NONINDEXED),
      .rasterization_enabled = true,
      .raw_provoking_selector = p->provoking,
      .template_info = p->vprogram.template_info,
   };
   info.template_info.pipeline = vertex_program;
   info.template_info.raw_vs_output_flag_6 = p->generate_primitive_id;
   info.template_info.raw_vs_output_count_1_extra = p->generate_primitive_id;
   info.template_info.raw_active_context_selector = UINT32_MAX;
   struct agx_vdm_state_update encoded;
   if (!agx_vdm_state_update_draw_pack(CHIP, &info, &encoded))
      REFUSE("vertex state update refused");
   util_dynarray_append_array(&pass->vdm, uint8_t, encoded.bytes, encoded.length);

   /* the viewport and scissor: hk_flush_vp_state (hk_cmd_draw.c:8031-8175),
    * hk_emit_hal300_vp_state (7897-8002). Metal's viewport (origin top-left,
    * NDC y up) is Vulkan's with y at the bottom and a negative height. */
   const float vp_x = d->viewport[0], vp_y = d->viewport[1] + d->viewport[3];
   const float vp_w = d->viewport[2], vp_h = -d->viewport[3];
   const float vp_min_z = d->viewport[4], vp_max_z = d->viewport[5];
   int minx = MIN2(vp_x, vp_x + vp_w), miny = MIN2(vp_y, vp_y + vp_h);
   int maxx = MAX2(vp_x, vp_x + vp_w), maxy = MAX2(vp_y, vp_y + vp_h);
   minx = CLAMP(minx, 0, (int)W); maxx = CLAMP(maxx, 0, (int)W); /* 8087-8092 */
   miny = CLAMP(miny, 0, (int)H); maxy = CLAMP(maxy, 0, (int)H);
   if (d->scissor[2]) { /* 8094-8102 */
      minx = MAX2(minx, (int)d->scissor[0]);
      miny = MAX2(miny, (int)d->scissor[1]);
      maxx = MIN2(maxx, (int)(d->scissor[0] + d->scissor[2]));
      maxy = MIN2(maxy, (int)(d->scissor[1] + d->scissor[3]));
   }
   minx = MIN2(minx, maxx); /* 8104-8110 */
   miny = MIN2(miny, maxy);
   const struct agx_ppp_hal300_scissor_record_fields sfields = { /* 8128-8144 */
      .max_x = maxx, .min_x = minx, .max_y = maxy, .min_y = miny,
      .min_z_raw = fui(MIN2(vp_min_z, vp_max_z)), .max_z_raw = fui(MAX2(vp_min_z, vp_max_z)),
   };
   struct agx_ppp_hal300_scissor_record srec;
   const struct agx_ppp_hal300_depth_bias_record_fields bfields = {0};
   struct agx_ppp_hal300_depth_bias_record brec;
   if (!agx_ppp_hal300_scissor_record_pack(CHIP, &sfields, &srec) ||
       !agx_ppp_hal300_depth_bias_record_pack(CHIP, &bfields, &brec))
      REFUSE("scissor/depth bias record");
   util_dynarray_append_array(&pass->scissors, uint8_t, srec.bytes,
                              AGX_PPP_HAL300_SCISSOR_RECORD_LENGTH);
   util_dynarray_append_array(&pass->depth_biases, uint8_t, brec.bytes,
                              AGX_PPP_HAL300_DEPTH_BIAS_RECORD_LENGTH);
   const uint64_t scissor_base = alloc_upload(alloc, AGX_METAL_MEM_DATA, srec.bytes,
                                              AGX_PPP_HAL300_SCISSOR_RECORD_LENGTH, 64);
   const uint64_t depth_bias_base = alloc_upload(alloc, AGX_METAL_MEM_DATA, brec.bytes,
                                                 AGX_PPP_HAL300_DEPTH_BIAS_RECORD_LENGTH, 64);
   struct agx_ppp_hal300_depth_bias_scissor_bases bases;
   const struct agx_ppp_hal300_depth_bias_scissor_bases_fields base_fields = {
      .depth_bias_base = depth_bias_base, .scissor_base = scissor_base};
   if (!scissor_base || !depth_bias_base ||
       !agx_ppp_hal300_depth_bias_scissor_bases_pack(CHIP, &base_fields, &bases))
      REFUSE("scissor bases");
   struct agx_ppp_viewport_payload_fields vfields = {.viewport_count = 1};
   uint8_t region_clip[AGX_REGION_CLIP_LENGTH];
   agx_pack(region_clip, REGION_CLIP, cfg) { /* 7949-7955 */
      cfg.enable = true;
      cfg.min_x = minx / 32;
      cfg.min_y = miny / 32;
      cfg.max_x = DIV_ROUND_UP(MAX2(maxx, 1), 32);
      cfg.max_y = DIV_ROUND_UP(MAX2(maxy, 1), 32);
   }
   memcpy(&vfields.region_clip_raw[0], region_clip, sizeof(region_clip));
   vfields.viewports[0] = (struct agx_ppp_viewport_transform_raw){ /* 7960-7968 */
      .translate_x = fui(vp_x + 0.5f * vp_w),
      .scale_x = fui(vp_w * 0.5f),
      .translate_y = fui(vp_y + 0.5f * vp_h),
      .scale_y = fui(vp_h * 0.5f),
      .translate_z = fui(vp_min_z),
      .scale_z = fui(vp_max_z - vp_min_z),
   };
   uint8_t viewport_control[AGX_VIEWPORT_CONTROL_LENGTH];
   agx_pack(viewport_control, VIEWPORT_CONTROL, cfg)
      ;
   memcpy(&vfields.viewport_control_raw, viewport_control, sizeof(viewport_control));
   struct agx_ppp_viewport_payload_core viewport;
   if (!agx_ppp_viewport_payload_core_pack(CHIP, &vfields, &viewport) ||
       !emit_ppp(pass, viewport.bytes, viewport.length, why) || /* 7994-7995 */
       !emit_ppp(pass, bases.bytes, bases.length, why))
      goto fail;

   /* the graphics core: hk_flush_ppp_state's M5 branch (hk_cmd_draw.c:
    * 9397-9834) */
   const struct agx_unlinked_uvs_layout *uvs = &vs->uvs;
   const uint64_t varyings = p->varyings_bo ? p->varyings_bo->va->addr : 0;
   const bool psiz = uvs->group_offs[UVS_LAYER_VIEWPORT] == uvs->group_offs[UVS_PSIZ] + 1;
   const unsigned clip_words = uvs->size >= uvs->group_offs[UVS_CLIP_DIST]
      ? uvs->size - uvs->group_offs[UVS_CLIP_DIST] : 0;
   const unsigned components = uvs->user_size;
   const bool layer_word =
      uvs->group_offs[UVS_CLIP_DIST] == uvs->group_offs[UVS_LAYER_VIEWPORT] + 1;
   const bool vertex_layout = components <= 124 && uvs->size <= 128 && /* 9419-9429 */
      clip_words <= 8 && uvs->group_offs[UVS_POSITION] == 0 &&
      uvs->group_offs[UVS_VARYINGS] == 4 && uvs->group_offs[UVS_PSIZ] == 4 + components &&
      uvs->group_offs[UVS_LAYER_VIEWPORT] == 4 + components + psiz &&
      uvs->group_offs[UVS_CLIP_DIST] == 4 + components + psiz + layer_word &&
      uvs->size == 4 + components + psiz + layer_word + clip_words &&
      uvs->osel.opaque[0] == ((psiz ? 0x40000 : 0) | (layer_word ? 0x180000 : 0) |
                              ((UINT32_C(1) << clip_words) - 1));
   const struct agx_varyings_vs *lv = &p->linked_varyings;
   const bool smooth_ok = smooth_varyings_supported(cf, uvs, lv, p->provoking);
   const struct agx_cf_binding *color =
      cf->nr_bindings >= 1 && cf->nr_bindings <= 3 ? &cf->bindings[cf->nr_bindings - 1] : NULL;
   bool color_varying = vertex_layout && components <= 8 && components && color && /* 9434-9460 */
      color->slot != VARYING_SLOT_POS && varyings && smooth_ok &&
      lv->counts_16.opaque[0] == 0 &&
      lv->counts_32.opaque[0] == (components << (!color->smooth ? 8 : color->perspective ? 0 : 16));
   unsigned coefficient_count = 0;
   if (color_varying) {
      for (unsigned i = 0; i < cf->nr_bindings; ++i) {
         const struct agx_cf_binding *b = &cf->bindings[i];
         coefficient_count += b->count;
         if (b->slot == VARYING_SLOT_POS) {
            color_varying &= b->count == 1 && b->smooth && !b->perspective &&
               ((b->offset == 3 && i == 0) || (b->offset == 2 && cf->reads_z));
         } else {
            color_varying &= b->slot < ARRAY_SIZE(uvs->components) && b->count &&
               b->offset + b->count <= uvs->components[b->slot] &&
               b->smooth == color->smooth && b->perspective == color->perspective;
         }
      }
      color_varying &= coefficient_count == cf->nr_cf &&
         (!color->perspective || (cf->nr_bindings >= 2 && cf->bindings[0].slot == VARYING_SLOT_POS &&
                                  cf->bindings[0].offset == 3));
   }
   bool general_varyings = vertex_layout && cf->nr_bindings && varyings && /* 9464-9484 */
      smooth_ok && lv->counts_16.opaque[0] == 0;
   for (unsigned i = 0; general_varyings && i < cf->nr_bindings; ++i) {
      const struct agx_cf_binding *b = &cf->bindings[i];
      const bool user = (b->slot >= VARYING_SLOT_VAR0 && b->slot <= VARYING_SLOT_VAR31) ||
         b->slot == VARYING_SLOT_LAYER || b->slot == VARYING_SLOT_VIEWPORT ||
         b->slot == VARYING_SLOT_CLIP_DIST0 || b->slot == VARYING_SLOT_CLIP_DIST1 ||
         b->slot == VARYING_SLOT_CULL_PRIMITIVE || b->slot == VARYING_SLOT_CULL_PRIMITIVE + 1;
      general_varyings &= b->slot == VARYING_SLOT_POS || user ||
         b->slot == VARYING_SLOT_PNTC || b->slot == VARYING_SLOT_PRIMITIVE_ID;
   }
   const bool no_varyings = vertex_layout && !cf->nr_bindings && !cf->nr_cf && /* 9485-9486 */
      !cf->reads_z && !varyings;
   const bool reads_rhw =
      cf->nr_bindings && cf->bindings[0].slot == VARYING_SLOT_POS && cf->bindings[0].offset == 3;
   bool system_varyings = vertex_layout && cf->nr_bindings && varyings && /* 9490-9517 */
      lv->counts_32.opaque[0] == 0 && lv->counts_16.opaque[0] == 0;
   if (system_varyings) {
      unsigned position_mask = 0;
      for (unsigned i = 0; i < cf->nr_bindings; ++i) {
         const struct agx_cf_binding *b = &cf->bindings[i];
         if (b->slot != VARYING_SLOT_POS || b->count != 1 || !b->smooth || b->perspective ||
             b->cf_base != i || (b->offset != 2 && b->offset != 3) ||
             (b->offset == 3 && i != 0) || (position_mask & (1u << b->offset))) {
            system_varyings = false;
            break;
         }
         position_mask |= 1u << b->offset;
      }
      system_varyings &= cf->nr_cf == cf->nr_bindings &&
         ((position_mask & (1u << 2)) != 0) == cf->reads_z;
   }
   const unsigned fragment_pass = p->linked_fs.fragment_control.opaque[0] >> 29;
   if ((!no_varyings && !system_varyings && !color_varying && !general_varyings) ||
       fragment_pass > AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH) /* 9601-9672 */
      REFUSE("draw outside hk's native M5 PPP profile");

   struct agx_ppp_hal300_graphics_fields fields;
   memset(&fields, 0, sizeof(fields)); /* 9688-9774 */
   fields.flat_shading_vertex = p->provoking;
   fields.viewport_count = 1;
   fields.general_varyings = general_varyings;
   fields.cf_register_count = cf->nr_cf;
   fields.varying_counts_32 = lv->counts_32.opaque[0];
   fields.varying_counts_16 = lv->counts_16.opaque[0];
   fields.output_select = uvs->osel.opaque[0] | p->linked_fs.osel.opaque[0];
   fields.uvs_words = uvs->size;
   fields.fragment_program = fragment_program;
   fields.varying_table = varyings;
   fields.cf_binding_count = cf->nr_bindings;
   fields.no_color_attachment = !tib_has_colour(&pass->tib); /* 9716 */
   fields.no_color_writes = p->linked_fs.g17p_colour_classes == 0;
   fields.scissor_enable = true;
   fields.depth_bias_enable = false;
   fields.depth_clip_disable = false; /* my choice: Metal's default, clip */
   fields.polygon_mode = d->wireframe ? AGX_POLYGON_MODE_LINE : AGX_POLYGON_MODE_FILL;
   fields.primitive_msaa = false;
   fields.line_width = agx_pack_line_width(1.0f);
   fields.rasterizer_discard = false;
   /* 9730: VkCullModeFlags, FRONT 1, BACK 2 */
   fields.cull_mode = d->cull == AGX_METAL_CULL_FRONT ? 1 : d->cull == AGX_METAL_CULL_BACK ? 2 : 0;
   fields.front_face_ccw = d->front_ccw;
   fields.point_size_output = psiz;
   fields.layer_output = layer_word;
   fields.clip_distance_words = clip_words;
   fields.needs_primitive_id = p->generate_primitive_id;
   fields.object_type = d->primitive == AGX_METAL_PRIM_POINTS ? AGX_PPP_HAL300_POINTS
                        : d->primitive == AGX_METAL_PRIM_LINES ||
                              d->primitive == AGX_METAL_PRIM_LINE_STRIP
                           ? AGX_PPP_HAL300_LINES
                           : AGX_PPP_HAL300_TRIANGLES; /* 9737-9741 */
   fields.vertex_varying_components = components;
   fields.fragment_varying_components = color_varying ? components : 0;
   fields.interpolation = !color_varying || color->perspective ? AGX_PPP_HAL300_SMOOTH
                          : color->smooth ? AGX_PPP_HAL300_LINEAR
                                          : AGX_PPP_HAL300_FLAT;
   fields.fragment_pass = fragment_pass;
   fields.tag_write_disable = (p->linked_fs.fragment_control.opaque[0] & BITFIELD_BIT(21)) != 0;
   fields.disable_tri_merging = (p->linked_fs.fragment_control.opaque[0] & BITFIELD_BIT(26)) != 0;
   fields.fragment_writes_depth = fs->epilog.write_z;
   /* hk takes writes_memory from the NIR (hk_shader.c:5024); not exported:
    * my choice, false */
   fields.fragment_depth_mode = agx_ppp_fragment_depth_mode(
      agx_translate_depth_layout(fs->part.info.depth_layout),
      fs->part.info.early_fragment_tests, false);
   fields.fragment_reads_depth = cf->reads_z;
   fields.fragment_reads_reciprocal_w = reads_rhw;
   /* 9528-9532, 9763-9765: pipe_compare_func = AGX_ZS_FUNC (both Vulkan's
    * order) */
   const bool depth_active = pass->desc.depth.layout && d->depth.enable;
   fields.depth_active = depth_active;
   fields.depth_compare = depth_active ? d->depth.compare : 0;
   fields.depth_write = depth_active && d->depth.write;
   /* 9533-9544, 9766-9772: the stencil test with a stencil attachment
    * (hk_stencil_test_enabled), S8's eight mask and reference bits */
   const bool stencil_active = pass->desc.stencil.layout && d->stencil.enable;
   fields.stencil_active = stencil_active;
   fields.front_stencil_reference = stencil_active ? d->stencil.front.reference : 0;
   fields.back_stencil_reference = stencil_active ? d->stencil.back.reference : 0;
   fields.front_stencil = stencil_active ? stencil_face(&d->stencil.front) : stencil_face_disabled();
   fields.back_stencil = stencil_active ? stencil_face(&d->stencil.back) : stencil_face_disabled();
   /* 9773-9774: the occlusion mode and the slot of the render's table
    * (isp_oclqry_base) the samples count into */
   if (d->visibility != AGX_METAL_VISIBILITY_NONE) {
      if (d->visibility_slot >= AGX_METAL_MAX_VISIBILITY_SLOTS)
         REFUSE("visibility result offset past the hardware's slots");
      fields.visibility_mode = d->visibility == AGX_METAL_VISIBILITY_COUNTING
                                  ? AGX_VISIBILITY_MODE_COUNTING
                                  : AGX_VISIBILITY_MODE_BOOLEAN;
      fields.visibility_index = d->visibility_slot;
   }
   struct agx_ppp_hal300_graphics_core state;
   if (!agx_ppp_hal300_graphics_core_pack(CHIP, &fields, &state))
      REFUSE("HAL300 graphics core refused");
   const char *dump = getenv("AGX_METAL_DUMP_VDM");
   if (dump && *dump == '1') {
      fprintf(stderr, "agx_metal: graphics core:");
      for (unsigned i = 0; i + 4 <= sizeof(state.bytes); i += 4) {
         uint32_t w;
         memcpy(&w, state.bytes + i, 4);
         fprintf(stderr, "%s%08x", i % 32 ? " " : "\n  ", w);
      }
      fprintf(stderr, "\n");
   }
   const uint64_t upload =
      alloc_upload(alloc, AGX_METAL_MEM_DATA, state.bytes, sizeof(state.bytes), 64);
   if (!upload)
      REFUSE("out of memory");
   for (unsigned i = 0; i < AGX_PPP_HAL300_GRAPHICS_RECORDS; ++i) { /* 9811-9827 */
      uint8_t record[AGX_PPP_STATE_LENGTH];
      uint8_t *out = record;
      if (!hk_ppp_emit_state(CHIP, &out, upload + state.offsets[i], state.lengths[i]))
         REFUSE("graphics core PPP record");
      util_dynarray_append_array(&pass->vdm, uint8_t, record, (size_t)(out - record));
   }

   /* the draw: hk_draw_impl (hk_cmd_draw.c:13077-13121); an indirect one as
    * hk_draw_indirect_inner / hk_draw_indexed_indirect_inner make it
    * (13966, 14082-14084), the index buffer range the bound one */
   const enum agx_index_size index_size =
      d->index_size == 2 ? AGX_INDEX_SIZE_U16 : AGX_INDEX_SIZE_U32;
   struct agx_draw draw;
   if (d->indirect && d->index_size) {
      draw = agx_draw_indexed_indirect(d->indirect, d->index_buffer, d->index_buffer_size,
                                       index_size, false);
   } else if (d->indirect) {
      draw = agx_draw_indirect(d->indirect);
   } else {
      draw = (struct agx_draw){
         .b = agx_3d(d->index_size ? d->index_count : d->vertex_count, d->instance_count, 1),
         .start = d->index_size ? 0 : d->vertex_start,
         .start_instance = d->base_instance,
      };
      if (d->index_size) {
         draw.indexed = true;
         draw.index_size = index_size;
         draw.index_buffer = d->index_buffer;
         draw.index_buffer_range_B = d->index_buffer_size;
         draw.index_bias = d->base_vertex;
      }
   }
   const enum agx_chip record_chip = agx_vdm_index_list_record_chip(CHIP);
   const enum agx_primitive topology = agx_primitive_of(d->primitive);
   if (!command && !agx_vdm_draw_supported(record_chip, draw, topology))
      REFUSE("draw record refused");
   /* the restart index an indexed indirect packet's own state update
    * carries: hk_draw_restart_index without restart (8302-8311); a direct
    * record has none */
   const uint32_t restart_index = draw.indexed ? agx_primitive_restart_index(draw.index_size) : 0;
   if (command) {
      /* an indirect command buffer's command: its slot, zero until
       * libagx_metal_icb_patch fills it (agx_metal_pass_end) */
      const struct icb_slot slot = {pass->vdm.size, index, command};
      util_dynarray_append(&pass->icb_slots, slot);
      uint8_t *zero = util_dynarray_grow(&pass->vdm, uint8_t, libagx_metal_icb_slot_size(record_chip));
      if (!zero)
         REFUSE("out of memory");
      memset(zero, 0, libagx_metal_icb_slot_size(record_chip));
   } else {
      uint32_t words[32];
      uint32_t *end = agx_vdm_draw(words, record_chip, draw, topology, restart_index);
      util_dynarray_append_array(&pass->vdm, uint8_t, words,
                                 (size_t)((uint8_t *)end - (uint8_t *)words));
   }

   /* the render resources: hk_m5_note_render_resources (1750-1854) */
   pass->vs_resources.stage = 0;
   pass->vs_resources.primary_bytes = MAX3(pass->vs_resources.primary_bytes,
      p->linked_vs.scratch_size, p->linked_vs.agx3_spectpr_scratch_size);
   pass->vs_resources.secondary_bytes = MAX2(pass->vs_resources.secondary_bytes, /* 1714-1727 */
      (p->linked_vs.g17p_compiler_d_valid ? p->linked_vs.g17p_compiler_d : p->linked_vs.nr_gprs) * 2);
   pass->fs_resources.stage = 1;
   pass->fs_resources.primary_bytes = MAX3(pass->fs_resources.primary_bytes,
      p->linked_fs.scratch_size, p->linked_fs.agx3_spectpr_scratch_size);
   pass->draws++;
   if (d->indirect || command) {
      /* the count is the GPU's (hk_g17p_emit_indirect_record, 13814-13815) */
      pass->primitive_bound = UINT64_MAX;
      return true;
   }
   const uint64_t n = d->index_size ? d->index_count : d->vertex_count;
   const uint64_t prims = d->primitive == AGX_METAL_PRIM_POINTS ? n
                          : d->primitive == AGX_METAL_PRIM_LINES ? n / 2
                          : d->primitive == AGX_METAL_PRIM_LINE_STRIP ? (n ? n - 1 : 0)
                          : d->primitive == AGX_METAL_PRIM_TRIANGLE_STRIP ? (n >= 2 ? n - 2 : 0)
                                                                          : n / 3;
   const uint64_t draw_prims = prims * d->instance_count; /* both under 2^32 */
   pass->primitive_bound = draw_prims > UINT64_MAX - pass->primitive_bound
                              ? UINT64_MAX : pass->primitive_bound + draw_prims;
   return true;

fail:
   pass->failed = true;
   return false;
}

bool
agx_metal_pass_draw(struct agx_metal_pass *pass, const struct agx_metal_draw *d,
                    const char **why)
{
   return pass_draw(pass, d, 0, 0, why);
}

bool
agx_metal_pass_execute(struct agx_metal_pass *pass, const struct agx_metal_draw *d,
                       uint64_t commands, uint32_t first, uint32_t count, uint64_t range,
                       const char **why)
{
   if (pass->failed)
      REFUSE("the pass already failed");
   if (!commands || (commands & 7) || (range & 3) || d->indirect)
      REFUSE("indirect command buffer misaligned, or an indirect draw's state");
   const struct icb_exec exec = {
      .first_slot = util_dynarray_num_elements(&pass->icb_slots, struct icb_slot),
      .nr_slots = count,
      .range = range,
      .object_class = d->primitive == AGX_METAL_PRIM_POINTS ? 0
                      : d->primitive == AGX_METAL_PRIM_LINES ||
                              d->primitive == AGX_METAL_PRIM_LINE_STRIP
                         ? 1
                         : 2,
   };
   for (uint32_t i = 0; i < count; i++) {
      const uint64_t index = (uint64_t)first + i;
      if (index > UINT32_MAX)
         REFUSE("command index out of range");
      if (!pass_draw(pass, d, commands + index * AIR_ICB_COMMAND_SIZE, (uint32_t)index, why))
         return false;
   }
   if (count)
      util_dynarray_append(&pass->icb_execs, exec);
   return true;

fail:
   pass->failed = true;
   return false;
}

/* hk_dispatch_precomp_m5 (hk_cmd_dispatch.c:1645-1790): the arguments at
 * the precompiled ABI's uniforms, rodata, the state-loader program, a
 * direct launch of global threads (agx_metal_render.h) */
bool
agx_metal_precomp_append(struct agx_metal_render_context *ctx, unsigned idx,
                         const uint32_t threads[3], const void *data, size_t data_size,
                         const struct agx_metal_allocator *alloc, void *cdm, size_t capacity,
                         size_t *length, struct agx_metal_compute_resources *resources,
                         const char **why)
{
   struct agx_precompiled_shader *prog =
      idx < LIBAGX_NUM_PROGRAMS ? agx_get_precompiled(&ctx->bg_eot, idx) : NULL;
   if (!prog || !prog->bo || !prog->info.main_size || !prog->info.nr_gprs ||
       prog->info.nr_preamble_gprs || prog->info.printf_uniform || prog->info.agx3_tps_size ||
       prog->info.local_size || !prog->info.agx3_staging_known ||
       (prog->info.rodata.size_16 && !prog->rodata_offset) ||
       !prog->b.workgroup.x || !prog->b.workgroup.y || !prog->b.workgroup.z ||
       !threads[0] || !threads[1] || !threads[2] || data_size == 0 || data_size > 4096)
      REFUSE("a precompiled kernel this launch does not handle");

   /* hk_agx3_g17p_precompiled_data_layout: whole dwords */
   const uint32_t upload_B = ALIGN_POT((uint32_t)data_size, 4);
   void *args_cpu;
   const uint64_t args = alloc->alloc(alloc->ctx, AGX_METAL_MEM_DATA, upload_B, 4, &args_cpu);
   void *program_cpu;
   const uint64_t program_va = alloc->alloc(alloc->ctx, AGX_METAL_MEM_PROGRAM,
                                            AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE,
                                            AGX_IOTO_PROGRAM_ALIGNMENT, &program_cpu);
   if (!args || !program_va)
      REFUSE("out of memory");
   memset(args_cpu, 0, upload_B);
   memcpy(args_cpu, data, data_size);
   struct agx3_ioto_uniform_range ranges[2] = {{
      .start_halfs = AGX_ABI_AGX3_PRECOMP_ARG_HALFS,
      .size_halfs = upload_B / 2,
      .address = args,
   }};
   unsigned nr_ranges = 1;
   if (prog->info.rodata.size_16) {
      ranges[nr_ranges++] = (struct agx3_ioto_uniform_range){
         .start_halfs = prog->info.rodata.base_uniform,
         .size_halfs = prog->info.rodata.size_16,
         .address = prog->ptr + prog->rodata_offset,
      };
   }
   size_t bound;
   if (!agx3_g17g_graphics_program_bound(CHIP, ranges, nr_ranges, &bound) ||
       bound > AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE)
      REFUSE("the precompiled kernel's state-loader program");
   const uint64_t shader_va = prog->ptr + prog->entry_offset;
   const struct agx3_g17p_graphics_program_desc desc = {
      .program_va = program_va,
      .shader_va = shader_va,
      .uniform_ranges = ranges,
      .uniform_range_count = nr_ranges,
      .shader_binary_size = prog->info.main_size,
      .scratch_size = 0,
      .nr_gprs = prog->info.nr_gprs,
      .compiler_d_valid = prog->info.agx3_staging_known,
      .compiler_d = (uint32_t)prog->info.agx3_staging_halfs * 2,
      .threadgroup_memory_size_B = 0,
   };
   struct agx3_g17p_graphics_program program;
   struct agx3_g17p_native_compute_program_desc launch_desc = {
      .program_va = program_va,
      .shader_va = shader_va,
   };
   struct agx3_compute_program launch;
   if (!agx3_g17g_compute_program_generate(CHIP, &desc, &program) ||
       !agx3_cdm_direct_template_sources_compute(false, false, false,
                                                 &launch_desc.launch_sources) ||
       !agx3_m5_native_compute_program_bind(CHIP, &launch_desc, &launch))
      REFUSE("the precompiled kernel's launch");
   memcpy(program_cpu, program.bytes, program.length);

   const uint32_t local[3] = {prog->b.workgroup.x, prog->b.workgroup.y, prog->b.workgroup.z};
   struct agx3_compute_direct_grid grid = {
      .source = AGX3_CDM_DIRECT_GRID_GLOBAL_THREADS,
      .local_size = {local[0], local[1], local[2]},
   };
   /* the exact thread count, as hk (its grid.count): the launch runs a
    * partial last workgroup of global threads (libagx_copy_uint4 and its
    * kin have no bounds check) */
   for (unsigned i = 0; i < 3; i++)
      grid.size[i] = threads[i];
   grid.dimensions = grid.size[2] != 1 || local[2] != 1   ? 3
                     : grid.size[1] != 1 || local[1] != 1 ? 2
                                                          : 1;
   struct agx3_compute_dispatch_sink sink = {
      .data = (uint8_t *)cdm + *length,
      .capacity = capacity - *length,
   };
   if (*length > capacity || !agx3_m5_native_compute_dispatch_append(&launch, &grid, 5, &sink))
      REFUSE("the precompiled kernel's CDM launch");
   *length += sink.length;
   *resources = (struct agx_metal_compute_resources){.threads = local[0] * local[1] * local[2]};
   return true;

fail:
   return false;
}

/* The pre-pass of a pass that executes indirect command buffers: one
 * libagx_metal_icb_patch launch per execution, filling its slots in the
 * uploaded stream at VDM, in a CDM stream of its own (OUT's pre_*), with the
 * status word the kernel reports skipped commands in. */
static bool
icb_prepass(struct agx_metal_pass *pass, uint64_t vdm, struct agx_metal_command *out,
            const char **why)
{
   const struct agx_metal_allocator *alloc = pass->alloc;
   const enum agx_chip record_chip = agx_vdm_index_list_record_chip(CHIP);
   const unsigned slot_size = libagx_metal_icb_slot_size(record_chip);
   const unsigned nr_slots = util_dynarray_num_elements(&pass->icb_slots, struct icb_slot);
   const unsigned nr_execs = util_dynarray_num_elements(&pass->icb_execs, struct icb_exec);

   struct libagx_metal_icb_slot *slots = calloc(nr_slots, sizeof(*slots));
   if (!slots)
      REFUSE("out of memory");
   for (unsigned i = 0; i < nr_slots; i++) {
      const struct icb_slot *s = util_dynarray_element(&pass->icb_slots, struct icb_slot, i);
      slots[i] = (struct libagx_metal_icb_slot){
         .vdm = vdm + s->vdm_offset, .command = s->command, .index = s->index};
      if (!agx_m5_vdm_compact(vdm + s->vdm_offset + slot_size, &slots[i].empty_draw_jump)) {
         free(slots);
         REFUSE("the VDM stream is outside the M5 driver window");
      }
   }
   const uint64_t slots_va = alloc_upload(alloc, AGX_METAL_MEM_DATA, slots,
                                          nr_slots * sizeof(*slots), 8);
   free(slots);
   void *status_cpu;
   const uint64_t status = alloc->alloc(alloc->ctx, AGX_METAL_MEM_DATA, 4, 4, &status_cpu);
   void *cdm_cpu;
   const size_t capacity = nr_execs * AGX_METAL_LAUNCH_CDM_SIZE + AGX_METAL_CDM_TERMINATE_SIZE;
   const uint64_t cdm = alloc->alloc(alloc->ctx, AGX_METAL_MEM_DATA, capacity, 4096, &cdm_cpu);
   out->pre_resources = calloc(nr_execs, sizeof(*out->pre_resources));
   if (!slots_va || !status || !cdm || !out->pre_resources)
      REFUSE("out of memory");
   memset(status_cpu, 0, 4);

   size_t length = 0;
   for (unsigned e = 0; e < nr_execs; e++) {
      const struct icb_exec *x = util_dynarray_element(&pass->icb_execs, struct icb_exec, e);
      const struct libagx_metal_icb_patch_args args = {
         .slots = slots_va + x->first_slot * sizeof(struct libagx_metal_icb_slot),
         .nr_slots = x->nr_slots,
         .range = x->range,
         .status = status,
         .object_class = x->object_class,
         .chip = record_chip,
      };
      const uint32_t threads[3] = {x->nr_slots, 1, 1};
      if (!agx_metal_precomp_append(pass->ctx, LIBAGX_METAL_ICB_PATCH, threads, &args,
                                    sizeof(args), alloc, cdm_cpu, capacity, &length,
                                    &out->pre_resources[e], why))
         goto fail;
   }
   if (!agx_metal_cdm_terminate(pass->ctx->dev, cdm_cpu, capacity, &length))
      REFUSE("the pre-pass CDM stream");
   out->pre_cdm_base = cdm;
   out->pre_cdm_end = cdm + length;
   out->nr_pre_resources = nr_execs;
   out->icb_status = status_cpu;
   return true;

fail:
   return false;
}

bool
agx_metal_pass_end(struct agx_metal_pass *pass, struct agx_metal_command *out,
                   const char **why)
{
   struct agx_device *dev = pass->ctx->dev;
   const struct agx_metal_allocator *alloc = pass->alloc;
   const struct agx_tilebuffer_layout *tib = &pass->tib;
   uint8_t *payload = NULL;
   memset(out, 0, sizeof(*out));
   if (pass->failed)
      REFUSE("the pass failed");

   /* hk_cmd_buffer_emit_vdm_terminate (hk_cmd_buffer.c:844-865) */
   struct agx_vdm_stream_terminate_core terminate;
   if (!agx_vdm_stream_terminate_core_pack(CHIP, &terminate))
      REFUSE("no VDM terminator");
   util_dynarray_append_array(&pass->vdm, uint8_t, terminate.bytes, terminate.length);
   const uint64_t vdm = alloc_upload(alloc, AGX_METAL_MEM_DATA, pass->vdm.data, pass->vdm.size,
                                     4096);
   /* AGX_METAL_DUMP_VDM=1: print the stream (a debugging aid) */
   const char *dump = getenv("AGX_METAL_DUMP_VDM");
   if (dump && *dump == '1') {
      fprintf(stderr, "agx_metal: VDM stream at %#" PRIx64 ", %u bytes:", vdm, pass->vdm.size);
      for (unsigned i = 0; i + 4 <= pass->vdm.size; i += 4) {
         uint32_t w;
         memcpy(&w, (uint8_t *)pass->vdm.data + i, 4);
         fprintf(stderr, "%s%08x", i % 32 ? " " : "\n  ", w);
      }
      fprintf(stderr, "\n");
   }
   if (!vdm)
      REFUSE("out of memory");
   if (pass->icb_execs.size && !icb_prepass(pass, vdm, out, why))
      goto fail;

   /* the resources: hk_cs_init_graphics' tile resources (hk_cmd_buffer.c:
    * 4425-4448) and the draws' */
   const struct tile_program *programs[] = {&pass->bg, &pass->partial_bg, &pass->eot,
                                            &pass->partial_eot};
   struct drm_asahi_render_program tile = {
      .stage = 1,
      .imageblock_bytes = tib->tile_size * tib->sample_size_B * tib->nr_samples,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(programs); i++) {
      tile.primary_bytes = MAX2(tile.primary_bytes, programs[i]->primary_storage_B);
      tile.secondary_bytes = MAX2(tile.secondary_bytes, programs[i]->staging_storage_B);
   }
   struct drm_asahi_render_program fs_res = pass->fs_resources;
   fs_res.stage = 1;
   fs_res.threadgroup_bytes = tile.threadgroup_bytes;
   fs_res.imageblock_bytes = tile.imageblock_bytes;
   fs_res.multisample_bytes = tile.multisample_bytes;

   payload = calloc(1, 2048);
   if (!payload)
      REFUSE("out of memory");
   size_t len = 0;
   if (dev->params.features & DRM_ASAHI_FEATURE_RENDER_RESOURCES) {
      const bool v2 = dev->params.features & DRM_ASAHI_FEATURE_RENDER_RESOURCES_V2;
      const struct drm_asahi_render_program legacy[3] = {tile, pass->vs_resources, fs_res};
      struct drm_asahi_render_program_v2 records_v2[3] = {
         {.legacy = tile}, {.legacy = pass->vs_resources}, {.legacy = fs_res}};
      const unsigned nr = pass->draws ? 3 : 1;
      const size_t size = nr * (v2 ? sizeof(records_v2[0]) : sizeof(legacy[0]));
      const struct drm_asahi_cmd_header rh = {
         .cmd_type = v2 ? DRM_ASAHI_SET_RENDER_RESOURCES_V2 : DRM_ASAHI_SET_RENDER_RESOURCES,
         .size = size,
         .vdm_barrier = DRM_ASAHI_BARRIER_NONE,
         .cdm_barrier = DRM_ASAHI_BARRIER_NONE,
      };
      memcpy(payload + len, &rh, sizeof(rh));
      len += sizeof(rh);
      memcpy(payload + len, v2 ? (const void *)records_v2 : (const void *)legacy, size);
      len += size;
   }

   /* hk_cmd_buffer_end_graphics (hk_cmd_buffer.h:2584-2593): the ISP's
    * scissor and depth bias arrays */
   static const uint8_t zero_scissor[AGX_PPP_HAL300_SCISSOR_RECORD_LENGTH];
   static const uint8_t zero_bias[AGX_PPP_HAL300_DEPTH_BIAS_RECORD_LENGTH];
   const uint64_t isp_scissor = pass->scissors.size
      ? alloc_upload(alloc, AGX_METAL_MEM_DATA, pass->scissors.data, pass->scissors.size, 64)
      : alloc_upload(alloc, AGX_METAL_MEM_DATA, zero_scissor, sizeof(zero_scissor), 64);
   const uint64_t isp_zbias = pass->depth_biases.size
      ? alloc_upload(alloc, AGX_METAL_MEM_DATA, pass->depth_biases.data, pass->depth_biases.size, 64)
      : alloc_upload(alloc, AGX_METAL_MEM_DATA, zero_bias, sizeof(zero_bias), 64);
   if (!isp_scissor || !isp_zbias)
      REFUSE("out of memory");

   struct drm_asahi_cmd_render cmd;
   memset(&cmd, 0, sizeof(cmd));
   cmd.vdm_ctrl_stream_base = vdm; /* hk_queue.c:211-214: the full VA on M5 */
   agx_pack(&cmd.ppp_ctrl, CR_PPP_CONTROL, cfg) { /* 216-219 */
      cfg.enable_w_clamp = true;
      cfg.fixed_point_format = 1;
   }
   cmd.width_px = pass->desc.width;
   cmd.height_px = pass->desc.height;
   cmd.isp_bgobjvals = 0x300; /* hk_cmd_draw.c:4781 */
   /* the depth attachment: hk_begin_rendering (hk_cmd_draw.c:4789-4870),
    * hk_pack_zls_control (3073-3110): the store is forced, the load follows
    * LOAD; partial renders reload it (my choice: one word for the pass, the
    * partial form when loading) */
   const struct agx_metal_attachment *z = &pass->desc.depth;
   const struct agx_metal_attachment *s = &pass->desc.stencil;
   struct agx_zls_control_packed zls_control;
   struct agx_zls zls = {.z_store = z->layout != NULL,
                         .z_load = z->layout && z->load == AGX_METAL_LOAD,
                         /* 3094-3104: the stencil store is forced too */
                         .s_store = s->layout != NULL,
                         .s_load = s->layout && s->load == AGX_METAL_LOAD};
   agx_pack_zls_control(&zls_control, z->layout, s->layout, &zls);
   memcpy(&cmd.zls_ctrl, &zls_control, sizeof(zls_control));
   /* the stencil attachment: hk_begin_rendering 4875-4929 */
   uint64_t stencil_base = 0;
   uint32_t stencil_stride = 0;
   if (s->layout) {
      stencil_base = s->base + ail_get_layer_level_B(s->layout, s->layer, s->level);
      const unsigned pages = s->layout->layer_stride_B / AIL_PAGESIZE;
      stencil_stride = pages ? ((pages - 1) << 14) | 1 : 0; /* 4893-4910 */
      cmd.isp_bgobjvals |= s->clear_stencil;                /* 4928 */
   }
   cmd.stencil.base = stencil_base;
   cmd.stencil.stride = stencil_stride;
   uint64_t depth_base = 0;
   uint32_t depth_stride = 0, clear_depth = 0, zls_w = 0, zls_h = 0;
   if (z->layout) {
      depth_base = z->base + ail_get_layer_level_B(z->layout, z->layer, z->level);
      const unsigned pages = z->layout->layer_stride_B / AIL_PAGESIZE;
      depth_stride = pages ? ((pages - 1) << 14) | 1 : 0; /* 4816-4817, 4842-4844 */
      clear_depth = fui(z->clear_depth);                  /* 4865-4870 */
      zls_w = pass->desc.width;
      zls_h = pass->desc.height;
   }
   if (s->layout) {
      zls_w = pass->desc.width;
      zls_h = pass->desc.height;
   }
   cmd.depth.base = depth_base;
   cmd.depth.stride = depth_stride;
   cmd.isp_zls_pixels = hk_drm_m5_zls_pixels(zls_w, zls_h, depth_base, 0, stencil_base, 0);
   cmd.isp_bgobjdepth = hk_drm_g17p_depth_clear(clear_depth, depth_base, 0, stencil_base, 0);
   agx_tilebuffer_set_drm_cmd(&cmd, tib);
   cmd.samples = MAX2(tib->nr_samples, 1);
   cmd.layers = 1;
   /* hk_queue.c:328 with the first draw's word, the standard positions of
    * the sample count (hk_cmd_buffer.c:4794-4795 without a draw) */
   cmd.ppp_multisamplectl = default_sample_positions(cmd.samples);
   cmd.sample_size_B = tib->sample_size_B;
   const float tan_60 = 1.732051f; /* 331-333 */
   cmd.isp_merge_upper_x = fui(tan_60 / cmd.width_px);
   cmd.isp_merge_upper_y = fui(tan_60 / cmd.height_px);
   cmd.bg.usc = pass->bg.usc | 4;
   cmd.eot.usc = pass->eot.usc | 4;
   cmd.partial_bg.usc = pass->partial_bg.usc | 4;
   cmd.partial_eot.usc = pass->partial_eot.usc | 4;
   hk_drm_render_resource_specs_pack(&(struct hk_drm_render_resource_specs){
                                        .bg = pass->bg.rsrc_spec,
                                        .eot = pass->eot.rsrc_spec,
                                        .partial_bg = pass->partial_bg.rsrc_spec,
                                        .partial_eot = pass->partial_eot.rsrc_spec,
                                     },
                                     &cmd);
   cmd.isp_scissor_base = isp_scissor;
   cmd.isp_dbias_base = isp_zbias;
   /* hk_queue.c:357: the table the draws' visibility slots index; Metal's
    * visibilityResultBuffer when the pass has one */
   cmd.isp_oclqry_base = pass->desc.visibility_va ? pass->desc.visibility_va
                                                  : pass->ctx->occlusion->va->addr;
   /* hk_cmd_draw.c:5246-5283: a cleared or stored target processes empty
    * tiles */
   cmd.flags |= DRM_ASAHI_RENDER_PROCESS_EMPTY_TILES;
   /* hk_queue.c:282-291: a whole pass of at most four primitives */
   if ((dev->params.features & DRM_ASAHI_FEATURE_FEW_PRIMITIVES) && pass->primitive_bound <= 4)
      cmd.flags |= DRM_ASAHI_RENDER_FEW_PRIMITIVES;
   if (dev->params.features & DRM_ASAHI_FEATURE_WHOLE_ATTACHMENT_RENDERS)
      cmd.flags |= DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS; /* 365-368: whole area */

   struct drm_asahi_cmd_header ch = agx_cmd_header(false, 0, 0);
   ch.size = hk_drm_render_command_size(true, false);
   if (dump && *dump == '1') {
      fprintf(stderr, "agx_metal: render command:");
      for (unsigned i = 0; i + 4 <= ch.size; i += 4) {
         uint32_t w;
         memcpy(&w, (uint8_t *)&cmd + i, 4);
         fprintf(stderr, "%s%08x", i % 32 ? " " : "\n  ", w);
      }
      fprintf(stderr, "\n");
   }
   memcpy(payload + len, &ch, sizeof(ch));
   len += sizeof(ch);
   memcpy(payload + len, &cmd, ch.size);
   len += ch.size;

   out->render = true;
   out->payload = payload;
   out->payload_size = len;
   agx_metal_pass_abort(pass);
   return true;

fail:
   free(payload);
   free(out->pre_resources);
   memset(out, 0, sizeof(*out));
   agx_metal_pass_abort(pass);
   return false;
}

void
agx_metal_command_fini(struct agx_metal_command *cmd)
{
   if (cmd->render) {
      free(cmd->payload);
      free(cmd->pre_resources);
   }
   memset(cmd, 0, sizeof(*cmd));
}

/* A compute command: its dispatch profiles as a set (agx_metal_submit,
 * hk_cmd_dispatch.c:1630-1640) before it, after every earlier command */
static int
append_compute(struct agx_device *dev, struct util_dynarray *payload, uint64_t base,
               uint64_t end, const struct agx_metal_compute_resources *res, unsigned nr,
               unsigned vdm_before, unsigned cdm_before)
{
   if (dev->params.features & DRM_ASAHI_FEATURE_COMPUTE_RESOURCES) {
      struct util_dynarray records;
      util_dynarray_init(&records, NULL);
      for (unsigned r = 0; r < nr; r++) {
         const struct drm_asahi_compute_program p = {
            .primary_bytes = res[r].primary_bytes,
            .threadgroup_bytes = res[r].threadgroup_bytes,
            .threads = res[r].threads,
         };
         bool seen = false;
         util_dynarray_foreach(&records, struct drm_asahi_compute_program, q)
            seen |= !memcmp(q, &p, sizeof(p));
         if (!seen)
            util_dynarray_append(&records, p);
      }
      if (records.size > UINT16_MAX) { /* hk_queue.c:1983 */
         util_dynarray_fini(&records);
         return -E2BIG;
      }
      const struct drm_asahi_cmd_header rh = {
         .cmd_type = DRM_ASAHI_SET_COMPUTE_RESOURCES,
         .size = records.size,
         .vdm_barrier = DRM_ASAHI_BARRIER_NONE,
         .cdm_barrier = DRM_ASAHI_BARRIER_NONE,
      };
      util_dynarray_append(payload, rh);
      util_dynarray_append_array(payload, uint8_t, records.data, records.size);
      util_dynarray_fini(&records);
   }
   struct drm_asahi_cmd_header ch = agx_cmd_header(true, 0, 0);
   ch.vdm_barrier = MIN2(vdm_before, DRM_ASAHI_BARRIER_NONE - 1);
   ch.cdm_barrier = MIN2(cdm_before, DRM_ASAHI_BARRIER_NONE - 1);
   const struct drm_asahi_cmd_compute cmd = {
      .cdm_ctrl_stream_base = base,
      .cdm_ctrl_stream_end = end,
   };
   util_dynarray_append(payload, ch);
   util_dynarray_append(payload, cmd);
   return 0;
}

int
agx_metal_submit_commands(struct agx_device *dev, uint32_t queue_id,
                          const struct agx_metal_command *commands, unsigned count,
                          uint32_t out_syncobj)
{
   struct util_dynarray payload;
   util_dynarray_init(&payload, NULL);
   unsigned vdm_before = 0, cdm_before = 0;
   for (unsigned i = 0; i < count; ++i) {
      const struct agx_metal_command *c = &commands[i];
      if (c->render && c->pre_cdm_base) {
         /* the pass's pre-pass (indirect command buffers' slots) */
         const int ret = append_compute(dev, &payload, c->pre_cdm_base, c->pre_cdm_end,
                                        c->pre_resources, c->nr_pre_resources, vdm_before,
                                        cdm_before);
         if (ret) {
            util_dynarray_fini(&payload);
            return ret;
         }
         cdm_before++;
      }
      if (c->render) {
         /* the pass's resources header and command, with the serialized
          * barriers set on the command (hk_drm_prior_core.h:25-34): wait
          * for every earlier VDM and CDM command */
         const size_t at = payload.size;
         util_dynarray_append_array(&payload, uint8_t, c->payload, c->payload_size);
         uint8_t *p = (uint8_t *)payload.data + at;
         size_t off = 0;
         while (off + sizeof(struct drm_asahi_cmd_header) <= c->payload_size) {
            struct drm_asahi_cmd_header *h = (void *)(p + off);
            if (h->cmd_type == DRM_ASAHI_CMD_RENDER) {
               h->vdm_barrier = MIN2(vdm_before, DRM_ASAHI_BARRIER_NONE - 1);
               h->cdm_barrier = MIN2(cdm_before, DRM_ASAHI_BARRIER_NONE - 1);
            }
            off += sizeof(*h) + h->size;
         }
         vdm_before++;
      } else {
         const int ret = append_compute(dev, &payload, c->cdm_base, c->cdm_end,
                                        c->compute_resources, c->nr_compute_resources,
                                        vdm_before, cdm_before);
         if (ret) {
            util_dynarray_fini(&payload);
            return ret;
         }
         cdm_before++;
      }
   }
   struct drm_asahi_sync sync = {.sync_type = DRM_ASAHI_SYNC_SYNCOBJ, .handle = out_syncobj};
   struct drm_asahi_submit submit = {
      .queue_id = queue_id,
      .out_sync_count = 1,
      .syncs = (uintptr_t)&sync,
      .cmdbuf = (uintptr_t)payload.data,
      .cmdbuf_size = payload.size,
   };
   const int ret = drmIoctl(dev->fd, DRM_IOCTL_ASAHI_SUBMIT, &submit) ? -errno : 0;
   util_dynarray_fini(&payload);
   return ret;
}
