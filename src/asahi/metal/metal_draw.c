/*
 * Copyright 2026 the m5-metal authors
 * SPDX-License-Identifier: MIT
 *
 * metal_draw: one triangle on the M5's GPU through agxdrm, the first graphics
 * check of the Metal path. It compiles a vertex and a fragment function of a
 * .metallib with agx_metal_compile and draws them the way Honeykrisp draws on
 * M5 (G17G, HAL300 command stream), with no Vulkan objects:
 *
 *   - the vertex main part linked behind hk's raw VS prolog, the fragment
 *     main part linked before hk's fragment epilog (agx_fast_link);
 *   - one 64x64 R8G8B8A8_UNORM linear render target, one sample, no
 *     depth/stencil, cleared to (0, 0, 0, 1) by the background tile program
 *     and stored by the end-of-tile program (hk_build_m5_bg_eot);
 *   - the vertex and fragment state-loader programs with their uniform
 *     ranges (hk_m5_upload_graphics_program);
 *   - the VDM stream: hk_cs_init_graphics' prelude, the vertex state update,
 *     the HAL300 viewport/scissor records, the HAL300 graphics core, one
 *     non-indexed draw of 3 vertices, the terminator;
 *   - one render command (hk_queue.c asahi_fill_vdm_command) with its
 *     render-resource list.
 *
 * It then reads the target back and prints a few pixels and a 16x16
 * thumbnail. For a fragment function returning (1, 0.5, 0.25, 1) it checks
 * every pixel away from the diagonal edge (PASS/FAIL).
 *
 * The depth mode (vertex function tri_vs_depth, fragment tri_fs_colour)
 * adds a 64x64 Z32_FLOAT depth attachment, GPU-tiled and uncompressed,
 * cleared to 1.0 and stored by the ZLS unit, with the depth test LESS and
 * depth writes on, and draws three triangles in the same pass from one
 * vertex buffer (first vertex 0, 3, 6). It checks the colour and the depth
 * the CPU detiles (ail_detile).
 *
 * Every hardware value follows Honeykrisp (src/asahi/vulkan, "hk"); the
 * comments name the hk source it comes from. "my choice" marks what hk does
 * not decide for a Metal draw.
 *
 * usage: metal_draw FILE.metallib VERTEX_FUNCTION FRAGMENT_FUNCTION
 */

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <xf86drm.h>

#include "agx_metal.h"
#include "agx3_graphics_program.h"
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
#include "asahi/layout/layout.h"
#include "asahi/vulkan/hk_drm_render_core.h"
#include "asahi/vulkan/hk_native_descriptor_pack.h"
#include "asahi/vulkan/hk_native_sampler.h"
#include "asahi/vulkan/hk_ppp_state.h"
#include "compiler/air/nir_air.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "drm-uapi/asahi_drm.h"
#include "util/format/u_format.h"
#include "util/ralloc.h"
#include "util/u_math.h"

#define CHIP AGX_CHIP_G17G
#define W    64
#define H    64
/* my choice: the clear colour (the user's), RGBA float */
static const float clear_colour[4] = {0.0f, 0.0f, 0.0f, 1.0f};
/* tri_fs_flat's colour, (1, 0.5, 0.25, 1), as UNORM8 */
static const uint8_t flat_rgba[4] = {255, 128, 64, 255};
/* the depth mode's clear depth (the user's), Metal's default clearDepth */
static const float depth_clear = 1.0f;

#define FAIL(...)                                                              \
   do {                                                                        \
      fprintf(stderr, "metal_draw: " __VA_ARGS__);                             \
      fputc('\n', stderr);                                                     \
      return 1;                                                                \
   } while (0)

#define ERR(...)                                                               \
   do {                                                                        \
      fprintf(stderr, "metal_draw: " __VA_ARGS__);                             \
      fputc('\n', stderr);                                                     \
      return false;                                                            \
   } while (0)

static const void *
map_file(const char *path, size_t *size)
{
   int fd = open(path, O_RDONLY);
   if (fd < 0)
      return NULL;
   struct stat st;
   fstat(fd, &st);
   *size = st.st_size;
   void *p = mmap(NULL, st.st_size ? st.st_size : 1, PROT_READ, MAP_PRIVATE, fd, 0);
   close(fd);
   return p == MAP_FAILED ? NULL : p;
}

static struct agx_bo *
bo_new(struct agx_device *dev, size_t size, unsigned align, enum agx_bo_flags flags,
       const char *label, void **map)
{
   struct agx_bo *bo = agx_bo_create(dev, size, align, flags, label);
   if (!bo)
      return NULL;
   *map = agx_bo_map(bo);
   if (!*map || !bo->va)
      return NULL;
   memset(*map, 0, size);
   return bo;
}

/* A bump allocator over one BO, standing in for hk's command pools: the
 * main pool (flags 0), the USC pool (LOW_VA) and the Ioto program arena
 * (EXEC | LOW_VA), hk_cmd_pool.c:110-113 and 177-180. */
struct arena {
   struct agx_bo *bo;
   uint8_t *map;
   size_t size, used;
};

static bool
arena_init(struct agx_device *dev, struct arena *a, size_t size,
           enum agx_bo_flags flags, const char *label)
{
   void *map;
   a->bo = bo_new(dev, size, 4096, flags, label, &map);
   a->map = map;
   a->size = size;
   a->used = 0;
   return a->bo != NULL;
}

static uint64_t
arena_alloc(struct arena *a, size_t size, unsigned align, void **cpu)
{
   const size_t at = ALIGN_POT(a->used, align);
   if (at > a->size || size > a->size - at)
      return 0;
   a->used = at + size;
   if (cpu)
      *cpu = a->map + at;
   return a->bo->va->addr + at;
}

static uint64_t
arena_upload(struct arena *a, const void *data, size_t size, unsigned align)
{
   void *cpu;
   const uint64_t va = arena_alloc(a, size, align, &cpu);
   if (va)
      memcpy(cpu, data, size);
   return va;
}

static const struct air_metallib_function *
find_function(const struct air_metallib *lib, const char *name)
{
   for (unsigned i = 0; i < lib->num_functions; i++) {
      if (!strcmp(lib->functions[i].name, name))
         return &lib->functions[i];
   }
   return NULL;
}

static bool
compile_metal(void *ctx, const struct air_metallib *lib, const char *name,
              unsigned stage, struct agx_metal_shader *sh)
{
   const struct air_metallib_function *fn = find_function(lib, name);
   if (!fn)
      ERR("no function %s", name);
   /* one sample (the user's) */
   const struct agx_metal_compile_options opts = {.samples = 1};
   const char *err;
   if (agx_metal_compile(ctx, fn->bitcode, fn->bitcode_size, &opts, sh, &err) !=
       AGX_METAL_OK)
      ERR("compile %s: %s", name, err);
   if (sh->stage != stage)
      ERR("%s is not a %s function", name,
          stage == MESA_SHADER_VERTEX ? "vertex" : "fragment");
   const struct agx_shader_info *info = &sh->part.info;
   printf("%s: %u bytes, %u GPRs, scratch %u, rodata %u halves at %u, "
          "preamble %u, table uniform %u, base param %u, draw id %u\n",
          name, info->main_size, info->nr_gprs, info->scratch_size,
          info->rodata.size_16, info->rodata.base_uniform, info->has_preamble,
          sh->table_uniform, info->uses_base_param, info->uses_draw_id);
   return true;
}

/* A prolog or epilog part, as hk_get_prolog_epilog_locked
 * (hk_cmd_draw.c:6768-6852) builds it. */
static bool
compile_part(struct agx_device *dev, void (*builder)(nir_builder *, const void *),
             const void *key, bool preprocess_nir, bool stop,
             unsigned nr_samples, struct agx_shader_part *part)
{
   /* hk_cmd_draw.c:6768 passes stage 0 (MESA_SHADER_VERTEX); the builder
    * sets the part's stage */
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, NULL);
   builder(&b, key);
   if (preprocess_nir) /* hk_cmd_draw.c:6771 */
      agx_preprocess_nir(b.shader);

   /* hk_cmd_draw.c:6793-6798. The G17P eMRT and tile-partition fields stay
    * zero: the epilog builder is agx_nir_fs_epilog (6799-6809) and one
    * colour target has no partitions (7590-7591); agx_nir_lower_g17p_tile_
    * samples runs only for nr_samples > 1 (6802-6809). */
   struct agx_shader_key backend_key = {
      .dev = agx_gather_device_key(dev),
      .fs.nr_samples = nr_samples,
      .secondary = true,
      .no_stop = !stop,
   };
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

/* A linear one-level 2D colour target's end-of-tile PBE: hk_image_view.c
 * pack_pbe (448-755) for HK_DESC_USAGE_BG_EOT, a one-sample, one-layer,
 * one-level image without storage usage. */
static bool
pack_eot_pbe(const struct ail_layout *layout, enum pipe_format view_format,
             uint64_t base_addr, struct hk_native_pbe_descriptor *out)
{
   const unsigned generation = agx_chip_descriptor_generation(CHIP);
   if (!hk_native_pbe_hardware_supported(generation)) /* 457 */
      return false;

   /* 470-489: padded, scaled (both unchanged for RGBA8 UNORM,
    * hk_image.h:185-240), linear for EOT, then the EOT store format */
   enum pipe_format p_format = view_format;
   p_format = util_format_linear(p_format);
   p_format = agx_rt0_pbe_format(CHIP, p_format); /* hk_image.h:282-288 */
   const struct util_format_description *desc = util_format_description(p_format);

   struct AGX_PBE cfg = {AGX_PBE_header};
   /* 510-512, 58-71: BG/EOT ignores the view type: 2D, not multisampled */
   cfg.dimension = AGX_TEXTURE_DIMENSION_2D;
   cfg.layout = agx_translate_layout(layout->tiling); /* 570 */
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
   cfg.unk_mipmapped = layout->levels > 1; /* 589 */
   /* 588, 638-643: denominator 1 */
   cfg.buffer = base_addr + ail_get_layer_offset_B(layout, 0);
   cfg.width = layout->width_px;
   cfg.height = layout->height_px;
   cfg.level = 0;
   cfg.layers = 1;  /* 503-504, 655-656: one layer for BG_EOT */
   cfg.levels = 1;  /* 665: the image's mip levels */
   cfg.stride = ail_get_linear_stride_B(layout, 0) - 4; /* 667-669 */
   /* 685-718: not compressed; no sideband without writeable_image */
   return hk_pack_native_pbe(generation, out, &cfg); /* 751 */
}

struct tile_program {
   uint64_t usc;
   uint32_t primary_storage_B, staging_storage_B;
   uint64_t rsrc_spec;
};

/* The clear (background) or store (end-of-tile) program of a one-target M5
 * render: hk_build_bg_eot_program (hk_cmd_draw.c:2683-2877) into
 * hk_build_m5_bg_eot (2489-2678). */
static bool
build_tile_program(struct agx_bg_eot_cache *cache, const struct agx_tilebuffer_layout *tib,
                   bool store, const struct hk_native_pbe_descriptor *pbe,
                   struct arena *data, struct arena *ioto, struct tile_program *out)
{
   /* 2693-2699: zeroed key, the render's tilebuffer, one layer */
   struct agx_bg_eot_key key;
   memset(&key, 0, sizeof(key));
   key.tib = *tib;
   key.tib.layered = false;
   /* 2737-2797: storeOp STORE stores, loadOp CLEAR clears. 2800-2803:
    * hk_eot_key_format leaves R8G8B8A8_UNORM unchanged (hk_image.h:293) */
   key.op[0] = store ? AGX_EOT_STORE : AGX_BG_CLEAR;

   /* 2505-2525: compact the attachment slots */
   struct agx_bg_eot_key compact_key = key;
   uint8_t attachment_map[AGX_MAX_RENDER_TARGETS];
   const unsigned active_count =
      agx_tilebuffer_compact(&key.tib, &compact_key.tib, attachment_map);
   if (active_count != 1)
      ERR("tile program: %u active targets (hk's MRT path, not written)", active_count);
   const unsigned logical = attachment_map[0];
   memset(compact_key.op, 0, sizeof(compact_key.op));
   compact_key.op[0] = key.op[logical];

   /* 2538-2560: the single-sample RT0 profile */
   const bool single_sample =
      compact_key.tib.nr_samples == 1 && compact_key.tib.tile_size == 32 * 32;
   const bool sample_stride = compact_key.tib.sample_size_B == 8 ||
      (single_sample && compact_key.tib.sample_size_B == 16);
   if (!sample_stride || !single_sample || agx_tilebuffer_spills(&compact_key.tib) ||
       agx_tilebuffer_offset_B(&compact_key.tib, 0))
      ERR("tile program: tilebuffer outside hk's M5 RT0 profile (sample %u B, "
          "%u samples, tile %u px)", compact_key.tib.sample_size_B,
          compact_key.tib.nr_samples, compact_key.tib.tile_size);
   if (!store) /* 2571-2572 */
      compact_key.reserved_preamble = AGX3_G17P_RT0_CLEAR_PUSH_HALFS;
   struct agx_bg_eot_shader *shader = agx_get_bg_eot_shader(cache, &compact_key);
   if (!shader || !shader->info.nr_gprs || !shader->info.agx3_staging_known ||
       shader->info.scratch_size || shader->info.has_preamble) /* 2574-2576 */
      ERR("tile program: %s shader refused", store ? "store" : "clear");

   struct agx3_ioto_uniform_range range;
   if (store) {
      /* 2587-2610: the PBE (32-byte aligned), the argument table
       * {pbe, 0} (16-byte aligned), uniform halves 0..5 */
      const uint64_t pbe_va = arena_upload(data, pbe, sizeof(*pbe), 32);
      const uint64_t arguments[] = {pbe_va, 0};
      const uint64_t table = pbe_va ? arena_upload(data, arguments, sizeof(arguments), 16) : 0;
      if (!table)
         ERR("tile program: out of memory");
      range = (struct agx3_ioto_uniform_range){0, 6, table};
   } else {
      /* 2611-2621: the clear colour at halves 4..11 */
      if (shader->info.push_count != AGX3_G17P_RT0_CLEAR_PUSH_HALFS ||
          shader->info.uses_txf)
         ERR("tile program: clear shader push count %u", shader->info.push_count);
      const uint64_t clear = arena_upload(data, clear_colour, sizeof(clear_colour), 16);
      if (!clear)
         ERR("tile program: out of memory");
      range = (struct agx3_ioto_uniform_range){4, 8, clear};
   }

   size_t capacity; /* 2639-2645 */
   if (!agx3_g17g_graphics_program_bound(CHIP, &range, 1, &capacity))
      ERR("tile program: no bound");
   void *program_map;
   const uint64_t program_va =
      arena_alloc(ioto, capacity, AGX_IOTO_PROGRAM_ALIGNMENT, &program_map);
   if (!program_va)
      ERR("tile program: out of program memory");
   const struct agx3_g17p_graphics_program_desc desc = { /* 2646-2658 */
      .program_va = program_va,
      .shader_va = shader->ptr + shader->info.main_offset,
      .shader_binary_size = shader->info.binary_size,
      .scratch_size = shader->info.scratch_size,
      .nr_gprs = shader->info.nr_gprs,
      .compiler_d_valid = shader->info.agx3_staging_known,
      .compiler_d = (uint32_t)shader->info.agx3_staging_halfs * 2,
      .fragment = true,
      .imageblock = {compact_key.tib.sample_size_B, compact_key.tib.nr_samples,
                     compact_key.tib.tile_size},
      .uniform_ranges = &range,
      .uniform_range_count = 1,
   };
   /* hk_m5_tile_program (1993-2001) takes this generator, or its template
    * form with the same ranges patched in */
   struct agx3_g17p_graphics_program program;
   if (!agx3_g17g_tile_program_generate(CHIP, &desc, store, &program) ||
       program.length > capacity)
      ERR("tile program: generate refused");
   memcpy(program_map, program.bytes, program.length);
   *out = (struct tile_program){ /* 2668-2674 */
      .usc = program_va,
      .primary_storage_B = desc.scratch_size,
      .staging_storage_B = desc.compiler_d,
      .rsrc_spec = store ? 0 : UINT64_C(0xffff800000000040),
   };
   printf("%s program: shader %#" PRIx64 " (%u bytes, %u GPRs), program %#" PRIx64
          " (%u bytes)\n", store ? "store" : "clear", desc.shader_va,
          desc.shader_binary_size, desc.nr_gprs, program_va, program.length);
   return true;
}

/* A vertex or fragment state-loader program: hk_m5_upload_graphics_program
 * (hk_cmd_buffer.c:3619-3674) with the ranges of
 * hk_g17p_graphics_uniform_ranges (2666-2973) and the descriptor of
 * hk_g17p_graphics_program_desc_init (3424-3485). */
static bool
build_graphics_program(const struct agx_linked_shader *linked,
                       const struct agx_shader_part *main, uint64_t main_code_va,
                       bool fragment, const struct agx_tilebuffer_layout *tib,
                       struct agx3_ioto_uniform_range *ranges, size_t count,
                       struct arena *ioto, uint64_t *out)
{
   /* hk_g17p_basic_graphics_program_supported (2236-2247), the parts that
    * apply without textures */
   if (main->info.has_preamble || main->info.texture_state_count ||
       main->info.sampler_state_count || main->info.uses_sampler_heap ||
       linked->uses_txf)
      ERR("%s program: preamble/texture state not handled",
          fragment ? "fragment" : "vertex");

   /* 2949-2957: promoted constants, read through a uniform from the main
    * part's own code (hk_agx3_ioto_program_core.c:370-393) */
   if (main->info.rodata.size_16) {
      const struct agx_rodata *rodata = &main->info.rodata;
      const uint32_t loaded_halfs = ((uint32_t)rodata->size_16 + 1) & ~1u;
      const uint64_t address = main_code_va + rodata->offset;
      if ((rodata->base_uniform & 1) || loaded_halfs > 512 ||
          rodata->base_uniform > 512 - loaded_halfs ||
          rodata->offset > main->info.binary_size ||
          (uint64_t)loaded_halfs * 2 > main->info.binary_size - rodata->offset ||
          (address & 3))
         ERR("rodata range refused");
      ranges[count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = rodata->base_uniform,
         .size_halfs = loaded_halfs,
         .address = address,
      };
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
      .writes_sample_mask =
         fragment && (pass_type == AGX_PASS_TYPE_PUNCH_THROUGH ||
                      pass_type == AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH),
      .colour_classes = linked->g17p_colour_classes,
      .imageblock = {
         .sample_size_B = tib->sample_size_B,
         .nr_samples = tib->nr_samples,
         .tile_size_px = tib->tile_size,
      },
   };
   if (desc.scratch_size)
      ERR("%s program: scratch not handled", fragment ? "fragment" : "vertex");

   size_t capacity;
   if (!agx3_g17g_graphics_program_bound(CHIP, ranges, count, &capacity))
      ERR("%s program: no bound", fragment ? "fragment" : "vertex");
   void *program_map;
   desc.program_va = arena_alloc(ioto, capacity, AGX_IOTO_PROGRAM_ALIGNMENT, &program_map);
   if (!desc.program_va)
      ERR("out of program memory");
   /* hk publishes this through its loader template
    * (agx3_g17g_graphics_program_template_generate,
    * hk_agx3_ioto_program_core.c:241-253) patched with the ranges; this is
    * the untemplated generator of the same program (553-567) */
   struct agx3_g17p_graphics_program program;
   if (!agx3_g17g_graphics_program_generate(CHIP, &desc, &program) ||
       program.length > capacity)
      ERR("%s program: generate refused", fragment ? "fragment" : "vertex");
   memcpy(program_map, program.bytes, program.length);
   printf("%s program: shader %#" PRIx64 " (%u bytes, %u GPRs, compiler_d %u/%u), "
          "%zu ranges, program %#" PRIx64 " (%u bytes)\n",
          fragment ? "fragment" : "vertex", desc.shader_va, desc.shader_binary_size,
          desc.nr_gprs, desc.compiler_d_valid, desc.compiler_d, count,
          desc.program_va, program.length);
   *out = desc.program_va;
   return true;
}

/* hk_g17p_smooth_varyings_supported_uncached (hk_cmd_buffer.c:2032-2189)
 * for a hardware vertex shader, no mesh, triangle list */
static bool
smooth_varyings_supported(const struct agx_varyings_fs *cf,
                          const struct agx_unlinked_uvs_layout *uvs,
                          const struct agx_varyings_vs *linked_varyings,
                          unsigned provoking)
{
   if (cf->nr_bindings == 0)
      return cf->nr_cf == 0;
   /* HK_AGX3_G17P_MAX_COEFFICIENTS 127, _MAX_USER_WORDS 125
    * (hk_agx3_vdm_decode.h:64-65); the vertex program layout is checked by
    * the caller */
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
            if (b->offset != 0 || b->count > 2 || !b->smooth ||
                (b->perspective && !has_rhw))
               return false;
            ++user_bindings;
            next_cf += b->count;
            continue;
         }
         const bool user_slot = (b->slot >= VARYING_SLOT_VAR0 &&
                                 b->slot <= VARYING_SLOT_VAR31) ||
                                b->slot == VARYING_SLOT_LAYER ||
                                b->slot == VARYING_SLOT_VIEWPORT || clip_slot ||
                                cull_slot;
         if (!user_slot || (cull_slot && (b->perspective || !b->smooth)) ||
             (b->perspective && !has_rhw) ||
             b->offset + b->count > uvs->components[b->slot])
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
   return (user_bindings || has_rhw || has_z) && has_z == cf->reads_z &&
          next_cf == cf->nr_cf;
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

/* The pixel (x, y) of the target, row 0 at the top. The triangle's NDC
 * vertices (-1,-1), (1,-1), (-1,1) go through the viewport below
 * (x_w = 32 x + 32, y_w = 32 - 32 y) to (0,64), (64,64), (0,0): the region
 * x_w >= 0, y_w <= 64, y_w >= x_w. A pixel centre (x+0.5, y+0.5) is inside
 * iff y > x and outside iff y < x; skip |x - y| <= 1 (the diagonal edge). */
static int
pixel_coverage(unsigned x, unsigned y)
{
   const int d = (int)y - (int)x;
   if (d >= -1 && d <= 1)
      return -1;
   return d > 0;
}

/* A linear one-level 2D texture's native M5 descriptor, the fields
 * hk_image_view.c pack_texture sets for one (as metal_run) */
static bool
pack_linear_2d(enum pipe_format format, uint64_t address, unsigned width,
               unsigned height, unsigned stride_B,
               struct hk_native_texture_descriptor *out)
{
   const struct util_format_description *desc = util_format_description(format);
   struct AGX_TEXTURE cfg = {AGX_TEXTURE_header};
   cfg.dimension = AGX_TEXTURE_DIMENSION_2D;
   cfg.layout = agx_translate_layout(AIL_TILING_LINEAR);
   cfg.channels = ail_pixel_format[format].channels;
   cfg.type = ail_pixel_format[format].type;
   cfg.swizzle_r = agx_channel_from_pipe(desc->swizzle[0]);
   cfg.swizzle_g = agx_channel_from_pipe(desc->swizzle[1]);
   cfg.swizzle_b = agx_channel_from_pipe(desc->swizzle[2]);
   cfg.swizzle_a = agx_channel_from_pipe(desc->swizzle[3]);
   cfg.address = address;
   cfg.width = width;
   cfg.height = height;
   cfg.first_level = 0;
   cfg.last_level = 0;
   cfg.depth = 1;
   cfg.stride = stride_B - 16;
   return hk_pack_native_texture(agx_chip_descriptor_generation(CHIP), out, &cfg);
}

/* The depth mode's vertices (the user's), first vertex 0, 3, 6: draw 1
 * covers the whole target at z 0.5 in green, draw 2 the lower-left half at
 * z 0.75 in red (behind draw 1: hidden), draw 3 the upper-right half at
 * z 0.25 in blue (in front). */
struct depth_vertex {
   float pos[3];
   uint8_t colour[4];
};
static const struct depth_vertex depth_vertices[9] = {
   {{-1, -1, 0.5f}, {0, 255, 0, 255}},  {{3, -1, 0.5f}, {0, 255, 0, 255}},
   {{-1, 3, 0.5f}, {0, 255, 0, 255}},   {{-1, -1, 0.75f}, {255, 0, 0, 255}},
   {{1, -1, 0.75f}, {255, 0, 0, 255}},  {{-1, 1, 0.75f}, {255, 0, 0, 255}},
   {{1, 1, 0.25f}, {0, 0, 255, 255}},   {{-1, 1, 0.25f}, {0, 0, 255, 255}},
   {{1, -1, 0.25f}, {0, 0, 255, 255}},
};

/* The depth mode's check. pixel_coverage's "inside" (y > x) is the
 * lower-left half: green at depth 0.5; "outside" (y < x) the upper-right
 * half: blue at depth 0.25. The depth plane is read back as hk's host image
 * copy reads a tiled, uncompressed level (hk_image.c:2455-2475,
 * hk_copy_image_to_memory): ail_detile into a linear copy. */
static int
check_depth_mode(const uint8_t *pixels, uint32_t stride, void *depth_map,
                 const struct ail_layout *z_layout, const uint8_t clear_rgba[4])
{
   static float depth[W * H];
   if (!ail_is_level_twiddled_uncompressed(z_layout, 0)) {
      fprintf(stderr, "metal_draw: the depth level is not twiddled uncompressed\n");
      return 1;
   }
   ail_detile(depth_map, depth, z_layout, 0, W * sizeof(float), 0, 0, W, H);

   static const uint8_t green[4] = {0, 255, 0, 255}, blue[4] = {0, 0, 255, 255};
   static const unsigned points[][2] = {{8, 56}, {56, 8}, {4, 60}, {60, 4}, {20, 40}};
   for (unsigned i = 0; i < ARRAY_SIZE(points); ++i) {
      const unsigned x = points[i][0], y = points[i][1];
      const uint8_t *p = pixels + y * stride + x * 4;
      printf("pixel (%u,%u) = %3u %3u %3u %3u, depth %.9g (%s)\n", x, y, p[0], p[1],
             p[2], p[3], depth[y * W + x],
             pixel_coverage(x, y) > 0 ? "lower-left" : "upper-right");
   }
   printf("colour (G green, B blue, . clear, ? other)   depth (5 0.5, 2 0.25, "
          "7 0.75, 1 1.0, ? other)\n");
   for (unsigned y = 0; y < H; y += 4) {
      for (unsigned x = 0; x < W; x += 4) {
         const uint8_t *p = pixels + y * stride + x * 4;
         putchar(!memcmp(p, green, 4) ? 'G' : !memcmp(p, blue, 4) ? 'B'
                 : !memcmp(p, clear_rgba, 4) ? '.' : '?');
      }
      printf("   ");
      for (unsigned x = 0; x < W; x += 4) {
         const float z = depth[y * W + x];
         putchar(z == 0.5f ? '5' : z == 0.25f ? '2' : z == 0.75f ? '7'
                 : z == 1.0f ? '1' : '?');
      }
      putchar('\n');
   }

   unsigned bad_colour = 0, bad_depth = 0, checked = 0;
   for (unsigned y = 0; y < H; ++y) {
      for (unsigned x = 0; x < W; ++x) {
         const int lower_left = pixel_coverage(x, y);
         if (lower_left < 0)
            continue;
         checked++;
         const uint8_t *p = pixels + y * stride + x * 4;
         const uint8_t *want = lower_left ? green : blue;
         bool ok = true;
         for (unsigned c = 0; c < 4; ++c)
            ok &= abs((int)p[c] - (int)want[c]) <= 1;
         if (!ok && bad_colour++ < 8)
            printf("pixel (%u,%u) = %u %u %u %u, want %u %u %u %u\n", x, y, p[0],
                   p[1], p[2], p[3], want[0], want[1], want[2], want[3]);
         /* constant z: an exact compare */
         const float z = depth[y * W + x], want_z = lower_left ? 0.5f : 0.25f;
         if (z != want_z && bad_depth++ < 8)
            printf("depth (%u,%u) = %.9g (%#x), want %g\n", x, y, z, fui(z), want_z);
      }
   }
   printf("%s: %u of %u pixels wrong (colour)\n", bad_colour ? "FAIL" : "PASS",
          bad_colour, checked);
   printf("%s: %u of %u pixels wrong (depth)\n", bad_depth ? "FAIL" : "PASS",
          bad_depth, checked);
   return bad_colour || bad_depth ? 1 : 0;
}

int
main(int argc, char **argv)
{
   if (argc != 4)
      FAIL("usage: metal_draw FILE.metallib VERTEX_FUNCTION FRAGMENT_FUNCTION");
   const bool check_flat = !strcmp(argv[3], "tri_fs_flat");
   const bool check_colour = !strcmp(argv[3], "tri_fs_colour");
   const bool check_tex = !strcmp(argv[3], "tri_fs_tex");
   const bool check_blend = !strcmp(argv[3], "tri_fs_blend");
   /* the depth mode: three draws, a depth attachment and a depth test */
   const bool depth_mode = !strcmp(argv[2], "tri_vs_depth");
   if (depth_mode && !check_colour)
      FAIL("tri_vs_depth's check takes the fragment function tri_fs_colour");

   glsl_type_singleton_init_or_ref();
   void *ctx = ralloc_context(NULL);

   /* compile the main parts */
   size_t size;
   const uint8_t *data_file = map_file(argv[1], &size);
   struct air_metallib lib;
   const char *err;
   if (!data_file || !air_metallib_parse(ctx, data_file, size, &lib, &err))
      FAIL("%s: not a metallib", argv[1]);
   struct agx_metal_shader vs, fs;
   if (!compile_metal(ctx, &lib, argv[2], MESA_SHADER_VERTEX, &vs) ||
       !compile_metal(ctx, &lib, argv[3], MESA_SHADER_FRAGMENT, &fs))
      return 1;
   /* The test vertex descriptor (my choice): one interleaved buffer, stride
    * 12, of {float2 position [[attribute(0)]], uchar4 normalized colour
    * [[attribute(1)]]}, the triangle tri_vs draws without one. The depth
    * mode's (my choice, the user's): stride 16, {float3 position at 0,
    * uchar4 normalized colour at 12}. */
   struct test_attrib {
      enum pipe_format format;
      unsigned offset;
   };
   static const struct test_attrib attribs_2d[2] = {
      {PIPE_FORMAT_R32G32_FLOAT, 0}, {PIPE_FORMAT_R8G8B8A8_UNORM, 8}};
   static const struct test_attrib attribs_depth[2] = {
      {PIPE_FORMAT_R32G32B32_FLOAT, 0}, {PIPE_FORMAT_R8G8B8A8_UNORM, 12}};
   static_assert(sizeof(struct depth_vertex) == 16, "the depth mode's stride");
   const struct test_attrib *test_attribs = depth_mode ? attribs_depth : attribs_2d;
   const unsigned vb_stride = depth_mode ? 16 : 12;
   if (vs.attribs_read & ~BITFIELD64_MASK(2))
      FAIL("the vertex function reads attributes beyond the test descriptor's");

   /* device and queue, as metal_run */
   struct agx_device dev = {0};
   dev.fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   if (dev.fd < 0)
      FAIL("/dev/dri/renderD128: %s", strerror(errno));
   if (!agx_open_device(ctx, &dev))
      FAIL("agx_open_device failed");
   if (dev.chip != CHIP)
      FAIL("not an M5 GPU (chip %u)", dev.chip);
   printf("features %#" PRIx64 "\n", (uint64_t)dev.params.features);
   const uint32_t queue = agx_create_command_queue(&dev, DRM_ASAHI_PRIORITY_MEDIUM);

   /* memory: hk's pools (hk_cmd_pool.c:110-113, 177-180) */
   struct arena data, usc, ioto, vdm_state;
   if (!arena_init(&dev, &data, 1 << 16, 0, "metal_draw data") ||
       !arena_init(&dev, &vdm_state, 1 << 16, 0, "metal_draw PPP state") ||
       !arena_init(&dev, &usc, 1 << 16, AGX_BO_LOW_VA, "metal_draw USC data") ||
       !arena_init(&dev, &ioto, 1 << 16, AGX_BO_EXEC | AGX_BO_LOW_VA,
                   "metal_draw programs"))
      FAIL("buffer allocation failed");

   /* The main parts' own code, for their promoted constants: hk keeps each
    * shader's binary in the USC window (hk_shader.c:9813-9818,
    * hk_code_alloc) */
   void *vs_code_map, *fs_code_map;
   struct agx_bo *vs_code = bo_new(&dev, vs.part.info.binary_size, 64,
                                   AGX_BO_EXEC | AGX_BO_LOW_VA, "metal_draw VS code",
                                   &vs_code_map);
   struct agx_bo *fs_code = bo_new(&dev, fs.part.info.binary_size, 64,
                                   AGX_BO_EXEC | AGX_BO_LOW_VA, "metal_draw FS code",
                                   &fs_code_map);
   if (!vs_code || !fs_code)
      FAIL("code allocation failed");
   memcpy(vs_code_map, vs.part.binary, vs.part.info.binary_size);
   memcpy(fs_code_map, fs.part.binary, fs.part.info.binary_size);

   /* The tilebuffer: hk_tilebuffer_layout's M5 branch
    * (hk_cmd_draw.c:3516-3548), one R8G8B8A8_UNORM target (the padded and
    * scaled formats leave it unchanged, hk_image.h:185-240), one sample, not
    * layered (4686-4691: hk_agx3_g17p_single_layer_rendering), no resident
    * mask (3569-3575: one sample) */
   const enum pipe_format rt_format = PIPE_FORMAT_R8G8B8A8_UNORM;
   enum pipe_format formats[AGX_MAX_RENDER_TARGETS] = {rt_format};
   const struct agx_tilebuffer_layout tib = agx_build_tilebuffer_layout_resident(
      formats, 1, 1, false, AGX_MAX_RENDER_TARGETS * 16, 65536, 2048, 0);
   printf("tilebuffer: sample %u B, %u samples, tile %u px, native %u, spills %u\n",
          tib.sample_size_B, tib.nr_samples, tib.tile_size, tib.native_imageblock,
          agx_tilebuffer_spills(&tib));

   /* the vertex prolog and the link: hk_vs_link_key_build
    * (hk_cmd_draw.c:10281-10341), hk_get_fast_linked_locked_vs (6903-6935),
    * hk_fast_link_vertex (hk_shader.c:9654-9665) */
   struct agx_vs_prolog_key prolog_key;
   memset(&prolog_key, 0, sizeof(prolog_key));
   prolog_key.hw = true;
   /* hk: the vertex ABI after the heaps when the VS samples (10290-10293);
    * agx_metal_compile always places it at AGX_METAL_VERTEX_UNIFORM_BASE */
   prolog_key.uniform_base = AGX_METAL_VERTEX_UNIFORM_BASE;
   /* my choice: hk takes the level from the Vulkan robustness features
    * (10296-10302); Metal has none. No attributes are fetched. */
   prolog_key.robustness.level = AGX_ROBUSTNESS_DISABLED;
   prolog_key.robustness.soft_fault = agx_has_soft_fault(&dev); /* 10303 */
   /* 10304: !use_prolog; agx_metal_compile lowers the inputs to the prolog
    * (hk_shader.c:7803-7808: use_prolog) */
   prolog_key.static_vi = false;
   /* 10319-10341: the components read, and per slot (the attributes read
    * below it) the format, the stride, per-vertex stepping
    * (agx_fill_velem_keys, 10248) */
   BITSET_COPY(prolog_key.component_mask, vs.attrib_components_read);
   u_foreach_bit64(a, vs.attribs_read) {
      const unsigned slot = util_bitcount64(vs.attribs_read & BITFIELD64_MASK(a));
      prolog_key.attribs[slot] = (struct agx_velem_key){
         .format = test_attribs[a].format,
         .stride = vb_stride,
      };
   }
   struct agx_shader_part prolog;
   if (!compile_part(&dev, agx_nir_vs_prolog_raw, &prolog_key, false, false, 0,
                     &prolog)) /* 6907-6912 */
      FAIL("VS prolog compile failed");
   struct agx_linked_shader linked_vs;
   memset(&linked_vs, 0, sizeof(linked_vs));
   if (vs.uvs.relocatable)
      FAIL("relocatable UVS layout not handled (hk_shader.c:9658-9664)");
   if (!agx_fast_link(&linked_vs, &dev, false, &vs.part, &prolog, NULL, 0, NULL))
      FAIL("VS link failed");

   /* the vertex program variant: hk_shader.c:5683-5695,
    * hk_g17p_vertex_compile_info_init (4151-4172) */
   const struct agx_g17p_vertex_compile_info vinfo = {
      .hardware_vertex = vs.part.info.stage == MESA_SHADER_VERTEX,
      .has_preamble = vs.part.info.has_preamble,
      /* hk: vs_cprog (5583-5587), true on M5; agx_metal_compile compiles
       * graphics without a constant program, so false here (it only
       * matters with a preamble) */
      .constant_program_allowed = false,
      .preamble_staging_known = vs.part.info.agx3_preamble_staging_known,
      .preamble_staging_halfs = vs.part.info.agx3_preamble_staging_halfs,
      .nr_preamble_gprs = vs.part.info.nr_preamble_gprs,
      .preamble_scratch_size = vs.part.info.preamble_scratch_size,
      .uvs_written = vs.uvs.written,
      .position_off = vs.uvs.group_offs[UVS_POSITION],
      .varyings_off = vs.uvs.group_offs[UVS_VARYINGS],
      .psiz_off = vs.uvs.group_offs[UVS_PSIZ],
      .layer_viewport_off = vs.uvs.group_offs[UVS_LAYER_VIEWPORT],
      .clip_off = vs.uvs.group_offs[UVS_CLIP_DIST],
      .uvs_size = vs.uvs.size,
      .user_size = vs.uvs.user_size,
   };
   struct agx_vdm_state_update_program_info vprogram;
   if (!agx_g17p_vertex_program_info(CHIP, &vinfo, &vprogram) ||
       vprogram.source_layout !=
          AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT)
      FAIL("no vertex program variant (hk_cmd_buffer.c:2273-2277)");
   printf("UVS: size %u, user %u, groups %u/%u/%u/%u/%u, written %#" PRIx64
          ", osel %#x\n", vs.uvs.size, vs.uvs.user_size, vs.uvs.group_offs[0],
          vs.uvs.group_offs[1], vs.uvs.group_offs[2], vs.uvs.group_offs[3],
          vs.uvs.group_offs[4], vs.uvs.written, vs.uvs.osel.opaque[0]);

   /* the fragment epilog and the link: hk_fs_link_key_build
    * (hk_cmd_draw.c:10411-10619), hk_get_fast_linked_locked_fs (7540-7708) */
   struct agx_fs_epilog_key epilog_key;
   memset(&epilog_key, 0, sizeof(epilog_key));
   epilog_key.link = fs.epilog;
   epilog_key.colour_unit_range = 0; /* set on native graphics only (hk_shader.c:5042-5044) */
   epilog_key.nr_samples = 1;
   epilog_key.a2c_in_main = false; /* G17P only (hk_shader.c:5075-5094) */
   /* blend.alpha_to_coverage/alpha_to_one/logicop: off. defer_api_sample_mask:
    * native graphics only (10424-10425). api_sample_mask: the full mask
    * at one sample (10416-10418) */
   epilog_key.api_sample_mask = 1;
   agx_fs_epilog_apply_device_policy(CHIP, &epilog_key); /* 10511 */
   epilog_key.native_spills = agx_tilebuffer_spills(&tib); /* 10513-10516 */
   if (epilog_key.native_spills)
      FAIL("spilled targets not handled");
   /* 10542-10546: the colour attachment map, Vulkan's default identity
    * (vk_graphics_state.c:2071) */
   for (unsigned rt = 0; rt < 8; ++rt)
      epilog_key.remap[rt] = rt;
   epilog_key.native_imageblock = tib.native_imageblock; /* 10549-10553 */
   epilog_key.max_sample_size_B = tib.max_sample_size_B;
   epilog_key.resident_mask = tib.resident_mask;
   epilog_key.max_bytes_per_tile = tib.max_bytes_per_tile;
   epilog_key.max_samples_per_tile = tib.max_samples_per_tile;
   epilog_key.rt_formats[0] = rt_format; /* 10558-10570: unchanged on M5 */
   /* 10586-10592: blending off, every channel written; for tri_fs_blend
    * (my choice of test) the usual alpha blend, rgb = src * srcA +
    * dst * (1 - srcA), a = srcA + dstA * (1 - srcA) (10608-10618) */
   epilog_key.blend.rt[0] = (struct agx_blend_rt_key){
      .colormask = 0xf,
      .mode = check_blend
                 ? agx_pack_blend_standard(PIPE_BLEND_ADD, PIPE_BLENDFACTOR_SRC_ALPHA,
                                           PIPE_BLENDFACTOR_INV_SRC_ALPHA, PIPE_BLEND_ADD,
                                           PIPE_BLENDFACTOR_ONE,
                                           PIPE_BLENDFACTOR_INV_SRC_ALPHA)
                 : agx_pack_blend_standard(PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE,
                                           PIPE_BLENDFACTOR_ZERO, PIPE_BLEND_ADD,
                                           PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO),
   };
   /* 7545-7547: no prolog (no statistics, cull distances, API mask or
    * early tests). 7596-7647: the inline-blend program applies to
    * alpha blending only (hk_m5_uniform_blend_key, 7169-7190). 7654-7666:
    * agx_nir_fs_epilog (no sample shading, no spills), preprocessed,
    * stopping (7568), the key's sample count */
   if (fs.epilog.sample_shading)
      FAIL("sample shading not handled");
   struct agx_shader_part epilog;
   if (!compile_part(&dev, agx_nir_fs_epilog, &epilog_key, true, true,
                     epilog_key.nr_samples, &epilog))
      FAIL("FS epilog compile failed");
   struct agx_linked_shader linked_fs;
   memset(&linked_fs, 0, sizeof(linked_fs));
   if (!agx_fast_link(&linked_fs, &dev, true, &fs.part, NULL, &epilog, 0, NULL))
      FAIL("FS link failed");
   const struct agx_varyings_fs *cf = &linked_fs.cf;
   printf("FS: %u coefficient registers, %u bindings, reads z %u, pass %u, "
          "colour classes %#x\n", cf->nr_cf, cf->nr_bindings, cf->reads_z,
          linked_fs.fragment_control.opaque[0] >> 29, linked_fs.g17p_colour_classes);

   /* The varying layout: hk_flush_shaders (hk_cmd_draw.c:6553-6570) with the
    * FS's flat and linear inputs (hk_shader.c:5025-5027: flat =
    * ~(linear | perspective)). agx_metal_compile does not export the NIR
    * masks; they are read off the linked FS's bindings, which name every
    * input it interpolates. */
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
   struct agx_varyings_vs linked_varyings;
   agx_assign_uvs(&linked_varyings, &vs.uvs, ~(linear | perspective), linear);

   /* the draw: vkCmdDraw(3, 1, 0, 0) (hk_cmd_draw.c:13610-13614), triangle
    * list (8252-8262, 8238-8249), provoking vertex 0 (9191-9201; my choice:
    * Vulkan's first-vertex default) */
   const struct agx_draw draw = {.b = agx_3d(3, 1, 1)};
   const enum agx_primitive topology = AGX_PRIMITIVE_TRIANGLES;
   const unsigned provoking = 0;
   /* The depth mode's draws: vkCmdDraw(3, 1, 3 i, 0) each, the first vertex
    * in the draw's start (hk_cmd_draw.c:13610-13614), which agx_vdm_draw
    * writes into the HAL300 Index List (libagx_dgc.h:393-401). hk's raw VS
    * prolog fetches each attribute at the hardware vertex ID
    * (agx_nir_lower_vbo.c:303, agx_compile.c:3878-3887: SR_VERTEX_ID) and
    * adds no first vertex, so that ID includes the start, as Metal's
    * vertex_id includes vertexStart. */
   const unsigned draw_count = depth_mode ? 3 : 1;
   struct agx_draw draws[3];
   for (unsigned i = 0; i < draw_count; ++i)
      draws[i] = (struct agx_draw){.b = agx_3d(3, 1, 1), .start = depth_mode ? 3 * i : 0};
   /* hk reuploads {first vertex, first instance} and the draw index per
    * draw and republishes the vertex state when the linked VS reads them
    * (hk_cmd_draw.c:11291-11316, 11518-11522); a VS that reads neither
    * takes no per-draw state but the Index List */
   if (depth_mode && (linked_vs.uses_base_param || vs.part.info.uses_draw_id))
      FAIL("per-draw first vertex / draw id uniforms not written (hk_cmd_draw.c:"
           "11291-11316: a vertex program per draw)");
   if (depth_mode && !vs.nr_vbos)
      FAIL("tri_vs_depth reads no vertex buffer");

   /* The argument tables, one per stage (agx_metal.h), with the draw words
    * hk keeps in its root (hk_cmd_draw.c:11072-11172, 11331-11400) */
   void *vs_table_map, *fs_table_map;
   struct agx_bo *vs_table = bo_new(&dev, AGX_METAL_TABLE_SIZE, 64, 0,
                                    "metal_draw VS table", &vs_table_map);
   struct agx_bo *fs_table = bo_new(&dev, AGX_METAL_TABLE_SIZE, 64, 0,
                                    "metal_draw FS table", &fs_table_map);
   if (!vs_table || !fs_table)
      FAIL("table allocation failed");
   void *tables[] = {vs_table_map, fs_table_map};
   for (unsigned t = 0; t < 2; ++t) {
      uint8_t *m = tables[t];
      /* 11159-11160: no epilog discard, no read-only early reject */
      const uint16_t no_epilog_discard = UINT16_MAX;
      /* 11072-11078: the API sample mask, all samples (my choice: Metal's
       * default, as a pipeline without pSampleMask) */
      const uint16_t api_sample_mask = 0xffff;
      /* 11371-11399: hk_default_sample_positions(1) (9233-9238) */
      const uint32_t sample_positions = 0x88;
      const uint16_t provoking_u16 = provoking; /* 11339 */
      memcpy(m + AGX_METAL_DRAW_NO_EPILOG_DISCARD, &no_epilog_discard, 2);
      memcpy(m + AGX_METAL_DRAW_API_SAMPLE_MASK, &api_sample_mask, 2);
      memcpy(m + AGX_METAL_DRAW_SAMPLE_POSITIONS, &sample_positions, 4);
      memcpy(m + AGX_METAL_DRAW_PROVOKING, &provoking_u16, 2);
      /* alpha to coverage 0, depth never 0 (11109-11124), clip_z_coeff 0.0
       * (11090-11097: Metal's [0, 1] clip z), sample positions hi 0 */
      /* 6558-6570: one byte per varying slot */
      for (unsigned i = 0; i < VARYING_SLOT_MAX && i < 64; ++i)
         m[AGX_METAL_DRAW_UVS_INDEX + i] = linked_varyings.slots[i];
   }

   /* Texture 0 and sampler 0 of both stages, as metal_run binds them: a
    * linear 64x64 RGBA8 texture holding (4x, 4y, 128, 255) at texel (x, y),
    * the heaps (texture: null, ours; sampler: hk's reserved texel-fetch
    * sampler, nearest clamped), the records with the heap indices, and
    * hk's heap-pointer pair (hk_device.c:161-180) */
   uint64_t heap_pointers_va = 0;
   if (vs.indexed || fs.indexed) {
      const unsigned gen = agx_chip_descriptor_generation(CHIP);
      const unsigned sampler_size = agx_chip_sampler_heap_element_size(CHIP);
      void *tex_map, *theap_map, *sheap_map;
      struct agx_bo *tex = bo_new(&dev, W * H * 4, 4096, 0, "metal_draw texture", &tex_map);
      struct agx_bo *theap = bo_new(&dev, 2 * HK_TEXTURE_DESCRIPTOR_AGX3_SIZE, 64, 0,
                                    "metal_draw texture heap", &theap_map);
      struct agx_bo *sheap = bo_new(&dev, 2 * sampler_size, 64, 0,
                                    "metal_draw sampler heap", &sheap_map);
      if (!tex || !theap || !sheap || !sampler_size)
         FAIL("texture allocation failed");
      for (unsigned y = 0; y < H; ++y) {
         for (unsigned x = 0; x < W; ++x) {
            const uint8_t texel[4] = {4 * x, 4 * y, 128, 255};
            memcpy((uint8_t *)tex_map + (y * W + x) * 4, texel, 4);
         }
      }
      struct hk_native_texture_descriptor tdesc[2];
      if (!hk_set_null_native_texture(gen, &tdesc[0]) ||
          !pack_linear_2d(PIPE_FORMAT_R8G8B8A8_UNORM, tex->va->addr, W, H, W * 4,
                          &tdesc[1]))
         FAIL("texture descriptor");
      memcpy(theap_map, tdesc, sizeof(tdesc));
      struct hk_native_sampler_descriptor sdesc[2];
      const struct hk_native_sampler_state nearest = {
         .maximum_lod = 1000.0f,
         .maximum_anisotropy = 1,
         .magnify = AGX_FILTER_NEAREST,
         .minify = AGX_FILTER_NEAREST,
         .mip_filter = AGX_MIP_FILTER_NONE,
         .wrap_s = AGX_WRAP_CLAMP_TO_EDGE,
         .wrap_t = AGX_WRAP_CLAMP_TO_EDGE,
         .wrap_r = AGX_WRAP_CLAMP_TO_EDGE,
      };
      if (!hk_pack_native_txf_sampler(CHIP, &sdesc[0]) ||
          !hk_pack_native_sampler(CHIP, &sdesc[1], &nearest))
         FAIL("sampler descriptor");
      memcpy(sheap_map, &sdesc[0], sampler_size);
      memcpy((uint8_t *)sheap_map + sampler_size, &sdesc[1], sampler_size);
      for (unsigned t = 0; t < 2; ++t) {
         uint8_t *rec = (uint8_t *)tables[t] + AGX_METAL_TEXTURES_OFFSET;
         memcpy(rec + AGX_METAL_TEXTURE_DESCRIPTOR, &tdesc[1], sizeof(tdesc[1]));
         const uint32_t heap_index = 1;
         memcpy(rec + 64, &heap_index, 4); /* storage heap index */
         memcpy(rec + 68, &heap_index, 4); /* sampled heap index */
         uint8_t *srec = (uint8_t *)tables[t] + AGX_METAL_SAMPLERS_OFFSET;
         memcpy(srec, &sdesc[1], 8);
         const uint16_t sampler_index = 1;
         memcpy(srec + AGX_METAL_SAMPLER_HEAP_INDEX, &sampler_index, 2);
      }
      const uint64_t pointers[2] = {theap->va->addr, sheap->va->addr};
      heap_pointers_va = arena_upload(&data, pointers, sizeof(pointers), 8);
      if (!heap_pointers_va)
         FAIL("out of memory");
   }

   /* the coefficient bindings: hk_cmd_draw.c:11421-11462 */
   uint64_t varyings = 0;
   bool generate_primitive_id = false;
   if (cf->nr_bindings) {
      const size_t linkage_size =
         AGX_CF_BINDING_HEADER_LENGTH + cf->nr_bindings * AGX_CF_BINDING_LENGTH;
      void *t;
      varyings = arena_alloc(&usc, linkage_size, 64, &t);
      if (!varyings)
         FAIL("out of USC memory");
      agx_link_varyings_vs_fs(t, &linked_varyings, vs.uvs.user_size,
                              &linked_fs.cf, provoking, 0, &generate_primitive_id);
      /* 11445-11454: G17G perspective bindings take shade model 5 */
      struct agx_cf_binding_packed *packed =
         (void *)((uint8_t *)t + AGX_CF_BINDING_HEADER_LENGTH);
      for (unsigned i = 0; i < cf->nr_bindings; ++i) {
         const struct agx_cf_binding *b = &cf->bindings[i];
         if (b->smooth && b->perspective)
            packed[i].opaque[0] = (packed[i].opaque[0] & ~BITFIELD_RANGE(2, 3)) | (5u << 2);
      }
   }

   /* the uniform ranges: hk_g17p_graphics_uniform_ranges
    * (hk_cmd_buffer.c:2666-2973). The argument table stands where hk has
    * its root (2922-2933, hk_agx3_ioto_program_core.c:353-367). */
   const uint64_t vs_table_ptr = vs_table->va->addr, fs_table_ptr = fs_table->va->addr;
   const uint64_t vs_table_ptr_va = arena_upload(&data, &vs_table_ptr, 8, 8);
   const uint64_t fs_table_ptr_va = arena_upload(&data, &fs_table_ptr, 8, 8);
   struct agx3_ioto_uniform_range vs_ranges[8], fs_ranges[8];
   size_t vs_count = 0, fs_count = 0;
   /* 2906-2920: the heaps' pair at half 0 for a shader reading through them */
   if (vs.indexed)
      vs_ranges[vs_count++] = (struct agx3_ioto_uniform_range){
         AGX_METAL_TEXTURE_HEAP_UNIFORM, 8, heap_pointers_va};
   if (fs.indexed)
      fs_ranges[fs_count++] = (struct agx3_ioto_uniform_range){
         AGX_METAL_TEXTURE_HEAP_UNIFORM, 8, heap_pointers_va};
   if (vs.nr_vbos) {
      /* The vertex buffer: tri_vs's triangle, red, green, blue. Each
       * attribute slot's base and clamp as hk computes them
       * (hk_cmd_draw.c:11190-11240, agx_calculate_vbo_clamp) and publishes
       * them (hk_cmd_buffer.c:2697-2725): bases from the vertex ABI's
       * start, clamps after them */
      struct {
         float pos[2];
         uint8_t colour[4];
      } vertices[3] = {
         {{-1, -1}, {255, 0, 0, 255}},
         {{1, -1}, {0, 255, 0, 255}},
         {{-1, 1}, {0, 0, 255, 255}},
      };
      static_assert(sizeof(vertices[0]) == 12, "the test stride");
      /* the depth mode: the three draws' nine vertices in one buffer */
      const void *vb_data = depth_mode ? (const void *)depth_vertices : (const void *)vertices;
      const size_t vb_size = depth_mode ? sizeof(depth_vertices) : sizeof(vertices);
      const uint64_t vb = arena_upload(&data, vb_data, vb_size, 16);
      uint64_t bases[AGX_MAX_VBUFS] = {0};
      uint32_t clamps[AGX_MAX_VBUFS] = {0};
      for (unsigned slot = 0; slot < vs.nr_vbos; ++slot) {
         bases[slot] = AGX_ZERO_PAGE_ADDRESS;
         clamps[slot] = 0;
      }
      u_foreach_bit64(a, vs.attribs_read) {
         const unsigned slot = util_bitcount64(vs.attribs_read & BITFIELD64_MASK(a));
         clamps[slot] = agx_calculate_vbo_clamp(vb, test_attribs[a].format,
                                                vb_size, vb_stride,
                                                test_attribs[a].offset, &bases[slot]);
      }
      vs_ranges[vs_count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = AGX_METAL_VERTEX_UNIFORM_BASE + AGX_ABI_VUNI_VBO_BASE(0),
         .size_halfs = 4 * vs.nr_vbos,
         .address = arena_upload(&data, bases, 8 * vs.nr_vbos, 8),
      };
      vs_ranges[vs_count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = AGX_METAL_VERTEX_UNIFORM_BASE +
                        AGX_ABI_VUNI_VBO_CLAMP(vs.nr_vbos, 0),
         .size_halfs = 2 * vs.nr_vbos,
         .address = arena_upload(&data, clamps, 4 * vs.nr_vbos, 4),
      };
      if (!vb)
         FAIL("out of memory");
   }
   if (linked_vs.uses_base_param) {
      /* 2731-2739, hk_cmd_draw.c:11291-11310, hk_cmd_upload.c:149-158:
       * {first vertex, first instance} of the draw */
      const uint32_t params[] = {draw.start, draw.start_instance};
      vs_ranges[vs_count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = AGX_METAL_VERTEX_UNIFORM_BASE +
                        AGX_ABI_VUNI_FIRST_VERTEX(vs.nr_vbos),
         .size_halfs = 4,
         .address = arena_upload(&data, params, sizeof(params), 4),
      };
   }
   if (vs.part.info.uses_draw_id) {
      /* 2740-2756, hk_cmd_upload.c:172-189: the draw index's dword */
      const uint32_t draw_id = 0;
      vs_ranges[vs_count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = AGX_METAL_VERTEX_UNIFORM_BASE + AGX_ABI_VUNI_DRAW_ID(vs.nr_vbos),
         .size_halfs = 2,
         .address = arena_upload(&data, &draw_id, sizeof(draw_id), 4),
      };
   }
   vs_ranges[vs_count++] = (struct agx3_ioto_uniform_range){vs.table_uniform, 4, vs_table_ptr_va};
   fs_ranges[fs_count++] = (struct agx3_ioto_uniform_range){fs.table_uniform, 4, fs_table_ptr_va};
   for (unsigned i = 0; i < vs_count; ++i) {
      if (!vs_ranges[i].address)
         FAIL("out of memory");
   }
   if (!fs_table_ptr_va)
      FAIL("out of memory");

   uint64_t vertex_program, fragment_program;
   if (!build_graphics_program(&linked_vs, &vs.part, vs_code->va->addr, false, &tib,
                               vs_ranges, vs_count, &ioto, &vertex_program) ||
       !build_graphics_program(&linked_fs, &fs.part, fs_code->va->addr, true, &tib,
                               fs_ranges, fs_count, &ioto, &fragment_program))
      return 1;

   /* the render target: linear (my choice; hk renders to linear images,
    * hk_cmd_draw.c:4960-4962), 64x64, ail's linear layout */
   struct ail_layout layout = {
      .width_px = W,
      .height_px = H,
      .depth_px = 1,
      .sample_count_sa = 1,
      .levels = 1,
      .tiling = AIL_TILING_LINEAR,
      .format = rt_format,
   };
   ail_make_miptree(&layout);
   void *rt_map;
   struct agx_bo *rt = bo_new(&dev, layout.size_B, 4096, 0, "metal_draw target", &rt_map);
   if (!rt)
      FAIL("target allocation failed");
   memset(rt_map, 0x5a, layout.size_B); /* not the clear colour */
   struct hk_native_pbe_descriptor pbe;
   if (!pack_eot_pbe(&layout, rt_format, rt->va->addr, &pbe))
      FAIL("EOT PBE refused (hk_image_view.c:933-935: eot_pbe_valid)");

   /* The depth mode's attachment: a VK_FORMAT_D32_SFLOAT image as hk lays it
    * out (hk_image.c:1620-1647): the M5 layout policy (1624-1625), GPU
    * tiling for VK_IMAGE_TILING_OPTIMAL (1366-1375; hk renders depth only
    * tiled, hk_cmd_draw.c:4846 "must tile"), Z32_FLOAT unchanged by
    * hk_padded_image_format (hk_image.h:221-240), renderable, writeable
    * when uncompressed. Uncompressed (my choice): the layout hk gives a
    * depth image with HOST_TRANSFER usage (hk_image.c:461-474; zink's depth
    * images, hk_g17p_compression.h:218-223), which the CPU reads back with
    * ail_detile (hk_image.c:2455-2475). */
   struct ail_layout z_layout = {
      .policy = ail_layout_policy_for_descriptor_generation(
         agx_chip_descriptor_generation(CHIP)),
      .tiling = AIL_TILING_GPU,
      .compressed = false,
      .format = PIPE_FORMAT_Z32_FLOAT,
      .width_px = W,
      .height_px = H,
      .depth_px = 1,
      .levels = 1,
      .sample_count_sa = 1,
      .writeable_image = true,
      .renderable = true,
   };
   void *z_map = NULL;
   struct agx_bo *z_bo = NULL;
   if (depth_mode) {
      ail_make_miptree(&z_layout);
      /* hk_image_plane_add_req: 128-byte plane alignment
       * (hk_image_layout_core.h:12); my choice: 4096 as the target */
      z_bo = bo_new(&dev, z_layout.size_B, 4096, 0, "metal_draw depth", &z_map);
      if (!z_bo)
         FAIL("depth allocation failed");
      memset(z_map, 0x5a, z_layout.size_B); /* not a depth the test expects */
      printf("depth: %zu bytes at %#" PRIx64 ", layer stride %u, tile %ux%u, "
             "level 0 stride %u el\n", (size_t)z_layout.size_B, z_bo->va->addr,
             (unsigned)z_layout.layer_stride_B, z_layout.tilesize_el[0].width_el,
             z_layout.tilesize_el[0].height_el, z_layout.stride_el[0]);
   }

   /* the tile programs: hk_begin_rendering (hk_cmd_draw.c:4754-4779) */
   struct agx_bg_eot_cache cache;
   agx_bg_eot_init(&cache, &dev);
   struct tile_program clear, store;
   if (!build_tile_program(&cache, &tib, false, NULL, &data, &ioto, &clear) ||
       !build_tile_program(&cache, &tib, true, &pbe, &data, &ioto, &store))
      return 1;
   /* hk builds the partial background program as a LOAD of the target
    * (2749-2752: load |= partial_render) and the partial end-of-tile one as
    * a STORE (2741). my choice: the clear program for the partial
    * background, the store program for the partial end of tile; they only
    * run if the kernel splits this render. */
   const struct tile_program partial_bg = clear, partial_eot = store;

   /* the VDM stream */
   void *vdm_map;
   struct agx_bo *vdm_bo = bo_new(&dev, 16384, 4096, 0, "metal_draw VDM", &vdm_map);
   if (!vdm_bo)
      FAIL("VDM allocation failed");
   uint8_t *out = vdm_map;

   /* hk_cs_init_graphics (hk_cmd_buffer.c:4463-4541): the barrier, then
    * the HAL300 depth/stencil and W clamp / cull 2 PPP state */
   struct agx_vdm_barrier_core barrier;
   if (!agx_vdm_barrier_core_pack(CHIP, &barrier))
      FAIL("no VDM barrier");
   memcpy(out, barrier.bytes, barrier.length);
   out += barrier.length;
   {
      struct agx_ppp_w_clamp_cull2_core initial;
      const struct agx_ppp_w_clamp_cull2_fields fields = {
         .w_clamp_raw = 0,             /* 4500 */
         .cull2_raw = UINT32_C(0x80),  /* 4501 */
      };
      struct agx_ppp_hal300_depth_stencil_core depth_stencil;
      const struct agx_ppp_hal300_depth_stencil_fields ds_fields = { /* 4504-4511 */
         .fragment_control_raw = UINT32_C(0x000007aa),
         .fragment_front_face_raw = UINT32_C(0xe2e00000),
         .fragment_back_face_raw = UINT32_C(0xf0c00000),
         .fragment_front_stencil_raw = UINT32_C(0x00023020),
         .fragment_back_stencil_raw = UINT32_C(0x0001ffff),
      };
      if (!agx_ppp_hal300_depth_stencil_core_pack(CHIP, &ds_fields, &depth_stencil) ||
          !agx_ppp_w_clamp_cull2_core_pack(CHIP, &fields, &initial))
         FAIL("no HAL300 initial PPP payload");
      const uint64_t ds_gpu = arena_upload(&vdm_state, depth_stencil.bytes,
                                           depth_stencil.length, AGX_PPP_HEADER_ALIGN);
      const uint64_t gpu = arena_upload(&vdm_state, initial.bytes, initial.length,
                                        AGX_PPP_HEADER_ALIGN);
      if (!ds_gpu || !gpu || !hk_ppp_emit_state(CHIP, &out, ds_gpu, depth_stencil.length) ||
          !hk_ppp_emit_state(CHIP, &out, gpu, initial.length))
         FAIL("initial PPP state");
   }

   /* the vertex state: hk_agx3_publish_vertex_state (hk_cmd_draw.c:10839-
    * 10982) with hk_cs_init_graphics' active context selector (4407-4413) */
   {
      if ((vertex_program & 0x3f) || vertex_program >= (UINT64_C(1) << 48))
         FAIL("vertex program address");
      struct agx_vdm_state_update_draw_info info = {
         .source_layout = AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT,
         .draw_path = AGX_VDM_STATE_UPDATE_DRAW_DIRECT_NONINDEXED,
         .rasterization_enabled = true, /* hk_native_vertex_template.h:11-16 */
         .raw_provoking_selector = provoking,
         .template_info = vprogram.template_info,
      };
      info.template_info.pipeline = vertex_program;
      info.template_info.raw_vs_output_flag_6 = generate_primitive_id;
      info.template_info.raw_vs_output_count_1_extra = generate_primitive_id;
      info.template_info.raw_active_context_selector = UINT32_MAX;
      struct agx_vdm_state_update encoded;
      if (!agx_vdm_state_update_draw_pack(CHIP, &info, &encoded))
         FAIL("vertex state update refused");
      memcpy(out, encoded.bytes, encoded.length);
      out += encoded.length;
   }

   /* the viewport and scissor: hk_flush_vp_state (hk_cmd_draw.c:8031-8175)
    * and hk_emit_hal300_vp_state (7897-8002). my choice: Metal's viewport
    * (0, 0, 64, 64, 0, 1) with its y pointing up, as the Vulkan viewport
    * (x 0, y 64, width 64, height -64, depth 0..1); Metal's default scissor,
    * the whole target. Depth bias zero (11714-11758: constant 0 / factor 1). */
   const float vp_x = 0, vp_y = H, vp_w = W, vp_h = -H, vp_min_z = 0, vp_max_z = 1;
   uint8_t scissor_array[AGX_PPP_HAL300_SCISSOR_RECORD_LENGTH];
   uint8_t depth_bias_array[AGX_PPP_HAL300_DEPTH_BIAS_RECORD_LENGTH];
   {
      unsigned minx = MIN2(vp_x, vp_x + vp_w), miny = MIN2(vp_y, vp_y + vp_h);
      unsigned maxx = MAX2(vp_x, vp_x + vp_w), maxy = MAX2(vp_y, vp_y + vp_h);
      minx = MIN2(minx, W); maxx = MIN2(maxx, W); /* 8087-8092 */
      miny = MIN2(miny, H); maxy = MIN2(maxy, H);
      minx = MAX2(minx, 0); miny = MAX2(miny, 0); /* 8094-8102: scissor */
      maxx = MIN2(maxx, W); maxy = MIN2(maxy, H);
      minx = MIN2(minx, maxx); miny = MIN2(miny, maxy); /* 8104-8110 */

      const struct agx_ppp_hal300_scissor_record_fields sfields = { /* 8128-8144 */
         .max_x = maxx, .min_x = minx, .max_y = maxy, .min_y = miny,
         .min_z_raw = fui(0.0f), .max_z_raw = fui(1.0f),
      };
      struct agx_ppp_hal300_scissor_record srec;
      const struct agx_ppp_hal300_depth_bias_record_fields bfields = {0};
      struct agx_ppp_hal300_depth_bias_record brec;
      if (!agx_ppp_hal300_scissor_record_pack(CHIP, &sfields, &srec) ||
          !agx_ppp_hal300_depth_bias_record_pack(CHIP, &bfields, &brec))
         FAIL("scissor/depth bias record");
      memcpy(scissor_array, srec.bytes, sizeof(scissor_array));
      memcpy(depth_bias_array, brec.bytes, sizeof(depth_bias_array));

      const uint64_t scissor_base = arena_upload(&data, scissor_array, sizeof(scissor_array), 64);
      const uint64_t depth_bias_base =
         arena_upload(&data, depth_bias_array, sizeof(depth_bias_array), 64);
      struct agx_ppp_hal300_depth_bias_scissor_bases bases;
      const struct agx_ppp_hal300_depth_bias_scissor_bases_fields base_fields = {
         .depth_bias_base = depth_bias_base,
         .scissor_base = scissor_base,
      };
      if (!scissor_base || !depth_bias_base ||
          !agx_ppp_hal300_depth_bias_scissor_bases_pack(CHIP, &base_fields, &bases))
         FAIL("scissor bases");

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
      if (!agx_ppp_viewport_payload_core_pack(CHIP, &vfields, &viewport))
         FAIL("viewport payload");
      const uint64_t bases_gpu =
         arena_upload(&vdm_state, bases.bytes, bases.length, AGX_PPP_HEADER_ALIGN);
      const uint64_t viewport_gpu =
         arena_upload(&vdm_state, viewport.bytes, viewport.length, AGX_PPP_HEADER_ALIGN);
      /* 7994-7995: the viewport first, then the bases */
      if (!bases_gpu || !viewport_gpu ||
          !hk_ppp_emit_state(CHIP, &out, viewport_gpu, viewport.length) ||
          !hk_ppp_emit_state(CHIP, &out, bases_gpu, bases.length))
         FAIL("viewport PPP state");
   }

   /* the graphics core: hk_flush_ppp_state's M5 branch (hk_cmd_draw.c:
    * 9397-9834) */
   {
      const struct agx_unlinked_uvs_layout *uvs = &vs.uvs;
      const bool psiz = uvs->group_offs[UVS_LAYER_VIEWPORT] == uvs->group_offs[UVS_PSIZ] + 1;
      const unsigned clip_words = uvs->size >= uvs->group_offs[UVS_CLIP_DIST]
         ? uvs->size - uvs->group_offs[UVS_CLIP_DIST] : 0;
      const unsigned components = uvs->user_size;
      const bool layer_word =
         uvs->group_offs[UVS_CLIP_DIST] == uvs->group_offs[UVS_LAYER_VIEWPORT] + 1;
      const bool vertex_layout = components <= 124 && uvs->size <= 128 && /* 9419-9429 */
         clip_words <= 8 && uvs->group_offs[UVS_POSITION] == 0 &&
         uvs->group_offs[UVS_VARYINGS] == 4 &&
         uvs->group_offs[UVS_PSIZ] == 4 + components &&
         uvs->group_offs[UVS_LAYER_VIEWPORT] == 4 + components + psiz &&
         uvs->group_offs[UVS_CLIP_DIST] == 4 + components + psiz + layer_word &&
         uvs->size == 4 + components + psiz + layer_word + clip_words &&
         uvs->osel.opaque[0] == ((psiz ? 0x40000 : 0) | (layer_word ? 0x180000 : 0) |
                                 ((UINT32_C(1) << clip_words) - 1));
      const bool smooth_ok = smooth_varyings_supported(cf, uvs, &linked_varyings, provoking);
      const struct agx_cf_binding *color =
         cf->nr_bindings >= 1 && cf->nr_bindings <= 3 ? &cf->bindings[cf->nr_bindings - 1]
                                                      : NULL;
      bool color_varying = vertex_layout && components <= 8 && components && color && /* 9434-9460 */
         color->slot != VARYING_SLOT_POS && varyings && smooth_ok &&
         linked_varyings.counts_16.opaque[0] == 0 &&
         linked_varyings.counts_32.opaque[0] ==
            (components << (!color->smooth ? 8 : color->perspective ? 0 : 16));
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
            (!color->perspective || (cf->nr_bindings >= 2 &&
                                     cf->bindings[0].slot == VARYING_SLOT_POS &&
                                     cf->bindings[0].offset == 3));
      }
      bool general_varyings = vertex_layout && cf->nr_bindings && varyings && /* 9464-9484 */
         smooth_ok && linked_varyings.counts_16.opaque[0] == 0;
      if (general_varyings) {
         for (unsigned i = 0; i < cf->nr_bindings; ++i) {
            const struct agx_cf_binding *b = &cf->bindings[i];
            const bool user =
               (b->slot >= VARYING_SLOT_VAR0 && b->slot <= VARYING_SLOT_VAR31) ||
               b->slot == VARYING_SLOT_LAYER || b->slot == VARYING_SLOT_VIEWPORT ||
               b->slot == VARYING_SLOT_CLIP_DIST0 || b->slot == VARYING_SLOT_CLIP_DIST1 ||
               b->slot == VARYING_SLOT_CULL_PRIMITIVE ||
               b->slot == VARYING_SLOT_CULL_PRIMITIVE + 1;
            general_varyings &= b->slot == VARYING_SLOT_POS || user ||
               b->slot == VARYING_SLOT_PNTC || b->slot == VARYING_SLOT_PRIMITIVE_ID;
         }
      }
      const bool no_varyings = vertex_layout && !cf->nr_bindings && !cf->nr_cf && /* 9485-9486 */
         !cf->reads_z && !varyings;
      const bool reads_rhw = cf->nr_bindings && cf->bindings[0].slot == VARYING_SLOT_POS &&
         cf->bindings[0].offset == 3;
      bool system_varyings = vertex_layout && cf->nr_bindings && varyings && /* 9490-9517 */
         linked_varyings.counts_32.opaque[0] == 0 && linked_varyings.counts_16.opaque[0] == 0;
      if (system_varyings) {
         unsigned position_mask = 0;
         for (unsigned i = 0; i < cf->nr_bindings; ++i) {
            const struct agx_cf_binding *b = &cf->bindings[i];
            if (b->slot != VARYING_SLOT_POS || b->count != 1 || !b->smooth ||
                b->perspective || b->cf_base != i || (b->offset != 2 && b->offset != 3) ||
                (b->offset == 3 && i != 0) || (position_mask & (1u << b->offset))) {
               system_varyings = false;
               break;
            }
            position_mask |= 1u << b->offset;
         }
         system_varyings &= cf->nr_cf == cf->nr_bindings &&
            ((position_mask & (1u << 2)) != 0) == cf->reads_z;
      }
      const unsigned fragment_pass = linked_fs.fragment_control.opaque[0] >> 29;
      printf("PPP profile: vertex_layout %u color %u general %u system %u none %u, "
             "counts %#x/%#x, varyings %#" PRIx64 "\n", vertex_layout, color_varying,
             general_varyings, system_varyings, no_varyings,
             linked_varyings.counts_32.opaque[0], linked_varyings.counts_16.opaque[0],
             varyings);
      /* 9601-9672 (one target, one sample, bounded viewport; the depth
       * mode's D32_SFLOAT passes depth_format, 9524-9526) */
      if ((!no_varyings && !system_varyings && !color_varying && !general_varyings) ||
          fragment_pass > AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH)
         FAIL("draw outside hk's native M5 colour/depth PPP profile");

      struct agx_ppp_hal300_graphics_fields fields;
      memset(&fields, 0, sizeof(fields)); /* 9688-9774 */
      fields.flat_shading_vertex = provoking;
      fields.viewport_count = 1;
      fields.general_varyings = general_varyings;
      fields.cf_register_count = cf->nr_cf;
      fields.varying_counts_32 = linked_varyings.counts_32.opaque[0];
      fields.varying_counts_16 = linked_varyings.counts_16.opaque[0];
      fields.output_select = uvs->osel.opaque[0] | linked_fs.osel.opaque[0];
      fields.uvs_words = uvs->size;
      fields.fragment_program = fragment_program;
      fields.varying_table = varyings;
      fields.cf_binding_count = cf->nr_bindings;
      fields.fragment_ti_spill_B = 0;   /* no preamble */
      fields.fragment_ti_staging_B = 0;
      fields.no_color_attachment = false; /* one colour target */
      fields.no_color_writes = linked_fs.g17p_colour_classes == 0;
      fields.scissor_enable = true;      /* !discard */
      fields.depth_bias_enable = false;
      /* my choice: Metal's default depth clip mode, clip */
      fields.depth_clip_disable = false;
      fields.polygon_mode = AGX_POLYGON_MODE_FILL; /* 7790-7802: fill */
      fields.primitive_msaa = false;
      fields.line_width = agx_pack_line_width(1.0f); /* Vulkan's default width */
      fields.rasterizer_discard = false;
      fields.cull_mode = 0; /* my choice: Metal's default MTLCullModeNone */
      /* my choice: Metal's default front winding, clockwise (no culling) */
      fields.front_face_ccw = false;
      fields.point_size_output = psiz;
      fields.layer_output = layer_word;
      fields.clip_distance_words = clip_words;
      fields.needs_primitive_id = generate_primitive_id;
      fields.object_type = AGX_PPP_HAL300_TRIANGLES;
      fields.vertex_varying_components = components;
      fields.fragment_varying_components = color_varying ? components : 0;
      fields.interpolation = !color_varying || color->perspective ? AGX_PPP_HAL300_SMOOTH
                             : color->smooth ? AGX_PPP_HAL300_LINEAR
                                             : AGX_PPP_HAL300_FLAT;
      fields.fragment_pass = fragment_pass;
      fields.tag_write_disable = (linked_fs.fragment_control.opaque[0] & BITFIELD_BIT(21)) != 0;
      fields.disable_tri_merging =
         (linked_fs.fragment_control.opaque[0] & BITFIELD_BIT(26)) != 0;
      fields.fragment_writes_depth = fs.epilog.write_z;
      /* hk takes writes_memory from the NIR (hk_shader.c:5024), which
       * agx_metal_compile does not export; the tritest fragment functions
       * write no memory */
      fields.fragment_depth_mode = agx_ppp_fragment_depth_mode(
         agx_translate_depth_layout(fs.part.info.depth_layout),
         fs.part.info.early_fragment_tests, false);
      fields.fragment_reads_depth = cf->reads_z;
      fields.fragment_reads_reciprocal_w = reads_rhw;
      /* 9528-9532, 9763-9765: the test is active with a depth attachment
       * and the test enabled; hk passes the VkCompareOp as is
       * (VK_COMPARE_OP_LESS = 1 = AGX_ZS_FUNC_LESS). The depth mode
       * (the user's): Metal's MTLCompareFunctionLess, depthWriteEnabled. */
      fields.depth_active = depth_mode;
      fields.depth_compare = depth_mode ? AGX_ZS_FUNC_LESS : 0;
      fields.depth_write = depth_mode;
      fields.stencil_active = false;
      fields.front_stencil = stencil_face_disabled();
      fields.back_stencil = stencil_face_disabled();
      fields.visibility_mode = 0;
      fields.visibility_index = 0;

      struct agx_ppp_hal300_graphics_core state;
      if (!agx_ppp_hal300_graphics_core_pack(CHIP, &fields, &state))
         FAIL("HAL300 graphics core refused");
      if (getenv("AGX_METAL_DUMP_VDM")) { /* as agx_metal_render.c (debugging) */
         fprintf(stderr, "agx_metal: graphics core:");
         for (unsigned i = 0; i + 4 <= sizeof(state.bytes); i += 4) {
            uint32_t w;
            memcpy(&w, state.bytes + i, 4);
            fprintf(stderr, "%s%08x", i % 32 ? " " : "\n  ", w);
         }
         fprintf(stderr, "\n");
      }
      /* 9811-9827: every record (none latched yet), from a 64-byte aligned
       * VDM pool upload */
      const uint64_t upload = arena_upload(&vdm_state, state.bytes, sizeof(state.bytes), 64);
      if (!upload)
         FAIL("out of memory");
      for (unsigned i = 0; i < AGX_PPP_HAL300_GRAPHICS_RECORDS; ++i) {
         if (!hk_ppp_emit_state(CHIP, &out, upload + state.offsets[i], state.lengths[i]))
            FAIL("graphics core PPP record %u", i);
      }
   }

   /* the draws: hk_draw_impl (hk_cmd_draw.c:13077-13121). For the depth
    * mode's draws 2 and 3 nothing hk flushes is dirty: no shader, root,
    * draw parameter or dynamic state changes (11518-11526: no vertex state
    * update; 11764-11776: no viewport); the graphics core is the latched
    * one (9774-9777: hk_flush_ppp_state returns); the render resources
    * repeat (1843-1847). Each takes only its Index List. */
   const enum agx_chip record_chip = agx_vdm_index_list_record_chip(CHIP);
   for (unsigned i = 0; i < draw_count; ++i) {
      if (!agx_vdm_draw_supported(record_chip, draws[i], topology))
         FAIL("draw %u refused", i);
      out = (uint8_t *)agx_vdm_draw((uint32_t *)out, record_chip, draws[i], topology, 0);
   }
   /* hk_cmd_buffer_emit_vdm_terminate (hk_cmd_buffer.c:844-865) */
   struct agx_vdm_stream_terminate_core terminate;
   if (!agx_vdm_stream_terminate_core_pack(CHIP, &terminate))
      FAIL("no VDM terminator");
   memcpy(out, terminate.bytes, terminate.length);
   out += terminate.length;
   const size_t vdm_length = out - (uint8_t *)vdm_map;
   printf("VDM stream at %#" PRIx64 ", %zu bytes:", vdm_bo->va->addr, vdm_length);
   for (size_t i = 0; i < vdm_length; i += 4) {
      uint32_t w;
      memcpy(&w, (uint8_t *)vdm_map + i, 4);
      printf("%s%08x", i % 32 ? " " : "\n  ", w);
   }
   printf("\n");

   /* the render command: hk_cs_init_graphics' tile resources
    * (hk_cmd_buffer.c:4425-4448), hk_m5_note_render_resources
    * (hk_cmd_draw.c:1750-1854), hk_queue.c:2067-2102 and
    * asahi_fill_vdm_command (206-404) */
   const struct tile_program *programs[] = {&clear, &partial_bg, &store, &partial_eot};
   struct drm_asahi_render_program tile_resources = {
      .stage = 1,
      .imageblock_bytes = tib.tile_size * tib.sample_size_B * tib.nr_samples,
      .multisample_bytes = 0, /* one sample */
   };
   for (unsigned i = 0; i < ARRAY_SIZE(programs); i++) {
      tile_resources.primary_bytes =
         MAX2(tile_resources.primary_bytes, programs[i]->primary_storage_B);
      tile_resources.secondary_bytes =
         MAX2(tile_resources.secondary_bytes, programs[i]->staging_storage_B);
   }
   struct drm_asahi_render_program_v2 draw_resources[2] = {
      [1] = {
         .legacy = {
            .stage = 1,
            .threadgroup_bytes = tile_resources.threadgroup_bytes,
            .imageblock_bytes = tile_resources.imageblock_bytes,
            .multisample_bytes = tile_resources.multisample_bytes,
         },
      },
   };
   draw_resources[0].legacy.primary_bytes =
      MAX2(linked_vs.scratch_size, linked_vs.agx3_spectpr_scratch_size);
   /* hk_m5_vertex_secondary_storage (1714-1727) */
   draw_resources[0].legacy.secondary_bytes =
      (linked_vs.g17p_compiler_d_valid ? linked_vs.g17p_compiler_d : linked_vs.nr_gprs) * 2;
   draw_resources[1].legacy.primary_bytes =
      MAX2(linked_fs.scratch_size, linked_fs.agx3_spectpr_scratch_size);

   uint8_t payload[2048];
   size_t len = 0;
   if (dev.params.features & DRM_ASAHI_FEATURE_RENDER_RESOURCES) {
      const bool v2 = dev.params.features & DRM_ASAHI_FEATURE_RENDER_RESOURCES_V2;
      const struct drm_asahi_render_program_v2 tile_v2 = {.legacy = tile_resources};
      const size_t tile_bytes = v2 ? sizeof(tile_v2) : sizeof(tile_resources);
      const struct drm_asahi_render_program legacy[2] = {draw_resources[0].legacy,
                                                         draw_resources[1].legacy};
      const size_t draw_bytes = v2 ? sizeof(draw_resources) : sizeof(legacy);
      const struct drm_asahi_cmd_header rh = {
         .cmd_type = v2 ? DRM_ASAHI_SET_RENDER_RESOURCES_V2 : DRM_ASAHI_SET_RENDER_RESOURCES,
         .size = draw_bytes + tile_bytes,
         .vdm_barrier = DRM_ASAHI_BARRIER_NONE,
         .cdm_barrier = DRM_ASAHI_BARRIER_NONE,
      };
      memcpy(payload + len, &rh, sizeof(rh));
      len += sizeof(rh);
      memcpy(payload + len, v2 ? (const void *)&tile_v2 : (const void *)&tile_resources,
             tile_bytes);
      len += tile_bytes;
      memcpy(payload + len, v2 ? (const void *)draw_resources : (const void *)legacy,
             draw_bytes);
      len += draw_bytes;
   }

   /* hk_cmd_buffer_end_graphics (hk_cmd_buffer.h:2584-2593): the scissor and
    * depth bias arrays the ISP reads */
   const uint64_t isp_scissor = arena_upload(&data, scissor_array, sizeof(scissor_array), 64);
   const uint64_t isp_zbias = arena_upload(&data, depth_bias_array, sizeof(depth_bias_array), 64);
   /* hk always gives the occlusion query table (hk_queue.c:357,
    * hk_device.c:1246-1248) */
   void *oq_map;
   struct agx_bo *oq = bo_new(&dev, AGX_MAX_OCCLUSION_QUERIES * sizeof(uint64_t), 64, 0,
                              "metal_draw occlusion queries", &oq_map);
   if (!isp_scissor || !isp_zbias || !oq)
      FAIL("out of memory");

   struct drm_asahi_cmd_render cmd;
   memset(&cmd, 0, sizeof(cmd));
   /* 211-214: the full VA (no low window on M5, hk_cmd_pool.h:97-100) */
   cmd.vdm_ctrl_stream_base = vdm_bo->va->addr;
   agx_pack(&cmd.ppp_ctrl, CR_PPP_CONTROL, cfg) { /* 216-219 */
      cfg.enable_w_clamp = true;
      cfg.fixed_point_format = 1;
   }
   cmd.width_px = W; /* 227-241: the render area */
   cmd.height_px = H;
   cmd.isp_bgobjvals = 0x300; /* hk_cmd_draw.c:4781 */
   /* 246-247, hk_cmd_draw.c:3073-3110: no depth/stencil, or the depth
    * mode's: loadOp CLEAR, storeOp STORE. hk_pack_zls_control forces the
    * store (3083-3089) and loads for LOAD, partial renders or an incomplete
    * render area (3091-3092: none here); EndRendering puts the precise
    * word of a single-stream pass, hk_pack_zls_control_final with
    * later_stream false (5348-5357, 3486-3509), which is the same word:
    * store, no load. compress/tiling/format from the layout
    * (agx_helpers.h:118-145). No stencil (s_layout NULL). */
   struct agx_zls_control_packed zls_control;
   struct agx_zls zls = {.z_store = depth_mode, .z_load = false};
   agx_pack_zls_control(&zls_control, depth_mode ? &z_layout : NULL, NULL, &zls);
   memcpy(&cmd.zls_ctrl, &zls_control, sizeof(zls_control));
   /* hk_begin_rendering (hk_cmd_draw.c:4789-4870): the depth base at layer
    * 0, level 0 (4807-4809); the layer stride in pages,
    * ((pages - 1) << 14) | 1 (4816-4817), or 0 for a sub-page single layer
    * (4842-4844); uncompressed: no metadata (4848). The clear depth, Z32:
    * fui (4865-4870). hk_merge_render_iview: the ZLS size is the depth
    * view's (3065-3068). */
   uint64_t depth_base = 0;
   uint32_t depth_stride = 0, isp_bgobjdepth = 0, zls_width = 0, zls_height = 0;
   if (depth_mode) {
      depth_base = z_bo->va->addr + ail_get_layer_level_B(&z_layout, 0, 0);
      const unsigned stride_pages = z_layout.layer_stride_B / AIL_PAGESIZE;
      depth_stride = stride_pages ? ((stride_pages - 1) << 14) | 1 : 0;
      isp_bgobjdepth = fui(depth_clear);
      zls_width = W;
      zls_height = H;
   }
   cmd.depth.base = depth_base; /* hk_queue.c:269-272 */
   cmd.depth.stride = depth_stride;
   cmd.depth.comp_base = 0;
   cmd.depth.comp_stride = 0;
   /* 250-261, hk_drm_render_core.c:49-70 */
   cmd.isp_zls_pixels = hk_drm_m5_zls_pixels(zls_width, zls_height, depth_base, 0, 0, 0);
   cmd.isp_bgobjdepth = hk_drm_g17p_depth_clear(isp_bgobjdepth, depth_base, 0, 0, 0);
   if (depth_mode)
      printf("ZLS control %#" PRIx64 ", depth stride %#x, zls pixels %#x, "
             "clear depth %#x\n", (uint64_t)cmd.zls_ctrl, cmd.depth.stride,
             cmd.isp_zls_pixels, cmd.isp_bgobjdepth);
   /* 286-291: the whole pass, at most four primitives (one, or the depth
    * mode's three) */
   if (dev.params.features & DRM_ASAHI_FEATURE_FEW_PRIMITIVES)
      cmd.flags |= DRM_ASAHI_RENDER_FEW_PRIMITIVES;
   agx_tilebuffer_set_drm_cmd(&cmd, &tib); /* 309 */
   cmd.samples = MAX2(tib.nr_samples, 1);  /* 312 */
   cmd.layers = 1;                          /* 313-314 */
   cmd.ppp_multisamplectl = 0x88;           /* 328, hk_cmd_draw.c:11383-11384 */
   cmd.sample_size_B = tib.sample_size_B;   /* 329 */
   const float tan_60 = 1.732051f;          /* 331-333 */
   cmd.isp_merge_upper_x = fui(tan_60 / cmd.width_px);
   cmd.isp_merge_upper_y = fui(tan_60 / cmd.height_px);
   cmd.bg.usc = clear.usc | 4; /* 335-338 */
   cmd.eot.usc = store.usc | 4;
   cmd.partial_bg.usc = partial_bg.usc | 4;
   cmd.partial_eot.usc = partial_eot.usc | 4;
   hk_drm_render_resource_specs_pack( /* 340-347 */
      &(struct hk_drm_render_resource_specs){
         .bg = clear.rsrc_spec,
         .eot = store.rsrc_spec,
         .partial_bg = partial_bg.rsrc_spec,
         .partial_eot = partial_eot.rsrc_spec,
      },
      &cmd);
   cmd.isp_scissor_base = isp_scissor; /* 349-350 */
   cmd.isp_dbias_base = isp_zbias;
   cmd.isp_oclqry_base = oq->va->addr; /* 357 */
   /* 359-360, hk_cmd_draw.c:5149-5172, 5246-5283: a cleared, stored target
    * processes empty tiles */
   cmd.flags |= DRM_ASAHI_RENDER_PROCESS_EMPTY_TILES;
   /* 365-368: the render covers the whole attachment and is the whole pass */
   if (dev.params.features & DRM_ASAHI_FEATURE_WHOLE_ATTACHMENT_RENDERS)
      cmd.flags |= DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS;

   /* hk_queue.c:1923-1925, 2213-2216: my choice: barriers 0, as metal_run;
    * no exact prior (the command's legacy size) */
   struct drm_asahi_cmd_header ch = agx_cmd_header(false, 0, 0);
   ch.size = hk_drm_render_command_size(true, false);
   if (getenv("AGX_METAL_DUMP_VDM")) {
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

   uint32_t syncobj;
   if (drmSyncobjCreate(dev.fd, 0, &syncobj))
      FAIL("drmSyncobjCreate: %s", strerror(errno));
   struct drm_asahi_sync sync = {.sync_type = DRM_ASAHI_SYNC_SYNCOBJ, .handle = syncobj};
   struct drm_asahi_submit submit = {
      .queue_id = queue,
      .out_sync_count = 1,
      .syncs = (uintptr_t)&sync,
      .cmdbuf = (uintptr_t)payload,
      .cmdbuf_size = len,
   };
   if (drmIoctl(dev.fd, DRM_IOCTL_ASAHI_SUBMIT, &submit))
      FAIL("DRM_IOCTL_ASAHI_SUBMIT: %s", strerror(errno));
   if (drmSyncobjWait(dev.fd, &syncobj, 1, INT64_MAX, DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL,
                      NULL))
      FAIL("drmSyncobjWait: %s", strerror(errno));

   /* results */
   const uint32_t stride = ail_get_linear_stride_B(&layout, 0);
   const uint8_t *pixels = rt_map;
   uint8_t clear_rgba[4];
   for (unsigned c = 0; c < 4; ++c)
      clear_rgba[c] = (uint8_t)lroundf(clear_colour[c] * 255.0f);
   if (depth_mode)
      return check_depth_mode(pixels, stride, z_map, &z_layout, clear_rgba);
   static const unsigned points[][2] = {{8, 56}, {56, 8}, {4, 60}, {60, 4}, {20, 40}};
   for (unsigned i = 0; i < ARRAY_SIZE(points); ++i) {
      const uint8_t *p = pixels + points[i][1] * stride + points[i][0] * 4;
      printf("pixel (%u,%u) = %3u %3u %3u %3u (%s)\n", points[i][0], points[i][1], p[0],
             p[1], p[2], p[3], pixel_coverage(points[i][0], points[i][1]) > 0
                                  ? "inside" : "outside");
   }
   for (unsigned y = 0; y < H; y += 4) {
      for (unsigned x = 0; x < W; x += 4) {
         const uint8_t *p = pixels + y * stride + x * 4;
         putchar(memcmp(p, clear_rgba, 4) ? '#' : '.');
      }
      putchar('\n');
   }

   unsigned bad = 0, checked = 0;
   for (unsigned y = 0; y < H; ++y) {
      for (unsigned x = 0; x < W; ++x) {
         const int inside = pixel_coverage(x, y);
         if (inside < 0)
            continue;
         const uint8_t *p = pixels + y * stride + x * 4;
         bool ok;
         if (!inside) {
            ok = !memcmp(p, clear_rgba, 4);
         } else if (check_flat) {
            ok = true;
            for (unsigned c = 0; c < 4; ++c)
               ok &= abs((int)p[c] - (int)flat_rgba[c]) <= 1;
         } else if (check_colour) {
            /* the window-space barycentrics of the pixel centre: vertex 0
             * (red) at (0,64), 1 (green) at (64,64), 2 (blue) at (0,0) */
            const float px = x + 0.5f, py = y + 0.5f;
            const float want[4] = {(py - px) / 64, px / 64, 1 - py / 64, 1};
            ok = true;
            for (unsigned c = 0; c < 4; ++c)
               ok &= abs((int)p[c] - (int)lroundf(want[c] * 255)) <= 1;
         } else if (check_blend) {
            /* (1, 0.5, 0.25, 0.5) over the clear colour (0, 0, 0, 1) */
            const uint8_t want[4] = {128, 64, 32, 255};
            ok = true;
            for (unsigned c = 0; c < 4; ++c)
               ok &= abs((int)p[c] - (int)want[c]) <= 1;
         } else if (check_tex) {
            /* the texel under the pixel, nearest */
            const uint8_t want[4] = {4 * x, 4 * y, 128, 255};
            ok = !memcmp(p, want, 4);
         } else {
            ok = memcmp(p, clear_rgba, 4) != 0; /* covered: not the clear colour */
         }
         checked++;
         if (!ok && bad++ < 8)
            printf("pixel (%u,%u) = %u %u %u %u wrong (%s)\n", x, y, p[0], p[1], p[2],
                   p[3], inside ? "inside" : "outside");
      }
   }
   printf("%s: %u of %u pixels wrong (%s)\n", bad ? "FAIL" : "PASS", bad, checked,
          check_flat || check_colour || check_tex || check_blend ? "colour and coverage"
                                                  : "coverage only");
   return bad ? 1 : 0;
}
