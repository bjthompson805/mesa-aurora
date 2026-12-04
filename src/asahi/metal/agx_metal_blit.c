/*
 * Copyright 2026 the m5-metal authors
 * SPDX-License-Identifier: MIT
 *
 * agx_metal_blit.h: blits as libagx kernel launches, as Honeykrisp copies on
 * G17P/M5 (hk_cmd_meta.c).
 */

#include <stdlib.h>
#include <string.h>

#include "agx_metal_blit.h"
#include "agx_metal_dispatch.h"
#include "asahi/layout/layout.h"
#include "asahi/lib/agx_bg_eot.h"
#include "util/format/u_format.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"

#define REFUSE(...)                                                            \
   do {                                                                        \
      if (why)                                                                 \
         *why = __VA_ARGS__;                                                   \
      return false;                                                            \
   } while (0)

struct agx_metal_blit {
   struct agx_metal_render_context *ctx;
   const struct agx_metal_allocator *alloc;
   /* the CDM stream, built in host memory (its launches hold no address of
    * their own), and the launches' dispatch profiles */
   struct util_dynarray cdm;
   struct util_dynarray resources;
};

struct agx_metal_blit *
agx_metal_blit_begin(struct agx_metal_render_context *ctx, const struct agx_metal_allocator *alloc)
{
   struct agx_metal_blit *b = calloc(1, sizeof(*b));
   if (!b)
      return NULL;
   b->ctx = ctx;
   b->alloc = alloc;
   util_dynarray_init(&b->cdm, NULL);
   util_dynarray_init(&b->resources, NULL);
   return b;
}

void
agx_metal_blit_abort(struct agx_metal_blit *b)
{
   if (!b)
      return;
   util_dynarray_fini(&b->cdm);
   util_dynarray_fini(&b->resources);
   free(b);
}

static bool
launch(struct agx_metal_blit *b, unsigned program, uint32_t x, uint32_t y, const void *args,
       size_t size, const char **why)
{
   uint8_t bytes[AGX_METAL_LAUNCH_CDM_SIZE];
   size_t length = 0;
   struct agx_metal_compute_resources res;
   const uint32_t threads[3] = {x, y, 1};
   if (!agx_metal_precomp_append(b->ctx, program, threads, args, size, b->alloc, bytes,
                                 sizeof(bytes), &length, &res, why))
      return false;
   util_dynarray_append_array(&b->cdm, uint8_t, bytes, length);
   util_dynarray_append(&b->resources, res);
   return true;
}

/* at most 2^30 threads a launch (my choice: well inside a grid side) */
#define MAX_THREADS (UINT32_C(1) << 30)

bool
agx_metal_blit_copy_buffer(struct agx_metal_blit *b, uint64_t dst, uint64_t src, uint64_t size,
                           const char **why)
{
   /* 16 bytes a thread when everything is 16-byte aligned, else bytes
    * (hk_cmd_meta.c's buffer copies) */
   const bool wide = !((dst | src | size) & 15);
   const unsigned unit = wide ? 16 : 1;
   for (uint64_t done = 0; done < size;) {
      const uint64_t n = MIN2((size - done) / unit, MAX_THREADS);
      if (wide) {
         const struct libagx_copy_uint4_args args = {.dest = dst + done, .src = src + done};
         if (!launch(b, LIBAGX_COPY_UINT4, (uint32_t)n, 1, &args, sizeof(args), why))
            return false;
      } else {
         const struct libagx_copy_uchar_args args = {.dest = dst + done, .src = src + done};
         if (!launch(b, LIBAGX_COPY_UCHAR, (uint32_t)n, 1, &args, sizeof(args), why))
            return false;
      }
      done += n * unit;
   }
   return true;
}

bool
agx_metal_blit_fill_buffer(struct agx_metal_blit *b, uint64_t dst, uint64_t size, uint8_t value,
                           const char **why)
{
   if ((dst | size) & 3)
      REFUSE("a fill that is not whole 32-bit words is not handled yet");
   const uint32_t word = value * UINT32_C(0x01010101);
   for (uint64_t done = 0; done < size;) {
      const uint64_t n = MIN2((size - done) / 4, MAX_THREADS);
      const struct libagx_fill_args args = {.address = dst + done, .value = word};
      if (!launch(b, LIBAGX_FILL, (uint32_t)n, 1, &args, sizeof(args), why))
         return false;
      done += n * 4;
   }
   return true;
}

/* hk_g17p_tile_address_config_init (hk_g17p_meta_copy_core.c:55-79):
 * AIL's power-of-two tiles of at most 128 elements a side */
static bool
tile_config(const struct ail_layout *layout, unsigned level, uint32_t *tiles_per_row,
            uint32_t *width_log2, uint32_t *height_log2)
{
   const struct ail_tile tile = layout->tilesize_el[level];
   const uint32_t stride_el = layout->stride_el[level];
   if (!stride_el || !util_is_power_of_two_nonzero(tile.width_el) ||
       !util_is_power_of_two_nonzero(tile.height_el))
      return false;
   *width_log2 = util_logbase2(tile.width_el);
   *height_log2 = util_logbase2(tile.height_el);
   if (*width_log2 > 7 || *height_log2 > 7)
      return false;
   *tiles_per_row = (stride_el + tile.width_el - 1) >> *width_log2;
   return true;
}

/* one side of libagx_copy_image: its address, pitch, tiling */
struct side {
   uint64_t address;
   uint32_t pitch_B, tiles_per_row, tile_w_log2, tile_h_log2, tiled;
};

static bool
side_of(const struct agx_metal_blit_surface *s, enum pipe_format format, struct side *out,
        const char **why)
{
   memset(out, 0, sizeof(*out));
   if (!s->layout) {
      out->address = s->va;
      out->pitch_B = s->pitch_B;
      return true;
   }
   const struct ail_layout *l = s->layout;
   if (l->compressed || l->sample_count_sa != 1 || s->level >= l->levels ||
       s->layer >= l->depth_px)
      REFUSE("a compressed or multisample image, or a level or layer it does not have");
   if (util_format_get_blocksize(format) != ail_get_blocksize_B(l) ||
       util_format_get_blockwidth(format) != util_format_get_blockwidth(l->format) ||
       util_format_get_blockheight(format) != util_format_get_blockheight(l->format))
      REFUSE("the copy's format has another element size than the image");
   out->address = s->base + ail_get_layer_level_B(l, s->layer, s->level);
   if (l->tiling == AIL_TILING_LINEAR) {
      out->pitch_B = ail_get_linear_stride_B(l, s->level);
   } else if (l->tiling == AIL_TILING_GPU) {
      out->tiled = 1;
      if (!tile_config(l, s->level, &out->tiles_per_row, &out->tile_w_log2, &out->tile_h_log2))
         REFUSE("the image's tiles");
   } else {
      REFUSE("an image tiling other than GPU or linear");
   }
   return true;
}

bool
agx_metal_blit_copy_image(struct agx_metal_blit *b, enum pipe_format format,
                          const struct agx_metal_blit_surface *dst, uint32_t dst_x, uint32_t dst_y,
                          const struct agx_metal_blit_surface *src, uint32_t src_x, uint32_t src_y,
                          uint32_t width, uint32_t height, const char **why)
{
   struct side d, s;
   if (!side_of(dst, format, &d, why) || !side_of(src, format, &s, why))
      return false;
   const unsigned bw = util_format_get_blockwidth(format), bh = util_format_get_blockheight(format);
   if ((dst_x | width | src_x) % bw || (dst_y | height | src_y) % bh)
      REFUSE("a copy of a compressed format not on block boundaries");
   if (!width || !height)
      return true;
   /* libagx_copy_image (copy.cl): raw element copies, hk's raw copy path */
   const struct libagx_copy_image_args args = {
      .dest = d.address,
      .src = s.address,
      .width_el = width / bw,
      .height_el = height / bh,
      .dest_x_el = dst_x / bw,
      .dest_y_el = dst_y / bh,
      .src_x_el = src_x / bw,
      .src_y_el = src_y / bh,
      .dest_pitch_B = d.pitch_B,
      .src_pitch_B = s.pitch_B,
      .dest_tiles_per_row = d.tiles_per_row,
      .src_tiles_per_row = s.tiles_per_row,
      .dest_tile_width_log2 = d.tile_w_log2,
      .dest_tile_height_log2 = d.tile_h_log2,
      .src_tile_width_log2 = s.tile_w_log2,
      .src_tile_height_log2 = s.tile_h_log2,
      .blocksize_B = util_format_get_blocksize(format),
      .dest_tiled = d.tiled,
      .src_tiled = s.tiled,
   };
   return launch(b, LIBAGX_COPY_IMAGE, width / bw, height / bh, &args, sizeof(args), why);
}

/* hk_g17p_build_mip_axis (hk_g17p_meta_copy_core.c:14-52): for each
 * destination texel along an axis, the lower source texel and its weight
 * (vk_meta's linear blit, reproduced) */
static bool
mip_axis(uint32_t src_extent, uint32_t dst_extent, uint32_t *entries)
{
   if (!src_extent || !dst_extent || src_extent > UINT16_MAX + 1u ||
       !(src_extent == dst_extent || src_extent == (uint64_t)dst_extent * 2u ||
         src_extent == (uint64_t)dst_extent * 2u + 1u))
      return false;
   if (src_extent == dst_extent) {
      for (uint32_t i = 0; i < dst_extent; ++i)
         entries[i] = i;
      return true;
   }
   const float scale = (float)(1.0 / (double)dst_extent);
   for (uint32_t i = 0; i < dst_extent; ++i) {
      const float uv = ((float)i + 0.5f) * scale;
      const float source = uv * (float)src_extent - 0.5f;
      uint32_t lower = (uint32_t)source;
      uint32_t weight = (uint32_t)((source - (float)lower) * 256.0f + 0.5f);
      if (weight == 256) {
         ++lower;
         weight = 0;
      }
      if (lower >= src_extent)
         lower = src_extent - 1;
      entries[i] = lower | (weight << 16);
   }
   return true;
}

bool
agx_metal_blit_mipmaps(struct agx_metal_blit *b, const struct ail_layout *l, uint64_t base,
                       const char **why)
{
   if (l->format != PIPE_FORMAT_R8G8B8A8_UNORM && l->format != PIPE_FORMAT_B8G8R8A8_UNORM)
      REFUSE("mipmaps of a format other than RGBA8Unorm and BGRA8Unorm are not handled yet");
   if (l->tiling != AIL_TILING_GPU || l->compressed || l->sample_count_sa != 1)
      REFUSE("mipmaps of an image that is not GPU-tiled, uncompressed, one sample");
   for (unsigned layer = 0; layer < l->depth_px; layer++) {
      for (unsigned level = 1; level < l->levels; level++) {
         const uint32_t sw = u_minify(l->width_px, level - 1), sh = u_minify(l->height_px, level - 1);
         const uint32_t w = u_minify(l->width_px, level), h = u_minify(l->height_px, level);
         uint32_t dtpr, dwl, dhl, stpr, swl, shl;
         if (!tile_config(l, level, &dtpr, &dwl, &dhl) ||
             !tile_config(l, level - 1, &stpr, &swl, &shl))
            REFUSE("the image's tiles");
         const uint64_t dst = base + ail_get_layer_level_B(l, layer, level);
         const uint64_t src = base + ail_get_layer_level_B(l, layer, level - 1);
         /* hk_g17p_compute_blit (hk_cmd_meta.c:2662-2752) */
         if (sw == 2 * w + 1 || sh == 2 * h + 1) {
            void *cpu;
            const uint64_t axis = b->alloc->alloc(b->alloc->ctx, AGX_METAL_MEM_DATA,
                                                  (w + h) * sizeof(uint32_t), 4, &cpu);
            if (!axis || !mip_axis(sw, w, cpu) || !mip_axis(sh, h, (uint32_t *)cpu + w))
               REFUSE("out of memory, or a level that is not a halving");
            const struct libagx_mipmap_unorm8x4_odd_args args = {
               .dest = dst, .src = src, .axis = axis,
               .dest_width_px = w, .dest_height_px = h,
               .dest_tiles_per_row = dtpr, .src_tiles_per_row = stpr,
               .dest_tile_width_log2 = dwl, .dest_tile_height_log2 = dhl,
               .src_tile_width_log2 = swl, .src_tile_height_log2 = shl,
            };
            if (!launch(b, LIBAGX_MIPMAP_UNORM8X4_ODD, w, h, &args, sizeof(args), why))
               return false;
         } else {
            const struct libagx_mipmap_unorm8x4_args args = {
               .dest = dst, .src = src,
               .dest_width_px = w, .dest_height_px = h,
               .src_scale_x = sw == w ? 1 : 2, .src_scale_y = sh == h ? 1 : 2,
               .dest_tiles_per_row = dtpr, .src_tiles_per_row = stpr,
               .dest_tile_width_log2 = dwl, .dest_tile_height_log2 = dhl,
               .src_tile_width_log2 = swl, .src_tile_height_log2 = shl,
            };
            if (!launch(b, LIBAGX_MIPMAP_UNORM8X4, w, h, &args, sizeof(args), why))
               return false;
         }
      }
   }
   return true;
}

bool
agx_metal_blit_end(struct agx_metal_blit *b, uint64_t *cdm_base, uint64_t *cdm_end,
                   struct agx_metal_compute_resources **resources, unsigned *nr_resources,
                   const char **why)
{
   *cdm_base = *cdm_end = 0;
   *resources = NULL;
   *nr_resources = 0;
   bool ok = true;
   if (b->cdm.size) {
      uint8_t terminate[AGX_METAL_CDM_TERMINATE_SIZE];
      size_t length = 0;
      void *cpu;
      const size_t size = b->cdm.size + sizeof(terminate);
      const uint64_t va = b->alloc->alloc(b->alloc->ctx, AGX_METAL_MEM_DATA, size, 4096, &cpu);
      ok = va && agx_metal_cdm_terminate(agx_metal_render_context_device(b->ctx), terminate,
                                         sizeof(terminate), &length);
      if (ok) {
         memcpy(cpu, b->cdm.data, b->cdm.size);
         memcpy((uint8_t *)cpu + b->cdm.size, terminate, length);
         *cdm_base = va;
         *cdm_end = va + b->cdm.size + length;
         *nr_resources = util_dynarray_num_elements(&b->resources, struct agx_metal_compute_resources);
         *resources = malloc(b->resources.size);
         ok = *resources != NULL;
         if (ok)
            memcpy(*resources, b->resources.data, b->resources.size);
      }
      if (!ok && why)
         *why = "out of memory";
   }
   agx_metal_blit_abort(b);
   return ok;
}
