/*
 * Copyright 2026 the m5-metal authors
 * SPDX-License-Identifier: MIT
 *
 * Blits on the M5 for Metal (MTLBlitCommandEncoder): copies between buffers
 * and images and mipmap generation, as launches of libagx's precompiled
 * kernels in one CDM stream, the way Honeykrisp copies on G17P/M5
 * (hk_cmd_meta.c: libagx_copy_uint4 / _uchar for buffers, libagx_copy_image
 * for raw element copies between linear memory and AIL's GPU-tiled layout,
 * libagx_mipmap_unorm8x4(_odd) for 8-bit RGBA mipmaps). Each launch ends in
 * the strong barrier, so the copies run in order. Images must be
 * uncompressed (AIL_TILING_GPU or linear, as agx_metal_texture makes them).
 * Anything else is refused with a reason.
 */

#ifndef AGX_METAL_BLIT_H
#define AGX_METAL_BLIT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "agx_metal_render.h"
#include "util/format/u_formats.h"

#ifdef __cplusplus
extern "C" {
#endif

struct ail_layout;

/* One side of an image copy: layer LAYER, level LEVEL of an image (LAYOUT,
 * BASE its GPU address), or linear memory (LAYOUT NULL: VA, PITCH_B bytes
 * per row of elements). */
struct agx_metal_blit_surface {
   const struct ail_layout *layout;
   uint64_t base;
   unsigned level, layer;
   uint64_t va;
   uint32_t pitch_B;
};

struct agx_metal_blit;

struct agx_metal_blit *agx_metal_blit_begin(struct agx_metal_render_context *ctx,
                                            const struct agx_metal_allocator *alloc);
void agx_metal_blit_abort(struct agx_metal_blit *b);

/* SIZE bytes from SRC to DST */
bool agx_metal_blit_copy_buffer(struct agx_metal_blit *b, uint64_t dst, uint64_t src,
                                uint64_t size, const char **why);

/* SIZE bytes at DST set to VALUE: whole 32-bit words (DST and SIZE
 * multiples of 4) */
bool agx_metal_blit_fill_buffer(struct agx_metal_blit *b, uint64_t dst, uint64_t size,
                                uint8_t value, const char **why);

/* WIDTH x HEIGHT pixels of FORMAT (its blocks for a compressed format;
 * coordinates and sizes in pixels, multiples of the block) from SRC at
 * (SRC_X, SRC_Y) to DST at (DST_X, DST_Y), raw: the element bytes, no
 * conversion. An image side's layout must be of FORMAT's block size. */
bool agx_metal_blit_copy_image(struct agx_metal_blit *b, enum pipe_format format,
                               const struct agx_metal_blit_surface *dst, uint32_t dst_x,
                               uint32_t dst_y, const struct agx_metal_blit_surface *src,
                               uint32_t src_x, uint32_t src_y, uint32_t width, uint32_t height,
                               const char **why);

/* Every level after the first of every layer of an image (LAYOUT at BASE)
 * from the one above it: 2x2 box averages, an odd extent with hk's linear
 * weights (libagx_mipmap_unorm8x4_odd). 8-bit RGBA / BGRA UNORM, GPU-tiled. */
bool agx_metal_blit_mipmaps(struct agx_metal_blit *b, const struct ail_layout *layout,
                            uint64_t base, const char **why);

/* Ends: the CDM stream (*cdm_base 0 when nothing was recorded) and its
 * dispatch profiles (malloc'd: free them). Frees B. */
bool agx_metal_blit_end(struct agx_metal_blit *b, uint64_t *cdm_base, uint64_t *cdm_end,
                        struct agx_metal_compute_resources **resources, unsigned *nr_resources,
                        const char **why);

#ifdef __cplusplus
}
#endif

#endif
