/*
 * Copyright 2026 the m5-metal authors
 * SPDX-License-Identifier: MIT
 *
 * Metal textures and samplers on the M5 (G17G), the Mesa side of what a
 * Metal runtime in another language (indium/, C++) needs, behind a header
 * that includes no Mesa internals: an image's layout (ail, as Honeykrisp lays
 * out an optimally tiled image), its native texture and PBE descriptors
 * (Honeykrisp's packers), CPU copies into and out of it (ail_tile and
 * ail_detile, as Honeykrisp's host image copies), native sampler
 * descriptors, and the argument-table records that carry them (agx_metal.h).
 *
 * Formats, types and sampler states come in Metal's numbering (Indium's
 * enums are MTLPixelFormat, MTLSamplerMinMagFilter, ...); what is not
 * handled is refused with *why.
 */

#ifndef AGX_METAL_TEXTURE_H
#define AGX_METAL_TEXTURE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* a texture heap entry: HK_TEXTURE_DESCRIPTOR_AGX3_SIZE */
#define AGX_METAL_TEXTURE_DESCRIPTOR_BYTES 32u
/* a PBE descriptor: HK_PBE_DESCRIPTOR_AGX3_SIZE */
#define AGX_METAL_PBE_DESCRIPTOR_BYTES     32u
/* the argument table's records (agx_metal.h AGX_METAL_TEXTURE_STRIDE and
 * AGX_METAL_SAMPLER_STRIDE) */
#define AGX_METAL_TEXTURE_RECORD_BYTES     96u
#define AGX_METAL_SAMPLER_RECORD_BYTES     40u
/* the largest sampler heap element (HK_NATIVE_SAMPLER_MAX_ELEMENT_SIZE) */
#define AGX_METAL_SAMPLER_MAX_BYTES        32u

/* -- images --------------------------------------------------------------- */

enum agx_metal_image_type {
   AGX_METAL_IMAGE_2D,
   AGX_METAL_IMAGE_2D_ARRAY,
   AGX_METAL_IMAGE_2D_MULTISAMPLE, /* samples 2, 4 or 8 */
   AGX_METAL_IMAGE_1D,             /* height 1 */
   AGX_METAL_IMAGE_1D_ARRAY,
   AGX_METAL_IMAGE_CUBE,           /* square, one cube */
   AGX_METAL_IMAGE_CUBE_ARRAY,
   AGX_METAL_IMAGE_3D,             /* depth slices, one layer */
};

struct agx_metal_image_info {
   unsigned pixel_format; /* MTLPixelFormat */
   enum agx_metal_image_type type;
   /* depth: a 3D image's, 1 for every other type. layers: Metal's
    * arrayLength, for a cube or cube array its count of cubes; the image
    * holds six faces a cube, face f of cube c at layer 6c + f. */
   uint32_t width, height, depth, layers, levels;
   uint32_t samples; /* 0 or 1, or 2/4/8 for AGX_METAL_IMAGE_2D_MULTISAMPLE */
   /* MTLTextureSwizzle per channel (zero 0, one 1, red 2 .. alpha 5) */
   uint8_t swizzle[4];
};

struct agx_metal_image;
struct ail_layout;

/* for rendering (agx_metal_render.h): the image's layout and its pipe format
 * (enum pipe_format) */
const struct ail_layout *agx_metal_image_layout(const struct agx_metal_image *image);
unsigned agx_metal_image_pipe_format(const struct agx_metal_image *image);
/* the row stride a dma-buf of the image (level 0, GPU tiled) is described
 * with: ail_get_wsi_stride_B, what an importer checks (agx_pipe.c
 * agx_resource_from_handle) */
uint32_t agx_metal_image_wsi_stride(const struct agx_metal_image *image);
/* the stencil plane (Depth32Float_Stencil8's second plane, or Stencil8's
 * only one) and its offset from the image's start, or NULL */
const struct ail_layout *agx_metal_image_stencil_layout(const struct agx_metal_image *image,
                                                        uint64_t *offset_B);
/* whether plane 0 is a depth plane */
bool agx_metal_image_has_depth(const struct agx_metal_image *image);
/* the sample count (1 for a single-sample image) */
unsigned agx_metal_image_samples(const struct agx_metal_image *image);
/* an MTLPixelFormat's pipe format, PIPE_FORMAT_NONE (0) when not handled */
unsigned agx_metal_pixel_format_to_pipe(unsigned pixel_format);

/* whether agx_metal_image_create takes the MTLPixelFormat */
bool agx_metal_pixel_format_handled(unsigned pixel_format);

/* The layout of an image, or NULL with *why (static) for one not handled. */
struct agx_metal_image *agx_metal_image_create(const struct agx_metal_image_info *info,
                                               const char **why);
void agx_metal_image_free(struct agx_metal_image *image);

/* A view of an image (MTLTexture newTextureViewWithPixelFormat:...): the
 * view's format (same size class), type, levels and slices counted from the
 * parent's own first level and slice (slices are layers, a cube's faces;
 * one, slice 0, for a 3D view); a swizzle, or the parent's. Freed with
 * agx_metal_image_free; the memory stays the parent's. */
struct agx_metal_view_info {
   unsigned pixel_format; /* MTLPixelFormat */
   enum agx_metal_image_type type;
   uint32_t first_level, levels, first_slice, slices;
   bool has_swizzle;
   uint8_t swizzle[4]; /* MTLTextureSwizzle */
};
struct agx_metal_image *agx_metal_image_view_create(const struct agx_metal_image *parent,
                                                    const struct agx_metal_view_info *info,
                                                    const char **why);
/* where a view starts in its image's levels and layers (0 for an image) */
unsigned agx_metal_image_first_level(const struct agx_metal_image *image);
unsigned agx_metal_image_first_layer(const struct agx_metal_image *image);

/* the memory it takes, and the alignment of its start */
uint64_t agx_metal_image_size(const struct agx_metal_image *image);
unsigned agx_metal_image_alignment(void);
/* bytes per texel, or per block of a block-compressed format */
unsigned agx_metal_image_texel_size(const struct agx_metal_image *image);
/* the format's block in texels (1 x 1 for an uncompressed format) */
void agx_metal_image_block(const struct agx_metal_image *image, unsigned *width, unsigned *height);

/* The image at VA, sampled or read (all levels and layers), and written
 * (from level 0, all layers), as native descriptors. The PBE comes with the
 * image-atomic addressing word of Honeykrisp's storage record. STORAGE asks
 * for the descriptor image loads read (hk's HK_DESC_USAGE_STORAGE pack), the
 * sampled one otherwise; the two differ only for cubes, which image loads
 * see as 2D arrays of faces (agx_metal_image_storage_differs). */
bool agx_metal_image_texture(const struct agx_metal_image *image, uint64_t va, bool storage,
                             void *out /* 32 bytes */);
bool agx_metal_image_storage_differs(const struct agx_metal_image *image);
/* the image's type, and its level count as created (the layout holds the
 * whole chain: ail_make_miptree) */
enum agx_metal_image_type agx_metal_image_type(const struct agx_metal_image *image);
unsigned agx_metal_image_levels(const struct agx_metal_image *image);
/* the layers a slice index of Metal's reaches: a cube's faces, an array's
 * layers; 1 for a 3D image (its slices are depth, a region's z) */
unsigned agx_metal_image_slices(const struct agx_metal_image *image);
bool agx_metal_image_pbe(const struct agx_metal_image *image, uint64_t va,
                         void *out /* 32 bytes */, uint64_t *atomic_sw);
/* Honeykrisp's null texture (texture heap entry 0) and null PBE */
bool agx_metal_null_texture(void *out /* 32 bytes */);
bool agx_metal_null_pbe(void *out /* 32 bytes */);

/* W x H texels at (X, Y) of LEVEL of LAYER of the image whose memory MAP
 * maps, from or to linear memory PITCH bytes a row. The caller checks the
 * region. */
void agx_metal_image_upload(const struct agx_metal_image *image, void *map,
                            unsigned level, unsigned layer, unsigned x, unsigned y,
                            unsigned w, unsigned h, const void *src, size_t pitch);
void agx_metal_image_download(const struct agx_metal_image *image, const void *map,
                              unsigned level, unsigned layer, unsigned x, unsigned y,
                              unsigned w, unsigned h, void *dst, size_t pitch);

/* The argument-table record of a texture: its texture descriptor, its PBE,
 * the heap indices image loads (storage) and texture instructions (sampled)
 * take, and the atomic word. */
void agx_metal_texture_record(void *record /* 96 bytes */, const void *texture,
                              const void *pbe, uint32_t sampled_index,
                              uint32_t storage_index, uint64_t atomic_sw);

/* -- samplers ------------------------------------------------------------- */

struct agx_metal_sampler_info {
   /* MTLSamplerMinMagFilter, MTLSamplerMipFilter, MTLSamplerAddressMode
    * (s, t, r), MTLSamplerBorderColor, MTLCompareFunction */
   unsigned min_filter, mag_filter, mip_filter;
   unsigned address[3];
   unsigned border_color;
   unsigned compare_function;
   unsigned max_anisotropy;
   float lod_min_clamp, lod_max_clamp;
   bool normalized_coordinates;
};

/* the sampler heap's element size (agx_chip_sampler_heap_element_size) */
unsigned agx_metal_sampler_size(void);
/* A native sampler descriptor, agx_metal_sampler_size() bytes, or false with
 * *why (static). */
bool agx_metal_sampler(const struct agx_metal_sampler_info *info, void *out,
                       const char **why);
/* the reserved texel-fetch sampler (sampler heap entry 0) */
bool agx_metal_txf_sampler(void *out);
/* The argument-table record of a sampler at heap INDEX. */
void agx_metal_sampler_record(void *record /* 40 bytes */, const void *sampler,
                              uint16_t heap_index);

#ifdef __cplusplus
}
#endif

#endif
