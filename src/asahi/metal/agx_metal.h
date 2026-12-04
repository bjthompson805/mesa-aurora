/*
 * Copyright 2026 the m5-metal authors
 * SPDX-License-Identifier: MIT
 *
 * Metal on AGX: the per-stage argument table and the NIR pass that binds
 * what the AIR front end (src/compiler/air) emits to it.
 *
 * Metal binds resources per stage by index: 31 buffers, 128 textures and
 * 16 samplers (MTLRenderCommandEncoder setVertexBuffer:offset:atIndex: and
 * the rest). M5's GPU (G17G) samples and fetches through an index into a
 * device-wide texture heap and sampler heap, whose addresses are in fixed
 * preamble uniforms (g17p_texture_uniform_base: the texture heap there, the
 * sampler heap at +4). Honeykrisp reaches that form in two steps, and this
 * follows it so its M5 passes apply unchanged: descriptor RECORDS in memory,
 * referred to bindlessly (a 64-bit base uniform and a 32-bit offset) -- which
 * the texture lowering's descriptor reads and image writes use -- and then
 * agx_nir_lower_g17g_indexed_reads, which rewrites samples and fetches to the
 * heap indices the records carry. Every MTLTexture and MTLSamplerState gets
 * heap slots when it is created (which its gpuResourceID can be).
 *
 * Each stage has one ARGUMENT TABLE in GPU memory, written by the Metal
 * driver as the API calls come in; it is "descriptor set 0" until the last
 * step, then preamble uniform AGX_METAL_TABLE_UNIFORM:
 *
 *   buffers   AGX_METAL_MAX_BUFFERS slots of { u64 address, u32 length, u32 0 }
 *   constant  the shader's constant data (nir->constant_data): u64 address
 *   textures  AGX_METAL_MAX_TEXTURES slots of Honeykrisp's 96-byte M5 storage
 *             record: texture descriptor (32), PBE descriptor (32), storage
 *             heap index (+64), sampled heap index (+68), image-atomic
 *             sideband
 *   samplers  AGX_METAL_MAX_SAMPLERS slots of Honeykrisp's 40-byte sampler
 *             block: sampler word, heap index (+8, u16), clamp-to-0 index,
 *             LOD bias, minimum LOD, border
 *
 * The table's layout is this project's own (Apple's is not public); the
 * records are Honeykrisp's M5 formats, so its packing code fills them.
 */

#ifndef AGX_METAL_H
#define AGX_METAL_H

#include <stdbool.h>
#include <stdint.h>

struct nir_shader;

#define AGX_METAL_MAX_BUFFERS  31
#define AGX_METAL_MAX_TEXTURES 128
#define AGX_METAL_MAX_SAMPLERS 16

/* preamble uniforms, in 16-bit halves: the texture heap's address (the
 * sampler heap's follows at +4, AGX_ABI_G17P_TEXTURE_POINTER_HALFS in all),
 * then the argument table's */
#define AGX_METAL_TEXTURE_HEAP_UNIFORM 0
#define AGX_METAL_TABLE_UNIFORM        8
#define AGX_METAL_RESERVED_PREAMBLE    12

#define AGX_METAL_BUFFER_STRIDE        16
#define AGX_METAL_BUFFERS_OFFSET       0
#define AGX_METAL_CONSTANT_DATA_OFFSET \
   (AGX_METAL_BUFFERS_OFFSET + AGX_METAL_MAX_BUFFERS * AGX_METAL_BUFFER_STRIDE)
/* AGX_G17P_EMRT_DESCRIPTOR_SIZE: texture, PBE, heap indices, sideband */
#define AGX_METAL_TEXTURE_STRIDE       96
#define AGX_METAL_TEXTURE_DESCRIPTOR   0
#define AGX_METAL_TEXTURE_PBE          32
#define AGX_METAL_TEXTURES_OFFSET      512
/* HK_SAMPLED_IMAGE_SW_SIZE: the sampler block of a sampled-image record */
#define AGX_METAL_SAMPLER_STRIDE       40
#define AGX_METAL_SAMPLER_HEAP_INDEX   8
#define AGX_METAL_SAMPLERS_OFFSET \
   (AGX_METAL_TEXTURES_OFFSET + AGX_METAL_MAX_TEXTURES * AGX_METAL_TEXTURE_STRIDE)
#define AGX_METAL_TABLE_SIZE \
   (AGX_METAL_SAMPLERS_OFFSET + AGX_METAL_MAX_SAMPLERS * AGX_METAL_SAMPLER_STRIDE)

_Static_assert(AGX_METAL_CONSTANT_DATA_OFFSET + 8 <= AGX_METAL_TEXTURES_OFFSET,
               "buffers and the constant-data address fit before the textures");

/* Binds a shader from air_to_nir to the argument table: buffer and constant
 * data accesses by Metal index become loads through the table, textures,
 * samplers and images bindless handles on its records (descriptor set 0).
 * Returns true, or false with *error set on a form it does not handle.
 */
bool agx_metal_lower_bindings(struct nir_shader *nir, const char **error);

/* The last step: descriptor set 0 (bindless handles' desc_set, and
 * load_descriptor_set_agx) becomes the table's preamble uniform, as
 * Honeykrisp's lower_uniforms turns its sets into uniforms.
 */
bool agx_metal_lower_table_uniform(struct nir_shader *nir);

#endif
