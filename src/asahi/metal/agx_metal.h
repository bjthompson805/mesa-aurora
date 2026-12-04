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
#include <stddef.h>
#include <stdint.h>

#include "agx_compile.h"
#include "asahi/lib/agx_linker.h"
#include "asahi/lib/agx_uvs.h"

struct nir_shader;

/* agx_metal_compile */
struct agx_metal_compile_options {
   /* fragment: the pipeline's rasterSampleCount (0 means 1) */
   unsigned samples;
   /* kernel: compile without the native constant program */
   bool no_cprog;
};

struct agx_metal_shader {
   unsigned stage; /* mesa_shader_stage */
   struct agx_shader_part part;
   /* the argument table's preamble uniform (agx_metal_table_uniform) */
   unsigned table_uniform;
   /* vertex: the prolog's attribute slot count (hk's nr_vbos), the Metal
    * attributes read (bit n: [[attribute(n)]]; slot = the bits below it
    * read) and their components (4 per slot), as the prolog key takes them */
   unsigned nr_vbos;
   uint64_t attribs_read;
   BITSET_DECLARE(attrib_components_read, AGX_MAX_ATTRIBS * 4);
   /* textures read through the heaps (agx_nir_lower_g17g_indexed_reads) */
   bool indexed;
   /* kernel: with a native constant program */
   bool cprog;
   /* vertex: the unlinked UVS layout (agx_nir_lower_uvs), for the draw
    * state and the fragment shader's linkage */
   struct agx_unlinked_uvs_layout uvs;
   /* fragment: what the epilog needs to know of the main part
    * (agx_nir_lower_fs_output_to_epilog_for_device) */
   struct agx_fs_epilog_link_info epilog;
   /* fragment: the raster sample count it was compiled for (1, 2, 4, 8) */
   unsigned samples;
   /* the shader's constant data (nir->constant_data, which air_to_nir fills
    * from the module's read-only globals), malloc'd (free it) or NULL: the
    * argument table's constant slot (AGX_METAL_CONSTANT_DATA_OFFSET) holds
    * the GPU address of a copy of it */
   void *constant_data;
   unsigned constant_data_size;
};

enum agx_metal_status {
   AGX_METAL_OK,
   AGX_METAL_FAIL,  /* *why: the step and its reason */
   AGX_METAL_SKIP,  /* *why: a form not handled yet */
};

/* One Metal function, an AIR module (air_metallib_parse gives a library's),
 * to M5 machine code in out->part (its binary is malloc'd: free it). *why
 * is allocated on MEMCTX. Function constants are all zero for now.
 */
enum agx_metal_status
agx_metal_compile(void *memctx, const void *bitcode, size_t size,
                  const struct agx_metal_compile_options *opts,
                  struct agx_metal_shader *out, const char **why);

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
/* kernel: the u64 address of the dispatch's three u32 threadgroup counts,
 * which [[threadgroups_per_grid]] (load_num_workgroups) reads -- uploaded
 * for a direct dispatch, the indirect buffer's arguments for an indirect
 * one, as hk's root cs.group_count_addr (hk_nir_lower_descriptors.c) */
#define AGX_METAL_GRID_OFFSET          (AGX_METAL_CONSTANT_DATA_OFFSET + 8)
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
/* Draw state the driver writes for the vertex and fragment stages, the
 * values Honeykrisp keeps in its root table's draw block
 * (hk_nir_lower_descriptors.c lower_uvs_index): one 4-byte word each, read
 * at the width the intrinsic asks, then the UVS index of every varying slot
 * (a byte each), for a vertex shader compiled without its fragment shader.
 */
#define AGX_METAL_DRAW_OFFSET \
   (AGX_METAL_SAMPLERS_OFFSET + AGX_METAL_MAX_SAMPLERS * AGX_METAL_SAMPLER_STRIDE)
#define AGX_METAL_DRAW_NO_EPILOG_DISCARD   (AGX_METAL_DRAW_OFFSET + 0)
#define AGX_METAL_DRAW_API_SAMPLE_MASK     (AGX_METAL_DRAW_OFFSET + 4)
#define AGX_METAL_DRAW_ALPHA_TO_COVERAGE   (AGX_METAL_DRAW_OFFSET + 8)
#define AGX_METAL_DRAW_SAMPLE_POSITIONS    (AGX_METAL_DRAW_OFFSET + 12)
#define AGX_METAL_DRAW_SAMPLE_POSITIONS_HI (AGX_METAL_DRAW_OFFSET + 16)
#define AGX_METAL_DRAW_DEPTH_NEVER         (AGX_METAL_DRAW_OFFSET + 20)
#define AGX_METAL_DRAW_PROVOKING           (AGX_METAL_DRAW_OFFSET + 24)
#define AGX_METAL_DRAW_CLIP_Z_COEFF        (AGX_METAL_DRAW_OFFSET + 28)
#define AGX_METAL_DRAW_UVS_INDEX           (AGX_METAL_DRAW_OFFSET + 32)
#define AGX_METAL_DRAW_SIZE                (32 + 64 /* VARYING_SLOT_MAX */)
#define AGX_METAL_TABLE_SIZE (AGX_METAL_DRAW_OFFSET + AGX_METAL_DRAW_SIZE)

_Static_assert(AGX_METAL_GRID_OFFSET + 8 <= AGX_METAL_TEXTURES_OFFSET,
               "buffers, the constant-data and grid addresses fit before the textures");
_Static_assert(AGX_METAL_DRAW_OFFSET % 4 == 0, "draw words are aligned");

/* The argument table's preamble uniform (16-bit halves) for each stage,
 * after the uniforms the stage's ABI fixes, where Honeykrisp puts its root
 * table (hk_compile_nir):
 *
 *   kernel    heaps 0..7, table 8 (AGX_METAL_TABLE_UNIFORM)
 *   vertex    heaps 0..7, the vertex ABI from 8 (agx_abi.h AGX_ABI_VUNI_*:
 *             the vertex buffer bases and clamps the prolog reads, first
 *             vertex, base instance, draw id; its size follows the number of
 *             vertex buffers), then the table
 *   fragment  AGX_ABI_FUNI_ROOT (12), as hk's root; below it the heaps and
 *             the epilog's blend constants, which linking moves
 *             (agx_fs_epilog_key::blend_constant_base)
 *
 * Each stage reserves the table's 4 halves after it.
 */
#define AGX_METAL_VERTEX_UNIFORM_BASE    8
#define AGX_METAL_FRAGMENT_TABLE_UNIFORM 12

/* Binds a shader from air_to_nir to the argument table: buffer and constant
 * data accesses by Metal index become loads through the table, textures,
 * samplers and images bindless handles on its records (descriptor set 0). An
 * argument buffer's numbers (INFO's argbuf_whole resources) are read through
 * the set's own Metal index. Returns true, or false with *error set on a form
 * it does not handle.
 */
struct air_shader_info;
bool agx_metal_lower_bindings(struct nir_shader *nir, const struct air_shader_info *info,
                              const char **error);

/* The last step: descriptor set 0 (bindless handles' desc_set, and
 * load_descriptor_set_agx) becomes the table's preamble uniform, as
 * Honeykrisp's lower_uniforms turns its sets into uniforms.
 */
bool agx_metal_lower_table_uniform(struct nir_shader *nir, unsigned uniform);

/* Then, on the M5: image stores name their PBE by its 32-byte record index
 * in the table, not its byte offset, as Honeykrisp's
 * hk_g17p_lower_storage_records. The table's PBE offsets (AGX_METAL_TEXTURE_PBE
 * in each texture record) are multiples of 32. */
bool agx_metal_lower_pbe_records(struct nir_shader *nir);

/* Texture reads, samples and gathers into 16-bit vectors (Metal's half4
 * reads) become 32-bit ones converted after, the only results M5's indexed
 * texture reads take. Run after agx_preprocess_nir_m5, before
 * agx_nir_lower_g17g_indexed_reads.
 */
bool agx_metal_widen_16bit_tex(struct nir_shader *nir);

/* the table's uniform for a stage (a mesa_shader_stage); NR_VBOS: the
 * vertex prolog's vertex buffer count */
unsigned agx_metal_table_uniform(unsigned stage, unsigned nr_vbos);

/* The draw-state values the vertex and fragment lowerings ask for
 * (load_uvs_index_agx, load_api_sample_mask_agx, load_first_vertex, ...)
 * become loads of the table's draw words or, for the vertex ABI's, of their
 * preamble uniforms; a kernel's load_num_workgroups a load through the
 * table's grid address. Run before agx_metal_lower_table_uniform, for every
 * stage. Returns false with *error set on one it does not know.
 */
bool agx_metal_lower_draw_sysvals(struct nir_shader *nir, unsigned nr_vbos,
                                  const char **error);

#endif
