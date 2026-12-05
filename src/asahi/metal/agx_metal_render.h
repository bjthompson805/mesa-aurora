/*
 * Copyright 2026 the m5-metal authors
 * SPDX-License-Identifier: MIT
 *
 * Rendering on the M5 for Metal: render pipelines (a vertex and a fragment
 * function linked for a vertex descriptor and attachment formats) and render
 * passes (attachments with their load and store actions, then draws), built
 * the way Honeykrisp renders on M5 (src/asahi/vulkan; metal_draw.c walks the
 * same path for one test pass and cites hk's sources step by step). The
 * caller owns GPU memory through an allocator, fills the per-stage argument
 * tables (agx_metal.h) and submits the pass's render command with
 * agx_metal_submit_commands().
 *
 * Handled: up to eight colour targets in the layouts the M5's tile programs
 * take (agx_g17p_rt0_tile_layout_supported, as Honeykrisp), an optional
 * Depth32Float and/or S8 stencil attachment, 1, 2 or 4 samples with
 * end-of-tile colour resolves, blend constants, any number of
 * draws, indexed or not, instanced, direct or indirect. Anything else is
 * refused with a reason, never approximated.
 */

#ifndef AGX_METAL_RENDER_H
#define AGX_METAL_RENDER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "util/format/u_formats.h"

#ifdef __cplusplus
extern "C" {
#endif

struct agx_device;
struct agx_metal_shader;
struct agx_metal_compute_resources;
struct ail_layout;

/* GPU memory for the render code. KIND says where it must live: the USC
 * window (shader-visible code and state the USC reads), executable (state
 * loader programs), or anywhere. Returns the GPU address and the CPU mapping
 * in *cpu, or 0. Memory must stay valid until the pass's work completes. */
enum agx_metal_mem_kind {
   AGX_METAL_MEM_DATA,
   AGX_METAL_MEM_USC,
   AGX_METAL_MEM_PROGRAM,
};

struct agx_metal_allocator {
   void *ctx;
   uint64_t (*alloc)(void *ctx, enum agx_metal_mem_kind kind, size_t size,
                     unsigned align, void **cpu);
};

/* --- the render context: one per device ---------------------------------- */

/* The device's shared render state: the tile (clear/load/store) shader
 * cache (agx_bg_eot), the texel-fetch sampler table a load reads through
 * (hk's rodata sampler, hk_device.c:116-180) and the occlusion query table
 * every render command names (hk_device.c:1246-1248). */
struct agx_metal_render_context;

struct agx_metal_render_context *
agx_metal_render_context_create(struct agx_device *dev, const char **why);
void agx_metal_render_context_destroy(struct agx_metal_render_context *ctx);
struct agx_device *agx_metal_render_context_device(const struct agx_metal_render_context *ctx);

/* --- pipelines --------------------------------------------------------- */

#define AGX_METAL_MAX_VERTEX_ATTRIBS 31
#define AGX_METAL_MAX_VERTEX_BUFFERS 31

/* an MTLVertexFormat's pipe format, PIPE_FORMAT_NONE when not handled */
enum pipe_format agx_metal_vertex_format(unsigned mtl_vertex_format);

/* an MTLBlendFactor / MTLBlendOperation as pipe_blendfactor /
 * pipe_blend_func; false when out of range */
bool agx_metal_blend_factor(unsigned mtl_factor, unsigned *pipe_factor);
bool agx_metal_blend_op(unsigned mtl_op, unsigned *pipe_func);

struct agx_metal_vertex_attribute {
   enum pipe_format format; /* PIPE_FORMAT_NONE: not given */
   uint32_t offset;
   uint32_t buffer; /* Metal buffer index */
};

struct agx_metal_vertex_layout {
   uint32_t stride;
   bool per_instance;
   uint32_t step_rate; /* per-instance divisor */
};

struct agx_metal_blend {
   bool enable;
   uint8_t write_mask; /* bit 0 red .. bit 3 alpha */
   /* pipe_blend_func / pipe_blendfactor values */
   unsigned rgb_func, rgb_src, rgb_dst;
   unsigned alpha_func, alpha_src, alpha_dst;
};

/* Metal's colour attachments (MTLRenderPipelineDescriptor colorAttachments) */
#define AGX_METAL_MAX_COLOUR_TARGETS 8

struct agx_metal_render_pipeline_desc {
   const struct agx_metal_shader *vs, *fs;
   struct agx_metal_vertex_attribute attributes[AGX_METAL_MAX_VERTEX_ATTRIBS];
   struct agx_metal_vertex_layout layouts[AGX_METAL_MAX_VERTEX_BUFFERS];
   /* each colour target's format (PIPE_FORMAT_NONE: none) and blend */
   enum pipe_format colour_formats[AGX_METAL_MAX_COLOUR_TARGETS];
   struct agx_metal_blend blend[AGX_METAL_MAX_COLOUR_TARGETS];
   enum pipe_format depth_format;  /* PIPE_FORMAT_NONE or Z32_FLOAT */
   bool stencil;                   /* an S8 stencil attachment */
   unsigned samples;               /* the raster sample count: 1, 2 or 4 */
};

struct agx_metal_render_pipeline;

struct agx_metal_render_pipeline *
agx_metal_render_pipeline_create(struct agx_metal_render_context *ctx,
                                  const struct agx_metal_render_pipeline_desc *desc,
                                  const char **why);
void agx_metal_render_pipeline_destroy(struct agx_metal_render_pipeline *pipeline);

/* Writes the pipeline's words into an argument table (CPU mapping) its
 * draws use for the vertex or the fragment stage: the stage's constant data
 * address and the draw words (agx_metal.h AGX_METAL_DRAW_*: no epilog
 * discard, the API sample mask, sample positions, the provoking vertex and
 * the UVS index of every varying, which the vertex shader reads when it
 * writes more than one). */
void agx_metal_render_pipeline_draw_words(const struct agx_metal_render_pipeline *pipeline,
                                          void *table, bool fragment);

/* --- passes ------------------------------------------------------------- */

enum agx_metal_load { AGX_METAL_LOAD_DONT_CARE, AGX_METAL_LOAD, AGX_METAL_CLEAR };
/* the end of a pass: store the attachment; resolve its samples into the
 * resolve target (MTLStoreActionMultisampleResolve); or both
 * (StoreAndMultisampleResolve) */
enum agx_metal_store {
   AGX_METAL_STORE_DONT_CARE,
   AGX_METAL_STORE,
   AGX_METAL_RESOLVE,
   AGX_METAL_STORE_AND_RESOLVE,
};

struct agx_metal_attachment {
   const struct ail_layout *layout; /* NULL: none */
   uint64_t base;                    /* the image's GPU address */
   unsigned level, layer;
   enum pipe_format format;          /* the view's format */
   enum agx_metal_load load;
   enum agx_metal_store store;
   float clear_colour[4];
   float clear_depth;
   uint8_t clear_stencil;
   /* the one-sample image a multisample colour attachment resolves into
    * (store AGX_METAL_RESOLVE or AGX_METAL_STORE_AND_RESOLVE), of the same
    * format */
   const struct ail_layout *resolve_layout;
   uint64_t resolve_base;
   unsigned resolve_level, resolve_layer;
};

struct agx_metal_pass_desc {
   /* the colour attachments by Metal index (layout NULL: none) */
   struct agx_metal_attachment colour[AGX_METAL_MAX_COLOUR_TARGETS];
   struct agx_metal_attachment depth;
   /* an S8_UINT plane (Stencil8, or Depth32Float_Stencil8's second plane:
    * base is that plane's address) */
   struct agx_metal_attachment stencil;
   uint32_t width, height; /* the render area: the attachments' size */
   /* the GPU address of the table visibility results accumulate into, one
    * uint64_t a slot (Metal's visibilityResultBuffer); 0: the context's
    * own table */
   uint64_t visibility_va;
};

/* setVisibilityResultMode: none, or the slot's sample count, or whether
 * any sample passed (nonzero) */
enum agx_metal_visibility {
   AGX_METAL_VISIBILITY_NONE,
   AGX_METAL_VISIBILITY_BOOLEAN,
   AGX_METAL_VISIBILITY_COUNTING,
};
/* the slots a draw can name: a 15-bit index (agx_ppp_hal300_graphics_core.c) */
#define AGX_METAL_MAX_VISIBILITY_SLOTS 32768u

enum agx_metal_cull { AGX_METAL_CULL_NONE, AGX_METAL_CULL_FRONT, AGX_METAL_CULL_BACK };

/* pipe_compare_func values for the depth test; enable false: no test */
struct agx_metal_depth_state {
   bool enable;
   bool write;
   unsigned compare;
};

/* one face's stencil test: MTLStencilDescriptor (compare: MTLCompareFunction,
 * the operations MTLStencilOperation, both numbered as the hardware's) */
struct agx_metal_stencil_face {
   unsigned compare;
   unsigned stencil_fail, depth_fail, depth_pass;
   uint8_t read_mask, write_mask;
   uint8_t reference;
};

struct agx_metal_stencil_state {
   bool enable;
   struct agx_metal_stencil_face front, back;
};

enum agx_metal_primitive {
   AGX_METAL_PRIM_POINTS,
   AGX_METAL_PRIM_LINES,
   AGX_METAL_PRIM_LINE_STRIP,
   AGX_METAL_PRIM_TRIANGLES,
   AGX_METAL_PRIM_TRIANGLE_STRIP,
};

struct agx_metal_draw {
   const struct agx_metal_render_pipeline *pipeline;
   /* the per-stage argument tables (agx_metal.h), already filled; the
    * heaps their textures and samplers index (0 when unused) */
   uint64_t vs_table, fs_table;
   uint64_t texture_heap, sampler_heap;
   /* the Metal vertex buffers the vertex descriptor names */
   uint64_t vertex_buffer[AGX_METAL_MAX_VERTEX_BUFFERS];
   uint32_t vertex_buffer_size[AGX_METAL_MAX_VERTEX_BUFFERS];
   /* Metal's viewport (origin top-left, y down in window space) and
    * scissor (whole target when width is 0) */
   float viewport[6]; /* x, y, width, height, znear, zfar */
   uint32_t scissor[4]; /* x, y, width, height */
   enum agx_metal_cull cull;
   bool front_ccw;
   bool wireframe;
   /* the blend colour (setBlendColor) the blend constant factors read */
   float blend_constant[4];
   struct agx_metal_depth_state depth;
   struct agx_metal_stencil_state stencil;
   /* the visibility result the draw's samples count into: a slot of the
    * pass's table */
   enum agx_metal_visibility visibility;
   uint32_t visibility_slot;
   enum agx_metal_primitive primitive;
   uint32_t vertex_start, vertex_count;
   uint32_t instance_count, base_instance;
   /* indexed draws: index_size 2 or 4 (0: not indexed) */
   unsigned index_size;
   uint64_t index_buffer;
   uint32_t index_buffer_size;
   uint32_t index_count;
   int32_t base_vertex;
   /* an indirect draw: the GPU address, 4-byte aligned, of its
    * MTLDrawPrimitivesIndirectArguments or, indexed,
    * MTLDrawIndexedPrimitivesIndirectArguments (Vulkan's
    * VkDraw[Indexed]IndirectCommand field for field), read by the GPU when
    * the draw runs; the counts, starts and bases above are then unused. 0: a
    * direct draw. */
   uint64_t indirect;
};

struct agx_metal_pass;

struct agx_metal_pass *agx_metal_pass_begin(struct agx_metal_render_context *ctx,
                                            const struct agx_metal_allocator *alloc,
                                            const struct agx_metal_pass_desc *desc,
                                            const char **why);
bool agx_metal_pass_draw(struct agx_metal_pass *pass, const struct agx_metal_draw *draw,
                         const char **why);
/* Executes commands FIRST .. FIRST + COUNT - 1 of an indirect command buffer
 * whose commands start at COMMANDS (a GPU address; compiler/air/nir_air.h
 * AIR_ICB_*, written by a kernel before the pass runs) with DRAW's state, as
 * Metal's inheritPipelineState and inheritBuffers: DRAW's counts are unused
 * and its primitive names the primitive class the commands must be of (a
 * command of another class is skipped and reported in the pass command's
 * icb_status). RANGE: 0, or the GPU address of an
 * MTLIndirectCommandBufferExecutionRange that limits the commands when the
 * pass runs (executeCommandsInBuffer:indirectBuffer:). Each command's slot is
 * filled on the GPU by a pre-pass (agx_metal_pass_end). */
bool agx_metal_pass_execute(struct agx_metal_pass *pass, const struct agx_metal_draw *draw,
                            uint64_t commands, uint32_t first, uint32_t count, uint64_t range,
                            const char **why);
/* Ends the pass: its render command (header and payload, ready for
 * agx_metal_submit_commands). The pass is freed. */
struct agx_metal_command;
bool agx_metal_pass_end(struct agx_metal_pass *pass, struct agx_metal_command *out,
                        const char **why);
void agx_metal_pass_abort(struct agx_metal_pass *pass);
/* the draws recorded so far (a debugging aid) */
unsigned agx_metal_pass_draw_count(const struct agx_metal_pass *pass);

/* A libagx precompiled kernel (enum libagx_program) over exactly THREADS
 * global threads (the last workgroup partial, as hk launches them) with DATA as its
 * arguments, appended with the strong barrier (flags 5) to the CDM stream
 * at CDM + *LENGTH (CAPACITY bytes, AGX_METAL_LAUNCH_CDM_SIZE per launch),
 * its memory from ALLOC, as Honeykrisp launches one on the M5;
 * *RESOURCES gets its dispatch profile. */
bool agx_metal_precomp_append(struct agx_metal_render_context *ctx, unsigned program,
                              const uint32_t threads[3], const void *data, size_t data_size,
                              const struct agx_metal_allocator *alloc, void *cdm,
                              size_t capacity, size_t *length,
                              struct agx_metal_compute_resources *resources,
                              const char **why);

/* --- submission --------------------------------------------------------- */

/* One command of a submission, in order: a render pass's command (from
 * agx_metal_pass_end) or a compute stream. */
struct agx_metal_command {
   bool render;
   /* render: the payload agx_metal_pass_end built (resources and command,
    * malloc'd; agx_metal_command_fini frees it) */
   uint8_t *payload;
   size_t payload_size;
   /* render: a compute stream submitted just before the pass (the slots of
    * the indirect command buffers it executes), 0 when none, its dispatch
    * profiles (malloc'd), and the status word its kernels set (CPU mapping,
    * valid until the pass's work is done; read it after): bit 0, a command
    * of another primitive class than the pass's state was skipped; bit 1, a
    * draw the hardware's Index List refuses */
   uint64_t pre_cdm_base, pre_cdm_end;
   struct agx_metal_compute_resources *pre_resources;
   unsigned nr_pre_resources;
   volatile uint32_t *icb_status;
   /* compute: the stream and its dispatch profiles (agx_metal_dispatch.h) */
   uint64_t cdm_base, cdm_end;
   const struct agx_metal_compute_resources *compute_resources;
   unsigned nr_compute_resources;
};

void agx_metal_command_fini(struct agx_metal_command *cmd);

/* Submits COMMANDS in order, each waiting for every earlier one (hk's
 * serialized barriers), signalling OUT_SYNCOBJ when all are done. Returns
 * 0 or a negative errno. */
int agx_metal_submit_commands(struct agx_device *dev, uint32_t queue_id,
                              const struct agx_metal_command *commands,
                              unsigned count, uint32_t out_syncobj);

#ifdef __cplusplus
}
#endif

#endif
