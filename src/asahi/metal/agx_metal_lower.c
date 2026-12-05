/*
 * Copyright 2026 the m5-metal authors
 * SPDX-License-Identifier: MIT
 *
 * agx_metal_lower_bindings: the AIR front end's Metal-indexed resource
 * accesses, bound to the per-stage argument table (agx_metal.h), descriptor
 * set 0 until agx_metal_lower_table_uniform.
 *
 *   load_ubo / load_ssbo / store_ssbo / ssbo_atomic(_swap) / get_ssbo_size
 *      (Metal buffer index, byte offset)
 *         -> the slot's address from the table, then a global access
 *   load_constant (byte offset)
 *         -> the constant data's address from the table, then a global load
 *   tex (texture_index [+ texture_offset], sampler_index)
 *         -> bindless_image_agx on the texture's record and
 *            bindless_sampler_agx on the sampler's, as Honeykrisp's
 *            hk_nir_lower_descriptors makes them
 *   image_* (Metal texture index)
 *         -> bindless_image_* on the record's texture descriptor (reads,
 *            queries) or PBE (writes, atomics), as hk's lower_image_intrin
 *
 * Unchecked by design: Metal does not bounds-check buffer accesses unless
 * asked to, and neither does this (our choice; a debug option can add it).
 */

#include "agx_metal.h"

#include "asahi/lib/agx_abi.h"
#include "compiler/air/nir_air.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"

#define TABLE_SET 0

struct lower_ctx {
   const struct air_shader_info *info;
   const char *error;
};

static nir_def *
table_base(nir_builder *b)
{
   return nir_load_descriptor_set_agx(b, TABLE_SET);
}

/* COMPS x BITS at a byte offset (32-bit) into the table */
static nir_def *
table_load(nir_builder *b, unsigned comps, unsigned bits, nir_def *offset,
           unsigned align)
{
   nir_def *addr = nir_iadd(b, table_base(b), nir_u2u64(b, offset));
   return nir_load_global_constant(b, comps, bits, addr, .align_mul = align,
                                   .access = ACCESS_CAN_REORDER);
}

static nir_def *
slot_offset(nir_builder *b, nir_def *index, unsigned base, unsigned stride)
{
   return nir_iadd_imm(b, nir_imul_imm(b, nir_u2u32(b, index), stride), base);
}

/* the address of byte OFFSET of Metal buffer INDEX */
static nir_def *
buffer_address(nir_builder *b, nir_def *index, nir_def *offset)
{
   nir_def *slot = table_load(b, 1, 64,
                              slot_offset(b, index, AGX_METAL_BUFFERS_OFFSET,
                                          AGX_METAL_BUFFER_STRIDE), 8);
   return nir_iadd(b, slot, nir_u2u64(b, offset));
}

/* texture INDEX's record, at its texture descriptor or its PBE */
static nir_def *
texture_handle(nir_builder *b, nir_def *index, unsigned part)
{
   return nir_bindless_image_agx(
      b, nir_iadd_imm(b, slot_offset(b, index, AGX_METAL_TEXTURES_OFFSET,
                                     AGX_METAL_TEXTURE_STRIDE), part),
      .desc_set = TABLE_SET);
}

/* sampler INDEX's block and its heap index */
static nir_def *
sampler_handle(nir_builder *b, nir_def *index)
{
   nir_def *offs =
      slot_offset(b, index, AGX_METAL_SAMPLERS_OFFSET, AGX_METAL_SAMPLER_STRIDE);
   nir_def *heap_index =
      table_load(b, 1, 16, nir_iadd_imm(b, offs, AGX_METAL_SAMPLER_HEAP_INDEX), 2);
   return nir_bindless_sampler_agx(b, offs, heap_index, .desc_set = TABLE_SET);
}

static bool
lower_tex(nir_builder *b, nir_tex_instr *tex)
{
   b->cursor = nir_before_instr(&tex->instr);

   if (nir_tex_instr_src_index(tex, nir_tex_src_texture_handle) >= 0)
      return false;

   /* Metal's index, plus the run-time one of a texture picked out of a local
    * array (air_to_nir's texture_offset) */
   nir_def *tindex = nir_imm_int(b, tex->texture_index);
   const int toff = nir_tex_instr_src_index(tex, nir_tex_src_texture_offset);
   if (toff >= 0) {
      tindex = nir_iadd(b, tindex, nir_u2u32(b, tex->src[toff].src.ssa));
      nir_tex_instr_remove_src(tex, toff);
   }
   nir_tex_instr_add_src(tex, nir_tex_src_texture_handle,
                         texture_handle(b, tindex, AGX_METAL_TEXTURE_DESCRIPTOR));
   tex->texture_index = 0;

   if (nir_tex_instr_need_sampler(tex)) {
      nir_def *sindex = nir_imm_int(b, tex->sampler_index);
      const int soff = nir_tex_instr_src_index(tex, nir_tex_src_sampler_offset);
      if (soff >= 0) {
         sindex = nir_iadd(b, sindex, nir_u2u32(b, tex->src[soff].src.ssa));
         nir_tex_instr_remove_src(tex, soff);
      }
      nir_tex_instr_add_src(tex, nir_tex_src_sampler_handle, sampler_handle(b, sindex));
      tex->sampler_index = 0;
   }
   return true;
}

/* The Metal [[buffer(n)]] the front end's buffer binding SRC is read
 * through: its own for a direct argument; the set's own for an argument
 * buffer's numbers, which the front end binds whole at an index of its own
 * (air_resource.argbuf_whole). agx_metal_compile refuses members bound
 * separately. */
static void
remap_buffer(nir_builder *b, nir_intrinsic_instr *intr, unsigned src, struct lower_ctx *ctx)
{
   if (!ctx->info || !nir_src_is_const(intr->src[src]))
      return;
   const unsigned binding = nir_src_as_uint(intr->src[src]);
   for (unsigned i = 0; i < ctx->info->num_resources; i++) {
      const struct air_resource *r = &ctx->info->resources[i];
      if ((r->kind == AIR_RESOURCE_CONSTANT_BUFFER || r->kind == AIR_RESOURCE_DEVICE_BUFFER) &&
          r->index == binding && r->argbuf_whole) {
         nir_src_rewrite(&intr->src[src], nir_imm_int(b, r->argbuf_set));
         return;
      }
   }
}

static bool
lower_intrinsic(nir_builder *b, nir_intrinsic_instr *intr, struct lower_ctx *ctx)
{
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *rep = NULL;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_get_ssbo_size:
   case nir_intrinsic_load_buffer_address_air:
      remap_buffer(b, intr, 0, ctx);
      break;
   case nir_intrinsic_store_ssbo:
      remap_buffer(b, intr, 1, ctx);
      break;
   default:
      break;
   }

   switch (intr->intrinsic) {
   /* a buffer pointer as a number (an indirect command buffer's index
    * buffer) */
   case nir_intrinsic_load_buffer_address_air:
      rep = buffer_address(b, intr->src[0].ssa, intr->src[1].ssa);
      break;
   case nir_intrinsic_load_ubo: {
      nir_def *addr = buffer_address(b, intr->src[0].ssa, intr->src[1].ssa);
      rep = nir_load_global_constant(b, intr->def.num_components, intr->def.bit_size,
                                     addr, .align_mul = nir_intrinsic_align_mul(intr),
                                     .align_offset = nir_intrinsic_align_offset(intr),
                                     .access = nir_intrinsic_access(intr) |
                                               ACCESS_CAN_REORDER);
      break;
   }
   case nir_intrinsic_load_ssbo: {
      nir_def *addr = buffer_address(b, intr->src[0].ssa, intr->src[1].ssa);
      rep = nir_load_global(b, intr->def.num_components, intr->def.bit_size, addr,
                            .align_mul = nir_intrinsic_align_mul(intr),
                            .align_offset = nir_intrinsic_align_offset(intr),
                            .access = nir_intrinsic_access(intr));
      break;
   }
   case nir_intrinsic_store_ssbo: {
      nir_def *addr = buffer_address(b, intr->src[1].ssa, intr->src[2].ssa);
      nir_store_global(b, intr->src[0].ssa, addr,
                       .write_mask = nir_intrinsic_write_mask(intr),
                       .align_mul = nir_intrinsic_align_mul(intr),
                       .align_offset = nir_intrinsic_align_offset(intr),
                       .access = nir_intrinsic_access(intr));
      nir_instr_remove(&intr->instr);
      return true;
   }
   case nir_intrinsic_ssbo_atomic: {
      nir_def *addr = buffer_address(b, intr->src[0].ssa, intr->src[1].ssa);
      rep = nir_global_atomic(b, intr->def.bit_size, addr, intr->src[2].ssa,
                              .atomic_op = nir_intrinsic_atomic_op(intr),
                              .access = nir_intrinsic_access(intr));
      break;
   }
   case nir_intrinsic_ssbo_atomic_swap: {
      nir_def *addr = buffer_address(b, intr->src[0].ssa, intr->src[1].ssa);
      rep = nir_global_atomic_swap(b, intr->def.bit_size, addr, intr->src[2].ssa,
                                   intr->src[3].ssa,
                                   .atomic_op = nir_intrinsic_atomic_op(intr),
                                   .access = nir_intrinsic_access(intr));
      break;
   }
   case nir_intrinsic_get_ssbo_size: {
      nir_def *offs = nir_iadd_imm(b, slot_offset(b, intr->src[0].ssa,
                                                  AGX_METAL_BUFFERS_OFFSET,
                                                  AGX_METAL_BUFFER_STRIDE), 8);
      rep = nir_u2uN(b, table_load(b, 1, 32, offs, 4), intr->def.bit_size);
      break;
   }
   case nir_intrinsic_load_constant: {
      nir_def *data = table_load(b, 1, 64, nir_imm_int(b, AGX_METAL_CONSTANT_DATA_OFFSET), 8);
      nir_def *off = nir_iadd_imm(b, nir_u2u32(b, intr->src[0].ssa), nir_intrinsic_base(intr));
      rep = nir_load_global_constant(b, intr->def.num_components, intr->def.bit_size,
                                     nir_iadd(b, data, nir_u2u64(b, off)),
                                     .align_mul = nir_intrinsic_align_mul(intr),
                                     .align_offset = nir_intrinsic_align_offset(intr),
                                     .access = ACCESS_CAN_REORDER);
      break;
   }
   /* reads and queries use the texture descriptor, writes and atomics the PBE
    * (hk_nir_lower_descriptors.c, lower_image_intrin) */
   case nir_intrinsic_image_load:
   case nir_intrinsic_image_size:
   case nir_intrinsic_image_samples:
      nir_rewrite_image_intrinsic(intr,
                                  texture_handle(b, intr->src[0].ssa,
                                                 AGX_METAL_TEXTURE_DESCRIPTOR),
                                  nir_image_intrinsic_type_bindless);
      return true;
   case nir_intrinsic_image_store:
   case nir_intrinsic_image_atomic:
   case nir_intrinsic_image_atomic_swap:
      nir_rewrite_image_intrinsic(intr,
                                  texture_handle(b, intr->src[0].ssa,
                                                 AGX_METAL_TEXTURE_PBE),
                                  nir_image_intrinsic_type_bindless);
      return true;
   case nir_intrinsic_image_levels: {
      /* The AGX backend lowers no bindless_image_levels; the texture
       * descriptor's query_levels it does (agx_nir_lower_texture.c,
       * lower_tex_crawl), and reads and queries share that descriptor. */
      nir_def *levels =
         nir_build_tex(b, nir_texop_query_levels,
                       .texture_handle = texture_handle(b, intr->src[0].ssa,
                                                        AGX_METAL_TEXTURE_DESCRIPTOR),
                       .dim = nir_intrinsic_image_dim(intr),
                       .is_array = nir_intrinsic_image_array(intr),
                       .can_speculate = true);
      rep = nir_u2uN(b, levels, intr->def.bit_size);
      break;
   }
   default:
      return false;
   }

   nir_def_replace(&intr->def, rep);
   return true;
}

static bool
lower_instr(nir_builder *b, nir_instr *instr, void *data)
{
   switch (instr->type) {
   case nir_instr_type_tex:
      return lower_tex(b, nir_instr_as_tex(instr));
   case nir_instr_type_intrinsic:
      return lower_intrinsic(b, nir_instr_as_intrinsic(instr), data);
   default:
      return false;
   }
}

bool
agx_metal_lower_bindings(nir_shader *nir, const struct air_shader_info *info,
                         const char **error)
{
   struct lower_ctx ctx = { .info = info };

   nir_shader_instructions_pass(nir, lower_instr, nir_metadata_control_flow, &ctx);
   if (ctx.error) {
      *error = ctx.error;
      return false;
   }
   return true;
}

/* A texture read, sample or gather into a half/short vector: read 32-bit,
 * then convert. M5 takes texture reads only through the heaps (texture
 * instructions have no 32-bit bindless form there), and
 * agx_nir_lower_g17g_indexed_reads admits only 32-bit results. */
static bool
widen_16bit_tex(nir_builder *b, nir_tex_instr *tex, void *data)
{
   if (tex->def.bit_size != 16 || nir_tex_instr_is_query(tex))
      return false;

   const nir_alu_type base = nir_alu_type_get_base_type(tex->dest_type);
   b->cursor = nir_after_instr(&tex->instr);
   tex->def.bit_size = 32;
   tex->dest_type = base | 32;
   nir_def *narrow = base == nir_type_float ? nir_f2f16(b, &tex->def)
                                            : nir_u2u16(b, &tex->def);
   nir_def_rewrite_uses_after(&tex->def, narrow);
   return true;
}

bool
agx_metal_widen_16bit_tex(nir_shader *nir)
{
   return nir_shader_tex_pass(nir, widen_16bit_tex, nir_metadata_control_flow, NULL);
}

unsigned
agx_metal_table_uniform(unsigned stage, unsigned nr_vbos)
{
   switch (stage) {
   case MESA_SHADER_VERTEX:
      return AGX_METAL_VERTEX_UNIFORM_BASE + AGX_ABI_VUNI_COUNT_VK(nr_vbos);
   case MESA_SHADER_FRAGMENT:
      return AGX_METAL_FRAGMENT_TABLE_UNIFORM;
   default:
      return AGX_METAL_TABLE_UNIFORM;
   }
}

/* a draw word at the intrinsic's own width, as hk's
 * _lower_sysval_to_root_table */
static nir_def *
draw_word(nir_builder *b, nir_intrinsic_instr *intr, unsigned offset)
{
   return table_load(b, intr->def.num_components, intr->def.bit_size,
                     nir_imm_int(b, offset), 4);
}

struct draw_ctx {
   unsigned nr_vbos;
   const char *error;
};

/* hk_nir_lower_descriptors.c lower_uvs_index, on the table's draw words */
static bool
lower_draw_sysval(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct draw_ctx *ctx = data;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *rep;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_uvs_index_agx: {
      const unsigned slot = nir_intrinsic_io_semantics(intr).location;
      rep = nir_u2u16(b, table_load(b, 1, 8,
                                    nir_imm_int(b, AGX_METAL_DRAW_UVS_INDEX + slot), 1));
      break;
   }
   case nir_intrinsic_load_shader_part_tests_zs_agx:
      rep = draw_word(b, intr, AGX_METAL_DRAW_NO_EPILOG_DISCARD);
      break;
   case nir_intrinsic_load_clip_z_coeff:
      rep = draw_word(b, intr, AGX_METAL_DRAW_CLIP_Z_COEFF);
      break;
   case nir_intrinsic_load_api_sample_mask_agx:
      rep = draw_word(b, intr, AGX_METAL_DRAW_API_SAMPLE_MASK);
      break;
   case nir_intrinsic_load_alpha_to_coverage_agx:
      rep = draw_word(b, intr, AGX_METAL_DRAW_ALPHA_TO_COVERAGE);
      break;
   case nir_intrinsic_load_sample_positions_agx:
      rep = draw_word(b, intr, AGX_METAL_DRAW_SAMPLE_POSITIONS);
      break;
   case nir_intrinsic_load_sample_positions_hi_agx:
      rep = draw_word(b, intr, AGX_METAL_DRAW_SAMPLE_POSITIONS_HI);
      break;
   case nir_intrinsic_load_depth_never_agx:
      rep = draw_word(b, intr, AGX_METAL_DRAW_DEPTH_NEVER);
      break;
   case nir_intrinsic_load_is_first_fan_agx:
      rep = nir_ieq_imm(b, table_load(b, 1, 16, nir_imm_int(b, AGX_METAL_DRAW_PROVOKING), 2), 1);
      break;
   case nir_intrinsic_load_provoking_last:
      rep = nir_b2b32(b, nir_ieq_imm(b, table_load(b, 1, 16,
                                                   nir_imm_int(b, AGX_METAL_DRAW_PROVOKING), 2),
                                     2));
      break;
   /* the vertex ABI's uniforms, as hk */
   case nir_intrinsic_load_base_vertex:
   case nir_intrinsic_load_first_vertex:
   case nir_intrinsic_load_base_instance:
   case nir_intrinsic_load_draw_id: {
      if (b->shader->info.stage != MESA_SHADER_VERTEX) {
         ctx->error = "a vertex draw parameter outside the vertex stage";
         return false;
      }
      unsigned base = AGX_ABI_VUNI_FIRST_VERTEX(ctx->nr_vbos), size = 32;
      if (intr->intrinsic == nir_intrinsic_load_base_instance) {
         base = AGX_ABI_VUNI_BASE_INSTANCE(ctx->nr_vbos);
      } else if (intr->intrinsic == nir_intrinsic_load_draw_id) {
         base = AGX_ABI_VUNI_DRAW_ID(ctx->nr_vbos);
         size = 16;
      }
      nir_def *val = nir_load_preamble(b, 1, size,
                                       .base = AGX_METAL_VERTEX_UNIFORM_BASE + base);
      rep = nir_u2uN(b, val, intr->def.bit_size);
      break;
   }
   /* hk_nir_lower_descriptors.c: the counts through cs.group_count_addr */
   case nir_intrinsic_load_num_workgroups: {
      if (b->shader->info.stage != MESA_SHADER_COMPUTE) {
         ctx->error = "threadgroups_per_grid outside a kernel";
         return false;
      }
      nir_def *grid = table_load(b, 1, 64, nir_imm_int(b, AGX_METAL_GRID_OFFSET), 8);
      nir_def *val = nir_load_global_constant(b, 3, 32, grid, .align_mul = 4,
                                              .access = ACCESS_CAN_REORDER |
                                                        ACCESS_CAN_SPECULATE);
      rep = nir_u2uN(b, val, intr->def.bit_size);
      break;
   }
   default:
      return false;
   }

   nir_def_replace(&intr->def, rep);
   return true;
}

bool
agx_metal_lower_draw_sysvals(nir_shader *nir, unsigned nr_vbos, const char **error)
{
   struct draw_ctx ctx = { .nr_vbos = nr_vbos };
   nir_shader_intrinsics_pass(nir, lower_draw_sysval, nir_metadata_control_flow, &ctx);
   if (ctx.error) {
      *error = ctx.error;
      return false;
   }
   return true;
}

/* hk_shader.c lower_uniforms, for one set */
static bool
lower_table_uniform(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const unsigned uniform = *(const unsigned *)data;

   if (intr->intrinsic == nir_intrinsic_bindless_image_agx ||
       intr->intrinsic == nir_intrinsic_bindless_sampler_agx) {
      /* a 64-bit index is a heap index from agx_nir_lower_g17g_indexed_reads,
       * whose desc_set 0 is the texture heap, not this table */
      if (nir_intrinsic_desc_set(intr) != TABLE_SET ||
          intr->src[0].ssa->bit_size != 32)
         return false;
      nir_intrinsic_set_desc_set(intr, uniform);
      return true;
   }
   if (intr->intrinsic != nir_intrinsic_load_descriptor_set_agx)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_load_preamble(b, 1, 64, .base = uniform));
   return true;
}

bool
agx_metal_lower_table_uniform(nir_shader *nir, unsigned uniform)
{
   return nir_shader_intrinsics_pass(nir, lower_table_uniform,
                                     nir_metadata_control_flow, &uniform);
}

/* hk_shader.c hk_g17p_lower_storage_records (3696-3720), which hk runs on
 * the M5 after lower_uniforms (5375-5379): a store's handle names its PBE by
 * byte offset, the M5's imgwci by the index of a 32-byte PBE record
 * (HK_G17P_PBE_RECORD_SIZE) in the heap its uniform points at -- here the
 * argument table (agx3_pack_binary.c agx3_emit_storage_image_write). hk's
 * folding of a shifted or constant offset (hk_g17p_pbe_record) is left to
 * the optimizer. */
static bool
lower_pbe_record(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_bindless_image_store)
      return false;

   nir_intrinsic_instr *handle = nir_src_as_intrinsic(intr->src[0]);
   assert(handle && handle->intrinsic == nir_intrinsic_bindless_image_agx);

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *record = nir_ushr_imm(b, handle->src[0].ssa, 5 /* log2(32) */);
   nir_src_rewrite(&intr->src[0],
                   nir_bindless_image_agx(b, record,
                                          .desc_set = nir_intrinsic_desc_set(handle)));
   return true;
}

bool
agx_metal_lower_pbe_records(nir_shader *nir)
{
   return nir_shader_intrinsics_pass(nir, lower_pbe_record, nir_metadata_control_flow,
                                     NULL);
}
