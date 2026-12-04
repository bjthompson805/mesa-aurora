/*
 * Copyright 2026 the m5-metal authors
 * SPDX-License-Identifier: MIT
 *
 * air_agx: Apple AIR (a .metallib or a bare module) all the way to M5
 * machine code, offline: air_to_nir (src/compiler/air), the Metal argument
 * table binding (agx_metal_lower_bindings), agx_preprocess_nir_m5 and
 * agx_compile_shader_nir for the M5's GPU (G17G). One line per function:
 *
 *   NAME <tab> STAGE <tab> ok <tab> size=N gprs=N        compiled
 *   NAME <tab> STAGE <tab> fail <tab> step: why           where it stopped
 *   NAME <tab> STAGE <tab> skip <tab> why                 not attempted yet
 *
 * Vertex and fragment functions compile as Honeykrisp's M5 main parts: the
 * vertex attributes from a prolog, the colour outputs to an epilog, so
 * neither depends on the pipeline's vertex descriptor or attachment formats.
 *
 * Function constants are all zero, as air2nir --report compiles them.
 * usage: air_agx FILE [FUNCTION]
 */

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "agx_compile.h"
#include "agx_debug.h"
#include "agx_metal.h"
#include "agx_nir.h"
#include "asahi/lib/agx_chip.h"
#include "asahi/lib/agx_linker.h"
#include "asahi/lib/agx_tilebuffer.h"
#include "asahi/lib/agx_uvs.h"
#include "util/bitset.h"
#include "compiler/air/nir_air.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "util/ralloc.h"

#define CHIP AGX_CHIP_G17G /* the M5's GPU */

/* the render pipeline's rasterSampleCount: AIR_AGX_SAMPLES, default 1 */
static unsigned samples = 1;

static const void *
map_file(const char *path, size_t *size)
{
   int fd = open(path, O_RDONLY);
   if (fd < 0) {
      fprintf(stderr, "air_agx: %s: %s\n", path, strerror(errno));
      return NULL;
   }
   struct stat st;
   fstat(fd, &st);
   *size = st.st_size;
   void *p = mmap(NULL, st.st_size ? st.st_size : 1, PROT_READ, MAP_PRIVATE, fd, 0);
   close(fd);
   return p == MAP_FAILED ? NULL : p;
}

static const char *
stage_name(mesa_shader_stage s)
{
   switch (s) {
   case MESA_SHADER_VERTEX: return "vertex";
   case MESA_SHADER_FRAGMENT: return "fragment";
   case MESA_SHADER_COMPUTE: return "kernel";
   default: return "other";
   }
}

/* hk_shader.c glsl_type_size: I/O counted in vec4 slots */
static unsigned
io_type_size(const struct glsl_type *type, bool bindless)
{
   return glsl_count_attribute_slots(type, false);
}

static void
one_line(const char *s)
{
   for (; s && *s; s++)
      putchar(*s == '\n' || *s == '\t' ? ' ' : *s);
}

static void
compile_one(const char *name, const void *bitcode, size_t size)
{
   void *ctx = ralloc_context(NULL);
   const char *err = NULL;

   struct air_constant_value *fc;
   unsigned num_fc = air_module_function_constants(ctx, bitcode, size, &fc);
   struct air_to_nir_options options = { .constants = fc, .num_constants = num_fc };
   struct air_shader_info info;
   nir_shader *nir = air_to_nir(ctx, bitcode, size, NULL, &options, &agx_nir_options,
                                &info, &err);
   if (!nir) {
      printf("%s\t?\tfail\tair_to_nir: ", name);
      one_line(err);
      putchar('\n');
      ralloc_free(ctx);
      return;
   }
   const mesa_shader_stage stage = nir->info.stage;
   const bool graphics = stage == MESA_SHADER_VERTEX || stage == MESA_SHADER_FRAGMENT;
   printf("%s\t%s\t", name, stage_name(stage));
   if (!graphics && stage != MESA_SHADER_COMPUTE) {
      printf("skip\tstage not handled\n");
      ralloc_free(ctx);
      return;
   }
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   if (graphics)
      NIR_PASS(_, nir, nir_lower_system_values);
   /* Metal's [[position]] is the pixel centre, as Vulkan's FragCoord
    * (hk_lower_nir) */
   if (stage == MESA_SHADER_FRAGMENT)
      NIR_PASS(_, nir, nir_lower_wpos_center);
   /* Texture lowering as Honeykrisp does for M5 (hk_shader.c): the early
    * pass before the bindings, the descriptor-generation pass after. */
   NIR_PASS(_, nir, agx_nir_lower_g17p_texture_early,
            agx_chip_sampler_generation(CHIP) == AGX_SAMPLER_GENERATION_GEN4,
            true /* M5 keeps the LOD bias in the sampler */);
   if (!agx_metal_lower_bindings(nir, &err)) {
      printf("fail\tbindings: ");
      one_line(err);
      putchar('\n');
      ralloc_free(ctx);
      return;
   }
   nir_validate_shader(nir, "after agx_metal_lower_bindings");
   /* stage I/O to intrinsics, as hk_lower_nir: an indexed input or output
    * becomes a select chain (constant coefficients on M5), then slots */
   if (graphics) {
      NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees,
               nir_var_shader_in | nir_var_shader_out, UINT32_MAX);
      NIR_PASS(_, nir, nir_lower_io, nir_var_shader_in | nir_var_shader_out,
               io_type_size,
               nir_lower_io_lower_64bit_to_32 |
                  nir_lower_io_use_interpolated_input_intrinsics);
   }
   NIR_PASS(_, nir, agx_nir_lower_texture_with_buffer_metadata,
            agx_chip_descriptor_generation(CHIP), false, 0, false);
   NIR_PASS(_, nir, agx_nir_lower_multisampled_image_store);
   agx_preprocess_nir_m5(nir);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   if (stage == MESA_SHADER_FRAGMENT && nir->info.fs.uses_sample_shading &&
       samples > 1) {
      /* hk unrolls these once per sample count (hk_compile_nir) */
      printf("skip\tsample shading at %u samples: not written yet\n", samples);
      ralloc_free(ctx);
      return;
   }
   /* Per-sample execution at one sample is per pixel, and the sample
    * positions (the pixel centre without sample shading) decode from 4 or 8
    * nibbles, as hk_compile_fs_sample_variant for M5 */
   if (stage == MESA_SHADER_FRAGMENT) {
      if (samples == 1)
         NIR_PASS(_, nir, agx_nir_lower_g17p_1x_sample_shading);
      if (samples > 4)
         NIR_PASS(_, nir, agx_nir_lower_sample_intrinsics_wide, false);
      else
         NIR_PASS(_, nir, agx_nir_lower_sample_intrinsics, false);
   }

   /* Vertex fetch through a prolog (hk's default, hk_compile_shader_impl):
    * the main part reads each attribute from the registers the prolog
    * fills, so it does not depend on the vertex descriptor's formats. */
   unsigned nr_vbos = 0;
   if (stage == MESA_SHADER_VERTEX) {
      BITSET_DECLARE(components, AGX_MAX_ATTRIBS * 4) = { 0 };
      NIR_PASS(_, nir, nir_recompute_io_bases, nir_var_shader_in);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, agx_nir_gather_vs_inputs, components);
      NIR_PASS(_, nir, agx_nir_lower_vs_input_to_prolog);
      nr_vbos = DIV_ROUND_UP(BITSET_LAST_BIT(components), 4);
   }

   /* M5 samples and fetches through the heaps, as hk_compile_nir does */
   NIR_PASS(_, nir, agx_metal_widen_16bit_tex);
   const bool indexed = agx_nir_lower_g17g_indexed_reads(nir);

   if (stage == MESA_SHADER_FRAGMENT) {
      /* hk_compile_nir's fragment lowering, without sample shading: colour
       * outputs to the epilog, the deferred M5 coverage update,
       * interpolation with the layer as a varying */
      struct agx_fs_epilog_link_info epilog = { 0 };
      NIR_PASS(_, nir, agx_nir_lower_discard_zs_emit);
      NIR_PASS(_, nir, agx_nir_lower_fs_output_to_epilog_for_device, CHIP,
               &epilog);
      NIR_PASS(_, nir, agx_nir_lower_sample_mask_deferred_m5);
      NIR_PASS(_, nir, agx_nir_apply_api_mask_to_force_early, CHIP);
      /* M5 has no encoding for reading the sample count (SR samples_log2):
       * hk specializes the shader for it, and Metal fixes it in the
       * pipeline (rasterSampleCount). Offline: SAMPLES, 1 by default */
      NIR_PASS(_, nir, agx_nir_specialize_sample_count, samples);
      NIR_PASS(_, nir, agx_nir_lower_fs_active_samples_to_register);
      NIR_PASS(_, nir, agx_nir_lower_interpolation, true);
   } else if (stage == MESA_SHADER_VERTEX) {
      /* hk_lower_hw_vs for M5. No default point size: Metal's point
       * primitives need the shader's [[point_size]] (our reading of the
       * Metal spec; hk writes one for Vulkan) */
      struct agx_unlinked_uvs_layout uvs = { 0 };
      NIR_PASS(_, nir, nir_lower_point_size, 1.0f, 511.95f);
      NIR_PASS(_, nir, agx_nir_preserve_position_order);
      NIR_PASS(_, nir, nir_lower_io_to_scalar, nir_var_shader_out, NULL, NULL);
      NIR_PASS(_, nir, agx_nir_lower_cull_distance_vs);
      NIR_PASS(_, nir, agx_nir_lower_default_layer);
      NIR_PASS(_, nir, agx_nir_lower_uvs, &uvs, true, false, -1);
   }
   if (graphics && !agx_metal_lower_draw_sysvals(nir, nr_vbos, &err)) {
      printf("fail\tdraw values: ");
      one_line(err);
      putchar('\n');
      ralloc_free(ctx);
      return;
   }
   const unsigned table = agx_metal_table_uniform(stage, nr_vbos);
   NIR_PASS(_, nir, agx_metal_lower_table_uniform, table);

   /* hk's M5 key; the graphics stages without their constant programs
    * (hk_g17p_compile_vs_cprog / _fs_cprog) for now */
   struct agx_shader_key key = {
      .dev = { .chip = CHIP, .encoding = agx_chip_isa_encoding(CHIP) },
      .reserved_preamble = table + 4,
      .g17p_texture_uniform_base = AGX_METAL_TEXTURE_HEAP_UNIFORM,
      .no_stop = stage == MESA_SHADER_FRAGMENT,
      .no_preamble = graphics,
      .has_scratch = true,
      .promote_constants = true,
      .promote_textures = true,
      .fs.nr_samples = stage == MESA_SHADER_FRAGMENT ? samples : 0,
      /* M5 kernels run their preamble as a native constant program
       * (hk_compile_nir's m5_compute_cprog) */
      .agx3_native_cprog = stage == MESA_SHADER_COMPUTE,
   };
   struct agx_shader_part part = { 0 };
   bool compiled = false, cprog = false;
   if (key.agx3_native_cprog) {
      /* hk: a constant program can need a form the AGX3 packer does not
       * encode; compile the kernel without one then */
      nir_shader *attempt = nir_shader_clone(ctx, nir);
      compiled = cprog = agx_compile_shader_nir(attempt, &key, &part);
      if (!compiled) {
         memset(&part, 0, sizeof(part));
         key.agx3_native_cprog = false;
         key.no_preamble = true;
      }
   }
   if (!compiled)
      compiled = agx_compile_shader_nir(nir, &key, &part);
   if (!compiled) {
      printf("fail\tagx: ");
      one_line(agx_last_compile_refusal());
      putchar('\n');
   } else {
      printf("ok\tsize=%u gprs=%u%s%s\n", part.info.main_size, part.info.nr_gprs,
             indexed ? " indexed" : "", cprog ? " cprog" : "");
   }
   ralloc_free(ctx);
}

int
main(int argc, char **argv)
{
   if (argc < 2 || argc > 3) {
      fprintf(stderr, "usage: air_agx FILE [FUNCTION]\n");
      return 2;
   }
   const char *s = getenv("AIR_AGX_SAMPLES");
   if (s) {
      samples = atoi(s);
      if (samples != 1 && samples != 2 && samples != 4 && samples != 8) {
         fprintf(stderr, "air_agx: AIR_AGX_SAMPLES must be 1, 2, 4 or 8\n");
         return 2;
      }
   }
   glsl_type_singleton_init_or_ref();
   setvbuf(stdout, NULL, _IOLBF, 0);

   size_t size;
   const uint8_t *data = map_file(argv[1], &size);
   if (!data)
      return 1;

   void *ctx = ralloc_context(NULL);
   if (size >= 4 && !memcmp(data, "MTLB", 4)) {
      struct air_metallib lib;
      const char *err;
      if (!air_metallib_parse(ctx, data, size, &lib, &err)) {
         fprintf(stderr, "air_agx: %s: %s\n", argv[1], err);
         return 1;
      }
      for (unsigned i = 0; i < lib.num_functions; i++) {
         if (argc == 3 && strcmp(argv[2], lib.functions[i].name))
            continue;
         compile_one(lib.functions[i].name, lib.functions[i].bitcode,
                     lib.functions[i].bitcode_size);
      }
   } else {
      const char *base = strrchr(argv[1], '/');
      compile_one(base ? base + 1 : argv[1], data, size);
   }
   ralloc_free(ctx);
   glsl_type_singleton_decref();
   return 0;
}
