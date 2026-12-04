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
#include "compiler/air/nir_air.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "util/ralloc.h"

#define CHIP AGX_CHIP_G17G /* the M5's GPU */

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
   printf("%s\t%s\t", name, stage_name(nir->info.stage));

   if (nir->info.stage != MESA_SHADER_COMPUTE) {
      printf("skip\tvertex/fragment I/O lowering not written yet\n");
      ralloc_free(ctx);
      return;
   }

   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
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
   NIR_PASS(_, nir, agx_nir_lower_texture_with_buffer_metadata,
            agx_chip_descriptor_generation(CHIP), false, 0, false);
   NIR_PASS(_, nir, agx_nir_lower_multisampled_image_store);
   agx_preprocess_nir_m5(nir);
   /* M5 samples and fetches through the heaps, as hk_compile_nir does */
   const bool indexed = agx_nir_lower_g17g_indexed_reads(nir);
   NIR_PASS(_, nir, agx_metal_lower_table_uniform);

   struct agx_shader_key key = {
      .dev = { .chip = CHIP, .encoding = agx_chip_isa_encoding(CHIP) },
      .reserved_preamble = AGX_METAL_RESERVED_PREAMBLE,
      .g17p_texture_uniform_base = AGX_METAL_TEXTURE_HEAP_UNIFORM,
      .has_scratch = true,
      .promote_constants = true,
      .promote_textures = true,
   };
   struct agx_shader_part part = { 0 };
   if (!agx_compile_shader_nir(nir, &key, &part)) {
      printf("fail\tagx: ");
      one_line(agx_last_compile_refusal());
      putchar('\n');
   } else {
      printf("ok\tsize=%u gprs=%u%s\n", part.info.main_size, part.info.nr_gprs,
             indexed ? " indexed" : "");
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
