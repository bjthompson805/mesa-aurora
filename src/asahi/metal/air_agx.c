/*
 * Copyright 2026 the m5-metal authors
 * SPDX-License-Identifier: MIT
 *
 * air_agx: Apple AIR (a .metallib or a bare module) all the way to M5
 * machine code, offline, with agx_metal_compile. One line per function:
 *
 *   NAME <tab> STAGE <tab> ok <tab> size=N gprs=N        compiled
 *   NAME <tab> STAGE <tab> fail <tab> step: why           where it stopped
 *   NAME <tab> STAGE <tab> skip <tab> why                 not attempted yet
 *
 * AIR_AGX_SAMPLES (1, 2, 4 or 8; default 1): the fragments' sample count.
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

#include "agx_metal.h"
#include "compiler/air/nir_air.h"
#include "compiler/glsl_types.h"
#include "compiler/shader_enums.h"
#include "util/ralloc.h"

static struct agx_metal_compile_options options = { .samples = 1 };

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
stage_name(unsigned s)
{
   switch (s) {
   case MESA_SHADER_VERTEX: return "vertex";
   case MESA_SHADER_FRAGMENT: return "fragment";
   case MESA_SHADER_COMPUTE: return "kernel";
   case MESA_SHADER_NONE: return "?";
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
   struct agx_metal_shader shader;
   const char *why = NULL;
   enum agx_metal_status st =
      agx_metal_compile(ctx, bitcode, size, &options, &shader, &why);

   printf("%s\t%s\t", name, stage_name(shader.stage));
   if (st == AGX_METAL_OK) {
      printf("ok\tsize=%u gprs=%u%s%s\n", shader.part.info.main_size,
             shader.part.info.nr_gprs, shader.indexed ? " indexed" : "",
             shader.cprog ? " cprog" : "");
      free(shader.part.binary);
   } else {
      printf(st == AGX_METAL_SKIP ? "skip\t" : "fail\t");
      one_line(why);
      putchar('\n');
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
      options.samples = atoi(s);
      if (options.samples != 1 && options.samples != 2 && options.samples != 4 &&
          options.samples != 8) {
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
