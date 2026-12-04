/*
 * Copyright 2026 the m5-metal authors
 * SPDX-License-Identifier: MIT
 *
 * metal_run: one Metal kernel on the M5's GPU, the first end-to-end check of
 * the Metal path on agxdrm. It compiles FUNCTION of a .metallib with
 * agx_metal_compile, binds three buffers in the argument table (index 0: N
 * uints 0..N-1, index 1: N uints for the result, index 2: the uints
 * {5, 11}) and launches N threads in threadgroups of 64 the way Honeykrisp
 * launches an M5 kernel (hk_cmd_dispatch.c), through agx_metal_dispatch.h:
 * the uniforms through the state-loader program's uniform ranges, the
 * kernel's constant program if it has one, one direct CDM launch, the stream
 * terminator, one compute command to agxdrm. It prints the first results and
 * checks them if CHECK is given:
 *
 *   MUL,ADD   out[i] = i * MUL + ADD
 *   rev64     each group of 64 reversed: out[i] = (i & ~63) + 63 - (i & 63)
 *   grid      out[i] = i + 1000 * threadgroups + 1000000 * threads (grid_size)
 *
 * METAL_RUN_NO_CPROG=1 compiles the kernel without a constant program.
 * METAL_RUN_INDIRECT=1 launches it indirectly: the threadgroup counts
 * {N/64, 1, 1} in GPU memory, read by the GPU (dispatchThreadgroups:
 * indirectBuffer:).
 *
 * usage: metal_run FILE.metallib FUNCTION N [CHECK]
 */

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <xf86drm.h>

#include "agx_metal.h"
#include "agx_metal_dispatch.h"
#include "asahi/lib/agx_bo.h"
#include "asahi/lib/agx_device.h"
#include "asahi/lib/agx_helpers.h"
#include "asahi/layout/layout.h"
#include "asahi/vulkan/hk_native_descriptor_pack.h"
#include "asahi/vulkan/hk_native_sampler.h"
#include "compiler/air/nir_air.h"
#include "compiler/glsl_types.h"
#include "drm-uapi/asahi_drm.h"
#include "util/format/u_format.h"
#include "util/ralloc.h"

#define CHIP     AGX_CHIP_G17G
#define LOCAL    64
#define FAIL(...)                                                              \
   do {                                                                        \
      fprintf(stderr, "metal_run: " __VA_ARGS__);                              \
      fputc('\n', stderr);                                                     \
      return 1;                                                                \
   } while (0)

static const void *
map_file(const char *path, size_t *size)
{
   int fd = open(path, O_RDONLY);
   if (fd < 0)
      return NULL;
   struct stat st;
   fstat(fd, &st);
   *size = st.st_size;
   void *p = mmap(NULL, st.st_size ? st.st_size : 1, PROT_READ, MAP_PRIVATE, fd, 0);
   close(fd);
   return p == MAP_FAILED ? NULL : p;
}

static struct agx_bo *
bo_new(struct agx_device *dev, size_t size, unsigned align, enum agx_bo_flags flags,
       const char *label, void **map)
{
   struct agx_bo *bo = agx_bo_create(dev, size, align, flags, label);
   if (!bo)
      return NULL;
   *map = agx_bo_map(bo);
   if (!*map || !bo->va)
      return NULL;
   memset(*map, 0, size);
   return bo;
}

/* A linear one-level 2D texture's native M5 descriptor, the fields
 * hk_image_view.c pack_texture sets for one */
static bool
pack_linear_2d(enum pipe_format format, uint64_t address, unsigned width,
               unsigned height, unsigned stride_B,
               struct hk_native_texture_descriptor *out)
{
   const struct util_format_description *desc = util_format_description(format);
   struct AGX_TEXTURE cfg = { AGX_TEXTURE_header };
   cfg.dimension = AGX_TEXTURE_DIMENSION_2D;
   cfg.layout = agx_translate_layout(AIL_TILING_LINEAR);
   cfg.channels = ail_pixel_format[format].channels;
   cfg.type = ail_pixel_format[format].type;
   cfg.swizzle_r = agx_channel_from_pipe(desc->swizzle[0]);
   cfg.swizzle_g = agx_channel_from_pipe(desc->swizzle[1]);
   cfg.swizzle_b = agx_channel_from_pipe(desc->swizzle[2]);
   cfg.swizzle_a = agx_channel_from_pipe(desc->swizzle[3]);
   cfg.address = address;
   cfg.width = width;
   cfg.height = height;
   cfg.first_level = 0;
   cfg.last_level = 0;
   cfg.depth = 1;
   cfg.stride = stride_B - 16;
   return hk_pack_native_texture(agx_chip_descriptor_generation(CHIP), out, &cfg);
}

int
main(int argc, char **argv)
{
   if (argc != 4 && argc != 5)
      FAIL("usage: metal_run FILE.metallib FUNCTION N [MUL,ADD | rev64 | grid]");
   const unsigned n = strtoul(argv[3], NULL, 0);
   const bool check = argc == 5;
   const bool rev64 = check && !strcmp(argv[4], "rev64");
   const bool grid = check && !strcmp(argv[4], "grid");
   uint32_t mul = 0, add = 0;
   if (check && !rev64 && !grid && sscanf(argv[4], "%u,%u", &mul, &add) != 2)
      FAIL("CHECK is MUL,ADD, rev64 or grid");
   const char *ind = getenv("METAL_RUN_INDIRECT");
   const bool indirect = ind && *ind == '1';
   if (!n || n % LOCAL)
      FAIL("N must be a nonzero multiple of %u", LOCAL);

   glsl_type_singleton_init_or_ref();
   void *ctx = ralloc_context(NULL);

   /* compile */
   size_t size;
   const uint8_t *data = map_file(argv[1], &size);
   struct air_metallib lib;
   const char *err;
   if (!data || !air_metallib_parse(ctx, data, size, &lib, &err))
      FAIL("%s: not a metallib", argv[1]);
   const struct air_metallib_function *fn = NULL;
   for (unsigned i = 0; i < lib.num_functions; i++) {
      if (!strcmp(lib.functions[i].name, argv[2]))
         fn = &lib.functions[i];
   }
   if (!fn)
      FAIL("%s: no function %s", argv[1], argv[2]);
   const char *nc = getenv("METAL_RUN_NO_CPROG");
   const struct agx_metal_compile_options opts = { .no_cprog = nc && *nc == '1' };
   struct agx_metal_shader sh;
   if (agx_metal_compile(ctx, fn->bitcode, fn->bitcode_size, &opts, &sh, &err) !=
       AGX_METAL_OK)
      FAIL("compile: %s", err);
   if (sh.stage != MESA_SHADER_COMPUTE)
      FAIL("%s is not a kernel", argv[2]);
   const struct agx_shader_info *info = &sh.part.info;
   printf("compiled: %u bytes, %u GPRs, scratch %u, rodata %u halves at %u, "
          "local %u, constant program %u bytes\n",
          info->main_size, info->nr_gprs, info->scratch_size, info->rodata.size_16,
          info->rodata.base_uniform, info->local_size,
          info->has_preamble ? info->preamble_size : 0);

   /* device and queue */
   struct agx_device dev = { 0 };
   dev.fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   if (dev.fd < 0)
      FAIL("/dev/dri/renderD128: %s", strerror(errno));
   if (!agx_open_device(ctx, &dev))
      FAIL("agx_open_device failed");
   if (dev.chip != CHIP)
      FAIL("not an M5 GPU (chip %u)", dev.chip);
   const uint32_t queue = agx_create_command_queue(&dev, DRM_ASAHI_PRIORITY_MEDIUM);

   /* memory: the kernel and the launch's state-loader program in the USC
    * window, the rest anywhere */
   struct agx_metal_kernel kernel;
   if (!agx_metal_kernel_upload(&dev, &sh, &kernel, &err))
      FAIL("kernel upload: %s", err);
   void *program_map, *cdm_map, *table_map, *uni_map, *in_map, *out_map;
   struct agx_bo *program_bo = bo_new(&dev, AGX_METAL_LAUNCH_PROGRAM_SIZE,
                                      AGX_METAL_LAUNCH_PROGRAM_ALIGN,
                                      AGX_BO_EXEC | AGX_BO_LOW_VA,
                                      "metal_run program", &program_map);
   struct agx_bo *cdm_bo = bo_new(&dev, 4096, 4096, 0, "metal_run CDM", &cdm_map);
   struct agx_bo *table_bo = bo_new(&dev, AGX_METAL_TABLE_SIZE, 64, 0,
                                    "metal_run argument table", &table_map);
   struct agx_bo *uni_bo = bo_new(&dev, AGX_METAL_LAUNCH_UNIFORMS_SIZE,
                                  AGX_METAL_LAUNCH_UNIFORMS_ALIGN, 0, "metal_run uniforms",
                                  &uni_map);
   struct agx_bo *in_bo = bo_new(&dev, n * 4, 64, 0, "metal_run in", &in_map);
   struct agx_bo *out_bo = bo_new(&dev, n * 4, 64, 0, "metal_run out", &out_map);
   void *k_map;
   struct agx_bo *k_bo = bo_new(&dev, 64, 64, 0, "metal_run constants", &k_map);
   if (!program_bo || !cdm_bo || !table_bo || !uni_bo || !in_bo || !out_bo || !k_bo)
      FAIL("buffer allocation failed");
   ((uint32_t *)k_map)[0] = 5;
   ((uint32_t *)k_map)[1] = 11;
   /* the indirect arguments, past buffer 2's 8 bytes */
   ((uint32_t *)k_map)[4] = n / LOCAL;
   ((uint32_t *)k_map)[5] = 1;
   ((uint32_t *)k_map)[6] = 1;

   for (unsigned i = 0; i < n; i++) {
      ((uint32_t *)in_map)[i] = i;
      ((uint32_t *)out_map)[i] = 0xdeadbeef;
   }

   /* the argument table: buffer 0 and 1 as { address, length } */
   uint64_t *b0 = (uint64_t *)((uint8_t *)table_map + AGX_METAL_BUFFERS_OFFSET);
   b0[0] = in_bo->va->addr;
   b0[1] = n * 4;
   b0[2] = out_bo->va->addr;
   b0[3] = n * 4;
   b0[4] = k_bo->va->addr;
   b0[5] = 8;
   /* and the kernel's constant data, if it has any */
   const uint64_t constants = agx_metal_kernel_constant_data_va(&kernel);
   memcpy((uint8_t *)table_map + AGX_METAL_CONSTANT_DATA_OFFSET, &constants, 8);

   /* Textures 0 and 1: 64 x N/64, linear; R32Uint holding i*2+1 and
    * R32Float holding i*4+3. The texture heap (32-byte native descriptors):
    * entry 0 null, 1 and 2 the textures. The sampler heap: entry 0 the
    * reserved texel-fetch sampler (hk_init_sampler_heap), 1 nearest and
    * clamped. The argument table's records carry the descriptors and the
    * heap indices (agx_metal.h). */
   const unsigned tw = 64, th = n / 64, tstride = tw * 4;
   const unsigned sampler_size = agx_chip_sampler_heap_element_size(CHIP);
   void *tex_map, *theap_map, *sheap_map;
   struct agx_bo *tex_bo = bo_new(&dev, 2 * tstride * th, 4096, 0,
                                  "metal_run textures", &tex_map);
   struct agx_bo *theap_bo = bo_new(&dev, 3 * HK_TEXTURE_DESCRIPTOR_AGX3_SIZE, 64, 0,
                                    "metal_run texture heap", &theap_map);
   struct agx_bo *sheap_bo = bo_new(&dev, 2 * sampler_size, 64, 0,
                                    "metal_run sampler heap", &sheap_map);
   if (!tex_bo || !theap_bo || !sheap_bo || !sampler_size)
      FAIL("texture allocation failed");
   for (unsigned i = 0; i < n; i++) {
      ((uint32_t *)tex_map)[i] = i * 2 + 1;
      ((float *)tex_map)[tw * th + i] = (float)(i * 4 + 3);
   }
   struct hk_native_texture_descriptor tdesc[3];
   if (!hk_set_null_native_texture(agx_chip_descriptor_generation(CHIP), &tdesc[0]) ||
       !pack_linear_2d(PIPE_FORMAT_R32_UINT, tex_bo->va->addr, tw, th, tstride,
                       &tdesc[1]) ||
       !pack_linear_2d(PIPE_FORMAT_R32_FLOAT, tex_bo->va->addr + tstride * th, tw, th,
                       tstride, &tdesc[2]))
      FAIL("texture descriptor");
   memcpy(theap_map, tdesc, sizeof(tdesc));

   struct hk_native_sampler_descriptor sdesc[2];
   const struct hk_native_sampler_state nearest = {
      .maximum_lod = 1000.0f,
      .maximum_anisotropy = 1,
      .magnify = AGX_FILTER_NEAREST,
      .minify = AGX_FILTER_NEAREST,
      .mip_filter = AGX_MIP_FILTER_NONE,
      .wrap_s = AGX_WRAP_CLAMP_TO_EDGE,
      .wrap_t = AGX_WRAP_CLAMP_TO_EDGE,
      .wrap_r = AGX_WRAP_CLAMP_TO_EDGE,
   };
   if (!hk_pack_native_txf_sampler(CHIP, &sdesc[0]) ||
       !hk_pack_native_sampler(CHIP, &sdesc[1], &nearest))
      FAIL("sampler descriptor");
   memcpy(sheap_map, &sdesc[0], sampler_size);
   memcpy((uint8_t *)sheap_map + sampler_size, &sdesc[1], sampler_size);

   for (unsigned t = 0; t < 2; t++) {
      uint8_t *rec = (uint8_t *)table_map + AGX_METAL_TEXTURES_OFFSET +
                     t * AGX_METAL_TEXTURE_STRIDE;
      memcpy(rec + AGX_METAL_TEXTURE_DESCRIPTOR, &tdesc[1 + t], sizeof(tdesc[0]));
      const uint32_t heap_index = 1 + t;
      memcpy(rec + 64, &heap_index, 4); /* storage */
      memcpy(rec + 68, &heap_index, 4); /* sampled */
   }
   uint8_t *srec = (uint8_t *)table_map + AGX_METAL_SAMPLERS_OFFSET;
   memcpy(srec, &sdesc[1], 8);
   const uint16_t sampler_index = 1;
   memcpy(srec + AGX_METAL_SAMPLER_HEAP_INDEX, &sampler_index, 2);

   /* the launch: the uniforms (the heaps and the table), the state-loader
    * program with the constant program, the CDM launch of N threads in
    * groups of LOCAL, the stream terminator (agx_metal_dispatch.h) */
   const struct agx_metal_launch launch = {
      .table_va = table_bo->va->addr,
      .table = table_map,
      .texture_heap_va = theap_bo->va->addr,
      .sampler_heap_va = sheap_bo->va->addr,
      .grid = { n, 1, 1 },
      .threads_per_threadgroup = { LOCAL, 1, 1 },
      .indirect_va = indirect ? k_bo->va->addr + 16 : 0,
      .uniforms = uni_map,
      .uniforms_va = uni_bo->va->addr,
      .program = program_map,
      .program_va = program_bo->va->addr,
   };
   struct agx_metal_compute_resources resources;
   size_t length = 0;
   if (!agx_metal_launch_append(&dev, &kernel, &launch, cdm_map, 4096, &length,
                                &resources, &err))
      FAIL("launch: %s", err);
   if (!agx_metal_cdm_terminate(&dev, cdm_map, 4096, &length))
      FAIL("CDM stream");

   /* submit: the dispatch's storage, then the compute command */
   const struct agx_metal_cdm_stream stream = {
      .base_va = cdm_bo->va->addr,
      .end_va = cdm_bo->va->addr + length,
      .resources = &resources,
      .nr_resources = 1,
   };
   uint32_t syncobj;
   if (drmSyncobjCreate(dev.fd, 0, &syncobj))
      FAIL("drmSyncobjCreate: %s", strerror(errno));
   const int ret = agx_metal_submit(&dev, queue, &stream, 1, syncobj);
   if (ret)
      FAIL("DRM_IOCTL_ASAHI_SUBMIT: %s", strerror(ret));
   if (drmSyncobjWait(dev.fd, &syncobj, 1, INT64_MAX, DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL,
                      NULL))
      FAIL("drmSyncobjWait: %s", strerror(errno));

   /* results */
   const uint32_t *out = out_map;
   unsigned bad = 0;
   for (unsigned i = 0; check && i < n; i++) {
      const uint32_t want = rev64  ? (i & ~63u) + 63 - (i & 63)
                            : grid ? i + 1000 * (n / LOCAL) + 1000000 * n
                                   : i * mul + add;
      if (out[i] != want && bad++ < 8)
         printf("out[%u] = %#x, expected %#x\n", i, out[i], want);
   }
   printf("out[0..7] =");
   for (unsigned i = 0; i < 8 && i < n; i++)
      printf(" %#x", out[i]);
   printf("\n");
   if (check)
      printf("%s: %u of %u wrong\n", bad ? "FAIL" : "PASS", bad, n);
   return bad ? 1 : 0;
}
