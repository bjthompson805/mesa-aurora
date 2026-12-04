/*
 * Copyright 2026 the m5-metal authors
 * SPDX-License-Identifier: MIT
 *
 * metal_run: one Metal kernel on the M5's GPU, the first end-to-end check of
 * the Metal path on agxdrm. It compiles FUNCTION of a .metallib with
 * agx_metal_compile, binds three buffers in the argument table (index 0: N
 * uints 0..N-1, index 1: N uints for the result, index 2: the uints
 * {5, 11}) and launches N threads in threadgroups of 64 the way Honeykrisp
 * launches an M5 kernel (hk_cmd_dispatch.c): the uniforms through the
 * state-loader program's uniform ranges, the kernel's constant program if
 * it has one, one direct CDM launch, the stream terminator, one compute
 * command to agxdrm. It prints the first results and checks them if CHECK
 * is given:
 *
 *   MUL,ADD   out[i] = i * MUL + ADD
 *   rev64     each group of 64 reversed: out[i] = (i & ~63) + 63 - (i & 63)
 *
 * METAL_RUN_NO_CPROG=1 compiles the kernel without a constant program.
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
#include "agx3_graphics_program.h"
#include "asahi/genxml/agx3_cmdstream.h"
#include "asahi/lib/agx3_compute_program_core.h"
#include "asahi/lib/agx_bo.h"
#include "asahi/lib/agx_device.h"
#include "asahi/lib/agx_helpers.h"
#include "asahi/lib/agx_ioto_program_core.h"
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
      FAIL("usage: metal_run FILE.metallib FUNCTION N [MUL,ADD | rev64]");
   const unsigned n = strtoul(argv[3], NULL, 0);
   const bool check = argc == 5;
   const bool rev64 = check && !strcmp(argv[4], "rev64");
   uint32_t mul = 0, add = 0;
   if (check && !rev64 && sscanf(argv[4], "%u,%u", &mul, &add) != 2)
      FAIL("CHECK is MUL,ADD or rev64");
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

   /* memory: the shader and its state-loader program in the USC window, the
    * rest anywhere */
   void *shader_map, *program_map, *cdm_map, *table_map, *uni_map, *in_map, *out_map;
   struct agx_bo *shader_bo = bo_new(&dev, info->binary_size, 64,
                                     AGX_BO_EXEC | AGX_BO_LOW_VA, "metal_run shader",
                                     &shader_map);
   struct agx_bo *program_bo = bo_new(&dev, AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE,
                                      AGX_IOTO_PROGRAM_ALIGNMENT,
                                      AGX_BO_EXEC | AGX_BO_LOW_VA,
                                      "metal_run program", &program_map);
   struct agx_bo *cdm_bo = bo_new(&dev, 4096, 4096, 0, "metal_run CDM", &cdm_map);
   struct agx_bo *table_bo = bo_new(&dev, AGX_METAL_TABLE_SIZE, 64, 0,
                                    "metal_run argument table", &table_map);
   struct agx_bo *uni_bo = bo_new(&dev, 64, 64, 0, "metal_run uniforms", &uni_map);
   struct agx_bo *in_bo = bo_new(&dev, n * 4, 64, 0, "metal_run in", &in_map);
   struct agx_bo *out_bo = bo_new(&dev, n * 4, 64, 0, "metal_run out", &out_map);
   void *k_map;
   struct agx_bo *k_bo = bo_new(&dev, 64, 64, 0, "metal_run constants", &k_map);
   if (!shader_bo || !program_bo || !cdm_bo || !table_bo || !uni_bo || !in_bo ||
       !out_bo || !k_bo)
      FAIL("buffer allocation failed");
   ((uint32_t *)k_map)[0] = 5;
   ((uint32_t *)k_map)[1] = 11;
   memcpy(shader_map, sh.part.binary, info->binary_size);
   const uint64_t shader_va = shader_bo->va->addr + info->main_offset;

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

   /* uniforms: the texture heap (halves 0..3), the sampler heap (4..7), the
    * table's address at the kernel's table uniform */
   uint16_t *halves = uni_map;
   memcpy(&halves[AGX_METAL_TEXTURE_HEAP_UNIFORM], &theap_bo->va->addr, 8);
   memcpy(&halves[AGX_METAL_TEXTURE_HEAP_UNIFORM + 4], &sheap_bo->va->addr, 8);
   memcpy(&halves[sh.table_uniform], &table_bo->va->addr, 8);
   struct agx3_ioto_uniform_range ranges[2] = { {
      .start_halfs = 0,
      .size_halfs = sh.table_uniform + 4,
      .address = uni_bo->va->addr,
   } };
   unsigned nr_ranges = 1;
   if (info->rodata.size_16) {
      ranges[nr_ranges++] = (struct agx3_ioto_uniform_range){
         .start_halfs = info->rodata.base_uniform,
         .size_halfs = info->rodata.size_16,
         .address = shader_bo->va->addr + info->rodata.offset,
      };
   }

   /* the state-loader program and the launch, as hk_dispatch_precomp_m5 */
   size_t capacity;
   if (!agx3_g17g_graphics_program_bound(CHIP, ranges, nr_ranges, &capacity) ||
       capacity > AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE)
      FAIL("program bound");
   const uint32_t tg_bytes =
      info->local_size ? MAX2(256u, ALIGN_POT(info->local_size, 64u)) : 0;
   struct agx3_g17p_graphics_program_desc desc = {
      .program_va = program_bo->va->addr,
      .shader_va = shader_va,
      .uniform_ranges = ranges,
      .uniform_range_count = nr_ranges,
      .shader_binary_size = info->main_size,
      .nr_gprs = MAX2(info->nr_gprs, info->nr_preamble_gprs),
      .scratch_size = MAX2(info->scratch_size, info->agx3_spectpr_scratch_size),
      .compiler_d_valid = info->agx3_staging_known,
      .compiler_d = MAX2((uint32_t)info->agx3_staging_halfs * 2,
                         (uint32_t)info->agx3_preamble_staging_halfs * 2),
      .threadgroup_memory_size_B = tg_bytes,
   };
   if (desc.scratch_size)
      FAIL("kernels with scratch are not handled yet");
   /* the constant program, run by the state loader before the launch, as
    * hk_cmd_dispatch.c's M5 path */
   if (info->has_preamble) {
      desc.constant_program = (struct agx_ioto_constant_program){
         .code = (const uint8_t *)sh.part.binary + info->preamble_offset,
         .code_size = info->preamble_size,
         .code_va = shader_bo->va->addr + info->preamble_offset,
         .force_external = true,
         .absolute_branch = true,
         .request_prelude = info->agx3_preamble_uniform_inputs,
      };
      if (info->agx3_preamble_tps_inputs)
         desc.cprog_inputs = &info->agx3_preamble_inputs;
   }
   struct agx3_g17p_graphics_program program;
   if (!agx3_g17g_compute_program_generate(CHIP, &desc, &program))
      FAIL("program generate");
   memcpy(program_map, program.bytes, program.length);

   struct agx3_g17p_native_compute_program_desc launch_desc = {
      .program_va = program_bo->va->addr,
      .shader_va = shader_va,
   };
   struct agx3_compute_program launch;
   if (!agx3_cdm_direct_template_sources_compute(info->uses_resource_info_query,
                                                 false, false,
                                                 &launch_desc.launch_sources))
      FAIL("launch sources");
   /* the constant program's inputs and spills share the launch's
    * thread-invariant spill frame (hk_cmd_dispatch.c) */
   if (info->has_preamble) {
      const unsigned frame = ALIGN_POT(MAX2((unsigned)info->agx3_preamble_inputs.storage_bytes,
                                            info->preamble_scratch_size), 16);
      launch_desc.launch_sources.ti_spill_bytes =
         MAX2(launch_desc.launch_sources.ti_spill_bytes, frame);
   }
   if (!agx3_m5_native_compute_program_bind(CHIP, &launch_desc, &launch))
      FAIL("launch bind");
   struct agx3_compute_dispatch_sink sink = { .data = cdm_map, .capacity = 4096 };
   const struct agx3_compute_direct_grid grid = {
      .source = AGX3_CDM_DIRECT_GRID_GLOBAL_THREADS,
      .size = { n, 1, 1 },
      .local_size = { LOCAL, 1, 1 },
      .dimensions = 1,
   };
   /* flags 5: the strong launch tail, with memory scope */
   if (!agx3_m5_native_compute_dispatch_append(&launch, &grid, 5, &sink) ||
       sink.length + AGX3_CDM_STREAM_TERMINATE_SIZE > 4096 ||
       !agx3_cdm_stream_terminate_pack(CHIP, (uint8_t *)cdm_map + sink.length))
      FAIL("CDM stream");
   const uint64_t cdm_end = cdm_bo->va->addr + sink.length + AGX3_CDM_STREAM_TERMINATE_SIZE;

   /* submit: the dispatch's storage (where the kernel asks for it), then the
    * compute command (hk_queue.c) */
   uint8_t payload[256];
   size_t len = 0;
   if (dev.params.features & DRM_ASAHI_FEATURE_COMPUTE_RESOURCES) {
      const struct drm_asahi_cmd_header rh = {
         .cmd_type = DRM_ASAHI_SET_COMPUTE_RESOURCES,
         .size = sizeof(struct drm_asahi_compute_program),
         .vdm_barrier = DRM_ASAHI_BARRIER_NONE,
         .cdm_barrier = DRM_ASAHI_BARRIER_NONE,
      };
      const struct drm_asahi_compute_program res = {
         .primary_bytes = desc.scratch_size,
         .threadgroup_bytes = tg_bytes,
         .threads = LOCAL,
      };
      memcpy(payload + len, &rh, sizeof(rh));
      len += sizeof(rh);
      memcpy(payload + len, &res, sizeof(res));
      len += sizeof(res);
   }
   const struct drm_asahi_cmd_header ch = agx_cmd_header(true, 0, 0);
   const struct drm_asahi_cmd_compute cmd = {
      .cdm_ctrl_stream_base = cdm_bo->va->addr,
      .cdm_ctrl_stream_end = cdm_end,
   };
   memcpy(payload + len, &ch, sizeof(ch));
   len += sizeof(ch);
   memcpy(payload + len, &cmd, sizeof(cmd));
   len += sizeof(cmd);

   uint32_t syncobj;
   if (drmSyncobjCreate(dev.fd, 0, &syncobj))
      FAIL("drmSyncobjCreate: %s", strerror(errno));
   struct drm_asahi_sync sync = { .sync_type = DRM_ASAHI_SYNC_SYNCOBJ, .handle = syncobj };
   struct drm_asahi_submit submit = {
      .queue_id = queue,
      .out_sync_count = 1,
      .syncs = (uintptr_t)&sync,
      .cmdbuf = (uintptr_t)payload,
      .cmdbuf_size = len,
   };
   if (drmIoctl(dev.fd, DRM_IOCTL_ASAHI_SUBMIT, &submit))
      FAIL("DRM_IOCTL_ASAHI_SUBMIT: %s", strerror(errno));
   if (drmSyncobjWait(dev.fd, &syncobj, 1, INT64_MAX, DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL,
                      NULL))
      FAIL("drmSyncobjWait: %s", strerror(errno));

   /* results */
   const uint32_t *out = out_map;
   unsigned bad = 0;
   for (unsigned i = 0; check && i < n; i++) {
      const uint32_t want = rev64 ? (i & ~63u) + 63 - (i & 63) : i * mul + add;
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
