/*
 * Copyright 2026 the m5-metal authors
 * SPDX-License-Identifier: MIT
 *
 * metal_pass: the render API (agx_metal_render.h) on the M5, as a Metal
 * driver uses it. Two passes into one 64x64 RGBA8 target laid out as a
 * Metal texture (GPU tiling, uncompressed), submitted together, then read
 * back with ail_detile:
 *
 *   pass 1  CLEAR to (0, 0, 0, 1), tri_vs_vb + tri_fs_colour: the
 *           lower-left half, vertex colours red, green, blue
 *   pass 2  LOAD, the upper-right half from an indexed draw (indices 2, 1,
 *           3 of four vertices), tri_fs_flat (255, 128, 64)
 *
 * Expected: below the diagonal pass 1's interpolated colours, above it pass
 * 2's flat colour -- pass 2's LOAD kept pass 1's pixels.
 *
 * usage: metal_pass tritest.metallib
 */

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <xf86drm.h>

#include "agx_metal.h"
#include "agx_metal_render.h"
#include "asahi/layout/layout.h"
#include "asahi/lib/agx_bo.h"
#include "asahi/lib/agx_device.h"
#include "compiler/air/nir_air.h"
#include "compiler/glsl_types.h"
#include "drm-uapi/asahi_drm.h"
#include "util/ralloc.h"

#define CHIP AGX_CHIP_G17G
#define W    64
#define H    64

#define FAIL(...)                                                              \
   do {                                                                        \
      fprintf(stderr, "metal_pass: " __VA_ARGS__);                             \
      fputc('\n', stderr);                                                     \
      return 1;                                                                \
   } while (0)

/* a bump allocator over three BOs, one per memory kind */
struct arena {
   struct agx_bo *bo;
   uint8_t *map;
   size_t used, size;
};

struct arenas {
   struct agx_device *dev;
   struct arena kind[3];
};

static uint64_t
arena_alloc(void *ctx, enum agx_metal_mem_kind kind, size_t size, unsigned align, void **cpu)
{
   struct arenas *a = ctx;
   struct arena *ar = &a->kind[kind];
   size_t at = ALIGN_POT(ar->used, MAX2(align, 1));
   if (at + size > ar->size)
      return 0;
   ar->used = at + size;
   *cpu = ar->map + at;
   return ar->bo->va->addr + at;
}

static bool
arena_init(struct agx_device *dev, struct arena *a, size_t size, enum agx_bo_flags flags)
{
   a->bo = agx_bo_create(dev, size, 4096, flags, "metal_pass arena");
   a->map = a->bo ? agx_bo_map(a->bo) : NULL;
   a->size = size;
   a->used = 0;
   return a->map != NULL;
}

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

static bool
compile(void *ctx, const struct air_metallib *lib, const char *name,
        struct agx_metal_shader *sh)
{
   for (unsigned i = 0; i < lib->num_functions; i++) {
      if (strcmp(lib->functions[i].name, name))
         continue;
      const struct agx_metal_compile_options opts = {.samples = 1};
      const char *err;
      if (agx_metal_compile(ctx, lib->functions[i].bitcode, lib->functions[i].bitcode_size,
                            &opts, sh, &err) == AGX_METAL_OK)
         return true;
      fprintf(stderr, "metal_pass: %s: %s\n", name, err);
      return false;
   }
   fprintf(stderr, "metal_pass: no function %s\n", name);
   return false;
}

struct vertex {
   float pos[2];
   uint8_t colour[4];
};

int
main(int argc, char **argv)
{
   if (argc != 2)
      FAIL("usage: metal_pass tritest.metallib");
   glsl_type_singleton_init_or_ref();
   void *ctx = ralloc_context(NULL);
   size_t size;
   const uint8_t *data = map_file(argv[1], &size);
   struct air_metallib lib;
   const char *err;
   if (!data || !air_metallib_parse(ctx, data, size, &lib, &err))
      FAIL("%s: not a metallib", argv[1]);
   struct agx_metal_shader vs, fs_colour, fs_flat;
   /* METAL_PASS_VS: another vertex function (a debugging aid) */
   const char *vs_name = getenv("METAL_PASS_VS") ? getenv("METAL_PASS_VS") : "tri_vs_vb";
   if (!compile(ctx, &lib, vs_name, &vs) || !compile(ctx, &lib, "tri_fs_colour", &fs_colour) ||
       !compile(ctx, &lib, "tri_fs_flat", &fs_flat))
      return 1;

   struct agx_device dev = {0};
   dev.fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   if (dev.fd < 0 || !agx_open_device(ctx, &dev) || dev.chip != CHIP)
      FAIL("no M5 GPU");
   const uint32_t queue = agx_create_command_queue(&dev, DRM_ASAHI_PRIORITY_MEDIUM);
   struct agx_metal_render_context *rctx = agx_metal_render_context_create(&dev, &err);
   if (!rctx)
      FAIL("render context: %s", err);
   struct arenas arenas = {.dev = &dev};
   if (!arena_init(&dev, &arenas.kind[AGX_METAL_MEM_DATA], 1 << 20, 0) ||
       !arena_init(&dev, &arenas.kind[AGX_METAL_MEM_USC], 1 << 16, AGX_BO_LOW_VA) ||
       !arena_init(&dev, &arenas.kind[AGX_METAL_MEM_PROGRAM], 1 << 18,
                   AGX_BO_EXEC | AGX_BO_LOW_VA))
      FAIL("arena allocation failed");
   const struct agx_metal_allocator alloc = {.ctx = &arenas, .alloc = arena_alloc};

   /* the pipelines: tri_vs_vb's descriptor (one buffer, stride 12: float2
    * position, RGBA8 unorm colour), RGBA8 target, no blending */
   struct agx_metal_render_pipeline_desc pd = {
      .vs = &vs,
      .fs = &fs_colour,
      .colour_formats = {PIPE_FORMAT_R8G8B8A8_UNORM},
      .blend = {{.write_mask = 0xf}},
      .samples = 1,
   };
   pd.attributes[0] = (struct agx_metal_vertex_attribute){PIPE_FORMAT_R32G32_FLOAT, 0, 0};
   pd.attributes[1] = (struct agx_metal_vertex_attribute){PIPE_FORMAT_R8G8B8A8_UNORM, 8, 0};
   pd.layouts[0].stride = sizeof(struct vertex);
   struct agx_metal_render_pipeline *p_colour = agx_metal_render_pipeline_create(rctx, &pd, &err);
   if (!p_colour)
      FAIL("pipeline (colour): %s", err);
   pd.fs = &fs_flat;
   struct agx_metal_render_pipeline *p_flat = agx_metal_render_pipeline_create(rctx, &pd, &err);
   if (!p_flat)
      FAIL("pipeline (flat): %s", err);

   /* the target: as a Metal texture is laid out (agx_metal_texture.c, hk's
    * optimally tiled M5 image, uncompressed) */
   struct ail_layout layout = {
      .policy = ail_layout_policy_for_descriptor_generation(agx_chip_descriptor_generation(CHIP)),
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width_px = W, .height_px = H, .depth_px = 1, .levels = 1, .sample_count_sa = 1,
      .renderable = true, .writeable_image = true,
   };
   /* METAL_PASS_LINEAR=1: a linear target instead (a debugging aid) */
   const char *lin = getenv("METAL_PASS_LINEAR");
   if (lin && *lin == '1') {
      layout = (struct ail_layout){
         .tiling = AIL_TILING_LINEAR, .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width_px = W, .height_px = H, .depth_px = 1, .levels = 1, .sample_count_sa = 1,
      };
   }
   ail_make_miptree(&layout);
   struct agx_bo *rt = agx_bo_create(&dev, layout.size_B, 4096, 0, "metal_pass target");
   uint8_t *rt_map = rt ? agx_bo_map(rt) : NULL;
   if (!rt_map)
      FAIL("target allocation failed");
   memset(rt_map, 0x5a, layout.size_B);

   /* the vertices: tri_vs's triangle (0..2) and the top-right corner (3) */
   const struct vertex vertices[4] = {
      {{-1, -1}, {255, 0, 0, 255}},
      {{1, -1}, {0, 255, 0, 255}},
      {{-1, 1}, {0, 0, 255, 255}},
      {{1, 1}, {255, 255, 255, 255}},
   };
   const uint16_t indices[3] = {2, 1, 3};
   void *cpu;
   const uint64_t vb = arena_alloc(&arenas, AGX_METAL_MEM_DATA, sizeof(vertices), 16, &cpu);
   memcpy(cpu, vertices, sizeof(vertices));
   const uint64_t ib = arena_alloc(&arenas, AGX_METAL_MEM_DATA, sizeof(indices), 16, &cpu);
   memcpy(cpu, indices, sizeof(indices));
   /* one argument table per pipeline, for both stages (the test functions
    * bind nothing and have no constant data), with the pipeline's draw
    * words */
   const uint64_t table_colour =
      arena_alloc(&arenas, AGX_METAL_MEM_DATA, AGX_METAL_TABLE_SIZE, 64, &cpu);
   memset(cpu, 0, AGX_METAL_TABLE_SIZE);
   agx_metal_render_pipeline_draw_words(p_colour, cpu, false);
   const uint64_t table_flat =
      arena_alloc(&arenas, AGX_METAL_MEM_DATA, AGX_METAL_TABLE_SIZE, 64, &cpu);
   memset(cpu, 0, AGX_METAL_TABLE_SIZE);
   agx_metal_render_pipeline_draw_words(p_flat, cpu, false);

   struct agx_metal_draw draw = {
      .vs_table = table_colour,
      .fs_table = table_colour,
      .viewport = {0, 0, W, H, 0, 1},
      .primitive = AGX_METAL_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   draw.vertex_buffer[0] = vb;
   draw.vertex_buffer_size[0] = sizeof(vertices);

   struct agx_metal_pass_desc pass_desc = {
      .colour = {{.layout = &layout, .base = rt->va->addr, .format = PIPE_FORMAT_R8G8B8A8_UNORM,
                  .load = AGX_METAL_CLEAR, .store = AGX_METAL_STORE,
                  .clear_colour = {0, 0, 0, 1}}},
      .width = W,
      .height = H,
   };
   struct agx_metal_command cmds[2];
   struct agx_metal_pass *pass = agx_metal_pass_begin(rctx, &alloc, &pass_desc, &err);
   if (!pass)
      FAIL("pass 1: %s", err);
   draw.pipeline = p_colour;
   draw.vertex_start = 0;
   draw.vertex_count = 3;
   if (!agx_metal_pass_draw(pass, &draw, &err) || !agx_metal_pass_end(pass, &cmds[0], &err))
      FAIL("pass 1: %s", err);

   pass_desc.colour[0].load = AGX_METAL_LOAD;
   pass = agx_metal_pass_begin(rctx, &alloc, &pass_desc, &err);
   if (!pass)
      FAIL("pass 2: %s", err);
   draw.pipeline = p_flat;
   draw.vs_table = draw.fs_table = table_flat;
   draw.index_size = 2;
   draw.index_buffer = ib;
   draw.index_buffer_size = sizeof(indices);
   draw.index_count = 3;
   if (!agx_metal_pass_draw(pass, &draw, &err) || !agx_metal_pass_end(pass, &cmds[1], &err))
      FAIL("pass 2: %s", err);

   uint32_t syncobj;
   if (drmSyncobjCreate(dev.fd, 0, &syncobj))
      FAIL("drmSyncobjCreate");
   /* METAL_PASS_ONE=1: submit pass 1 alone (a debugging aid) */
   const char *one = getenv("METAL_PASS_ONE");
   const int ret = agx_metal_submit_commands(&dev, queue, cmds, one && *one == '1' ? 1 : 2,
                                             syncobj);
   if (ret)
      FAIL("submit: %s", strerror(-ret));
   if (drmSyncobjWait(dev.fd, &syncobj, 1, INT64_MAX, DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL))
      FAIL("wait: %s", strerror(errno));

   uint8_t pixels[W * H * 4];
   if (layout.tiling == AIL_TILING_LINEAR) {
      for (unsigned y = 0; y < H; ++y)
         memcpy(&pixels[y * W * 4], rt_map + y * ail_get_linear_stride_B(&layout, 0), W * 4);
   } else {
      ail_detile(rt_map, pixels, &layout, 0, W * 4, 0, 0, W, H);
   }
   unsigned bad = 0, checked = 0;
   for (unsigned y = 0; y < H; ++y) {
      for (unsigned x = 0; x < W; ++x) {
         const int d = (int)y - (int)x;
         if (d >= -1 && d <= 1)
            continue; /* the shared diagonal */
         const uint8_t *px = &pixels[(y * W + x) * 4];
         uint8_t want[4] = {255, 128, 64, 255}; /* pass 2, above the diagonal */
         if (d > 0) { /* pass 1: the barycentrics, as metal_draw checks them */
            const float fx = x + 0.5f, fy = y + 0.5f;
            const float c[3] = {(fy - fx) / 64, fx / 64, 1 - fy / 64};
            for (unsigned k = 0; k < 3; ++k)
               want[k] = (uint8_t)lroundf(c[k] * 255);
         }
         bool ok = true;
         for (unsigned k = 0; k < 4; ++k)
            ok &= abs((int)px[k] - (int)want[k]) <= 1;
         checked++;
         if (!ok && bad++ < 8)
            printf("pixel (%u,%u) = %u %u %u %u, expected %u %u %u %u\n", x, y, px[0], px[1],
                   px[2], px[3], want[0], want[1], want[2], want[3]);
      }
   }
   for (unsigned y = 0; y < H; y += 4) {
      for (unsigned x = 0; x < W; x += 4) {
         const uint8_t *px = &pixels[(y * W + x) * 4];
         putchar(px[0] == 255 && px[1] == 128 ? 'F' : px[3] == 255 ? 'c' : '?');
      }
      putchar('\n');
   }
   printf("%s: %u of %u pixels wrong (pass 1 clear + draw, pass 2 load + indexed draw)\n",
          bad ? "FAIL" : "PASS", bad, checked);
   agx_metal_command_fini(&cmds[0]);
   agx_metal_command_fini(&cmds[1]);
   agx_metal_render_pipeline_destroy(p_colour);
   agx_metal_render_pipeline_destroy(p_flat);
   agx_metal_render_context_destroy(rctx);
   return bad ? 1 : 0;
}
