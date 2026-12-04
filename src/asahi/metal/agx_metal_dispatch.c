/*
 * Copyright 2026 the m5-metal authors
 * SPDX-License-Identifier: MIT
 *
 * agx_metal_dispatch.h: a Metal kernel's launch on the M5 (G17G), as
 * Honeykrisp launches an M5 kernel (hk_cmd_dispatch.c) and submits it
 * (hk_queue.c). Factored out of metal_run, which passes on the GPU with it.
 */

#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <xf86drm.h>

#include "agx_metal.h"
#include "agx_metal_dispatch.h"
#include "agx3_graphics_program.h"
#include "asahi/genxml/agx3_cmdstream.h"
#include "asahi/lib/agx3_compute_program_core.h"
#include "asahi/lib/agx_bo.h"
#include "asahi/lib/agx_device.h"
#include "asahi/lib/agx_ioto_program_core.h"
#include "drm-uapi/asahi_drm.h"
#include "util/macros.h"

#define CHIP AGX_CHIP_G17G

_Static_assert(AGX_METAL_LAUNCH_PROGRAM_SIZE == AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE,
               "the launch's program memory holds the largest program");
_Static_assert(AGX_METAL_LAUNCH_PROGRAM_ALIGN == AGX_IOTO_PROGRAM_ALIGNMENT,
               "the program's alignment");
_Static_assert(AGX_METAL_LAUNCH_CDM_SIZE == AGX3_G17G_NATIVE_COMPUTE_DISPATCH_SIZE,
               "one direct launch and its barrier");
_Static_assert(AGX_METAL_CDM_TERMINATE_SIZE == AGX3_CDM_STREAM_TERMINATE_SIZE,
               "the stream terminator");
_Static_assert(sizeof(struct agx_metal_compute_resources) == 12,
               "three words of drm_asahi_compute_program");

/* where in the launch's uniform block a direct dispatch's threadgroup counts
 * go (my choice: past the uniforms, which end at a kernel's table uniform) */
#define LAUNCH_GRID_COUNTS 48u
/* agx3_m5_native_indirect_dispatch_append: 36 bytes with the local size, and
 * the barrier */
#define LAUNCH_INDIRECT_CDM_SIZE (36u + AGX3_CDM_BARRIER_SIZE)
_Static_assert(LAUNCH_GRID_COUNTS + 12 <= AGX_METAL_LAUNCH_UNIFORMS_SIZE,
               "the counts fit the uniform block");
_Static_assert(LAUNCH_INDIRECT_CDM_SIZE <= AGX_METAL_LAUNCH_CDM_SIZE,
               "an indirect launch is no longer than a direct one");

static void
bo_release(struct agx_device *dev, struct agx_bo **bo)
{
   if (*bo)
      agx_bo_unreference(dev, *bo);
   *bo = NULL;
}

static struct agx_bo *
bo_with(struct agx_device *dev, const void *data, size_t size, enum agx_bo_flags flags,
        const char *label)
{
   struct agx_bo *bo = agx_bo_create(dev, size, 64, flags, label);
   if (!bo)
      return NULL;
   void *map = agx_bo_map(bo);
   if (!map || !bo->va) {
      agx_bo_unreference(dev, bo);
      return NULL;
   }
   memcpy(map, data, size);
   return bo;
}

bool
agx_metal_kernel_upload(struct agx_device *dev, const struct agx_metal_shader *shader,
                        struct agx_metal_kernel *kernel, const char **why)
{
   memset(kernel, 0, sizeof(*kernel));
   if (shader->stage != MESA_SHADER_COMPUTE) {
      *why = "not a kernel";
      return false;
   }
   /* the binary in the USC window, where the state loader's shader address
    * points (metal_run, as hk uploads its shaders) */
   kernel->shader = shader;
   kernel->bo = bo_with(dev, shader->part.binary, shader->part.info.binary_size,
                        AGX_BO_EXEC | AGX_BO_LOW_VA, "Metal kernel");
   if (!kernel->bo) {
      *why = "kernel binary allocation failed";
      return false;
   }
   if (shader->constant_data_size) {
      kernel->constant_bo = bo_with(dev, shader->constant_data,
                                    shader->constant_data_size, 0,
                                    "Metal kernel constant data");
      if (!kernel->constant_bo) {
         bo_release(dev, &kernel->bo);
         *why = "kernel constant data allocation failed";
         return false;
      }
   }
   return true;
}

void
agx_metal_kernel_release(struct agx_device *dev, struct agx_metal_kernel *kernel)
{
   bo_release(dev, &kernel->bo);
   bo_release(dev, &kernel->constant_bo);
   kernel->shader = NULL;
}

uint64_t
agx_metal_kernel_constant_data_va(const struct agx_metal_kernel *kernel)
{
   return kernel->constant_bo ? kernel->constant_bo->va->addr : 0;
}

unsigned
agx_metal_kernel_threadgroup_memory(const struct agx_metal_kernel *kernel)
{
   return kernel->shader->part.info.local_size;
}

uint32_t
agx_metal_kernel_threadgroup_alloc(const struct agx_metal_kernel *kernel)
{
   /* hk_cmd_dispatch.c:1102-1104 */
   const unsigned local = kernel->shader->part.info.local_size;
   return local ? MAX2(256u, ALIGN_POT(local, 64u)) : 0;
}

bool
agx_metal_launch_append(const struct agx_device *dev,
                        const struct agx_metal_kernel *kernel,
                        const struct agx_metal_launch *l, void *cdm, size_t capacity,
                        size_t *length, struct agx_metal_compute_resources *resources,
                        const char **why)
{
   const struct agx_metal_shader *sh = kernel->shader;
   const struct agx_shader_info *info = &sh->part.info;
   const uint64_t base_va = kernel->bo->va->addr;
   const uint64_t shader_va = base_va + info->main_offset;

   if (dev->chip != CHIP) {
      *why = "not an M5 GPU";
      return false;
   }
   if (*length > capacity || capacity - *length < AGX_METAL_LAUNCH_CDM_SIZE) {
      *why = "the CDM stream is full";
      return false;
   }
   if ((l->program_va % AGX_METAL_LAUNCH_PROGRAM_ALIGN) ||
       (l->uniforms_va % AGX_METAL_LAUNCH_UNIFORMS_ALIGN)) {
      *why = "launch memory misaligned";
      return false;
   }
   if (sh->table_uniform + 4 > AGX_METAL_LAUNCH_UNIFORMS_SIZE / 2) {
      *why = "the table's uniform is past the launch's uniform block";
      return false;
   }
   const uint32_t scratch =
      MAX2(info->scratch_size, info->agx3_spectpr_scratch_size);
   if (scratch) {
      *why = "kernels with scratch are not handled yet";
      return false;
   }

   const bool indirect = l->indirect_va != 0;
   uint32_t local[3], threads = 1;
   for (unsigned i = 0; i < 3; i++) {
      local[i] = l->threads_per_threadgroup[i];
      threads *= local[i];
      if (!local[i] || (!indirect && !l->grid[i])) {
         *why = "empty grid or threadgroup";
         return false;
      }
   }
   /* hk_physical_device.c:1364 maxComputeWorkGroupInvocations */
   if (threads > 1024) {
      *why = "more than 1024 threads per threadgroup";
      return false;
   }
   /* agx3_m5_native_indirect_dispatch_append's bounds */
   if (indirect && ((l->indirect_va & 3) || l->indirect_va >= (UINT64_C(1) << 48) ||
                    local[0] > 0x7ff || local[1] > 0x7ff || local[2] > 0x7ff)) {
      *why = "indirect arguments misaligned or out of range, or a threadgroup side over 2047";
      return false;
   }
   if (!l->table || (sh->table_uniform + 4) * 2 > LAUNCH_GRID_COUNTS) {
      *why = "no table mapping, or the uniforms overlap the grid counts";
      return false;
   }

   /* uniforms: the texture heap (halves 0..3), the sampler heap (4..7), the
    * table's address at the kernel's table uniform (metal_run); a direct
    * dispatch's threadgroup counts past them, for the table's grid slot */
   uint16_t *halves = l->uniforms;
   memset(halves, 0, AGX_METAL_LAUNCH_UNIFORMS_SIZE);
   memcpy(&halves[AGX_METAL_TEXTURE_HEAP_UNIFORM], &l->texture_heap_va, 8);
   memcpy(&halves[AGX_METAL_TEXTURE_HEAP_UNIFORM + 4], &l->sampler_heap_va, 8);
   memcpy(&halves[sh->table_uniform], &l->table_va, 8);
   if (!indirect) {
      uint32_t groups[3];
      for (unsigned i = 0; i < 3; i++)
         groups[i] = l->grid_in_threadgroups ? l->grid[i] : DIV_ROUND_UP(l->grid[i], local[i]);
      memcpy((uint8_t *)l->uniforms + LAUNCH_GRID_COUNTS, groups, sizeof(groups));
   }
   const uint64_t grid_va = indirect ? l->indirect_va : l->uniforms_va + LAUNCH_GRID_COUNTS;
   struct agx3_ioto_uniform_range ranges[2] = { {
      .start_halfs = 0,
      .size_halfs = sh->table_uniform + 4,
      .address = l->uniforms_va,
   } };
   unsigned nr_ranges = 1;
   if (info->rodata.size_16) {
      ranges[nr_ranges++] = (struct agx3_ioto_uniform_range){
         .start_halfs = info->rodata.base_uniform,
         .size_halfs = info->rodata.size_16,
         .address = base_va + info->rodata.offset,
      };
   }

   /* the state-loader program, as hk_dispatch_precomp_m5 and
    * hk_g17p_compute_program_desc (hk_cmd_dispatch.c:1092-1107) */
   size_t bound;
   if (!agx3_g17g_graphics_program_bound(CHIP, ranges, nr_ranges, &bound) ||
       bound > AGX_METAL_LAUNCH_PROGRAM_SIZE) {
      *why = "the state-loader program's bound";
      return false;
   }
   const uint32_t tg_bytes = agx_metal_kernel_threadgroup_alloc(kernel);
   struct agx3_g17p_graphics_program_desc desc = {
      .program_va = l->program_va,
      .shader_va = shader_va,
      .uniform_ranges = ranges,
      .uniform_range_count = nr_ranges,
      .shader_binary_size = info->main_size,
      .nr_gprs = MAX2(info->nr_gprs, info->nr_preamble_gprs),
      .scratch_size = scratch,
      .compiler_d_valid = info->agx3_staging_known,
      .compiler_d = MAX2((uint32_t)info->agx3_staging_halfs * 2,
                         (uint32_t)info->agx3_preamble_staging_halfs * 2),
      .threadgroup_memory_size_B = tg_bytes,
   };
   /* the constant program, run by the state loader before the launch
    * (hk_cmd_dispatch.c:1891-1895) */
   if (info->has_preamble) {
      desc.constant_program = (struct agx_ioto_constant_program){
         .code = (const uint8_t *)sh->part.binary + info->preamble_offset,
         .code_size = info->preamble_size,
         .code_va = base_va + info->preamble_offset,
         .force_external = true,
         .absolute_branch = true,
         .request_prelude = info->agx3_preamble_uniform_inputs,
      };
      if (info->agx3_preamble_tps_inputs)
         desc.cprog_inputs = &info->agx3_preamble_inputs;
   }
   struct agx3_g17p_graphics_program program;
   if (!agx3_g17g_compute_program_generate(CHIP, &desc, &program)) {
      *why = "the state-loader program";
      return false;
   }

   struct agx3_g17p_native_compute_program_desc launch_desc = {
      .program_va = l->program_va,
      .shader_va = shader_va,
   };
   if (!agx3_cdm_direct_template_sources_compute(info->uses_resource_info_query,
                                                 false, false,
                                                 &launch_desc.launch_sources)) {
      *why = "launch sources";
      return false;
   }
   /* the constant program's inputs and spills share the launch's
    * thread-invariant spill frame (hk_cmd_dispatch.c:1929-1935) */
   if (info->has_preamble) {
      const unsigned frame =
         ALIGN_POT(MAX2((unsigned)info->agx3_preamble_inputs.storage_bytes,
                        info->preamble_scratch_size), 16);
      launch_desc.launch_sources.ti_spill_bytes =
         MAX2(launch_desc.launch_sources.ti_spill_bytes, frame);
   }
   struct agx3_compute_program launch;
   if (!agx3_m5_native_compute_program_bind(CHIP, &launch_desc, &launch)) {
      *why = "launch bind";
      return false;
   }

   /* the grid as hk_cmd_dispatch.c:1579-1586 */
   struct agx3_compute_direct_grid grid = {
      .source = l->grid_in_threadgroups ? AGX3_CDM_DIRECT_GRID_THREADGROUP_COUNTS
                                        : AGX3_CDM_DIRECT_GRID_GLOBAL_THREADS,
      .size = { l->grid[0], l->grid[1], l->grid[2] },
      .local_size = { local[0], local[1], local[2] },
      .dimensions = l->grid[2] != 1 || local[2] != 1   ? 3
                    : l->grid[1] != 1 || local[1] != 1 ? 2
                                                       : 1,
   };
   /* flags 5: the strong barrier after the launch, hk's for a launch whose
    * writes later work reads (hk_cmd_dispatch.c:1593-1597) */
   struct agx3_compute_dispatch_sink sink = {
      .data = (uint8_t *)cdm + *length,
      .capacity = capacity - *length,
   };
   /* an indirect launch reads the threadgroup counts at the address and
    * carries the local size (hk_dispatch_m5_native, an INDIRECT_GLOBAL grid,
    * hk_cmd_dispatch.c:2007-2011) */
   const bool appended = indirect
      ? agx3_m5_native_indirect_dispatch_append(&launch, l->indirect_va, local, 5, &sink) &&
           sink.length == LAUNCH_INDIRECT_CDM_SIZE
      : agx3_m5_native_compute_dispatch_append(&launch, &grid, 5, &sink) &&
           sink.length == AGX_METAL_LAUNCH_CDM_SIZE;
   if (!appended) {
      *why = "CDM launch";
      return false;
   }

   memcpy(l->program, program.bytes, program.length);
   memcpy((uint8_t *)l->table + AGX_METAL_GRID_OFFSET, &grid_va, 8);
   *length += sink.length;
   /* hk_m5_compute_resources (hk_cmd_dispatch.c:2017-2019) */
   *resources = (struct agx_metal_compute_resources){
      .primary_bytes = scratch,
      .threadgroup_bytes = tg_bytes,
      .threads = threads,
   };
   return true;
}

bool
agx_metal_cdm_terminate(const struct agx_device *dev, void *cdm, size_t capacity,
                        size_t *length)
{
   if (*length > capacity || capacity - *length < AGX_METAL_CDM_TERMINATE_SIZE ||
       !agx3_cdm_stream_terminate_pack(dev->chip, (uint8_t *)cdm + *length))
      return false;
   *length += AGX_METAL_CDM_TERMINATE_SIZE;
   return true;
}

int
agx_metal_submit(struct agx_device *dev, uint32_t queue_id,
                 const struct agx_metal_cdm_stream *streams, unsigned nr_streams,
                 uint32_t out_syncobj)
{
   const bool resources = dev->params.features & DRM_ASAHI_FEATURE_COMPUTE_RESOURCES;
   const size_t header = sizeof(struct drm_asahi_cmd_header);
   size_t size = 0;
   for (unsigned i = 0; i < nr_streams; i++) {
      size += header + sizeof(struct drm_asahi_cmd_compute);
      if (resources)
         size += header + streams[i].nr_resources * sizeof(struct drm_asahi_compute_program);
   }
   uint8_t *payload = malloc(size ? size : 1);
   if (!payload)
      return ENOMEM;

   size_t len = 0;
   for (unsigned i = 0; i < nr_streams; i++) {
      const struct agx_metal_cdm_stream *s = &streams[i];
      if (resources) {
         /* the dispatch profiles of the stream, a set: the kernel folds them
          * with a per-field maximum (hk_cmd_dispatch.c:1630-1640), the list
          * before the compute command (hk_queue.c:1980-2001) */
         uint8_t *records = payload + len + header;
         unsigned n = 0;
         for (unsigned r = 0; r < s->nr_resources; r++) {
            const struct drm_asahi_compute_program p = {
               .primary_bytes = s->resources[r].primary_bytes,
               .threadgroup_bytes = s->resources[r].threadgroup_bytes,
               .threads = s->resources[r].threads,
            };
            bool seen = false;
            for (unsigned k = 0; k < n && !seen; k++)
               seen = !memcmp(records + k * sizeof(p), &p, sizeof(p));
            if (!seen)
               memcpy(records + n++ * sizeof(p), &p, sizeof(p));
         }
         /* the header's size is 16 bits (hk_queue.c:1983) */
         if (n * sizeof(struct drm_asahi_compute_program) > UINT16_MAX) {
            free(payload);
            return E2BIG;
         }
         const struct drm_asahi_cmd_header rh = {
            .cmd_type = DRM_ASAHI_SET_COMPUTE_RESOURCES,
            .size = n * sizeof(struct drm_asahi_compute_program),
            .vdm_barrier = DRM_ASAHI_BARRIER_NONE,
            .cdm_barrier = DRM_ASAHI_BARRIER_NONE,
         };
         memcpy(payload + len, &rh, header);
         len += header + rh.size;
      }
      /* barrier 0: after all earlier work on the queue; i: after the i
       * compute commands before it in this submit (asahi_drm.h:1297-1316),
       * as hk serializes a queue's commands (hk_drm_prior_core.h:25-34) */
      const struct drm_asahi_cmd_header ch = agx_cmd_header(true, 0, i);
      const struct drm_asahi_cmd_compute cmd = {
         .cdm_ctrl_stream_base = s->base_va,
         .cdm_ctrl_stream_end = s->end_va,
      };
      memcpy(payload + len, &ch, header);
      len += header;
      memcpy(payload + len, &cmd, sizeof(cmd));
      len += sizeof(cmd);
   }

   struct drm_asahi_sync sync = {
      .sync_type = DRM_ASAHI_SYNC_SYNCOBJ,
      .handle = out_syncobj,
   };
   struct drm_asahi_submit submit = {
      .queue_id = queue_id,
      .out_sync_count = 1,
      .syncs = (uintptr_t)&sync,
      .cmdbuf = (uintptr_t)payload,
      .cmdbuf_size = len,
   };
   int ret = drmIoctl(dev->fd, DRM_IOCTL_ASAHI_SUBMIT, &submit) ? errno : 0;
   free(payload);
   return ret;
}
