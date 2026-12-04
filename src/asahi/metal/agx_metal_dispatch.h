/*
 * Copyright 2026 the m5-metal authors
 * SPDX-License-Identifier: MIT
 *
 * Launching a Metal kernel on the M5 (G17G), the device-independent part of
 * what metal_run does, for metal_run and the Indium device (indium/):
 *
 *   agx_metal_kernel_upload   a compiled kernel's binary into a USC-window
 *                             BO, once, and its constant data into another
 *   agx_metal_launch_append   one launch: the Ioto state-loader program (the
 *                             uniforms -- the texture and sampler heaps, the
 *                             argument table -- and the kernel's constant
 *                             program) into the caller's memory, the direct
 *                             CDM launch appended to the caller's stream, and
 *                             the compute-resources record of the dispatch,
 *                             the way Honeykrisp launches an M5 kernel
 *                             (hk_cmd_dispatch.c)
 *   agx_metal_cdm_terminate   the stream terminator
 *   agx_metal_submit          one or more CDM streams in one
 *                             DRM_IOCTL_ASAHI_SUBMIT, a syncobj signalled
 *                             when they are done (hk_queue.c)
 *
 * The caller owns all memory: the argument table it fills (agx_metal.h), the
 * launch's uniforms and program, the stream. Only pointers and fixed-size
 * types cross this header, so C++ can include it.
 */

#ifndef AGX_METAL_DISPATCH_H
#define AGX_METAL_DISPATCH_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct agx_bo;
struct agx_device;
struct agx_metal_shader;

/* A compiled kernel (agx_metal_compile) ready to launch. SHADER stays the
 * caller's and must outlive the kernel. */
struct agx_metal_kernel {
   const struct agx_metal_shader *shader;
   /* the binary (shader->part.binary), in the USC window */
   struct agx_bo *bo;
   /* a copy of shader->constant_data, or NULL when it has none */
   struct agx_bo *constant_bo;
};

/* Fails (with *why) for a shader that is not a kernel. */
bool agx_metal_kernel_upload(struct agx_device *dev,
                             const struct agx_metal_shader *shader,
                             struct agx_metal_kernel *kernel, const char **why);
void agx_metal_kernel_release(struct agx_device *dev,
                              struct agx_metal_kernel *kernel);

/* What the argument table's constant slot (AGX_METAL_CONSTANT_DATA_OFFSET)
 * must hold for this kernel: its constant data's address, or 0. */
uint64_t agx_metal_kernel_constant_data_va(const struct agx_metal_kernel *kernel);

/* The static threadgroup memory of the kernel (agx_shader_info::local_size)
 * and the bytes a launch reserves for it (hk_cmd_dispatch.c:1102-1104). */
unsigned agx_metal_kernel_threadgroup_memory(const struct agx_metal_kernel *kernel);
uint32_t agx_metal_kernel_threadgroup_alloc(const struct agx_metal_kernel *kernel);

/* the caller's memory for one launch */
/* the uniforms the state loader reads: the texture heap (halves 0..3), the
 * sampler heap (4..7), the argument table (agx_metal_shader::table_uniform,
 * 8 for a kernel); metal_run's 64-byte block */
#define AGX_METAL_LAUNCH_UNIFORMS_SIZE  64u
#define AGX_METAL_LAUNCH_UNIFORMS_ALIGN 64u
/* the state-loader program: AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE bytes at
 * AGX_IOTO_PROGRAM_ALIGNMENT, in the USC window (AGX_BO_EXEC | AGX_BO_LOW_VA) */
#define AGX_METAL_LAUNCH_PROGRAM_SIZE  6144u
#define AGX_METAL_LAUNCH_PROGRAM_ALIGN 64u
/* the stream bytes one launch appends: AGX3_G17G_NATIVE_COMPUTE_DISPATCH_SIZE,
 * the 40-byte direct launch and its 4-byte barrier; the most a launch
 * appends (an indirect one is 36 bytes and the barrier) */
#define AGX_METAL_LAUNCH_CDM_SIZE      44u
/* AGX3_CDM_STREAM_TERMINATE_SIZE */
#define AGX_METAL_CDM_TERMINATE_SIZE   4u

struct agx_metal_launch {
   /* the argument table, filled by the caller (agx_metal.h), and its CPU
    * mapping, whose grid slot (AGX_METAL_GRID_OFFSET) the launch writes;
    * the heaps the kernel's textures and samplers index (0 when it has
    * none) */
   uint64_t table_va;
   void *table;
   uint64_t texture_heap_va;
   uint64_t sampler_heap_va;

   /* threads per grid, or threadgroups per grid when grid_in_threadgroups */
   uint32_t grid[3];
   bool grid_in_threadgroups;
   uint32_t threads_per_threadgroup[3];
   /* an indirect dispatch (dispatchThreadgroups:indirectBuffer:): the GPU
    * address, 4-byte aligned, of its MTLDispatchThreadgroupsIndirectArguments
    * (three u32 threadgroup counts), which the GPU reads when the launch
    * runs; grid is then unused. 0: a direct dispatch. */
   uint64_t indirect_va;

   void *uniforms;
   uint64_t uniforms_va;
   void *program;
   uint64_t program_va;
};

/* the drm_asahi_compute_program fields a launch sets */
struct agx_metal_compute_resources {
   uint32_t primary_bytes;     /* per-thread scratch */
   uint32_t threadgroup_bytes;
   uint32_t threads;           /* per threadgroup */
};

/* Writes LAUNCH's uniforms, program and the table's grid slot (a direct
 * dispatch's threadgroup counts go in the uniform block, past the uniforms)
 * and appends its CDM launch, followed by the strong barrier (flags 5) that
 * orders it before what comes next, to CDM + *LENGTH (CAPACITY bytes in
 * all), advancing *LENGTH by at most AGX_METAL_LAUNCH_CDM_SIZE; *RESOURCES
 * gets the dispatch's record. On failure nothing in the stream changes and
 * *why says why.
 */
bool agx_metal_launch_append(const struct agx_device *dev,
                             const struct agx_metal_kernel *kernel,
                             const struct agx_metal_launch *launch, void *cdm,
                             size_t capacity, size_t *length,
                             struct agx_metal_compute_resources *resources,
                             const char **why);

/* Ends the stream at CDM + *LENGTH. */
bool agx_metal_cdm_terminate(const struct agx_device *dev, void *cdm,
                             size_t capacity, size_t *length);

/* A terminated CDM stream and the records of its launches. */
struct agx_metal_cdm_stream {
   uint64_t base_va;
   uint64_t end_va; /* past the terminator */
   const struct agx_metal_compute_resources *resources;
   unsigned nr_resources;
};

/* Submits the streams, in order, as one compute command each, in one
 * DRM_IOCTL_ASAHI_SUBMIT to QUEUE_ID: the first after all earlier work on
 * the queue, each later one after the ones before it. OUT_SYNCOBJ (a DRM
 * syncobj handle) is signalled when all are done. Returns 0 or an errno.
 */
int agx_metal_submit(struct agx_device *dev, uint32_t queue_id,
                     const struct agx_metal_cdm_stream *streams,
                     unsigned nr_streams, uint32_t out_syncobj);

#ifdef __cplusplus
}
#endif

#endif
