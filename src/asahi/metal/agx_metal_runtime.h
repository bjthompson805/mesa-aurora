/*
 * Copyright 2026 the m5-metal authors
 * SPDX-License-Identifier: MIT
 *
 * What a Metal runtime written in another language (indium/, C++) needs of
 * Mesa beyond agx_metal_dispatch.h, behind a header that includes no Mesa
 * internals: the device and its queues, buffer objects, syncobjs, a parsed
 * .metallib, a compiled function, the argument table's layout.
 */

#ifndef AGX_METAL_RUNTIME_H
#define AGX_METAL_RUNTIME_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "agx_metal_dispatch.h"

#ifdef __cplusplus
extern "C" {
#endif

/* -- the device ----------------------------------------------------------- */

/* Opens PATH (a DRM render node), agx_open_device, and checks for the M5's
 * GPU (G17G). NULL with *why on failure. */
struct agx_device *agx_metal_device_open(const char *path, const char **why);
void agx_metal_device_close(struct agx_device *dev);

/* agx_open_device's name, e.g. "Apple M5 (G17G B0)" */
const char *agx_metal_device_name(const struct agx_device *dev);
/* the chip id agxdrm reports (hk's deviceID on M5, hk_physical_device.c:1182) */
uint32_t agx_metal_device_chip_id(const struct agx_device *dev);
/* agx_get_device_uuid (hk's deviceUUID, hk_physical_device.c:1815) */
void agx_metal_device_uuid(const struct agx_device *dev, uint8_t uuid[16]);
/* the system memory the GPU heap is sized from: os_get_gpu_heap_size with
 * its heuristic (hk_physical_device.c:2084 takes the percentage from drirc) */
uint64_t agx_metal_gpu_heap_size(void);

uint32_t agx_metal_queue_create(struct agx_device *dev);
void agx_metal_queue_destroy(struct agx_device *dev, uint32_t queue_id);

/* -- memory --------------------------------------------------------------- */

enum agx_metal_bo_flags {
   /* in the USC window, executable: shaders and state-loader programs */
   AGX_METAL_BO_USC = 1 << 0,
   /* CPU mapping write-back (else write-combined): hk's HOST_CACHED memory,
    * coherent with the GPU (hk_physical_device.c:2392-2398,
    * hk_device_memory.c:521-522) */
   AGX_METAL_BO_CACHED = 1 << 1,
   /* exportable as a dma-buf (agx_metal_bo_export): not VM-private */
   AGX_METAL_BO_SHAREABLE = 1 << 2,
};

struct agx_metal_bo {
   struct agx_bo *bo;
   void *map;
   uint64_t va;
   size_t size;
};

/* A zeroed, mapped BO of SIZE bytes (at least 1). */
bool agx_metal_bo_alloc(struct agx_device *dev, size_t size, unsigned align,
                        unsigned flags, const char *label, struct agx_metal_bo *out);
void agx_metal_bo_free(struct agx_device *dev, struct agx_metal_bo *bo);
/* A new dma-buf fd of a BO made with AGX_METAL_BO_SHAREABLE, or -1. */
int agx_metal_bo_export(struct agx_device *dev, const struct agx_metal_bo *bo);

/* -- syncobjs ------------------------------------------------------------- */

/* 0 or an errno */
int agx_metal_syncobj_create(struct agx_device *dev, uint32_t *handle);
/* until signalled or the absolute CLOCK_MONOTONIC time ABS_TIMEOUT_NS:
 * 0, ETIME or another errno */
int agx_metal_syncobj_wait(struct agx_device *dev, uint32_t handle,
                           int64_t abs_timeout_ns);
void agx_metal_syncobj_destroy(struct agx_device *dev, uint32_t handle);

/* -- a .metallib ---------------------------------------------------------- */

/* air_metallib_parse of DATA, which must outlive the library (its functions'
 * bitcode points into it). NULL with *why (static or the library's) on
 * failure. */
struct agx_metal_library;
struct agx_metal_library *agx_metal_library_parse(const void *data, size_t size,
                                                  const char **why);
void agx_metal_library_free(struct agx_metal_library *lib);
unsigned agx_metal_library_count(const struct agx_metal_library *lib);
const char *agx_metal_library_name(const struct agx_metal_library *lib, unsigned i);
/* the container's TYPE tag (air_metallib_type_name: 0 vertex, 1 fragment,
 * 2 kernel, ...) */
int agx_metal_library_type(const struct agx_metal_library *lib, unsigned i);
void agx_metal_library_bitcode(const struct agx_metal_library *lib, unsigned i,
                               const void **bitcode, size_t *size);

/* -- a compiled function -------------------------------------------------- */

enum agx_metal_stage {
   AGX_METAL_STAGE_OTHER,
   AGX_METAL_STAGE_VERTEX,
   AGX_METAL_STAGE_FRAGMENT,
   AGX_METAL_STAGE_KERNEL,
};

/* agx_metal_compile of one function's AIR module (thread-safe). The shader
 * is heap-allocated (agx_metal_shader_free). On failure NULL, *why a
 * malloc'd message (free it) and *stage what the module is, when known.
 * NO_CPROG: a kernel without its native constant program. SAMPLES: the
 * raster sample count a fragment function is compiled for (0 or 1: one). */
struct agx_metal_shader *agx_metal_shader_compile(const void *bitcode, size_t size,
                                                  bool no_cprog, unsigned samples,
                                                  enum agx_metal_stage *stage,
                                                  char **why);
void agx_metal_shader_free(struct agx_metal_shader *shader);

/* A function's arguments as Metal's pipeline reflection lists them, one
 * tab-separated line each (air_module_reflection: B/A buffer, T texture, S
 * sampler, G threadgroup, M a buffer's struct member): malloc'd (free it),
 * NULL when the module cannot be read. */
char *agx_metal_function_reflection(const void *bitcode, size_t size);
/* A function's [[stage_in]] attributes' [[attribute(n)]] into LOCATIONS (at
 * most MAX): how many, -1 when the module cannot be read
 * (air_module_stage_in) */
int agx_metal_function_stage_in(const void *bitcode, size_t size, unsigned *locations, unsigned max);

/* -- the argument table (agx_metal.h) ------------------------------------- */

unsigned agx_metal_table_size(void);
unsigned agx_metal_table_max_buffers(void);
/* where buffer slot INDEX's { u64 address, u32 length, u32 0 } is */
unsigned agx_metal_table_buffer_offset(unsigned index);
/* where the constant data's u64 address is */
unsigned agx_metal_table_constant_data_offset(void);
unsigned agx_metal_table_max_textures(void);
unsigned agx_metal_table_max_samplers(void);
/* where texture slot INDEX's 96-byte record and sampler slot INDEX's 40-byte
 * record are (agx_metal_texture.h fills them) */
unsigned agx_metal_table_texture_offset(unsigned index);
unsigned agx_metal_table_sampler_offset(unsigned index);

/* -- argument buffers and indirect command buffers ------------------------ */

/* compiler/air/nir_air.h's air_argbuf_member_kind */
enum agx_metal_argument_kind {
   AGX_METAL_ARGUMENT_BUFFER,
   AGX_METAL_ARGUMENT_TEXTURE,
   AGX_METAL_ARGUMENT_SAMPLER,
   AGX_METAL_ARGUMENT_CONSTANT,
   AGX_METAL_ARGUMENT_COMMAND_BUFFER,
};

struct agx_metal_argument {
   unsigned id;     /* [[id(n)]] */
   unsigned offset; /* bytes into the set */
   unsigned size;
   enum agx_metal_argument_kind kind;
};

/* What an argument encoder of a function's argument buffer at Metal
 * [[buffer(BUFFER_INDEX)]] writes, from the function's metadata alone
 * (nir_air.h air_argbuf_layout): its encodedLength, alignment (0: not given)
 * and members. malloc'd (free it); NULL with *why (malloc'd) when the
 * function has no argument buffer there or its interface is not read. */
struct agx_metal_argument_layout {
   unsigned encoded_length, alignment;
   unsigned nr_members;
   struct agx_metal_argument members[];
};
struct agx_metal_argument_layout *agx_metal_argument_layout(const void *bitcode, size_t size,
                                                            unsigned buffer_index, char **why);

/* The bytes of one command of an indirect command buffer as a kernel writes
 * it (nir_air.h AIR_ICB_COMMAND_SIZE); a command of zeroes is empty. A
 * command_buffer member of an argument buffer holds the GPU address of the
 * first. */
unsigned agx_metal_icb_command_size(void);

#ifdef __cplusplus
}
#endif

#endif
