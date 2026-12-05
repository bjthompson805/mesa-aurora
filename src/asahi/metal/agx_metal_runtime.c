/*
 * Copyright 2026 the m5-metal authors
 * SPDX-License-Identifier: MIT
 *
 * agx_metal_runtime.h: the device, memory, syncobjs, metallib parsing and
 * compiles a Metal runtime in another language needs, over Mesa's asahi
 * device code (agx_device.h) and the Metal front end (agx_metal.h).
 */

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <xf86drm.h>

#include "agx_metal.h"
#include "agx_metal_runtime.h"
#include "asahi/lib/agx_bo.h"
#include "asahi/lib/agx_device.h"
#include "compiler/air/nir_air.h"
#include "compiler/glsl_types.h"
#include "drm-uapi/asahi_drm.h"
#include "util/mesa-blake3.h"
#include "util/os_misc.h"
#include "util/ralloc.h"
#include "util/simple_mtx.h"

#define CHIP AGX_CHIP_G17G /* the M5's GPU */

struct agx_device *
agx_metal_device_open(const char *path, const char **why)
{
   void *ctx = ralloc_context(NULL);
   struct agx_device *dev = ctx ? rzalloc(ctx, struct agx_device) : NULL;
   if (!dev) {
      ralloc_free(ctx);
      *why = "out of memory";
      return NULL;
   }
   dev->fd = open(path, O_RDWR | O_CLOEXEC);
   if (dev->fd < 0) {
      static __thread char message[256];
      snprintf(message, sizeof(message), "%s: %s", path, strerror(errno));
      *why = message;
      ralloc_free(ctx);
      return NULL;
   }
   /* agx_open_device leaves the fd open on failure
    * (agx_cleanup_partial_device) */
   if (!agx_open_device(ctx, dev)) {
      close(dev->fd);
      ralloc_free(ctx);
      *why = "agx_open_device failed";
      return NULL;
   }
   if (dev->chip != CHIP) {
      agx_close_device(dev);
      ralloc_free(ctx);
      *why = "not an M5 GPU (G17G)";
      return NULL;
   }
   return dev;
}

void
agx_metal_device_close(struct agx_device *dev)
{
   if (!dev)
      return;
   agx_close_device(dev);
   ralloc_free(ralloc_parent(dev));
}

const char *
agx_metal_device_name(const struct agx_device *dev)
{
   return dev->name;
}

uint32_t
agx_metal_device_chip_id(const struct agx_device *dev)
{
   return dev->params.chip_id;
}

void
agx_metal_device_uuid(const struct agx_device *dev, uint8_t uuid[16])
{
   agx_get_device_uuid(dev, uuid);
}

uint64_t
agx_metal_gpu_heap_size(void)
{
   return os_get_gpu_heap_size(OS_GPU_HEAP_SIZE_HEURISTIC, NULL);
}

uint32_t
agx_metal_queue_create(struct agx_device *dev)
{
   /* metal_run's priority */
   return agx_create_command_queue(dev, DRM_ASAHI_PRIORITY_MEDIUM);
}

void
agx_metal_queue_destroy(struct agx_device *dev, uint32_t queue_id)
{
   agx_destroy_command_queue(dev, queue_id);
}

bool
agx_metal_bo_alloc(struct agx_device *dev, size_t size, unsigned align, unsigned flags,
                   const char *label, struct agx_metal_bo *out)
{
   memset(out, 0, sizeof(*out));
   if (!size)
      size = 1;
   enum agx_bo_flags bo_flags = 0;
   if (flags & AGX_METAL_BO_USC)
      bo_flags |= AGX_BO_EXEC | AGX_BO_LOW_VA;
   if (flags & AGX_METAL_BO_CACHED)
      bo_flags |= AGX_BO_WRITEBACK;
   if (flags & AGX_METAL_BO_SHAREABLE)
      bo_flags |= AGX_BO_SHAREABLE;
   struct agx_bo *bo = agx_bo_create(dev, size, align, bo_flags, label);
   if (!bo)
      return false;
   void *map = agx_bo_map(bo);
   if (!map || !bo->va) {
      agx_bo_unreference(dev, bo);
      return false;
   }
   memset(map, 0, size);
   *out = (struct agx_metal_bo){ .bo = bo, .map = map, .va = bo->va->addr, .size = size };
   return true;
}

void
agx_metal_bo_free(struct agx_device *dev, struct agx_metal_bo *bo)
{
   if (bo->bo)
      agx_bo_unreference(dev, bo->bo);
   memset(bo, 0, sizeof(*bo));
}

int
agx_metal_bo_export(struct agx_device *dev, const struct agx_metal_bo *bo)
{
   return bo->bo ? agx_bo_export(dev, bo->bo) : -1;
}

int
agx_metal_syncobj_create(struct agx_device *dev, uint32_t *handle)
{
   return drmSyncobjCreate(dev->fd, 0, handle) ? (errno ? errno : EINVAL) : 0;
}

int
agx_metal_syncobj_wait(struct agx_device *dev, uint32_t handle, int64_t abs_timeout_ns)
{
   /* libdrm returns -errno */
   int ret = drmSyncobjWait(dev->fd, &handle, 1, abs_timeout_ns,
                            DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);
   return ret < 0 ? -ret : ret;
}

void
agx_metal_syncobj_destroy(struct agx_device *dev, uint32_t handle)
{
   drmSyncobjDestroy(dev->fd, handle);
}

struct agx_metal_library {
   struct air_metallib lib;
};

struct agx_metal_library *
agx_metal_library_parse(const void *data, size_t size, const char **why)
{
   struct agx_metal_library *lib = rzalloc(NULL, struct agx_metal_library);
   if (!lib) {
      *why = "out of memory";
      return NULL;
   }
   if (!air_metallib_parse(lib, data, size, &lib->lib, why)) {
      /* *why may be allocated on lib: keep a copy the caller can read */
      static __thread char message[256];
      snprintf(message, sizeof(message), "%s", *why ? *why : "not a metallib");
      *why = message;
      ralloc_free(lib);
      return NULL;
   }
   return lib;
}

void
agx_metal_library_free(struct agx_metal_library *lib)
{
   ralloc_free(lib);
}

unsigned
agx_metal_library_count(const struct agx_metal_library *lib)
{
   return lib->lib.num_functions;
}

const char *
agx_metal_library_name(const struct agx_metal_library *lib, unsigned i)
{
   return lib->lib.functions[i].name;
}

int
agx_metal_library_type(const struct agx_metal_library *lib, unsigned i)
{
   return lib->lib.functions[i].type;
}

void
agx_metal_library_bitcode(const struct agx_metal_library *lib, unsigned i,
                          const void **bitcode, size_t *size)
{
   *bitcode = lib->lib.functions[i].bitcode;
   *size = lib->lib.functions[i].bitcode_size;
}

char *
agx_metal_function_reflection(const void *bitcode, size_t size)
{
   void *ctx = ralloc_context(NULL);
   const char *text = NULL, *error = NULL;
   char *out = NULL;
   if (ctx && air_module_reflection(ctx, bitcode, size, &text, &error) >= 0 && text)
      out = strdup(text);
   ralloc_free(ctx);
   return out;
}

int
agx_metal_function_stage_in(const void *bitcode, size_t size, unsigned *locations, unsigned max)
{
   void *ctx = ralloc_context(NULL);
   const char **types = ctx && max ? ralloc_array(ctx, const char *, max) : NULL;
   const int n = ctx ? air_module_stage_in(ctx, bitcode, size, locations, types, max) : -1;
   ralloc_free(ctx);
   return n;
}

static enum agx_metal_stage
metal_stage(unsigned stage)
{
   switch (stage) {
   case MESA_SHADER_VERTEX:
      return AGX_METAL_STAGE_VERTEX;
   case MESA_SHADER_FRAGMENT:
      return AGX_METAL_STAGE_FRAGMENT;
   case MESA_SHADER_COMPUTE:
      return AGX_METAL_STAGE_KERNEL;
   default:
      return AGX_METAL_STAGE_OTHER;
   }
}

/* -- the shader cache ------------------------------------------------------ */

/* Compiled shaders on disk, as Metal keeps them on macOS: WoW creates its
 * pipelines at every start and compiling them all takes minutes here. One
 * file per shader in $XDG_CACHE_HOME/indium-agx (or ~/.cache/indium-agx),
 * named by a BLAKE3 of the AIR module, the compile options and the identity
 * of this library's file (its path, size and modification time, so every
 * rebuild of the compiler starts afresh). An entry is the shader struct
 * with its two pointers cleared, then its code and its constant data. A
 * missing or bad entry is compiled and written again; writes go through a
 * temporary file and rename(2). INDIUM_AGX_SHADER_CACHE=0 turns it off. My
 * design: Mesa's disk_cache needs a compression library the Darwin build
 * does not have. */
#define SHADER_CACHE_MAGIC   0x58474149u /* "IAGX" */
#define SHADER_CACHE_VERSION 1u

struct shader_cache_header {
   uint32_t magic, version;
   uint32_t shader_size, binary_size, constant_size, pad;
};

static const char *
shader_cache_dir(void)
{
   static char dir[1024];
   static int state; /* 0 unknown, 1 usable, -1 off */
   static simple_mtx_t lock = SIMPLE_MTX_INITIALIZER;
   simple_mtx_lock(&lock);
   if (state == 0) {
      const char *off = getenv("INDIUM_AGX_SHADER_CACHE");
      const char *xdg = getenv("XDG_CACHE_HOME"), *home = getenv("HOME");
      char base[1024];
      state = -1;
      if (!(off && strcmp(off, "0") == 0) && ((xdg && *xdg) || (home && *home))) {
         if (xdg && *xdg)
            snprintf(base, sizeof(base), "%s", xdg);
         else
            snprintf(base, sizeof(base), "%s/.cache", home);
         snprintf(dir, sizeof(dir), "%s/indium-agx", base);
         mkdir(base, 0755);
         if (mkdir(dir, 0755) == 0 || errno == EEXIST)
            state = 1;
      }
   }
   simple_mtx_unlock(&lock);
   return state == 1 ? dir : NULL;
}

static void
shader_cache_path(char *path, size_t len, const char *dir, const void *bitcode, size_t size,
                  bool no_cprog, unsigned samples)
{
   static char identity[1200];
   static bool have_identity;
   static simple_mtx_t lock = SIMPLE_MTX_INITIALIZER;
   simple_mtx_lock(&lock);
   if (!have_identity) {
      Dl_info info;
      struct stat st;
      if (dladdr((const void *)agx_metal_shader_compile, &info) && info.dli_fname &&
          stat(info.dli_fname, &st) == 0)
         snprintf(identity, sizeof(identity), "%s %lld %lld", info.dli_fname,
                  (long long)st.st_size, (long long)st.st_mtime);
      else
         snprintf(identity, sizeof(identity), "unknown build %s %s", __DATE__, __TIME__);
      have_identity = true;
   }
   simple_mtx_unlock(&lock);

   struct mesa_blake3 ctx;
   blake3_hash hash;
   const uint32_t options[3] = {SHADER_CACHE_VERSION, no_cprog, samples};
   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, identity, strlen(identity));
   _mesa_blake3_update(&ctx, options, sizeof(options));
   _mesa_blake3_update(&ctx, bitcode, size);
   _mesa_blake3_final(&ctx, hash);
   char hex[BLAKE3_HEX_LEN];
   _mesa_blake3_format(hex, hash);
   snprintf(path, len, "%s/%s", dir, hex);
}

static struct agx_metal_shader *
shader_cache_load(const char *path)
{
   FILE *f = fopen(path, "rb");
   if (!f)
      return NULL;
   struct shader_cache_header h;
   struct agx_metal_shader *sh = calloc(1, sizeof(*sh));
   bool ok = sh && fread(&h, sizeof(h), 1, f) == 1 && h.magic == SHADER_CACHE_MAGIC &&
             h.version == SHADER_CACHE_VERSION && h.shader_size == sizeof(*sh) &&
             fread(sh, sizeof(*sh), 1, f) == 1 && h.binary_size == sh->part.info.binary_size &&
             h.constant_size == sh->constant_data_size;
   if (sh) {
      /* whatever the file held there, these are no pointers of ours */
      sh->part.binary = NULL;
      sh->constant_data = NULL;
   }
   if (ok) {
      sh->part.binary = h.binary_size ? malloc(h.binary_size) : NULL;
      sh->constant_data = h.constant_size ? malloc(h.constant_size) : NULL;
      ok = (!h.binary_size || (sh->part.binary &&
                               fread(sh->part.binary, h.binary_size, 1, f) == 1)) &&
           (!h.constant_size || (sh->constant_data &&
                                 fread(sh->constant_data, h.constant_size, 1, f) == 1));
   }
   fclose(f);
   if (!ok) {
      agx_metal_shader_free(sh);
      return NULL;
   }
   return sh;
}

static void
shader_cache_store(const char *path, const struct agx_metal_shader *sh)
{
   char tmp[1100];
   static unsigned counter;
   snprintf(tmp, sizeof(tmp), "%s.%d.%u.tmp", path, (int)getpid(),
            __atomic_fetch_add(&counter, 1, __ATOMIC_RELAXED));
   FILE *f = fopen(tmp, "wb");
   if (!f)
      return;
   struct agx_metal_shader copy = *sh;
   copy.part.binary = NULL;
   copy.constant_data = NULL;
   const struct shader_cache_header h = {
      .magic = SHADER_CACHE_MAGIC,
      .version = SHADER_CACHE_VERSION,
      .shader_size = sizeof(copy),
      .binary_size = sh->part.info.binary_size,
      .constant_size = sh->constant_data_size,
   };
   bool ok = fwrite(&h, sizeof(h), 1, f) == 1 && fwrite(&copy, sizeof(copy), 1, f) == 1 &&
             (!h.binary_size || fwrite(sh->part.binary, h.binary_size, 1, f) == 1) &&
             (!h.constant_size || fwrite(sh->constant_data, h.constant_size, 1, f) == 1);
   ok &= fclose(f) == 0;
   if (!ok || rename(tmp, path) != 0)
      unlink(tmp);
}

static struct agx_metal_shader *
shader_compile_uncached(const void *bitcode, size_t size, bool no_cprog, unsigned samples,
                        enum agx_metal_stage *stage, char **why);

struct agx_metal_shader *
agx_metal_shader_compile(const void *bitcode, size_t size, bool no_cprog, unsigned samples,
                         enum agx_metal_stage *stage, char **why)
{
   const char *dir = shader_cache_dir();
   char path[1100];
   if (dir) {
      shader_cache_path(path, sizeof(path), dir, bitcode, size, no_cprog, samples);
      struct agx_metal_shader *sh = shader_cache_load(path);
      if (sh) {
         *why = NULL;
         *stage = metal_stage(sh->stage);
         return sh;
      }
   }
   struct agx_metal_shader *sh =
      shader_compile_uncached(bitcode, size, no_cprog, samples, stage, why);
   if (sh && dir)
      shader_cache_store(path, sh);
   return sh;
}

static struct agx_metal_shader *
shader_compile_uncached(const void *bitcode, size_t size, bool no_cprog, unsigned samples,
                        enum agx_metal_stage *stage, char **why)
{
   *why = NULL;
   *stage = AGX_METAL_STAGE_OTHER;
   struct agx_metal_shader *sh = calloc(1, sizeof(*sh));
   void *ctx = ralloc_context(NULL);
   if (!sh || !ctx) {
      free(sh);
      ralloc_free(ctx);
      *why = strdup("out of memory");
      return NULL;
   }
   glsl_type_singleton_init_or_ref();
   const struct agx_metal_compile_options opts = { .no_cprog = no_cprog, .samples = samples };
   const char *err = NULL;
   enum agx_metal_status status = agx_metal_compile(ctx, bitcode, size, &opts, sh, &err);
   glsl_type_singleton_decref();
   *stage = metal_stage(sh->stage);
   if (status != AGX_METAL_OK) {
      *why = strdup(err ? err : "compile failed");
      ralloc_free(ctx);
      agx_metal_shader_free(sh);
      return NULL;
   }
   ralloc_free(ctx);
   return sh;
}

void
agx_metal_shader_free(struct agx_metal_shader *shader)
{
   if (!shader)
      return;
   free(shader->part.binary);
   free(shader->constant_data);
   free(shader);
}

unsigned
agx_metal_table_size(void)
{
   return AGX_METAL_TABLE_SIZE;
}

unsigned
agx_metal_table_max_buffers(void)
{
   return AGX_METAL_MAX_BUFFERS;
}

unsigned
agx_metal_table_buffer_offset(unsigned index)
{
   return AGX_METAL_BUFFERS_OFFSET + index * AGX_METAL_BUFFER_STRIDE;
}

unsigned
agx_metal_table_constant_data_offset(void)
{
   return AGX_METAL_CONSTANT_DATA_OFFSET;
}

unsigned
agx_metal_table_max_textures(void)
{
   return AGX_METAL_MAX_TEXTURES;
}

unsigned
agx_metal_table_max_samplers(void)
{
   return AGX_METAL_MAX_SAMPLERS;
}

unsigned
agx_metal_table_texture_offset(unsigned index)
{
   return AGX_METAL_TEXTURES_OFFSET + index * AGX_METAL_TEXTURE_STRIDE;
}

unsigned
agx_metal_table_sampler_offset(unsigned index)
{
   return AGX_METAL_SAMPLERS_OFFSET + index * AGX_METAL_SAMPLER_STRIDE;
}

struct agx_metal_argument_layout *
agx_metal_argument_layout(const void *bitcode, size_t size, unsigned buffer_index, char **why)
{
   *why = NULL;
   void *ctx = ralloc_context(NULL);
   if (!ctx) {
      *why = strdup("out of memory");
      return NULL;
   }
   glsl_type_singleton_init_or_ref();
   const struct air_to_nir_options options = { .interface_only = true };
   struct air_shader_info info;
   const char *err = NULL;
   nir_shader *nir = air_to_nir(ctx, bitcode, size, NULL, &options, &agx_nir_options, &info,
                                &err);
   glsl_type_singleton_decref();
   struct agx_metal_argument_layout *out = NULL;
   const struct air_argbuf_layout *l = NULL;
   for (unsigned i = 0; nir && i < info.num_argbuf_layouts; i++) {
      if (info.argbuf_layouts[i].metal_index == buffer_index)
         l = &info.argbuf_layouts[i];
   }
   if (!nir) {
      *why = strdup(err ? err : "the function's interface could not be read");
   } else if (!l) {
      *why = strdup("no argument buffer at that buffer index");
   } else {
      out = malloc(sizeof(*out) + l->num_members * sizeof(out->members[0]));
      if (!out) {
         *why = strdup("out of memory");
      } else {
         out->encoded_length = l->encoded_length;
         out->alignment = l->alignment;
         out->nr_members = l->num_members;
         for (unsigned k = 0; k < l->num_members; k++) {
            out->members[k] = (struct agx_metal_argument){
               .id = l->members[k].id,
               .offset = l->members[k].offset,
               .size = l->members[k].size,
               .kind = (enum agx_metal_argument_kind)l->members[k].kind,
            };
         }
      }
   }
   ralloc_free(ctx);
   return out;
}

unsigned
agx_metal_icb_command_size(void)
{
   return AIR_ICB_COMMAND_SIZE;
}

_Static_assert((int)AGX_METAL_ARGUMENT_COMMAND_BUFFER == (int)AIR_ARGBUF_MEMBER_COMMAND_BUFFER &&
                  (int)AGX_METAL_ARGUMENT_CONSTANT == (int)AIR_ARGBUF_MEMBER_CONSTANT &&
                  (int)AGX_METAL_ARGUMENT_SAMPLER == (int)AIR_ARGBUF_MEMBER_SAMPLER,
               "the argument kinds are the front end's");
