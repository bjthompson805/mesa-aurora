/*
 * Copyright 2026 the m5-metal authors
 * SPDX-License-Identifier: MIT
 *
 * indium-agx blit encoders on agx_metal_blit.h: buffer and texture copies,
 * buffer fills and mipmaps as libagx kernel launches in one CDM stream,
 * which the command buffer submits in encoding order like a compute
 * encoder's. Every region and range is checked against its resource first;
 * a copy refused is logged and the encoder's work dropped, never
 * approximated. Textures: 1D, 2D, cubes and arrays of them (slices: layers,
 * a cube's faces), 3D (one slice, its depth a region's z: copied a depth
 * plane at a time); not multisample, not the combined depth/stencil format.
 */

#include "indium_agx.hpp"

#include "../agx_metal_blit.h"
#include "asahi/layout/layout.h"
#include "util/format/u_format.h"
#include "util/u_math.h"

#include <cstring>

using namespace IndiumAgx;

static uint64_t blitAlloc(void *ctx, enum agx_metal_mem_kind kind, size_t size, unsigned align, void **cpu) {
   return static_cast<BlitCommandEncoder *>(ctx)->alloc(kind, size, align, cpu);
}

BlitCommandEncoder::BlitCommandEncoder(std::shared_ptr<Device> device, std::shared_ptr<CommandBuffer> commandBuffer)
   : _device(std::move(device)), _commandBuffer(std::move(commandBuffer)) {
   _allocator.ctx = this;
   _allocator.alloc = blitAlloc;
}

BlitCommandEncoder::~BlitCommandEncoder() {
   if (!_ended && _blit) {
      log("a blit encoder was released without endEncoding: ending it");
      finish();
   }
   agx_metal_blit_abort(_blit);
}

bool BlitCommandEncoder::init() {
   struct agx_metal_render_context *ctx = _device->renderContext();
   _blit = ctx ? agx_metal_blit_begin(ctx, &_allocator) : nullptr;
   if (!_blit)
      log("blitCommandEncoder: no render context, or out of memory");
   return _blit != nullptr;
}

/* blocks of 64 KiB per kind (my choice), as a render pass's */
uint64_t BlitCommandEncoder::alloc(enum agx_metal_mem_kind kind, size_t size, unsigned align, void **cpu) {
   const size_t blockSize = 64 * 1024;
   auto &blocks = _blocks[kind];
   align = std::max(align, 1u);
   size_t &used = _used[kind];
   if (blocks.empty() || ((used + align - 1) & ~size_t(align - 1)) + size > blocks.back()->size()) {
      const unsigned flags = kind == AGX_METAL_MEM_DATA ? 0 : AGX_METAL_BO_USC;
      auto memory = std::make_unique<GpuMemory>(_device, std::max(blockSize, size + align), 4096, flags,
                                                "Metal blit");
      if (!memory->valid())
         return 0;
      blocks.push_back(std::move(memory));
      used = 0;
   }
   GpuMemory &m = *blocks.back();
   const size_t at = (used + align - 1) & ~size_t(align - 1);
   used = at + size;
   *cpu = static_cast<uint8_t *>(m.map()) + at;
   return m.va() + at;
}

void BlitCommandEncoder::check(bool ok, const char *method, const char *why) {
   if (!ok) {
      log("%s: %s; the blit encoder's work is dropped", method, why ? why : "?");
      _failed = true;
   }
}

std::shared_ptr<Texture> BlitCommandEncoder::texture(const std::shared_ptr<Indium::Texture> &t, const char *method) {
   auto texture = std::dynamic_pointer_cast<Texture>(t);
   if (_ended || _failed) {
      log("%s: the encoder has ended or failed", method);
      return nullptr;
   }
   if (!texture) {
      log("%s: not a texture of this device", method);
      return nullptr;
   }
   const struct ail_layout *layout = agx_metal_image_layout(texture->image());
   uint64_t stencilOffset = 0;
   if (agx_metal_image_stencil_layout(texture->image(), &stencilOffset) || layout->sample_count_sa != 1) {
      log("%s: a multisample or depth/stencil texture is not handled yet", method);
      return nullptr;
   }
   _retained.push_back(texture);
   return texture;
}

std::shared_ptr<Buffer> BlitCommandEncoder::buffer(const std::shared_ptr<Indium::Buffer> &b, const char *method) {
   auto buffer = std::dynamic_pointer_cast<Buffer>(b);
   if (_ended || _failed) {
      log("%s: the encoder has ended or failed", method);
      return nullptr;
   }
   if (!buffer) {
      log("%s: not a buffer of this device", method);
      return nullptr;
   }
   _retained.push_back(buffer);
   return buffer;
}

/* the extent of LEVEL of a texture: width, height, and a 3D texture's depth
 * (1 for every other type) */
static Indium::Size levelSize(const Texture &t, size_t level) {
   const struct agx_metal_image *image = t.image();
   const struct ail_layout *l = agx_metal_image_layout(image);
   if (level >= agx_metal_image_levels(image))
      return Indium::Size {0, 0, 0};
   const bool is3d = agx_metal_image_type(image) == AGX_METAL_IMAGE_3D;
   const unsigned at = t.firstLevel() + unsigned(level); /* a view's levels count from its own */
   return Indium::Size {u_minify(l->width_px, at), u_minify(l->height_px, at),
                        is3d ? u_minify(l->depth_px, at) : 1};
}

/* a level of T as a level of its image (a view starts at its first level) */
static unsigned levelOf(const Texture &t, size_t level) {
   return t.firstLevel() + unsigned(level);
}

bool BlitCommandEncoder::inside(const Texture &t, size_t slice, size_t level, Indium::Origin origin,
                                Indium::Size size, const char *method) {
   const unsigned levels = agx_metal_image_levels(t.image());
   const unsigned slices = agx_metal_image_slices(t.image());
   const Indium::Size e = levelSize(t, level);
   if (level >= levels || slice >= slices || origin.x > e.width || size.width > e.width - origin.x ||
       origin.y > e.height || size.height > e.height - origin.y || origin.z > e.depth ||
       size.depth > e.depth - origin.z) {
      log("%s: level %zu, slice %zu, (%zu, %zu, %zu) + %zux%zux%zu is not inside the %zux%zux%zu level "
          "of %u levels and %u slices",
          method, level, slice, origin.x, origin.y, origin.z, size.width, size.height, size.depth, e.width,
          e.height, e.depth, levels, slices);
      _failed = true;
      return false;
   }
   return true;
}

/* the image layer of depth plane Z of a region at ORIGIN in SLICE of T: a 3D
 * texture's planes are its layers (slice 0, ail's mipmapped_z layout), every
 * other type's region is one plane deep at z 0 (inside); a view's slices
 * start at its first layer */
static unsigned layerOf(const Texture &t, size_t slice, Indium::Origin origin, size_t z) {
   return t.firstLayer() + unsigned(slice + origin.z + z);
}

void BlitCommandEncoder::copy(const std::shared_ptr<Indium::Buffer> &source, size_t sourceOffset,
                              const std::shared_ptr<Indium::Buffer> &destination, size_t destinationOffset,
                              size_t size) {
   const char *method = "copyFromBuffer:toBuffer:";
   auto src = buffer(source, method), dst = buffer(destination, method);
   if (!src || !dst)
      return;
   if (sourceOffset > src->length() || size > src->length() - sourceOffset ||
       destinationOffset > dst->length() || size > dst->length() - destinationOffset) {
      check(false, method, "the range is past a buffer");
      return;
   }
   const char *why = nullptr;
   check(agx_metal_blit_copy_buffer(_blit, dst->va() + destinationOffset, src->va() + sourceOffset, size, &why),
         method, why);
}

/* the bytes a linear side of a copy reads or writes: HEIGHT rows of
 * BYTES_PER_ROW, the last only as wide as the copy */
static bool linearFits(size_t offset, size_t bytesPerRow, size_t rows, size_t rowBytes, size_t length) {
   if (!rows || !rowBytes)
      return offset <= length;
   if (bytesPerRow < rowBytes || bytesPerRow > UINT32_MAX)
      return false;
   const uint64_t span = uint64_t(bytesPerRow) * (rows - 1) + rowBytes;
   return offset <= length && span <= length - offset;
}

/* a linear side of DEPTH planes BYTES_PER_IMAGE apart, each as linearFits;
 * the planes may not overlap (Metal's rule for bytesPerImage) */
static bool linearFits3d(size_t offset, size_t bytesPerRow, size_t bytesPerImage, size_t rows,
                         size_t rowBytes, size_t depth, size_t length) {
   if (depth <= 1)
      return linearFits(offset, bytesPerRow, rows, rowBytes, length);
   const uint64_t plane = rows ? uint64_t(bytesPerRow) * (rows - 1) + rowBytes : 0;
   if (bytesPerImage < plane || offset > length || (length - offset) / bytesPerImage < depth - 1)
      return false;
   return linearFits(offset + bytesPerImage * (depth - 1), bytesPerRow, rows, rowBytes, length);
}

void BlitCommandEncoder::copy(const std::shared_ptr<Indium::Buffer> &source, size_t sourceOffset,
                              size_t sourceBytesPerRow, size_t sourceBytesPerImage, Indium::Size sourceSize,
                              const std::shared_ptr<Indium::Texture> &destination, size_t destinationSlice,
                              size_t destinationLevel, Indium::Origin destinationOrigin, Indium::BlitOption options) {
   const char *method = "copyFromBuffer:toTexture:";
   auto src = buffer(source, method);
   auto dst = texture(destination, method);
   if (!src || !dst)
      return;
   if (options != Indium::BlitOption::None) {
      check(false, method, "blit options are not handled yet");
      return;
   }
   if (!inside(*dst, destinationSlice, destinationLevel, destinationOrigin, sourceSize, method))
      return;
   const enum pipe_format format = pipe_format(agx_metal_image_pipe_format(dst->image()));
   const size_t rows = util_format_get_nblocksy(format, unsigned(sourceSize.height));
   const size_t rowBytes = util_format_get_stride(format, unsigned(sourceSize.width));
   if (!linearFits3d(sourceOffset, sourceBytesPerRow, sourceBytesPerImage, rows, rowBytes, sourceSize.depth,
                     src->length())) {
      check(false, method, "the source rows are past the buffer, or bytesPerRow or bytesPerImage is too small");
      return;
   }
   for (size_t z = 0; z < sourceSize.depth && !_failed; z++) {
      const struct agx_metal_blit_surface d = {agx_metal_image_layout(dst->image()), dst->va(),
                                               levelOf(*dst, destinationLevel),
                                               layerOf(*dst, destinationSlice, destinationOrigin, z)};
      const struct agx_metal_blit_surface s = {nullptr, 0, 0, 0,
                                               src->va() + sourceOffset + z * sourceBytesPerImage,
                                               uint32_t(sourceBytesPerRow)};
      const char *why = nullptr;
      check(agx_metal_blit_copy_image(_blit, format, &d, uint32_t(destinationOrigin.x),
                                      uint32_t(destinationOrigin.y), &s, 0, 0, uint32_t(sourceSize.width),
                                      uint32_t(sourceSize.height), &why),
            method, why);
   }
}

void BlitCommandEncoder::copy(const std::shared_ptr<Indium::Texture> &source, size_t sourceSlice, size_t sourceLevel,
                              Indium::Origin sourceOrigin, Indium::Size sourceSize,
                              const std::shared_ptr<Indium::Buffer> &destination, size_t destinationOffset,
                              size_t destinationBytesPerRow, size_t destinationBytesPerImage,
                              Indium::BlitOption options) {
   const char *method = "copyFromTexture:toBuffer:";
   auto src = texture(source, method);
   auto dst = buffer(destination, method);
   if (!src || !dst)
      return;
   if (options != Indium::BlitOption::None) {
      check(false, method, "blit options are not handled yet");
      return;
   }
   if (!inside(*src, sourceSlice, sourceLevel, sourceOrigin, sourceSize, method))
      return;
   const enum pipe_format format = pipe_format(agx_metal_image_pipe_format(src->image()));
   const size_t rows = util_format_get_nblocksy(format, unsigned(sourceSize.height));
   const size_t rowBytes = util_format_get_stride(format, unsigned(sourceSize.width));
   if (!linearFits3d(destinationOffset, destinationBytesPerRow, destinationBytesPerImage, rows, rowBytes,
                     sourceSize.depth, dst->length())) {
      check(false, method,
            "the destination rows are past the buffer, or bytesPerRow or bytesPerImage is too small");
      return;
   }
   for (size_t z = 0; z < sourceSize.depth && !_failed; z++) {
      const struct agx_metal_blit_surface s = {agx_metal_image_layout(src->image()), src->va(),
                                               levelOf(*src, sourceLevel),
                                               layerOf(*src, sourceSlice, sourceOrigin, z)};
      const struct agx_metal_blit_surface d = {nullptr, 0, 0, 0,
                                               dst->va() + destinationOffset + z * destinationBytesPerImage,
                                               uint32_t(destinationBytesPerRow)};
      const char *why = nullptr;
      check(agx_metal_blit_copy_image(_blit, format, &d, 0, 0, &s, uint32_t(sourceOrigin.x),
                                      uint32_t(sourceOrigin.y), uint32_t(sourceSize.width),
                                      uint32_t(sourceSize.height), &why),
            method, why);
   }
}

void BlitCommandEncoder::copy(const std::shared_ptr<Indium::Texture> &source, size_t sourceSlice, size_t sourceLevel,
                              Indium::Origin sourceOrigin, Indium::Size sourceSize,
                              const std::shared_ptr<Indium::Texture> &destination, size_t destinationSlice,
                              size_t destinationLevel, Indium::Origin destinationOrigin) {
   const char *method = "copyFromTexture:toTexture:";
   auto src = texture(source, method), dst = texture(destination, method);
   if (tracing())
      log("trace: blit texture %p (fmt %zu) -> %p (fmt %zu), %zux%zu", (void *)source.get(),
          source ? size_t(source->pixelFormat()) : 0, (void *)destination.get(),
          destination ? size_t(destination->pixelFormat()) : 0, sourceSize.width, sourceSize.height);
   if (!src || !dst)
      return;
   if (!inside(*src, sourceSlice, sourceLevel, sourceOrigin, sourceSize, method) ||
       !inside(*dst, destinationSlice, destinationLevel, destinationOrigin, sourceSize, method))
      return;
   /* the source's format; the destination's element must be the same size
    * (agx_metal_blit_copy_image checks) */
   const enum pipe_format format = pipe_format(agx_metal_image_pipe_format(src->image()));
   for (size_t z = 0; z < sourceSize.depth && !_failed; z++) {
      const struct agx_metal_blit_surface s = {agx_metal_image_layout(src->image()), src->va(),
                                               levelOf(*src, sourceLevel),
                                               layerOf(*src, sourceSlice, sourceOrigin, z)};
      const struct agx_metal_blit_surface d = {agx_metal_image_layout(dst->image()), dst->va(),
                                               levelOf(*dst, destinationLevel),
                                               layerOf(*dst, destinationSlice, destinationOrigin, z)};
      const char *why = nullptr;
      check(agx_metal_blit_copy_image(_blit, format, &d, uint32_t(destinationOrigin.x),
                                      uint32_t(destinationOrigin.y), &s, uint32_t(sourceOrigin.x),
                                      uint32_t(sourceOrigin.y), uint32_t(sourceSize.width),
                                      uint32_t(sourceSize.height), &why),
            method, why);
   }
}

void BlitCommandEncoder::copy(const std::shared_ptr<Indium::Texture> &source, size_t sourceSlice, size_t sourceLevel,
                              const std::shared_ptr<Indium::Texture> &destination, size_t destinationSlice,
                              size_t destinationLevel, size_t sliceCount, size_t levelCount) {
   auto src = std::dynamic_pointer_cast<Texture>(source);
   if (!src) {
      texture(source, "copyFromTexture:sourceSlice:...sliceCount:levelCount:"); /* logs */
      return;
   }
   for (size_t level = 0; level < levelCount && !_failed; level++) {
      const size_t sl = sourceLevel + level;
      const Indium::Size size = levelSize(*src, sl);
      for (size_t slice = 0; slice < sliceCount && !_failed; slice++)
         copy(source, sourceSlice + slice, sl, Indium::Origin {0, 0, 0}, size, destination,
              destinationSlice + slice, destinationLevel + level, Indium::Origin {0, 0, 0});
   }
}

/* all of the source's slices and levels; the textures must have the same
 * size and counts (Metal's rule; checked by the copies) */
void BlitCommandEncoder::copy(const std::shared_ptr<Indium::Texture> &source,
                              const std::shared_ptr<Indium::Texture> &destination) {
   auto src = std::dynamic_pointer_cast<Texture>(source);
   if (!src) {
      texture(source, "copyFromTexture:toTexture:"); /* logs */
      return;
   }
   copy(source, 0, 0, destination, 0, 0, agx_metal_image_slices(src->image()),
        agx_metal_image_levels(src->image()));
}

void BlitCommandEncoder::fillBuffer(const std::shared_ptr<Indium::Buffer> &b, Indium::Range<size_t> range,
                                    uint8_t value) {
   const char *method = "fillBuffer:range:value:";
   auto dst = buffer(b, method);
   if (!dst)
      return;
   if (range.start > dst->length() || range.length > dst->length() - range.start) {
      check(false, method, "the range is past the buffer");
      return;
   }
   const char *why = nullptr;
   check(agx_metal_blit_fill_buffer(_blit, dst->va() + range.start, range.length, value, &why), method, why);
}

void BlitCommandEncoder::generateMipmapsForTexture(const std::shared_ptr<Indium::Texture> &t) {
   const char *method = "generateMipmapsForTexture:";
   auto tex = texture(t, method);
   if (!tex)
      return;
   if (agx_metal_image_type(tex->image()) == AGX_METAL_IMAGE_3D) {
      /* agx_metal_blit_mipmaps filters each layer in 2D; a 3D chain also
       * halves the depth */
      check(false, method, "mipmaps of a 3D texture are not handled yet");
      return;
   }
   if (tex->parentTexture()) {
      /* agx_metal_blit_mipmaps fills the whole image's chain, every layer */
      check(false, method, "mipmaps of a texture view are not handled yet");
      return;
   }
   const char *why = nullptr;
   check(agx_metal_blit_mipmaps(_blit, agx_metal_image_layout(tex->image()), tex->va(), &why), method, why);
}

/* all memory is the system's and coherent: nothing to synchronize */
void BlitCommandEncoder::synchronize(const std::shared_ptr<Indium::Buffer> &) {}
void BlitCommandEncoder::synchronize(const std::shared_ptr<Indium::Texture> &) {}

void BlitCommandEncoder::sampleCounters(const std::shared_ptr<Indium::CounterSampleBuffer> &, size_t, bool) {
   /* "does nothing for a buffer that is not from this device": this device
    * makes none (Device::newCounterSampleBuffer) */
}

void BlitCommandEncoder::updateFence(const std::shared_ptr<Indium::Fence> &) {
   INDIUM_AGX_NOT_IMPLEMENTED("BlitCommandEncoder::updateFence");
}

void BlitCommandEncoder::waitForFence(const std::shared_ptr<Indium::Fence> &) {
   INDIUM_AGX_NOT_IMPLEMENTED("BlitCommandEncoder::waitForFence");
}

void BlitCommandEncoder::endEncoding() {
   if (_ended) {
      log("endEncoding: the encoder has ended already");
      return;
   }
   finish();
}

void BlitCommandEncoder::finish() {
   if (_ended)
      return;
   _ended = true;
   struct agx_metal_blit *blit = _blit;
   _blit = nullptr;
   if (_failed) {
      agx_metal_blit_abort(blit);
      _commandBuffer->encoderEnded(this, nullptr);
      return;
   }
   auto stream = std::make_unique<EncodedStream>();
   struct agx_metal_compute_resources *resources = nullptr;
   unsigned nr = 0;
   const char *why = nullptr;
   if (!agx_metal_blit_end(blit, &stream->base_va, &stream->end_va, &resources, &nr, &why)) {
      log("endEncoding: %s; the blit encoder's work is dropped", why ? why : "?");
      _commandBuffer->encoderEnded(this, nullptr);
      return;
   }
   if (!stream->base_va) {
      /* nothing recorded */
      _commandBuffer->encoderEnded(this, nullptr);
      return;
   }
   stream->resources.assign(resources, resources + nr);
   free(resources);
   for (auto &blocks : _blocks) {
      for (auto &b : blocks)
         stream->memory.push_back(std::move(b));
      blocks.clear();
   }
   stream->retained = std::move(_retained);
   _commandBuffer->encoderEnded(this, std::move(stream));
}
