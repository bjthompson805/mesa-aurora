/*
 * Copyright 2026 the m5-metal authors
 * SPDX-License-Identifier: MIT
 *
 * indium-agx: textures and sampler states, and the device-wide heaps their
 * descriptors live in.
 *
 * A texture is one BO laid out as Honeykrisp lays out an optimally tiled
 * image on the M5 (agx_metal_texture.c), one entry in the texture heap (its
 * native texture descriptor: sampled, read and queried through it) and the
 * argument table's 96-byte record the encoders copy into a dispatch's table
 * (agx_metal.h). A texture made with ShaderWrite also has a PBE descriptor
 * in its record, which shader writes store through. replaceRegion and
 * getBytes are CPU copies into and out of the tiled memory (ail_tile and
 * ail_detile), as Honeykrisp's host image copies: the memory of every
 * storage mode is mapped and coherent (agx_metal_runtime.h), and Metal's
 * replaceRegion is done when it returns.
 *
 * A sampler state is one entry in the sampler heap (shared by equal states,
 * as Honeykrisp shares them) and the table's 40-byte sampler record.
 */

#include "indium_agx.hpp"

#include <algorithm>
#include <cstring>
#include <set>
#include <stdexcept>

using namespace IndiumAgx;

/* -- the heaps ------------------------------------------------------------ */

bool DescriptorHeap::init(struct agx_device *dev, unsigned elementSize, uint32_t capacity,
                          const char *label) {
   /* zeroed, as hk's ZERO_ON_REUSE table (hk_descriptor_table.c
    * hk_descriptor_table_alloc_single): a never-written entry reads as zero;
    * write-combined like hk's (agx_bo_create without WRITEBACK) */
   if (!agx_metal_bo_alloc(dev, size_t(elementSize) * capacity, 64, 0, label, &_bo)) {
      _bo = {};
      return false;
   }
   _elementSize = elementSize;
   _capacity = capacity;
   return true;
}

void DescriptorHeap::finish(struct agx_device *dev) {
   if (_bo.bo)
      agx_metal_bo_free(dev, &_bo);
   _bo = {};
   _free.clear();
   _next = 0;
}

/* hk_descriptor_table_alloc_locked / add_locked: a freed index first, then
 * the next one never used */
bool DescriptorHeap::add(const void *data, uint32_t *index) {
   std::lock_guard<std::mutex> lock(_mutex);
   if (!_bo.bo)
      return false;
   uint32_t i;
   if (!_free.empty()) {
      i = _free.back();
      _free.pop_back();
   } else if (_next < _capacity) {
      i = _next++;
   } else {
      return false;
   }
   std::memcpy(static_cast<uint8_t *>(_bo.map) + size_t(i) * _elementSize, data, _elementSize);
   *index = i;
   return true;
}

/* hk_descriptor_table_remove: zeroed, then free */
void DescriptorHeap::remove(uint32_t index) {
   std::lock_guard<std::mutex> lock(_mutex);
   if (!_bo.bo || index >= _next)
      return;
   std::memset(static_cast<uint8_t *>(_bo.map) + size_t(index) * _elementSize, 0, _elementSize);
   _free.push_back(index);
}

bool Device::addTexture(const void *descriptor, uint32_t *index) {
   return _textureHeap.add(descriptor, index);
}

void Device::removeTexture(uint32_t index) {
   _textureHeap.remove(index);
}

/* hk_sampler_heap_add_locked (hk_device.c:325-378): an equal sampler's
 * entry, keyed by the packed word (the rest of the element is zero), or a
 * new one */
bool Device::acquireSampler(const void *descriptor, uint32_t *index) {
   const auto *bytes = static_cast<const uint8_t *>(descriptor);
   for (unsigned i = 8; i < agx_metal_sampler_size(); i++) {
      if (bytes[i]) {
         log("a sampler descriptor's byte %u is not zero: its packed word is no key", i);
         return false;
      }
   }
   uint64_t key;
   std::memcpy(&key, descriptor, 8);
   std::lock_guard<std::mutex> lock(_samplersMutex);
   auto found = _samplers.find(key);
   if (found != _samplers.end()) {
      found->second.users++;
      *index = found->second.index;
      return true;
   }
   if (!_samplerHeap.add(descriptor, index))
      return false;
   _samplers.emplace(key, SharedSampler { *index, 1 });
   return true;
}

/* hk_sampler_heap_remove_locked (hk_device.c:461-478) */
void Device::releaseSampler(uint32_t index) {
   std::lock_guard<std::mutex> lock(_samplersMutex);
   for (auto it = _samplers.begin(); it != _samplers.end(); ++it) {
      if (it->second.index != index)
         continue;
      if (--it->second.users == 0) {
         _samplerHeap.remove(index);
         _samplers.erase(it);
      }
      return;
   }
}

/* -- textures ------------------------------------------------------------- */

namespace {
   bool isSrgb(Indium::PixelFormat format) {
      return format == Indium::PixelFormat::RGBA8Unorm_sRGB ||
             format == Indium::PixelFormat::BGRA8Unorm_sRGB ||
             format == Indium::PixelFormat::R8Unorm_sRGB ||
             format == Indium::PixelFormat::RG8Unorm_sRGB;
   }

   /* "not handled" once per pixel format */
   void refuseFormat(Indium::PixelFormat format, const char *why) {
      static std::mutex mutex;
      static std::set<size_t> said;
      std::lock_guard<std::mutex> lock(mutex);
      if (said.insert(static_cast<size_t>(format)).second)
         log("newTexture: pixel format %zu: %s", static_cast<size_t>(format), why);
   }
}

std::shared_ptr<Indium::Texture> Device::newTexture(const Indium::TextureDescriptor &descriptor) {
   return createTexture(descriptor, false);
}

struct agx_metal_image *Device::textureImage(const Indium::TextureDescriptor &descriptor) {
   if (!_textureHeap.valid() || !_samplerHeap.valid()) {
      INDIUM_AGX_NOT_IMPLEMENTED("Device::newTexture without the texture heap");
      return nullptr;
   }
   enum agx_metal_image_type type;
   switch (descriptor.textureType) {
   case Indium::TextureType::e1D: type = AGX_METAL_IMAGE_1D; break;
   case Indium::TextureType::e1DArray: type = AGX_METAL_IMAGE_1D_ARRAY; break;
   case Indium::TextureType::e2D: type = AGX_METAL_IMAGE_2D; break;
   case Indium::TextureType::e2DArray: type = AGX_METAL_IMAGE_2D_ARRAY; break;
   case Indium::TextureType::e2DMultisample: type = AGX_METAL_IMAGE_2D_MULTISAMPLE; break;
   case Indium::TextureType::eCube: type = AGX_METAL_IMAGE_CUBE; break;
   case Indium::TextureType::eCubeArray: type = AGX_METAL_IMAGE_CUBE_ARRAY; break;
   case Indium::TextureType::e3D: type = AGX_METAL_IMAGE_3D; break;
   default:
      INDIUM_AGX_NOT_IMPLEMENTED("Device::newTexture of a 2D multisample array or texture buffer");
      log("newTexture: texture type %d", int(descriptor.textureType));
      return nullptr;
   }
   if ((type == AGX_METAL_IMAGE_2D_MULTISAMPLE) != (descriptor.sampleCount > 1)) {
      log("newTexture: sample count %zu for texture type %d", descriptor.sampleCount,
          int(descriptor.textureType));
      return nullptr;
   }
   const auto storage = storageModeOf(descriptor.resourceOptions);
   if (storage == Indium::StorageMode::Memoryless) {
      INDIUM_AGX_NOT_IMPLEMENTED("Device::newTexture (memoryless)");
      return nullptr;
   }
   const bool writable = (static_cast<size_t>(descriptor.usage) &
                          static_cast<size_t>(Indium::TextureUsage::ShaderWrite)) != 0;
   if (writable && type == AGX_METAL_IMAGE_2D_MULTISAMPLE) {
      /* the M5 stores to a multisample image through buffer addressing
       * (hk_image_view.c:591-610) with shader arithmetic not done here:
       * refused until it is (my choice) */
      INDIUM_AGX_NOT_IMPLEMENTED("Device::newTexture (multisample with ShaderWrite)");
      return nullptr;
   }
   if (writable && isSrgb(descriptor.pixelFormat)) {
      /* no sRGB storage image in hk either (Vulkan has none) */
      refuseFormat(descriptor.pixelFormat, "ShaderWrite of an sRGB format not handled");
      return nullptr;
   }
   /* the rest of each type's rules agx_metal_image_create checks */
   if (descriptor.width > UINT32_MAX || descriptor.height > UINT32_MAX || descriptor.depth > UINT32_MAX ||
       descriptor.arrayLength > UINT32_MAX || descriptor.mipmapLevelCount > UINT32_MAX) {
      log("newTexture: %zux%zux%zu, %zu layers, %zu levels: out of range", descriptor.width,
          descriptor.height, descriptor.depth, descriptor.arrayLength, descriptor.mipmapLevelCount);
      return nullptr;
   }

   struct agx_metal_image_info info = {};
   info.pixel_format = unsigned(descriptor.pixelFormat);
   info.type = type;
   info.width = uint32_t(descriptor.width);
   info.height = uint32_t(descriptor.height);
   info.depth = uint32_t(descriptor.depth);
   info.layers = uint32_t(descriptor.arrayLength);
   info.levels = uint32_t(descriptor.mipmapLevelCount);
   info.samples = uint32_t(descriptor.sampleCount);
   info.swizzle[0] = uint8_t(descriptor.swizzle.red);
   info.swizzle[1] = uint8_t(descriptor.swizzle.green);
   info.swizzle[2] = uint8_t(descriptor.swizzle.blue);
   info.swizzle[3] = uint8_t(descriptor.swizzle.alpha);
   const char *why = nullptr;
   struct agx_metal_image *image = agx_metal_image_create(&info, &why);
   if (!image) {
      if (agx_metal_pixel_format_handled(unsigned(descriptor.pixelFormat)))
         log("newTexture: type %d, %zux%zux%zu, %zu layers, %zu levels: %s",
             int(descriptor.textureType), descriptor.width, descriptor.height, descriptor.depth,
             descriptor.arrayLength, descriptor.mipmapLevelCount, why);
      else
         refuseFormat(descriptor.pixelFormat, why);
      return nullptr;
   }
   unsigned bw, bh;
   agx_metal_image_block(image, &bw, &bh);
   if (writable && (bw > 1 || bh > 1)) {
      /* shader stores write texels, which a block-compressed format has
       * none of (hk gives such formats no storage feature either) */
      agx_metal_image_free(image);
      refuseFormat(descriptor.pixelFormat, "ShaderWrite of a block-compressed format");
      return nullptr;
   }
   return image;
}

std::shared_ptr<Texture> Device::textureIn(const Indium::TextureDescriptor &descriptor,
                                           struct agx_metal_image *image,
                                           std::unique_ptr<GpuMemory> memory) {
   auto texture = std::make_shared<Texture>(shared_from_this(), descriptor, image, std::move(memory));
   if (!texture->init())
      return nullptr;
   return texture;
}

std::shared_ptr<Texture> Device::createTexture(const Indium::TextureDescriptor &descriptor, bool shareable) {
   struct agx_metal_image *image = textureImage(descriptor);
   if (!image)
      return nullptr;

   /* the memory as a buffer's (newBuffer): write-back unless write-combining
    * is asked for, mapped whatever the storage mode. Shareable memory (a
    * layer's images, which another process reads as dma-bufs) is
    * write-combined: no CPU cache between the processes (my choice) */
   const bool writeCombined =
      shareable || (static_cast<size_t>(descriptor.resourceOptions) &
                    static_cast<size_t>(Indium::ResourceOptions::CPUCacheModeWriteCombined)) != 0;
   const uint64_t size = agx_metal_image_size(image);
   const unsigned flags = (writeCombined ? 0 : AGX_METAL_BO_CACHED) | (shareable ? AGX_METAL_BO_SHAREABLE : 0);
   auto memory = std::make_unique<GpuMemory>(shared_from_this(), size_t(size),
                                             agx_metal_image_alignment(), flags,
                                             shareable ? "Metal drawable" : "Metal texture");
   if (!memory->valid()) {
      log("newTexture: allocating %llu bytes failed", static_cast<unsigned long long>(size));
      agx_metal_image_free(image);
      return nullptr;
   }
   return textureIn(descriptor, image, std::move(memory));
}

Texture::Texture(std::shared_ptr<Device> device, const Indium::TextureDescriptor &descriptor,
                 struct agx_metal_image *image, std::shared_ptr<GpuMemory> memory)
   : _device(std::move(device)), _descriptor(descriptor), _image(image), _memory(std::move(memory)),
     _storageMode(storageModeOf(descriptor.resourceOptions)),
     _hazardTrackingMode(hazardTrackingModeOf(descriptor.resourceOptions)) {
   /* a heap's range is counted with the heap */
   if (!_memory->heap())
      _device->allocated(_memory->size());
}

/* a view allocates nothing: its memory is counted with its parent */
Texture::Texture(std::shared_ptr<Texture> parent, const Indium::TextureDescriptor &descriptor,
                 struct agx_metal_image *image, size_t relativeLevel, size_t relativeSlice)
   : _device(parent->_device), _descriptor(descriptor), _image(image), _memory(parent->_memory),
     _parent(parent), _relativeLevel(relativeLevel), _relativeSlice(relativeSlice),
     _storageMode(parent->_storageMode), _hazardTrackingMode(parent->_hazardTrackingMode) {}

std::shared_ptr<Indium::Heap> Texture::heap() { return _memory->heap(); }
size_t Texture::heapOffset() { return _memory->heapOffset(); }
void Texture::makeAliasable() { _memory->makeAliasable(); }
bool Texture::isAliasable() { return _memory->isAliasable(); }

Texture::~Texture() {
   if (_hasHeapIndex)
      _device->removeTexture(_heapIndex);
   if (_hasStorageHeapIndex)
      _device->removeTexture(_storageHeapIndex);
   agx_metal_image_free(_image);
   if (!_memory->heap() && !_parent)
      _device->released(_memory->size());
}

bool Texture::init() {
   uint8_t texture[AGX_METAL_TEXTURE_DESCRIPTOR_BYTES];
   uint8_t pbe[AGX_METAL_PBE_DESCRIPTOR_BYTES];
   uint64_t atomic = 0;
   if (!agx_metal_image_texture(_image, _memory->va(), false, texture)) {
      log("newTexture: the texture descriptor did not pack");
      return false;
   }
   const bool writable = (static_cast<size_t>(_descriptor.usage) &
                          static_cast<size_t>(Indium::TextureUsage::ShaderWrite)) != 0;
   if (writable ? !agx_metal_image_pbe(_image, _memory->va(), pbe, &atomic)
                : !agx_metal_null_pbe(pbe)) {
      log("newTexture: the PBE descriptor did not pack");
      return false;
   }
   if (!_device->addTexture(texture, &_heapIndex)) {
      log("newTexture: the texture heap is full");
      return false;
   }
   _hasHeapIndex = true;
   /* A cube's image loads read their own entry, the faces as a 2D array
    * (hk's storage pack). The record's own descriptor stays the sampled one,
    * which texture instructions' size and level queries read: an image
    * load's robustness clamp and an image size query on a cube read it too
    * (agx_nir_lower_texture.c), and see cubes, not faces -- not handled yet
    * (my choice; Metal shaders sample cubes). */
   _storageHeapIndex = _heapIndex;
   if (agx_metal_image_storage_differs(_image)) {
      uint8_t storage[AGX_METAL_TEXTURE_DESCRIPTOR_BYTES];
      if (!agx_metal_image_texture(_image, _memory->va(), true, storage)) {
         log("newTexture: the storage texture descriptor did not pack");
         return false;
      }
      if (!_device->addTexture(storage, &_storageHeapIndex)) {
         log("newTexture: the texture heap is full");
         return false;
      }
      _hasStorageHeapIndex = true;
   }
   agx_metal_texture_record(_record, texture, pbe, _heapIndex, _storageHeapIndex, atomic);
   return true;
}

std::shared_ptr<Indium::Device> Texture::device() { return _device; }
size_t Texture::allocatedSize() { return _memory->size(); }
Indium::HazardTrackingMode Texture::hazardTrackingMode() const { return _hazardTrackingMode; }
Indium::TextureType Texture::textureType() const { return _descriptor.textureType; }
Indium::PixelFormat Texture::pixelFormat() const { return _descriptor.pixelFormat; }
size_t Texture::width() const { return _descriptor.width; }
size_t Texture::height() const { return _descriptor.height; }
size_t Texture::depth() const { return _descriptor.depth; }
size_t Texture::mipmapLevelCount() const { return _descriptor.mipmapLevelCount; }
size_t Texture::arrayLength() const { return _descriptor.arrayLength; }
size_t Texture::sampleCount() const { return _descriptor.sampleCount; }
bool Texture::framebufferOnly() const { return false; }
Indium::TextureUsage Texture::usage() const { return _descriptor.usage; }
bool Texture::allowGPUOptimizedContents() const { return _descriptor.allowGPUOptimizedContents; }
bool Texture::shareable() const { return false; }
Indium::TextureSwizzleChannels Texture::swizzle() const { return _descriptor.swizzle; }

/* Texture views: the parent's memory described anew (agx_metal_image_view_
 * create), with their own heap entries and record (init). The view's size
 * is the parent's at the view's first level; its array length counts cubes
 * for a cube type. */
namespace {
   bool imageTypeOf(Indium::TextureType type, enum agx_metal_image_type *out) {
      switch (type) {
      case Indium::TextureType::e1D: *out = AGX_METAL_IMAGE_1D; return true;
      case Indium::TextureType::e1DArray: *out = AGX_METAL_IMAGE_1D_ARRAY; return true;
      case Indium::TextureType::e2D: *out = AGX_METAL_IMAGE_2D; return true;
      case Indium::TextureType::e2DArray: *out = AGX_METAL_IMAGE_2D_ARRAY; return true;
      case Indium::TextureType::e2DMultisample: *out = AGX_METAL_IMAGE_2D_MULTISAMPLE; return true;
      case Indium::TextureType::eCube: *out = AGX_METAL_IMAGE_CUBE; return true;
      case Indium::TextureType::eCubeArray: *out = AGX_METAL_IMAGE_CUBE_ARRAY; return true;
      case Indium::TextureType::e3D: *out = AGX_METAL_IMAGE_3D; return true;
      default: return false;
      }
   }
}

std::shared_ptr<Indium::Texture> Texture::makeView(Indium::PixelFormat pixelFormat, Indium::TextureType textureType,
                                                   const Indium::Range<size_t> &levels,
                                                   const Indium::Range<size_t> &slices,
                                                   const Indium::TextureSwizzleChannels *swizzle) {
   struct agx_metal_view_info info = {};
   if (!imageTypeOf(textureType, &info.type) || levels.start > UINT32_MAX || levels.length > UINT32_MAX ||
       slices.start > UINT32_MAX || slices.length > UINT32_MAX) {
      log("newTextureView: type %d, levels %zu+%zu, slices %zu+%zu out of range", int(textureType),
          levels.start, levels.length, slices.start, slices.length);
      return nullptr;
   }
   info.pixel_format = unsigned(pixelFormat);
   info.first_level = uint32_t(levels.start);
   info.levels = uint32_t(levels.length);
   info.first_slice = uint32_t(slices.start);
   info.slices = uint32_t(slices.length);
   if (swizzle) {
      info.has_swizzle = true;
      info.swizzle[0] = uint8_t(swizzle->red);
      info.swizzle[1] = uint8_t(swizzle->green);
      info.swizzle[2] = uint8_t(swizzle->blue);
      info.swizzle[3] = uint8_t(swizzle->alpha);
   }
   const char *why = nullptr;
   struct agx_metal_image *image = agx_metal_image_view_create(_image, &info, &why);
   if (!image) {
      log("newTextureView: format %zu, type %d, levels %zu+%zu, slices %zu+%zu of a type %d "
          "texture: %s", size_t(pixelFormat), int(textureType), levels.start, levels.length,
          slices.start, slices.length, int(_descriptor.textureType), why);
      return nullptr;
   }
   Indium::TextureDescriptor d = _descriptor;
   d.textureType = textureType;
   d.pixelFormat = pixelFormat;
   d.width = std::max<size_t>(_descriptor.width >> levels.start, 1);
   d.height = std::max<size_t>(_descriptor.height >> levels.start, 1);
   d.depth = textureType == Indium::TextureType::e3D ? std::max<size_t>(_descriptor.depth >> levels.start, 1) : 1;
   d.mipmapLevelCount = levels.length;
   d.arrayLength = textureType == Indium::TextureType::eCube || textureType == Indium::TextureType::eCubeArray
                      ? slices.length / 6
                      : textureType == Indium::TextureType::e3D ? 1 : slices.length;
   if (swizzle)
      d.swizzle = *swizzle;
   auto view = std::make_shared<Texture>(shared_from_this(), d, image, levels.start, slices.start);
   if (!view->init())
      return nullptr;
   return view;
}

/* Metal: the same type, every level and slice */
std::shared_ptr<Indium::Texture> Texture::newTextureView(Indium::PixelFormat pixelFormat) {
   return makeView(pixelFormat, _descriptor.textureType, Indium::Range<size_t> {0, _descriptor.mipmapLevelCount},
                   Indium::Range<size_t> {0, agx_metal_image_slices(_image)}, nullptr);
}

std::shared_ptr<Indium::Texture> Texture::newTextureView(Indium::PixelFormat pixelFormat, Indium::TextureType textureType,
                                                         const Indium::Range<size_t> &levels,
                                                         const Indium::Range<size_t> &slices) {
   return makeView(pixelFormat, textureType, levels, slices, nullptr);
}

std::shared_ptr<Indium::Texture> Texture::newTextureView(Indium::PixelFormat pixelFormat, Indium::TextureType textureType,
                                                         const Indium::Range<size_t> &levels,
                                                         const Indium::Range<size_t> &slices,
                                                         const Indium::TextureSwizzleChannels &swizzle) {
   return makeView(pixelFormat, textureType, levels, slices, &swizzle);
}

/* The interface's contract (texture.hpp, and deps/indium texture.cpp
 * uploadRegion/downloadRegion): host access only to a managed or shared
 * texture, a region inside the level, rows at least a region's row apart,
 * for getBytes whole texels a row and whole rows an image; std::runtime_error
 * otherwise. A 3D texture's region reaches into its depth (slice 0); every
 * other type's is one image deep at z 0, and a slice selects the array
 * layer, or for a cube the face (six a cube). */
void Texture::checkCopy(const char *method, const Indium::Region &region, size_t level, size_t slice,
                        size_t bytesPerRow, size_t bytesPerImage, bool reading) const {
   const std::string name(method);
   if (_storageMode != Indium::StorageMode::Managed && _storageMode != Indium::StorageMode::Shared)
      throw std::runtime_error("Invalid usage of " + name + " on non-managed and non-shared texture");
   if (level >= _descriptor.mipmapLevelCount || slice >= agx_metal_image_slices(_image))
      throw std::runtime_error("Invalid level or slice for " + name);
   /* a depth plane and a stencil plane (Depth32Float_Stencil8) are no one
    * region of texels: not copied this way (my choice) */
   uint64_t stencilOffset;
   if (agx_metal_image_stencil_layout(_image, &stencilOffset) && agx_metal_image_has_depth(_image))
      throw std::runtime_error(name + " of a combined depth/stencil texture is not handled");
   /* Metal copies no multisample texture this way (it resolves or blits) */
   if (agx_metal_image_samples(_image) > 1)
      throw std::runtime_error(name + " of a multisample texture");
   const size_t levelWidth = std::max<size_t>(_descriptor.width >> level, 1);
   const size_t levelHeight = std::max<size_t>(_descriptor.height >> level, 1);
   const size_t levelDepth = agx_metal_image_type(_image) == AGX_METAL_IMAGE_3D
                                ? std::max<size_t>(_descriptor.depth >> level, 1) : 1;
   if (region.origin.z > levelDepth || region.size.depth > levelDepth - region.origin.z ||
       region.origin.x > levelWidth || region.size.width > levelWidth - region.origin.x ||
       region.origin.y > levelHeight || region.size.height > levelHeight - region.origin.y)
      throw std::runtime_error("Invalid region for " + name);
   /* a block-compressed format: whole blocks, a region starting on a block
    * and ending on one or at the level's edge; rows are rows of blocks */
   unsigned bw, bh;
   agx_metal_image_block(_image, &bw, &bh);
   if (region.origin.x % bw || region.origin.y % bh ||
       (region.size.width % bw && region.origin.x + region.size.width != levelWidth) ||
       (region.size.height % bh && region.origin.y + region.size.height != levelHeight))
      throw std::runtime_error("Invalid region for " + name + ": not whole blocks of the format");
   const size_t texel = agx_metal_image_texel_size(_image);
   if (bytesPerRow < rowBytes(region.size.width) && rows(region.size.height) > 1)
      throw std::runtime_error("Invalid bytesPerRow for " + name + ": shorter than a row of the region");
   if (reading && bytesPerRow % texel != 0)
      throw std::runtime_error("Invalid bytesPerRow for getBytes: not a whole number of texels");
   if (reading && bytesPerImage != 0 && bytesPerRow != 0 && bytesPerImage % bytesPerRow != 0)
      throw std::runtime_error("Invalid bytesPerImage for getBytes: not a whole number of rows");
   if (region.size.depth > 1 && bytesPerImage < rows(region.size.height) * bytesPerRow)
      throw std::runtime_error("Invalid bytesPerImage for " + name + ": shorter than an image of the region");
}

/* the bytes of a row of WIDTH texels, and the rows of HEIGHT texels: in
 * blocks for a block-compressed format */
size_t Texture::rowBytes(size_t width) const {
   unsigned bw, bh;
   agx_metal_image_block(_image, &bw, &bh);
   return (width + bw - 1) / bw * agx_metal_image_texel_size(_image);
}

size_t Texture::rows(size_t height) const {
   unsigned bw, bh;
   agx_metal_image_block(_image, &bw, &bh);
   return (height + bh - 1) / bh;
}

std::string Texture::traceTexel(size_t x, size_t y) const {
   unsigned bw, bh;
   agx_metal_image_block(_image, &bw, &bh);
   const size_t texel = agx_metal_image_texel_size(_image);
   if (bw != 1 || bh != 1 || texel > 16 || x >= _descriptor.width || y >= _descriptor.height ||
       agx_metal_image_samples(_image) > 1)
      return "-";
   uint8_t bytes[16] = {};
   agx_metal_image_download(_image, _memory->map(), 0, 0, unsigned(x), unsigned(y), 1, 1, bytes,
                            texel);
   std::string out;
   char hex[3];
   for (size_t i = 0; i < texel; i++) {
      snprintf(hex, sizeof(hex), "%02x", bytes[i]);
      out += hex;
   }
   return out;
}

void Texture::replaceRegion(Indium::Region region, size_t mipmapLevel, const void *bytes, size_t bytesPerRow) {
   replaceRegion(region, mipmapLevel, 0, bytes, bytesPerRow, 0);
}

void Texture::replaceRegion(Indium::Region region, size_t mipmapLevel, size_t slice, const void *bytes,
                            size_t bytesPerRow, size_t bytesPerImage) {
   checkCopy("replaceRegion", region, mipmapLevel, slice, bytesPerRow, bytesPerImage, false);
   if (!region.size.width || !region.size.height || !region.size.depth)
      return;
   /* one row: its pitch does not matter */
   const size_t pitch = rows(region.size.height) > 1 ? bytesPerRow : rowBytes(region.size.width);
   /* a 3D texture's depth planes are layers (slice 0, checkCopy) */
   for (size_t z = 0; z < region.size.depth; z++)
      agx_metal_image_upload(_image, _memory->map(), unsigned(mipmapLevel),
                             unsigned(slice + region.origin.z + z), unsigned(region.origin.x),
                             unsigned(region.origin.y), unsigned(region.size.width),
                             unsigned(region.size.height),
                             static_cast<const uint8_t *>(bytes) + z * bytesPerImage, pitch);
}

void Texture::getBytes(Indium::Region region, size_t mipmapLevel, void *bytes, size_t bytesPerRow) {
   getBytes(region, mipmapLevel, 0, bytes, bytesPerRow, 0);
}

void Texture::getBytes(Indium::Region region, size_t mipmapLevel, size_t slice, void *bytes,
                       size_t bytesPerRow, size_t bytesPerImage) {
   checkCopy("getBytes", region, mipmapLevel, slice, bytesPerRow, bytesPerImage, true);
   if (!region.size.width || !region.size.height || !region.size.depth)
      return;
   const size_t pitch = rows(region.size.height) > 1 ? bytesPerRow : rowBytes(region.size.width);
   for (size_t z = 0; z < region.size.depth; z++)
      agx_metal_image_download(_image, _memory->map(), unsigned(mipmapLevel),
                               unsigned(slice + region.origin.z + z), unsigned(region.origin.x),
                               unsigned(region.origin.y), unsigned(region.size.width),
                               unsigned(region.size.height),
                               static_cast<uint8_t *>(bytes) + z * bytesPerImage, pitch);
}

/* -- sampler states ------------------------------------------------------- */

std::shared_ptr<Indium::SamplerState> Device::newSamplerState(const Indium::SamplerDescriptor &descriptor) {
   if (!_samplerHeap.valid()) {
      INDIUM_AGX_NOT_IMPLEMENTED("Device::newSamplerState without the sampler heap");
      return nullptr;
   }
   struct agx_metal_sampler_info info = {};
   info.min_filter = unsigned(descriptor.minFilter);
   info.mag_filter = unsigned(descriptor.magFilter);
   info.mip_filter = unsigned(descriptor.mipFilter);
   info.address[0] = unsigned(descriptor.sAddressMode);
   info.address[1] = unsigned(descriptor.tAddressMode);
   info.address[2] = unsigned(descriptor.rAddressMode);
   info.border_color = unsigned(descriptor.borderColor);
   info.compare_function = unsigned(descriptor.compareFunction);
   info.max_anisotropy = unsigned(std::min<size_t>(descriptor.maxAnisotropy, 16));
   info.lod_min_clamp = descriptor.lodMinClamp;
   info.lod_max_clamp = descriptor.lodMaxClamp;
   info.normalized_coordinates = descriptor.normalizedCoordinates;

   uint8_t packed[AGX_METAL_SAMPLER_MAX_BYTES] = {};
   const char *why = nullptr;
   if (agx_metal_sampler_size() > sizeof(packed) || !agx_metal_sampler(&info, packed, &why)) {
      log("newSamplerState: %s", why ? why : "sampler heap elements too large");
      return nullptr;
   }
   uint32_t index;
   if (!acquireSampler(packed, &index)) {
      log("newSamplerState: the sampler heap is full");
      return nullptr;
   }
   return std::make_shared<SamplerState>(shared_from_this(), descriptor, index, packed);
}

SamplerState::SamplerState(std::shared_ptr<Device> device, const Indium::SamplerDescriptor &descriptor,
                           uint32_t heapIndex, const uint8_t *packed)
   : _device(std::move(device)), _descriptor(descriptor), _heapIndex(heapIndex) {
   agx_metal_sampler_record(_record, packed, uint16_t(heapIndex));
}

SamplerState::~SamplerState() {
   _device->releaseSampler(_heapIndex);
}

std::shared_ptr<Indium::Device> SamplerState::device() { return _device; }
