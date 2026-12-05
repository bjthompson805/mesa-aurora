/*
 * Copyright 2026 the m5-metal authors
 * SPDX-License-Identifier: MIT
 *
 * indium-agx: the device, its memory, buffers, libraries, functions and
 * compute pipelines.
 */

#include "indium_agx.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sys/stat.h>
#include <unistd.h>

using namespace IndiumAgx;

/* -- memory --------------------------------------------------------------- */

GpuMemory::GpuMemory(std::shared_ptr<Device> device, size_t size, unsigned align, unsigned flags,
                     const char *label)
   : _device(std::move(device)) {
   if (!agx_metal_bo_alloc(_device->agx(), size, align, flags, label, &_bo))
      _bo = {};
}

GpuMemory::GpuMemory(std::shared_ptr<Heap> heap, size_t offset, size_t size)
   : _bo(), _heap(std::move(heap)), _offset(offset) {
   const GpuMemory &memory = _heap->memory();
   _bo.bo = memory._bo.bo;
   _bo.map = static_cast<uint8_t *>(memory.map()) + offset;
   _bo.va = memory.va() + offset;
   _bo.size = size;
   _aliasable = _heap->type() == Indium::HeapType::Placement;
}

GpuMemory::~GpuMemory() {
   if (_heap) {
      if (!_aliasable)
         _heap->release(_offset);
   } else if (_bo.bo) {
      agx_metal_bo_free(_device->agx(), &_bo);
   }
}

int GpuMemory::exportFd() const {
   if (_heap)
      return -1; /* a range of a heap: not exportable alone */
   return agx_metal_bo_export(_device->agx(), &_bo);
}

/* A placement heap's resources always alias; an automatic heap's from
 * makeAliasable on, when the heap takes the range back. Anything else
 * ignores it (resource.hpp). */
bool GpuMemory::isAliasable() const { return _aliasable; }

void GpuMemory::makeAliasable() {
   if (_heap && !_aliasable) {
      _aliasable = true;
      _heap->release(_offset);
   }
}

/* -- the device ----------------------------------------------------------- */

Device::Device(struct agx_device *dev) : _dev(dev) {
   _name = agx_metal_device_name(dev);
   agx_metal_device_uuid(dev, _uuid.data());
   _heapSize = agx_metal_gpu_heap_size();

   /* The device-wide texture and sampler heaps every texture and sampler
    * state takes an entry of, as hk_device.c:1213-1235 makes them for the
    * M5: 32-byte native texture descriptors with the null texture at entry
    * 0, and native samplers with the reserved texel-fetch sampler at entry 0
    * (hk_init_sampler_heap, hk_device.c:265-311, 2048 of them on the M5).
    * The texture heap holds 65536 (my choice: hk reserves 2^20 entries of VA,
    * HK_MAX_DESCRIPTORS, and backs them in 256 KiB chunks as they are used;
    * this is one 2 MiB BO). */
   uint8_t nullTexture[AGX_METAL_TEXTURE_DESCRIPTOR_BYTES];
   uint8_t txfSampler[AGX_METAL_SAMPLER_MAX_BYTES] = {};
   uint32_t nullIndex = UINT32_MAX, txfIndex = UINT32_MAX;
   const bool heaps =
      _textureHeap.init(dev, AGX_METAL_TEXTURE_DESCRIPTOR_BYTES, 65536, "Metal texture heap") &&
      agx_metal_null_texture(nullTexture) && _textureHeap.add(nullTexture, &nullIndex) &&
      agx_metal_sampler_size() <= sizeof(txfSampler) &&
      _samplerHeap.init(dev, agx_metal_sampler_size(), 2048, "Metal sampler heap") &&
      agx_metal_txf_sampler(txfSampler) && _samplerHeap.add(txfSampler, &txfIndex) &&
      nullIndex == 0 && txfIndex == 0;
   if (!heaps) {
      log("the texture and sampler heaps could not be made: no textures or samplers");
      _textureHeap.finish(dev);
      _samplerHeap.finish(dev);
   }
}

Device::~Device() {
   agx_metal_render_context_destroy(_render);
   _textureHeap.finish(_dev);
   _samplerHeap.finish(_dev);
   agx_metal_device_close(_dev);
}

void Device::allocated(size_t bytes) {
   std::lock_guard<std::mutex> lock(_statsMutex);
   _stats.allocatedBytes += bytes;
   _stats.peakAllocatedBytes = std::max(_stats.peakAllocatedBytes, _stats.allocatedBytes);
   _stats.liveAllocations++;
   _stats.totalAllocations++;
   _stats.totalAllocatedBytes += bytes;
   /* one BO per allocation: the "memory objects" are the BOs */
   _stats.liveMemoryObjects++;
   _stats.totalMemoryObjects++;
}

void Device::released(size_t bytes) {
   std::lock_guard<std::mutex> lock(_statsMutex);
   _stats.allocatedBytes -= bytes;
   _stats.liveAllocations--;
   _stats.liveMemoryObjects--;
}

std::string Device::name() const {
   /* agx_open_device's, e.g. "Apple M5 (G17G B0)" (agx_device.c:1147), hk's
    * deviceName (hk_physical_device.c:1803); Metal.framework drops the
    * parenthesised group (MTLDeviceInfo.h metalNameFromVulkanName) */
   return _name;
}

uint32_t Device::vendorID() const {
   /* hk_physical_device.c:1181 VK_VENDOR_ID_MESA */
   return 0x10005;
}

uint32_t Device::deviceID() const {
   /* hk_physical_device.c:1182-1183: the chip id on M5 */
   return agx_metal_device_chip_id(_dev);
}

Indium::DeviceType Device::deviceType() const {
   /* hk_physical_device.c:1184 */
   return Indium::DeviceType::IntegratedGPU;
}

std::vector<Indium::MemoryHeap> Device::memoryHeaps() const {
   /* hk's one heap, system memory, device-local (hk_physical_device.c:2384-2390) */
   return { Indium::MemoryHeap { _heapSize, true } };
}

std::array<uint8_t, 16> Device::deviceUUID() const {
   return _uuid;
}

std::optional<uint32_t> Device::memoryTypeIndex(uint32_t, Indium::StorageMode) const {
   /* a Vulkan memory type index: there is no Vulkan device to import into */
   INDIUM_AGX_NOT_IMPLEMENTED("Device::memoryTypeIndex");
   return std::nullopt;
}

uint64_t Device::recommendedMaxWorkingSetSize() const {
   /* the heap's size (my choice: Indium's Vulkan device reports a budget) */
   return _heapSize;
}

uint64_t Device::maxBufferLength() const {
   /* hk's maxStorageBufferRange on M5 (hk_physical_device.c:1205-1218):
    * offsets into a buffer stay below 2^31 */
   return INT32_MAX;
}

Indium::Size Device::maxThreadsPerThreadgroup() const {
   /* hk_physical_device.c:1364-1366 (M5: 1024 in every dimension) */
   return Indium::Size { 1024, 1024, 1024 };
}

size_t Device::maxThreadgroupMemoryLength() const {
   /* HK_MAX_SHARED_SIZE (hk_private.h:57), hk's maxComputeSharedMemorySize
    * (hk_physical_device.c:1362) */
   return 32 * 1024;
}

bool Device::supportsDepth24Stencil8PixelFormat() const {
   INDIUM_AGX_NOT_IMPLEMENTED("Device::supportsDepth24Stencil8PixelFormat (textures)");
   return false;
}

bool Device::supportsPixelFormatSampling(Indium::PixelFormat, bool) const {
   INDIUM_AGX_NOT_IMPLEMENTED("Device::supportsPixelFormatSampling (textures)");
   return false;
}

size_t Device::minimumLinearTextureAlignment(Indium::PixelFormat) const {
   INDIUM_AGX_NOT_IMPLEMENTED("Device::minimumLinearTextureAlignment (textures)");
   return 0;
}

/* the sample counts render pipelines take (agx_metal_render.h): 1, 2, 4;
 * hk's M5 adds 8 (hk_physical_device.c:1136-1141), not carried here yet */
bool Device::supportsTextureSampleCount(uint32_t sampleCount) const {
   return sampleCount == 1 || sampleCount == 2 || sampleCount == 4;
}

uint64_t Device::currentAllocatedSize() const {
   std::lock_guard<std::mutex> lock(_statsMutex);
   return _stats.allocatedBytes;
}

Indium::DeviceStatistics Device::statistics() const {
   std::lock_guard<std::mutex> lock(_statsMutex);
   return _stats;
}

/* No GPU timestamps yet: as on a device without them, timing is off and
 * enabling it does nothing (the interface's contract). */
bool Device::supportsPipelineTiming() const { return false; }
void Device::setPipelineTimingEnabled(bool) {}
bool Device::pipelineTimingEnabled() const { return false; }
std::vector<Indium::PipelineTiming> Device::pipelineTimings() const { return {}; }

std::shared_ptr<Indium::CommandQueue> Device::newCommandQueue() {
   /* UINT32_MAX: agx_create_command_queue's failure (agx_device.c) */
   const uint32_t id = agx_metal_queue_create(_dev);
   if (id == UINT32_MAX) {
      log("newCommandQueue: agxdrm made no queue");
      return nullptr;
   }
   return std::make_shared<CommandQueue>(shared_from_this(), id);
}

std::shared_ptr<Indium::RenderPipelineState> Device::newRenderPipelineState(const Indium::RenderPipelineDescriptor &descriptor) {
   return createRenderPipeline(shared_from_this(), descriptor); /* render.cpp */
}

struct agx_metal_render_context *Device::renderContext() {
   std::lock_guard<std::mutex> lock(_renderMutex);
   if (!_render) {
      const char *why = nullptr;
      _render = agx_metal_render_context_create(_dev, &why);
      if (!_render)
         log("render context: %s", why);
   }
   return _render;
}

std::shared_ptr<Indium::ComputePipelineState> Device::newComputePipelineState(const Indium::ComputePipelineDescriptor &descriptor, Indium::PipelineOption options, std::shared_ptr<Indium::ComputePipelineReflection> reflection) {
   if (descriptor.stageInputDescriptor || !descriptor.preloadedLibraries.empty() ||
       descriptor.linkedFunctions || !descriptor.binaryArchives.empty() ||
       descriptor.supportAddingBinaryFunctions || descriptor.supportIndirectCommandBuffers) {
      INDIUM_AGX_NOT_IMPLEMENTED("Device::newComputePipelineState with stage input, linked "
                                 "functions, binary archives or indirect command buffers");
      return nullptr;
   }
   if (!descriptor.computeFunction) {
      log("newComputePipelineState: no compute function (nil)");
      return nullptr;
   }
   auto function = std::dynamic_pointer_cast<Function>(descriptor.computeFunction);
   if (!function) {
      log("newComputePipelineState: no function of this device");
      return nullptr;
   }
   auto compiled = function->compiled();
   if (!compiled) {
      log("newComputePipelineState: %s did not compile: %s", function->name().c_str(),
          function->compileError().c_str());
      return nullptr;
   }
   if (function->functionType() != Indium::FunctionType::Kernel) {
      log("newComputePipelineState: %s is not a kernel", function->name().c_str());
      return nullptr;
   }
   if (options != Indium::PipelineOption::None || reflection)
      INDIUM_AGX_NOT_IMPLEMENTED("Device::newComputePipelineState reflection");

   struct agx_metal_kernel kernel;
   const char *why = nullptr;
   if (!agx_metal_kernel_upload(_dev, compiled->shader, &kernel, &why)) {
      log("newComputePipelineState: %s: %s", function->name().c_str(), why);
      return nullptr;
   }
   /* Metal kernels compile for any threadgroup size (air_to_nir sets
    * workgroup_size_variable, air_to_nir.c:8840), so register allocation
    * leaves room for 1024 threads (agx_register_allocate.c:3055-3071) */
   size_t maxThreads = 1024;
   if (descriptor.maxTotalThreadsPerThreadgroup)
      maxThreads = std::min(maxThreads, descriptor.maxTotalThreadsPerThreadgroup);
   return std::make_shared<ComputePipelineState>(shared_from_this(), compiled, kernel, maxThreads,
                                                 descriptor.requiredThreadsPerThreadgroup,
                                                 function->name());
}

std::shared_ptr<Indium::ComputePipelineState> Device::newComputePipelineState(std::shared_ptr<Indium::Function> computeFunction, Indium::PipelineOption options, std::shared_ptr<Indium::ComputePipelineReflection> reflection) {
   Indium::ComputePipelineDescriptor descriptor;
   descriptor.computeFunction = std::move(computeFunction);
   return newComputePipelineState(descriptor, options, std::move(reflection));
}

std::shared_ptr<Indium::Buffer> Device::newBuffer(size_t length, Indium::ResourceOptions options) {
   const auto storage = storageModeOf(options);
   if (storage == Indium::StorageMode::Memoryless) {
      INDIUM_AGX_NOT_IMPLEMENTED("Device::newBuffer (memoryless)");
      return nullptr;
   }
   if (length > maxBufferLength()) {
      log("newBuffer: %zu bytes is more than maxBufferLength", length);
      return nullptr;
   }
   /* All memory is the system's (unified): every storage mode is a mapped
    * BO, write-back unless the options ask for write-combining (hk's two
    * memory types, see agx_metal_runtime.h). Alignment 64 (my choice: the
    * argument table's, metal_run's). */
   const bool writeCombined =
      (static_cast<size_t>(options) & static_cast<size_t>(Indium::ResourceOptions::CPUCacheModeWriteCombined)) != 0;
   auto memory = std::make_unique<GpuMemory>(shared_from_this(), length, 64,
                                             writeCombined ? 0 : AGX_METAL_BO_CACHED,
                                             "Metal buffer");
   if (!memory->valid()) {
      log("newBuffer: allocating %zu bytes failed", length);
      return nullptr;
   }
   return std::make_shared<Buffer>(shared_from_this(), std::move(memory), length, options);
}

std::shared_ptr<Indium::Buffer> Device::newBuffer(const void *pointer, size_t length, Indium::ResourceOptions options) {
   auto buffer = std::static_pointer_cast<Buffer>(newBuffer(length, options));
   if (buffer && pointer && length) {
      /* a private buffer has no contents() but its memory is mapped all the
       * same, so the copy is the CPU's */
      std::memcpy(buffer->mapping(), pointer, length);
   }
   return buffer;
}

bool Device::supportsBufferNoCopy() const {
   return false;
}

std::shared_ptr<Indium::Buffer> Device::newBufferNoCopy(void *, size_t, Indium::ResourceOptions, std::function<void(void *, size_t)>) {
   /* the contract's fallback (a copy, synchronized at commit and completion)
    * is not written either */
   INDIUM_AGX_NOT_IMPLEMENTED("Device::newBufferNoCopy");
   return nullptr;
}

std::shared_ptr<Indium::Library> Device::newLibrary(const void *data, size_t length) {
   /* what -newLibraryWithBytes: and -newLibraryWithURL: hand over: a
    * .metallib's bytes (MTLDevice.mm). The library keeps a copy: the
    * functions' bitcode points into it. */
   if (!data || !length) {
      log("newLibrary: no data");
      return nullptr;
   }
   std::vector<uint8_t> bytes(static_cast<const uint8_t *>(data), static_cast<const uint8_t *>(data) + length);
   const char *why = nullptr;
   struct agx_metal_library *parsed = agx_metal_library_parse(bytes.data(), bytes.size(), &why);
   if (!parsed) {
      log("newLibrary: %s", why ? why : "not a metallib");
      return nullptr;
   }
   return std::make_shared<Library>(shared_from_this(), std::move(bytes), parsed);
}

std::shared_ptr<Indium::Library> Device::newLibrary(const void *, size_t, const Indium::LibraryReflection &, std::string *errorMessage) {
   INDIUM_AGX_NOT_IMPLEMENTED("Device::newLibrary (SPIR-V)");
   if (errorMessage)
      *errorMessage = "indium-agx: libraries from SPIR-V are not implemented";
   return nullptr;
}

/* Device::newTexture and Device::newSamplerState: texture.cpp */

/* -- heaps ----------------------------------------------------------------- */

/* One BO of the descriptor's size rounded up to whole pages, at the larger
 * of a page and a texture's alignment; write-back unless write-combining is
 * asked for, as buffers. Shared and private heaps (all memory is the
 * system's), automatic and placement. */
std::shared_ptr<Indium::Heap> Device::newHeap(const Indium::HeapDescriptor &descriptor) {
   if (descriptor.type != Indium::HeapType::Automatic && descriptor.type != Indium::HeapType::Placement) {
      log("newHeap: a sparse heap is not handled");
      return nullptr;
   }
   if (descriptor.storageMode != Indium::StorageMode::Shared &&
       descriptor.storageMode != Indium::StorageMode::Private) {
      log("newHeap: storage mode %zu: only shared and private heaps", size_t(descriptor.storageMode));
      return nullptr;
   }
   const size_t page = size_t(sysconf(_SC_PAGESIZE));
   const size_t align = std::max<size_t>(page, agx_metal_image_alignment());
   if (!descriptor.size || descriptor.size > maxBufferLength()) {
      log("newHeap: %zu bytes", descriptor.size);
      return nullptr;
   }
   const size_t size = (descriptor.size + page - 1) / page * page;
   const bool writeCombined = descriptor.cpuCacheMode == Indium::CPUCacheMode::WriteCombined;
   auto memory = std::make_unique<GpuMemory>(shared_from_this(), size, unsigned(align),
                                             writeCombined ? 0 : AGX_METAL_BO_CACHED, "Metal heap");
   if (!memory->valid()) {
      log("newHeap: allocating %zu bytes failed", size);
      return nullptr;
   }
   return std::make_shared<Heap>(shared_from_this(), descriptor, std::move(memory));
}

/* my choice: a buffer takes its length in whole 64-byte units at 64 bytes,
 * newBuffer's BO alignment */
Indium::SizeAndAlign Device::heapBufferSizeAndAlign(size_t length, Indium::ResourceOptions) {
   return {(std::max<size_t>(length, 1) + heapBufferAlign - 1) / heapBufferAlign * heapBufferAlign,
           heapBufferAlign};
}

/* the texture's layout (agx_metal_image_size), rounded to its alignment */
Indium::SizeAndAlign Device::heapTextureSizeAndAlign(const Indium::TextureDescriptor &descriptor) {
   struct agx_metal_image *image = textureImage(descriptor);
   if (!image)
      return {};
   const size_t align = agx_metal_image_alignment();
   const size_t size = (size_t(agx_metal_image_size(image)) + align - 1) / align * align;
   agx_metal_image_free(image);
   return {size, align};
}

Heap::Heap(std::shared_ptr<Device> device, const Indium::HeapDescriptor &descriptor,
           std::unique_ptr<GpuMemory> memory)
   : _device(std::move(device)), _descriptor(descriptor), _memory(std::move(memory)) {
   _device->allocated(_memory->size());
}

Heap::~Heap() { _device->released(_memory->size()); }
std::shared_ptr<Indium::Device> Heap::device() { return _device; }
Indium::HeapType Heap::type() const { return _descriptor.type; }
Indium::StorageMode Heap::storageMode() const { return _descriptor.storageMode; }
Indium::CPUCacheMode Heap::cpuCacheMode() const { return _descriptor.cpuCacheMode; }
size_t Heap::size() const { return _memory->size(); }
size_t Heap::currentAllocatedSize() const { return _memory->size(); }

/* a descriptor's Default is reported as Untracked (heap.hpp) */
Indium::HazardTrackingMode Heap::hazardTrackingMode() const {
   return _descriptor.hazardTrackingMode == Indium::HazardTrackingMode::HazardTrackingModeTracked
             ? Indium::HazardTrackingMode::HazardTrackingModeTracked
             : Indium::HazardTrackingMode::HazardTrackingModeUntracked;
}

size_t Heap::usedSize() const {
   std::lock_guard<std::mutex> lock(_mutex);
   return _usedSize;
}

size_t Heap::maxAvailableSize(size_t alignment) const {
   if (_descriptor.type != Indium::HeapType::Automatic)
      return 0;
   alignment = std::max<size_t>(alignment, 1);
   std::lock_guard<std::mutex> lock(_mutex);
   size_t best = 0, cursor = 0;
   const auto gap = [&](size_t end) {
      const size_t start = (cursor + alignment - 1) / alignment * alignment;
      if (start < end)
         best = std::max(best, end - start);
   };
   for (const auto &used : _used) {
      gap(used.first);
      cursor = used.first + used.second;
   }
   gap(_memory->size());
   return best;
}

std::unique_ptr<GpuMemory> Heap::place(size_t size, size_t align, size_t offset, const char *method) {
   const size_t heapSize = _memory->size();
   if (_descriptor.type == Indium::HeapType::Placement) {
      if (offset % align || offset > heapSize || size > heapSize - offset) {
         log("%s: offset %zu (alignment %zu) and %zu bytes do not fit the %zu-byte heap", method,
             offset, align, size, heapSize);
         return nullptr;
      }
      return std::make_unique<GpuMemory>(shared_from_this(), offset, size);
   }
   /* first fit (my choice) */
   std::lock_guard<std::mutex> lock(_mutex);
   size_t cursor = 0;
   bool found = false;
   for (const auto &used : _used) {
      const size_t start = (cursor + align - 1) / align * align;
      if (start <= used.first && used.first - start >= size) {
         cursor = start;
         found = true;
         break;
      }
      cursor = used.first + used.second;
   }
   if (!found) {
      cursor = (cursor + align - 1) / align * align;
      if (cursor > heapSize || size > heapSize - cursor)
         return nullptr; /* no room: nil, as Metal */
   }
   _used[cursor] = size;
   _usedSize += size;
   return std::make_unique<GpuMemory>(shared_from_this(), cursor, size);
}

void Heap::release(size_t offset) {
   if (_descriptor.type != Indium::HeapType::Automatic)
      return;
   std::lock_guard<std::mutex> lock(_mutex);
   auto it = _used.find(offset);
   if (it == _used.end())
      return;
   _usedSize -= it->second;
   _used.erase(it);
}

/* the options must have the heap's storage and CPU cache modes (heap.hpp) */
bool Heap::optionsMatch(Indium::ResourceOptions options, const char *method) const {
   if (storageModeOf(options) != _descriptor.storageMode || cpuCacheModeOf(options) != _descriptor.cpuCacheMode) {
      log("%s: storage mode %zu, CPU cache mode %zu; the heap's are %zu, %zu", method,
          size_t(storageModeOf(options)), size_t(cpuCacheModeOf(options)),
          size_t(_descriptor.storageMode), size_t(_descriptor.cpuCacheMode));
      return false;
   }
   return true;
}

Indium::ResourceOptions Heap::resourceOptions(Indium::ResourceOptions options) const {
   const size_t mode = size_t(hazardTrackingMode());
   return static_cast<Indium::ResourceOptions>((size_t(options) & ~(size_t(0x3) << 8)) | (mode << 8));
}

std::shared_ptr<Indium::Buffer> Heap::buffer(size_t length, Indium::ResourceOptions options,
                                             size_t offset, bool placed) {
   const char *method = placed ? "MTLHeap newBuffer (offset)" : "MTLHeap newBuffer";
   if (!length || placed != (_descriptor.type == Indium::HeapType::Placement) ||
       !optionsMatch(options, method)) {
      if (!length || placed != (_descriptor.type == Indium::HeapType::Placement))
         log("%s: a buffer of %zu bytes from a%s heap", method, length,
             _descriptor.type == Indium::HeapType::Placement ? " placement" : "n automatic");
      return nullptr;
   }
   const auto sa = _device->heapBufferSizeAndAlign(length, options);
   auto memory = place(sa.size, sa.align, offset, method);
   if (!memory)
      return nullptr;
   return std::make_shared<Buffer>(_device, std::move(memory), length, resourceOptions(options));
}

std::shared_ptr<Indium::Texture> Heap::texture(const Indium::TextureDescriptor &descriptor,
                                               size_t offset, bool placed) {
   const char *method = placed ? "MTLHeap newTexture (offset)" : "MTLHeap newTexture";
   if (placed != (_descriptor.type == Indium::HeapType::Placement) ||
       !optionsMatch(descriptor.resourceOptions, method)) {
      if (placed != (_descriptor.type == Indium::HeapType::Placement))
         log("%s: from a%s heap", method,
             _descriptor.type == Indium::HeapType::Placement ? " placement" : "n automatic");
      return nullptr;
   }
   struct agx_metal_image *image = _device->textureImage(descriptor);
   if (!image)
      return nullptr;
   const size_t align = agx_metal_image_alignment();
   const size_t size = (size_t(agx_metal_image_size(image)) + align - 1) / align * align;
   auto memory = place(size, align, offset, method);
   if (!memory) {
      agx_metal_image_free(image);
      return nullptr;
   }
   Indium::TextureDescriptor d = descriptor;
   d.resourceOptions = resourceOptions(descriptor.resourceOptions);
   return _device->textureIn(d, image, std::move(memory));
}

std::shared_ptr<Indium::Buffer> Heap::newBuffer(size_t length, Indium::ResourceOptions options) {
   return buffer(length, options, 0, false);
}

std::shared_ptr<Indium::Texture> Heap::newTexture(const Indium::TextureDescriptor &descriptor) {
   return texture(descriptor, 0, false);
}

std::shared_ptr<Indium::Buffer> Heap::newBuffer(size_t length, Indium::ResourceOptions options, size_t offset) {
   return buffer(length, options, offset, true);
}

std::shared_ptr<Indium::Texture> Heap::newTexture(const Indium::TextureDescriptor &descriptor, size_t offset) {
   return texture(descriptor, offset, true);
}

bool Device::supportsDMABufImport() const {
   return false;
}

std::shared_ptr<Indium::Texture> Device::newTextureWithDMABuf(const Indium::TextureDescriptor &, int, uint64_t, uint64_t) {
   INDIUM_AGX_NOT_IMPLEMENTED("Device::newTextureWithDMABuf");
   return nullptr;
}

std::shared_ptr<Indium::DepthStencilState> Device::newDepthStencilState(const Indium::DepthStencilDescriptor &descriptor) {
   /* the faces' operations and functions are numbered as the hardware's
    * (agx_metal_render.h agx_metal_stencil_face): only the range is checked */
   for (const auto *face : {&descriptor.frontFaceStencil, &descriptor.backFaceStencil}) {
      if (*face && (unsigned((*face)->stencilCompareFunction) > 7 ||
                    unsigned((*face)->stencilFailureOperation) > 7 ||
                    unsigned((*face)->depthFailureOperation) > 7 ||
                    unsigned((*face)->depthStencilPassOperation) > 7)) {
         log("newDepthStencilState: a stencil function or operation out of range");
         return nullptr;
      }
   }
   return std::make_shared<DepthStencilState>(shared_from_this(), descriptor);
}

std::shared_ptr<Indium::Event> Device::newEvent() {
   return std::make_shared<Event>(shared_from_this());
}

std::shared_ptr<Indium::SharedEvent> Device::newSharedEvent() {
   INDIUM_AGX_NOT_IMPLEMENTED("Device::newSharedEvent");
   return nullptr;
}

std::shared_ptr<Indium::SharedEvent> Device::newSharedEvent(const std::shared_ptr<Indium::SharedEventHandle> &) {
   INDIUM_AGX_NOT_IMPLEMENTED("Device::newSharedEvent (handle)");
   return nullptr;
}

std::shared_ptr<Indium::Fence> Device::newFence() {
   INDIUM_AGX_NOT_IMPLEMENTED("Device::newFence");
   return nullptr;
}

/* -- indirect command buffers and argument encoders ------------------------ */

/* Draws encoded by a kernel, inheriting the encoder's pipeline state and
 * buffers (what WoW's ICB kernel encodes); commands with state of their own,
 * dispatches, patches and CPU encoding (indirectRenderCommandAtIndex:) are
 * not handled yet. */
std::shared_ptr<Indium::IndirectCommandBuffer>
Device::newIndirectCommandBuffer(const Indium::IndirectCommandBufferDescriptor &descriptor,
                                 size_t maxCommandCount, Indium::ResourceOptions options) {
   const uint64_t draws = uint64_t(Indium::IndirectCommandType::Draw) |
                          uint64_t(Indium::IndirectCommandType::DrawIndexed);
   if ((uint64_t(descriptor.commandTypes) & ~draws) != 0 ||
       !descriptor.inheritPipelineState || !descriptor.inheritBuffers) {
      log("newIndirectCommandBuffer: command types %#llx, inherit pipeline state %d, inherit "
          "buffers %d: only draws inheriting both are handled",
          (unsigned long long)descriptor.commandTypes, descriptor.inheritPipelineState,
          descriptor.inheritBuffers);
      return nullptr;
   }
   const size_t stride = agx_metal_icb_command_size();
   if (!maxCommandCount || maxCommandCount > maxBufferLength() / stride) {
      log("newIndirectCommandBuffer: %zu commands", maxCommandCount);
      return nullptr;
   }
   (void)options; /* the commands are written by the GPU and read by the CPU-built pass */
   auto self = shared_from_this();
   auto memory = std::make_unique<GpuMemory>(self, maxCommandCount * stride, 64, 0,
                                             "Metal indirect command buffer");
   if (!memory->valid()) {
      log("newIndirectCommandBuffer: out of memory");
      return nullptr;
   }
   std::memset(memory->map(), 0, maxCommandCount * stride);
   return std::make_shared<IndirectCommandBuffer>(self, std::move(memory), maxCommandCount);
}

IndirectCommandBuffer::IndirectCommandBuffer(std::shared_ptr<Device> device,
                                             std::unique_ptr<GpuMemory> memory, size_t count)
   : _device(std::move(device)), _memory(std::move(memory)), _count(count) {
   _device->allocated(_memory->size());
}

IndirectCommandBuffer::~IndirectCommandBuffer() { _device->released(_memory->size()); }
std::shared_ptr<Indium::Device> IndirectCommandBuffer::device() { return _device; }
size_t IndirectCommandBuffer::allocatedSize() { return _memory->size(); }
size_t IndirectCommandBuffer::size() const { return _count; }

void IndirectCommandBuffer::reset(Indium::Range<size_t> range) {
   if (range.start > _count || range.length > _count - range.start) {
      log("IndirectCommandBuffer::reset: range %zu+%zu of %zu commands", range.start, range.length,
          _count);
      return;
   }
   const size_t stride = agx_metal_icb_command_size();
   std::memset(static_cast<uint8_t *>(_memory->map()) + range.start * stride, 0,
               range.length * stride);
}

ArgumentEncoder::ArgumentEncoder(std::shared_ptr<Device> device, struct agx_metal_argument_layout *layout)
   : _device(std::move(device)), _layout(layout) {}

ArgumentEncoder::~ArgumentEncoder() { free(_layout); }
std::shared_ptr<Indium::Device> ArgumentEncoder::device() { return _device; }
size_t ArgumentEncoder::encodedLength() const { return _layout->encoded_length; }
size_t ArgumentEncoder::alignment() const { return _layout->alignment; }

void ArgumentEncoder::setArgumentBuffer(const std::shared_ptr<Indium::Buffer> &buffer, size_t offset) {
   _buffer = std::dynamic_pointer_cast<Buffer>(buffer);
   _offset = offset;
   if (buffer && !_buffer)
      log("ArgumentEncoder::setArgumentBuffer: not a buffer of this device");
}

void ArgumentEncoder::setIndirectCommandBuffer(const std::shared_ptr<Indium::IndirectCommandBuffer> &icb,
                                               size_t index) {
   const struct agx_metal_argument *member = nullptr;
   for (unsigned i = 0; i < _layout->nr_members; i++) {
      if (_layout->members[i].id == index)
         member = &_layout->members[i];
   }
   auto commands = std::dynamic_pointer_cast<IndirectCommandBuffer>(icb);
   const char *why = !member ? "no member with that [[id]]"
                     : member->kind != AGX_METAL_ARGUMENT_COMMAND_BUFFER ? "the member is not a command_buffer"
                     : !_buffer ? "no argument buffer set"
                     : icb && !commands ? "not an indirect command buffer of this device"
                     : _offset > _buffer->length() || _buffer->length() - _offset < member->offset + 8
                        ? "the argument buffer is too short"
                        : nullptr;
   if (why) {
      log("ArgumentEncoder::setIndirectCommandBuffer([[id(%zu)]]): %s (member kind %d, offset %u, "
          "of %u members)",
          index, why, member ? int(member->kind) : -1, member ? member->offset : 0,
          _layout->nr_members);
      return;
   }
   /* the first command's address (nir_air.h AIR_ICB_*), 0 for none */
   const uint64_t va = commands ? commands->va() : 0;
   std::memcpy(static_cast<uint8_t *>(_buffer->mapping()) + _offset + member->offset, &va, 8);
}

std::vector<Indium::CounterSet> Device::counterSets() const {
   /* none: no GPU timestamps yet */
   return {};
}

bool Device::supportsCounterSampling(Indium::CounterSamplingPoint) const {
   return false;
}

std::shared_ptr<Indium::CounterSampleBuffer> Device::newCounterSampleBuffer(const Indium::CounterSampleBufferDescriptor &, Indium::CounterSampleBufferFailure *failure) {
   INDIUM_AGX_NOT_IMPLEMENTED("Device::newCounterSampleBuffer");
   if (failure) {
      failure->error = Indium::CounterSampleBufferError::Invalid;
      failure->message = "indium-agx: counter sample buffers are not implemented";
   }
   return nullptr;
}

void Device::sampleTimestamps(uint64_t *cpuTimestamp, uint64_t *gpuTimestamp) {
   /* the contract's fallback where the clocks are not correlated: the
    * device's value from the host clock */
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   const uint64_t now = uint64_t(ts.tv_sec) * 1000000000ull + uint64_t(ts.tv_nsec);
   if (cpuTimestamp)
      *cpuTimestamp = now;
   if (gpuTimestamp)
      *gpuTimestamp = now;
}

void Device::pollEvents(uint64_t timeoutNanoseconds) {
   /* Nothing is delivered through the polling thread yet (shared events'
    * notifications are its only use): sleep until woken or timed out, so
    * Metal.framework's polling loop does not spin. */
   std::unique_lock<std::mutex> lock(_pollMutex);
   auto woken = [this] { return _wakeup; };
   if (timeoutNanoseconds >= uint64_t(INT64_MAX))
      _pollCondition.wait(lock, woken);
   else
      _pollCondition.wait_for(lock, std::chrono::nanoseconds(timeoutNanoseconds), woken);
   _wakeup = false;
}

void Device::wakeupEventLoop() {
   std::lock_guard<std::mutex> lock(_pollMutex);
   _wakeup = true;
   _pollCondition.notify_all();
}

/* whether a texture of the format and sample count can be made; whether a
 * pass takes it as an attachment is decided by its tile layout then */
bool Device::supportsPixelFormatMSAA(Indium::PixelFormat format, uint32_t sampleCount) const {
   return supportsTextureSampleCount(sampleCount) && agx_metal_pixel_format_handled(unsigned(format));
}

uint32_t Device::maxPerStageDescriptorSamplers() const {
   /* the argument table's sampler slots, Metal's 16 (agx_metal.h
    * AGX_METAL_MAX_SAMPLERS) */
   return 16;
}

Indium::Size Device::sparseTileSize(Indium::TextureType, Indium::PixelFormat, uint32_t, size_t) const {
   INDIUM_AGX_NOT_IMPLEMENTED("Device::sparseTileSize");
   return Indium::Size { 0, 0, 0 };
}

/* -- buffers -------------------------------------------------------------- */

Buffer::Buffer(std::shared_ptr<Device> device, std::unique_ptr<GpuMemory> memory, size_t length,
               Indium::ResourceOptions options)
   : _device(std::move(device)), _memory(std::move(memory)), _length(length),
     _storageMode(storageModeOf(options)), _hazardTrackingMode(hazardTrackingModeOf(options)) {
   /* a heap's range is counted with the heap */
   if (!_memory->heap())
      _device->allocated(_memory->size());
}

Buffer::~Buffer() {
   if (!_memory->heap())
      _device->released(_memory->size());
}

std::shared_ptr<Indium::Heap> Buffer::heap() { return _memory->heap(); }
size_t Buffer::heapOffset() { return _memory->heapOffset(); }
void Buffer::makeAliasable() { _memory->makeAliasable(); }
bool Buffer::isAliasable() { return _memory->isAliasable(); }

std::shared_ptr<Indium::Device> Buffer::device() { return _device; }
size_t Buffer::length() const { return _length; }

void *Buffer::contents() {
   /* Metal's: none for private memory (deps/indium buffer.cpp too) */
   if (_storageMode != Indium::StorageMode::Shared && _storageMode != Indium::StorageMode::Managed)
      return nullptr;
   return _memory->map();
}

void Buffer::didModifyRange(Indium::Range<size_t>) {
   /* the memory is coherent: nothing to flush */
}

uint64_t Buffer::gpuAddress() { return _memory->va(); }

std::shared_ptr<Indium::Texture> Buffer::newTexture(const Indium::TextureDescriptor &, size_t, size_t) {
   INDIUM_AGX_NOT_IMPLEMENTED("Buffer::newTexture");
   return nullptr;
}

size_t Buffer::allocatedSize() { return _memory->size(); }

Indium::HazardTrackingMode Buffer::hazardTrackingMode() const { return _hazardTrackingMode; }

/* -- libraries and functions ---------------------------------------------- */

Library::Library(std::shared_ptr<Device> device, std::vector<uint8_t> bytes, struct agx_metal_library *parsed)
   : _device(std::move(device)), _bytes(std::move(bytes)), _parsed(parsed),
     _compiled(agx_metal_library_count(parsed)) {}

Library::~Library() {
   agx_metal_library_free(_parsed);
}

/* Function INDEX compiled, once: for its stage (functionType), and so every
 * function object and pipeline made of it shares the code. SAMPLES > 1: a
 * fragment function's variant for that raster sample count, compiled when a
 * pipeline first asks for it. */
Library::Compiled Library::compile(unsigned index, unsigned samples) {
   std::lock_guard<std::mutex> lock(_compiledMutex);
   const auto build = [&](unsigned n) {
      Compiled entry;
      const void *bitcode;
      size_t size;
      agx_metal_library_bitcode(_parsed, index, &bitcode, &size);
      char *why = nullptr;
      auto shader = std::make_shared<CompiledShader>();
      shader->shader = agx_metal_shader_compile(bitcode, size, false, n, &entry.stage, &why);
      if (shader->shader)
         entry.shader = std::move(shader);
      else
         entry.error = why ? why : "?";
      free(why);
      return entry;
   };
   if (samples > 1) {
      const auto key = std::make_pair(index, samples);
      auto it = _variants.find(key);
      if (it == _variants.end())
         it = _variants.emplace(key, build(samples)).first;
      return it->second;
   }
   if (!_compiled[index])
      _compiled[index] = std::make_unique<Compiled>(build(1));
   return *_compiled[index];
}

std::shared_ptr<Indium::Function> Library::newFunction(const std::string &name) {
   const unsigned count = agx_metal_library_count(_parsed);
   for (unsigned i = 0; i < count; i++) {
      if (name != agx_metal_library_name(_parsed, i))
         continue;
      Compiled compiled = compile(i);
      const std::string &error = compiled.error;
      Indium::FunctionType type;
      switch (compiled.stage) {
      case AGX_METAL_STAGE_VERTEX: type = Indium::FunctionType::Vertex; break;
      case AGX_METAL_STAGE_FRAGMENT: type = Indium::FunctionType::Fragment; break;
      case AGX_METAL_STAGE_KERNEL: type = Indium::FunctionType::Kernel; break;
      default:
         /* the module did not get as far as its stage: the container's
          * TYPE tag (air_metallib_type_name: 0 vertex, 1 fragment, 2 kernel,
          * 4 visible, 6 intersection) */
         switch (agx_metal_library_type(_parsed, i)) {
         case 0: type = Indium::FunctionType::Vertex; break;
         case 1: type = Indium::FunctionType::Fragment; break;
         case 2: type = Indium::FunctionType::Kernel; break;
         case 4: type = Indium::FunctionType::Visible; break;
         case 6: type = Indium::FunctionType::Intersection; break;
         default: type = Indium::FunctionType::Invalid; break;
         }
         break;
      }
      if (!compiled.shader)
         log("%s: %s", name.c_str(), error.c_str());
      return std::make_shared<Function>(_device, shared_from_this(), i, name, type, compiled.shader, error);
   }
   log("newFunction: no function named %s in the library (%u functions)", name.c_str(), count);
   return nullptr;
}

std::shared_ptr<Indium::Function> Library::newFunction(const std::string &name, const Indium::FunctionConstantValues &values, std::string *errorMessage) {
   /* agx_metal_compile takes every function constant as zero for now */
   if (!values.byIndex().empty() || !values.byName().empty()) {
      INDIUM_AGX_NOT_IMPLEMENTED("Library::newFunction with function constant values");
      if (errorMessage)
         *errorMessage = "indium-agx: function constant values are not implemented";
      return nullptr;
   }
   return newFunction(name);
}

std::shared_ptr<Indium::Device> Library::device() { return _device; }

std::vector<std::string> Library::functionNames() const {
   std::vector<std::string> names;
   const unsigned count = agx_metal_library_count(_parsed);
   for (unsigned i = 0; i < count; i++)
      names.emplace_back(agx_metal_library_name(_parsed, i));
   return names;
}

Function::Function(std::shared_ptr<Device> device, std::shared_ptr<Library> library, unsigned index,
                   const std::string &name, Indium::FunctionType type,
                   std::shared_ptr<CompiledShader> compiled, const std::string &error)
   : _device(std::move(device)), _library(std::move(library)), _index(index), _type(type),
     _compiled(std::move(compiled)), _error(error) {
   _name = name;
}

std::shared_ptr<CompiledShader> Function::compiledFor(unsigned samples, std::string *error) {
   if (samples <= 1 || _type != Indium::FunctionType::Fragment) {
      if (!_compiled && error)
         *error = _error;
      return _compiled;
   }
   Library::Compiled variant = _library->compile(_index, samples);
   if (!variant.shader && error)
      *error = variant.error;
   return variant.shader;
}

void Function::traceBitcode(const std::string &tag) const {
   const void *bitcode = nullptr;
   size_t size = 0;
   _library->bitcode(_index, &bitcode, &size);
   mkdir("/tmp/indium-trace", 0755);
   const std::string path = "/tmp/indium-trace/" + tag + ".bc";
   FILE *f = std::fopen(path.c_str(), "wb");
   if (!f)
      return;
   std::fwrite(bitcode, 1, size, f);
   std::fclose(f);
   const auto names = _library->functionNames();
   log("trace: %s is %s (%zu bytes)", tag.c_str(),
       _index < names.size() ? names[_index].c_str() : "?", size);
}

std::shared_ptr<Indium::Device> Function::device() { return _device; }
Indium::FunctionType Function::functionType() const { return _type; }

/* The function's buffers, textures and samplers as the module's metadata
 * declares them (agx_metal_function_reflection): what Metal's pipeline
 * reflection lists, and what WoW binds, as it binds only the arguments the
 * reflection names. A buffer carries its pointee's size and alignment and
 * its struct's direct members. Threadgroup arguments, array lengths and
 * whether an argument is used have no place in Indium::ArgumentInfo and are
 * left out (my choice); vertex inputs come from the stage-in, not here. */
const std::vector<Indium::ArgumentInfo> &Function::argumentInfo() const {
   std::call_once(_argumentsOnce, [this] {
      const void *bitcode = nullptr;
      size_t size = 0;
      _library->bitcode(_index, &bitcode, &size);
      char *text = agx_metal_function_reflection(bitcode, size);
      if (!text) {
         log("argumentInfo: the module's reflection could not be read");
         return;
      }
      Indium::ArgumentInfo *buffer = nullptr; /* the last buffer, for its members */
      for (char *line = text; line && *line;) {
         char *end = std::strchr(line, '\n');
         if (end)
            *end = 0;
         std::vector<std::string> f;
         for (char *p = line;;) {
            char *tab = std::strchr(p, '\t');
            f.emplace_back(p, tab ? size_t(tab - p) : std::strlen(p));
            if (!tab)
               break;
            p = tab + 1;
         }
         auto num = [&](size_t i) -> size_t {
            return i < f.size() ? size_t(std::strtoull(f[i].c_str(), nullptr, 10)) : 0;
         };
         auto str = [&](size_t i) -> std::string { return i < f.size() ? f[i] : std::string(); };
         if ((f[0] == "B" || f[0] == "A") && f.size() >= 10) {
            Indium::ArgumentInfo a;
            a.kind = Indium::ArgumentKind::Buffer;
            a.index = num(1);
            a.arrayLength = std::max<size_t>(num(2), 1);
            a.size = num(5);
            a.alignment = num(6);
            a.name = str(8);
            a.typeName = str(9);
            _arguments.push_back(std::move(a));
            buffer = &_arguments.back();
         } else if (f[0] == "M" && buffer && num(1) == 0 && f.size() >= 9) {
            buffer->members.push_back(Indium::ArgumentMemberInfo {num(2), str(8), str(7)});
         } else if (f[0] == "T" && f.size() >= 7) {
            Indium::ArgumentInfo a;
            a.kind = Indium::ArgumentKind::Texture;
            a.index = num(1);
            a.arrayLength = std::max<size_t>(num(2), 1);
            a.name = str(5);
            a.typeName = str(6);
            _arguments.push_back(std::move(a));
            buffer = nullptr;
         } else if (f[0] == "S" && f.size() >= 5) {
            Indium::ArgumentInfo a;
            a.kind = Indium::ArgumentKind::Sampler;
            a.index = num(1);
            a.arrayLength = std::max<size_t>(num(2), 1);
            a.name = str(4);
            a.typeName = "sampler";
            _arguments.push_back(std::move(a));
            buffer = nullptr;
         } else if (f[0] != "M") {
            buffer = nullptr;
         }
         line = end ? end + 1 : nullptr;
      }
      std::free(text);
      /* the [[stage_in]] attributes, as vertex inputs (index: the
       * attribute), which the reflection's caller maps through the
       * pipeline's vertex descriptor to the buffers it binds */
      unsigned locations[64];
      const int inputs = agx_metal_function_stage_in(bitcode, size, locations, 64);
      for (int i = 0; i < inputs && i < 64; i++) {
         Indium::ArgumentInfo a;
         a.kind = Indium::ArgumentKind::VertexInput;
         a.index = locations[i];
         _arguments.push_back(std::move(a));
      }
   });
   return _arguments;
}

const std::vector<Indium::FunctionConstantInfo> &Function::functionConstants() const {
   INDIUM_AGX_NOT_IMPLEMENTED("Function::functionConstants (reflection)");
   return _constants;
}

std::shared_ptr<Indium::ArgumentEncoder> Function::newArgumentEncoder(size_t bufferIndex) {
   const void *bitcode;
   size_t size;
   _library->bitcode(_index, &bitcode, &size);
   char *why = nullptr;
   struct agx_metal_argument_layout *layout =
      agx_metal_argument_layout(bitcode, size, unsigned(bufferIndex), &why);
   if (!layout) {
      log("newArgumentEncoder(%zu) of %s: %s", bufferIndex, name().c_str(), why ? why : "?");
      free(why);
      return nullptr;
   }
   return std::make_shared<ArgumentEncoder>(_device, layout);
}

void Library::bitcode(unsigned index, const void **bitcode, size_t *size) const {
   agx_metal_library_bitcode(_parsed, index, bitcode, size);
}

/* -- compute pipelines ---------------------------------------------------- */

ComputePipelineState::ComputePipelineState(std::shared_ptr<Device> device, std::shared_ptr<CompiledShader> compiled,
                                           const struct agx_metal_kernel &kernel, size_t maxTotalThreads,
                                           Indium::Size requiredThreads, std::string name)
   : _device(std::move(device)), _compiled(std::move(compiled)), _kernel(kernel), _name(std::move(name)) {
   _maxTotalThreadsPerThreadgroup = maxTotalThreads;
   /* hk's subgroupSize (hk_physical_device.c:1436): AGX runs 32 threads in
    * a SIMD group */
   _threadExecutionWidth = 32;
   _staticThreadgroupMemoryLength = agx_metal_kernel_threadgroup_memory(&_kernel);
   _supportIndirectCommandBuffers = false;
   _requiredThreadsPerThreadgroup = requiredThreads;
}

ComputePipelineState::~ComputePipelineState() {
   agx_metal_kernel_release(_device->agx(), &_kernel);
}

std::shared_ptr<Indium::Device> ComputePipelineState::device() { return _device; }

size_t ComputePipelineState::imageblockMemoryLength(Indium::Size) {
   INDIUM_AGX_NOT_IMPLEMENTED("ComputePipelineState::imageblockMemoryLength");
   return 0;
}

std::shared_ptr<Indium::FunctionHandle> ComputePipelineState::functionHandle(std::shared_ptr<Indium::Function>) {
   INDIUM_AGX_NOT_IMPLEMENTED("ComputePipelineState::functionHandle");
   return nullptr;
}

std::shared_ptr<Indium::ComputePipelineState> ComputePipelineState::newComputePipelineState(const std::vector<std::shared_ptr<Indium::Function>> &) {
   INDIUM_AGX_NOT_IMPLEMENTED("ComputePipelineState::newComputePipelineState");
   return nullptr;
}

std::shared_ptr<Indium::VisibleFunctionTable> ComputePipelineState::newVisibleFunctionTable(const Indium::VisibleFunctionTableDescriptor &) {
   INDIUM_AGX_NOT_IMPLEMENTED("ComputePipelineState::newVisibleFunctionTable");
   return nullptr;
}

std::shared_ptr<Indium::IntersectionFunctionTable> ComputePipelineState::newIntersectionFunctionTable(const Indium::IntersectionFunctionTableDescriptor &) {
   INDIUM_AGX_NOT_IMPLEMENTED("ComputePipelineState::newIntersectionFunctionTable");
   return nullptr;
}
