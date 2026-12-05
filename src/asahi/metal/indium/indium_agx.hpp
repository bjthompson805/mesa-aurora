/*
 * Copyright 2026 the m5-metal authors
 * SPDX-License-Identifier: MIT
 *
 * indium-agx: Darling's Indium interface (the C++ classes its
 * Metal.framework is written on, darling/src/external/metal/deps/indium)
 * implemented natively on the M5's GPU (G17G) through Mesa's AGX code --
 * agx_metal_compile for the functions, agx_metal_dispatch.h for the launches,
 * agxdrm for memory and submission -- instead of through Vulkan.
 *
 * The compute subset is implemented: the device, buffers, libraries from
 * .metallib bytes, kernels, compute pipelines, queues, command buffers and
 * compute encoders, and textures (2D and 2D arrays, GPU tiled) and sampler
 * states for compute (texture.cpp). Everything else fails loudly: it returns
 * nullptr, false or nothing and says "indium-agx: <method> not implemented
 * yet" on stderr, once per method.
 */

#pragma once

#include <indium/indium.hpp>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "../agx_metal_blit.h"
#include "../agx_metal_render.h"
#include "../agx_metal_runtime.h"
#include "../agx_metal_texture.h"

/* Says once per call site that METHOD is not implemented. */
#define INDIUM_AGX_NOT_IMPLEMENTED(method)                                     \
   do {                                                                        \
      static std::atomic<bool> warned_{false};                                 \
      if (!warned_.exchange(true))                                             \
         IndiumAgx::log("%s not implemented yet", method);                     \
   } while (0)

namespace IndiumAgx {
   /* "indium-agx: " and the message, on stderr */
   void log(const char *format, ...) __attribute__((format(printf, 1, 2)));
   /* whether INDIUM_AGX_TRACE=1 asks for a line per pass, blit and present */
   bool tracing();
   class Texture;
   /* tracing: the last RGBA16Float colour target a render pass used */
   std::shared_ptr<Texture> traceFloatTarget();
   void traceSetFloatTarget(std::shared_ptr<Texture> texture);
   /* tracing: up to 8 textures traced draws sampled, whose texels the
    * present trace prints */
   void traceWatch(std::shared_ptr<Texture> texture);
   std::vector<std::shared_ptr<Texture>> traceWatchedTextures();

   inline Indium::StorageMode storageModeOf(Indium::ResourceOptions options) {
      return static_cast<Indium::StorageMode>((static_cast<size_t>(options) >> 4) & 0xf);
   }

   inline Indium::HazardTrackingMode hazardTrackingModeOf(Indium::ResourceOptions options) {
      auto mode = static_cast<Indium::HazardTrackingMode>((static_cast<size_t>(options) >> 8) & 0x3);
      /* Default resolves to tracked for a resource not made from a heap
       * (resource.hpp hazardTrackingMode) */
      return mode == Indium::HazardTrackingMode::HazardTrackingModeDefault
                ? Indium::HazardTrackingMode::HazardTrackingModeTracked
                : mode;
   }

   inline Indium::CPUCacheMode cpuCacheModeOf(Indium::ResourceOptions options) {
      return static_cast<Indium::CPUCacheMode>(static_cast<size_t>(options) & 0xf);
   }

   class Device;
   class CommandQueue;
   class CommandBuffer;
   class Texture;
   class Heap;

   /* A BO the GPU may use until the command buffer that holds it completes;
    * or a range of a heap's BO (the second constructor), which keeps the
    * heap alive and gives an automatic heap its range back when destroyed
    * or made aliasable. */
   class GpuMemory {
   public:
      GpuMemory(std::shared_ptr<Device> device, size_t size, unsigned align,
                unsigned flags, const char *label);
      GpuMemory(std::shared_ptr<Heap> heap, size_t offset, size_t size);
      ~GpuMemory();
      GpuMemory(const GpuMemory &) = delete;
      GpuMemory &operator=(const GpuMemory &) = delete;

      bool valid() const { return _bo.bo != nullptr; }
      void *map() const { return _bo.map; }
      uint64_t va() const { return _bo.va; }
      size_t size() const { return _bo.size; }
      int exportFd() const;

      /* the heap the range is of (null for a BO of its own), the offset */
      const std::shared_ptr<Heap> &heap() const { return _heap; }
      size_t heapOffset() const { return _offset; }
      bool isAliasable() const;
      void makeAliasable();

   private:
      std::shared_ptr<Device> _device;
      struct agx_metal_bo _bo;
      std::shared_ptr<Heap> _heap;
      size_t _offset = 0;
      bool _aliasable = false;
   };

   /* A device-wide descriptor heap the GPU indexes, Honeykrisp's
    * hk_descriptor_table in one BO: fixed elements, freed indices reused
    * first, a freed entry zeroed. */
   class DescriptorHeap {
   public:
      DescriptorHeap() = default;
      DescriptorHeap(const DescriptorHeap &) = delete;
      DescriptorHeap &operator=(const DescriptorHeap &) = delete;

      bool init(struct agx_device *dev, unsigned elementSize, uint32_t capacity, const char *label);
      void finish(struct agx_device *dev);
      /* SIZE == the element size; false when full */
      bool add(const void *data, uint32_t *index);
      void remove(uint32_t index);
      uint64_t va() const { return _bo.va; }
      bool valid() const { return _bo.bo != nullptr; }

   private:
      std::mutex _mutex;
      struct agx_metal_bo _bo {};
      unsigned _elementSize = 0;
      uint32_t _capacity = 0;
      uint32_t _next = 0;
      std::vector<uint32_t> _free;
   };

   class Device : public Indium::Device, public std::enable_shared_from_this<Device> {
   public:
      Device(struct agx_device *dev);
      ~Device() override;

      struct agx_device *agx() const { return _dev; }
      /* buffer memory accounting */
      void allocated(size_t bytes);
      void released(size_t bytes);

      /* the heaps every launch's uniforms point at (agx_metal_dispatch.h) */
      uint64_t textureHeapVa() const { return _textureHeap.va(); }
      uint64_t samplerHeapVa() const { return _samplerHeap.va(); }
      /* a texture descriptor's heap entry */
      bool addTexture(const void *descriptor, uint32_t *index);
      void removeTexture(uint32_t index);
      /* a sampler descriptor's heap entry, shared by equal samplers
       * (hk_sampler_heap_add / hk_sampler_heap_remove) */
      bool acquireSampler(const void *descriptor, uint32_t *index);
      void releaseSampler(uint32_t index);
      /* the render context (agx_metal_render.h), made on first use; null
       * (logged) when it cannot be */
      struct agx_metal_render_context *renderContext();

      std::string name() const override;
      uint32_t vendorID() const override;
      uint32_t deviceID() const override;
      Indium::DeviceType deviceType() const override;
      std::vector<Indium::MemoryHeap> memoryHeaps() const override;
      std::array<uint8_t, 16> deviceUUID() const override;
      std::optional<uint32_t> memoryTypeIndex(uint32_t memoryTypeBits, Indium::StorageMode storageMode) const override;
      uint64_t recommendedMaxWorkingSetSize() const override;
      uint64_t maxBufferLength() const override;
      Indium::Size maxThreadsPerThreadgroup() const override;
      size_t maxThreadgroupMemoryLength() const override;
      bool supportsDepth24Stencil8PixelFormat() const override;
      bool supportsPixelFormatSampling(Indium::PixelFormat format, bool filtered) const override;
      size_t minimumLinearTextureAlignment(Indium::PixelFormat format) const override;
      bool supportsTextureSampleCount(uint32_t sampleCount) const override;
      uint64_t currentAllocatedSize() const override;
      Indium::DeviceStatistics statistics() const override;
      bool supportsPipelineTiming() const override;
      void setPipelineTimingEnabled(bool enabled) override;
      bool pipelineTimingEnabled() const override;
      std::vector<Indium::PipelineTiming> pipelineTimings() const override;

      std::shared_ptr<Indium::CommandQueue> newCommandQueue() override;
      std::shared_ptr<Indium::RenderPipelineState> newRenderPipelineState(const Indium::RenderPipelineDescriptor &descriptor) override;
      std::shared_ptr<Indium::ComputePipelineState> newComputePipelineState(const Indium::ComputePipelineDescriptor &descriptor, Indium::PipelineOption options, std::shared_ptr<Indium::ComputePipelineReflection> reflection) override;
      std::shared_ptr<Indium::ComputePipelineState> newComputePipelineState(std::shared_ptr<Indium::Function> computeFunction, Indium::PipelineOption options, std::shared_ptr<Indium::ComputePipelineReflection> reflection) override;
      std::shared_ptr<Indium::Buffer> newBuffer(size_t length, Indium::ResourceOptions options) override;
      std::shared_ptr<Indium::Buffer> newBuffer(const void *pointer, size_t length, Indium::ResourceOptions options) override;
      bool supportsBufferNoCopy() const override;
      std::shared_ptr<Indium::Buffer> newBufferNoCopy(void *pointer, size_t length, Indium::ResourceOptions options, std::function<void(void *, size_t)> deallocator) override;
      std::shared_ptr<Indium::Library> newLibrary(const void *data, size_t length) override;
      std::shared_ptr<Indium::Library> newLibrary(const void *spirv, size_t length, const Indium::LibraryReflection &reflection, std::string *errorMessage) override;
      std::shared_ptr<Indium::Texture> newTexture(const Indium::TextureDescriptor &descriptor) override;
      /* newTexture, in memory that can be exported as a dma-buf when
       * SHAREABLE (a layer's images, kit.cpp) */
      std::shared_ptr<Texture> createTexture(const Indium::TextureDescriptor &descriptor, bool shareable);
      /* the layout of a texture like DESCRIPTOR, checked as newTexture
       * checks it (logged when refused), or null; agx_metal_image_free it */
      struct agx_metal_image *textureImage(const Indium::TextureDescriptor &descriptor);
      /* a texture of IMAGE (taken over) in MEMORY, or null */
      std::shared_ptr<Texture> textureIn(const Indium::TextureDescriptor &descriptor,
                                         struct agx_metal_image *image,
                                         std::unique_ptr<GpuMemory> memory);
      /* the bytes and alignment a buffer takes in a heap (newBuffer's BO
       * alignment) */
      static constexpr size_t heapBufferAlign = 64;
      std::shared_ptr<Indium::Heap> newHeap(const Indium::HeapDescriptor &descriptor) override;
      Indium::SizeAndAlign heapBufferSizeAndAlign(size_t length, Indium::ResourceOptions options) override;
      Indium::SizeAndAlign heapTextureSizeAndAlign(const Indium::TextureDescriptor &descriptor) override;
      bool supportsDMABufImport() const override;
      std::shared_ptr<Indium::Texture> newTextureWithDMABuf(const Indium::TextureDescriptor &descriptor, int fd, uint64_t offset, uint64_t bytesPerRow) override;
      std::shared_ptr<Indium::SamplerState> newSamplerState(const Indium::SamplerDescriptor &descriptor) override;
      std::shared_ptr<Indium::DepthStencilState> newDepthStencilState(const Indium::DepthStencilDescriptor &descriptor) override;
      std::shared_ptr<Indium::Event> newEvent() override;
      std::shared_ptr<Indium::SharedEvent> newSharedEvent() override;
      std::shared_ptr<Indium::SharedEvent> newSharedEvent(const std::shared_ptr<Indium::SharedEventHandle> &handle) override;
      std::shared_ptr<Indium::Fence> newFence() override;
      std::shared_ptr<Indium::IndirectCommandBuffer> newIndirectCommandBuffer(const Indium::IndirectCommandBufferDescriptor &descriptor, size_t maxCommandCount, Indium::ResourceOptions options) override;
      std::vector<Indium::CounterSet> counterSets() const override;
      bool supportsCounterSampling(Indium::CounterSamplingPoint point) const override;
      std::shared_ptr<Indium::CounterSampleBuffer> newCounterSampleBuffer(const Indium::CounterSampleBufferDescriptor &descriptor, Indium::CounterSampleBufferFailure *failure) override;
      void sampleTimestamps(uint64_t *cpuTimestamp, uint64_t *gpuTimestamp) override;
      void pollEvents(uint64_t timeoutNanoseconds) override;
      void wakeupEventLoop() override;
      bool supportsPixelFormatMSAA(Indium::PixelFormat format, uint32_t sampleCount) const override;
      uint32_t maxPerStageDescriptorSamplers() const override;
      Indium::Size sparseTileSize(Indium::TextureType textureType, Indium::PixelFormat pixelFormat, uint32_t sampleCount, size_t tileSizeInBytes) const override;

   private:
      struct agx_device *_dev;
      std::string _name;
      std::array<uint8_t, 16> _uuid;
      uint64_t _heapSize;

      mutable std::mutex _statsMutex;
      Indium::DeviceStatistics _stats {};

      std::mutex _pollMutex;
      std::condition_variable _pollCondition;
      bool _wakeup = false;

      DescriptorHeap _textureHeap;
      DescriptorHeap _samplerHeap;
      /* the sampler heap's entries by their packed word, with their users */
      struct SharedSampler {
         uint32_t index;
         uint32_t users;
      };
      std::mutex _samplersMutex;
      std::unordered_map<uint64_t, SharedSampler> _samplers;

      std::mutex _renderMutex;
      struct agx_metal_render_context *_render = nullptr;
   };

   class Texture : public Indium::Texture, public std::enable_shared_from_this<Texture> {
   public:
      Texture(std::shared_ptr<Device> device, const Indium::TextureDescriptor &descriptor,
              struct agx_metal_image *image, std::shared_ptr<GpuMemory> memory);
      /* a view of PARENT: IMAGE describes the view, the memory is the
       * parent's (the view keeps the parent alive) */
      Texture(std::shared_ptr<Texture> parent, const Indium::TextureDescriptor &descriptor,
              struct agx_metal_image *image, size_t relativeLevel, size_t relativeSlice);
      ~Texture() override;
      /* the descriptors and the heap entry; false (logged) on failure */
      bool init();

      std::shared_ptr<Indium::Device> device() override;
      size_t allocatedSize() override;
      Indium::HazardTrackingMode hazardTrackingMode() const override;
      std::shared_ptr<Indium::Heap> heap() override;
      size_t heapOffset() override;
      void makeAliasable() override;
      bool isAliasable() override;

      Indium::TextureType textureType() const override;
      Indium::PixelFormat pixelFormat() const override;
      size_t width() const override;
      size_t height() const override;
      size_t depth() const override;
      size_t mipmapLevelCount() const override;
      size_t arrayLength() const override;
      size_t sampleCount() const override;
      bool framebufferOnly() const override;
      Indium::TextureUsage usage() const override;
      bool allowGPUOptimizedContents() const override;
      bool shareable() const override;
      Indium::TextureSwizzleChannels swizzle() const override;
      std::shared_ptr<Indium::Texture> parentTexture() const override { return _parent; }
      size_t parentRelativeLevel() const override { return _relativeLevel; }
      size_t parentRelativeSlice() const override { return _relativeSlice; }

      std::shared_ptr<Indium::Texture> newTextureView(Indium::PixelFormat pixelFormat) override;
      std::shared_ptr<Indium::Texture> newTextureView(Indium::PixelFormat pixelFormat, Indium::TextureType textureType, const Indium::Range<size_t> &levels, const Indium::Range<size_t> &layers) override;
      std::shared_ptr<Indium::Texture> newTextureView(Indium::PixelFormat pixelFormat, Indium::TextureType textureType, const Indium::Range<size_t> &levels, const Indium::Range<size_t> &layers, const Indium::TextureSwizzleChannels &swizzle) override;

      void replaceRegion(Indium::Region region, size_t mipmapLevel, const void *bytes, size_t bytesPerRow) override;
      void replaceRegion(Indium::Region region, size_t mipmapLevel, size_t slice, const void *bytes, size_t bytesPerRow, size_t bytesPerImage) override;
      void getBytes(Indium::Region region, size_t mipmapLevel, void *bytes, size_t bytesPerRow) override;
      void getBytes(Indium::Region region, size_t mipmapLevel, size_t slice, void *bytes, size_t bytesPerRow, size_t bytesPerImage) override;

      Indium::StorageMode storageMode() const { return _storageMode; }
      /* the argument table's record (agx_metal_texture_record) */
      const uint8_t *record() const { return _record; }
      /* for rendering into it: its layout and memory, and for a view where
       * it starts in the image's levels and layers */
      const struct agx_metal_image *image() const { return _image; }
      uint64_t va() const { return _memory->va(); }
      unsigned firstLevel() const { return agx_metal_image_first_level(_image); }
      unsigned firstLayer() const { return agx_metal_image_first_layer(_image); }
      /* tracing: the bytes of texel (X, Y) of level 0, layer 0 as hex,
       * whatever the storage mode (the memory is mapped) */
      std::string traceTexel(size_t x, size_t y) const;
      /* a new dma-buf fd of its memory (createTexture shareable), or -1 */
      int exportFd() const { return _memory->exportFd(); }

   private:
      std::shared_ptr<Indium::Texture> makeView(Indium::PixelFormat pixelFormat, Indium::TextureType textureType,
                                                const Indium::Range<size_t> &levels,
                                                const Indium::Range<size_t> &slices,
                                                const Indium::TextureSwizzleChannels *swizzle);
      /* the rows of REGION at LEVEL and SLICE, checked; throws */
      size_t rowBytes(size_t width) const;
      size_t rows(size_t height) const;
      void checkCopy(const char *method, const Indium::Region &region, size_t level, size_t slice,
                     size_t bytesPerRow, size_t bytesPerImage, bool reading) const;

      std::shared_ptr<Device> _device;
      Indium::TextureDescriptor _descriptor;
      struct agx_metal_image *_image;
      std::shared_ptr<GpuMemory> _memory;
      /* a view's parent and where it starts in it */
      std::shared_ptr<Texture> _parent;
      size_t _relativeLevel = 0, _relativeSlice = 0;
      Indium::StorageMode _storageMode;
      Indium::HazardTrackingMode _hazardTrackingMode;
      bool _hasHeapIndex = false;
      uint32_t _heapIndex = 0;
      /* a cube's second entry, the 2D array of faces image loads read
       * (agx_metal_image_storage_differs) */
      bool _hasStorageHeapIndex = false;
      uint32_t _storageHeapIndex = 0;
      uint8_t _record[AGX_METAL_TEXTURE_RECORD_BYTES] = {};
   };

   class SamplerState : public Indium::SamplerState {
   public:
      SamplerState(std::shared_ptr<Device> device, const Indium::SamplerDescriptor &descriptor,
                   uint32_t heapIndex, const uint8_t *packed);
      ~SamplerState() override;

      std::shared_ptr<Indium::Device> device() override;

      const Indium::SamplerDescriptor &descriptor() const { return _descriptor; }
      /* the argument table's record (agx_metal_sampler_record) */
      const uint8_t *record() const { return _record; }

   private:
      std::shared_ptr<Device> _device;
      Indium::SamplerDescriptor _descriptor;
      uint32_t _heapIndex;
      uint8_t _record[AGX_METAL_SAMPLER_RECORD_BYTES] = {};
   };

   class Buffer : public Indium::Buffer, public std::enable_shared_from_this<Buffer> {
   public:
      Buffer(std::shared_ptr<Device> device, std::unique_ptr<GpuMemory> memory, size_t length,
             Indium::ResourceOptions options);
      ~Buffer() override;

      std::shared_ptr<Indium::Device> device() override;
      size_t length() const override;
      void *contents() override;
      void didModifyRange(Indium::Range<size_t> range) override;
      uint64_t gpuAddress() override;
      std::shared_ptr<Indium::Texture> newTexture(const Indium::TextureDescriptor &descriptor, size_t offset, size_t bytesPerRow) override;
      size_t allocatedSize() override;
      Indium::HazardTrackingMode hazardTrackingMode() const override;
      std::shared_ptr<Indium::Heap> heap() override;
      size_t heapOffset() override;
      void makeAliasable() override;
      bool isAliasable() override;

      /* the CPU mapping, whatever the storage mode */
      void *mapping() const { return _memory->map(); }
      uint64_t va() const { return _memory->va(); }

   private:
      std::shared_ptr<Device> _device;
      std::unique_ptr<GpuMemory> _memory;
      size_t _length;
      Indium::StorageMode _storageMode;
      Indium::HazardTrackingMode _hazardTrackingMode;
   };

   /* One BO that buffers and textures are made from: automatic (the heap
    * places them, first fit) or placement (the caller does). Resources hold
    * a GpuMemory range of it. */
   class Heap : public Indium::Heap, public std::enable_shared_from_this<Heap> {
   public:
      Heap(std::shared_ptr<Device> device, const Indium::HeapDescriptor &descriptor,
           std::unique_ptr<GpuMemory> memory);
      ~Heap() override;

      std::shared_ptr<Indium::Device> device() override;
      Indium::HeapType type() const override;
      Indium::StorageMode storageMode() const override;
      Indium::CPUCacheMode cpuCacheMode() const override;
      Indium::HazardTrackingMode hazardTrackingMode() const override;
      size_t size() const override;
      size_t usedSize() const override;
      size_t currentAllocatedSize() const override;
      size_t maxAvailableSize(size_t alignment) const override;
      std::shared_ptr<Indium::Buffer> newBuffer(size_t length, Indium::ResourceOptions options) override;
      std::shared_ptr<Indium::Texture> newTexture(const Indium::TextureDescriptor &descriptor) override;
      std::shared_ptr<Indium::Buffer> newBuffer(size_t length, Indium::ResourceOptions options, size_t offset) override;
      std::shared_ptr<Indium::Texture> newTexture(const Indium::TextureDescriptor &descriptor, size_t offset) override;

      const GpuMemory &memory() const { return *_memory; }
      /* gives an automatic heap's range at OFFSET back (GpuMemory) */
      void release(size_t offset);

   private:
      /* a range of SIZE: at ALIGN where it fits (automatic), or at OFFSET
       * (placement); null when it cannot be had */
      std::unique_ptr<GpuMemory> place(size_t size, size_t align, size_t offset, const char *method);
      bool optionsMatch(Indium::ResourceOptions options, const char *method) const;
      /* OPTIONS with the heap's hazard tracking mode, which its resources have */
      Indium::ResourceOptions resourceOptions(Indium::ResourceOptions options) const;
      std::shared_ptr<Indium::Buffer> buffer(size_t length, Indium::ResourceOptions options, size_t offset, bool placed);
      std::shared_ptr<Indium::Texture> texture(const Indium::TextureDescriptor &descriptor, size_t offset, bool placed);

      std::shared_ptr<Device> _device;
      Indium::HeapDescriptor _descriptor;
      std::unique_ptr<GpuMemory> _memory;
      mutable std::mutex _mutex;
      std::map<size_t, size_t> _used; /* automatic: offset -> size */
      size_t _usedSize = 0;
   };

   /* Commands a kernel encodes (render_command): agx_metal_icb_command_size()
    * bytes each, zero when empty, in CPU-mapped memory; executed by a render
    * pass (agx_metal_pass_execute). Only draws, inheriting the encoder's
    * pipeline state and buffers. */
   class IndirectCommandBuffer : public Indium::IndirectCommandBuffer {
   public:
      IndirectCommandBuffer(std::shared_ptr<Device> device, std::unique_ptr<GpuMemory> memory,
                            size_t count);
      ~IndirectCommandBuffer() override;

      std::shared_ptr<Indium::Device> device() override;
      size_t allocatedSize() override;
      size_t size() const override;
      void reset(Indium::Range<size_t> range) override;

      /* the first command's GPU address */
      uint64_t va() const { return _memory->va(); }

   private:
      std::shared_ptr<Device> _device;
      std::unique_ptr<GpuMemory> _memory;
      size_t _count;
   };

   /* an argument buffer's encoder, laid out from a function's metadata
    * (agx_metal_argument_layout) */
   class ArgumentEncoder : public Indium::ArgumentEncoder {
   public:
      ArgumentEncoder(std::shared_ptr<Device> device, struct agx_metal_argument_layout *layout);
      ~ArgumentEncoder() override;

      std::shared_ptr<Indium::Device> device() override;
      size_t encodedLength() const override;
      size_t alignment() const override;
      void setArgumentBuffer(const std::shared_ptr<Indium::Buffer> &buffer, size_t offset) override;
      void setIndirectCommandBuffer(const std::shared_ptr<Indium::IndirectCommandBuffer> &indirectCommandBuffer, size_t index) override;

   private:
      std::shared_ptr<Device> _device;
      struct agx_metal_argument_layout *_layout;
      std::shared_ptr<Buffer> _buffer;
      size_t _offset = 0;
   };

   /* a compiled function, shared by the pipelines made of it */
   struct CompiledShader {
      struct agx_metal_shader *shader = nullptr;
      ~CompiledShader() { agx_metal_shader_free(shader); }
   };

   class Library;

   class Function : public Indium::Function {
   public:
      Function(std::shared_ptr<Device> device, std::shared_ptr<Library> library, unsigned index,
               const std::string &name, Indium::FunctionType type,
               std::shared_ptr<CompiledShader> compiled, const std::string &error);

      std::shared_ptr<Indium::Device> device() override;
      Indium::FunctionType functionType() const override;
      const std::vector<Indium::ArgumentInfo> &argumentInfo() const override;
      const std::vector<Indium::FunctionConstantInfo> &functionConstants() const override;
      std::shared_ptr<Indium::ArgumentEncoder> newArgumentEncoder(size_t bufferIndex) override;

      const std::shared_ptr<CompiledShader> &compiled() const { return _compiled; }
      const std::string &compileError() const { return _error; }
      /* tracing: the AIR module written to /tmp/indium-trace/TAG.bc */
      void traceBitcode(const std::string &tag) const;
      /* the function compiled for a raster sample count (a fragment
       * function's code depends on it, agx_metal_compile); null with *error */
      std::shared_ptr<CompiledShader> compiledFor(unsigned samples, std::string *error);

   private:
      std::shared_ptr<Device> _device;
      /* the library holds the bytes the bitcode is in */
      std::shared_ptr<Library> _library;
      unsigned _index;
      Indium::FunctionType _type;
      std::shared_ptr<CompiledShader> _compiled;
      std::string _error;
      /* the reflection, read from the module on first use */
      mutable std::once_flag _argumentsOnce;
      mutable std::vector<Indium::ArgumentInfo> _arguments;
      std::vector<Indium::FunctionConstantInfo> _constants;
   };

   class Library : public Indium::Library, public std::enable_shared_from_this<Library> {
   public:
      Library(std::shared_ptr<Device> device, std::vector<uint8_t> bytes,
              struct agx_metal_library *parsed);
      ~Library() override;

      std::shared_ptr<Indium::Function> newFunction(const std::string &name) override;
      std::shared_ptr<Indium::Function> newFunction(const std::string &name, const Indium::FunctionConstantValues &values, std::string *errorMessage) override;
      std::shared_ptr<Indium::Device> device() override;
      std::vector<std::string> functionNames() const override;

      /* a function's compile, done once per library and sample count */
      struct Compiled {
         std::shared_ptr<CompiledShader> shader; /* null when it failed */
         enum agx_metal_stage stage = AGX_METAL_STAGE_OTHER;
         std::string error;
      };
      Compiled compile(unsigned index, unsigned samples = 1);
      /* function INDEX's AIR module, in the library's bytes */
      void bitcode(unsigned index, const void **bitcode, size_t *size) const;

   private:
      std::shared_ptr<Device> _device;
      std::vector<uint8_t> _bytes;
      struct agx_metal_library *_parsed;
      std::mutex _compiledMutex;
      std::vector<std::unique_ptr<Compiled>> _compiled; /* by function index, one sample */
      /* fragment functions at 2, 4 or 8 samples, by (index, samples) */
      std::map<std::pair<unsigned, unsigned>, Compiled> _variants;
   };

   class ComputePipelineState : public Indium::ComputePipelineState {
   public:
      ComputePipelineState(std::shared_ptr<Device> device, std::shared_ptr<CompiledShader> compiled,
                           const struct agx_metal_kernel &kernel, size_t maxTotalThreads,
                           Indium::Size requiredThreads, std::string name);
      ~ComputePipelineState() override;

      std::shared_ptr<Indium::Device> device() override;
      size_t imageblockMemoryLength(Indium::Size dimensions) override;
      std::shared_ptr<Indium::FunctionHandle> functionHandle(std::shared_ptr<Indium::Function> function) override;
      std::shared_ptr<Indium::ComputePipelineState> newComputePipelineState(const std::vector<std::shared_ptr<Indium::Function>> &functions) override;
      std::shared_ptr<Indium::VisibleFunctionTable> newVisibleFunctionTable(const Indium::VisibleFunctionTableDescriptor &descriptor) override;
      std::shared_ptr<Indium::IntersectionFunctionTable> newIntersectionFunctionTable(const Indium::IntersectionFunctionTableDescriptor &descriptor) override;

      const struct agx_metal_kernel &kernel() const { return _kernel; }
      const std::string &name() const { return _name; }

   private:
      std::shared_ptr<Device> _device;
      std::shared_ptr<CompiledShader> _compiled;
      struct agx_metal_kernel _kernel;
      std::string _name;
   };

   /* One encoder's work, ready to submit: a compute encoder's CDM stream, or
    * a render encoder's pass (its render command), and what the GPU reads
    * while it runs. */
   struct EncodedStream {
      std::unique_ptr<GpuMemory> cdm, tables, programs;
      uint64_t base_va = 0, end_va = 0;
      std::vector<struct agx_metal_compute_resources> resources;
      /* a render pass: the command (agx_metal_pass_end) and the memory its
       * state lives in */
      bool render = false;
      struct agx_metal_command command {};
      std::vector<std::unique_ptr<GpuMemory>> memory;
      /* buffers, pipelines and setBytes memory the dispatches use */
      std::vector<std::shared_ptr<void>> retained;
      ~EncodedStream() { agx_metal_command_fini(&command); }
   };

   /* an encoder a command buffer can end when the next one starts or it
    * commits */
   class ActiveEncoder {
   public:
      virtual ~ActiveEncoder() = default;
      virtual void finish() = 0;
   };

   class CommandQueue : public Indium::CommandQueue, public std::enable_shared_from_this<CommandQueue> {
   public:
      CommandQueue(std::shared_ptr<Device> device, uint32_t queueId);
      ~CommandQueue() override;

      std::shared_ptr<Indium::CommandBuffer> commandBuffer() override;
      std::shared_ptr<Indium::Device> device() override;

      void enqueue(std::shared_ptr<CommandBuffer> buffer);
      void commit(std::shared_ptr<CommandBuffer> buffer);
      uint32_t queueId() const { return _queueId; }

   private:
      struct Worker {
         std::mutex mutex;
         std::condition_variable condition;
         std::deque<std::shared_ptr<CommandBuffer>> pending;
         bool stop = false;
         /* the submitter: a command buffer that waits for or signals an
          * event is submitted from here (it may block), and every one
          * after it on the queue while any is (submission order) */
         std::deque<std::shared_ptr<CommandBuffer>> deferred;
         bool submitting = false;
         std::condition_variable deferredCondition;
      };
      static void run(std::shared_ptr<Worker> worker);
      static void runSubmitter(std::shared_ptr<Worker> worker);
      void submitReady(std::unique_lock<std::mutex> &lock);

      std::shared_ptr<Device> _device;
      uint32_t _queueId;
      /* enqueued, in order, not yet submitted */
      std::mutex _orderMutex;
      std::deque<std::shared_ptr<CommandBuffer>> _enqueued;
      std::shared_ptr<Worker> _worker;
      std::thread _thread, _submitter;
   };

   /* MTLEvent: a value command buffers raise when the work before the
    * signal is done and wait for before the work after the wait is
    * submitted (CommandBuffer::submit), on the CPU */
   class Event : public Indium::Event {
   public:
      explicit Event(std::shared_ptr<Device> device) : _device(std::move(device)) {}
      std::shared_ptr<Indium::Device> device() override;
      void signal(uint64_t value);
      void wait(uint64_t value);

   private:
      std::shared_ptr<Device> _device;
      std::mutex _mutex;
      std::condition_variable _condition;
      uint64_t _value = 0;
   };

   class ComputeCommandEncoder;

   class CommandBuffer : public Indium::CommandBuffer, public std::enable_shared_from_this<CommandBuffer> {
   public:
      CommandBuffer(std::shared_ptr<Device> device, std::shared_ptr<CommandQueue> queue);
      ~CommandBuffer() override;

      std::shared_ptr<Indium::RenderCommandEncoder> renderCommandEncoder(const Indium::RenderPassDescriptor &descriptor) override;
      std::shared_ptr<Indium::ParallelRenderCommandEncoder> parallelRenderCommandEncoder(const Indium::RenderPassDescriptor &descriptor) override;
      std::shared_ptr<Indium::BlitCommandEncoder> blitCommandEncoder() override;
      std::shared_ptr<Indium::BlitCommandEncoder> blitCommandEncoder(const Indium::BlitPassDescriptor &descriptor) override;
      std::shared_ptr<Indium::ComputeCommandEncoder> computeCommandEncoder() override;
      std::shared_ptr<Indium::ComputeCommandEncoder> computeCommandEncoder(const Indium::ComputePassDescriptor &descriptor) override;
      std::shared_ptr<Indium::ComputeCommandEncoder> computeCommandEncoder(Indium::DispatchType dispatchType) override;
      void encodeSignalEvent(const std::shared_ptr<Indium::Event> &event, uint64_t value) override;
      void encodeWaitForEvent(const std::shared_ptr<Indium::Event> &event, uint64_t value) override;
      void enqueue() override;
      void commit() override;
      void presentDrawable(std::shared_ptr<Indium::Drawable> drawable) override;
      void addScheduledHandler(Handler handler) override;
      void addCompletedHandler(Handler handler) override;
      void waitUntilCompleted() override;
      std::shared_ptr<Indium::CommandQueue> commandQueue() override;
      std::shared_ptr<Indium::Device> device() override;
      void waitUntilScheduled() override;

      /* from the encoders */
      void encoderEnded(ActiveEncoder *encoder, std::unique_ptr<EncodedStream> stream);
      /* setBytes memory: SIZE bytes at 64, alive until completion */
      bool upload(const void *data, size_t size, uint64_t *va);

      /* from the queue */
      bool markEnqueued();
      bool committed() const { return _committed.load(); }
      /* whether it signals or waits for an event: submitted by the queue's
       * submitter thread, as submit() may then block */
      bool hasEvents() const { return !_events.empty(); }
      void submit();
      void complete();

   private:
      void endActiveEncoder();
      void runHandlers(std::vector<Handler> &handlers);
      /* streams [FIRST, END) in one submission; its syncobj replaces
       * _syncobj (the queue runs them in order). False when it failed. */
      bool submitStreams(size_t first, size_t end);

      /* an encodeSignalEvent / encodeWaitForEvent between the streams:
       * before stream AT */
      struct EventPoint {
         size_t at;
         bool signal;
         std::shared_ptr<Event> event;
         uint64_t value;
      };
      std::vector<EventPoint> _events;

      std::shared_ptr<Device> _device;
      std::shared_ptr<CommandQueue> _queue;

      /* encoding (the application's thread) */
      ActiveEncoder *_active = nullptr;
      std::vector<std::unique_ptr<EncodedStream>> _streams;
      std::vector<std::unique_ptr<GpuMemory>> _uploads;
      size_t _uploadUsed = 0;

      std::atomic<bool> _enqueued {false};
      std::atomic<bool> _committed {false};
      uint32_t _syncobj = 0;

      std::mutex _mutex;
      std::condition_variable _condition;
      bool _scheduled = false;
      bool _scheduledHandlersRun = false;
      bool _completed = false;
      std::vector<Handler> _scheduledHandlers;
      std::vector<Handler> _completedHandlers;
      /* presented once the GPU work is done (complete()) */
      std::vector<std::shared_ptr<Indium::Drawable>> _drawables;
   };

   class ComputeCommandEncoder : public Indium::ComputeCommandEncoder, public ActiveEncoder {
   public:
      ComputeCommandEncoder(std::shared_ptr<Device> device, std::shared_ptr<CommandBuffer> commandBuffer,
                            Indium::DispatchType dispatchType);
      ~ComputeCommandEncoder() override;

      void endEncoding() override;
      void setComputePipelineState(std::shared_ptr<Indium::ComputePipelineState> state) override;
      void setBuffer(std::shared_ptr<Indium::Buffer> buffer, size_t offset, size_t index) override;
      void setBuffers(const std::vector<std::shared_ptr<Indium::Buffer>> &buffers, const std::vector<size_t> &offsets, Indium::Range<size_t> range) override;
      void setBufferOffset(size_t offset, size_t index) override;
      void setBytes(const void *bytes, size_t length, size_t index) override;
      void setSamplerState(std::shared_ptr<Indium::SamplerState> state, size_t index) override;
      void setSamplerState(std::shared_ptr<Indium::SamplerState> state, float lodMinClamp, float lodMaxClamp, size_t index) override;
      void setSamplerStates(const std::vector<std::shared_ptr<Indium::SamplerState>> &states, Indium::Range<size_t> range) override;
      void setSamplerStates(const std::vector<std::shared_ptr<Indium::SamplerState>> &states, const std::vector<float> &lodMinClamps, const std::vector<float> &lodMaxClamps, Indium::Range<size_t> range) override;
      void setTexture(std::shared_ptr<Indium::Texture> texture, size_t index) override;
      void setTextures(const std::vector<std::shared_ptr<Indium::Texture>> &textures, Indium::Range<size_t> range) override;
      void setThreadgroupMemoryLength(size_t length, size_t index) override;
      void sampleCounters(const std::shared_ptr<Indium::CounterSampleBuffer> &sampleBuffer, size_t sampleIndex, bool barrier) override;
      void dispatchThreadgroups(Indium::Size threadgroupsPerGrid, Indium::Size threadsPerThreadgroup) override;
      void dispatchThreads(Indium::Size threadsPerGrid, Indium::Size threadsPerThreadgroup) override;
      void dispatchThreadgroups(const std::shared_ptr<Indium::Buffer> &indirectBuffer, size_t indirectBufferOffset, Indium::Size threadsPerThreadgroup) override;
      void setImageblockSize(size_t width, size_t height) override;
      void useResource(std::shared_ptr<Indium::Resource> resource, Indium::ResourceUsage usage) override;
      void useResources(const std::vector<std::shared_ptr<Indium::Resource>> &resources, Indium::ResourceUsage usage) override;
      void useHeap(const std::shared_ptr<Indium::Heap> &heap) override;
      void useHeaps(const std::vector<std::shared_ptr<Indium::Heap>> &heaps) override;
      void memoryBarrier(Indium::BarrierScope scope) override;
      void memoryBarrier(const std::vector<std::shared_ptr<Indium::Resource>> &resources) override;
      void setStageInRegion(Indium::Region region) override;
      Indium::DispatchType dispatchType() override;
      void updateFence(const std::shared_ptr<Indium::Fence> &fence) override;
      void waitForFence(const std::shared_ptr<Indium::Fence> &fence) override;

      /* the command buffer ends an encoder left active */
      void finish() override;

   private:
      struct Dispatch {
         std::shared_ptr<ComputePipelineState> pipeline;
         std::vector<uint8_t> table; /* the table's bound slots (_tableUsed bytes) */
         uint32_t grid[3];
         uint32_t threads[3];
         bool inThreadgroups;
         /* an indirect dispatch's arguments (GPU address), or 0 */
         uint64_t indirect;
      };
      /* INDIRECT: the GPU address of an indirect dispatch's threadgroup
       * counts (GRID is then unused), or 0 */
      void record(Indium::Size grid, Indium::Size threads, bool inThreadgroups, const char *method,
                  uint64_t indirect = 0);
      void bindAddress(size_t index, uint64_t va, uint64_t length);
      /* SIZE bytes of the table at OFFSET (a record), extending what the
       * dispatches snapshot */
      void writeTable(unsigned offset, const void *data, size_t size);

      std::shared_ptr<Device> _device;
      std::shared_ptr<CommandBuffer> _commandBuffer;
      Indium::DispatchType _dispatchType;
      bool _ended = false;

      std::shared_ptr<ComputePipelineState> _pipeline;
      /* the table's buffer, constant, texture and sampler slots, as the next
       * dispatch sees them; a dispatch copies the first _tableUsed bytes, the
       * rest of its table is zero (texture heap entry 0, the null texture;
       * sampler heap entry 0, the texel-fetch sampler) */
      std::vector<uint8_t> _table;
      size_t _tableUsed;
      std::vector<std::shared_ptr<Buffer>> _buffers;
      std::vector<size_t> _offsets;
      std::vector<std::shared_ptr<Texture>> _textures;
      std::vector<std::shared_ptr<SamplerState>> _samplers;
      std::vector<Dispatch> _dispatches;
      std::vector<std::shared_ptr<void>> _retained;
   };

   /* -- rendering (render.cpp) ------------------------------------------- */

   std::shared_ptr<Indium::RenderPipelineState>
   createRenderPipeline(std::shared_ptr<Device> device, const Indium::RenderPipelineDescriptor &descriptor);

   class RenderPipelineState : public Indium::RenderPipelineState {
   public:
      RenderPipelineState(std::shared_ptr<Device> device, std::shared_ptr<CompiledShader> vs,
                          std::shared_ptr<CompiledShader> fs,
                          struct agx_metal_render_pipeline *pipeline);
      ~RenderPipelineState() override;

      std::shared_ptr<Indium::Device> device() override;
      const struct agx_metal_render_pipeline *agx() const { return _pipeline; }
      /* the descriptor's inputPrimitiveTopology: the class of the primitives
       * an indirect command buffer's draws give it */
      void setInputPrimitiveTopology(Indium::PrimitiveTopologyClass c) { _topology = c; }
      Indium::PrimitiveTopologyClass inputPrimitiveTopology() const { return _topology; }

   private:
      std::shared_ptr<Device> _device;
      std::shared_ptr<CompiledShader> _vs, _fs;
      struct agx_metal_render_pipeline *_pipeline;
      Indium::PrimitiveTopologyClass _topology = Indium::PrimitiveTopologyClass::Unspecified;
   };

   class DepthStencilState : public Indium::DepthStencilState {
   public:
      DepthStencilState(std::shared_ptr<Device> device, const Indium::DepthStencilDescriptor &descriptor);
      std::shared_ptr<Indium::Device> device() override;
      const Indium::DepthStencilDescriptor &descriptor() const { return _descriptor; }

   private:
      std::shared_ptr<Device> _device;
      Indium::DepthStencilDescriptor _descriptor;
   };

   /* blit.cpp: copies and mipmaps as libagx kernel launches in one CDM
    * stream (agx_metal_blit.h) */
   class BlitCommandEncoder : public Indium::BlitCommandEncoder, public ActiveEncoder {
   public:
      BlitCommandEncoder(std::shared_ptr<Device> device, std::shared_ptr<CommandBuffer> commandBuffer);
      ~BlitCommandEncoder() override;
      bool init();
      /* whether a command was refused (its work is then dropped) */
      bool failed() const { return _failed; }

      void endEncoding() override;
      void copy(const std::shared_ptr<Indium::Buffer> &source, size_t sourceOffset, const std::shared_ptr<Indium::Buffer> &destination, size_t destinationOffset, size_t size) override;
      void copy(const std::shared_ptr<Indium::Buffer> &source, size_t sourceOffset, size_t sourceBytesPerRow, size_t sourceBytesPerImage, Indium::Size sourceSize, const std::shared_ptr<Indium::Texture> &destination, size_t destinationSlice, size_t destinationLevel, Indium::Origin destinationOrigin, Indium::BlitOption options) override;
      void copy(const std::shared_ptr<Indium::Texture> &source, size_t sourceSlice, size_t sourceLevel, Indium::Origin sourceOrigin, Indium::Size sourceSize, const std::shared_ptr<Indium::Buffer> &destination, size_t destinationOffset, size_t destinationBytesPerRow, size_t destinationBytesPerImage, Indium::BlitOption options) override;
      void copy(const std::shared_ptr<Indium::Texture> &source, const std::shared_ptr<Indium::Texture> &destination) override;
      void copy(const std::shared_ptr<Indium::Texture> &source, size_t sourceSlice, size_t sourceLevel, const std::shared_ptr<Indium::Texture> &destination, size_t destinationSlice, size_t destinationLevel, size_t sliceCount, size_t levelCount) override;
      void copy(const std::shared_ptr<Indium::Texture> &source, size_t sourceSlice, size_t sourceLevel, Indium::Origin sourceOrigin, Indium::Size sourceSize, const std::shared_ptr<Indium::Texture> &destination, size_t destinationSlice, size_t destinationLevel, Indium::Origin destinationOrigin) override;
      void fillBuffer(const std::shared_ptr<Indium::Buffer> &buffer, Indium::Range<size_t> range, uint8_t value) override;
      void generateMipmapsForTexture(const std::shared_ptr<Indium::Texture> &texture) override;
      void synchronize(const std::shared_ptr<Indium::Buffer> &buffer) override;
      void synchronize(const std::shared_ptr<Indium::Texture> &texture) override;
      void sampleCounters(const std::shared_ptr<Indium::CounterSampleBuffer> &sampleBuffer, size_t sampleIndex, bool barrier) override;
      void updateFence(const std::shared_ptr<Indium::Fence> &fence) override;
      void waitForFence(const std::shared_ptr<Indium::Fence> &fence) override;

      void finish() override;
      uint64_t alloc(enum agx_metal_mem_kind kind, size_t size, unsigned align, void **cpu);

   private:
      /* a texture of this device with its layout, or null (logged) */
      std::shared_ptr<Texture> texture(const std::shared_ptr<Indium::Texture> &t, const char *method);
      std::shared_ptr<Buffer> buffer(const std::shared_ptr<Indium::Buffer> &b, const char *method);
      /* a WIDTH x HEIGHT region at (X, Y) of LEVEL and SLICE inside the texture */
      bool inside(const Texture &t, size_t slice, size_t level, Indium::Origin origin, Indium::Size size,
                  const char *method);
      void check(bool ok, const char *method, const char *why);

      std::shared_ptr<Device> _device;
      std::shared_ptr<CommandBuffer> _commandBuffer;
      struct agx_metal_blit *_blit = nullptr;
      bool _ended = false;
      bool _failed = false;
      std::vector<std::unique_ptr<GpuMemory>> _blocks[3];
      size_t _used[3] = {};
      struct agx_metal_allocator _allocator {};
      std::vector<std::shared_ptr<void>> _retained;
   };

   class RenderCommandEncoder : public Indium::RenderCommandEncoder, public ActiveEncoder {
   public:
      RenderCommandEncoder(std::shared_ptr<Device> device, std::shared_ptr<CommandBuffer> commandBuffer,
                           const Indium::RenderPassDescriptor &descriptor);
      ~RenderCommandEncoder() override;
      /* the pass's attachments; false (logged) when they are not handled */
      bool init();

      void endEncoding() override;
      void finish() override;

      void sampleCounters(const std::shared_ptr<Indium::CounterSampleBuffer> &sampleBuffer, size_t sampleIndex, bool barrier) override;
      void setRenderPipelineState(const std::shared_ptr<Indium::RenderPipelineState> &renderPipelineState) override;
      void setFrontFacingWinding(Indium::Winding frontFaceWinding) override;
      void setCullMode(Indium::CullMode cullMode) override;
      void setDepthBias(float depthBias, float slopeScale, float clamp) override;
      void setDepthClipMode(Indium::DepthClipMode depthClipMode) override;
      void setViewport(const Indium::Viewport &viewport) override;
      void setViewports(const Indium::Viewport *viewports, size_t count) override;
      void setViewports(const std::vector<Indium::Viewport> &viewports) override;
      void setScissorRect(const Indium::ScissorRect &scissorRect) override;
      void setScissorRects(const Indium::ScissorRect *scissorRects, size_t count) override;
      void setScissorRects(const std::vector<Indium::ScissorRect> &scissorRects) override;
      void setBlendColor(float red, float green, float blue, float alpha) override;
      void setDepthStencilState(const std::shared_ptr<Indium::DepthStencilState> &state) override;
      void setTriangleFillMode(Indium::TriangleFillMode triangleFillMode) override;
      void setStencilReferenceValue(uint32_t value) override;
      void setStencilReferenceValue(uint32_t front, uint32_t back) override;
      void setColorStoreAction(Indium::StoreAction storeAction, size_t colorAttachmentIndex) override;
      void setColorStoreActionOptions(Indium::StoreActionOptions options, size_t colorAttachmentIndex) override;
      void setDepthStoreAction(Indium::StoreAction storeAction) override;
      void setDepthStoreActionOptions(Indium::StoreActionOptions options) override;
      void setStencilStoreAction(Indium::StoreAction storeAction) override;
      void setStencilStoreActionOptions(Indium::StoreActionOptions options) override;
      void setVisibilityResultMode(Indium::VisibilityResultMode mode, size_t offset) override;
      void drawPrimitives(Indium::PrimitiveType primitiveType, size_t vertexStart, size_t vertexCount, size_t instanceCount, size_t baseInstance) override;
      void drawPrimitives(Indium::PrimitiveType primitiveType, size_t vertexStart, size_t vertexCount, size_t instanceCount) override;
      void drawPrimitives(Indium::PrimitiveType primitiveType, size_t vertexStart, size_t vertexCount) override;
      void drawIndexedPrimitives(Indium::PrimitiveType primitiveType, size_t indexCount, Indium::IndexType indexType, const std::shared_ptr<Indium::Buffer> &indexBuffer, size_t indexBufferOffset, size_t instanceCount, int64_t baseVertex, size_t baseInstance) override;
      void drawIndexedPrimitives(Indium::PrimitiveType primitiveType, size_t indexCount, Indium::IndexType indexType, const std::shared_ptr<Indium::Buffer> &indexBuffer, size_t indexBufferOffset, size_t instanceCount) override;
      void drawIndexedPrimitives(Indium::PrimitiveType primitiveType, size_t indexCount, Indium::IndexType indexType, const std::shared_ptr<Indium::Buffer> &indexBuffer, size_t indexBufferOffset) override;
      void drawPrimitives(Indium::PrimitiveType primitiveType, const std::shared_ptr<Indium::Buffer> &indirectBuffer, size_t indirectBufferOffset) override;
      void drawIndexedPrimitives(Indium::PrimitiveType primitiveType, Indium::IndexType indexType, const std::shared_ptr<Indium::Buffer> &indexBuffer, size_t indexBufferOffset, const std::shared_ptr<Indium::Buffer> &indirectBuffer, size_t indirectBufferOffset) override;
      void executeCommandsInBuffer(const std::shared_ptr<Indium::IndirectCommandBuffer> &indirectCommandBuffer, Indium::Range<size_t> range) override;
      void executeCommandsInBuffer(const std::shared_ptr<Indium::IndirectCommandBuffer> &indirectCommandBuffer, const std::shared_ptr<Indium::Buffer> &indirectRangeBuffer, size_t indirectRangeBufferOffset) override;
      void setVertexBytes(const void *bytes, size_t length, size_t index) override;
      void setVertexBuffer(const std::shared_ptr<Indium::Buffer> &buffer, size_t offset, size_t index) override;
      void setVertexBuffers(const std::vector<std::shared_ptr<Indium::Buffer>> &buffers, const std::vector<size_t> &offsets, Indium::Range<size_t> range) override;
      void setVertexBufferOffset(size_t offset, size_t index) override;
      void setVertexSamplerState(const std::shared_ptr<Indium::SamplerState> &state, size_t index) override;
      void setVertexSamplerState(const std::shared_ptr<Indium::SamplerState> &state, float lodMinClamp, float lodMaxClamp, size_t index) override;
      void setVertexSamplerStates(const std::vector<std::shared_ptr<Indium::SamplerState>> &states, Indium::Range<size_t> range) override;
      void setVertexSamplerStates(const std::vector<std::shared_ptr<Indium::SamplerState>> &states, const std::vector<float> &lodMinClamps, const std::vector<float> &lodMaxClamps, Indium::Range<size_t> range) override;
      void setVertexTexture(const std::shared_ptr<Indium::Texture> &texture, size_t index) override;
      void setVertexTextures(const std::vector<std::shared_ptr<Indium::Texture>> &textures, Indium::Range<size_t> range) override;
      void setFragmentBytes(const void *bytes, size_t length, size_t index) override;
      void setFragmentBuffer(const std::shared_ptr<Indium::Buffer> &buffer, size_t offset, size_t index) override;
      void setFragmentBuffers(const std::vector<std::shared_ptr<Indium::Buffer>> &buffers, const std::vector<size_t> &offsets, Indium::Range<size_t> range) override;
      void setFragmentBufferOffset(size_t offset, size_t index) override;
      void setFragmentSamplerState(const std::shared_ptr<Indium::SamplerState> &state, size_t index) override;
      void setFragmentSamplerState(const std::shared_ptr<Indium::SamplerState> &state, float lodMinClamp, float lodMaxClamp, size_t index) override;
      void setFragmentSamplerStates(const std::vector<std::shared_ptr<Indium::SamplerState>> &states, Indium::Range<size_t> range) override;
      void setFragmentSamplerStates(const std::vector<std::shared_ptr<Indium::SamplerState>> &states, const std::vector<float> &lodMinClamps, const std::vector<float> &lodMaxClamps, Indium::Range<size_t> range) override;
      void setFragmentTexture(const std::shared_ptr<Indium::Texture> &texture, size_t index) override;
      void setFragmentTextures(std::vector<std::shared_ptr<Indium::Texture>> &textures, Indium::Range<size_t> range) override;
      void useResource(std::shared_ptr<Indium::Resource> resource, Indium::ResourceUsage usage, Indium::RenderStages stages) override;
      void useResources(const std::vector<std::shared_ptr<Indium::Resource>> &resources, Indium::ResourceUsage usage, Indium::RenderStages stages) override;
      void useResource(std::shared_ptr<Indium::Resource> resource, Indium::ResourceUsage usage) override;
      void useResources(const std::vector<std::shared_ptr<Indium::Resource>> &resources, Indium::ResourceUsage usage) override;
      void useHeap(const std::shared_ptr<Indium::Heap> &heap) override;
      void useHeap(const std::shared_ptr<Indium::Heap> &heap, Indium::RenderStages stages) override;
      void useHeaps(const std::vector<std::shared_ptr<Indium::Heap>> &heaps) override;
      void useHeaps(const std::vector<std::shared_ptr<Indium::Heap>> &heaps, Indium::RenderStages stages) override;
      void memoryBarrier(Indium::BarrierScope scope, Indium::RenderStages after, Indium::RenderStages before) override;
      void updateFence(const std::shared_ptr<Indium::Fence> &fence, Indium::RenderStages after) override;
      void waitForFence(const std::shared_ptr<Indium::Fence> &fence, Indium::RenderStages before) override;

      /* the pass's memory (agx_metal_allocator): grows by blocks */
      uint64_t alloc(enum agx_metal_mem_kind kind, size_t size, unsigned align, void **cpu);

   private:
      /* one stage's bindings: the argument table's slots as the next draw
       * sees them, and the objects they name */
      struct Stage {
         std::vector<uint8_t> table;
         std::vector<std::shared_ptr<Buffer>> buffers;
         std::vector<size_t> offsets;
         std::vector<std::shared_ptr<Texture>> textures;
         std::vector<std::shared_ptr<SamplerState>> samplers;
      };
      void bindBuffer(Stage &stage, const std::shared_ptr<Indium::Buffer> &buffer, size_t offset, size_t index);
      void bindBytes(Stage &stage, const void *bytes, size_t length, size_t index);
      void bindTexture(Stage &stage, const std::shared_ptr<Indium::Texture> &texture, size_t index);
      void bindSampler(Stage &stage, const std::shared_ptr<Indium::SamplerState> &state, size_t index);
      /* one draw, or with COMMANDS (an indirect command buffer's first
       * command) its commands FIRST.. FIRST + COUNT - 1, limited by the GPU's
       * RANGE when nonzero (agx_metal_pass_execute) */
      void draw(struct agx_metal_draw &d, const char *method, uint64_t commands = 0,
                uint32_t first = 0, uint32_t count = 0, uint64_t range = 0);
      void executeCommands(const std::shared_ptr<Indium::IndirectCommandBuffer> &icb, uint32_t first,
                           uint32_t count, uint64_t range, const char *method);
      uint64_t indirectArguments(const std::shared_ptr<Indium::Buffer> &indirectBuffer, size_t offset,
                                 size_t size, const char *method);

      std::shared_ptr<Device> _device;
      std::shared_ptr<CommandBuffer> _commandBuffer;
      Indium::RenderPassDescriptor _descriptor;
      bool _ended = false;
      bool _failed = false;

      struct Block {
         std::unique_ptr<GpuMemory> memory;
         size_t used = 0;
      };
      std::vector<Block> _blocks[3];
      std::vector<std::unique_ptr<GpuMemory>> _allMemory;
      struct agx_metal_allocator _allocator {};
      struct agx_metal_pass *_pass = nullptr;
      std::vector<std::shared_ptr<void>> _retained;

      std::shared_ptr<RenderPipelineState> _pipeline;
      Stage _vertex, _fragment;
      Indium::Viewport _viewport {};
      Indium::ScissorRect _scissor {};
      bool _scissorSet = false;
      Indium::CullMode _cull = Indium::CullMode::None;
      Indium::Winding _winding = Indium::Winding::Clockwise;
      Indium::TriangleFillMode _fill = Indium::TriangleFillMode::Fill;
      float _blendColor[4] = {0, 0, 0, 0}; /* Metal's default */
      uint32_t _stencilReference[2] = {0, 0}; /* front, back */
      std::shared_ptr<DepthStencilState> _depthStencil;
      /* the pass's visibilityResultBuffer, the mode and slot draws count
       * into (setVisibilityResultMode), and every slot the pass names,
       * which are zeroed before it runs */
      std::shared_ptr<Buffer> _visibilityBuffer;
      enum agx_metal_visibility _visibility = AGX_METAL_VISIBILITY_NONE;
      uint32_t _visibilitySlot = 0;
      std::vector<uint32_t> _visibilitySlots;
      bool zeroVisibilitySlots();
      /* tracing: the binding calls the encoder took */
      unsigned _traceBinds = 0;
   };
};
