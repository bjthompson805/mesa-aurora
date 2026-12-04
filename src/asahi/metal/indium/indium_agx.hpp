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
 * compute encoders. Everything else fails loudly: it returns nullptr, false
 * or nothing and says "indium-agx: <method> not implemented yet" on stderr,
 * once per method.
 */

#pragma once

#include <indium/indium.hpp>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "../agx_metal_runtime.h"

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

   class Device;
   class CommandQueue;
   class CommandBuffer;

   /* A BO the GPU may use until the command buffer that holds it completes. */
   class GpuMemory {
   public:
      GpuMemory(std::shared_ptr<Device> device, size_t size, unsigned align,
                unsigned flags, const char *label);
      ~GpuMemory();
      GpuMemory(const GpuMemory &) = delete;
      GpuMemory &operator=(const GpuMemory &) = delete;

      bool valid() const { return _bo.bo != nullptr; }
      void *map() const { return _bo.map; }
      uint64_t va() const { return _bo.va; }
      size_t size() const { return _bo.size; }

   private:
      std::shared_ptr<Device> _device;
      struct agx_metal_bo _bo;
   };

   class Device : public Indium::Device, public std::enable_shared_from_this<Device> {
   public:
      Device(struct agx_device *dev);
      ~Device() override;

      struct agx_device *agx() const { return _dev; }
      /* buffer memory accounting */
      void allocated(size_t bytes);
      void released(size_t bytes);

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

   /* a compiled function, shared by the pipelines made of it */
   struct CompiledShader {
      struct agx_metal_shader *shader = nullptr;
      ~CompiledShader() { agx_metal_shader_free(shader); }
   };

   class Library;

   class Function : public Indium::Function {
   public:
      Function(std::shared_ptr<Device> device, std::shared_ptr<Library> library,
               const std::string &name, Indium::FunctionType type,
               std::shared_ptr<CompiledShader> compiled, const std::string &error);

      std::shared_ptr<Indium::Device> device() override;
      Indium::FunctionType functionType() const override;
      const std::vector<Indium::ArgumentInfo> &argumentInfo() const override;
      const std::vector<Indium::FunctionConstantInfo> &functionConstants() const override;

      const std::shared_ptr<CompiledShader> &compiled() const { return _compiled; }
      const std::string &compileError() const { return _error; }

   private:
      std::shared_ptr<Device> _device;
      /* the library holds the bytes the bitcode is in */
      std::shared_ptr<Library> _library;
      Indium::FunctionType _type;
      std::shared_ptr<CompiledShader> _compiled;
      std::string _error;
      std::vector<Indium::ArgumentInfo> _arguments;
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

   private:
      /* a function's compile, done once per library */
      struct Compiled {
         std::shared_ptr<CompiledShader> shader; /* null when it failed */
         enum agx_metal_stage stage = AGX_METAL_STAGE_OTHER;
         std::string error;
      };
      Compiled compile(unsigned index);

      std::shared_ptr<Device> _device;
      std::vector<uint8_t> _bytes;
      struct agx_metal_library *_parsed;
      std::mutex _compiledMutex;
      std::vector<std::unique_ptr<Compiled>> _compiled; /* by function index */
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

   /* One encoder's work, ready to submit: its CDM stream and what the GPU
    * reads while it runs. */
   struct EncodedStream {
      std::unique_ptr<GpuMemory> cdm, tables, programs;
      uint64_t base_va = 0, end_va = 0;
      std::vector<struct agx_metal_compute_resources> resources;
      /* buffers, pipelines and setBytes memory the dispatches use */
      std::vector<std::shared_ptr<void>> retained;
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
      };
      static void run(std::shared_ptr<Worker> worker);
      void submitReady(std::unique_lock<std::mutex> &lock);

      std::shared_ptr<Device> _device;
      uint32_t _queueId;
      /* enqueued, in order, not yet submitted */
      std::mutex _orderMutex;
      std::deque<std::shared_ptr<CommandBuffer>> _enqueued;
      std::shared_ptr<Worker> _worker;
      std::thread _thread;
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
      void encoderEnded(ComputeCommandEncoder *encoder, std::unique_ptr<EncodedStream> stream);
      /* setBytes memory: SIZE bytes at 64, alive until completion */
      bool upload(const void *data, size_t size, uint64_t *va);

      /* from the queue */
      bool markEnqueued();
      bool committed() const { return _committed.load(); }
      void submit();
      void complete();

   private:
      void endActiveEncoder();
      void runHandlers(std::vector<Handler> &handlers);

      std::shared_ptr<Device> _device;
      std::shared_ptr<CommandQueue> _queue;

      /* encoding (the application's thread) */
      ComputeCommandEncoder *_active = nullptr;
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
   };

   class ComputeCommandEncoder : public Indium::ComputeCommandEncoder {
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
      void finish();

   private:
      struct Dispatch {
         std::shared_ptr<ComputePipelineState> pipeline;
         std::vector<uint8_t> table; /* the table's buffer and constant slots */
         uint32_t grid[3];
         uint32_t threads[3];
         bool inThreadgroups;
      };
      void record(Indium::Size grid, Indium::Size threads, bool inThreadgroups, const char *method);
      void bindAddress(size_t index, uint64_t va, uint64_t length);

      std::shared_ptr<Device> _device;
      std::shared_ptr<CommandBuffer> _commandBuffer;
      Indium::DispatchType _dispatchType;
      bool _ended = false;

      std::shared_ptr<ComputePipelineState> _pipeline;
      /* the table's buffer and constant slots, as the next dispatch sees them */
      std::vector<uint8_t> _table;
      std::vector<std::shared_ptr<Buffer>> _buffers;
      std::vector<size_t> _offsets;
      std::vector<Dispatch> _dispatches;
      std::vector<std::shared_ptr<void>> _retained;
   };
};
