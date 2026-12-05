/*
 * Copyright 2026 the m5-metal authors
 * SPDX-License-Identifier: MIT
 *
 * The parts of Indium's interface a library implementing it has to define
 * (the abstract classes' destructors and the default methods
 * deps/indium/src/indium/resource.cpp and texture.cpp define, with the same
 * results), Indium::init, and the device factory: one device, the M5's GPU
 * on /dev/dri/renderD128.
 */

#include "indium_agx.hpp"

#include <cstdarg>
#include <cstdio>
#include <cstdlib>

/* -- the abstract classes ------------------------------------------------- */

Indium::Device::~Device() {}
Indium::Resource::~Resource() {}
Indium::Buffer::~Buffer() {}
Indium::Texture::~Texture() {}
Indium::Function::~Function() {}
Indium::Library::~Library() {}
Indium::ComputePipelineState::~ComputePipelineState() {}
Indium::RenderPipelineState::~RenderPipelineState() {}
Indium::CommandQueue::~CommandQueue() {}
Indium::CommandBuffer::~CommandBuffer() {}
Indium::CommandEncoder::~CommandEncoder() {}
Indium::ComputeCommandEncoder::~ComputeCommandEncoder() {}
Indium::RenderCommandEncoder::~RenderCommandEncoder() {}
Indium::ParallelRenderCommandEncoder::~ParallelRenderCommandEncoder() {}
Indium::BlitCommandEncoder::~BlitCommandEncoder() {}
Indium::SamplerState::~SamplerState() {}
Indium::DepthStencilState::~DepthStencilState() {}
Indium::Drawable::~Drawable() {}
Indium::Event::~Event() {}
Indium::SharedEvent::~SharedEvent() {}
Indium::SharedEventHandle::~SharedEventHandle() {}
Indium::Fence::~Fence() {}
Indium::Heap::~Heap() {}
Indium::CounterSampleBuffer::~CounterSampleBuffer() {}

std::shared_ptr<Indium::Heap> Indium::Resource::heap() { return nullptr; }
size_t Indium::Resource::heapOffset() { return 0; }
size_t Indium::Resource::allocatedSize() { return 0; }
void Indium::Resource::makeAliasable() {}
bool Indium::Resource::isAliasable() { return false; }
Indium::HazardTrackingMode Indium::Resource::hazardTrackingMode() const {
   return HazardTrackingMode::HazardTrackingModeTracked;
}

std::shared_ptr<Indium::Texture> Indium::Texture::parentTexture() const { return nullptr; }
size_t Indium::Texture::parentRelativeLevel() const { return 0; }
size_t Indium::Texture::parentRelativeSlice() const { return 0; }
std::shared_ptr<Indium::Buffer> Indium::Texture::buffer() const { return nullptr; }
size_t Indium::Texture::bufferOffset() const { return 0; }
size_t Indium::Texture::bufferBytesPerRow() const { return 0; }

/* -- logging -------------------------------------------------------------- */

void IndiumAgx::log(const char *format, ...) {
   char message[512];
   va_list args;
   va_start(args, format);
   vsnprintf(message, sizeof(message), format, args);
   va_end(args);
   std::fprintf(stderr, "indium-agx: %s\n", message);
}

/* INDIUM_AGX_TRACE=1: a line for every render pass, blit and present (a
 * debugging aid, my design) */
bool IndiumAgx::tracing() {
   static const bool on = [] {
      const char *e = std::getenv("INDIUM_AGX_TRACE");
      return e && *e == '1';
   }();
   return on;
}

namespace {
   std::mutex traceMutex;
   std::shared_ptr<IndiumAgx::Texture> traceFloat;
}

std::shared_ptr<IndiumAgx::Texture> IndiumAgx::traceFloatTarget() {
   std::lock_guard<std::mutex> lock(traceMutex);
   return traceFloat;
}

void IndiumAgx::traceSetFloatTarget(std::shared_ptr<Texture> texture) {
   std::lock_guard<std::mutex> lock(traceMutex);
   traceFloat = std::move(texture);
}

namespace {
   std::vector<std::shared_ptr<IndiumAgx::Texture>> traceWatched;
}

void IndiumAgx::traceWatch(std::shared_ptr<Texture> texture) {
   std::lock_guard<std::mutex> lock(traceMutex);
   if (!texture || traceWatched.size() >= 8)
      return;
   for (const auto &t : traceWatched)
      if (t == texture)
         return;
   traceWatched.push_back(std::move(texture));
}

std::vector<std::shared_ptr<IndiumAgx::Texture>> IndiumAgx::traceWatchedTextures() {
   std::lock_guard<std::mutex> lock(traceMutex);
   return traceWatched;
}

/* -- init and the device -------------------------------------------------- */

namespace {
   /* the render node agxdrm makes for the GPU: metal_run's (my choice to
    * look nowhere else; there is one GPU) */
   const char *const renderNode = "/dev/dri/renderD128";

   std::mutex deviceMutex;
   std::shared_ptr<IndiumAgx::Device> systemDevice;
   bool deviceTried = false;

   std::shared_ptr<IndiumAgx::Device> openDevice() {
      std::lock_guard<std::mutex> lock(deviceMutex);
      if (!systemDevice && !deviceTried) {
         deviceTried = true;
         const char *why = nullptr;
         struct agx_device *dev = agx_metal_device_open(renderNode, &why);
         if (!dev)
            IndiumAgx::log("no device: %s", why ? why : "?");
         else
            systemDevice = std::make_shared<IndiumAgx::Device>(dev);
      }
      return systemDevice;
   }
}

void Indium::init(const char **additionalExtensions, size_t additionalExtensionCount, bool enableValidation) {
   /* Vulkan instance extensions and validation layers: nothing to enable
    * without Vulkan */
   if (additionalExtensionCount)
      INDIUM_AGX_NOT_IMPLEMENTED("init with additional Vulkan extensions");
   if (enableValidation)
      INDIUM_AGX_NOT_IMPLEMENTED("init with validation");
}

void Indium::finit() {
   std::lock_guard<std::mutex> lock(deviceMutex);
   systemDevice.reset();
   deviceTried = false;
}

std::shared_ptr<Indium::Device> Indium::createSystemDefaultDevice() {
   return openDevice();
}

std::shared_ptr<Indium::Device> Indium::createSystemDefaultDevice(const std::string &preferredDevice) {
   /* one device: whatever the preference, the default (an unmatched one
    * selects it too) */
   (void)preferredDevice;
   return openDevice();
}

std::vector<std::shared_ptr<Indium::Device>> Indium::copyAllDevices() {
   std::vector<std::shared_ptr<Indium::Device>> devices;
   if (auto device = openDevice())
      devices.push_back(device);
   return devices;
}
