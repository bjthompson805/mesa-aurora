/*
 * Copyright 2026 the m5-metal authors
 * SPDX-License-Identifier: MIT
 *
 * indium-agx: command queues, command buffers and compute encoders.
 *
 * A compute encoder records its dispatches on the CPU, each with a snapshot
 * of the argument table's buffer, texture and sampler slots (the textures'
 * and samplers' records index the device's heaps, whose addresses every
 * launch's uniforms carry). endEncoding lays them out in GPU
 * memory -- one argument table, uniform block and state-loader program per
 * dispatch, one CDM stream for the encoder (agx_metal_launch_append) -- and
 * hands the stream to its command buffer. commit submits the command
 * buffer's streams, in encoder order, in one DRM_IOCTL_ASAHI_SUBMIT with a
 * syncobj (agx_metal_submit), once every command buffer enqueued before it
 * on the queue has been submitted. Each queue has a handler thread that
 * waits for its command buffers in order, wakes their waiters, runs their
 * scheduled and completed handlers and frees their memory: Indium's
 * contract (command-buffer.hpp commit()).
 */

#include "indium_agx.hpp"

#include <algorithm>
#include <climits>
#include <cstring>
#include <stdexcept>
#include <unordered_set>

using namespace IndiumAgx;

/* -- the queue ------------------------------------------------------------ */

CommandQueue::CommandQueue(std::shared_ptr<Device> device, uint32_t queueId)
   : _device(std::move(device)), _queueId(queueId), _worker(std::make_shared<Worker>()) {
   _thread = std::thread(run, _worker);
   _submitter = std::thread(runSubmitter, _worker);
}

CommandQueue::~CommandQueue() {
   {
      std::lock_guard<std::mutex> lock(_worker->mutex);
      _worker->stop = true;
   }
   _worker->condition.notify_all();
   _worker->deferredCondition.notify_all();
   /* Command buffers hold their queue, so this runs once the handler and
    * submitter threads have none left -- possibly on one of them, releasing
    * the last one. */
   for (std::thread *t : {&_thread, &_submitter}) {
      if (t->joinable()) {
         if (t->get_id() == std::this_thread::get_id())
            t->detach();
         else
            t->join();
      }
   }
   agx_metal_queue_destroy(_device->agx(), _queueId);
}

/* Submits the deferred command buffers in order (submit() may wait for an
 * event, or for the GPU before signalling one), then hands each to the
 * handler thread. */
void CommandQueue::runSubmitter(std::shared_ptr<Worker> worker) {
   for (;;) {
      std::shared_ptr<CommandBuffer> buffer;
      {
         std::unique_lock<std::mutex> lock(worker->mutex);
         worker->deferredCondition.wait(lock, [&] { return worker->stop || !worker->deferred.empty(); });
         if (worker->deferred.empty())
            return;
         buffer = std::move(worker->deferred.front());
         worker->deferred.pop_front();
         worker->submitting = true;
      }
      buffer->submit();
      {
         std::lock_guard<std::mutex> lock(worker->mutex);
         worker->pending.push_back(std::move(buffer));
         worker->submitting = false;
      }
      worker->condition.notify_all();
   }
}

void CommandQueue::run(std::shared_ptr<Worker> worker) {
   for (;;) {
      std::shared_ptr<CommandBuffer> buffer;
      {
         std::unique_lock<std::mutex> lock(worker->mutex);
         worker->condition.wait(lock, [&] { return worker->stop || !worker->pending.empty(); });
         if (worker->pending.empty())
            return;
         buffer = std::move(worker->pending.front());
         worker->pending.pop_front();
      }
      buffer->complete();
   }
}

std::shared_ptr<Indium::CommandBuffer> CommandQueue::commandBuffer() {
   return std::make_shared<CommandBuffer>(_device, shared_from_this());
}

std::shared_ptr<Indium::Device> CommandQueue::device() { return _device; }

void CommandQueue::enqueue(std::shared_ptr<CommandBuffer> buffer) {
   std::unique_lock<std::mutex> lock(_orderMutex);
   if (buffer->markEnqueued())
      _enqueued.push_back(std::move(buffer));
}

void CommandQueue::commit(std::shared_ptr<CommandBuffer> buffer) {
   std::unique_lock<std::mutex> lock(_orderMutex);
   if (buffer->markEnqueued())
      _enqueued.push_back(std::move(buffer));
   submitReady(lock);
}

/* Submits, in enqueue order, every committed command buffer that has none
 * enqueued before it still uncommitted. */
void CommandQueue::submitReady(std::unique_lock<std::mutex> &) {
   while (!_enqueued.empty() && _enqueued.front()->committed()) {
      auto buffer = std::move(_enqueued.front());
      _enqueued.pop_front();
      {
         /* to the submitter when it has events, or while the submitter has
          * one before it (only this, under _orderMutex, gives it work) */
         std::lock_guard<std::mutex> lock(_worker->mutex);
         if (buffer->hasEvents() || _worker->submitting || !_worker->deferred.empty()) {
            _worker->deferred.push_back(std::move(buffer));
            _worker->deferredCondition.notify_all();
            continue;
         }
      }
      buffer->submit();
      {
         std::lock_guard<std::mutex> lock(_worker->mutex);
         _worker->pending.push_back(std::move(buffer));
      }
      _worker->condition.notify_all();
   }
}

/* -- command buffers ------------------------------------------------------ */

CommandBuffer::CommandBuffer(std::shared_ptr<Device> device, std::shared_ptr<CommandQueue> queue)
   : _device(std::move(device)), _queue(std::move(queue)) {}

CommandBuffer::~CommandBuffer() {
   if (_syncobj)
      agx_metal_syncobj_destroy(_device->agx(), _syncobj);
}

std::shared_ptr<Indium::RenderCommandEncoder> CommandBuffer::renderCommandEncoder(const Indium::RenderPassDescriptor &descriptor) {
   if (_committed) {
      log("renderCommandEncoder: the command buffer is committed");
      return nullptr;
   }
   endActiveEncoder();
   auto encoder = std::make_shared<RenderCommandEncoder>(_device, shared_from_this(), descriptor);
   if (!encoder->init())
      return nullptr;
   _active = encoder.get();
   return encoder;
}

std::shared_ptr<Indium::ParallelRenderCommandEncoder> CommandBuffer::parallelRenderCommandEncoder(const Indium::RenderPassDescriptor &) {
   INDIUM_AGX_NOT_IMPLEMENTED("CommandBuffer::parallelRenderCommandEncoder");
   return nullptr;
}

std::shared_ptr<Indium::BlitCommandEncoder> CommandBuffer::blitCommandEncoder() {
   if (_committed) {
      log("blitCommandEncoder: the command buffer is committed");
      return nullptr;
   }
   endActiveEncoder();
   auto encoder = std::make_shared<BlitCommandEncoder>(_device, shared_from_this());
   if (!encoder->init())
      return nullptr;
   _active = encoder.get();
   return encoder;
}

std::shared_ptr<Indium::BlitCommandEncoder> CommandBuffer::blitCommandEncoder(const Indium::BlitPassDescriptor &) {
   INDIUM_AGX_NOT_IMPLEMENTED("CommandBuffer::blitCommandEncoder (descriptor)");
   return nullptr;
}

std::shared_ptr<Indium::ComputeCommandEncoder> CommandBuffer::computeCommandEncoder() {
   return computeCommandEncoder(Indium::DispatchType::Serial);
}

std::shared_ptr<Indium::ComputeCommandEncoder> CommandBuffer::computeCommandEncoder(const Indium::ComputePassDescriptor &descriptor) {
   /* no counter sample buffer can be made (Device::newCounterSampleBuffer),
    * so there are no samples to take */
   if (!descriptor.sampleBufferAttachments.empty())
      INDIUM_AGX_NOT_IMPLEMENTED("CommandBuffer::computeCommandEncoder sample buffer attachments");
   return computeCommandEncoder(descriptor.dispatchType);
}

std::shared_ptr<Indium::ComputeCommandEncoder> CommandBuffer::computeCommandEncoder(Indium::DispatchType dispatchType) {
   if (_committed) {
      log("computeCommandEncoder: the command buffer is committed");
      return nullptr;
   }
   endActiveEncoder();
   auto encoder = std::make_shared<ComputeCommandEncoder>(_device, shared_from_this(), dispatchType);
   _active = encoder.get();
   return encoder;
}

/* between the encoders: the work encoded before a signal is done before the
 * event takes the value; the work encoded after a wait is submitted once it
 * has it (submit()) */
void CommandBuffer::encodeSignalEvent(const std::shared_ptr<Indium::Event> &event, uint64_t value) {
   auto e = std::dynamic_pointer_cast<Event>(event);
   if (!e || _committed) {
      log("encodeSignalEvent: not an event of this device, or the command buffer is committed");
      return;
   }
   endActiveEncoder();
   _events.push_back({_streams.size(), true, std::move(e), value});
}

void CommandBuffer::encodeWaitForEvent(const std::shared_ptr<Indium::Event> &event, uint64_t value) {
   auto e = std::dynamic_pointer_cast<Event>(event);
   if (!e || _committed) {
      log("encodeWaitForEvent: not an event of this device, or the command buffer is committed");
      return;
   }
   endActiveEncoder();
   _events.push_back({_streams.size(), false, std::move(e), value});
}

std::shared_ptr<Indium::Device> Event::device() { return _device; }

void Event::signal(uint64_t value) {
   {
      std::lock_guard<std::mutex> lock(_mutex);
      if (value <= _value)
         return; /* the value only goes up (event.hpp) */
      _value = value;
   }
   _condition.notify_all();
}

void Event::wait(uint64_t value) {
   std::unique_lock<std::mutex> lock(_mutex);
   _condition.wait(lock, [&] { return _value >= value; });
}

void CommandBuffer::enqueue() {
   _queue->enqueue(shared_from_this());
}

void CommandBuffer::commit() {
   if (_committed) {
      log("commit: the command buffer is committed already");
      return;
   }
   endActiveEncoder();
   _committed = true;
   _queue->commit(shared_from_this());
}

/* The drawable is presented when the command buffer's GPU work is done
 * (complete()), so the compositor never reads an image still being
 * rendered: Metal presents once the buffer is scheduled and lets the
 * display wait on the GPU; with no fence handed to the compositor, waiting
 * here is what keeps that order (my choice). */
void CommandBuffer::presentDrawable(std::shared_ptr<Indium::Drawable> drawable) {
   if (!drawable)
      return;
   if (_committed) {
      log("presentDrawable: the command buffer is committed");
      return;
   }
   std::lock_guard<std::mutex> lock(_mutex);
   _drawables.push_back(std::move(drawable));
}

void CommandBuffer::addScheduledHandler(Handler handler) {
   std::unique_lock<std::mutex> lock(_mutex);
   if (!_scheduledHandlersRun) {
      _scheduledHandlers.push_back(std::move(handler));
      return;
   }
   /* the others have run: this one now */
   lock.unlock();
   std::vector<Handler> late { std::move(handler) };
   runHandlers(late);
}

void CommandBuffer::addCompletedHandler(Handler handler) {
   std::unique_lock<std::mutex> lock(_mutex);
   if (!_completed) {
      _completedHandlers.push_back(std::move(handler));
      return;
   }
   lock.unlock();
   std::vector<Handler> late { std::move(handler) };
   runHandlers(late);
}

void CommandBuffer::waitUntilCompleted() {
   std::unique_lock<std::mutex> lock(_mutex);
   _condition.wait(lock, [this] { return _completed; });
}

void CommandBuffer::waitUntilScheduled() {
   std::unique_lock<std::mutex> lock(_mutex);
   _condition.wait(lock, [this] { return _scheduled; });
}

std::shared_ptr<Indium::CommandQueue> CommandBuffer::commandQueue() { return _queue; }
std::shared_ptr<Indium::Device> CommandBuffer::device() { return _device; }

void CommandBuffer::endActiveEncoder() {
   if (_active) {
      log("an encoder was not ended before the next one or the commit: ending it");
      _active->finish();
   }
}

void CommandBuffer::encoderEnded(ActiveEncoder *encoder, std::unique_ptr<EncodedStream> stream) {
   if (_active == encoder)
      _active = nullptr;
   if (_committed) {
      log("an encoder ended after its command buffer's commit: its work is dropped");
      return;
   }
   if (stream)
      _streams.push_back(std::move(stream));
}

bool CommandBuffer::upload(const void *data, size_t size, uint64_t *va) {
   /* setBytes memory: 64 KiB blocks, 64-byte aligned (my choices) */
   const size_t align = 64, block = 64 * 1024;
   const size_t need = (size + align - 1) & ~(align - 1);
   if (_uploads.empty() || _uploadUsed + need > _uploads.back()->size()) {
      auto memory = std::make_unique<GpuMemory>(_device, std::max(block, need), align, 0, "Metal setBytes");
      if (!memory->valid())
         return false;
      _uploads.push_back(std::move(memory));
      _uploadUsed = 0;
   }
   GpuMemory &memory = *_uploads.back();
   std::memcpy(static_cast<uint8_t *>(memory.map()) + _uploadUsed, data, size);
   *va = memory.va() + _uploadUsed;
   _uploadUsed += need;
   return true;
}

bool CommandBuffer::markEnqueued() {
   return !_enqueued.exchange(true);
}

bool CommandBuffer::submitStreams(size_t first, size_t end) {
   /* the encoders' work in encoding order, compute streams and render
    * passes, each after the earlier ones (agx_metal_submit_commands) */
   std::vector<struct agx_metal_command> commands;
   for (size_t i = first; i < end; i++) {
      const auto &s = _streams[i];
      if (s->render) {
         commands.push_back(s->command);
      } else {
         struct agx_metal_command c {};
         c.cdm_base = s->base_va;
         c.cdm_end = s->end_va;
         c.compute_resources = s->resources.data();
         c.nr_compute_resources = unsigned(s->resources.size());
         commands.push_back(c);
      }
   }
   if (commands.empty())
      return true;
   uint32_t syncobj = 0;
   int err = agx_metal_syncobj_create(_device->agx(), &syncobj);
   if (!err)
      err = -agx_metal_submit_commands(_device->agx(), _queue->queueId(), commands.data(),
                                       unsigned(commands.size()), syncobj);
   if (err) {
      /* Indium has no error status: say so, and complete the command
       * buffer without its work so nothing waits forever */
      log("submitting a command buffer failed: %s; its work is dropped", strerror(err));
      if (syncobj)
         agx_metal_syncobj_destroy(_device->agx(), syncobj);
      return false;
   }
   /* the queue runs its submissions in order: the last one's syncobj says
    * when all of them are done */
   if (_syncobj)
      agx_metal_syncobj_destroy(_device->agx(), _syncobj);
   _syncobj = syncobj;
   return true;
}

void CommandBuffer::submit() {
   /* the work between the event points, each part submitted once the waits
    * before it are satisfied; a signal once the GPU has done all the work
    * before it (this thread is the queue's submitter then) */
   size_t first = 0;
   bool ok = true;
   for (const auto &point : _events) {
      if (ok)
         ok = submitStreams(first, point.at);
      first = point.at;
      if (point.signal) {
         if (_syncobj) {
            const int err = agx_metal_syncobj_wait(_device->agx(), _syncobj, INT64_MAX);
            if (err)
               log("waiting for a command buffer's work before an event signal failed: %s",
                   strerror(err));
         }
         point.event->signal(point.value);
      } else {
         point.event->wait(point.value);
      }
   }
   if (ok)
      submitStreams(first, _streams.size());
   {
      std::lock_guard<std::mutex> lock(_mutex);
      _scheduled = true;
   }
   _condition.notify_all();
}

/* On the queue's handler thread, in submission order. */
void CommandBuffer::complete() {
   std::vector<Handler> handlers;
   {
      std::lock_guard<std::mutex> lock(_mutex);
      handlers.swap(_scheduledHandlers);
      _scheduledHandlersRun = true;
   }
   runHandlers(handlers);

   if (_syncobj) {
      const int err = agx_metal_syncobj_wait(_device->agx(), _syncobj, INT64_MAX);
      if (err)
         log("waiting for a command buffer failed: %s", strerror(err));
      agx_metal_syncobj_destroy(_device->agx(), _syncobj);
      _syncobj = 0;
   }
   /* what the GPU skipped of the indirect command buffers a pass executed
    * (agx_metal_command icb_status) */
   for (const auto &s : _streams) {
      const uint32_t status = s->command.icb_status ? *s->command.icb_status : 0;
      if (status & 1)
         log("executeCommandsInBuffer: commands of another primitive class than the pipeline's "
             "inputPrimitiveTopology were skipped (not handled yet)");
      if (status & 2)
         log("executeCommandsInBuffer: draws the hardware's index list refuses were skipped");
   }

   std::vector<std::shared_ptr<Indium::Drawable>> drawables;
   {
      std::lock_guard<std::mutex> lock(_mutex);
      drawables.swap(_drawables);
   }
   for (auto &drawable : drawables)
      drawable->present();
   drawables.clear();

   {
      std::lock_guard<std::mutex> lock(_mutex);
      _completed = true;
      handlers.clear();
      handlers.swap(_completedHandlers);
   }
   /* waiters first, then the handlers (Metal.framework counts on that,
    * MTLCommandBuffer.mm) */
   _condition.notify_all();
   runHandlers(handlers);

   /* the GPU is done with the memory and the resources */
   _streams.clear();
   _uploads.clear();
}

void CommandBuffer::runHandlers(std::vector<Handler> &handlers) {
   auto self = shared_from_this();
   for (auto &handler : handlers) {
      try {
         handler(self);
      } catch (const std::exception &e) {
         log("a command buffer handler threw: %s", e.what());
      } catch (...) {
         log("a command buffer handler threw");
      }
   }
}

/* -- compute encoders ----------------------------------------------------- */

static unsigned tablePrefix() {
   /* the buffer slots and the constant-data address: what every dispatch
    * snapshots */
   return agx_metal_table_constant_data_offset() + 8;
}

static unsigned tableBindingsEnd() {
   /* past the last sampler record: every slot an encoder binds */
   return agx_metal_table_sampler_offset(agx_metal_table_max_samplers());
}

ComputeCommandEncoder::ComputeCommandEncoder(std::shared_ptr<Device> device, std::shared_ptr<CommandBuffer> commandBuffer,
                                             Indium::DispatchType dispatchType)
   : _device(std::move(device)), _commandBuffer(std::move(commandBuffer)), _dispatchType(dispatchType),
     _table(tableBindingsEnd(), 0), _tableUsed(tablePrefix()), _buffers(agx_metal_table_max_buffers()),
     _offsets(agx_metal_table_max_buffers(), 0), _textures(agx_metal_table_max_textures()),
     _samplers(agx_metal_table_max_samplers()) {}

ComputeCommandEncoder::~ComputeCommandEncoder() {
   if (!_ended) {
      log("a compute encoder was released without endEncoding: ending it");
      finish();
   }
}

void ComputeCommandEncoder::endEncoding() {
   if (_ended) {
      log("endEncoding: the encoder has ended already");
      return;
   }
   finish();
}

void ComputeCommandEncoder::setComputePipelineState(std::shared_ptr<Indium::ComputePipelineState> state) {
   _pipeline = std::dynamic_pointer_cast<ComputePipelineState>(state);
   if (state && !_pipeline)
      log("setComputePipelineState: not a pipeline of this device");
}

void ComputeCommandEncoder::bindAddress(size_t index, uint64_t va, uint64_t length) {
   /* { u64 address, u32 length, u32 0 } (agx_metal.h) */
   uint8_t *slot = _table.data() + agx_metal_table_buffer_offset(unsigned(index));
   const uint32_t length32 = uint32_t(std::min<uint64_t>(length, UINT32_MAX));
   const uint32_t zero = 0;
   std::memcpy(slot, &va, 8);
   std::memcpy(slot + 8, &length32, 4);
   std::memcpy(slot + 12, &zero, 4);
}

void ComputeCommandEncoder::setBuffer(std::shared_ptr<Indium::Buffer> buffer, size_t offset, size_t index) {
   if (index >= _buffers.size()) {
      log("setBuffer: index %zu is past the %zu buffer slots", index, _buffers.size());
      return;
   }
   auto ours = std::dynamic_pointer_cast<Buffer>(buffer);
   if (buffer && !ours) {
      log("setBuffer: not a buffer of this device");
      return;
   }
   if (ours && offset > ours->length()) {
      log("setBuffer: offset %zu is past the buffer's %zu bytes", offset, ours->length());
      return;
   }
   _buffers[index] = ours;
   _offsets[index] = offset;
   if (ours)
      bindAddress(index, ours->va() + offset, ours->length() - offset);
   else
      bindAddress(index, 0, 0);
}

void ComputeCommandEncoder::setBuffers(const std::vector<std::shared_ptr<Indium::Buffer>> &buffers, const std::vector<size_t> &offsets, Indium::Range<size_t> range) {
   for (size_t i = 0; i < range.length; i++) {
      setBuffer(i < buffers.size() ? buffers[i] : nullptr, i < offsets.size() ? offsets[i] : 0,
                range.start + i);
   }
}

void ComputeCommandEncoder::setBufferOffset(size_t offset, size_t index) {
   if (index >= _buffers.size() || !_buffers[index]) {
      log("setBufferOffset: no buffer at index %zu", index);
      return;
   }
   setBuffer(_buffers[index], offset, index);
}

void ComputeCommandEncoder::setBytes(const void *bytes, size_t length, size_t index) {
   if (index >= _buffers.size()) {
      log("setBytes: index %zu is past the %zu buffer slots", index, _buffers.size());
      return;
   }
   uint64_t va = 0;
   if (length && !_commandBuffer->upload(bytes, length, &va)) {
      log("setBytes: allocating %zu bytes failed", length);
      return;
   }
   _buffers[index] = nullptr;
   _offsets[index] = 0;
   bindAddress(index, va, length);
}

void ComputeCommandEncoder::writeTable(unsigned offset, const void *data, size_t size) {
   std::memcpy(_table.data() + offset, data, size);
   _tableUsed = std::max(_tableUsed, size_t(offset) + size);
}

/* A sampler at a Metal index: its 40-byte record (agx_metal_sampler_record)
 * in the table; none, a zero record (heap index 0, the texel-fetch sampler,
 * as an unwritten hk descriptor reads). */
void ComputeCommandEncoder::setSamplerState(std::shared_ptr<Indium::SamplerState> state, size_t index) {
   if (index >= _samplers.size()) {
      log("setSamplerState: index %zu is past the %zu sampler slots", index, _samplers.size());
      return;
   }
   auto ours = std::dynamic_pointer_cast<SamplerState>(state);
   if (state && !ours) {
      log("setSamplerState: not a sampler state of this device");
      return;
   }
   _samplers[index] = ours;
   static const uint8_t none[AGX_METAL_SAMPLER_RECORD_BYTES] = {};
   writeTable(agx_metal_table_sampler_offset(unsigned(index)), ours ? ours->record() : none,
              AGX_METAL_SAMPLER_RECORD_BYTES);
}

/* The LOD clamps are the sampler's own on the M5 (hk_native_sampler.c packs
 * them into the word), so a sampler with other clamps is another sampler:
 * one made like it, which the encoder keeps (my choice; the Vulkan indium
 * clones the sampler likewise, sampler.cpp cloneWithClamps). */
void ComputeCommandEncoder::setSamplerState(std::shared_ptr<Indium::SamplerState> state, float lodMinClamp, float lodMaxClamp, size_t index) {
   auto ours = std::dynamic_pointer_cast<SamplerState>(state);
   if (!ours) {
      if (state)
         log("setSamplerState: not a sampler state of this device");
      else
         setSamplerState(nullptr, index);
      return;
   }
   Indium::SamplerDescriptor descriptor = ours->descriptor();
   descriptor.lodMinClamp = lodMinClamp;
   descriptor.lodMaxClamp = lodMaxClamp;
   auto clamped = _device->newSamplerState(descriptor);
   if (!clamped) {
      log("setSamplerState: no sampler with LOD clamps %g..%g: the slot is left as it was",
          lodMinClamp, lodMaxClamp);
      return;
   }
   setSamplerState(clamped, index);
}

void ComputeCommandEncoder::setSamplerStates(const std::vector<std::shared_ptr<Indium::SamplerState>> &states, Indium::Range<size_t> range) {
   for (size_t i = 0; i < range.length; i++)
      setSamplerState(i < states.size() ? states[i] : nullptr, range.start + i);
}

void ComputeCommandEncoder::setSamplerStates(const std::vector<std::shared_ptr<Indium::SamplerState>> &states, const std::vector<float> &lodMinClamps, const std::vector<float> &lodMaxClamps, Indium::Range<size_t> range) {
   for (size_t i = 0; i < range.length; i++) {
      auto state = i < states.size() ? states[i] : nullptr;
      if (i < lodMinClamps.size() && i < lodMaxClamps.size())
         setSamplerState(state, lodMinClamps[i], lodMaxClamps[i], range.start + i);
      else
         setSamplerState(state, range.start + i);
   }
}

/* A texture at a Metal index: its 96-byte record (agx_metal_texture_record)
 * in the table; none, a zero record (heap index 0, the null texture). */
void ComputeCommandEncoder::setTexture(std::shared_ptr<Indium::Texture> texture, size_t index) {
   if (index >= _textures.size()) {
      log("setTexture: index %zu is past the %zu texture slots", index, _textures.size());
      return;
   }
   auto ours = std::dynamic_pointer_cast<Texture>(texture);
   if (texture && !ours) {
      log("setTexture: not a texture of this device");
      return;
   }
   _textures[index] = ours;
   static const uint8_t none[AGX_METAL_TEXTURE_RECORD_BYTES] = {};
   writeTable(agx_metal_table_texture_offset(unsigned(index)), ours ? ours->record() : none,
              AGX_METAL_TEXTURE_RECORD_BYTES);
}

void ComputeCommandEncoder::setTextures(const std::vector<std::shared_ptr<Indium::Texture>> &textures, Indium::Range<size_t> range) {
   for (size_t i = 0; i < range.length; i++)
      setTexture(i < textures.size() ? textures[i] : nullptr, range.start + i);
}

void ComputeCommandEncoder::setThreadgroupMemoryLength(size_t, size_t) {
   /* [[threadgroup(n)]] kernel arguments: the length would add to the
    * launch's threadgroup memory past the kernel's own (nir_air.h
    * air_shader_info threadgroup_arg_base), which agx_metal_compile does
    * not report yet */
   INDIUM_AGX_NOT_IMPLEMENTED("ComputeCommandEncoder::setThreadgroupMemoryLength");
}

void ComputeCommandEncoder::sampleCounters(const std::shared_ptr<Indium::CounterSampleBuffer> &, size_t, bool) {
   /* "does nothing for a buffer that is not from this device": this device
    * makes none (Device::newCounterSampleBuffer) */
}

void ComputeCommandEncoder::record(Indium::Size grid, Indium::Size threads, bool inThreadgroups, const char *method,
                                   uint64_t indirect) {
   if (_ended) {
      log("%s: the encoder has ended", method);
      return;
   }
   if (!_pipeline) {
      log("%s: no compute pipeline set: the dispatch is dropped", method);
      return;
   }
   const size_t g[3] = { grid.width, grid.height, grid.depth };
   const size_t t[3] = { threads.width, threads.height, threads.depth };
   if (!g[0] || !g[1] || !g[2])
      return; /* an empty grid: nothing to run */
   size_t total = 1;
   for (unsigned i = 0; i < 3; i++) {
      if (!t[i] || g[i] > UINT32_MAX || t[i] > UINT32_MAX) {
         log("%s: grid %zux%zux%zu, threadgroup %zux%zux%zu: out of range; the dispatch is dropped",
             method, g[0], g[1], g[2], t[0], t[1], t[2]);
         return;
      }
      total *= t[i];
   }
   if (total > _pipeline->maxTotalThreadsPerThreadgroup()) {
      log("%s: %zu threads per threadgroup, the pipeline takes %zu: the dispatch is dropped", method,
          total, _pipeline->maxTotalThreadsPerThreadgroup());
      return;
   }
   const Indium::Size required = _pipeline->requiredThreadsPerThreadgroup();
   if ((required.width || required.height || required.depth) &&
       (required.width != t[0] || required.height != t[1] || required.depth != t[2])) {
      log("%s: the pipeline requires a threadgroup of %zux%zux%zu: the dispatch is dropped", method,
          required.width, required.height, required.depth);
      return;
   }

   Dispatch d;
   d.pipeline = _pipeline;
   d.table.assign(_table.begin(), _table.begin() + _tableUsed);
   /* the pipeline's constant data (agx_metal_kernel_constant_data_va) */
   const uint64_t constants = agx_metal_kernel_constant_data_va(&_pipeline->kernel());
   std::memcpy(d.table.data() + agx_metal_table_constant_data_offset(), &constants, 8);
   for (unsigned i = 0; i < 3; i++) {
      d.grid[i] = uint32_t(g[i]);
      d.threads[i] = uint32_t(t[i]);
   }
   d.inThreadgroups = inThreadgroups;
   d.indirect = indirect;
   _dispatches.push_back(std::move(d));
   for (const auto &buffer : _buffers) {
      if (buffer)
         _retained.push_back(buffer);
   }
   /* their memory and heap entries, until the command buffer completes */
   for (const auto &texture : _textures) {
      if (texture)
         _retained.push_back(texture);
   }
   for (const auto &sampler : _samplers) {
      if (sampler)
         _retained.push_back(sampler);
   }
}

void ComputeCommandEncoder::dispatchThreadgroups(Indium::Size threadgroupsPerGrid, Indium::Size threadsPerThreadgroup) {
   record(threadgroupsPerGrid, threadsPerThreadgroup, true, "dispatchThreadgroups");
}

void ComputeCommandEncoder::dispatchThreads(Indium::Size threadsPerGrid, Indium::Size threadsPerThreadgroup) {
   /* A grid of partial threadgroups: the direct launch carries global
    * thread counts either way (agx3_cdm_direct_launch_semantic_core.h, the
    * "direct-thread entry point"), but how the GPU treats the partial
    * groups has not been checked on the M5 -- refused until it is, by
    * throwing, as the interface's contract has it (Metal.framework turns it
    * into an Objective-C exception, MTLComputeCommandEncoder.mm). */
   if ((threadsPerThreadgroup.width && threadsPerGrid.width % threadsPerThreadgroup.width) ||
       (threadsPerThreadgroup.height && threadsPerGrid.height % threadsPerThreadgroup.height) ||
       (threadsPerThreadgroup.depth && threadsPerGrid.depth % threadsPerThreadgroup.depth)) {
      INDIUM_AGX_NOT_IMPLEMENTED("dispatchThreads over a grid of partial threadgroups");
      throw std::invalid_argument("indium-agx: dispatchThreads over a grid that is not a multiple "
                                  "of the threadgroup size is not implemented yet");
   }
   record(threadsPerGrid, threadsPerThreadgroup, false, "dispatchThreads");
}

/* The GPU reads MTLDispatchThreadgroupsIndirectArguments (three u32
 * threadgroup counts) when the launch runs (agx_metal_launch indirect_va);
 * the M5's indirect launch takes them at a 4-byte aligned address */
void ComputeCommandEncoder::dispatchThreadgroups(const std::shared_ptr<Indium::Buffer> &indirectBuffer,
                                                 size_t indirectBufferOffset,
                                                 Indium::Size threadsPerThreadgroup) {
   auto buffer = std::dynamic_pointer_cast<Buffer>(indirectBuffer);
   if (!buffer || indirectBufferOffset % 4 || indirectBufferOffset > buffer->length() ||
       buffer->length() - indirectBufferOffset < 12) {
      log("dispatchThreadgroups (indirect): no buffer of this device, or the offset is not a "
          "multiple of 4 or leaves no room for the arguments: the dispatch is dropped");
      return;
   }
   _retained.push_back(buffer);
   record({1, 1, 1}, threadsPerThreadgroup, true, "dispatchThreadgroups (indirect)",
          buffer->va() + indirectBufferOffset);
}

void ComputeCommandEncoder::setImageblockSize(size_t, size_t) {
   INDIUM_AGX_NOT_IMPLEMENTED("ComputeCommandEncoder::setImageblockSize");
}

void ComputeCommandEncoder::useResource(std::shared_ptr<Indium::Resource> resource, Indium::ResourceUsage) {
   /* every dispatch is ordered after the one before (memoryBarrier below) and
    * all memory is coherent: only the lifetime is left to keep */
   if (resource)
      _retained.push_back(std::move(resource));
}

void ComputeCommandEncoder::useResources(const std::vector<std::shared_ptr<Indium::Resource>> &resources, Indium::ResourceUsage usage) {
   for (const auto &resource : resources)
      useResource(resource, usage);
}

/* as useResource: a heap's resources are resident, only its lifetime to keep */
void ComputeCommandEncoder::useHeap(const std::shared_ptr<Indium::Heap> &heap) {
   if (heap)
      _retained.push_back(heap);
}

void ComputeCommandEncoder::useHeaps(const std::vector<std::shared_ptr<Indium::Heap>> &heaps) {
   for (const auto &heap : heaps)
      useHeap(heap);
}

void ComputeCommandEncoder::memoryBarrier(Indium::BarrierScope) {
   /* already there: each launch ends in the strong barrier
    * (agx_metal_launch_append, flags 5), whatever the dispatch type */
}

void ComputeCommandEncoder::memoryBarrier(const std::vector<std::shared_ptr<Indium::Resource>> &) {
   /* as above */
}

void ComputeCommandEncoder::setStageInRegion(Indium::Region) {
   INDIUM_AGX_NOT_IMPLEMENTED("ComputeCommandEncoder::setStageInRegion");
}

Indium::DispatchType ComputeCommandEncoder::dispatchType() {
   /* a concurrent encoder's dispatches run in order too, which it allows */
   return _dispatchType;
}

void ComputeCommandEncoder::updateFence(const std::shared_ptr<Indium::Fence> &) {
   INDIUM_AGX_NOT_IMPLEMENTED("ComputeCommandEncoder::updateFence");
}

void ComputeCommandEncoder::waitForFence(const std::shared_ptr<Indium::Fence> &) {
   INDIUM_AGX_NOT_IMPLEMENTED("ComputeCommandEncoder::waitForFence");
}

void ComputeCommandEncoder::finish() {
   if (_ended)
      return;
   _ended = true;
   const size_t n = _dispatches.size();
   if (!n) {
      _commandBuffer->encoderEnded(this, nullptr);
      return;
   }

   /* per dispatch: its argument table, then its uniforms; its program in the
    * USC window; the encoder's one stream */
   const size_t tableBytes = (size_t(agx_metal_table_size()) + 63) & ~size_t(63);
   const size_t block = tableBytes + AGX_METAL_LAUNCH_UNIFORMS_SIZE;
   auto stream = std::make_unique<EncodedStream>();
   stream->tables = std::make_unique<GpuMemory>(_device, n * block, 64, 0, "Metal argument tables");
   stream->programs = std::make_unique<GpuMemory>(_device, n * AGX_METAL_LAUNCH_PROGRAM_SIZE,
                                                  AGX_METAL_LAUNCH_PROGRAM_ALIGN, AGX_METAL_BO_USC,
                                                  "Metal launch programs");
   /* metal_run's stream alignment */
   stream->cdm = std::make_unique<GpuMemory>(_device, n * AGX_METAL_LAUNCH_CDM_SIZE + AGX_METAL_CDM_TERMINATE_SIZE,
                                             4096, 0, "Metal CDM stream");
   if (!stream->tables->valid() || !stream->programs->valid() || !stream->cdm->valid()) {
      log("endEncoding: allocating the encoder's memory failed: its %zu dispatches are dropped", n);
      _commandBuffer->encoderEnded(this, nullptr);
      return;
   }

   size_t length = 0;
   for (size_t i = 0; i < n; i++) {
      const Dispatch &d = _dispatches[i];
      uint8_t *table = static_cast<uint8_t *>(stream->tables->map()) + i * block;
      std::memcpy(table, d.table.data(), d.table.size());
      struct agx_metal_launch launch = {};
      launch.table_va = stream->tables->va() + i * block;
      launch.table = table;
      launch.indirect_va = d.indirect;
      /* the device's heaps, which the records' indices select in */
      launch.texture_heap_va = _device->textureHeapVa();
      launch.sampler_heap_va = _device->samplerHeapVa();
      for (unsigned k = 0; k < 3; k++) {
         launch.grid[k] = d.grid[k];
         launch.threads_per_threadgroup[k] = d.threads[k];
      }
      launch.grid_in_threadgroups = d.inThreadgroups;
      launch.uniforms = table + tableBytes;
      launch.uniforms_va = launch.table_va + tableBytes;
      launch.program = static_cast<uint8_t *>(stream->programs->map()) + i * AGX_METAL_LAUNCH_PROGRAM_SIZE;
      launch.program_va = stream->programs->va() + i * AGX_METAL_LAUNCH_PROGRAM_SIZE;

      struct agx_metal_compute_resources resources;
      const char *why = nullptr;
      if (!agx_metal_launch_append(_device->agx(), &d.pipeline->kernel(), &launch, stream->cdm->map(),
                                   stream->cdm->size(), &length, &resources, &why)) {
         log("a dispatch of %s is dropped: %s", d.pipeline->name().c_str(), why ? why : "?");
         continue;
      }
      stream->resources.push_back(resources);
      stream->retained.push_back(d.pipeline);
   }
   if (stream->resources.empty() ||
       !agx_metal_cdm_terminate(_device->agx(), stream->cdm->map(), stream->cdm->size(), &length)) {
      if (!stream->resources.empty())
         log("endEncoding: the CDM stream could not be terminated: its dispatches are dropped");
      _commandBuffer->encoderEnded(this, nullptr);
      return;
   }
   stream->base_va = stream->cdm->va();
   stream->end_va = stream->cdm->va() + length;

   std::unordered_set<std::shared_ptr<void>> retained(_retained.begin(), _retained.end());
   stream->retained.insert(stream->retained.end(), retained.begin(), retained.end());
   _retained.clear();
   _dispatches.clear();
   _commandBuffer->encoderEnded(this, std::move(stream));
}
