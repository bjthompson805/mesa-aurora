/*
 * Copyright 2026 the m5-metal authors
 * SPDX-License-Identifier: MIT
 *
 * indium-agx's IndiumKit (Darling's CAMetalLayer backend,
 * deps/indium/include/indium-kit/layer.hpp) on Wayland, without Vulkan: a
 * layer's drawables are textures of this device in shareable memory, handed
 * to the compositor as linux-dmabuf buffers (zwp_linux_dmabuf_v1, GPU tiled:
 * DRM_FORMAT_MOD_APPLE_GPU_TILED, the layout Mesa's asahi driver imports)
 * and attached to the layer's wl_surface (cocotron's WaylandSubWindow makes
 * it: a desynchronized subsurface).
 *
 * The VkSurfaceKHR of the interface is opaque here: a VkSurfaceKHR_T holding
 * the wl_display and wl_surface. Xlib windows are not handled (no X server
 * in this setup): createXlibSurface returns VK_NULL_HANDLE and CAMetalLayer
 * takes its other path.
 *
 * The layer has its own event queue on the application's connection; its
 * buffers, frame callbacks and the dmabuf global live there, so waiting for
 * a buffer never depends on the application's thread dispatching.
 */

#include <indium-kit/indium-kit.hpp>

#include "indium_agx.hpp"

#include <wayland-client.h>
#include "linux-dmabuf-v1-client-protocol.h"
#include "drm-uapi/drm_fourcc.h"

#include <cerrno>
#include <chrono>
#include <climits>
#include <cstring>
#include <poll.h>
#include <unistd.h>

using namespace IndiumAgx;

/* the opaque surface handle (VK_DEFINE_NON_DISPATCHABLE_HANDLE: a pointer
 * to this struct on 64-bit) */
struct VkSurfaceKHR_T {
   struct wl_display *display;
   struct wl_surface *surface;
};

IndiumKit::Drawable::~Drawable() {}
IndiumKit::Layer::~Layer() {}

namespace {
   /* An MTLPixelFormat's DRM fourcc: the bytes in memory as the compositor
    * reads them; sRGB formats are the same bytes (the encoding is the
    * application's). 0: not presentable here. */
   uint32_t fourccOf(Indium::PixelFormat format) {
      switch (format) {
      case Indium::PixelFormat::BGRA8Unorm:
      case Indium::PixelFormat::BGRA8Unorm_sRGB: return DRM_FORMAT_ARGB8888;
      case Indium::PixelFormat::RGBA8Unorm:
      case Indium::PixelFormat::RGBA8Unorm_sRGB: return DRM_FORMAT_ABGR8888;
      case Indium::PixelFormat::RGB10A2Unorm: return DRM_FORMAT_ABGR2101010;
      case Indium::PixelFormat::BGR10A2Unorm: return DRM_FORMAT_ARGB2101010;
      case Indium::PixelFormat::RGBA16Float: return DRM_FORMAT_ABGR16161616F;
      default: return 0;
      }
   }

   class KitLayer;

   class KitDrawable : public IndiumKit::Drawable {
   public:
      /* IMAGE: the layer's image, a token the layer looks up */
      KitDrawable(std::shared_ptr<KitLayer> layer, const void *image, std::shared_ptr<Texture> texture)
         : _layer(std::move(layer)), _image(image), _texture(std::move(texture)) {}
      ~KitDrawable() override;

      std::shared_ptr<Indium::Texture> texture() override { return _texture; }
      void setPresentCallback(std::function<void(bool)> callback) override { _callback = std::move(callback); }
      void present() override;

   private:
      std::weak_ptr<KitLayer> _layer;
      const void *_image;
      std::shared_ptr<Texture> _texture;
      std::function<void(bool)> _callback;
      std::atomic<bool> _presented { false };
   };

   class KitLayer : public IndiumKit::Layer, public std::enable_shared_from_this<KitLayer> {
   public:
      KitLayer(std::shared_ptr<Device> device, VkSurfaceKHR surface, size_t width, size_t height)
         : _device(std::move(device)), _surface(surface), _width(width), _height(height) {}
      ~KitLayer() override;

      /* the connection's state: false (logged) when it cannot present */
      bool init();
      /* init failed: the destructor must not free the caller's surface */
      void abandonSurfaceForFailedInit() { _surface = VK_NULL_HANDLE; }

      std::shared_ptr<IndiumKit::Drawable> nextDrawable() override { return nextDrawable(1000000000ull); }
      std::shared_ptr<IndiumKit::Drawable> nextDrawable(uint64_t timeoutNanoseconds) override;
      Indium::PixelFormat pixelFormat() override;
      bool setPixelFormat(Indium::PixelFormat pixelFormat) override;
      void setFramebufferSize(size_t width, size_t height) override;
      size_t framebufferWidth() override;
      size_t framebufferHeight() override;
      void setImageCount(uint32_t count) override;
      void setFramebufferOnly(bool framebufferOnly) override;
      void setDisplaySyncEnabled(bool enabled) override;
      void setHdrMetadata(const IndiumKit::HdrMetadata &metadata) override;
      bool setColorSpace(IndiumKit::ColorSpace colorSpace, bool extendedDynamicRange) override;

      /* from KitDrawable: false when not shown (an image of an older size
       * or format, which is dropped as a swapchain's out-of-date image) */
      bool present(const void *token);
      void abandon(const void *token);

      /* listeners */
      static void global(void *data, struct wl_registry *registry, uint32_t name, const char *interface, uint32_t version);
      static void globalRemove(void *, struct wl_registry *, uint32_t) {}
      static void format(void *, struct zwp_linux_dmabuf_v1 *, uint32_t) {}
      static void modifier(void *data, struct zwp_linux_dmabuf_v1 *, uint32_t format, uint32_t hi, uint32_t lo);
      static void created(void *data, struct zwp_linux_buffer_params_v1 *, struct wl_buffer *buffer);
      static void failed(void *data, struct zwp_linux_buffer_params_v1 *);
      static void release(void *data, struct wl_buffer *buffer);
      static void frameDone(void *data, struct wl_callback *callback, uint32_t);

   private:
      struct Image {
         KitLayer *layer;
         std::shared_ptr<Texture> texture;
         struct wl_buffer *buffer = nullptr;
         bool acquired = false; /* handed out, not presented or dropped */
         bool busy = false;     /* attached; the compositor has not released it */
         bool retired = false;  /* of an older size or format: freed once idle */
         std::chrono::steady_clock::time_point acquiredAt; /* INDIUM_KIT_STATS */
      };

      bool supported(Indium::PixelFormat format) const;
      /* the current image TOKEN names, or null; a retired one is released */
      struct Image *current(const void *token);
      bool createImages();
      void retireImages();
      void destroyImage(Image *image);
      void reapRetired();
      /* reads and dispatches the layer's queue for up to TIMEOUT_MS; false
       * when the connection failed */
      bool dispatch(std::unique_lock<std::mutex> &lock, int timeoutMs);

      std::shared_ptr<Device> _device;
      VkSurfaceKHR _surface;

      std::mutex _mutex;
      struct wl_event_queue *_queue = nullptr;
      struct wl_display *_displayWrapper = nullptr;
      struct wl_surface *_surfaceWrapper = nullptr;
      struct wl_registry *_registry = nullptr;
      struct zwp_linux_dmabuf_v1 *_dmabuf = nullptr;
      std::unordered_map<uint32_t, std::vector<uint64_t>> _modifiers;
      struct wl_callback *_frame = nullptr;
      bool _broken = false;

      Indium::PixelFormat _pixelFormat = Indium::PixelFormat::BGRA8Unorm;
      size_t _width, _height;
      uint32_t _imageCount = 3;
      bool _displaySync = true;
      bool _dirty = true;
      std::vector<std::unique_ptr<Image>> _images;
      std::vector<std::unique_ptr<Image>> _retired;

      /* INDIUM_KIT_STATS: what the last wait was for */
      std::string _waitWhy;

      /* the buffer params' answer (createImages) */
      struct wl_buffer *_created = nullptr;
      bool _answered = false;
   };

   const struct wl_registry_listener registryListener = { KitLayer::global, KitLayer::globalRemove };
   const struct zwp_linux_dmabuf_v1_listener dmabufListener = { KitLayer::format, KitLayer::modifier };
   const struct zwp_linux_buffer_params_v1_listener paramsListener = { KitLayer::created, KitLayer::failed };
   const struct wl_buffer_listener bufferListener = { KitLayer::release };
   const struct wl_callback_listener frameListener = { KitLayer::frameDone };
}

/* -- surfaces --------------------------------------------------------------- */

VkSurfaceKHR IndiumKit::createXlibSurface(void *, unsigned long) {
   INDIUM_AGX_NOT_IMPLEMENTED("IndiumKit::createXlibSurface (Xlib windows)");
   return VK_NULL_HANDLE;
}

VkSurfaceKHR IndiumKit::createWaylandSurface(void *display, void *surface) {
   if (!display || !surface)
      return VK_NULL_HANDLE;
   return new VkSurfaceKHR_T { static_cast<struct wl_display *>(display), static_cast<struct wl_surface *>(surface) };
}

void IndiumKit::destroySurface(VkSurfaceKHR surface) {
   delete surface;
}

bool IndiumKit::canPresent(const std::shared_ptr<Indium::Device> &device, VkSurfaceKHR surface) {
   return surface != VK_NULL_HANDLE && std::dynamic_pointer_cast<Device>(device) != nullptr;
}

std::shared_ptr<IndiumKit::Layer> IndiumKit::Layer::make(VkSurfaceKHR surface, std::shared_ptr<Indium::Device> device,
                                                        size_t framebufferWidth, size_t framebufferHeight) {
   auto ours = std::dynamic_pointer_cast<Device>(device);
   if (!ours || surface == VK_NULL_HANDLE)
      return nullptr;
   auto layer = std::make_shared<KitLayer>(ours, surface, framebufferWidth, framebufferHeight);
   if (!layer->init()) {
      /* the surface stays the caller's */
      layer->abandonSurfaceForFailedInit();
      return nullptr;
   }
   return layer;
}

/* -- the layer --------------------------------------------------------------- */

void KitLayer::global(void *data, struct wl_registry *registry, uint32_t name, const char *interface, uint32_t version) {
   auto *self = static_cast<KitLayer *>(data);
   /* version 3: the format and modifier events (deprecated from 4 on, where
    * feedback objects replace them) */
   if (!std::strcmp(interface, zwp_linux_dmabuf_v1_interface.name) && version >= 3 && !self->_dmabuf) {
      self->_dmabuf = static_cast<struct zwp_linux_dmabuf_v1 *>(
         wl_registry_bind(registry, name, &zwp_linux_dmabuf_v1_interface, 3));
      zwp_linux_dmabuf_v1_add_listener(self->_dmabuf, &dmabufListener, self);
   }
}

void KitLayer::modifier(void *data, struct zwp_linux_dmabuf_v1 *, uint32_t format, uint32_t hi, uint32_t lo) {
   static_cast<KitLayer *>(data)->_modifiers[format].push_back(uint64_t(hi) << 32 | lo);
}

void KitLayer::created(void *data, struct zwp_linux_buffer_params_v1 *, struct wl_buffer *buffer) {
   auto *self = static_cast<KitLayer *>(data);
   self->_created = buffer;
   self->_answered = true;
}

void KitLayer::failed(void *data, struct zwp_linux_buffer_params_v1 *) {
   auto *self = static_cast<KitLayer *>(data);
   self->_created = nullptr;
   self->_answered = true;
}

/* INDIUM_KIT_STATS (set: log waits over 20 ms, late presents, and a
 * timeline of commits, releases and polls) */
static bool statsOn() {
   static const bool on = getenv("INDIUM_KIT_STATS") != nullptr;
   return on;
}

/* milliseconds of the steady clock, for the timeline */
static long long statsNow() {
   return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now().time_since_epoch()).count() % 100000;
}

void KitLayer::release(void *data, struct wl_buffer *) {
   auto *image = static_cast<Image *>(data);
   image->busy = false;
   if (statsOn())
      log("CAMetalLayer: %lld release %p", statsNow(), (void *)image);
}

void KitLayer::frameDone(void *data, struct wl_callback *callback, uint32_t) {
   auto *self = static_cast<KitLayer *>(data);
   if (self->_frame == callback)
      self->_frame = nullptr;
   wl_callback_destroy(callback);
}

bool KitLayer::init() {
   struct wl_display *display = _surface->display;
   _queue = wl_display_create_queue(display);
   _displayWrapper = static_cast<struct wl_display *>(wl_proxy_create_wrapper(display));
   _surfaceWrapper = static_cast<struct wl_surface *>(wl_proxy_create_wrapper(_surface->surface));
   if (!_queue || !_displayWrapper || !_surfaceWrapper) {
      log("CAMetalLayer: no Wayland event queue");
      return false;
   }
   wl_proxy_set_queue(reinterpret_cast<struct wl_proxy *>(_displayWrapper), _queue);
   wl_proxy_set_queue(reinterpret_cast<struct wl_proxy *>(_surfaceWrapper), _queue);
   _registry = wl_display_get_registry(_displayWrapper);
   wl_registry_add_listener(_registry, &registryListener, this);
   /* the globals, then the dmabuf global's formats */
   if (wl_display_roundtrip_queue(display, _queue) < 0 || !_dmabuf ||
       wl_display_roundtrip_queue(display, _queue) < 0) {
      log("CAMetalLayer: the compositor has no zwp_linux_dmabuf_v1 (version 3 or later)");
      return false;
   }
   if (!supported(_pixelFormat)) {
      log("CAMetalLayer: the compositor takes no GPU-tiled ARGB8888 buffers");
      return false;
   }
   return true;
}

KitLayer::~KitLayer() {
   {
      std::lock_guard<std::mutex> lock(_mutex);
      for (auto &image : _images)
         destroyImage(image.get());
      for (auto &image : _retired)
         destroyImage(image.get());
      _images.clear();
      _retired.clear();
      if (_frame)
         wl_callback_destroy(_frame);
      if (_dmabuf)
         zwp_linux_dmabuf_v1_destroy(_dmabuf);
      if (_registry)
         wl_registry_destroy(_registry);
      if (_surfaceWrapper)
         wl_proxy_wrapper_destroy(_surfaceWrapper);
      if (_displayWrapper)
         wl_proxy_wrapper_destroy(_displayWrapper);
      if (_queue)
         wl_event_queue_destroy(_queue);
   }
   delete _surface;
}

bool KitLayer::supported(Indium::PixelFormat format) const {
   const uint32_t fourcc = fourccOf(format);
   if (!fourcc || !agx_metal_pixel_format_handled(unsigned(format)))
      return false;
   auto it = _modifiers.find(fourcc);
   if (it == _modifiers.end())
      return false;
   for (uint64_t m : it->second)
      if (m == DRM_FORMAT_MOD_APPLE_GPU_TILED)
         return true;
   return false;
}

void KitLayer::destroyImage(Image *image) {
   if (image->buffer)
      wl_buffer_destroy(image->buffer);
   image->buffer = nullptr;
   image->texture.reset();
}

/* the images of the old size or format: freed once the compositor and the
 * application are done with them */
void KitLayer::retireImages() {
   for (auto &image : _images) {
      if (image->acquired || image->busy) {
         image->retired = true;
         _retired.push_back(std::move(image));
      } else {
         destroyImage(image.get());
      }
   }
   _images.clear();
}

KitLayer::Image *KitLayer::current(const void *token) {
   for (auto &image : _images)
      if (image.get() == token)
         return image.get();
   for (auto &image : _retired)
      if (image.get() == token)
         image->acquired = false;
   reapRetired();
   return nullptr;
}

void KitLayer::reapRetired() {
   for (auto it = _retired.begin(); it != _retired.end();) {
      if (!(*it)->acquired && !(*it)->busy) {
         destroyImage(it->get());
         it = _retired.erase(it);
      } else {
         ++it;
      }
   }
}

/* imageCount drawables for the application and one the compositor shows
 * meanwhile (my choice) */
bool KitLayer::createImages() {
   const uint32_t fourcc = fourccOf(_pixelFormat);
   const unsigned count = _imageCount + 1;
   for (unsigned i = 0; i < count; i++) {
      auto descriptor = Indium::TextureDescriptor::texture2DDescriptor(_pixelFormat, _width, _height, false);
      descriptor.usage = Indium::TextureUsage::RenderTarget | Indium::TextureUsage::ShaderRead;
      auto texture = _device->createTexture(descriptor, true);
      if (!texture)
         return false;
      const int fd = texture->exportFd();
      if (fd < 0) {
         log("CAMetalLayer: exporting a drawable's memory failed");
         return false;
      }
      struct zwp_linux_buffer_params_v1 *params = zwp_linux_dmabuf_v1_create_params(_dmabuf);
      zwp_linux_buffer_params_v1_add_listener(params, &paramsListener, this);
      const uint64_t modifier = DRM_FORMAT_MOD_APPLE_GPU_TILED;
      zwp_linux_buffer_params_v1_add(params, fd, 0, 0, agx_metal_image_wsi_stride(texture->image()),
                                     uint32_t(modifier >> 32), uint32_t(modifier));
      _answered = false;
      _created = nullptr;
      zwp_linux_buffer_params_v1_create(params, int32_t(_width), int32_t(_height), fourcc, 0);
      while (!_answered) {
         if (wl_display_roundtrip_queue(_surface->display, _queue) < 0) {
            _broken = true;
            break;
         }
      }
      zwp_linux_buffer_params_v1_destroy(params);
      close(fd);
      if (!_created) {
         log("CAMetalLayer: the compositor refused a %zux%zu drawable (format %zu, GPU tiled)", _width, _height,
             size_t(_pixelFormat));
         return false;
      }
      auto image = std::make_unique<Image>();
      image->layer = this;
      image->texture = std::move(texture);
      image->buffer = _created;
      wl_buffer_add_listener(image->buffer, &bufferListener, image.get());
      _images.push_back(std::move(image));
   }
   return true;
}

/* LOCK (the layer's mutex, held) is let go while waiting for the
 * connection: present(), on a command buffer's completion thread, takes it,
 * and the compositor releases a buffer only once a newer one is attached,
 * so waiting with it held stalls until the timeout. The listeners run with
 * it held (wl_display_dispatch_queue_pending). */
bool KitLayer::dispatch(std::unique_lock<std::mutex> &lock, int timeoutMs) {
   struct wl_display *display = _surface->display;
   /* Events another thread read for this queue (the application's own
    * reading of the connection) are dispatched and the caller looks again,
    * without waiting for more */
   if (wl_display_prepare_read_queue(display, _queue) != 0)
      return wl_display_dispatch_queue_pending(display, _queue) >= 0;
   if (wl_display_flush(display) < 0 && errno != EAGAIN) {
      wl_display_cancel_read(display);
      return false;
   }
   struct pollfd pfd = { wl_display_get_fd(display), POLLIN, 0 };
   lock.unlock();
   const long long t0 = statsNow();
   const int ready = poll(&pfd, 1, timeoutMs);
   const long long t1 = statsNow();
   const int read = ready > 0 ? wl_display_read_events(display) : (wl_display_cancel_read(display), 0);
   if (statsOn())
      log("CAMetalLayer: %lld poll %d ms -> %d after %lld ms, read %d after %lld ms", t0, timeoutMs, ready,
          t1 - t0, read, statsNow() - t1);
   lock.lock();
   if (read < 0)
      return false;
   return wl_display_dispatch_queue_pending(display, _queue) >= 0;
}

std::shared_ptr<IndiumKit::Drawable> KitLayer::nextDrawable(uint64_t timeoutNanoseconds) {
   using clock = std::chrono::steady_clock;
   const auto start = clock::now();
   const auto deadline = timeoutNanoseconds >= uint64_t(INT64_MAX) / 2
                            ? clock::time_point::max()
                            : start + std::chrono::nanoseconds(timeoutNanoseconds);
   /* display sync: wait for the frame callback of the last present, at most
    * 100 ms (my choice: a hidden surface gets none, and a game must not
    * stop for it) */
   const auto frameDeadline = std::min(deadline, start + std::chrono::milliseconds(100));

   std::unique_lock<std::mutex> lock(_mutex);
   if (_broken)
      return nullptr;
   reapRetired();
   if (_dirty) {
      retireImages();
      if (!createImages()) {
         for (auto &image : _images)
            destroyImage(image.get());
         _images.clear();
         return nullptr;
      }
      _dirty = false;
   }
   for (;;) {
      const auto now = clock::now();
      const bool frameWait = _displaySync && _frame && now < frameDeadline;
      if (!frameWait) {
         for (auto &image : _images) {
            if (!image->acquired && !image->busy) {
               image->acquired = true;
               image->acquiredAt = now;
               const auto waited = std::chrono::duration_cast<std::chrono::milliseconds>(now - start).count();
               if (statsOn() && waited > 20)
                  log("CAMetalLayer: nextDrawable waited %lld ms (%s)", (long long)waited, _waitWhy.c_str());
               return std::make_shared<KitDrawable>(shared_from_this(), image.get(), image->texture);
            }
         }
      }
      if (statsOn()) {
         _waitWhy = frameWait ? "frame callback" : "images";
         for (auto &image : _images)
            _waitWhy += image->acquired ? " A" : image->busy ? " B" : " -";
      }
      if (now >= deadline)
         return nullptr;
      const auto until = frameWait ? frameDeadline : deadline;
      const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(until - now).count();
      if (!dispatch(lock, int(std::min<long long>(std::max<long long>(left, 1), 1000)))) {
         log("CAMetalLayer: the Wayland connection failed");
         _broken = true;
         return nullptr;
      }
      reapRetired();
   }
}

bool KitLayer::present(const void *token) {
   std::lock_guard<std::mutex> lock(_mutex);
   Image *found = current(token);
   if (!found)
      return false;
   Image &image = *found;
   image.acquired = false;
   if (statsOn()) {
      const auto held = std::chrono::duration_cast<std::chrono::milliseconds>(
         std::chrono::steady_clock::now() - image.acquiredAt).count();
      if (held > 50)
         log("CAMetalLayer: presented %lld ms after the drawable was handed out", (long long)held);
   }
   if (_broken)
      return false;
   wl_surface_attach(_surfaceWrapper, image.buffer, 0, 0);
   /* the whole buffer, by its size (a compositor may clip an INT32_MAX
    * rectangle into nothing) */
   const int32_t w = int32_t(image.texture->width()), h = int32_t(image.texture->height());
   if (wl_proxy_get_version(reinterpret_cast<struct wl_proxy *>(_surfaceWrapper)) >= 4)
      wl_surface_damage_buffer(_surfaceWrapper, 0, 0, w, h);
   else
      wl_surface_damage(_surfaceWrapper, 0, 0, w, h);
   if (_displaySync) {
      if (_frame)
         wl_callback_destroy(_frame);
      _frame = wl_surface_frame(_surfaceWrapper);
      wl_callback_add_listener(_frame, &frameListener, this);
   }
   wl_surface_commit(_surfaceWrapper);
   image.busy = true;
   if (statsOn())
      log("CAMetalLayer: %lld commit %p", statsNow(), (void *)&image);
   if (wl_display_flush(_surface->display) < 0 && errno != EAGAIN) {
      _broken = true;
      return false;
   }
   return true;
}

void KitLayer::abandon(const void *token) {
   std::lock_guard<std::mutex> lock(_mutex);
   if (Image *image = current(token))
      image->acquired = false;
}

Indium::PixelFormat KitLayer::pixelFormat() {
   std::lock_guard<std::mutex> lock(_mutex);
   return _pixelFormat;
}

bool KitLayer::setPixelFormat(Indium::PixelFormat format) {
   std::lock_guard<std::mutex> lock(_mutex);
   if (format == _pixelFormat)
      return true;
   if (!supported(format))
      return false;
   _pixelFormat = format;
   _dirty = true;
   return true;
}

void KitLayer::setFramebufferSize(size_t width, size_t height) {
   std::lock_guard<std::mutex> lock(_mutex);
   width = std::max<size_t>(width, 1);
   height = std::max<size_t>(height, 1);
   if (width != _width || height != _height) {
      _width = width;
      _height = height;
      _dirty = true;
   }
}

size_t KitLayer::framebufferWidth() {
   std::lock_guard<std::mutex> lock(_mutex);
   return _width;
}

size_t KitLayer::framebufferHeight() {
   std::lock_guard<std::mutex> lock(_mutex);
   return _height;
}

void KitLayer::setImageCount(uint32_t count) {
   std::lock_guard<std::mutex> lock(_mutex);
   count = std::max(count, 1u);
   if (count != _imageCount) {
      _imageCount = count;
      _dirty = true;
   }
}

/* the images are render targets and sampled either way */
void KitLayer::setFramebufferOnly(bool) {}

void KitLayer::setDisplaySyncEnabled(bool enabled) {
   std::lock_guard<std::mutex> lock(_mutex);
   _displaySync = enabled;
}

void KitLayer::setHdrMetadata(const IndiumKit::HdrMetadata &metadata) {
   if (metadata.transfer != IndiumKit::HdrTransferFunction::None)
      INDIUM_AGX_NOT_IMPLEMENTED("IndiumKit::Layer::setHdrMetadata (HDR transfer functions)");
}

/* sRGB only: the compositor gets no colour space (no colour-management
 * protocol is used), which it takes as sRGB */
bool KitLayer::setColorSpace(IndiumKit::ColorSpace colorSpace, bool extendedDynamicRange) {
   if (colorSpace == IndiumKit::ColorSpace::SRGB && !extendedDynamicRange)
      return true;
   INDIUM_AGX_NOT_IMPLEMENTED("IndiumKit::Layer::setColorSpace (other than sRGB)");
   return false;
}

/* -- drawables --------------------------------------------------------------- */

KitDrawable::~KitDrawable() {
   if (!_presented) {
      if (auto layer = _layer.lock())
         layer->abandon(_image);
   }
}

void KitDrawable::present() {
   if (_presented.exchange(true))
      return;
   auto layer = _layer.lock();
   const bool shown = layer && layer->present(_image);
   if (tracing()) {
      log("trace: present drawable texture %p: %s", (void *)_texture.get(),
          shown ? "shown" : "not shown");
      /* every 120th: a few texels of the drawable and of the last float
       * colour target rendered (render.cpp traceFloatTarget) */
      static std::atomic<unsigned> presents{0};
      if (_texture && presents++ % 120 == 0) {
         const size_t w = _texture->width(), h = _texture->height();
         log("trace: drawable texels centre %s quarter %s corner %s",
             _texture->traceTexel(w / 2, h / 2).c_str(), _texture->traceTexel(w / 4, h / 4).c_str(),
             _texture->traceTexel(8, 8).c_str());
         for (const auto &t : traceWatchedTextures()) {
            const size_t tw = t->width(), th = t->height();
            log("trace: watched %p fmt %zu %zux%zu texels centre %s quarter %s 3/4 %s corner %s",
                (void *)t.get(), size_t(t->pixelFormat()), tw, th,
                t->traceTexel(tw / 2, th / 2).c_str(), t->traceTexel(tw / 4, th / 4).c_str(),
                t->traceTexel(tw * 3 / 4, th * 3 / 4).c_str(), t->traceTexel(0, 0).c_str());
         }
         if (auto f = traceFloatTarget()) {
            const size_t fw = f->width(), fh = f->height();
            log("trace: float target %p texels centre %s quarter %s corner %s", (void *)f.get(),
                f->traceTexel(fw / 2, fh / 2).c_str(), f->traceTexel(fw / 4, fh / 4).c_str(),
                f->traceTexel(8, 8).c_str());
         }
      }
   }
   if (_callback) {
      auto callback = std::move(_callback);
      _callback = nullptr;
      callback(shown);
   }
}
