/*
 * Copyright 2026 the m5-metal authors
 * SPDX-License-Identifier: MIT
 *
 * kit_test: indium-agx's IndiumKit layer on a Wayland window, natively. An
 * xdg toplevel "indium kit test" whose surface gets a layer
 * (IndiumKit::createWaylandSurface, Layer::make); FRAMES frames, each a pass
 * cleared to a colour that changes with the frame, the tritest triangle
 * (tri_vs + tri_fs_colour) drawn on it, presented with presentDrawable.
 * Prints how many frames were presented and the rate; the last frame stays
 * up for HOLD seconds (for a screenshot: the window's lower-left half shows
 * the red/green/blue triangle, the rest the last clear colour).
 *
 * usage: kit_test TRITEST.metallib [FRAMES [HOLD]]
 */

#include <indium/indium.hpp>
#include <indium-kit/indium-kit.hpp>

#include <wayland-client.h>
#include "xdg-shell-client-protocol.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace {
   struct wl_compositor *compositor;
   struct wl_subcompositor *subcompositor;
   struct wl_shm *shm;
   struct xdg_wm_base *wmBase;
   bool configured;
   const unsigned W = 320, H = 240;

   void global(void *, struct wl_registry *registry, uint32_t name, const char *interface, uint32_t version) {
      if (!std::strcmp(interface, wl_compositor_interface.name))
         compositor = static_cast<struct wl_compositor *>(wl_registry_bind(registry, name, &wl_compositor_interface, std::min(version, 4u)));
      else if (!std::strcmp(interface, wl_subcompositor_interface.name))
         subcompositor = static_cast<struct wl_subcompositor *>(wl_registry_bind(registry, name, &wl_subcompositor_interface, 1));
      else if (!std::strcmp(interface, wl_shm_interface.name))
         shm = static_cast<struct wl_shm *>(wl_registry_bind(registry, name, &wl_shm_interface, 1));
      else if (!std::strcmp(interface, xdg_wm_base_interface.name))
         wmBase = static_cast<struct xdg_wm_base *>(wl_registry_bind(registry, name, &xdg_wm_base_interface, 1));
   }

   /* a grey W x H wl_shm buffer, for the parent surface of --sub */
   struct wl_buffer *greyBuffer() {
      const size_t size = size_t(W) * H * 4;
      /* named and unlinked at once: Darwin has no SHM_ANON */
      char name[32];
      std::snprintf(name, sizeof(name), "/kit_test.%d", int(getpid()));
      int fd = shm_open(name, O_RDWR | O_CREAT | O_EXCL, 0600);
      shm_unlink(name);
      if (fd < 0 || ftruncate(fd, off_t(size)) != 0)
         return nullptr;
      void *map = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
      if (map == MAP_FAILED)
         return nullptr;
      std::memset(map, 0x80, size);
      munmap(map, size);
      struct wl_shm_pool *pool = wl_shm_create_pool(shm, fd, int32_t(size));
      struct wl_buffer *buffer = wl_shm_pool_create_buffer(pool, 0, W, H, W * 4, WL_SHM_FORMAT_XRGB8888);
      wl_shm_pool_destroy(pool);
      close(fd);
      return buffer;
   }
   void globalRemove(void *, struct wl_registry *, uint32_t) {}
   const struct wl_registry_listener registryListener = { global, globalRemove };

   void ping(void *, struct xdg_wm_base *base, uint32_t serial) { xdg_wm_base_pong(base, serial); }
   const struct xdg_wm_base_listener wmBaseListener = { ping };

   void surfaceConfigure(void *, struct xdg_surface *surface, uint32_t serial) {
      xdg_surface_ack_configure(surface, serial);
      configured = true;
   }
   const struct xdg_surface_listener surfaceListener = { surfaceConfigure };

   void toplevelConfigure(void *, struct xdg_toplevel *, int32_t, int32_t, struct wl_array *) {}
   void toplevelClose(void *, struct xdg_toplevel *) {}
   const struct xdg_toplevel_listener toplevelListener = { toplevelConfigure, toplevelClose };
}

int main(int argc, char **argv) {
   bool sub = false, nosync = false;
   std::vector<const char *> args;
   for (int i = 1; i < argc; i++) {
      if (!std::strcmp(argv[i], "--sub"))
         sub = true;
      else if (!std::strcmp(argv[i], "--nosync"))
         nosync = true;
      else
         args.push_back(argv[i]);
   }
   if (args.empty()) {
      std::fprintf(stderr, "usage: kit_test [--sub] [--nosync] TRITEST.metallib [FRAMES [HOLD]]\n");
      return 2;
   }
   const unsigned frames = args.size() > 1 ? unsigned(std::atoi(args[1])) : 120;
   const unsigned hold = args.size() > 2 ? unsigned(std::atoi(args[2])) : 0;
   std::ifstream file(args[0], std::ios::binary);
   std::vector<char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());

   struct wl_display *display = wl_display_connect(nullptr);
   if (!display) {
      std::printf("FAIL: no Wayland display\n");
      return 1;
   }
   struct wl_registry *registry = wl_display_get_registry(display);
   wl_registry_add_listener(registry, &registryListener, nullptr);
   wl_display_roundtrip(display);
   if (!compositor || !wmBase) {
      std::printf("FAIL: no wl_compositor or xdg_wm_base\n");
      return 1;
   }
   xdg_wm_base_add_listener(wmBase, &wmBaseListener, nullptr);
   struct wl_surface *surface = wl_compositor_create_surface(compositor);
   struct xdg_surface *xsurface = xdg_wm_base_get_xdg_surface(wmBase, surface);
   xdg_surface_add_listener(xsurface, &surfaceListener, nullptr);
   struct xdg_toplevel *toplevel = xdg_surface_get_toplevel(xsurface);
   xdg_toplevel_add_listener(toplevel, &toplevelListener, nullptr);
   xdg_toplevel_set_title(toplevel, "indium kit test");
   xdg_toplevel_set_app_id(toplevel, "indium-kit-test");
   wl_surface_commit(surface);
   while (!configured && wl_display_dispatch(display) >= 0) {
   }

   /* --sub: the layer on a desynchronized subsurface of the window, whose
    * own surface shows a grey wl_shm buffer (as cocotron's Wayland backend
    * gives a CAMetalLayer its surface) */
   struct wl_surface *target = surface;
   if (sub) {
      if (!subcompositor || !shm) {
         std::printf("FAIL: no wl_subcompositor or wl_shm\n");
         return 1;
      }
      wl_surface_attach(surface, greyBuffer(), 0, 0);
      wl_surface_damage(surface, 0, 0, W, H);
      target = wl_compositor_create_surface(compositor);
      struct wl_subsurface *subsurface = wl_subcompositor_get_subsurface(subcompositor, target, surface);
      wl_subsurface_set_desync(subsurface);
      wl_subsurface_set_position(subsurface, 0, 0);
      wl_surface_commit(surface);
      wl_display_roundtrip(display);
   }

   Indium::init();
   auto device = Indium::createSystemDefaultDevice();
   auto library = device ? device->newLibrary(bytes.data(), bytes.size()) : nullptr;
   if (!library) {
      std::printf("FAIL: no device or library\n");
      return 1;
   }
   Indium::RenderPipelineDescriptor d {};
   d.vertexFunction = library->newFunction("tri_vs");
   d.fragmentFunction = library->newFunction("tri_fs_colour");
   d.rasterizationEnabled = true;
   d.rasterSampleCount = 1;
   Indium::RenderPipelineColorAttachmentDescriptor c {};
   c.writeMask = Indium::ColorWriteMask::All;
   c.pixelFormat = Indium::PixelFormat::BGRA8Unorm;
   c.sourceRGBBlendFactor = c.sourceAlphaBlendFactor = Indium::BlendFactor::One;
   c.destinationRGBBlendFactor = c.destinationAlphaBlendFactor = Indium::BlendFactor::Zero;
   d.colorAttachments.push_back(c);
   auto pipeline = device->newRenderPipelineState(d);
   auto queue = device->newCommandQueue();

   VkSurfaceKHR vkSurface = IndiumKit::createWaylandSurface(display, target);
   if (!pipeline || !IndiumKit::canPresent(device, vkSurface)) {
      std::printf("FAIL: no pipeline, or the device cannot present\n");
      return 1;
   }
   auto layer = IndiumKit::Layer::make(vkSurface, device, W, H);
   if (!layer) {
      std::printf("FAIL: Layer::make\n");
      IndiumKit::destroySurface(vkSurface);
      return 1;
   }
   layer->setDisplaySyncEnabled(!nosync);
   std::printf("layer: %zux%zu, pixel format %zu%s%s\n", layer->framebufferWidth(), layer->framebufferHeight(),
               size_t(layer->pixelFormat()), sub ? ", on a subsurface" : "", nosync ? ", no display sync" : "");

   std::atomic<unsigned> presented { 0 }, refused { 0 };
   unsigned acquired = 0;
   const auto start = std::chrono::steady_clock::now();
   for (unsigned f = 0; f < frames; f++) {
      auto drawable = layer->nextDrawable();
      wl_display_dispatch_pending(display);
      wl_display_flush(display);
      if (!drawable) {
         std::printf("frame %u: no drawable\n", f);
         continue;
      }
      acquired++;
      drawable->setPresentCallback([&](bool shown) { (shown ? presented : refused)++; });
      Indium::RenderPassDescriptor rp {};
      Indium::RenderPassColorAttachmentDescriptor ca {};
      ca.texture = drawable->texture();
      ca.loadAction = Indium::LoadAction::Clear;
      ca.storeAction = Indium::StoreAction::Store;
      const double t = double(f) / std::max(frames, 1u);
      ca.clearColor = Indium::ClearColor(0.2 + 0.6 * t, 0.2, 0.8 - 0.6 * t, 1);
      rp.colorAttachments.push_back(ca);
      auto buffer = queue->commandBuffer();
      auto encoder = buffer->renderCommandEncoder(rp);
      if (!encoder) {
         std::printf("FAIL: no render encoder\n");
         return 1;
      }
      encoder->setRenderPipelineState(pipeline);
      encoder->drawPrimitives(Indium::PrimitiveType::Triangle, 0, 3);
      encoder->endEncoding();
      buffer->presentDrawable(drawable);
      buffer->commit();
   }
   queue->commandBuffer()->commit();
   std::this_thread::sleep_for(std::chrono::milliseconds(200));
   const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
   std::printf("frames: %u acquired, %u presented, %u refused in %.2f s (%.1f per second)\n", acquired,
               presented.load(), refused.load(), seconds, presented.load() / seconds);
   const bool ok = frames && presented == frames && refused == 0;
   std::printf("%s\n", ok ? "PASS" : "FAIL");
   std::fflush(stdout);
   for (unsigned i = 0; i < hold * 20; i++) {
      wl_display_dispatch_pending(display);
      wl_display_flush(display);
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
   }
   layer.reset();
   pipeline.reset();
   library.reset();
   queue.reset();
   device.reset();
   Indium::finit();
   xdg_toplevel_destroy(toplevel);
   xdg_surface_destroy(xsurface);
   wl_surface_destroy(surface);
   wl_display_disconnect(display);
   return ok ? 0 : 1;
}
