/*
 * Copyright 2026 the m5-metal authors
 * SPDX-License-Identifier: MIT
 *
 * indium_test: indium-agx through Darling's Indium interface alone, the
 * calls Metal.framework makes for a compute kernel. With runtest.metallib
 * (m1n1-env tools/wow/darwin/metal/test/runtest.metal):
 *
 *   mul_add   buffer 0 = 0..255, buffer 1 = out; dispatchThreads 256 in
 *             groups of 64; out[i] == i*3+7
 *   cmul      the same with setBytes({5, 11}) at index 2; out[i] == i*5+11
 *   tex_read  a 64x4 R32Uint texture holding i*2+1 (replaceRegion) at
 *             texture 0; out[i] == i*2+1
 *   tex_sample  a 64x4 R32Float texture holding i*4+3 at texture 1, a
 *             nearest, clamped sampler at sampler 0 (with LOD clamps);
 *             out[i] == i*4+3
 *   tex_write a writable 64x4 R32Uint texture at texture 2 written id*5+1 by
 *             the kernel, read back with getBytes
 *   getBytes  replaceRegion and getBytes round trips (no GPU work): an
 *             RGBA8Unorm 37x19 texture with three levels, a sub-region, a
 *             BGRA8Unorm_sRGB texture and a 2D array of RGBA16Float
 *   refusals  newTexture of a BC1 or 3D texture, a sampler with
 *             ClampToZero and an opaque white border, host access to a
 *             private texture and an out-of-range region all fail;
 *             dispatchThreads over partial threadgroups throws, an empty
 *             command buffer completes (no GPU work)
 *   --chain   also: two encoders in one command buffer, mul_add 0..255 ->
 *             mid, then mul_add mid -> out with dispatchThreadgroups(4, 64);
 *             out[i] == (i*3+7)*3+7
 *
 * usage: indium_test FILE.metallib [--chain]
 */

#include <indium/indium.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
   const unsigned N = 256;
   const Indium::ResourceOptions shared = Indium::ResourceOptions::StorageModeShared;

   std::shared_ptr<Indium::Device> device;
   std::shared_ptr<Indium::Library> library;
   std::shared_ptr<Indium::CommandQueue> queue;

   std::shared_ptr<Indium::ComputePipelineState> pipeline(const char *name) {
      auto function = library->newFunction(name);
      if (!function) {
         std::printf("%s: no such function\n", name);
         return nullptr;
      }
      if (function->functionType() != Indium::FunctionType::Kernel) {
         std::printf("%s: function type %zu, not a kernel\n", name,
                     static_cast<size_t>(function->functionType()));
         return nullptr;
      }
      auto state = device->newComputePipelineState(function);
      if (state)
         std::printf("%s: pipeline: maxTotalThreadsPerThreadgroup %zu, threadExecutionWidth %zu, "
                     "staticThreadgroupMemoryLength %zu\n",
                     name, state->maxTotalThreadsPerThreadgroup(), state->threadExecutionWidth(),
                     state->staticThreadgroupMemoryLength());
      else
         std::printf("%s: no pipeline\n", name);
      return state;
   }

   std::shared_ptr<Indium::Buffer> input() {
      std::vector<uint32_t> in(N);
      for (unsigned i = 0; i < N; i++)
         in[i] = i;
      return device->newBuffer(in.data(), N * 4, shared);
   }

   std::shared_ptr<Indium::Buffer> output() {
      auto buffer = device->newBuffer(N * 4, shared);
      if (buffer) {
         auto *out = static_cast<uint32_t *>(buffer->contents());
         for (unsigned i = 0; i < N; i++)
            out[i] = 0xdeadbeef;
      }
      return buffer;
   }

   /* commits, waits, and checks the completed handler ran */
   bool run(const std::shared_ptr<Indium::CommandBuffer> &buffer, const char *what) {
      auto handled = std::make_shared<std::atomic<bool>>(false);
      buffer->addCompletedHandler([handled](std::shared_ptr<Indium::CommandBuffer>) { *handled = true; });
      buffer->commit();
      buffer->waitUntilCompleted();
      /* the handlers run after the waiters are woken */
      for (int i = 0; i < 1000 && !*handled; i++)
         std::this_thread::sleep_for(std::chrono::milliseconds(1));
      if (!*handled) {
         std::printf("%s: the completed handler did not run\n", what);
         return false;
      }
      return true;
   }

   bool check(const char *what, const std::shared_ptr<Indium::Buffer> &buffer, uint32_t (*want)(uint32_t)) {
      const auto *out = static_cast<const uint32_t *>(buffer->contents());
      unsigned bad = 0;
      for (unsigned i = 0; i < N; i++) {
         if (out[i] != want(i) && bad++ < 8)
            std::printf("%s: out[%u] = %#x, expected %#x\n", what, i, out[i], want(i));
      }
      std::printf("%s: out[0..7] =", what);
      for (unsigned i = 0; i < 8; i++)
         std::printf(" %#x", out[i]);
      std::printf("\n%s: %s: %u of %u wrong\n", what, bad ? "FAIL" : "PASS", bad, N);
      return !bad;
   }

   bool testMulAdd() {
      auto state = pipeline("mul_add");
      auto in = input(), out = output();
      if (!state || !in || !out)
         return false;
      auto buffer = queue->commandBuffer();
      auto encoder = buffer->computeCommandEncoder();
      encoder->setComputePipelineState(state);
      encoder->setBuffer(in, 0, 0);
      encoder->setBuffer(out, 0, 1);
      encoder->dispatchThreads(Indium::Size { N, 1, 1 }, Indium::Size { 64, 1, 1 });
      encoder->endEncoding();
      return run(buffer, "mul_add") &&
             check("mul_add", out, [](uint32_t i) { return i * 3 + 7; });
   }

   bool testCmul() {
      auto state = pipeline("cmul");
      auto in = input(), out = output();
      if (!state || !in || !out)
         return false;
      const uint32_t factors[2] = { 5, 11 };
      auto buffer = queue->commandBuffer();
      auto encoder = buffer->computeCommandEncoder();
      encoder->setComputePipelineState(state);
      encoder->setBuffer(in, 0, 0);
      encoder->setBuffer(out, 0, 1);
      encoder->setBytes(factors, sizeof(factors), 2);
      encoder->dispatchThreads(Indium::Size { N, 1, 1 }, Indium::Size { 64, 1, 1 });
      encoder->endEncoding();
      return run(buffer, "cmul") && check("cmul", out, [](uint32_t i) { return i * 5 + 11; });
   }

   /* What is not implemented says so instead of pretending; nothing here
    * reaches the GPU (the command buffer has no dispatch). */
   bool testRefusals() {
      bool ok = true;
      auto bc1 = Indium::TextureDescriptor::texture2DDescriptor(Indium::PixelFormat::BC1_RGBA, 64, 64, false);
      if (device->newTexture(bc1)) {
         std::printf("refusals: newTexture made a BC1 texture\n");
         ok = false;
      }
      auto volume = Indium::TextureDescriptor {};
      volume.textureType = Indium::TextureType::e3D;
      volume.width = volume.height = volume.depth = 4;
      if (device->newTexture(volume)) {
         std::printf("refusals: newTexture made a 3D texture\n");
         ok = false;
      }
      Indium::SamplerDescriptor twoBorders;
      twoBorders.sAddressMode = Indium::SamplerAddressMode::ClampToZero;
      twoBorders.tAddressMode = Indium::SamplerAddressMode::ClampToBorderColor;
      twoBorders.borderColor = Indium::SamplerBorderColor::OpaqueWhite;
      if (device->newSamplerState(twoBorders)) {
         std::printf("refusals: newSamplerState made a sampler of two borders\n");
         ok = false;
      }
      auto privateDescriptor = Indium::TextureDescriptor::texture2DDescriptor(Indium::PixelFormat::R32Float, 8, 8, false);
      privateDescriptor.resourceOptions = Indium::ResourceOptions::StorageModePrivate;
      auto privateTexture = device->newTexture(privateDescriptor);
      if (!privateTexture) {
         std::printf("refusals: no private texture\n");
         ok = false;
      } else {
         float texel = 0;
         bool threw = false;
         try {
            privateTexture->getBytes(Indium::Region::make2D(0, 0, 1, 1), 0, &texel, 4);
         } catch (const std::runtime_error &) {
            threw = true;
         }
         if (!threw) {
            std::printf("refusals: getBytes of a private texture did not throw\n");
            ok = false;
         }
      }
      auto small = device->newTexture(Indium::TextureDescriptor::texture2DDescriptor(Indium::PixelFormat::R32Float, 8, 8, false));
      if (small) {
         std::vector<float> texels(9 * 9);
         bool threw = false;
         try {
            small->replaceRegion(Indium::Region::make2D(0, 0, 9, 9), 0, texels.data(), 9 * 4);
         } catch (const std::runtime_error &) {
            threw = true;
         }
         if (!threw) {
            std::printf("refusals: replaceRegion past the texture did not throw\n");
            ok = false;
         }
      } else {
         ok = false;
      }
      auto state = pipeline("store_id");
      if (!state)
         return false;
      auto buffer = queue->commandBuffer();
      auto encoder = buffer->computeCommandEncoder();
      encoder->setComputePipelineState(state);
      bool threw = false;
      try {
         encoder->dispatchThreads(Indium::Size { 100, 1, 1 }, Indium::Size { 64, 1, 1 });
      } catch (const std::invalid_argument &) {
         threw = true;
      }
      if (!threw) {
         std::printf("refusals: dispatchThreads over partial threadgroups did not throw\n");
         ok = false;
      }
      encoder->endEncoding();
      /* an empty command buffer completes, its handler runs */
      ok = run(buffer, "refusals (empty command buffer)") && ok;
      std::printf("refusals: %s\n", ok ? "PASS" : "FAIL");
      return ok;
   }

   bool testChain() {
      auto state = pipeline("mul_add");
      auto in = input(), mid = output(), out = output();
      if (!state || !in || !mid || !out)
         return false;
      auto buffer = queue->commandBuffer();
      auto first = buffer->computeCommandEncoder();
      first->setComputePipelineState(state);
      first->setBuffer(in, 0, 0);
      first->setBuffer(mid, 0, 1);
      first->dispatchThreads(Indium::Size { N, 1, 1 }, Indium::Size { 64, 1, 1 });
      first->endEncoding();
      auto second = buffer->computeCommandEncoder();
      second->setComputePipelineState(state);
      second->setBuffer(mid, 0, 0);
      second->setBuffer(out, 0, 1);
      second->dispatchThreadgroups(Indium::Size { N / 64, 1, 1 }, Indium::Size { 64, 1, 1 });
      second->endEncoding();
      return run(buffer, "chain") &&
             check("chain", out, [](uint32_t i) { return (i * 3 + 7) * 3 + 7; });
   }

   /* a 64 x N/64 texture of FORMAT, shared, its texels uploaded */
   std::shared_ptr<Indium::Texture> texture64(Indium::PixelFormat format, Indium::TextureUsage usage,
                                              const void *texels) {
      auto descriptor = Indium::TextureDescriptor::texture2DDescriptor(format, 64, N / 64, false);
      descriptor.resourceOptions = shared;
      descriptor.usage = usage;
      auto texture = device->newTexture(descriptor);
      if (texture && texels)
         texture->replaceRegion(Indium::Region::make2D(0, 0, 64, N / 64), 0, texels, 64 * 4);
      return texture;
   }

   bool testTexRead() {
      auto state = pipeline("tex_read");
      std::vector<uint32_t> texels(N);
      for (unsigned i = 0; i < N; i++)
         texels[i] = i * 2 + 1;
      auto texture = texture64(Indium::PixelFormat::R32Uint, Indium::TextureUsage::ShaderRead, texels.data());
      auto out = output();
      if (!state || !texture || !out) {
         std::printf("tex_read: %s\n", texture ? "setup failed" : "no texture");
         return false;
      }
      std::printf("tex_read: texture %zux%zu, %zu level, format %zu, %zu bytes\n", texture->width(),
                  texture->height(), texture->mipmapLevelCount(),
                  static_cast<size_t>(texture->pixelFormat()), texture->allocatedSize());
      auto buffer = queue->commandBuffer();
      auto encoder = buffer->computeCommandEncoder();
      encoder->setComputePipelineState(state);
      encoder->setTexture(texture, 0);
      encoder->setBuffer(out, 0, 1);
      encoder->dispatchThreads(Indium::Size { N, 1, 1 }, Indium::Size { 64, 1, 1 });
      encoder->endEncoding();
      return run(buffer, "tex_read") && check("tex_read", out, [](uint32_t i) { return i * 2 + 1; });
   }

   bool testTexSample() {
      auto state = pipeline("tex_sample");
      std::vector<float> texels(N);
      for (unsigned i = 0; i < N; i++)
         texels[i] = float(i * 4 + 3);
      auto texture = texture64(Indium::PixelFormat::R32Float, Indium::TextureUsage::ShaderRead, texels.data());
      /* the default: nearest, not mipmapped, clamped to the edge */
      auto sampler = device->newSamplerState(Indium::SamplerDescriptor {});
      auto out = output();
      if (!state || !texture || !sampler || !out) {
         std::printf("tex_sample: %s\n", !texture ? "no texture" : !sampler ? "no sampler" : "setup failed");
         return false;
      }
      auto buffer = queue->commandBuffer();
      auto encoder = buffer->computeCommandEncoder();
      encoder->setComputePipelineState(state);
      encoder->setTexture(texture, 1);
      /* with LOD clamps: a clamped copy of the sampler */
      encoder->setSamplerState(sampler, 0.0f, std::numeric_limits<float>::max(), 0);
      encoder->setBuffer(out, 0, 1);
      encoder->dispatchThreads(Indium::Size { N, 1, 1 }, Indium::Size { 64, 1, 1 });
      encoder->endEncoding();
      return run(buffer, "tex_sample") && check("tex_sample", out, [](uint32_t i) { return i * 4 + 3; });
   }

   bool testTexWrite() {
      auto state = pipeline("tex_write");
      std::vector<uint32_t> texels(N, 0xdeadbeef);
      auto texture = texture64(Indium::PixelFormat::R32Uint,
                               Indium::TextureUsage::ShaderRead | Indium::TextureUsage::ShaderWrite,
                               texels.data());
      if (!state || !texture) {
         std::printf("tex_write: %s\n", texture ? "setup failed" : "no texture");
         return false;
      }
      auto buffer = queue->commandBuffer();
      auto encoder = buffer->computeCommandEncoder();
      encoder->setComputePipelineState(state);
      encoder->setTexture(texture, 2);
      encoder->dispatchThreads(Indium::Size { N, 1, 1 }, Indium::Size { 64, 1, 1 });
      encoder->endEncoding();
      if (!run(buffer, "tex_write"))
         return false;
      /* the texels back into a buffer's memory, for check */
      auto out = output();
      if (!out)
         return false;
      texture->getBytes(Indium::Region::make2D(0, 0, 64, N / 64), 0, out->contents(), 64 * 4);
      return check("tex_write", out, [](uint32_t i) { return i * 5 + 1; });
   }

   /* a byte pattern of level LEVEL, layer LAYER */
   uint8_t pattern(size_t i, size_t level, size_t layer) {
      return uint8_t(i * 7 + level * 31 + layer * 101 + (i >> 8) * 3);
   }

   bool roundTrip(const char *what, Indium::PixelFormat format, size_t texel, Indium::TextureType type,
                  size_t width, size_t height, size_t layers, size_t levels) {
      Indium::TextureDescriptor descriptor;
      descriptor.textureType = type;
      descriptor.pixelFormat = format;
      descriptor.width = width;
      descriptor.height = height;
      descriptor.arrayLength = layers;
      descriptor.mipmapLevelCount = levels;
      auto texture = device->newTexture(descriptor);
      if (!texture) {
         std::printf("getBytes: %s: no texture\n", what);
         return false;
      }
      unsigned bad = 0;
      for (size_t layer = 0; layer < layers; layer++) {
         for (size_t level = 0; level < levels; level++) {
            const size_t w = std::max<size_t>(width >> level, 1), h = std::max<size_t>(height >> level, 1);
            /* rows a few bytes longer than the region's */
            const size_t pitch = w * texel + 4 * texel;
            std::vector<uint8_t> in(pitch * h), back(pitch * h, 0xcd);
            for (size_t i = 0; i < in.size(); i++)
               in[i] = pattern(i, level, layer);
            const auto region = Indium::Region::make2D(0, 0, w, h);
            texture->replaceRegion(region, level, layer, in.data(), pitch, 0);
            texture->getBytes(region, level, layer, back.data(), pitch, 0);
            for (size_t y = 0; y < h; y++) {
               if (std::memcmp(&in[y * pitch], &back[y * pitch], w * texel) && bad++ < 4)
                  std::printf("getBytes: %s: layer %zu level %zu row %zu differs\n", what, layer, level, y);
            }
         }
      }
      /* a sub-region of level 0, layer 0, read back inside the whole */
      if (width > 4 && height > 4) {
         const size_t sx = 3, sy = 2, sw = width - 4, sh = height - 3;
         std::vector<uint8_t> sub(sw * sh * texel);
         for (size_t i = 0; i < sub.size(); i++)
            sub[i] = uint8_t(0xa5 ^ i);
         texture->replaceRegion(Indium::Region::make2D(sx, sy, sw, sh), 0, 0, sub.data(), sw * texel, 0);
         std::vector<uint8_t> whole(width * height * texel);
         texture->getBytes(Indium::Region::make2D(0, 0, width, height), 0, 0, whole.data(), width * texel, 0);
         const size_t pitch = width * texel + 4 * texel;
         for (size_t y = 0; y < height; y++) {
            for (size_t x = 0; x < width; x++) {
               const bool inside = x >= sx && x < sx + sw && y >= sy && y < sy + sh;
               const uint8_t *want = inside ? &sub[((y - sy) * sw + (x - sx)) * texel] : nullptr;
               uint8_t outside[16];
               if (!inside) {
                  for (size_t b = 0; b < texel; b++)
                     outside[b] = pattern(y * pitch + x * texel + b, 0, 0);
                  want = outside;
               }
               if (std::memcmp(&whole[(y * width + x) * texel], want, texel) && bad++ < 4)
                  std::printf("getBytes: %s: texel (%zu, %zu) after the sub-region differs\n", what, x, y);
            }
         }
      }
      std::printf("getBytes: %s %zux%zu, %zu layers, %zu levels: %s\n", what, width, height, layers, levels,
                  bad ? "FAIL" : "PASS");
      return !bad;
   }

   bool testGetBytes() {
      bool ok = roundTrip("RGBA8Unorm", Indium::PixelFormat::RGBA8Unorm, 4, Indium::TextureType::e2D, 37, 19, 1, 3);
      ok = roundTrip("BGRA8Unorm_sRGB", Indium::PixelFormat::BGRA8Unorm_sRGB, 4, Indium::TextureType::e2D, 64, 64,
                     1, 7) && ok;
      ok = roundTrip("RGBA16Float array", Indium::PixelFormat::RGBA16Float, 8, Indium::TextureType::e2DArray, 33,
                     17, 3, 2) && ok;
      return ok;
   }
}

int main(int argc, char **argv) {
   if (argc < 2 || argc > 3 || (argc == 3 && std::strcmp(argv[2], "--chain"))) {
      std::fprintf(stderr, "usage: indium_test FILE.metallib [--chain]\n");
      return 2;
   }
   std::ifstream file(argv[1], std::ios::binary);
   std::vector<char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
   if (bytes.empty()) {
      std::fprintf(stderr, "indium_test: cannot read %s\n", argv[1]);
      return 2;
   }

   Indium::init();
   device = Indium::createSystemDefaultDevice();
   if (!device) {
      std::printf("FAIL: no device\n");
      return 1;
   }
   const auto all = Indium::copyAllDevices();
   const auto threads = device->maxThreadsPerThreadgroup();
   std::printf("device: %s (%zu in all, the default first: %s), integrated %s, maxBufferLength %llu, "
               "maxThreadsPerThreadgroup %zux%zux%zu, maxThreadgroupMemoryLength %zu\n",
               device->name().c_str(), all.size(), !all.empty() && all[0] == device ? "yes" : "no",
               device->deviceType() == Indium::DeviceType::IntegratedGPU ? "yes" : "no",
               static_cast<unsigned long long>(device->maxBufferLength()), threads.width,
               threads.height, threads.depth, device->maxThreadgroupMemoryLength());

   library = device->newLibrary(bytes.data(), bytes.size());
   if (!library) {
      std::printf("FAIL: newLibrary\n");
      return 1;
   }
   std::printf("library:");
   for (const auto &name : library->functionNames())
      std::printf(" %s", name.c_str());
   std::printf("\n");
   queue = device->newCommandQueue();

   bool ok = testMulAdd();
   ok = testCmul() && ok;
   ok = testRefusals() && ok;
   ok = testGetBytes() && ok;
   /* the GPU's texture work only after the CPU's copies check out */
   if (ok) {
      ok = testTexRead() && ok;
      ok = testTexSample() && ok;
      ok = testTexWrite() && ok;
   }
   if (argc == 3 && ok)
      ok = testChain() && ok;

   const auto stats = device->statistics();
   std::printf("statistics: %llu bytes in %llu live allocations, %llu made\n",
               static_cast<unsigned long long>(stats.allocatedBytes),
               static_cast<unsigned long long>(stats.liveAllocations),
               static_cast<unsigned long long>(stats.totalAllocations));
   queue.reset();
   library.reset();
   device.reset();
   Indium::finit();
   std::printf("%s\n", ok ? "PASS" : "FAIL");
   return ok ? 0 : 1;
}
