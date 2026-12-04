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
 *   --render TRITEST.metallib  also render passes into 64x64 targets (m1n1-env
 *             tools/wow/darwin/metal/test/tritest.metal): varyings, a vertex
 *             buffer with indexed draws and a depth attachment, and a
 *             sampled texture then a loading pass with blending and
 *             setVertexBytes; see the test functions
 *
 * usage: indium_test FILE.metallib [--chain] [--render TRITEST.metallib]
 */

#include <indium/indium.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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

   /* -- rendering (--render tritest.metallib) ------------------------------ */

   std::shared_ptr<Indium::Library> triLibrary;
   const unsigned S = 64; /* the targets are S x S */

   std::shared_ptr<Indium::RenderPipelineState>
   renderPipeline(const char *vs, const char *fs, Indium::RenderPipelineDescriptor d) {
      d.vertexFunction = triLibrary->newFunction(vs);
      d.fragmentFunction = triLibrary->newFunction(fs);
      if (!d.vertexFunction || !d.fragmentFunction) {
         std::printf("%s/%s: no such function\n", vs, fs);
         return nullptr;
      }
      auto state = device->newRenderPipelineState(d);
      if (!state)
         std::printf("%s/%s: no render pipeline\n", vs, fs);
      return state;
   }

   Indium::RenderPipelineDescriptor colourTarget() {
      Indium::RenderPipelineDescriptor d {};
      d.rasterizationEnabled = true;
      d.rasterSampleCount = 1;
      Indium::RenderPipelineColorAttachmentDescriptor c {};
      c.writeMask = Indium::ColorWriteMask::All;
      c.pixelFormat = Indium::PixelFormat::RGBA8Unorm;
      c.sourceRGBBlendFactor = c.sourceAlphaBlendFactor = Indium::BlendFactor::One;
      c.destinationRGBBlendFactor = c.destinationAlphaBlendFactor = Indium::BlendFactor::Zero;
      d.colorAttachments.push_back(c);
      return d;
   }

   std::shared_ptr<Indium::Texture> target(Indium::PixelFormat format) {
      auto descriptor = Indium::TextureDescriptor::texture2DDescriptor(format, S, S, false);
      descriptor.usage = Indium::TextureUsage::RenderTarget | Indium::TextureUsage::ShaderRead;
      return device->newTexture(descriptor);
   }

   Indium::RenderPassDescriptor pass(const std::shared_ptr<Indium::Texture> &colour, Indium::LoadAction load) {
      Indium::RenderPassDescriptor d {};
      Indium::RenderPassColorAttachmentDescriptor c {};
      c.texture = colour;
      c.loadAction = load;
      c.storeAction = Indium::StoreAction::Store;
      c.clearColor = Indium::ClearColor(0, 0, 0, 1);
      d.colorAttachments.push_back(c);
      return d;
   }

   /* the RGBA8 texels of TEXTURE */
   std::vector<uint32_t> texels(const std::shared_ptr<Indium::Texture> &texture) {
      std::vector<uint32_t> out(S * S, 0xdeadbeef);
      texture->getBytes(Indium::Region::make2D(0, 0, S, S), 0, out.data(), S * 4);
      return out;
   }

   uint32_t rgba(unsigned r, unsigned g, unsigned b, unsigned a) { return r | g << 8 | b << 16 | a << 24; }

   /* each texel against WANT(x, y), channels within TOLERANCE; texels on
    * the diagonal x == y (a triangle edge through the pixel centres) are
    * left out when SKIP_DIAGONAL */
   template <typename F>
   bool checkTexels(const char *what, const std::vector<uint32_t> &got, F want, unsigned tolerance,
                    bool skipDiagonal) {
      unsigned bad = 0;
      for (unsigned y = 0; y < S; y++) {
         for (unsigned x = 0; x < S; x++) {
            if (skipDiagonal && x == y)
               continue;
            const uint32_t g = got[y * S + x], w = want(x, y);
            bool off = false;
            for (unsigned c = 0; c < 32; c += 8)
               off |= unsigned(std::abs(int((g >> c) & 0xff) - int((w >> c) & 0xff))) > tolerance;
            if (off && bad++ < 8)
               std::printf("%s: (%u, %u) = %08x, expected %08x\n", what, x, y, g, w);
         }
      }
      std::printf("%s: (0,63) %08x (63,0) %08x (20,40) %08x\n", what, got[63 * S], got[63], got[40 * S + 20]);
      std::printf("%s: %s: %u wrong\n", what, bad ? "FAIL" : "PASS", bad);
      return !bad;
   }

   /* tri_vs + tri_fs_colour: the triangle (-1,-1) (1,-1) (-1,1) covers the
    * texels x < y (Metal: NDC y up, window y down); each holds the
    * interpolated vertex colour, red at (-1,-1), green at (1,-1), blue at
    * (-1,1); the rest the clear colour (0,0,0,1) */
   bool testRenderVaryings() {
      auto state = renderPipeline("tri_vs", "tri_fs_colour", colourTarget());
      auto colour = target(Indium::PixelFormat::RGBA8Unorm);
      if (!state || !colour)
         return false;
      auto buffer = queue->commandBuffer();
      auto encoder = buffer->renderCommandEncoder(pass(colour, Indium::LoadAction::Clear));
      if (!encoder)
         return false;
      encoder->setRenderPipelineState(state);
      encoder->drawPrimitives(Indium::PrimitiveType::Triangle, 0, 3);
      encoder->endEncoding();
      if (!run(buffer, "render_varyings"))
         return false;
      return checkTexels("render_varyings", texels(colour), [](unsigned x, unsigned y) {
         if (x >= y)
            return rgba(0, 0, 0, 255);
         const double nx = (x + 0.5) / 32 - 1, ny = 1 - (y + 0.5) / 32;
         const double g = (nx + 1) / 2, b = (ny + 1) / 2, r = 1 - g - b;
         return rgba(unsigned(r * 255 + 0.5), unsigned(g * 255 + 0.5), unsigned(b * 255 + 0.5), 255);
      }, 2, true);
   }

   /* tri_vs_depth + tri_fs_colour from a vertex buffer (float3 position at
    * 0, UChar4Normalized colour at 12, stride 16), indexed (UInt16), into a
    * Depth32Float attachment cleared to 1 with Less and writes: a full
    * quad at z 0.5 green, then one at z 0.8 red (hidden), then the left
    * half at z 0.2 blue. Left half blue, right half green; the depth
    * 0.2 / 0.5 likewise. */
   bool testRenderDepth() {
      auto d = colourTarget();
      d.depthAttachmentPixelFormat = Indium::PixelFormat::Depth32Float;
      Indium::VertexDescriptor vd;
      vd.attributes[0] = Indium::VertexAttributeDescriptor { Indium::VertexFormat::Float3, 0, 0 };
      vd.attributes[1] = Indium::VertexAttributeDescriptor { Indium::VertexFormat::UChar4Normalized, 12, 0 };
      vd.layouts[0] = Indium::VertexBufferLayoutDescriptor { 16, Indium::VertexStepFunction::PerVertex, 1 };
      d.vertexDescriptor = vd;
      auto state = renderPipeline("tri_vs_depth", "tri_fs_colour", d);
      Indium::DepthStencilDescriptor dsd {};
      dsd.depthCompareFunction = Indium::CompareFunction::Less;
      dsd.depthWriteEnabled = true;
      auto depthState = device->newDepthStencilState(dsd);
      auto colour = target(Indium::PixelFormat::RGBA8Unorm);
      auto depth = target(Indium::PixelFormat::Depth32Float);
      if (!state || !depthState || !colour || !depth) {
         std::printf("render_depth: setup failed (pipeline %d, depth state %d, colour %d, depth %d)\n",
                     !!state, !!depthState, !!colour, !!depth);
         return false;
      }
      struct Vertex {
         float x, y, z;
         uint32_t rgba;
      };
      const auto quad = [](float x0, float x1, float z, uint32_t c) {
         return std::vector<Vertex> { { x0, -1, z, c }, { x1, -1, z, c }, { x0, 1, z, c }, { x1, 1, z, c } };
      };
      std::vector<Vertex> vertices;
      for (const auto &q : { quad(-1, 1, 0.5f, rgba(0, 255, 0, 255)), quad(-1, 1, 0.8f, rgba(255, 0, 0, 255)),
                             quad(-1, 0, 0.2f, rgba(0, 0, 255, 255)) })
         vertices.insert(vertices.end(), q.begin(), q.end());
      const uint16_t indices[6] = { 0, 1, 2, 2, 1, 3 };
      auto vb = device->newBuffer(vertices.data(), vertices.size() * sizeof(Vertex), shared);
      auto ib = device->newBuffer(indices, sizeof(indices), shared);
      auto rp = pass(colour, Indium::LoadAction::Clear);
      Indium::RenderPassDepthAttachmentDescriptor da {};
      da.texture = depth;
      da.loadAction = Indium::LoadAction::Clear;
      da.storeAction = Indium::StoreAction::Store;
      da.clearDepth = 1.0;
      rp.depthAttachment = da;
      auto buffer = queue->commandBuffer();
      auto encoder = buffer->renderCommandEncoder(rp);
      if (!encoder || !vb || !ib)
         return false;
      encoder->setRenderPipelineState(state);
      encoder->setDepthStencilState(depthState);
      encoder->setVertexBuffer(vb, 0, 0);
      for (int q = 0; q < 3; q++)
         encoder->drawIndexedPrimitives(Indium::PrimitiveType::Triangle, 6, Indium::IndexType::UInt16, ib, 0, 1,
                                        q * 4, 0);
      encoder->endEncoding();
      if (!run(buffer, "render_depth"))
         return false;
      bool ok = checkTexels("render_depth", texels(colour), [](unsigned x, unsigned) {
         return x < S / 2 ? rgba(0, 0, 255, 255) : rgba(0, 255, 0, 255);
      }, 0, false);
      std::vector<float> z(S * S, -1);
      depth->getBytes(Indium::Region::make2D(0, 0, S, S), 0, z.data(), S * 4);
      unsigned bad = 0;
      for (unsigned i = 0; i < S * S; i++) {
         const float want = (i % S) < S / 2 ? 0.2f : 0.5f;
         if (std::fabs(z[i] - want) > 1e-6f && bad++ < 4)
            std::printf("render_depth: depth (%u, %u) = %g, expected %g\n", i % S, i / S, z[i], want);
      }
      std::printf("render_depth: depth (0,0) %g (63,63) %g: %s\n", z[0], z[S * S - 1], bad ? "FAIL" : "PASS");
      return ok && !bad;
   }

   /* two colour targets: tri_vs + tri_fs_mrt writes the vertex colour to
    * target 0 (as render_varyings) and its complement, alpha kept, to
    * target 1; both cleared to (0, 0, 0, 1) */
   bool testRenderMRT() {
      auto d = colourTarget();
      d.colorAttachments.push_back(d.colorAttachments[0]);
      auto state = renderPipeline("tri_vs", "tri_fs_mrt", d);
      auto colour0 = target(Indium::PixelFormat::RGBA8Unorm);
      auto colour1 = target(Indium::PixelFormat::RGBA8Unorm);
      if (!state || !colour0 || !colour1)
         return false;
      auto rp = pass(colour0, Indium::LoadAction::Clear);
      rp.colorAttachments.push_back(rp.colorAttachments[0]);
      rp.colorAttachments[1].texture = colour1;
      auto buffer = queue->commandBuffer();
      auto encoder = buffer->renderCommandEncoder(rp);
      if (!encoder)
         return false;
      encoder->setRenderPipelineState(state);
      encoder->drawPrimitives(Indium::PrimitiveType::Triangle, 0, 3);
      encoder->endEncoding();
      if (!run(buffer, "render_mrt"))
         return false;
      const auto vertexColour = [](unsigned x, unsigned y, bool complement) {
         if (x >= y)
            return rgba(0, 0, 0, 255);
         const double nx = (x + 0.5) / 32 - 1, ny = 1 - (y + 0.5) / 32;
         const double g = (nx + 1) / 2, b = (ny + 1) / 2, r = 1 - g - b;
         const double c[3] = {complement ? 1 - r : r, complement ? 1 - g : g, complement ? 1 - b : b};
         return rgba(unsigned(c[0] * 255 + 0.5), unsigned(c[1] * 255 + 0.5), unsigned(c[2] * 255 + 0.5), 255);
      };
      bool ok = checkTexels("render_mrt target 0", texels(colour0),
                            [&](unsigned x, unsigned y) { return vertexColour(x, y, false); }, 2, true);
      ok = checkTexels("render_mrt target 1", texels(colour1),
                       [&](unsigned x, unsigned y) { return vertexColour(x, y, true); }, 2, true) && ok;
      return ok;
   }

   /* four colour targets of mixed formats (a G-buffer's shape): tri_fs_mrt4
    * into RGBA8 (the vertex colour), RGBA16Float ((2.5, -1, 0.25, 1), in
    * halves 0x4100 0xbc00 0x3400 0x3c00), RGBA8 (the complement) and RGBA8
    * (blue as grey); all cleared to (0, 0, 0, 1) */
   bool testRenderMRT4() {
      auto d = colourTarget();
      for (int i = 0; i < 3; i++)
         d.colorAttachments.push_back(d.colorAttachments[0]);
      d.colorAttachments[1].pixelFormat = Indium::PixelFormat::RGBA16Float;
      auto state = renderPipeline("tri_vs", "tri_fs_mrt4", d);
      std::shared_ptr<Indium::Texture> colour[4] = {
         target(Indium::PixelFormat::RGBA8Unorm), target(Indium::PixelFormat::RGBA16Float),
         target(Indium::PixelFormat::RGBA8Unorm), target(Indium::PixelFormat::RGBA8Unorm)};
      if (!state || !colour[0] || !colour[1] || !colour[2] || !colour[3])
         return false;
      auto rp = pass(colour[0], Indium::LoadAction::Clear);
      for (int i = 1; i < 4; i++) {
         rp.colorAttachments.push_back(rp.colorAttachments[0]);
         rp.colorAttachments[i].texture = colour[i];
      }
      auto buffer = queue->commandBuffer();
      auto encoder = buffer->renderCommandEncoder(rp);
      if (!encoder)
         return false;
      encoder->setRenderPipelineState(state);
      encoder->drawPrimitives(Indium::PrimitiveType::Triangle, 0, 3);
      encoder->endEncoding();
      if (!run(buffer, "render_mrt4"))
         return false;
      const auto weights = [](unsigned x, unsigned y, double *r, double *g, double *b) {
         const double nx = (x + 0.5) / 32 - 1, ny = 1 - (y + 0.5) / 32;
         *g = (nx + 1) / 2;
         *b = (ny + 1) / 2;
         *r = 1 - *g - *b;
      };
      const auto byte = [](double v) { return unsigned(v * 255 + 0.5); };
      bool ok = checkTexels("render_mrt4 target 0", texels(colour[0]), [&](unsigned x, unsigned y) {
         double r, g, b;
         weights(x, y, &r, &g, &b);
         return x < y ? rgba(byte(r), byte(g), byte(b), 255) : rgba(0, 0, 0, 255);
      }, 2, true);
      ok = checkTexels("render_mrt4 target 2", texels(colour[2]), [&](unsigned x, unsigned y) {
         double r, g, b;
         weights(x, y, &r, &g, &b);
         return x < y ? rgba(byte(1 - r), byte(1 - g), byte(1 - b), 255) : rgba(0, 0, 0, 255);
      }, 2, true) && ok;
      ok = checkTexels("render_mrt4 target 3", texels(colour[3]), [&](unsigned x, unsigned y) {
         double r, g, b;
         weights(x, y, &r, &g, &b);
         return x < y ? rgba(byte(b), byte(b), byte(b), 255) : rgba(0, 0, 0, 255);
      }, 2, true) && ok;
      std::vector<uint16_t> halves(S * S * 4, 0xdead);
      colour[1]->getBytes(Indium::Region::make2D(0, 0, S, S), 0, halves.data(), S * 8);
      unsigned bad = 0;
      for (unsigned y = 0; y < S; y++) {
         for (unsigned x = 0; x < S; x++) {
            if (x == y)
               continue;
            static const uint16_t inside[4] = {0x4100, 0xbc00, 0x3400, 0x3c00}, outside[4] = {0, 0, 0, 0x3c00};
            const uint16_t *want = x < y ? inside : outside;
            if (std::memcmp(&halves[(y * S + x) * 4], want, 8) && bad++ < 4)
               std::printf("render_mrt4 target 1: (%u, %u) = %04x %04x %04x %04x\n", x, y,
                           halves[(y * S + x) * 4], halves[(y * S + x) * 4 + 1],
                           halves[(y * S + x) * 4 + 2], halves[(y * S + x) * 4 + 3]);
         }
      }
      std::printf("render_mrt4 target 1 (RGBA16Float): %s: %u wrong\n", bad ? "FAIL" : "PASS", bad);
      return ok && !bad;
   }

   /* the stencil test, on a Depth32Float_Stencil8 texture as both the depth
    * and the stencil attachment (stencil cleared to 0): tri_vs with colour
    * writes off and stencil Always/Replace (reference 7) marks the texels
    * x < y; a full quad (tri_vs_depth, z 0.5) with Equal 7 draws green
    * there. A second pass loads colour and stencil and draws a red quad
    * with NotEqual 7: x < y green, x > y red. */
   bool testRenderStencil() {
      const auto ds = Indium::PixelFormat::Depth32Float_Stencil8;
      auto markDesc = colourTarget();
      markDesc.colorAttachments[0].writeMask = Indium::ColorWriteMask::None;
      markDesc.depthAttachmentPixelFormat = ds;
      markDesc.stencilAttachmentPixelFormat = ds;
      auto mark = renderPipeline("tri_vs", "tri_fs_colour", markDesc);
      auto quadDesc = colourTarget();
      quadDesc.depthAttachmentPixelFormat = ds;
      quadDesc.stencilAttachmentPixelFormat = ds;
      Indium::VertexDescriptor vd;
      vd.attributes[0] = Indium::VertexAttributeDescriptor { Indium::VertexFormat::Float3, 0, 0 };
      vd.attributes[1] = Indium::VertexAttributeDescriptor { Indium::VertexFormat::UChar4Normalized, 12, 0 };
      vd.layouts[0] = Indium::VertexBufferLayoutDescriptor { 16, Indium::VertexStepFunction::PerVertex, 1 };
      quadDesc.vertexDescriptor = vd;
      auto quad = renderPipeline("tri_vs_depth", "tri_fs_colour", quadDesc);

      const auto stencilState = [](Indium::CompareFunction compare, Indium::StencilOperation pass) {
         Indium::DepthStencilDescriptor d {};
         d.depthCompareFunction = Indium::CompareFunction::Always;
         d.depthWriteEnabled = false;
         Indium::StencilDescriptor s {};
         s.stencilCompareFunction = compare;
         s.depthStencilPassOperation = pass;
         d.frontFaceStencil = s;
         d.backFaceStencil = s;
         return device->newDepthStencilState(d);
      };
      auto replace = stencilState(Indium::CompareFunction::Always, Indium::StencilOperation::Replace);
      auto equal = stencilState(Indium::CompareFunction::Equal, Indium::StencilOperation::Keep);
      auto notEqual = stencilState(Indium::CompareFunction::NotEqual, Indium::StencilOperation::Keep);

      auto colour = target(Indium::PixelFormat::RGBA8Unorm);
      auto descriptor = Indium::TextureDescriptor::texture2DDescriptor(ds, S, S, false);
      descriptor.usage = Indium::TextureUsage::RenderTarget;
      descriptor.resourceOptions = Indium::ResourceOptions::StorageModePrivate;
      auto depthStencil = device->newTexture(descriptor);
      struct Vertex {
         float x, y, z;
         uint32_t rgba;
      };
      const Vertex green[4] = {{-1, -1, 0.5f, rgba(0, 255, 0, 255)}, {1, -1, 0.5f, rgba(0, 255, 0, 255)},
                               {-1, 1, 0.5f, rgba(0, 255, 0, 255)}, {1, 1, 0.5f, rgba(0, 255, 0, 255)}};
      Vertex red[4];
      for (int i = 0; i < 4; i++) {
         red[i] = green[i];
         red[i].rgba = rgba(255, 0, 0, 255);
      }
      if (!mark || !quad || !replace || !equal || !notEqual || !colour || !depthStencil) {
         std::printf("render_stencil: setup failed\n");
         return false;
      }

      auto rp = pass(colour, Indium::LoadAction::Clear);
      Indium::RenderPassDepthAttachmentDescriptor da {};
      da.texture = depthStencil;
      da.loadAction = Indium::LoadAction::Clear;
      da.storeAction = Indium::StoreAction::Store;
      da.clearDepth = 1.0;
      rp.depthAttachment = da;
      Indium::RenderPassStencilAttachmentDescriptor sa {};
      sa.texture = depthStencil;
      sa.loadAction = Indium::LoadAction::Clear;
      sa.storeAction = Indium::StoreAction::Store;
      sa.clearStencil = 0;
      rp.stencilAttachment = sa;

      auto buffer = queue->commandBuffer();
      auto first = buffer->renderCommandEncoder(rp);
      if (!first)
         return false;
      first->setRenderPipelineState(mark);
      first->setDepthStencilState(replace);
      first->setStencilReferenceValue(7);
      first->drawPrimitives(Indium::PrimitiveType::Triangle, 0, 3);
      first->setRenderPipelineState(quad);
      first->setDepthStencilState(equal);
      first->setVertexBytes(green, sizeof(green), 0);
      first->drawPrimitives(Indium::PrimitiveType::TriangleStrip, 0, 4);
      first->endEncoding();

      rp.colorAttachments[0].loadAction = Indium::LoadAction::Load;
      rp.depthAttachment->loadAction = Indium::LoadAction::Load;
      rp.stencilAttachment->loadAction = Indium::LoadAction::Load;
      auto second = buffer->renderCommandEncoder(rp);
      if (!second)
         return false;
      second->setRenderPipelineState(quad);
      second->setDepthStencilState(notEqual);
      second->setStencilReferenceValue(7);
      second->setVertexBytes(red, sizeof(red), 0);
      second->drawPrimitives(Indium::PrimitiveType::TriangleStrip, 0, 4);
      second->endEncoding();
      if (!run(buffer, "render_stencil"))
         return false;
      return checkTexels("render_stencil", texels(colour), [](unsigned x, unsigned y) {
         return x < y ? rgba(0, 255, 0, 255) : rgba(255, 0, 0, 255);
      }, 0, true);
   }

   /* multisampling at SAMPLES (2 or 4): tri_vs_vb + tri_fs_colour draws a
    * white lower-left triangle into a cleared multisample RGBA8 texture,
    * StoreAndMultisampleResolve into a first texture; a second pass loads the
    * samples, draws the upper-right triangle red and resolves (only) into a
    * second. Off the diagonal: white / black, then white / red. On it, at 4
    * samples (the standard positions, two samples on each side): the
    * average, (128, 128, 128, 255) then (255, 128, 128, 255); one sample per
    * pixel would give one side or the other. */
   bool testRenderMSAA(unsigned samples) {
      char name[32];
      std::snprintf(name, sizeof(name), "render_msaa_%ux", samples);
      auto d = colourTarget();
      d.rasterSampleCount = samples;
      Indium::VertexDescriptor vd;
      vd.attributes[0] = Indium::VertexAttributeDescriptor { Indium::VertexFormat::Float2, 0, 0 };
      vd.attributes[1] = Indium::VertexAttributeDescriptor { Indium::VertexFormat::UChar4Normalized, 8, 0 };
      vd.layouts[0] = Indium::VertexBufferLayoutDescriptor { 12, Indium::VertexStepFunction::PerVertex, 1 };
      d.vertexDescriptor = vd;
      auto state = renderPipeline("tri_vs_vb", "tri_fs_colour", d);
      Indium::TextureDescriptor md =
         Indium::TextureDescriptor::texture2DDescriptor(Indium::PixelFormat::RGBA8Unorm, S, S, false);
      md.textureType = Indium::TextureType::e2DMultisample;
      md.sampleCount = samples;
      md.usage = Indium::TextureUsage::RenderTarget;
      md.resourceOptions = Indium::ResourceOptions::StorageModePrivate;
      auto ms = device->newTexture(md);
      auto first = target(Indium::PixelFormat::RGBA8Unorm);
      auto second = target(Indium::PixelFormat::RGBA8Unorm);
      if (!state || !ms || !first || !second) {
         std::printf("%s: setup failed (pipeline %d, multisample texture %d)\n", name, !!state, !!ms);
         return false;
      }
      struct Vertex {
         float x, y;
         uint32_t rgba;
      };
      const uint32_t white = rgba(255, 255, 255, 255), red = rgba(255, 0, 0, 255);
      const Vertex lower[3] = {{-1, -1, white}, {1, -1, white}, {-1, 1, white}};
      const Vertex upper[3] = {{1, -1, red}, {-1, 1, red}, {1, 1, red}};

      auto rp = pass(ms, Indium::LoadAction::Clear);
      rp.colorAttachments[0].storeAction = Indium::StoreAction::StoreAndMultisampleResolve;
      rp.colorAttachments[0].resolveTexture = first;
      auto buffer = queue->commandBuffer();
      auto one = buffer->renderCommandEncoder(rp);
      if (!one)
         return false;
      one->setRenderPipelineState(state);
      one->setVertexBytes(lower, sizeof(lower), 0);
      one->drawPrimitives(Indium::PrimitiveType::Triangle, 0, 3);
      one->endEncoding();
      rp.colorAttachments[0].loadAction = Indium::LoadAction::Load;
      rp.colorAttachments[0].storeAction = Indium::StoreAction::MultisampleResolve;
      rp.colorAttachments[0].resolveTexture = second;
      auto two = buffer->renderCommandEncoder(rp);
      if (!two)
         return false;
      two->setRenderPipelineState(state);
      two->setVertexBytes(upper, sizeof(upper), 0);
      two->drawPrimitives(Indium::PrimitiveType::Triangle, 0, 3);
      two->endEncoding();
      if (!run(buffer, name))
         return false;

      const bool diagonal = samples == 4;
      std::string what = std::string(name) + " first resolve";
      bool ok = checkTexels(what.c_str(), texels(first), [&](unsigned x, unsigned y) {
         return x < y ? white : x > y ? rgba(0, 0, 0, 255) : rgba(128, 128, 128, 255);
      }, 2, !diagonal);
      what = std::string(name) + " second resolve";
      ok = checkTexels(what.c_str(), texels(second), [&](unsigned x, unsigned y) {
         return x < y ? white : x > y ? red : rgba(255, 128, 128, 255);
      }, 2, !diagonal) && ok;
      return ok;
   }

   /* the blend colour: tri_vs + tri_fs_blend (1, 0.5, 0.25, 0.5) blended
    * BlendColor / Zero (alpha BlendAlpha / Zero) with setBlendColor(0.5, 1,
    * 0.5, 0.5): the covered texels (x < y) are (128, 128, 32, 64), the rest
    * the clear colour */
   bool testRenderBlendColor() {
      auto d = colourTarget();
      auto &c = d.colorAttachments[0];
      c.blendingEnabled = true;
      c.sourceRGBBlendFactor = Indium::BlendFactor::BlendColor;
      c.destinationRGBBlendFactor = Indium::BlendFactor::Zero;
      c.sourceAlphaBlendFactor = Indium::BlendFactor::BlendAlpha;
      c.destinationAlphaBlendFactor = Indium::BlendFactor::Zero;
      auto state = renderPipeline("tri_vs", "tri_fs_blend", d);
      auto colour = target(Indium::PixelFormat::RGBA8Unorm);
      if (!state || !colour)
         return false;
      auto buffer = queue->commandBuffer();
      auto encoder = buffer->renderCommandEncoder(pass(colour, Indium::LoadAction::Clear));
      if (!encoder)
         return false;
      encoder->setRenderPipelineState(state);
      encoder->setBlendColor(0.5f, 1.0f, 0.5f, 0.5f);
      encoder->drawPrimitives(Indium::PrimitiveType::Triangle, 0, 3);
      encoder->endEncoding();
      if (!run(buffer, "render_blend_color"))
         return false;
      return checkTexels("render_blend_color", texels(colour), [](unsigned x, unsigned y) {
         return x < y ? rgba(128, 128, 32, 64) : rgba(0, 0, 0, 255);
      }, 1, true);
   }

   /* an indirect command buffer encoded on the GPU (tritest.metal
    * icb_encode: command 0 a draw with vertexStart 6 / baseInstance 9,
    * command 1 indexed from a kernel-chosen pointer with baseVertex 5 /
    * baseInstance 4, command 2 empty, and the range {1, 1}), executed in
    * three passes of the same command buffer with tri_vs_bases (the
    * triangle coloured base vertex, base instance): range {0, 1} gives
    * (6, 9, 0), the GPU's range (5, 4, 0), range {2, 1} nothing */
   bool testRenderIcb() {
      auto encodeFunction = triLibrary->newFunction("icb_encode");
      auto encodeState = encodeFunction ? device->newComputePipelineState(encodeFunction) : nullptr;
      auto argumentEncoder = encodeFunction ? encodeFunction->newArgumentEncoder(0) : nullptr;
      auto state = renderPipeline("tri_vs_bases", "tri_fs_colour", colourTarget());
      Indium::IndirectCommandBufferDescriptor icbd {};
      icbd.commandTypes = Indium::IndirectCommandType::Draw | Indium::IndirectCommandType::DrawIndexed;
      icbd.inheritPipelineState = icbd.inheritBuffers = true;
      auto icb = device->newIndirectCommandBuffer(icbd, 3, shared);
      if (!encodeState || !argumentEncoder || !state || !icb) {
         std::printf("render_icb: FAIL: pipeline %d, argument encoder %d, render pipeline %d, ICB %d\n",
                     !!encodeState, !!argumentEncoder, !!state, !!icb);
         return false;
      }
      std::printf("render_icb: argument encoder: %zu bytes, alignment %zu\n",
                  argumentEncoder->encodedLength(), argumentEncoder->alignment());
      auto args = device->newBuffer(argumentEncoder->encodedLength(), shared);
      const uint32_t indices[6] = { 9, 9, 0, 1, 2, 9 };
      auto indexBuffer = device->newBuffer(indices, sizeof(indices), shared);
      auto range = device->newBuffer(8, shared);
      std::memset(range->contents(), 0, 8);
      argumentEncoder->setArgumentBuffer(args, 0);
      argumentEncoder->setIndirectCommandBuffer(icb, 0);
      const uint32_t triangle = 3; /* primitive_type::triangle */

      std::shared_ptr<Indium::Texture> colour[3];
      for (auto &c : colour)
         c = target(Indium::PixelFormat::RGBA8Unorm);
      auto buffer = queue->commandBuffer();
      auto compute = buffer->computeCommandEncoder();
      compute->setComputePipelineState(encodeState);
      compute->setBuffer(args, 0, 0);
      compute->setBuffer(indexBuffer, 0, 1);
      compute->setBuffer(range, 0, 2);
      compute->setBytes(&triangle, 4, 3);
      compute->useResource(icb, Indium::ResourceUsage::Write);
      compute->dispatchThreadgroups(Indium::Size { 1, 1, 1 }, Indium::Size { 3, 1, 1 });
      compute->endEncoding();
      for (unsigned k = 0; k < 3; k++) {
         auto encoder = buffer->renderCommandEncoder(pass(colour[k], Indium::LoadAction::Clear));
         encoder->setRenderPipelineState(state);
         if (k == 1)
            encoder->executeCommandsInBuffer(icb, range, 0);
         else
            encoder->executeCommandsInBuffer(icb, Indium::Range<size_t> { k, 1 });
         encoder->endEncoding();
      }
      if (!run(buffer, "render_icb"))
         return false;
      const uint32_t *r = static_cast<const uint32_t *>(range->contents());
      std::printf("render_icb: range {%u, %u}\n", r[0], r[1]);
      const uint32_t want[3] = { rgba(6, 9, 0, 255), rgba(5, 4, 0, 255), rgba(0, 0, 0, 255) };
      bool ok = true;
      const uint32_t black = rgba(0, 0, 0, 255);
      for (unsigned k = 0; k < 3; k++) {
         const uint32_t lit = want[k];
         char what[32];
         std::snprintf(what, sizeof(what), "render_icb pass %u", k);
         ok = checkTexels(what, texels(colour[k]), [lit, black](unsigned x, unsigned y) {
            return x < y ? lit : black;
         }, 1, true) && ok;
      }
      return ok;
   }

   /* two passes on one target in one command buffer: tri_vs + tri_fs_tex
    * samples a 64x64 RGBA8 texture of (4x, 4y, 128, 255) (nearest) over the
    * lower-left triangle; then a pass that loads it and draws the other
    * half, (1,-1) (-1,1) (1,1) from setVertexBytes (float2 + UChar4, stride
    * 12), with tri_fs_blend (1, 0.5, 0.25, 0.5) blended SourceAlpha /
    * OneMinusSourceAlpha (alpha One / OneMinusSourceAlpha) over the clear
    * colour: (128, 64, 32, 255) */
   bool testRenderTextureLoadBlend() {
      auto texState = renderPipeline("tri_vs", "tri_fs_tex", colourTarget());
      auto blendDesc = colourTarget();
      auto &c = blendDesc.colorAttachments[0];
      c.blendingEnabled = true;
      c.sourceRGBBlendFactor = Indium::BlendFactor::SourceAlpha;
      c.destinationRGBBlendFactor = Indium::BlendFactor::OneMinusSourceAlpha;
      c.sourceAlphaBlendFactor = Indium::BlendFactor::One;
      c.destinationAlphaBlendFactor = Indium::BlendFactor::OneMinusSourceAlpha;
      Indium::VertexDescriptor vd;
      vd.attributes[0] = Indium::VertexAttributeDescriptor { Indium::VertexFormat::Float2, 0, 0 };
      vd.attributes[1] = Indium::VertexAttributeDescriptor { Indium::VertexFormat::UChar4Normalized, 8, 0 };
      vd.layouts[0] = Indium::VertexBufferLayoutDescriptor { 12, Indium::VertexStepFunction::PerVertex, 1 };
      blendDesc.vertexDescriptor = vd;
      auto blendState = renderPipeline("tri_vs_vb", "tri_fs_blend", blendDesc);
      std::vector<uint32_t> source(S * S);
      for (unsigned y = 0; y < S; y++)
         for (unsigned x = 0; x < S; x++)
            source[y * S + x] = rgba(4 * x, 4 * y, 128, 255);
      auto descriptor = Indium::TextureDescriptor::texture2DDescriptor(Indium::PixelFormat::RGBA8Unorm, S, S, false);
      auto image = device->newTexture(descriptor);
      auto sampler = device->newSamplerState(Indium::SamplerDescriptor {});
      auto colour = target(Indium::PixelFormat::RGBA8Unorm);
      if (!texState || !blendState || !image || !sampler || !colour)
         return false;
      image->replaceRegion(Indium::Region::make2D(0, 0, S, S), 0, source.data(), S * 4);

      struct Vertex {
         float x, y;
         uint32_t rgba;
      };
      const Vertex upper[3] = { { 1, -1, 0 }, { -1, 1, 0 }, { 1, 1, 0 } };
      auto buffer = queue->commandBuffer();
      auto first = buffer->renderCommandEncoder(pass(colour, Indium::LoadAction::Clear));
      if (!first)
         return false;
      first->setRenderPipelineState(texState);
      first->setFragmentTexture(image, 0);
      first->setFragmentSamplerState(sampler, 0);
      first->drawPrimitives(Indium::PrimitiveType::Triangle, 0, 3);
      first->endEncoding();
      auto second = buffer->renderCommandEncoder(pass(colour, Indium::LoadAction::Load));
      if (!second)
         return false;
      second->setRenderPipelineState(blendState);
      second->setVertexBytes(upper, sizeof(upper), 0);
      second->drawPrimitives(Indium::PrimitiveType::Triangle, 0, 3);
      second->endEncoding();
      if (!run(buffer, "render_tex_load_blend"))
         return false;
      return checkTexels("render_tex_load_blend", texels(colour), [](unsigned x, unsigned y) {
         return x < y ? rgba(4 * x, 4 * y, 128, 255) : rgba(128, 64, 32, 255);
      }, 1, true);
   }
}

static std::vector<char> readFile(const char *path) {
   std::ifstream file(path, std::ios::binary);
   return std::vector<char>((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
}

int main(int argc, char **argv) {
   bool chain = false;
   const char *renderPath = nullptr;
   for (int i = 2; i < argc; i++) {
      if (!std::strcmp(argv[i], "--chain")) {
         chain = true;
      } else if (!std::strcmp(argv[i], "--render") && i + 1 < argc) {
         renderPath = argv[++i];
      } else {
         argc = 0;
         break;
      }
   }
   if (argc < 2) {
      std::fprintf(stderr, "usage: indium_test FILE.metallib [--chain] [--render TRITEST.metallib]\n");
      return 2;
   }
   std::vector<char> bytes = readFile(argv[1]);
   if (bytes.empty()) {
      std::fprintf(stderr, "indium_test: cannot read %s\n", argv[1]);
      return 2;
   }
   std::vector<char> renderBytes;
   if (renderPath) {
      renderBytes = readFile(renderPath);
      if (renderBytes.empty()) {
         std::fprintf(stderr, "indium_test: cannot read %s\n", renderPath);
         return 2;
      }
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
   if (chain && ok)
      ok = testChain() && ok;
   if (renderPath && ok) {
      triLibrary = device->newLibrary(renderBytes.data(), renderBytes.size());
      if (!triLibrary) {
         std::printf("FAIL: newLibrary %s\n", renderPath);
         ok = false;
      } else {
         ok = testRenderVaryings() && ok;
         ok = testRenderDepth() && ok;
         ok = testRenderTextureLoadBlend() && ok;
         ok = testRenderBlendColor() && ok;
         ok = testRenderMRT() && ok;
         ok = testRenderMRT4() && ok;
         ok = testRenderStencil() && ok;
         ok = testRenderMSAA(4) && ok;
         ok = testRenderMSAA(2) && ok;
         ok = testRenderIcb() && ok;
      }
      triLibrary.reset();
   }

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
