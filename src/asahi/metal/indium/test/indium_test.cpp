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
 *   refusals  newTexture and newSamplerState give nullptr, dispatchThreads
 *             over partial threadgroups throws, an empty command buffer
 *             completes (no GPU work)
 *   --chain   also: two encoders in one command buffer, mul_add 0..255 ->
 *             mid, then mul_add mid -> out with dispatchThreadgroups(4, 64);
 *             out[i] == (i*3+7)*3+7
 *
 * usage: indium_test FILE.metallib [--chain]
 */

#include <indium/indium.hpp>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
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
      if (device->newTexture(Indium::TextureDescriptor {})) {
         std::printf("refusals: newTexture made a texture\n");
         ok = false;
      }
      if (device->newSamplerState(Indium::SamplerDescriptor {})) {
         std::printf("refusals: newSamplerState made a sampler\n");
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
