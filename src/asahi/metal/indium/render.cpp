/*
 * Copyright 2026 the m5-metal authors
 * SPDX-License-Identifier: MIT
 *
 * indium-agx rendering: render pipeline states, depth/stencil states and
 * render command encoders on agx_metal_render.h (pipelines, passes, draws
 * built as Honeykrisp renders on M5). What the render API does not handle
 * (agx_metal_render.h) is refused with a log, never faked.
 */

#include "indium_agx.hpp"

#include <algorithm>
#include <cstring>

using namespace IndiumAgx;

/* -- pipelines ------------------------------------------------------------ */

RenderPipelineState::RenderPipelineState(std::shared_ptr<Device> device, std::shared_ptr<CompiledShader> vs,
                                         std::shared_ptr<CompiledShader> fs,
                                         struct agx_metal_render_pipeline *pipeline)
   : _device(std::move(device)), _vs(std::move(vs)), _fs(std::move(fs)), _pipeline(pipeline) {
   /* Metal's render pipeline limits (the compute ones do not apply) */
   _maxTotalThreadsPerThreadgroup = 0;
   _threadgroupSizeMatchesTileSize = false;
   _imageblockSampleLength = 0;
   _imageblockMemoryLength = 0;
   _supportIndirectCommandBuffers = false;
   _maxTotalThreadsPerObjectThreadgroup = 0;
   _maxTotalThreadsPerMeshThreadgroup = 0;
   _objectThreadExecutionWidth = 0;
   _meshThreadExecutionWidth = 0;
}

RenderPipelineState::~RenderPipelineState() {
   agx_metal_render_pipeline_destroy(_pipeline);
}

std::shared_ptr<Indium::Device> RenderPipelineState::device() { return _device; }

/* MTLColorWriteMask (red 8, green 4, blue 2, alpha 1) -> red bit 0 .. */
static uint8_t writeMaskOf(Indium::ColorWriteMask mask) {
   const unsigned m = unsigned(mask);
   return ((m >> 3) & 1) | (((m >> 2) & 1) << 1) | (((m >> 1) & 1) << 2) | ((m & 1) << 3);
}

std::shared_ptr<Indium::RenderPipelineState>
IndiumAgx::createRenderPipeline(std::shared_ptr<Device> device, const Indium::RenderPipelineDescriptor &d) {
   auto vsFunction = std::dynamic_pointer_cast<Function>(d.vertexFunction);
   auto fsFunction = std::dynamic_pointer_cast<Function>(d.fragmentFunction);
   if (!vsFunction || !vsFunction->compiled()) {
      log("newRenderPipelineState: no compiled vertex function%s%s",
          vsFunction ? ": " : "", vsFunction ? vsFunction->compileError().c_str() : "");
      return nullptr;
   }
   if (!fsFunction || !fsFunction->compiled()) {
      INDIUM_AGX_NOT_IMPLEMENTED("newRenderPipelineState without a compiled fragment function");
      return nullptr;
   }
   if (!d.rasterizationEnabled || d.alphaToCoverageEnabled ||
       d.alphaToOneEnabled || d.vertexLinkedFunctions || d.fragmentLinkedFunctions ||
       !d.binaryArchives.empty()) {
      INDIUM_AGX_NOT_IMPLEMENTED("newRenderPipelineState with rasterization off, "
                                 "alpha to coverage/one, linked functions or archives");
      return nullptr;
   }
   /* the fragment function compiled for the raster sample count */
   const unsigned samples = unsigned(std::max<size_t>(d.rasterSampleCount, 1));
   std::string fsError;
   std::shared_ptr<CompiledShader> fsCompiled = fsFunction->compiledFor(samples, &fsError);
   if (!fsCompiled) {
      log("newRenderPipelineState: the fragment function at %u samples: %s", samples,
          fsError.c_str());
      return nullptr;
   }
   /* the stencil attachment: Stencil8 or Depth32Float_Stencil8's stencil */
   const auto sf = d.stencilAttachmentPixelFormat;
   if (sf != Indium::PixelFormat::Invalid && sf != Indium::PixelFormat::Stencil8 &&
       sf != Indium::PixelFormat::Depth32Float_Stencil8) {
      INDIUM_AGX_NOT_IMPLEMENTED("newRenderPipelineState with a stencil format other than "
                                 "Stencil8 or Depth32Float_Stencil8");
      return nullptr;
   }

   struct agx_metal_render_pipeline_desc desc {};
   desc.vs = vsFunction->compiled()->shader;
   desc.fs = fsCompiled->shader;
   desc.samples = samples;

   /* the colour targets, by Metal index (the render API checks the layout
    * against the M5's tile programs) */
   unsigned targets = 0;
   for (size_t i = 0; i < d.colorAttachments.size(); ++i) {
      const auto *colour = &d.colorAttachments[i];
      if (colour->pixelFormat == Indium::PixelFormat::Invalid)
         continue;
      if (i >= AGX_METAL_MAX_COLOUR_TARGETS) {
         log("newRenderPipelineState: colour attachment %zu past the %d Metal has", i,
             AGX_METAL_MAX_COLOUR_TARGETS);
         return nullptr;
      }
      targets++;
      desc.colour_formats[i] = (enum pipe_format)agx_metal_pixel_format_to_pipe(unsigned(colour->pixelFormat));
      if (desc.colour_formats[i] == PIPE_FORMAT_NONE) {
         log("newRenderPipelineState: colour pixel format %zu not handled", size_t(colour->pixelFormat));
         return nullptr;
      }
      struct agx_metal_blend &blend = desc.blend[i];
      blend.enable = colour->blendingEnabled;
      blend.write_mask = writeMaskOf(colour->writeMask);
      if (colour->blendingEnabled &&
          (!agx_metal_blend_factor(unsigned(colour->sourceRGBBlendFactor), &blend.rgb_src) ||
           !agx_metal_blend_factor(unsigned(colour->destinationRGBBlendFactor), &blend.rgb_dst) ||
           !agx_metal_blend_factor(unsigned(colour->sourceAlphaBlendFactor), &blend.alpha_src) ||
           !agx_metal_blend_factor(unsigned(colour->destinationAlphaBlendFactor), &blend.alpha_dst) ||
           !agx_metal_blend_op(unsigned(colour->rgbBlendOperation), &blend.rgb_func) ||
           !agx_metal_blend_op(unsigned(colour->alphaBlendOperation), &blend.alpha_func))) {
         log("newRenderPipelineState: a blend factor or operation out of range");
         return nullptr;
      }
   }
   /* no colour target: a depth or stencil only pipeline (agx_metal_render's
    * empty tile layout) */
   if (!targets && d.depthAttachmentPixelFormat == Indium::PixelFormat::Invalid &&
       d.stencilAttachmentPixelFormat == Indium::PixelFormat::Invalid) {
      INDIUM_AGX_NOT_IMPLEMENTED("newRenderPipelineState without any attachment");
      return nullptr;
   }

   if (d.depthAttachmentPixelFormat != Indium::PixelFormat::Invalid) {
      desc.depth_format = (enum pipe_format)agx_metal_pixel_format_to_pipe(unsigned(d.depthAttachmentPixelFormat));
      if (desc.depth_format != PIPE_FORMAT_Z32_FLOAT) {
         INDIUM_AGX_NOT_IMPLEMENTED("newRenderPipelineState with a depth format other than "
                                    "Depth32Float or Depth32Float_Stencil8");
         return nullptr;
      }
   }
   desc.stencil = sf != Indium::PixelFormat::Invalid;

   /* the vertex descriptor */
   if (d.vertexDescriptor) {
      for (const auto &[index, attribute] : d.vertexDescriptor->attributes) {
         if (index >= AGX_METAL_MAX_VERTEX_ATTRIBS || attribute.bufferIndex >= AGX_METAL_MAX_VERTEX_BUFFERS) {
            log("newRenderPipelineState: vertex attribute %zu out of range", index);
            return nullptr;
         }
         if (attribute.format == Indium::VertexFormat::Invalid)
            continue;
         desc.attributes[index].format = agx_metal_vertex_format(unsigned(attribute.format));
         desc.attributes[index].offset = uint32_t(attribute.offset);
         desc.attributes[index].buffer = uint32_t(attribute.bufferIndex);
         if (desc.attributes[index].format == PIPE_FORMAT_NONE) {
            log("newRenderPipelineState: vertex format %zu not handled", size_t(attribute.format));
            return nullptr;
         }
      }
      for (const auto &[index, layout] : d.vertexDescriptor->layouts) {
         if (index >= AGX_METAL_MAX_VERTEX_BUFFERS)
            continue;
         if (layout.stepFunction != Indium::VertexStepFunction::PerVertex &&
             layout.stepFunction != Indium::VertexStepFunction::PerInstance) {
            INDIUM_AGX_NOT_IMPLEMENTED("newRenderPipelineState with constant or patch vertex steps");
            return nullptr;
         }
         desc.layouts[index].stride = uint32_t(layout.stride);
         desc.layouts[index].per_instance = layout.stepFunction == Indium::VertexStepFunction::PerInstance;
         desc.layouts[index].step_rate = uint32_t(layout.stepRate);
      }
   }

   struct agx_metal_render_context *ctx = device->renderContext();
   if (!ctx)
      return nullptr;
   const char *why = nullptr;
   struct agx_metal_render_pipeline *pipeline = agx_metal_render_pipeline_create(ctx, &desc, &why);
   if (!pipeline) {
      log("newRenderPipelineState: %s", why);
      return nullptr;
   }
   auto state = std::make_shared<RenderPipelineState>(device, vsFunction->compiled(), fsCompiled, pipeline);
   state->setInputPrimitiveTopology(d.inputPrimitiveTopology);
   if (tracing()) {
      char tag[64];
      snprintf(tag, sizeof(tag), "%p", (void *)pipeline);
      vsFunction->traceBitcode(std::string(tag) + "-vs");
      if (fsFunction)
         fsFunction->traceBitcode(std::string(tag) + "-fs");
      log("trace: pipeline %p: rt0 fmt %u blend %d mask %#x", (void *)pipeline,
          unsigned(desc.colour_formats[0]), int(desc.blend[0].enable),
          unsigned(desc.blend[0].write_mask));
   }
   return state;
}

DepthStencilState::DepthStencilState(std::shared_ptr<Device> device, const Indium::DepthStencilDescriptor &descriptor)
   : _device(std::move(device)), _descriptor(descriptor) {}

std::shared_ptr<Indium::Device> DepthStencilState::device() { return _device; }

/* -- render command encoders ---------------------------------------------- */

static uint64_t allocTrampoline(void *ctx, enum agx_metal_mem_kind kind, size_t size, unsigned align, void **cpu) {
   return static_cast<RenderCommandEncoder *>(ctx)->alloc(kind, size, align, cpu);
}

RenderCommandEncoder::RenderCommandEncoder(std::shared_ptr<Device> device, std::shared_ptr<CommandBuffer> commandBuffer,
                                           const Indium::RenderPassDescriptor &descriptor)
   : _device(std::move(device)), _commandBuffer(std::move(commandBuffer)), _descriptor(descriptor) {
   for (Stage *stage : {&_vertex, &_fragment}) {
      stage->table.assign(agx_metal_table_size(), 0);
      stage->buffers.resize(agx_metal_table_max_buffers());
      stage->offsets.assign(agx_metal_table_max_buffers(), 0);
      stage->textures.resize(agx_metal_table_max_textures());
      stage->samplers.resize(agx_metal_table_max_samplers());
   }
   _allocator.ctx = this;
   _allocator.alloc = allocTrampoline;
}

RenderCommandEncoder::~RenderCommandEncoder() {
   if (!_ended && _pass) {
      log("a render encoder was released without endEncoding: ending it");
      finish();
   }
   agx_metal_pass_abort(_pass);
}

uint64_t RenderCommandEncoder::alloc(enum agx_metal_mem_kind kind, size_t size, unsigned align, void **cpu) {
   /* blocks of 256 KiB per kind (my choice), grown as needed */
   const size_t blockSize = 256 * 1024;
   auto &blocks = _blocks[kind];
   align = std::max(align, 1u);
   if (blocks.empty() || ((blocks.back().used + align - 1) & ~size_t(align - 1)) + size >
                            blocks.back().memory->size()) {
      const unsigned flags = kind == AGX_METAL_MEM_DATA ? 0 : AGX_METAL_BO_USC;
      Block block;
      block.memory = std::make_unique<GpuMemory>(_device, std::max(blockSize, size + align), 4096, flags,
                                                 "Metal render pass");
      if (!block.memory->valid())
         return 0;
      blocks.push_back(std::move(block));
   }
   Block &b = blocks.back();
   const size_t at = (b.used + align - 1) & ~size_t(align - 1);
   b.used = at + size;
   *cpu = static_cast<uint8_t *>(b.memory->map()) + at;
   return b.memory->va() + at;
}

/* the attachments (agx_metal_render.h: colour targets, optional depth and
 * stencil attachments, one sample, one layer) */
bool RenderCommandEncoder::init() {
   const auto &d = _descriptor;
   if (d.rasterizationRateMap || !d.sampleBufferAttachments.empty() || d.renderTargetArrayLength > 1) {
      INDIUM_AGX_NOT_IMPLEMENTED("renderCommandEncoder with visibility results, rate maps, "
                                 "counters or layered rendering");
      log("renderCommandEncoder: visibility buffer %d, rate map %d, %zu counter attachments, "
          "%zu layers", d.visibilityResultBuffer != nullptr, d.rasterizationRateMap != nullptr,
          d.sampleBufferAttachments.size(), size_t(d.renderTargetArrayLength));
      return false;
   }
   struct agx_metal_pass_desc pass {};
   size_t width = 0, height = 0;
   for (size_t i = 0; i < d.colorAttachments.size(); ++i) {
      const auto &ca = d.colorAttachments[i];
      if (!ca.texture)
         continue;
      auto colour = std::dynamic_pointer_cast<Texture>(ca.texture);
      if (!colour || i >= AGX_METAL_MAX_COLOUR_TARGETS) {
         log("renderCommandEncoder: colour attachment %zu is not a texture of this device", i);
         return false;
      }
      if (ca.slice || ca.depthPlane) {
         INDIUM_AGX_NOT_IMPLEMENTED("renderCommandEncoder with other slices");
         return false;
      }
      /* a resolve: the store action asks for it, of the resolve texture
       * (Metal's MTLRenderPassAttachmentDescriptor); one set later
       * (setColorStoreAction, store action Unknown) is not handled */
      const bool resolve = ca.storeAction == Indium::StoreAction::MultisampleResolve ||
                           ca.storeAction == Indium::StoreAction::StoreAndMultisampleResolve;
      std::shared_ptr<Texture> resolveTexture;
      if (resolve) {
         resolveTexture = std::dynamic_pointer_cast<Texture>(ca.resolveTexture);
         if (!resolveTexture || ca.resolveSlice || ca.resolveDepthPlane) {
            log("renderCommandEncoder: colour attachment %zu resolves without a resolve "
                "texture of this device, or into another slice", i);
            return false;
         }
      }
      struct agx_metal_attachment &att = pass.colour[i];
      att.layout = agx_metal_image_layout(colour->image());
      att.base = colour->va();
      /* a view's own first level and layer (0 for a texture) */
      att.level = colour->firstLevel() + unsigned(ca.level);
      att.layer = colour->firstLayer();
      att.format = (enum pipe_format)agx_metal_image_pipe_format(colour->image());
      /* Load loads; Clear, DontCare and Default clear (a defined start, my
       * choice); the end of tile always stores, except a resolve only */
      att.load = ca.loadAction == Indium::LoadAction::Load ? AGX_METAL_LOAD : AGX_METAL_CLEAR;
      att.store = ca.storeAction == Indium::StoreAction::MultisampleResolve ? AGX_METAL_RESOLVE
                  : ca.storeAction == Indium::StoreAction::StoreAndMultisampleResolve
                     ? AGX_METAL_STORE_AND_RESOLVE
                     : AGX_METAL_STORE;
      if (resolveTexture) {
         att.resolve_layout = agx_metal_image_layout(resolveTexture->image());
         att.resolve_base = resolveTexture->va();
         att.resolve_level = resolveTexture->firstLevel() + unsigned(ca.resolveLevel);
         att.resolve_layer = resolveTexture->firstLayer();
         _retained.push_back(resolveTexture);
      }
      att.clear_colour[0] = float(ca.clearColor.red);
      att.clear_colour[1] = float(ca.clearColor.green);
      att.clear_colour[2] = float(ca.clearColor.blue);
      att.clear_colour[3] = float(ca.clearColor.alpha);
      /* the render area: the attachments' size (Metal makes them equal) */
      if (!width) {
         width = std::max<size_t>(colour->width() >> ca.level, 1);
         height = std::max<size_t>(colour->height() >> ca.level, 1);
      }
      _retained.push_back(colour);
   }
   if (d.depthAttachment && d.depthAttachment->texture) {
      auto depth = std::dynamic_pointer_cast<Texture>(d.depthAttachment->texture);
      if (!depth || !agx_metal_image_has_depth(depth->image()) ||
          (depth->pixelFormat() != Indium::PixelFormat::Depth32Float &&
           depth->pixelFormat() != Indium::PixelFormat::Depth32Float_Stencil8) ||
          d.depthAttachment->slice || d.depthAttachment->level) {
         INDIUM_AGX_NOT_IMPLEMENTED("renderCommandEncoder with a depth attachment other than a "
                                    "Depth32Float(_Stencil8) level 0");
         return false;
      }
      pass.depth.layout = agx_metal_image_layout(depth->image());
      pass.depth.base = depth->va();
      pass.depth.level = depth->firstLevel();
      pass.depth.layer = depth->firstLayer();
      pass.depth.format = PIPE_FORMAT_Z32_FLOAT;
      pass.depth.load = d.depthAttachment->loadAction == Indium::LoadAction::Load ? AGX_METAL_LOAD : AGX_METAL_CLEAR;
      pass.depth.store = AGX_METAL_STORE;
      pass.depth.clear_depth = float(d.depthAttachment->clearDepth);
      if (!width) {
         width = depth->width();
         height = depth->height();
      }
      _retained.push_back(depth);
   }

   if (d.stencilAttachment && d.stencilAttachment->texture) {
      auto stencil = std::dynamic_pointer_cast<Texture>(d.stencilAttachment->texture);
      uint64_t offset = 0;
      const struct ail_layout *layout = stencil ? agx_metal_image_stencil_layout(stencil->image(), &offset) : nullptr;
      if (!layout || d.stencilAttachment->slice || d.stencilAttachment->level) {
         INDIUM_AGX_NOT_IMPLEMENTED("renderCommandEncoder with a stencil attachment other than a "
                                    "Stencil8 or Depth32Float_Stencil8 level 0");
         return false;
      }
      pass.stencil.layout = layout;
      pass.stencil.base = stencil->va() + offset;
      pass.stencil.level = stencil->firstLevel();
      pass.stencil.layer = stencil->firstLayer();
      pass.stencil.format = PIPE_FORMAT_S8_UINT;
      pass.stencil.load = d.stencilAttachment->loadAction == Indium::LoadAction::Load ? AGX_METAL_LOAD : AGX_METAL_CLEAR;
      pass.stencil.store = AGX_METAL_STORE;
      pass.stencil.clear_stencil = uint8_t(d.stencilAttachment->clearStencil);
      if (!width) {
         width = stencil->width();
         height = stencil->height();
      }
      _retained.push_back(stencil);
   }

   /* the render area: the attachments' size, colour first (Metal makes them
    * equal); a pass without attachments takes renderTargetWidth/Height,
    * which agx_metal_pass_begin refuses for now */
   if (!width) {
      INDIUM_AGX_NOT_IMPLEMENTED("renderCommandEncoder without attachments");
      return false;
   }
   pass.width = uint32_t(d.renderTargetWidth ? d.renderTargetWidth : width);
   pass.height = uint32_t(d.renderTargetHeight ? d.renderTargetHeight : height);

   /* Metal's defaults: the viewport is the whole target, no scissor */
   _viewport = Indium::Viewport {0, 0, double(pass.width), double(pass.height), 0, 1};

   /* the visibility results: the render's occlusion table is the buffer
    * itself (64-bit results, Metal's offset / 8 a slot) */
   if (d.visibilityResultBuffer) {
      _visibilityBuffer = std::dynamic_pointer_cast<Buffer>(d.visibilityResultBuffer);
      if (!_visibilityBuffer) {
         log("renderCommandEncoder: the visibility result buffer is not a buffer of this device");
         return false;
      }
      pass.visibility_va = _visibilityBuffer->va();
      _retained.push_back(_visibilityBuffer);
   }

   struct agx_metal_render_context *ctx = _device->renderContext();
   const char *why = nullptr;
   _pass = ctx ? agx_metal_pass_begin(ctx, &_allocator, &pass, &why) : nullptr;
   if (!_pass) {
      log("renderCommandEncoder: %s", why ? why : "no render context");
      return false;
   }
   return true;
}

void RenderCommandEncoder::endEncoding() {
   if (_ended) {
      log("endEncoding: the encoder has ended already");
      return;
   }
   finish();
}

void RenderCommandEncoder::finish() {
   if (_ended)
      return;
   _ended = true;
   auto stream = std::make_unique<EncodedStream>();
   const char *why = nullptr;
   struct agx_metal_pass *pass = _pass;
   _pass = nullptr;
   if (_failed) {
      agx_metal_pass_abort(pass);
      log("a render pass with a failed draw is dropped");
      _commandBuffer->encoderEnded(this, nullptr);
      return;
   }
   if (tracing()) {
      char line[400];
      int at = snprintf(line, sizeof(line), "trace: pass %p, %u draws, %u binds:", (void *)this,
                        agx_metal_pass_draw_count(pass), _traceBinds);
      const auto &d = _descriptor;
      for (size_t i = 0; i < d.colorAttachments.size() && at < int(sizeof(line)); ++i) {
         const auto &ca = d.colorAttachments[i];
         if (!ca.texture)
            continue;
         at += snprintf(line + at, sizeof(line) - at, " c%zu %p fmt %zu %zux%zu load %d store %d"
                        " clear (%.2f %.2f %.2f %.2f)", i, (void *)ca.texture.get(),
                        size_t(ca.texture->pixelFormat()), ca.texture->width(),
                        ca.texture->height(), int(ca.loadAction), int(ca.storeAction),
                        ca.clearColor.red, ca.clearColor.green, ca.clearColor.blue,
                        ca.clearColor.alpha);
      }
      if (d.depthAttachment && d.depthAttachment->texture && at < int(sizeof(line)))
         snprintf(line + at, sizeof(line) - at, " depth fmt %zu",
                  size_t(d.depthAttachment->texture->pixelFormat()));
      log("%s", line);
      if (!d.colorAttachments.empty() && d.colorAttachments[0].texture &&
          d.colorAttachments[0].texture->pixelFormat() == Indium::PixelFormat::RGBA16Float)
         traceSetFloatTarget(std::dynamic_pointer_cast<Texture>(d.colorAttachments[0].texture));
   }
   if (!agx_metal_pass_end(pass, &stream->command, &why)) {
      log("ending a render pass failed: %s; its work is dropped", why);
      _commandBuffer->encoderEnded(this, nullptr);
      return;
   }
   if (!zeroVisibilitySlots()) {
      log("zeroing the pass's visibility results failed; its work is dropped");
      _commandBuffer->encoderEnded(this, nullptr);
      return;
   }
   stream->render = true;
   for (auto &blocks : _blocks) {
      for (auto &b : blocks)
         stream->memory.push_back(std::move(b.memory));
      blocks.clear();
   }
   stream->retained = std::move(_retained);
   _commandBuffer->encoderEnded(this, std::move(stream));
}

/* -- state ------------------------------------------------------------------ */

void RenderCommandEncoder::setRenderPipelineState(const std::shared_ptr<Indium::RenderPipelineState> &state) {
   _pipeline = std::dynamic_pointer_cast<RenderPipelineState>(state);
   if (state && !_pipeline)
      log("setRenderPipelineState: not a pipeline of this device");
}

void RenderCommandEncoder::setFrontFacingWinding(Indium::Winding winding) { _winding = winding; }
void RenderCommandEncoder::setCullMode(Indium::CullMode cullMode) { _cull = cullMode; }
void RenderCommandEncoder::setTriangleFillMode(Indium::TriangleFillMode mode) { _fill = mode; }

void RenderCommandEncoder::setDepthBias(float depthBias, float slopeScale, float) {
   if (depthBias != 0 || slopeScale != 0)
      INDIUM_AGX_NOT_IMPLEMENTED("RenderCommandEncoder::setDepthBias");
}

void RenderCommandEncoder::setDepthClipMode(Indium::DepthClipMode mode) {
   if (mode != Indium::DepthClipMode::Clip)
      INDIUM_AGX_NOT_IMPLEMENTED("RenderCommandEncoder::setDepthClipMode (clamp)");
}

void RenderCommandEncoder::setViewport(const Indium::Viewport &viewport) { _viewport = viewport; }

void RenderCommandEncoder::setViewports(const Indium::Viewport *viewports, size_t count) {
   if (count > 1)
      INDIUM_AGX_NOT_IMPLEMENTED("RenderCommandEncoder::setViewports (several)");
   if (count)
      _viewport = viewports[0];
}

void RenderCommandEncoder::setViewports(const std::vector<Indium::Viewport> &viewports) {
   setViewports(viewports.data(), viewports.size());
}

void RenderCommandEncoder::setScissorRect(const Indium::ScissorRect &rect) {
   _scissor = rect;
   _scissorSet = true;
}

void RenderCommandEncoder::setScissorRects(const Indium::ScissorRect *rects, size_t count) {
   if (count > 1)
      INDIUM_AGX_NOT_IMPLEMENTED("RenderCommandEncoder::setScissorRects (several)");
   if (count)
      setScissorRect(rects[0]);
}

void RenderCommandEncoder::setScissorRects(const std::vector<Indium::ScissorRect> &rects) {
   setScissorRects(rects.data(), rects.size());
}

void RenderCommandEncoder::setBlendColor(float red, float green, float blue, float alpha) {
   _blendColor[0] = red;
   _blendColor[1] = green;
   _blendColor[2] = blue;
   _blendColor[3] = alpha;
}

void RenderCommandEncoder::setDepthStencilState(const std::shared_ptr<Indium::DepthStencilState> &state) {
   _depthStencil = std::dynamic_pointer_cast<DepthStencilState>(state);
   if (state && !_depthStencil)
      log("setDepthStencilState: not a state of this device");
}

void RenderCommandEncoder::setStencilReferenceValue(uint32_t value) {
   _stencilReference[0] = _stencilReference[1] = value;
}

void RenderCommandEncoder::setStencilReferenceValue(uint32_t front, uint32_t back) {
   _stencilReference[0] = front;
   _stencilReference[1] = back;
}

/* the end of tile stores whatever the action (my choice: always defined
 * contents); a deferred action that asks for a store is honoured that way */
void RenderCommandEncoder::setColorStoreAction(Indium::StoreAction action, size_t) {
   if (action == Indium::StoreAction::MultisampleResolve || action == Indium::StoreAction::StoreAndMultisampleResolve)
      INDIUM_AGX_NOT_IMPLEMENTED("RenderCommandEncoder::setColorStoreAction (resolve)");
}
void RenderCommandEncoder::setColorStoreActionOptions(Indium::StoreActionOptions, size_t) {}
void RenderCommandEncoder::setDepthStoreAction(Indium::StoreAction) {}
void RenderCommandEncoder::setDepthStoreActionOptions(Indium::StoreActionOptions) {}
void RenderCommandEncoder::setStencilStoreAction(Indium::StoreAction) {}
void RenderCommandEncoder::setStencilStoreActionOptions(Indium::StoreActionOptions) {}

/* Apple's setVisibilityResultMode:offset: documentation: the result is a
 * 64-bit value at OFFSET, a multiple of 8, of the pass's
 * visibilityResultBuffer, written after the pass: nonzero when a sample
 * passed (Boolean), or the samples that passed (Counting); one offset is
 * set once a pass. The hardware adds each draw's samples to its slot
 * (isp_oclqry_base + 8 * index), so the pass zeroes its slots before it
 * runs (MTLVisibilityResultTypeReset, "reset visibility result data when
 * you create a render command encoder"; reset only the slots the pass
 * names, my choice). */
void RenderCommandEncoder::setVisibilityResultMode(Indium::VisibilityResultMode mode, size_t offset) {
   if (mode == Indium::VisibilityResultMode::Disabled) {
      _visibility = AGX_METAL_VISIBILITY_NONE;
      return;
   }
   if (mode != Indium::VisibilityResultMode::Boolean && mode != Indium::VisibilityResultMode::Counting) {
      log("setVisibilityResultMode: mode %zu out of range", size_t(mode));
      _failed = true;
      return;
   }
   if (!_visibilityBuffer || offset % 8 != 0 || offset / 8 >= AGX_METAL_MAX_VISIBILITY_SLOTS ||
       offset > _visibilityBuffer->length() || _visibilityBuffer->length() - offset < 8) {
      log("setVisibilityResultMode: offset %zu: no visibility result buffer, not a multiple of 8, or "
          "past the buffer or the hardware's %u slots", offset, AGX_METAL_MAX_VISIBILITY_SLOTS);
      _failed = true;
      return;
   }
   _visibility = mode == Indium::VisibilityResultMode::Counting ? AGX_METAL_VISIBILITY_COUNTING
                                                                : AGX_METAL_VISIBILITY_BOOLEAN;
   _visibilitySlot = uint32_t(offset / 8);
   _visibilitySlots.push_back(_visibilitySlot);
}

/* A blit stream, ahead of the pass's, that zeroes the slots it names
 * (setVisibilityResultMode), each run of neighbouring slots one fill. */
bool RenderCommandEncoder::zeroVisibilitySlots() {
   if (_visibilitySlots.empty())
      return true;
   std::sort(_visibilitySlots.begin(), _visibilitySlots.end());
   auto blit = std::make_shared<BlitCommandEncoder>(_device, _commandBuffer);
   if (!blit->init())
      return false;
   for (size_t i = 0; i < _visibilitySlots.size();) {
      size_t j = i + 1;
      while (j < _visibilitySlots.size() && _visibilitySlots[j] <= _visibilitySlots[j - 1] + 1)
         j++;
      const size_t first = _visibilitySlots[i], last = _visibilitySlots[j - 1];
      blit->fillBuffer(_visibilityBuffer, Indium::Range<size_t> {first * 8, (last - first + 1) * 8}, 0);
      i = j;
   }
   blit->endEncoding();
   return !blit->failed();
}

void RenderCommandEncoder::sampleCounters(const std::shared_ptr<Indium::CounterSampleBuffer> &, size_t, bool) {
   INDIUM_AGX_NOT_IMPLEMENTED("RenderCommandEncoder::sampleCounters");
}

/* -- bindings --------------------------------------------------------------- */

void RenderCommandEncoder::bindBuffer(Stage &stage, const std::shared_ptr<Indium::Buffer> &buffer, size_t offset, size_t index) {
   _traceBinds++;
   if (index >= stage.buffers.size()) {
      log("setBuffer: index %zu is past the buffer slots", index);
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
   stage.buffers[index] = ours;
   stage.offsets[index] = offset;
   const uint64_t va = ours ? ours->va() + offset : 0;
   const uint32_t length = ours ? uint32_t(std::min<uint64_t>(ours->length() - offset, UINT32_MAX)) : 0;
   const uint32_t zero = 0;
   uint8_t *slot = stage.table.data() + agx_metal_table_buffer_offset(unsigned(index));
   std::memcpy(slot, &va, 8);
   std::memcpy(slot + 8, &length, 4);
   std::memcpy(slot + 12, &zero, 4);
}

void RenderCommandEncoder::bindBytes(Stage &stage, const void *bytes, size_t length, size_t index) {
   _traceBinds++;
   if (index >= stage.buffers.size()) {
      log("setBytes: index %zu is past the buffer slots", index);
      return;
   }
   void *cpu;
   const uint64_t va = length ? alloc(AGX_METAL_MEM_DATA, length, 64, &cpu) : 0;
   if (length && !va) {
      log("setBytes: allocating %zu bytes failed", length);
      return;
   }
   if (length)
      std::memcpy(cpu, bytes, length);
   stage.buffers[index] = nullptr;
   stage.offsets[index] = 0;
   const uint32_t length32 = uint32_t(length), zero = 0;
   uint8_t *slot = stage.table.data() + agx_metal_table_buffer_offset(unsigned(index));
   std::memcpy(slot, &va, 8);
   std::memcpy(slot + 8, &length32, 4);
   std::memcpy(slot + 12, &zero, 4);
}

void RenderCommandEncoder::bindTexture(Stage &stage, const std::shared_ptr<Indium::Texture> &texture, size_t index) {
   _traceBinds++;
   if (index >= stage.textures.size()) {
      log("setTexture: index %zu is past the texture slots", index);
      return;
   }
   auto ours = std::dynamic_pointer_cast<Texture>(texture);
   if (texture && !ours) {
      log("setTexture: not a texture of this device");
      return;
   }
   stage.textures[index] = ours;
   static const uint8_t none[AGX_METAL_TEXTURE_RECORD_BYTES] = {};
   std::memcpy(stage.table.data() + agx_metal_table_texture_offset(unsigned(index)),
               ours ? ours->record() : none, AGX_METAL_TEXTURE_RECORD_BYTES);
}

void RenderCommandEncoder::bindSampler(Stage &stage, const std::shared_ptr<Indium::SamplerState> &state, size_t index) {
   _traceBinds++;
   if (index >= stage.samplers.size()) {
      log("setSamplerState: index %zu is past the sampler slots", index);
      return;
   }
   auto ours = std::dynamic_pointer_cast<SamplerState>(state);
   if (state && !ours) {
      log("setSamplerState: not a sampler state of this device");
      return;
   }
   stage.samplers[index] = ours;
   static const uint8_t none[AGX_METAL_SAMPLER_RECORD_BYTES] = {};
   std::memcpy(stage.table.data() + agx_metal_table_sampler_offset(unsigned(index)),
               ours ? ours->record() : none, AGX_METAL_SAMPLER_RECORD_BYTES);
}

void RenderCommandEncoder::setVertexBytes(const void *bytes, size_t length, size_t index) { bindBytes(_vertex, bytes, length, index); }
void RenderCommandEncoder::setVertexBuffer(const std::shared_ptr<Indium::Buffer> &buffer, size_t offset, size_t index) { bindBuffer(_vertex, buffer, offset, index); }
void RenderCommandEncoder::setVertexBuffers(const std::vector<std::shared_ptr<Indium::Buffer>> &buffers, const std::vector<size_t> &offsets, Indium::Range<size_t> range) {
   for (size_t i = 0; i < range.length; i++)
      bindBuffer(_vertex, i < buffers.size() ? buffers[i] : nullptr, i < offsets.size() ? offsets[i] : 0, range.start + i);
}
void RenderCommandEncoder::setVertexBufferOffset(size_t offset, size_t index) {
   if (index < _vertex.buffers.size() && _vertex.buffers[index])
      bindBuffer(_vertex, _vertex.buffers[index], offset, index);
   else
      log("setVertexBufferOffset: no buffer at index %zu", index);
}
void RenderCommandEncoder::setVertexSamplerState(const std::shared_ptr<Indium::SamplerState> &state, size_t index) { bindSampler(_vertex, state, index); }
void RenderCommandEncoder::setVertexSamplerState(const std::shared_ptr<Indium::SamplerState> &state, float lodMin, float lodMax, size_t index) {
   auto ours = std::dynamic_pointer_cast<SamplerState>(state);
   if (!ours) {
      bindSampler(_vertex, state, index);
      return;
   }
   Indium::SamplerDescriptor descriptor = ours->descriptor();
   descriptor.lodMinClamp = lodMin;
   descriptor.lodMaxClamp = lodMax;
   bindSampler(_vertex, _device->newSamplerState(descriptor), index);
}
void RenderCommandEncoder::setVertexSamplerStates(const std::vector<std::shared_ptr<Indium::SamplerState>> &states, Indium::Range<size_t> range) {
   for (size_t i = 0; i < range.length; i++)
      bindSampler(_vertex, i < states.size() ? states[i] : nullptr, range.start + i);
}
void RenderCommandEncoder::setVertexSamplerStates(const std::vector<std::shared_ptr<Indium::SamplerState>> &states, const std::vector<float> &lodMin, const std::vector<float> &lodMax, Indium::Range<size_t> range) {
   for (size_t i = 0; i < range.length; i++) {
      if (i < lodMin.size() && i < lodMax.size())
         setVertexSamplerState(i < states.size() ? states[i] : nullptr, lodMin[i], lodMax[i], range.start + i);
      else
         bindSampler(_vertex, i < states.size() ? states[i] : nullptr, range.start + i);
   }
}
void RenderCommandEncoder::setVertexTexture(const std::shared_ptr<Indium::Texture> &texture, size_t index) { bindTexture(_vertex, texture, index); }
void RenderCommandEncoder::setVertexTextures(const std::vector<std::shared_ptr<Indium::Texture>> &textures, Indium::Range<size_t> range) {
   for (size_t i = 0; i < range.length; i++)
      bindTexture(_vertex, i < textures.size() ? textures[i] : nullptr, range.start + i);
}

void RenderCommandEncoder::setFragmentBytes(const void *bytes, size_t length, size_t index) { bindBytes(_fragment, bytes, length, index); }
void RenderCommandEncoder::setFragmentBuffer(const std::shared_ptr<Indium::Buffer> &buffer, size_t offset, size_t index) { bindBuffer(_fragment, buffer, offset, index); }
void RenderCommandEncoder::setFragmentBuffers(const std::vector<std::shared_ptr<Indium::Buffer>> &buffers, const std::vector<size_t> &offsets, Indium::Range<size_t> range) {
   for (size_t i = 0; i < range.length; i++)
      bindBuffer(_fragment, i < buffers.size() ? buffers[i] : nullptr, i < offsets.size() ? offsets[i] : 0, range.start + i);
}
void RenderCommandEncoder::setFragmentBufferOffset(size_t offset, size_t index) {
   if (index < _fragment.buffers.size() && _fragment.buffers[index])
      bindBuffer(_fragment, _fragment.buffers[index], offset, index);
   else
      log("setFragmentBufferOffset: no buffer at index %zu", index);
}
void RenderCommandEncoder::setFragmentSamplerState(const std::shared_ptr<Indium::SamplerState> &state, size_t index) { bindSampler(_fragment, state, index); }
void RenderCommandEncoder::setFragmentSamplerState(const std::shared_ptr<Indium::SamplerState> &state, float lodMin, float lodMax, size_t index) {
   auto ours = std::dynamic_pointer_cast<SamplerState>(state);
   if (!ours) {
      bindSampler(_fragment, state, index);
      return;
   }
   Indium::SamplerDescriptor descriptor = ours->descriptor();
   descriptor.lodMinClamp = lodMin;
   descriptor.lodMaxClamp = lodMax;
   bindSampler(_fragment, _device->newSamplerState(descriptor), index);
}
void RenderCommandEncoder::setFragmentSamplerStates(const std::vector<std::shared_ptr<Indium::SamplerState>> &states, Indium::Range<size_t> range) {
   for (size_t i = 0; i < range.length; i++)
      bindSampler(_fragment, i < states.size() ? states[i] : nullptr, range.start + i);
}
void RenderCommandEncoder::setFragmentSamplerStates(const std::vector<std::shared_ptr<Indium::SamplerState>> &states, const std::vector<float> &lodMin, const std::vector<float> &lodMax, Indium::Range<size_t> range) {
   for (size_t i = 0; i < range.length; i++) {
      if (i < lodMin.size() && i < lodMax.size())
         setFragmentSamplerState(i < states.size() ? states[i] : nullptr, lodMin[i], lodMax[i], range.start + i);
      else
         bindSampler(_fragment, i < states.size() ? states[i] : nullptr, range.start + i);
   }
}
void RenderCommandEncoder::setFragmentTexture(const std::shared_ptr<Indium::Texture> &texture, size_t index) { bindTexture(_fragment, texture, index); }
void RenderCommandEncoder::setFragmentTextures(std::vector<std::shared_ptr<Indium::Texture>> &textures, Indium::Range<size_t> range) {
   for (size_t i = 0; i < range.length; i++)
      bindTexture(_fragment, i < textures.size() ? textures[i] : nullptr, range.start + i);
}

/* resources are resident while their BOs exist; the encoder keeps what it
 * binds alive (useResource is a hint here) */
void RenderCommandEncoder::useResource(std::shared_ptr<Indium::Resource> resource, Indium::ResourceUsage, Indium::RenderStages) { _retained.push_back(resource); }
void RenderCommandEncoder::useResources(const std::vector<std::shared_ptr<Indium::Resource>> &resources, Indium::ResourceUsage, Indium::RenderStages) {
   for (const auto &r : resources)
      _retained.push_back(r);
}
void RenderCommandEncoder::useResource(std::shared_ptr<Indium::Resource> resource, Indium::ResourceUsage) { _retained.push_back(resource); }
void RenderCommandEncoder::useResources(const std::vector<std::shared_ptr<Indium::Resource>> &resources, Indium::ResourceUsage) {
   for (const auto &r : resources)
      _retained.push_back(r);
}
/* a heap's resources are resident too: only its lifetime to keep */
void RenderCommandEncoder::useHeap(const std::shared_ptr<Indium::Heap> &heap) {
   if (heap)
      _retained.push_back(heap);
}
void RenderCommandEncoder::useHeap(const std::shared_ptr<Indium::Heap> &heap, Indium::RenderStages) { useHeap(heap); }
void RenderCommandEncoder::useHeaps(const std::vector<std::shared_ptr<Indium::Heap>> &heaps) {
   for (const auto &heap : heaps)
      useHeap(heap);
}
void RenderCommandEncoder::useHeaps(const std::vector<std::shared_ptr<Indium::Heap>> &heaps, Indium::RenderStages) { useHeaps(heaps); }
void RenderCommandEncoder::memoryBarrier(Indium::BarrierScope, Indium::RenderStages, Indium::RenderStages) {
   INDIUM_AGX_NOT_IMPLEMENTED("RenderCommandEncoder::memoryBarrier");
}
void RenderCommandEncoder::updateFence(const std::shared_ptr<Indium::Fence> &, Indium::RenderStages) { INDIUM_AGX_NOT_IMPLEMENTED("RenderCommandEncoder::updateFence"); }
void RenderCommandEncoder::waitForFence(const std::shared_ptr<Indium::Fence> &, Indium::RenderStages) { INDIUM_AGX_NOT_IMPLEMENTED("RenderCommandEncoder::waitForFence"); }

/* -- draws ------------------------------------------------------------------ */

static enum agx_metal_primitive primitiveOf(Indium::PrimitiveType type) {
   switch (type) {
   case Indium::PrimitiveType::Point: return AGX_METAL_PRIM_POINTS;
   case Indium::PrimitiveType::Line: return AGX_METAL_PRIM_LINES;
   case Indium::PrimitiveType::LineStrip: return AGX_METAL_PRIM_LINE_STRIP;
   case Indium::PrimitiveType::TriangleStrip: return AGX_METAL_PRIM_TRIANGLE_STRIP;
   default: return AGX_METAL_PRIM_TRIANGLES;
   }
}

/* One draw: snapshot both stages' tables (with the pipeline's words) into
 * the pass's memory, then agx_metal_pass_draw. */
void RenderCommandEncoder::draw(struct agx_metal_draw &d, const char *method, uint64_t commands,
                                uint32_t first, uint32_t count, uint64_t range) {
   if (_ended || !_pass || _failed) {
      log("%s: the encoder has ended or failed", method);
      return;
   }
   if (!_pipeline) {
      log("%s: no render pipeline state", method);
      return;
   }
   const struct agx_metal_render_pipeline *pipeline = _pipeline->agx();
   d.pipeline = pipeline;
   d.visibility = _visibility;
   d.visibility_slot = _visibilitySlot;
   const unsigned tableSize = agx_metal_table_size();
   void *vsCpu, *fsCpu;
   d.vs_table = alloc(AGX_METAL_MEM_DATA, tableSize, 64, &vsCpu);
   d.fs_table = alloc(AGX_METAL_MEM_DATA, tableSize, 64, &fsCpu);
   if (!d.vs_table || !d.fs_table) {
      log("%s: out of memory", method);
      _failed = true;
      return;
   }
   std::memcpy(vsCpu, _vertex.table.data(), tableSize);
   std::memcpy(fsCpu, _fragment.table.data(), tableSize);
   agx_metal_render_pipeline_draw_words(pipeline, vsCpu, false);
   agx_metal_render_pipeline_draw_words(pipeline, fsCpu, true);
   d.texture_heap = _device->textureHeapVa();
   d.sampler_heap = _device->samplerHeapVa();
   for (size_t i = 0; i < _vertex.buffers.size() && i < AGX_METAL_MAX_VERTEX_BUFFERS; ++i) {
      if (!_vertex.buffers[i])
         continue;
      d.vertex_buffer[i] = _vertex.buffers[i]->va() + _vertex.offsets[i];
      d.vertex_buffer_size[i] = uint32_t(_vertex.buffers[i]->length() - _vertex.offsets[i]);
   }
   /* a setVertexBytes slot is a vertex buffer too: its table address */
   for (size_t i = 0; i < AGX_METAL_MAX_VERTEX_BUFFERS && i < _vertex.buffers.size(); ++i) {
      if (d.vertex_buffer[i])
         continue;
      uint64_t va;
      uint32_t length;
      const uint8_t *slot = _vertex.table.data() + agx_metal_table_buffer_offset(unsigned(i));
      std::memcpy(&va, slot, 8);
      std::memcpy(&length, slot + 8, 4);
      d.vertex_buffer[i] = va;
      d.vertex_buffer_size[i] = length;
   }
   d.viewport[0] = float(_viewport.originX);
   d.viewport[1] = float(_viewport.originY);
   d.viewport[2] = float(_viewport.width);
   d.viewport[3] = float(_viewport.height);
   d.viewport[4] = float(_viewport.znear);
   d.viewport[5] = float(_viewport.zfar);
   if (_scissorSet) {
      d.scissor[0] = uint32_t(_scissor.x);
      d.scissor[1] = uint32_t(_scissor.y);
      d.scissor[2] = uint32_t(_scissor.width);
      d.scissor[3] = uint32_t(_scissor.height);
   }
   d.cull = _cull == Indium::CullMode::Front ? AGX_METAL_CULL_FRONT
            : _cull == Indium::CullMode::Back ? AGX_METAL_CULL_BACK
                                              : AGX_METAL_CULL_NONE;
   d.front_ccw = _winding == Indium::Winding::CounterClockwise;
   d.wireframe = _fill == Indium::TriangleFillMode::Lines;
   std::memcpy(d.blend_constant, _blendColor, sizeof(d.blend_constant));
   /* the stencil test: on when the state has a face's descriptor; a face
    * without one is MTLStencilDescriptor's default (Always, Keep), as
    * Metal leaves it */
   if (_depthStencil && (_depthStencil->descriptor().frontFaceStencil ||
                         _depthStencil->descriptor().backFaceStencil)) {
      const auto &ds = _depthStencil->descriptor();
      const Indium::StencilDescriptor none {};
      const Indium::StencilDescriptor *faces[2] = {
         ds.frontFaceStencil ? &*ds.frontFaceStencil : &none,
         ds.backFaceStencil ? &*ds.backFaceStencil : &none};
      struct agx_metal_stencil_face *out[2] = {&d.stencil.front, &d.stencil.back};
      for (int i = 0; i < 2; i++) {
         out[i]->compare = unsigned(faces[i]->stencilCompareFunction);
         out[i]->stencil_fail = unsigned(faces[i]->stencilFailureOperation);
         out[i]->depth_fail = unsigned(faces[i]->depthFailureOperation);
         out[i]->depth_pass = unsigned(faces[i]->depthStencilPassOperation);
         out[i]->read_mask = uint8_t(faces[i]->readMask);
         out[i]->write_mask = uint8_t(faces[i]->writeMask);
         out[i]->reference = uint8_t(_stencilReference[i]);
      }
      d.stencil.enable = true;
   }
   if (_depthStencil) {
      const auto &ds = _depthStencil->descriptor();
      /* Metal's depth test is always on with a depth attachment; Always and
       * no writes is the default state */
      d.depth.enable = true;
      d.depth.write = ds.depthWriteEnabled;
      d.depth.compare = unsigned(ds.depthCompareFunction); /* pipe_compare_func order */
   } else {
      d.depth.enable = true;
      d.depth.write = false;
      d.depth.compare = unsigned(Indium::CompareFunction::Always);
   }
   if (tracing()) {
      /* draws 3000-3039 of the process: after start-up, a few frames */
      static std::atomic<unsigned> traced{0};
      const unsigned n = traced++;
      if (n >= 3000 && n < 3040) {
         unsigned vbs = 0;
         for (unsigned i = 0; i < AGX_METAL_MAX_VERTEX_BUFFERS; i++)
            vbs += d.vertex_buffer[i] != 0;
         log("trace: draw %u %s (pass %p, pipeline %p): prim %d verts %u+%u inst %u+%u index %u/%u base %d "
             "indirect %d icb %d; viewport %.1f %.1f %.1f %.1f %.2f %.2f scissor %u %u %u %u; "
             "cull %d ccw %d fill %d; %u vertex buffers; depth %d/%u/%u",
             n, method, (void *)this, (void *)pipeline, int(d.primitive), d.vertex_start, d.vertex_count,
             d.base_instance, d.instance_count, d.index_size, d.index_count, d.base_vertex,
             d.indirect != 0, commands != 0, d.viewport[0], d.viewport[1], d.viewport[2],
             d.viewport[3], d.viewport[4], d.viewport[5], d.scissor[0], d.scissor[1], d.scissor[2],
             d.scissor[3], int(d.cull), int(d.front_ccw), int(d.wireframe), vbs,
             int(d.depth.enable), d.depth.compare, int(d.depth.write));
         char line[480];
         int at = snprintf(line, sizeof(line), "trace: draw %u fragment:", n);
         for (size_t i = 0; i < 4 && i < _fragment.textures.size(); i++) {
            const auto &t = _fragment.textures[i];
            traceWatch(t);
            at += snprintf(line + at, sizeof(line) - at, " t%zu %p", i, (void *)t.get());
            if (t)
               at += snprintf(line + at, sizeof(line) - at, "(fmt %zu %zux%zu%s)",
                              size_t(t->pixelFormat()), t->width(), t->height(),
                              t->parentTexture() ? " view" : "");
         }
         for (size_t i = 0; i < 2 && i < _fragment.samplers.size(); i++)
            at += snprintf(line + at, sizeof(line) - at, " s%zu %p", i,
                           (void *)_fragment.samplers[i].get());
         for (size_t i = 0; i < 3 && i < _fragment.buffers.size(); i++)
            at += snprintf(line + at, sizeof(line) - at, " b%zu %p+%zu", i,
                           (void *)_fragment.buffers[i].get(), _fragment.offsets[i]);
         for (size_t i = 0; i < 3 && i < _vertex.buffers.size(); i++)
            at += snprintf(line + at, sizeof(line) - at, " vb%zu %p+%zu", i,
                           (void *)_vertex.buffers[i].get(), _vertex.offsets[i]);
         log("%s", line);
      }
   }
   const char *why = nullptr;
   if (commands) {
      /* the commands' primitive class: the pipeline's inputPrimitiveTopology,
       * triangles when unspecified (my choice) */
      const auto topology = _pipeline->inputPrimitiveTopology();
      d.primitive = topology == Indium::PrimitiveTopologyClass::Point ? AGX_METAL_PRIM_POINTS
                    : topology == Indium::PrimitiveTopologyClass::Line ? AGX_METAL_PRIM_LINES
                                                                       : AGX_METAL_PRIM_TRIANGLES;
   }
   if (commands ? !agx_metal_pass_execute(_pass, &d, commands, first, count, range, &why)
                : !agx_metal_pass_draw(_pass, &d, &why)) {
      log("%s: %s; the pass is dropped", method, why);
      _failed = true;
   }
   /* the draw's objects stay alive with the pass */
   _retained.push_back(_pipeline);
   for (Stage *stage : {&_vertex, &_fragment}) {
      for (const auto &b : stage->buffers)
         if (b)
            _retained.push_back(b);
      for (const auto &t : stage->textures)
         if (t)
            _retained.push_back(t);
      for (const auto &s : stage->samplers)
         if (s)
            _retained.push_back(s);
   }
}

void RenderCommandEncoder::drawPrimitives(Indium::PrimitiveType type, size_t vertexStart, size_t vertexCount, size_t instanceCount, size_t baseInstance) {
   struct agx_metal_draw d {};
   d.primitive = primitiveOf(type);
   d.vertex_start = uint32_t(vertexStart);
   d.vertex_count = uint32_t(vertexCount);
   d.instance_count = uint32_t(instanceCount);
   d.base_instance = uint32_t(baseInstance);
   draw(d, "drawPrimitives");
}

void RenderCommandEncoder::drawPrimitives(Indium::PrimitiveType type, size_t vertexStart, size_t vertexCount, size_t instanceCount) {
   drawPrimitives(type, vertexStart, vertexCount, instanceCount, 0);
}

void RenderCommandEncoder::drawPrimitives(Indium::PrimitiveType type, size_t vertexStart, size_t vertexCount) {
   drawPrimitives(type, vertexStart, vertexCount, 1, 0);
}

void RenderCommandEncoder::drawIndexedPrimitives(Indium::PrimitiveType type, size_t indexCount, Indium::IndexType indexType, const std::shared_ptr<Indium::Buffer> &indexBuffer, size_t indexBufferOffset, size_t instanceCount, int64_t baseVertex, size_t baseInstance) {
   auto ib = std::dynamic_pointer_cast<Buffer>(indexBuffer);
   if (!ib || indexBufferOffset > ib->length()) {
      log("drawIndexedPrimitives: no index buffer of this device, or the offset is past it");
      return;
   }
   struct agx_metal_draw d {};
   d.primitive = primitiveOf(type);
   d.index_size = indexType == Indium::IndexType::UInt16 ? 2 : 4;
   d.index_buffer = ib->va() + indexBufferOffset;
   d.index_buffer_size = uint32_t(ib->length() - indexBufferOffset);
   d.index_count = uint32_t(indexCount);
   d.instance_count = uint32_t(instanceCount);
   d.base_vertex = int32_t(baseVertex);
   d.base_instance = uint32_t(baseInstance);
   _retained.push_back(ib);
   draw(d, "drawIndexedPrimitives");
}

void RenderCommandEncoder::drawIndexedPrimitives(Indium::PrimitiveType type, size_t indexCount, Indium::IndexType indexType, const std::shared_ptr<Indium::Buffer> &indexBuffer, size_t indexBufferOffset, size_t instanceCount) {
   drawIndexedPrimitives(type, indexCount, indexType, indexBuffer, indexBufferOffset, instanceCount, 0, 0);
}

void RenderCommandEncoder::drawIndexedPrimitives(Indium::PrimitiveType type, size_t indexCount, Indium::IndexType indexType, const std::shared_ptr<Indium::Buffer> &indexBuffer, size_t indexBufferOffset) {
   drawIndexedPrimitives(type, indexCount, indexType, indexBuffer, indexBufferOffset, 1, 0, 0);
}

/* Indirect draws: the GPU reads the arguments (MTLDrawPrimitivesIndirectArguments,
 * MTLDrawIndexedPrimitivesIndirectArguments) when the draw runs; the M5's
 * index list takes them at a 4-byte aligned address. The buffer's address,
 * or 0 with the draw dropped. */
uint64_t RenderCommandEncoder::indirectArguments(const std::shared_ptr<Indium::Buffer> &indirectBuffer,
                                                 size_t offset, size_t size, const char *method) {
   auto buffer = std::dynamic_pointer_cast<Buffer>(indirectBuffer);
   if (!buffer || offset % 4 || offset > buffer->length() || buffer->length() - offset < size) {
      log("%s: no buffer of this device, or the offset is not a multiple of 4 or leaves no "
          "room for the arguments: the draw is dropped", method);
      return 0;
   }
   _retained.push_back(buffer);
   return buffer->va() + offset;
}

void RenderCommandEncoder::drawPrimitives(Indium::PrimitiveType type, const std::shared_ptr<Indium::Buffer> &indirectBuffer, size_t indirectBufferOffset) {
   struct agx_metal_draw d {};
   d.primitive = primitiveOf(type);
   d.indirect = indirectArguments(indirectBuffer, indirectBufferOffset, 16, "drawPrimitives (indirect)");
   if (d.indirect)
      draw(d, "drawPrimitives (indirect)");
}

void RenderCommandEncoder::drawIndexedPrimitives(Indium::PrimitiveType type, Indium::IndexType indexType, const std::shared_ptr<Indium::Buffer> &indexBuffer, size_t indexBufferOffset, const std::shared_ptr<Indium::Buffer> &indirectBuffer, size_t indirectBufferOffset) {
   auto ib = std::dynamic_pointer_cast<Buffer>(indexBuffer);
   if (!ib || indexBufferOffset > ib->length()) {
      log("drawIndexedPrimitives (indirect): no index buffer of this device, or the offset is past it");
      return;
   }
   struct agx_metal_draw d {};
   d.primitive = primitiveOf(type);
   d.index_size = indexType == Indium::IndexType::UInt16 ? 2 : 4;
   d.index_buffer = ib->va() + indexBufferOffset;
   d.index_buffer_size = uint32_t(ib->length() - indexBufferOffset);
   d.indirect = indirectArguments(indirectBuffer, indirectBufferOffset, 20,
                                  "drawIndexedPrimitives (indirect)");
   if (!d.indirect)
      return;
   _retained.push_back(ib);
   draw(d, "drawIndexedPrimitives (indirect)");
}

/* Indirect command buffers: their draws with the encoder's state (they
 * inherit the pipeline state and buffers, Device::newIndirectCommandBuffer),
 * each command's slot filled on the GPU before the pass */
void RenderCommandEncoder::executeCommands(const std::shared_ptr<Indium::IndirectCommandBuffer> &icb,
                                           uint32_t first, uint32_t count, uint64_t range,
                                           const char *method) {
   auto commands = std::dynamic_pointer_cast<IndirectCommandBuffer>(icb);
   if (!commands || first > commands->size() || count > commands->size() - first) {
      log("%s: not an indirect command buffer of this device, or a range past its commands",
          method);
      return;
   }
   if (!count)
      return;
   _retained.push_back(commands);
   struct agx_metal_draw d {};
   draw(d, method, commands->va(), first, count, range);
}

void RenderCommandEncoder::executeCommandsInBuffer(const std::shared_ptr<Indium::IndirectCommandBuffer> &icb,
                                                   Indium::Range<size_t> range) {
   if (range.start > UINT32_MAX || range.length > UINT32_MAX) {
      log("executeCommandsInBuffer: range %zu+%zu", range.start, range.length);
      return;
   }
   executeCommands(icb, uint32_t(range.start), uint32_t(range.length), 0, "executeCommandsInBuffer");
}

void RenderCommandEncoder::executeCommandsInBuffer(const std::shared_ptr<Indium::IndirectCommandBuffer> &icb,
                                                   const std::shared_ptr<Indium::Buffer> &indirectRangeBuffer,
                                                   size_t indirectRangeBufferOffset) {
   /* every command may run: the GPU's range picks them */
   const uint64_t range = indirectArguments(indirectRangeBuffer, indirectRangeBufferOffset, 8,
                                            "executeCommandsInBuffer (indirect range)");
   if (!range || !icb)
      return;
   executeCommands(icb, 0, uint32_t(std::min<size_t>(icb->size(), UINT32_MAX)), range,
                   "executeCommandsInBuffer (indirect range)");
}
