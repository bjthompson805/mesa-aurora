/*
 * Copyright 2026 the m5-metal authors
 * SPDX-License-Identifier: MIT
 *
 * agx_metal_texture.h: Metal textures and samplers on the M5 (G17G) the way
 * Honeykrisp makes Vulkan images, image views and samplers there. The file
 * and line of every Honeykrisp step taken is cited; what is this project's
 * own is marked "my choice".
 */

#include "agx_metal_texture.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "agx_metal.h"
#include "asahi/compiler/agx_nir.h"
#include "asahi/layout/layout.h"
#include "asahi/lib/agx_helpers.h"
#include "asahi/vulkan/hk_native_descriptor_pack.h"
#include "asahi/vulkan/hk_native_sampler.h"
#include "util/format/u_format.h"
#include "util/u_math.h"

#define CHIP AGX_CHIP_G17G /* the M5's GPU */

static_assert(AGX_METAL_TEXTURE_DESCRIPTOR_BYTES == HK_TEXTURE_DESCRIPTOR_AGX3_SIZE,
              "texture heap entries are native texture descriptors");
static_assert(AGX_METAL_PBE_DESCRIPTOR_BYTES == HK_PBE_DESCRIPTOR_AGX3_SIZE,
              "native PBE descriptors");
static_assert(AGX_METAL_TEXTURE_RECORD_BYTES == AGX_METAL_TEXTURE_STRIDE &&
                 AGX_METAL_TEXTURE_RECORD_BYTES == AGX_G17P_EMRT_DESCRIPTOR_SIZE,
              "the table's texture record is Honeykrisp's 96-byte storage record");
static_assert(AGX_METAL_SAMPLER_RECORD_BYTES == AGX_METAL_SAMPLER_STRIDE &&
                 AGX_METAL_SAMPLER_RECORD_BYTES == HK_SAMPLED_IMAGE_SW_SIZE,
              "the table's sampler record is Honeykrisp's sampler block");
static_assert(AGX_METAL_SAMPLER_MAX_BYTES == HK_NATIVE_SAMPLER_MAX_ELEMENT_SIZE,
              "sampler heap elements");

struct agx_metal_image {
   enum agx_metal_image_type type;
   enum pipe_format format;
   /* the level count asked for; layout.levels is the whole chain when that
    * is more than one (ail_make_miptree), as hk's layout is next to
    * vk.mip_levels */
   unsigned image_levels;
   /* what the descriptors describe: the whole image, or a view of it
    * (agx_metal_image_view_create, as hk_image_view's base_mip_level,
    * level_count, base_array_layer and layer_count): its first level and
    * level count, its first layer and layer count in the image's layers (a
    * cube's faces; a 3D image's depth for a 3D view) */
   unsigned first_level, levels;
   unsigned first_layer, layers;
   /* where plane 0 of what this describes starts in the memory: 0, or a
    * stencil view's plane (Depth32Float_Stencil8's stencil plane) */
   uint64_t plane_offset_B;
   uint8_t swizzle[4]; /* pipe_swizzle */
   /* plane 0: the colour, depth or (Stencil8) stencil plane */
   struct ail_layout layout;
   /* Depth32Float_Stencil8's stencil plane, after the depth plane at a
    * 128-byte boundary (hk_image.c:1679-1691, hk_image_implicit_plane_range) */
   bool has_stencil_plane;
   struct ail_layout stencil_layout;
   uint64_t stencil_offset_B;
};

/* -- images --------------------------------------------------------------- */

/* MTLPixelFormat -> the pipe format Honeykrisp lays out and samples for the
 * Vulkan format of the same memory layout (vk_format_to_pipe_format). The
 * formats this handles so far; the others are refused (my choice of list). */
static enum pipe_format
pipe_format_of(unsigned mtl)
{
   switch (mtl) {
   case 10:  return PIPE_FORMAT_R8_UNORM;           /* R8Unorm */
   case 30:  return PIPE_FORMAT_R8G8_UNORM;         /* RG8Unorm */
   case 70:  return PIPE_FORMAT_R8G8B8A8_UNORM;     /* RGBA8Unorm */
   case 71:  return PIPE_FORMAT_R8G8B8A8_SRGB;      /* RGBA8Unorm_sRGB */
   case 80:  return PIPE_FORMAT_B8G8R8A8_UNORM;     /* BGRA8Unorm */
   case 81:  return PIPE_FORMAT_B8G8R8A8_SRGB;      /* BGRA8Unorm_sRGB */
   case 25:  return PIPE_FORMAT_R16_FLOAT;          /* R16Float */
   case 65:  return PIPE_FORMAT_R16G16_FLOAT;       /* RG16Float */
   case 115: return PIPE_FORMAT_R16G16B16A16_FLOAT; /* RGBA16Float */
   case 55:  return PIPE_FORMAT_R32_FLOAT;          /* R32Float */
   case 105: return PIPE_FORMAT_R32G32_FLOAT;       /* RG32Float */
   case 125: return PIPE_FORMAT_R32G32B32A32_FLOAT; /* RGBA32Float */
   case 53:  return PIPE_FORMAT_R32_UINT;           /* R32Uint */
   case 54:  return PIPE_FORMAT_R32_SINT;           /* R32Sint */
   case 123: return PIPE_FORMAT_R32G32B32A32_UINT;  /* RGBA32Uint */
   /* the packed formats, as MoltenVK pairs them with Vulkan's
    * (MVKPixelFormats.mm addVkFormatDesc), through vk_format.c */
   case 40:  return PIPE_FORMAT_B5G6R5_UNORM;       /* B5G6R5Unorm: R5G6B5_UNORM_PACK16 */
   case 41:  return PIPE_FORMAT_A1B5G5R5_UNORM;     /* A1BGR5Unorm: R5G5B5A1_UNORM_PACK16 */
   case 42:  return PIPE_FORMAT_A4B4G4R4_UNORM;     /* ABGR4Unorm: R4G4B4A4_UNORM_PACK16 */
   case 43:  return PIPE_FORMAT_B5G5R5A1_UNORM;     /* BGR5A1Unorm: A1R5G5B5_UNORM_PACK16 */
   case 90:  return PIPE_FORMAT_R10G10B10A2_UNORM;  /* RGB10A2Unorm: A2B10G10R10_UNORM_PACK32 */
   case 91:  return PIPE_FORMAT_R10G10B10A2_UINT;   /* RGB10A2Uint: A2B10G10R10_UINT_PACK32 */
   case 92:  return PIPE_FORMAT_R11G11B10_FLOAT;    /* RG11B10Float: B10G11R11_UFLOAT_PACK32 */
   case 93:  return PIPE_FORMAT_R9G9B9E5_FLOAT;     /* RGB9E5Float: E5B9G9R9_UFLOAT_PACK32 */
   case 94:  return PIPE_FORMAT_B10G10R10A2_UNORM;  /* BGR10A2Unorm: A2R10G10B10_UNORM_PACK32 */
   /* the other per-channel formats (MTLPixelFormat.h:14-64): channels in
    * memory order, as the Vulkan formats of the same names */
   case 1:   return PIPE_FORMAT_A8_UNORM;           /* A8Unorm */
   case 11:  return PIPE_FORMAT_R8_SRGB;            /* R8Unorm_sRGB */
   case 12:  return PIPE_FORMAT_R8_SNORM;           /* R8Snorm */
   case 13:  return PIPE_FORMAT_R8_UINT;            /* R8Uint */
   case 14:  return PIPE_FORMAT_R8_SINT;            /* R8Sint */
   case 20:  return PIPE_FORMAT_R16_UNORM;          /* R16Unorm */
   case 22:  return PIPE_FORMAT_R16_SNORM;          /* R16Snorm */
   case 23:  return PIPE_FORMAT_R16_UINT;           /* R16Uint */
   case 24:  return PIPE_FORMAT_R16_SINT;           /* R16Sint */
   case 31:  return PIPE_FORMAT_R8G8_SRGB;          /* RG8Unorm_sRGB */
   case 32:  return PIPE_FORMAT_R8G8_SNORM;         /* RG8Snorm */
   case 33:  return PIPE_FORMAT_R8G8_UINT;          /* RG8Uint */
   case 34:  return PIPE_FORMAT_R8G8_SINT;          /* RG8Sint */
   case 60:  return PIPE_FORMAT_R16G16_UNORM;       /* RG16Unorm */
   case 62:  return PIPE_FORMAT_R16G16_SNORM;       /* RG16Snorm */
   case 63:  return PIPE_FORMAT_R16G16_UINT;        /* RG16Uint */
   case 64:  return PIPE_FORMAT_R16G16_SINT;        /* RG16Sint */
   case 72:  return PIPE_FORMAT_R8G8B8A8_SNORM;     /* RGBA8Snorm */
   case 73:  return PIPE_FORMAT_R8G8B8A8_UINT;      /* RGBA8Uint */
   case 74:  return PIPE_FORMAT_R8G8B8A8_SINT;      /* RGBA8Sint */
   case 103: return PIPE_FORMAT_R32G32_UINT;        /* RG32Uint */
   case 104: return PIPE_FORMAT_R32G32_SINT;        /* RG32Sint */
   case 110: return PIPE_FORMAT_R16G16B16A16_UNORM; /* RGBA16Unorm */
   case 112: return PIPE_FORMAT_R16G16B16A16_SNORM; /* RGBA16Snorm */
   case 113: return PIPE_FORMAT_R16G16B16A16_UINT;  /* RGBA16Uint */
   case 114: return PIPE_FORMAT_R16G16B16A16_SINT;  /* RGBA16Sint */
   case 124: return PIPE_FORMAT_R32G32B32A32_SINT;  /* RGBA32Sint */
   /* Depth32Float (SDK MTLPixelFormat.h:143): VK_FORMAT_D32_SFLOAT's
    * Z32_FLOAT, as hk lays out a depth image (hk_image.c:1620-1647) */
   case 252: return PIPE_FORMAT_Z32_FLOAT;
   /* Stencil8 (MTLPixelFormat.h:145): VK_FORMAT_S8_UINT */
   case 253: return PIPE_FORMAT_S8_UINT;
   /* Depth32Float_Stencil8 (MTLPixelFormat.h:150): VK_FORMAT_D32_SFLOAT_S8_UINT,
    * which hk splits into a Z32_FLOAT plane and an S8_UINT one (hk_image.c
    * 455-460); this is the depth plane's, the stencil plane is added */
   case 260: return PIPE_FORMAT_Z32_FLOAT;
   /* the block-compressed formats (MTLPixelFormat.h:66-79), as the Vulkan
    * BC formats of the same blocks (vk_format.c:196-211) */
   case 130: return PIPE_FORMAT_DXT1_RGBA;          /* BC1_RGBA */
   case 131: return PIPE_FORMAT_DXT1_SRGBA;         /* BC1_RGBA_sRGB */
   case 132: return PIPE_FORMAT_DXT3_RGBA;          /* BC2_RGBA */
   case 133: return PIPE_FORMAT_DXT3_SRGBA;         /* BC2_RGBA_sRGB */
   case 134: return PIPE_FORMAT_DXT5_RGBA;          /* BC3_RGBA */
   case 135: return PIPE_FORMAT_DXT5_SRGBA;         /* BC3_RGBA_sRGB */
   case 140: return PIPE_FORMAT_RGTC1_UNORM;        /* BC4_RUnorm */
   case 141: return PIPE_FORMAT_RGTC1_SNORM;        /* BC4_RSnorm */
   case 142: return PIPE_FORMAT_RGTC2_UNORM;        /* BC5_RGUnorm */
   case 143: return PIPE_FORMAT_RGTC2_SNORM;        /* BC5_RGSnorm */
   case 150: return PIPE_FORMAT_BPTC_RGB_FLOAT;     /* BC6H_RGBFloat */
   case 151: return PIPE_FORMAT_BPTC_RGB_UFLOAT;    /* BC6H_RGBUfloat */
   case 152: return PIPE_FORMAT_BPTC_RGBA_UNORM;    /* BC7_RGBAUnorm */
   case 153: return PIPE_FORMAT_BPTC_SRGBA;         /* BC7_RGBAUnorm_sRGB */
   default:  return PIPE_FORMAT_NONE;
   }
}

/* whether the MTLPixelFormat has a stencil plane after its depth plane */
static bool
has_stencil_plane(unsigned mtl)
{
   return mtl == 260;
}

unsigned
agx_metal_pixel_format_to_pipe(unsigned pixel_format)
{
   return pipe_format_of(pixel_format);
}

const struct ail_layout *
agx_metal_image_layout(const struct agx_metal_image *image)
{
   return &image->layout;
}

unsigned
agx_metal_image_pipe_format(const struct agx_metal_image *image)
{
   return image->format;
}

uint32_t
agx_metal_image_wsi_stride(const struct agx_metal_image *image)
{
   return ail_get_wsi_stride_B(&image->layout, 0);
}

const struct ail_layout *
agx_metal_image_stencil_layout(const struct agx_metal_image *image, uint64_t *offset_B)
{
   if (image->has_stencil_plane) {
      *offset_B = image->stencil_offset_B;
      return &image->stencil_layout;
   }
   if (image->format == PIPE_FORMAT_S8_UINT) {
      *offset_B = image->plane_offset_B; /* a stencil view's plane */
      return &image->layout;
   }
   return NULL;
}

bool
agx_metal_image_has_depth(const struct agx_metal_image *image)
{
   return util_format_has_depth(util_format_description(image->format));
}

unsigned
agx_metal_image_samples(const struct agx_metal_image *image)
{
   return MAX2(image->layout.sample_count_sa, 1);
}

/* MTLTextureSwizzle -> pipe_swizzle, as hk_image_view.c vk_swizzle_to_pipe
 * (103-122) maps Vulkan's */
static bool
pipe_swizzle_of(uint8_t mtl, uint8_t *out)
{
   static const uint8_t map[] = {
      PIPE_SWIZZLE_0, PIPE_SWIZZLE_1, PIPE_SWIZZLE_X,
      PIPE_SWIZZLE_Y, PIPE_SWIZZLE_Z, PIPE_SWIZZLE_W,
   };
   if (mtl >= ARRAY_SIZE(map))
      return false;
   *out = map[mtl];
   return true;
}

bool
agx_metal_pixel_format_handled(unsigned pixel_format)
{
   const enum pipe_format format = pipe_format_of(pixel_format);
   return format != PIPE_FORMAT_NONE && ail_is_valid_pixel_format(format);
}

struct agx_metal_image *
agx_metal_image_create(const struct agx_metal_image_info *info, const char **why)
{
   const enum pipe_format format = pipe_format_of(info->pixel_format);
   if (format == PIPE_FORMAT_NONE || !ail_is_valid_pixel_format(format)) {
      *why = "pixel format not handled";
      return NULL;
   }
   const enum agx_metal_image_type type = info->type;
   const bool arrayed = type == AGX_METAL_IMAGE_2D_ARRAY || type == AGX_METAL_IMAGE_1D_ARRAY ||
                        type == AGX_METAL_IMAGE_CUBE_ARRAY;
   const bool cube = type == AGX_METAL_IMAGE_CUBE || type == AGX_METAL_IMAGE_CUBE_ARRAY;
   const bool is_3d = type == AGX_METAL_IMAGE_3D;
   if (type != AGX_METAL_IMAGE_2D && type != AGX_METAL_IMAGE_2D_ARRAY &&
       type != AGX_METAL_IMAGE_2D_MULTISAMPLE && type != AGX_METAL_IMAGE_1D &&
       type != AGX_METAL_IMAGE_1D_ARRAY && !cube && !is_3d) {
      *why = "texture type not handled";
      return NULL;
   }
   /* a multisample image: 2, 4 or 8 samples (hk's sampleCounts), one level
    * and layer; every other image one sample */
   const unsigned samples = MAX2(info->samples, 1);
   if (type == AGX_METAL_IMAGE_2D_MULTISAMPLE
          ? (samples != 2 && samples != 4 && samples != 8) || info->levels != 1
          : samples != 1) {
      *why = "sample count out of range for the texture type";
      return NULL;
   }
   /* hk's limits (hk_physical_device.c:1187-1196): 16384 for 1D, 2D and
    * cube sizes, 2048 for an M5's 3D one and for array layers, which a cube
    * array counts in faces. A 1D image is 2D of height 1 (hk samples 1D
    * views as 2D, hk_image_view.c translate_image_view_type), a cube's
    * faces are square (Vulkan's cube-compatible rule, Metal's too). Levels
    * up to the full chain, the depth counting for 3D (ail_make_miptree), and
    * AIL_MAX_MIP_LEVELS. */
   const uint32_t faces = cube ? 6 : 1;
   const uint32_t max_size = is_3d ? 2048 : 16384;
   const uint32_t max_levels =
      util_logbase2(MAX3(info->width, info->height, is_3d ? info->depth : 1)) + 1;
   if (!info->width || !info->height || !info->depth || info->width > max_size ||
       info->height > max_size || info->depth > (is_3d ? max_size : 1) ||
       ((type == AGX_METAL_IMAGE_1D || type == AGX_METAL_IMAGE_1D_ARRAY) && info->height != 1) ||
       (cube && info->width != info->height) ||
       !info->layers || info->layers > 2048 / faces || (!arrayed && info->layers != 1) ||
       !info->levels || info->levels > max_levels || info->levels > AIL_MAX_MIP_LEVELS) {
      *why = "size, array length or mipmap level count out of range";
      return NULL;
   }

   struct agx_metal_image *image = calloc(1, sizeof(*image));
   if (!image) {
      *why = "out of memory";
      return NULL;
   }
   image->type = type;
   image->format = format;
   image->image_levels = info->levels;
   image->levels = info->levels;
   for (unsigned i = 0; i < 4; i++) {
      if (!pipe_swizzle_of(info->swizzle[i], &image->swizzle[i])) {
         free(image);
         *why = "texture swizzle out of range";
         return NULL;
      }
   }

   /* hk_image.c:1623-1645 for VK_IMAGE_TILING_OPTIMAL on M5: the M5 layout
    * policy, GPU tiling (hk_map_tiling, 1373-1374), the padded format (the
    * same as the format for every format above, hk_image.h:221-240), array
    * layers in depth_px, writeable and renderable. Uncompressed: hk
    * compresses some M5 images (hk_can_compress_create_info, hk_image.c:
    * 1331-1363); not doing so is my choice, so the texture unit, the PBE and
    * ail_tile/ail_detile all see plain tiles. A 3D image's slices are its
    * depth_px with mipmapped_z, a cube's faces layers (hk_image.c:1628-1637:
    * MAX2(depth, arrayLayers), arrayLayers six a cube). */
   image->layout = (struct ail_layout){
      .policy = ail_layout_policy_for_descriptor_generation(
         agx_chip_descriptor_generation(CHIP)),
      .tiling = AIL_TILING_GPU,
      .compressed = false,
      .mipmapped_z = is_3d,
      .format = format,
      .width_px = info->width,
      .height_px = info->height,
      .depth_px = is_3d ? info->depth : info->layers * faces,
      .levels = info->levels,
      .sample_count_sa = samples,
      .writeable_image = true,
      .renderable = true,
   };
   ail_make_miptree(&image->layout);
   if (has_stencil_plane(info->pixel_format)) {
      image->has_stencil_plane = true;
      image->stencil_layout = image->layout;
      image->stencil_layout.format = PIPE_FORMAT_S8_UINT;
      ail_make_miptree(&image->stencil_layout);
      image->stencil_offset_B = ALIGN_POT(image->layout.size_B, 128); /* HK_IMAGE_PLANE_ALIGN_B */
   }
   image->first_level = 0;
   image->first_layer = 0;
   image->layers = image->layout.depth_px;
   return image;
}

/* the types a view of an image of type FROM can have: the 1D ones among
 * themselves, the 2D, array and cube ones among themselves, 3D and
 * multisample only as themselves (Vulkan's view-type rules, which Metal's
 * texture-view table mirrors as far as checked here: my reading) */
static bool
view_type_compatible(enum agx_metal_image_type from, enum agx_metal_image_type to)
{
   const bool one_d_from = from == AGX_METAL_IMAGE_1D || from == AGX_METAL_IMAGE_1D_ARRAY;
   const bool one_d_to = to == AGX_METAL_IMAGE_1D || to == AGX_METAL_IMAGE_1D_ARRAY;
   const bool layered_from = from == AGX_METAL_IMAGE_2D || from == AGX_METAL_IMAGE_2D_ARRAY ||
                             from == AGX_METAL_IMAGE_CUBE || from == AGX_METAL_IMAGE_CUBE_ARRAY;
   const bool layered_to = to == AGX_METAL_IMAGE_2D || to == AGX_METAL_IMAGE_2D_ARRAY ||
                           to == AGX_METAL_IMAGE_CUBE || to == AGX_METAL_IMAGE_CUBE_ARRAY;
   if (one_d_from || one_d_to)
      return one_d_from && one_d_to;
   if (layered_from || layered_to)
      return layered_from && layered_to;
   return from == to;
}

struct agx_metal_image *
agx_metal_image_view_create(const struct agx_metal_image *image,
                            const struct agx_metal_view_info *info, const char **why)
{
   /* X32_Stencil8 (MTLPixelFormat.h:147) views Depth32Float_Stencil8's
    * stencil plane: the view describes that plane, an S8_UINT image of its
    * own layout at its offset, as hk views one plane of a depth/stencil
    * image (hk_image_view.c, view->planes[].image_plane) */
   struct agx_metal_image stencil_plane;
   const struct agx_metal_image *parent = image;
   enum pipe_format format = pipe_format_of(info->pixel_format);
   if (info->pixel_format == 261 && image->has_stencil_plane) {
      stencil_plane = *image;
      stencil_plane.format = PIPE_FORMAT_S8_UINT;
      stencil_plane.layout = image->stencil_layout;
      stencil_plane.has_stencil_plane = false;
      stencil_plane.plane_offset_B = image->stencil_offset_B;
      parent = &stencil_plane;
      format = PIPE_FORMAT_S8_UINT;
   }
   const enum agx_metal_image_type type = info->type;
   if (format == PIPE_FORMAT_NONE || !ail_is_valid_pixel_format(format)) {
      *why = "view pixel format not handled";
      return NULL;
   }
   /* the same texel or block size and block shape (hk views reinterpret
    * formats of one size class); a depth/stencil image only as itself */
   if (util_format_get_blocksize(format) != util_format_get_blocksize(parent->format) ||
       util_format_get_blockwidth(format) != util_format_get_blockwidth(parent->format) ||
       util_format_get_blockheight(format) != util_format_get_blockheight(parent->format) ||
       ((parent->has_stencil_plane || util_format_is_depth_or_stencil(parent->format) ||
         util_format_is_depth_or_stencil(format)) && format != parent->format)) {
      *why = "a view format of another size class, or of a depth/stencil image";
      return NULL;
   }
   if (!view_type_compatible(parent->type, type)) {
      *why = "a view type the image's type does not take";
      return NULL;
   }
   /* the levels and layers inside the view's parent (a view of a view
    * counts from the parent's own first level and layer) */
   const unsigned parent_slices = parent->type == AGX_METAL_IMAGE_3D ? 1 : parent->layers;
   if (!info->levels || info->first_level >= parent->levels ||
       info->levels > parent->levels - info->first_level || !info->slices ||
       info->first_slice >= parent_slices || info->slices > parent_slices - info->first_slice) {
      *why = "view levels or slices outside the texture";
      return NULL;
   }
   /* the view's layers for its type: one for 2D and 1D, six for a cube,
    * whole cubes for a cube array; a 3D view covers the depth */
   const unsigned layers = info->slices;
   if (((type == AGX_METAL_IMAGE_2D || type == AGX_METAL_IMAGE_1D ||
         type == AGX_METAL_IMAGE_2D_MULTISAMPLE) && layers != 1) ||
       (type == AGX_METAL_IMAGE_CUBE && layers != 6) ||
       (type == AGX_METAL_IMAGE_CUBE_ARRAY && layers % 6) ||
       ((type == AGX_METAL_IMAGE_CUBE || type == AGX_METAL_IMAGE_CUBE_ARRAY) &&
        parent->layout.width_px != parent->layout.height_px)) {
      *why = "a slice count the view type does not take";
      return NULL;
   }

   struct agx_metal_image *view = malloc(sizeof(*view));
   if (!view) {
      *why = "out of memory";
      return NULL;
   }
   *view = *parent;
   view->type = type;
   view->format = format;
   view->first_level = parent->first_level + info->first_level;
   view->levels = info->levels;
   if (type == AGX_METAL_IMAGE_3D) {
      view->first_layer = 0;
      view->layers = parent->layout.depth_px;
   } else {
      view->first_layer = parent->first_layer + info->first_slice;
      view->layers = layers;
   }
   /* a view given no swizzle keeps its parent's (my choice) */
   if (info->has_swizzle) {
      for (unsigned i = 0; i < 4; i++) {
         if (!pipe_swizzle_of(info->swizzle[i], &view->swizzle[i])) {
            free(view);
            *why = "texture swizzle out of range";
            return NULL;
         }
      }
   }
   return view;
}

unsigned
agx_metal_image_first_level(const struct agx_metal_image *image)
{
   return image->first_level;
}

unsigned
agx_metal_image_first_layer(const struct agx_metal_image *image)
{
   return image->first_layer;
}

void
agx_metal_image_free(struct agx_metal_image *image)
{
   free(image);
}

uint64_t
agx_metal_image_size(const struct agx_metal_image *image)
{
   if (image->has_stencil_plane)
      return image->stencil_offset_B + image->stencil_layout.size_B;
   return image->layout.size_B;
}

unsigned
agx_metal_image_alignment(void)
{
   /* HK_IMAGE_PLANE_ALIGN_B (hk_image_layout_core.h:12), the alignment
    * hk_image_plane_add_req (hk_image.c:1939) asks of image memory */
   return 128;
}

unsigned
agx_metal_image_texel_size(const struct agx_metal_image *image)
{
   return util_format_get_blocksize(image->format);
}

void
agx_metal_image_block(const struct agx_metal_image *image, unsigned *width, unsigned *height)
{
   *width = util_format_get_blockwidth(image->format);
   *height = util_format_get_blockheight(image->format);
}

enum agx_metal_image_type
agx_metal_image_type(const struct agx_metal_image *image)
{
   return image->type;
}

unsigned
agx_metal_image_levels(const struct agx_metal_image *image)
{
   return image->levels;
}

unsigned
agx_metal_image_slices(const struct agx_metal_image *image)
{
   return image->type == AGX_METAL_IMAGE_3D ? 1 : image->layers;
}

static bool
is_cube(const struct agx_metal_image *image)
{
   return image->type == AGX_METAL_IMAGE_CUBE || image->type == AGX_METAL_IMAGE_CUBE_ARRAY;
}

/* hk packs a cube view's storage descriptor as a 2D array of faces
 * (cubes_to_2d, hk_image_view.c:233, 92-100, 310-315); for every other type
 * and the formats here the HK_DESC_USAGE_STORAGE pack is the sampled one
 * (they differ otherwise only for padded RGB formats, 283-284) */
bool
agx_metal_image_storage_differs(const struct agx_metal_image *image)
{
   return is_cube(image);
}

/* translate_image_view_type (hk_image_view.c:57-101) for a view of the
 * image's own type: 1D as 2D, a cube as a 2D array for storage */
static enum agx_texture_dimension
texture_dimension(const struct agx_metal_image *image, bool storage)
{
   switch (image->type) {
   case AGX_METAL_IMAGE_1D:
   case AGX_METAL_IMAGE_2D:
      return AGX_TEXTURE_DIMENSION_2D;
   case AGX_METAL_IMAGE_1D_ARRAY:
   case AGX_METAL_IMAGE_2D_ARRAY:
      return AGX_TEXTURE_DIMENSION_2D_ARRAY;
   case AGX_METAL_IMAGE_2D_MULTISAMPLE:
      return AGX_TEXTURE_DIMENSION_2D_MULTISAMPLED;
   case AGX_METAL_IMAGE_CUBE:
      return storage ? AGX_TEXTURE_DIMENSION_2D_ARRAY : AGX_TEXTURE_DIMENSION_CUBE;
   case AGX_METAL_IMAGE_CUBE_ARRAY:
      return storage ? AGX_TEXTURE_DIMENSION_2D_ARRAY : AGX_TEXTURE_DIMENSION_CUBE_ARRAY;
   case AGX_METAL_IMAGE_3D:
      return AGX_TEXTURE_DIMENSION_3D;
   }
   UNREACHABLE("image type");
}

/* hk_image_view.c pack_texture (220-445) for the image or a view of it:
 * HK_DESC_USAGE_SAMPLED or (STORAGE) HK_DESC_USAGE_STORAGE, the view's levels
 * and layers. */
bool
agx_metal_image_texture(const struct agx_metal_image *image, uint64_t va, bool storage, void *out)
{
   const struct ail_layout *layout = &image->layout;
   const enum pipe_format p_format = image->format;
   const struct util_format_description *desc = util_format_description(p_format);
   /* the descriptor's depth (322-330, 423): a 3D image's depth, a cube's
    * count of cubes when sampled, every other view's layers (one for a type
    * without them) */
   unsigned layers;
   switch (image->type) {
   case AGX_METAL_IMAGE_2D_ARRAY:
   case AGX_METAL_IMAGE_1D_ARRAY:
      layers = image->layers;
      break;
   case AGX_METAL_IMAGE_3D:
      layers = layout->depth_px;
      break;
   case AGX_METAL_IMAGE_CUBE:
   case AGX_METAL_IMAGE_CUBE_ARRAY:
      layers = storage ? image->layers : image->layers / 6;
      break;
   default:
      layers = 1;
      break;
   }

   /* the format's swizzle composed with the texture's (269-274, 317); a
    * depth or stencil value in the first channel, then 0, 0, 1 (289-294:
    * hk's R001 for depth/stencil formats, Mesa's table differing) */
   uint8_t format_swizzle[4] = {
      desc->swizzle[0], desc->swizzle[1], desc->swizzle[2], desc->swizzle[3],
   };
   if (util_format_is_depth_or_stencil(p_format)) {
      format_swizzle[0] = PIPE_SWIZZLE_X;
      format_swizzle[1] = PIPE_SWIZZLE_0;
      format_swizzle[2] = PIPE_SWIZZLE_0;
      format_swizzle[3] = PIPE_SWIZZLE_1;
   }
   va += image->plane_offset_B; /* a stencil view's plane */
   uint8_t out_swizzle[4];
   util_format_compose_swizzles(format_swizzle, image->swizzle, out_swizzle);

   struct AGX_TEXTURE cfg = {AGX_TEXTURE_header};
   /* translate_image_view_type (57-101), with the sample count (426-428) */
   cfg.dimension = texture_dimension(image, storage);
   if (layout->sample_count_sa > 1)
      cfg.samples = agx_translate_sample_count(layout->sample_count_sa);
   cfg.layout = agx_translate_layout(layout->tiling);           /* 324 */
   cfg.channels = ail_pixel_format[p_format].channels;          /* 325 */
   cfg.type = ail_pixel_format[p_format].type;                  /* 326 */
   cfg.swizzle_r = agx_channel_from_pipe(out_swizzle[0]);       /* 329-332 */
   cfg.swizzle_g = agx_channel_from_pipe(out_swizzle[1]);
   cfg.swizzle_b = agx_channel_from_pipe(out_swizzle[2]);
   cfg.swizzle_a = agx_channel_from_pipe(out_swizzle[3]);
   /* a view of the view format's own size class (355-359): the view's first
    * layer, the image's size, the view's levels */
   cfg.address = va + ail_get_layer_offset_B(layout, image->first_layer);
   cfg.width = layout->width_px;
   cfg.height = layout->height_px;
   cfg.first_level = image->first_level;
   cfg.last_level = image->first_level + image->levels - 1;
   cfg.srgb = desc->colorspace == UTIL_FORMAT_COLORSPACE_SRGB; /* 401 */
   cfg.unk_mipmapped = layout->levels > 1;                      /* 402 */
   cfg.srgb_2_channel = cfg.srgb && util_format_colormask(desc) == 0x3; /* 403 */
   cfg.depth = layers;                                          /* 423 */
   cfg.page_aligned_layers = layout->page_aligned_layers;       /* 438 */
   return hk_pack_native_texture(agx_chip_descriptor_generation(CHIP),
                                 (struct hk_native_texture_descriptor *)out, &cfg);
}

/* hk_image_view.c pack_pbe (447-755) for HK_DESC_USAGE_STORAGE on a view of
 * the whole image: one sample, uncompressed, GPU tiled, level 0; layered and
 * 3D images as 3D (514-524). */
bool
agx_metal_image_pbe(const struct agx_metal_image *image, uint64_t va, void *out,
                    uint64_t *atomic_sw)
{
   const unsigned generation = agx_chip_descriptor_generation(CHIP);
   const struct ail_layout *layout = &image->layout;
   *atomic_sw = 0;
   /* every type but multisample, whose stores hk addresses as a buffer
    * (591-610) with shader arithmetic not done here */
   if (!hk_native_pbe_hardware_supported(generation) ||  /* 457-460 */
       image->type == AGX_METAL_IMAGE_2D_MULTISAMPLE)
      return false;
   /* the layers: a 3D image's depth, a view's (a cube's faces) layers
    * (hk_image_view.c pack_pbe, `layers`). The M5 (G17G) stores a layered
    * image as 3D with the layer in z (layers_as_3d, 514-524) and a 3D one
    * natively; one layer is 2D (1D as 2D, translate_image_view_type). */
   const bool two_d = image->type == AGX_METAL_IMAGE_2D || image->type == AGX_METAL_IMAGE_1D;
   const bool is_3d = image->type == AGX_METAL_IMAGE_3D;
   const unsigned level = image->first_level;
   unsigned layers = two_d ? 1 : is_3d ? layout->depth_px : image->layers;
   /* 649-654: a layered store described as 3D at a later level is that
    * many layers << level deep; past HK_M5_STORE_MAX_SLICES (2048) hk stores
    * through a window instead, which is not done here */
   if (!two_d && !is_3d && level) {
      if (((uint64_t)layers << level) > 2048)
         return false;
      layers <<= level;
   }

   /* hk_padded_image_format and hk_scaled_texture_format leave these
    * formats as they are (471-476) */
   const enum pipe_format p_format = image->format;
   const struct util_format_description *desc = util_format_description(p_format);

   struct AGX_PBE cfg = {AGX_PBE_header};
   cfg.dimension = image->type == AGX_METAL_IMAGE_2D || image->type == AGX_METAL_IMAGE_1D
                      ? AGX_TEXTURE_DIMENSION_2D
                      : AGX_TEXTURE_DIMENSION_3D;            /* 510-524 */
   cfg.layout = agx_translate_layout(layout->tiling);        /* 570 */
   cfg.channels = ail_pixel_format[p_format].channels;       /* 571 */
   cfg.type = ail_pixel_format[p_format].type;               /* 572 */
   cfg.srgb = util_format_is_srgb(p_format);                 /* 573 */
   for (unsigned i = 0; i < desc->nr_channels; ++i) {         /* 577-586 */
      if (desc->swizzle[i] == 0)
         cfg.swizzle_r = i;
      else if (desc->swizzle[i] == 1)
         cfg.swizzle_g = i;
      else if (desc->swizzle[i] == 2)
         cfg.swizzle_b = i;
      else if (desc->swizzle[i] == 3)
         cfg.swizzle_a = i;
   }
   cfg.buffer = va + image->plane_offset_B +
                ail_get_layer_offset_B(layout, image->first_layer); /* 588, 639 */
   cfg.unk_mipmapped = layout->levels > 1;                   /* 589 */
   cfg.width = layout->width_px;                             /* 640-642 */
   cfg.height = layout->height_px;
   cfg.level = level;                                        /* the view's first level */
   cfg.layers = layers;                                      /* 656 */
   cfg.levels = image->image_levels;                         /* 665: the image's, vk.mip_levels */
   cfg.page_aligned_layers = layout->page_aligned_layers;    /* 678 */

   /* the image-atomic word of the storage record (727-743) */
   if (!hk_pack_g17p_image_atomic_sw(ail_get_level_offset_B(layout, cfg.level),
                                     layout->tilesize_el[level].width_el,
                                     layout->tilesize_el[level].height_el,
                                     layout->layer_stride_B, 1, atomic_sw))
      return false;

   return hk_pack_native_pbe(generation, (struct hk_native_pbe_descriptor *)out, &cfg);
}

bool
agx_metal_null_texture(void *out)
{
   /* texture heap entry 0 (hk_device.c:1227-1235) */
   return hk_set_null_native_texture(agx_chip_descriptor_generation(CHIP),
                                     (struct hk_native_texture_descriptor *)out);
}

bool
agx_metal_null_pbe(void *out)
{
   /* a storage record without a writable image (hk_descriptor_set.c:506-507) */
   return hk_set_null_native_pbe(agx_chip_descriptor_generation(CHIP),
                                 (struct hk_native_pbe_descriptor *)out);
}

/* hk_image.c hk_copy_memory_to_image (2341-2400) for one layer of one level,
 * a region of whole texels */
void
agx_metal_image_upload(const struct agx_metal_image *image, void *map, unsigned level,
                       unsigned layer, unsigned x, unsigned y, unsigned w, unsigned h,
                       const void *src, size_t pitch)
{
   const struct ail_layout *layout = &image->layout;
   const enum pipe_format format = layout->format;
   const unsigned blocksize_B = util_format_get_blocksize(format);
   level += image->first_level; /* a view's levels and layers */
   layer += image->first_layer;
   char *dst = (char *)map + image->plane_offset_B + ail_get_layer_level_B(layout, layer, level);
   if (!ail_is_level_twiddled_uncompressed(layout, level)) {
      /* rows of blocks (ail_tile converts its pixels itself) */
      const uint32_t dst_pitch = ail_get_linear_stride_B(layout, level);
      const unsigned bx = util_format_get_nblocksx(format, x), by = util_format_get_nblocksy(format, y);
      const unsigned bw = util_format_get_nblocksx(format, w), bh = util_format_get_nblocksy(format, h);
      for (unsigned row = 0; row < bh; row++) {
         memcpy(dst + dst_pitch * (row + by) + bx * blocksize_B,
                (const char *)src + pitch * row, bw * blocksize_B);
      }
   } else {
      ail_tile(dst, (void *)src, layout, level, pitch, x, y, w, h);
   }
}

/* hk_image.c hk_copy_image_to_memory (2415-2480), likewise */
void
agx_metal_image_download(const struct agx_metal_image *image, const void *map,
                         unsigned level, unsigned layer, unsigned x, unsigned y,
                         unsigned w, unsigned h, void *dst, size_t pitch)
{
   const struct ail_layout *layout = &image->layout;
   const enum pipe_format format = layout->format;
   const unsigned blocksize_B = util_format_get_blocksize(format);
   level += image->first_level; /* a view's levels and layers */
   layer += image->first_layer;
   const char *src = (const char *)map + image->plane_offset_B +
                     ail_get_layer_level_B(layout, layer, level);
   if (!ail_is_level_twiddled_uncompressed(layout, level)) {
      const uint32_t src_pitch = ail_get_linear_stride_B(layout, level);
      const unsigned bx = util_format_get_nblocksx(format, x), by = util_format_get_nblocksy(format, y);
      const unsigned bw = util_format_get_nblocksx(format, w), bh = util_format_get_nblocksy(format, h);
      for (unsigned row = 0; row < bh; row++) {
         memcpy((char *)dst + pitch * row,
                src + src_pitch * (row + by) + bx * blocksize_B, bw * blocksize_B);
      }
   } else {
      ail_detile((void *)src, dst, layout, level, pitch, x, y, w, h);
   }
}

/* hk_descriptor_set.c write_storage_image_view_desc (448-525): the texture
 * at 0, the PBE after it, the texture heap index at
 * AGX_G17P_STORAGE_HEAP_INDEX_OFFSET, the atomic word at
 * AGX_G17P_IMAGE_ATOMIC_SW_OFFSET, a zero store window (the native store).
 * The sampled heap index of a sampled record (hk_descriptor_set.h:61-64)
 * sits at AGX_G17P_SAMPLED_HEAP_INDEX_OFFSET, inside the same 96 bytes: the
 * table's record serves both (agx_metal.h). The two indices are one heap
 * entry but for a cube, whose storage entry is its faces as a 2D array
 * (agx_metal_image_storage_differs). */
void
agx_metal_texture_record(void *record, const void *texture, const void *pbe,
                         uint32_t sampled_index, uint32_t storage_index, uint64_t atomic_sw)
{
   uint8_t *r = record;
   memset(r, 0, AGX_METAL_TEXTURE_RECORD_BYTES);
   memcpy(r + AGX_METAL_TEXTURE_DESCRIPTOR, texture, HK_TEXTURE_DESCRIPTOR_AGX3_SIZE);
   memcpy(r + AGX_METAL_TEXTURE_PBE, pbe, HK_PBE_DESCRIPTOR_AGX3_SIZE);
   memcpy(r + AGX_G17P_STORAGE_HEAP_INDEX_OFFSET, &storage_index, 4);
   memcpy(r + AGX_G17P_SAMPLED_HEAP_INDEX_OFFSET, &sampled_index, 4);
   memcpy(r + AGX_G17P_IMAGE_ATOMIC_SW_OFFSET, &atomic_sw, 8);
}

/* -- samplers ------------------------------------------------------------- */

unsigned
agx_metal_sampler_size(void)
{
   return agx_chip_sampler_heap_element_size(CHIP);
}

/* MTLSamplerAddressMode -> agx_wrap, as hk_sampler.c translate_address_mode
 * (24-38) maps Vulkan's. ClampToZero is clamp-to-border with a transparent
 * black border (my choice: the nearest hardware mode; a format without
 * alpha then reads alpha from the border, not the opaque one Metal gives). */
static bool
wrap_of(unsigned mtl, enum agx_wrap *wrap, bool *zero_border, bool *colour_border)
{
   switch (mtl) {
   case 0: *wrap = AGX_WRAP_CLAMP_TO_EDGE; return true;            /* ClampToEdge */
   case 1: *wrap = AGX_WRAP_MIRRORED_CLAMP_TO_EDGE; return true;   /* MirrorClampToEdge */
   case 2: *wrap = AGX_WRAP_REPEAT; return true;                   /* Repeat */
   case 3: *wrap = AGX_WRAP_MIRRORED_REPEAT; return true;          /* MirrorRepeat */
   case 4: *wrap = AGX_WRAP_CLAMP_TO_BORDER; *zero_border = true; return true;
   case 5: *wrap = AGX_WRAP_CLAMP_TO_BORDER; *colour_border = true; return true;
   default: return false;
   }
}

bool
agx_metal_sampler(const struct agx_metal_sampler_info *info, void *out, const char **why)
{
   struct hk_native_sampler_state state = {0};

   /* hk_sampler.c translate_filter (58-66): Nearest 0, Linear 1 as Vulkan's */
   if (info->min_filter > 1 || info->mag_filter > 1) {
      *why = "min/mag filter out of range";
      return false;
   }
   state.minify = info->min_filter ? AGX_FILTER_LINEAR : AGX_FILTER_NEAREST;
   state.magnify = info->mag_filter ? AGX_FILTER_LINEAR : AGX_FILTER_NEAREST;

   /* hk_sampler.c translate_mipfilter (68-81); NotMipmapped samples level 0,
    * the Gallium driver's PIPE_TEX_MIPFILTER_NONE (agx_state.c:584) */
   switch (info->mip_filter) {
   case 0: state.mip_filter = AGX_MIP_FILTER_NONE; break;
   case 1: state.mip_filter = AGX_MIP_FILTER_NEAREST; break;
   case 2: state.mip_filter = AGX_MIP_FILTER_LINEAR; break;
   default:
      *why = "mip filter out of range";
      return false;
   }

   bool zero_border = false, colour_border = false;
   if (!wrap_of(info->address[0], &state.wrap_s, &zero_border, &colour_border) ||
       !wrap_of(info->address[1], &state.wrap_t, &zero_border, &colour_border) ||
       !wrap_of(info->address[2], &state.wrap_r, &zero_border, &colour_border)) {
      *why = "address mode out of range";
      return false;
   }

   /* hk_sampler.c translate_border_color (126-150) for the three fixed
    * colours, none of them custom on the M5 for these formats (the RGBA4
    * workaround of is_border_color_custom, 97-103, concerns a format not
    * handled here) */
   enum agx_border_colour border;
   switch (info->border_color) {
   case 0: border = AGX_BORDER_COLOUR_TRANSPARENT_BLACK; break;
   case 1: border = AGX_BORDER_COLOUR_OPAQUE_BLACK; break;
   case 2: border = AGX_BORDER_COLOUR_OPAQUE_WHITE; break;
   default:
      *why = "border colour out of range";
      return false;
   }
   if (zero_border && colour_border && border != AGX_BORDER_COLOUR_TRANSPARENT_BLACK) {
      /* one border per sampler: ClampToZero on one axis and another border
       * colour on another cannot both hold (my choice to refuse) */
      *why = "ClampToZero with a border colour other than transparent black";
      return false;
   }
   state.border_colour = colour_border ? border : AGX_BORDER_COLOUR_TRANSPARENT_BLACK; /* 190-194 */

   /* hk_sampler.c translate_texsamp_compare_op (40-56): MTLCompareFunction
    * has Vulkan's order. Metal applies it only to comparison sampling; the
    * Gen5 packer writes it whatever compare_enable says
    * (hk_native_sampler.c:122-127), and the M5 compares only in comparison
    * instructions, so it is packed as given (my choice; hk packs LEQUAL for a
    * sampler without compareEnable, hk_sampler.c:187-189). */
   static const enum agx_compare_func compare[] = {
      AGX_COMPARE_FUNC_NEVER,   AGX_COMPARE_FUNC_LESS,      AGX_COMPARE_FUNC_EQUAL,
      AGX_COMPARE_FUNC_LEQUAL,  AGX_COMPARE_FUNC_GREATER,   AGX_COMPARE_FUNC_NOT_EQUAL,
      AGX_COMPARE_FUNC_GEQUAL,  AGX_COMPARE_FUNC_ALWAYS,
   };
   if (info->compare_function >= ARRAY_SIZE(compare)) {
      *why = "compare function out of range";
      return false;
   }
   state.compare_func = compare[info->compare_function];
   state.compare_enable = false;

   /* hk_sampler.c:177-180: a power of two, 1 without anisotropy; Metal's
    * 1..16 rounded up as hk rounds Vulkan's, past 16 clamped to the device's
    * maxSamplerAnisotropy (hk_physical_device.c:1373), as Metal clamps it
    * (my choice of where to clamp) */
   state.maximum_anisotropy = util_next_power_of_two(CLAMP(info->max_anisotropy, 1, 16));

   state.minimum_lod = info->lod_min_clamp;            /* hk_sampler.c:174 */
   state.maximum_lod = info->lod_max_clamp;            /* 175 */
   state.lod_bias = 0.0f;                              /* Metal has none */
   state.reduction_mode = HK_SAMPLER_REDUCTION_WEIGHTED_AVERAGE;
   state.pixel_coordinates = !info->normalized_coordinates; /* 196 */

   if (!hk_pack_native_sampler(CHIP, (struct hk_native_sampler_descriptor *)out, &state)) {
      *why = "the M5 sampler packer refused the state";
      return false;
   }
   return true;
}

bool
agx_metal_txf_sampler(void *out)
{
   /* sampler heap entry 0 (hk_device.c:290-310) */
   return hk_pack_native_txf_sampler(CHIP, (struct hk_native_sampler_descriptor *)out);
}

/* hk_descriptor_set.c write_sampled_image_view_desc (373-380) for an M5
 * sampler: the packed sampler word, the native heap index (the M5's raw
 * index, as metal_run binds it), no clamp-to-0 sampler (-1), no software LOD
 * bias (hk_sampler.c:365-369: zero but on Gen4), at the offsets of
 * hk_sampled_image_descriptor_layout (hk_native_descriptor.h:233-242) less
 * the texture's 32 bytes. */
void
agx_metal_sampler_record(void *record, const void *sampler, uint16_t heap_index)
{
   uint8_t *r = record;
   const int16_t no_clamp_0 = -1;
   memset(r, 0, AGX_METAL_SAMPLER_RECORD_BYTES);
   memcpy(r, sampler, 8);
   memcpy(r + AGX_METAL_SAMPLER_HEAP_INDEX, &heap_index, 2);
   memcpy(r + 10, &no_clamp_0, 2);
}
