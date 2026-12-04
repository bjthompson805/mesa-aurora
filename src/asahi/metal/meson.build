# Copyright 2026 the m5-metal authors
# SPDX-License-Identifier: MIT

# Metal on AGX: the argument-table binding pass and the compile of a Metal
# function to M5 code (libasahi_metal), and air_agx, the offline AIR -> M5
# machine code tool (m5-metal branch).

libasahi_metal = static_library(
  'asahi_metal',
  files('agx_metal_lower.c', 'agx_metal_compile.c'),
  include_directories : [inc_include, inc_src, inc_asahi],
  dependencies : [idep_nir, idep_mesautil, idep_air, idep_agx_opcodes_h],
  gnu_symbol_visibility : 'hidden',
  build_by_default : false,
)

executable('air_agx', files('air_agx.c'),
  include_directories : [inc_include, inc_src, inc_asahi],
  dependencies : [idep_mesautil, idep_nir, idep_air, idep_agx_opcodes_h],
  link_with : [libasahi_metal, libasahi_compiler, libasahi_lib, libasahi_layout],
  build_by_default : false)

# one Metal kernel on the M5 through agxdrm (the first end-to-end check)
executable('metal_run', files('metal_run.c',
    # Honeykrisp's M5 texture and sampler descriptor packers (no Vulkan types)
    '../vulkan/hk_native_descriptor_pack.c', '../vulkan/hk_native_sampler.c'),
  include_directories : [inc_include, inc_src, libasahi_lib_includes],
  dependencies : [idep_mesautil, idep_nir, idep_air, idep_agx_opcodes_h,
                  idep_libagx, idep_libagx_shaders_h, idep_agx_pack, dep_libdrm],
  link_with : [libasahi_metal, libasahi_compiler, libasahi_lib, libasahi_layout],
  build_by_default : false)

# one triangle on the M5 through agxdrm, drawn as Honeykrisp draws on M5
executable('metal_draw', files('metal_draw.c',
    # Honeykrisp's M5 PBE packer and render-command helpers (no Vulkan types)
    '../vulkan/hk_native_descriptor_pack.c', '../vulkan/hk_drm_render_core.c',
    '../vulkan/hk_native_sampler.c'),
  include_directories : [inc_include, inc_src, libasahi_lib_includes],
  dependencies : [idep_mesautil, idep_nir, idep_air, idep_agx_opcodes_h,
                  idep_libagx, idep_libagx_shaders_h, idep_agx_pack, dep_libdrm],
  link_with : [libasahi_metal, libasahi_compiler, libasahi_lib, libasahi_layout],
  build_by_default : false)
