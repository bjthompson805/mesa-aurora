# Copyright 2026 the m5-metal authors
# SPDX-License-Identifier: MIT

# Metal on AGX: the argument-table binding pass and the compile of a Metal
# function to M5 code, a kernel's launch and submission on the M5
# (agx_metal_dispatch.h) and the runtime helpers a C++ runtime calls
# (agx_metal_runtime.h) (libasahi_metal); air_agx, the offline AIR -> M5
# machine code tool; metal_run and metal_draw, the GPU checks; indium_agx,
# Darling's Indium interface on all of it (m5-metal branch).

libasahi_metal = static_library(
  'asahi_metal',
  files('agx_metal_lower.c', 'agx_metal_compile.c', 'agx_metal_dispatch.c',
        'agx_metal_runtime.c', 'agx_metal_texture.c', 'agx_metal_render.c',
        'agx_metal_blit.c',
        # Honeykrisp's M5 texture, PBE and sampler packers and render-command
        # helpers (no Vulkan types), shared by everything below
        '../vulkan/hk_native_descriptor_pack.c', '../vulkan/hk_native_sampler.c',
        '../vulkan/hk_drm_render_core.c'),
  # agx_device.h's libagx headers only: libasahi_lib has libagx's code
  include_directories : [inc_include, inc_src, libasahi_lib_includes,
                         include_directories('../libagx')],
  dependencies : [idep_nir, idep_mesautil, idep_air, idep_agx_opcodes_h,
                  idep_agx_pack, idep_libagx_shaders_h, dep_libdrm],
  gnu_symbol_visibility : 'hidden',
  build_by_default : false,
)

executable('air_agx', files('air_agx.c'),
  include_directories : [inc_include, inc_src, inc_asahi],
  dependencies : [idep_mesautil, idep_nir, idep_air, idep_agx_opcodes_h],
  link_with : [libasahi_metal, libasahi_compiler, libasahi_lib, libasahi_layout],
  build_by_default : false)

# one Metal kernel on the M5 through agxdrm (the first end-to-end check)
executable('metal_run', files('metal_run.c'),
  include_directories : [inc_include, inc_src, libasahi_lib_includes],
  dependencies : [idep_mesautil, idep_nir, idep_air, idep_agx_opcodes_h,
                  idep_libagx, idep_libagx_shaders_h, idep_agx_pack, dep_libdrm],
  link_with : [libasahi_metal, libasahi_compiler, libasahi_lib, libasahi_layout],
  build_by_default : false)

# Darling's Indium (the C++ interface its Metal.framework is written on),
# natively on the M5 through the above: indium/. The interface's headers stay
# in Darling's tree (-Dindium-include-dir=.../deps/indium/include).
if get_option('indium-include-dir') != ''
  subdir('indium')
endif

# one triangle on the M5 through agxdrm, drawn as Honeykrisp draws on M5
executable('metal_draw', files('metal_draw.c'),
  include_directories : [inc_include, inc_src, libasahi_lib_includes],
  dependencies : [idep_mesautil, idep_nir, idep_air, idep_agx_opcodes_h,
                  idep_libagx, idep_libagx_shaders_h, idep_agx_pack, dep_libdrm],
  link_with : [libasahi_metal, libasahi_compiler, libasahi_lib, libasahi_layout],
  build_by_default : false)

# the render API (agx_metal_render.h) on the M5: two passes, LOAD, indexed
executable('metal_pass', files('metal_pass.c'),
  include_directories : [inc_include, inc_src, libasahi_lib_includes],
  dependencies : [idep_mesautil, idep_nir, idep_air, idep_agx_opcodes_h,
                  idep_libagx, idep_libagx_shaders_h, idep_agx_pack, dep_libdrm],
  link_with : [libasahi_metal, libasahi_compiler, libasahi_lib, libasahi_layout],
  build_by_default : false)
