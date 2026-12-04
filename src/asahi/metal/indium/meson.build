# Copyright 2026 the m5-metal authors
# SPDX-License-Identifier: MIT

# indium_agx: Darling's Indium interface on Metal-on-AGX (C++17), and
# indium_test, its check through that interface alone. The interface's
# headers come from Darling's tree (-Dindium-include-dir); none are copied.

inc_indium = include_directories(get_option('indium-include-dir'))
# render-pass.hpp defines RenderPassDescriptor as a struct that
# render-command-encoder.hpp declares as a class
indium_cpp_args = cpp.get_supported_arguments('-Wno-mismatched-tags')

indium_agx_link_args = []
if host_machine.system() == 'darwin'
  # Mach-O: an absolute install name in the Darwin root (my choice), beside
  # the other Mach-O libraries of the native stage (libdrm)
  indium_agx_link_args += ['-Wl,-install_name,/usr/lib/native/libindium_agx.dylib']
endif

libindium_agx = shared_library(
  'indium_agx',
  files('base.cpp', 'device.cpp', 'command.cpp', 'texture.cpp',
        # textures and samplers: their layouts and descriptors (C, Mesa's
        # internals), with Honeykrisp's M5 texture, PBE and sampler packers
        # (no Vulkan types), as metal_run links them
        '../agx_metal_texture.c',
        '../../vulkan/hk_native_descriptor_pack.c', '../../vulkan/hk_native_sampler.c'),
  include_directories : [inc_indium, inc_include, inc_src, libasahi_lib_includes],
  link_with : [libasahi_metal, libasahi_compiler, libasahi_lib, libasahi_layout],
  # agx_helpers.h's generated headers (libagx_shaders.h); libasahi_lib has
  # the code
  dependencies : [idep_mesautil, idep_nir, idep_air, idep_agx_opcodes_h,
                  idep_libagx_shaders_h, idep_agx_pack, dep_libdrm, dep_thread],
  cpp_args : indium_cpp_args,
  override_options : ['cpp_std=c++17'],
  link_args : indium_agx_link_args,
  gnu_symbol_visibility : 'default',
  build_by_default : false,
)

executable('indium_test', files('test/indium_test.cpp'),
  include_directories : [inc_indium],
  link_with : [libindium_agx],
  dependencies : [dep_thread],
  cpp_args : indium_cpp_args,
  override_options : ['cpp_std=c++17'],
  build_by_default : false)
