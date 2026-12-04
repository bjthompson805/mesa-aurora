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

indium_agx_files = files('base.cpp', 'device.cpp', 'command.cpp', 'texture.cpp', 'render.cpp',
                         'blit.cpp')
indium_agx_deps = []

# IndiumKit (CAMetalLayer's backend) on Wayland, kit.cpp: wayland-client
# (the Mach-O one of the native stage when cross-building for Darwin) and
# the stable linux-dmabuf protocol, generated with the build machine's
# wayland-scanner and wayland-protocols
indium_wl_client = dependency('wayland-client', required : false)
if indium_wl_client.found()
  indium_wl_scanner = find_program('wayland-scanner', native : true)
  indium_wl_protocols = dependency('wayland-protocols', native : true)
  indium_dmabuf_xml = indium_wl_protocols.get_variable(pkgconfig : 'pkgdatadir') / 'stable/linux-dmabuf/linux-dmabuf-v1.xml'
  indium_dmabuf_h = custom_target('indium-linux-dmabuf-v1-client-protocol.h',
    input : indium_dmabuf_xml,
    output : 'linux-dmabuf-v1-client-protocol.h',
    command : [indium_wl_scanner, 'client-header', '@INPUT@', '@OUTPUT@'])
  indium_dmabuf_c = custom_target('indium-linux-dmabuf-v1-protocol.c',
    input : indium_dmabuf_xml,
    output : 'linux-dmabuf-v1-protocol.c',
    command : [indium_wl_scanner, 'private-code', '@INPUT@', '@OUTPUT@'])
  indium_agx_files += [files('kit.cpp'), indium_dmabuf_h, indium_dmabuf_c]
  indium_agx_deps += [indium_wl_client]
endif

libindium_agx = shared_library(
  'indium_agx',
  # textures, samplers and rendering come with libasahi_metal
  indium_agx_files,
  include_directories : [inc_indium, inc_include, inc_src, libasahi_lib_includes],
  link_with : [libasahi_metal, libasahi_compiler, libasahi_lib, libasahi_layout],
  # agx_helpers.h's generated headers (libagx_shaders.h); libasahi_lib has
  # the code
  dependencies : [idep_mesautil, idep_nir, idep_air, idep_agx_opcodes_h,
                  idep_libagx_shaders_h, idep_agx_pack, dep_libdrm, dep_thread,
                  indium_agx_deps],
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

if indium_wl_client.found()
  indium_xdg_xml = indium_wl_protocols.get_variable(pkgconfig : 'pkgdatadir') / 'stable/xdg-shell/xdg-shell.xml'
  indium_xdg_h = custom_target('indium-xdg-shell-client-protocol.h',
    input : indium_xdg_xml,
    output : 'xdg-shell-client-protocol.h',
    command : [indium_wl_scanner, 'client-header', '@INPUT@', '@OUTPUT@'])
  indium_xdg_c = custom_target('indium-xdg-shell-protocol.c',
    input : indium_xdg_xml,
    output : 'xdg-shell-protocol.c',
    command : [indium_wl_scanner, 'private-code', '@INPUT@', '@OUTPUT@'])
  executable('kit_test', [files('test/kit_test.cpp'), indium_xdg_h, indium_xdg_c],
    include_directories : [inc_indium, inc_include],
    link_with : [libindium_agx],
    dependencies : [dep_thread, indium_wl_client],
    cpp_args : indium_cpp_args,
    override_options : ['cpp_std=c++17'],
    build_by_default : false)
endif
