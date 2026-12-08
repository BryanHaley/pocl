#=============================================================================
#   CMake build system files
#
#   Copyright (C) The MooGL Project
#
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#
#   The above copyright notice and this permission notice shall be included in
#   all copies or substantial portions of the Software.
#
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
#   THE SOFTWARE.
#
#=============================================================================

enable_language(OBJC)

add_pocl_device_library(pocl-devices-metal
  pocl-metal.m pocl-metal.h pocl-metal-compile.c pocl-metal-compile.h
  pocl-metal-printf.cpp pocl-metal-clspv.cpp)

set(METAL_INCLUDES ${CLSPV_INCLUDE_DIR} ${SPIRV_HEADERS_INCLUDE_DIR} ${SPIRV_CROSS_INCLUDE_DIR})
target_include_directories(pocl-devices-metal PRIVATE ${METAL_INCLUDES})
target_compile_definitions(pocl-devices-metal PRIVATE SPIRV_CROSS_C_API_MSL=1)
set_source_files_properties(pocl-metal.m PROPERTIES COMPILE_FLAGS "-fobjc-arc")

set(METAL_LIBS ${CLSPV_CORE_LIBRARY} ${SPIRV_CROSS_LIBRARIES}
  "-framework Metal" "-framework Foundation" c++)
if(ENABLE_LOADABLE_DRIVERS)
  target_link_libraries(pocl-devices-metal PRIVATE pocl-devices-basic ${METAL_LIBS})
  # clspv is installed beside the driver
  set_target_properties(pocl-devices-metal PROPERTIES INSTALL_RPATH "@loader_path")
  install(FILES ${CLSPV_CORE_LIBRARY}
          DESTINATION ${POCL_INSTALL_PRIVATE_LIBDIR_REL} COMPONENT "lib")
endif()
