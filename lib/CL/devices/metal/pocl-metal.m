/* pocl-metal.m - a driver for Apple GPUs through Metal.

   Kernels go OpenCL C -> clspv -> SPIR-V -> SPIRV-Cross -> MSL -> Metal.
   The device shares memory with the host and the CPU devices, so PoCL's own
   buffer commands work unchanged; a kernel sees each buffer through a
   no-copy MTLBuffer over the pages it lives in. Images live in host memory
   too, so the basic driver's image commands work unchanged; a kernel gets a
   Metal texture copied from the image, and copied back if it may write it.
   Commands run one at a time, in order, the way the basic CPU driver runs
   them.

   Copyright (C) The MooGL Project

   Permission is hereby granted, free of charge, to any person obtaining a copy
   of this software and associated documentation files (the "Software"), to
   deal in the Software without restriction, including without limitation the
   rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
   sell copies of the Software, and to permit persons to whom the Software is
   furnished to do so, subject to the following conditions:

   The above copyright notice and this permission notice shall be included in
   all copies or substantial portions of the Software.

   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
   FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
   IN THE SOFTWARE.
*/

#import <Metal/Metal.h>
#include <unistd.h>

#include "pocl-metal.h"
#include "pocl-metal-compile.h"

#include "common.h"
#include "common_driver.h"
#include "devices.h"
#include "pocl_llvm.h"
#include "pocl_local_size.h"
#include "pocl_mem_management.h"
#include "pocl_timing.h"
#include "pocl_image_util.h"
#include "pocl_util.h"
#include "pocl_version.h"
#include "spirv_queries.h"
#include "utlist.h"

typedef struct
{
  cl_bool available;
  /* commands ready to run, which the driver thread takes in order */
  pocl_lock_t work_lock;
  pocl_cond_t work_cond;
  _cl_command_node *work_list;
  int exit_requested;
  pthread_t thread;
  void *device; /* id<MTLDevice> */
  void *queue;  /* id<MTLCommandQueue> */
  /* coarse-grain SVM: allocations come from one buffer, so a host address
     and its device address differ by the same amount for all of them */
  pocl_lock_t svm_lock;
  void *svm_arena; /* id<MTLBuffer>, made at the first clSVMAlloc */
  char *svm_host;
  uint64_t svm_dev;
  size_t svm_size;
  struct svm_block *svm_blocks;
  unsigned svm_nblocks;
} metal_device_data_t;

/* a piece of the SVM arena, in address order */
struct svm_block
{
  size_t offset, size;
  int used;
};

typedef struct
{
  pocl_cond_t cond;
} metal_event_data_t;

static void *driver_thread (void *dev);

static cl_program_binary_type metal_binary_type (cl_device_id device,
                                                 size_t length,
                                                 const char *binary);
static cl_int metal_gl_context_assoc (cl_device_id device,
                                      cl_gl_context_info type,
                                      const cl_context_properties *props);

static cl_int metal_get_subgroup_info (cl_device_id, cl_kernel, unsigned,
                                       cl_kernel_sub_group_info, size_t,
                                       const void *, size_t, void *, size_t *);

void
pocl_metal_init_device_ops (struct pocl_device_ops *ops)
{
  ops->device_name = "metal";

  ops->probe = pocl_metal_probe;
  ops->init = pocl_metal_init;
  ops->uninit = pocl_metal_uninit;
  ops->reinit = NULL;

  ops->alloc_mem_obj = pocl_driver_alloc_mem_obj;
  ops->free = pocl_driver_free;
  ops->read = pocl_driver_read;
  ops->read_rect = pocl_driver_read_rect;
  ops->write = pocl_driver_write;
  ops->write_rect = pocl_driver_write_rect;
  ops->copy = pocl_driver_copy;
  ops->copy_with_size = pocl_driver_copy_with_size;
  ops->copy_rect = pocl_driver_copy_rect;
  ops->memfill = pocl_driver_memfill;
  ops->map_mem = pocl_driver_map_mem;
  ops->unmap_mem = pocl_driver_unmap_mem;
  ops->get_mapping_ptr = pocl_driver_get_mapping_ptr;
  ops->free_mapping_ptr = pocl_driver_free_mapping_ptr;
  ops->can_migrate_d2d = NULL;
  ops->migrate_d2d = NULL;

  struct pocl_device_ops basic = { 0 };
  pocl_basic_init_device_ops (&basic);
  ops->copy_image_rect = basic.copy_image_rect;
  ops->write_image_rect = basic.write_image_rect;
  ops->read_image_rect = basic.read_image_rect;
  ops->map_image = basic.map_image;
  ops->unmap_image = basic.unmap_image;
  ops->fill_image = basic.fill_image;

  ops->run = pocl_metal_run;
  ops->run_native = NULL;

  ops->build_source = pocl_metal_build_source;
  ops->link_program = pocl_metal_link_program;
  ops->build_binary = pocl_metal_build_binary;
  ops->free_program = pocl_metal_free_program;
  ops->get_subgroup_info_ext = metal_get_subgroup_info;
  ops->count_kernels = pocl_metal_count_kernels;
  ops->setup_metadata = pocl_metal_setup_metadata;
  ops->supports_binary = pocl_metal_supports_binary;
  ops->get_gl_context_assoc = metal_gl_context_assoc;
  ops->binary_type = metal_binary_type;
  ops->build_poclbinary = pocl_metal_build_poclbinary;
  ops->compile_kernel = NULL;

  ops->join = pocl_metal_join;
  ops->submit = pocl_metal_submit;
  ops->broadcast = pocl_broadcast;
  ops->notify = pocl_metal_notify;
  ops->flush = pocl_metal_flush;
  ops->init_queue = pocl_metal_init_queue;
  ops->free_queue = pocl_metal_free_queue;
  ops->notify_cmdq_finished = pocl_metal_notify_cmdq_finished;
  ops->notify_event_finished = pocl_metal_notify_event_finished;
  ops->update_event = pocl_metal_update_event;
  ops->wait_event = pocl_metal_wait_event;
  ops->free_event_data = pocl_metal_free_event_data;
  ops->build_hash = pocl_metal_build_hash;
  ops->compute_local_size = pocl_default_local_size_optimizer;
  ops->get_synchronized_timestamps = pocl_driver_get_synchronized_timestamps;
  ops->svm_alloc = pocl_metal_svm_alloc;
  ops->set_kernel_exec_info_ext = pocl_metal_set_kernel_exec_info_ext;
  ops->svm_free = pocl_metal_svm_free;
  ops->svm_copy = pocl_driver_svm_copy;
  ops->svm_fill = pocl_driver_svm_fill;
  ops->svm_copy_rect = pocl_driver_copy_rect_memcpy;
  ops->svm_fill_rect = pocl_driver_svm_fill_rect;
}

/* image formats, and the Metal pixel format each one is */
static const struct
{
  cl_image_format cl;
  MTLPixelFormat mtl;
} formats[] = {
#define F(O, T, M) { { O, T }, MTLPixelFormat##M }
#define CHANNELS(O, C)                                                        \
  F (O, CL_UNORM_INT8, C##8Unorm), F (O, CL_SNORM_INT8, C##8Snorm),          \
      F (O, CL_UNORM_INT16, C##16Unorm), F (O, CL_SNORM_INT16, C##16Snorm),  \
      F (O, CL_SIGNED_INT8, C##8Sint), F (O, CL_UNSIGNED_INT8, C##8Uint),    \
      F (O, CL_SIGNED_INT16, C##16Sint), F (O, CL_UNSIGNED_INT16, C##16Uint),\
      F (O, CL_SIGNED_INT32, C##32Sint), F (O, CL_UNSIGNED_INT32, C##32Uint),\
      F (O, CL_HALF_FLOAT, C##16Float), F (O, CL_FLOAT, C##32Float)
  CHANNELS (CL_R, R),
  CHANNELS (CL_RG, RG),
  CHANNELS (CL_RGBA, RGBA),
  F (CL_BGRA, CL_UNORM_INT8, BGRA8Unorm),
  /* cl_khr_depth_images, last as only 2D images take them; kernels see a
     one-channel float image */
  F (CL_DEPTH, CL_FLOAT, R32Float),
  F (CL_DEPTH, CL_UNORM_INT16, R16Unorm),
#undef CHANNELS
#undef F
};

#define NFORMATS (sizeof formats / sizeof formats[0])
static cl_image_format cl_formats[NFORMATS];

static MTLPixelFormat
pixel_format (cl_channel_order order, cl_channel_type type)
{
  for (size_t i = 0; i < NFORMATS; i++)
    if (formats[i].cl.image_channel_order == order
        && formats[i].cl.image_channel_data_type == type)
      return formats[i].mtl;
  return MTLPixelFormatInvalid;
}

unsigned int
pocl_metal_probe (struct pocl_device_ops *ops)
{
  int env_count = pocl_device_get_env_count (ops->device_name);

  if (env_count >= 0)
    return env_count;
  @autoreleasepool
    {
      return MTLCreateSystemDefaultDevice () != nil ? 1 : 0;
    }
}

cl_int
pocl_metal_init (unsigned j, cl_device_id dev, const char *parameters)
{
  @autoreleasepool
    {
      id<MTLDevice> mdev = MTLCreateSystemDefaultDevice ();
      metal_device_data_t *d;

      if (mdev == nil)
        return CL_DEVICE_NOT_FOUND;
      if (@available (macOS 15.0, *))
        metal_msl_minor = 2;
      if (!(d = calloc (1, sizeof *d)))
        return CL_OUT_OF_HOST_MEMORY;

      d->available = CL_TRUE;
      d->device = (__bridge_retained void *)mdev;
      d->queue = (__bridge_retained void *)[mdev newCommandQueue];
      POCL_INIT_LOCK (d->work_lock);
      POCL_INIT_LOCK (d->svm_lock);
      POCL_INIT_COND (d->work_cond);
      dev->data = d;
      if (pthread_create (&d->thread, NULL, driver_thread, dev))
        return CL_OUT_OF_HOST_MEMORY;
      dev->available = &d->available;

      pocl_init_default_device_infos (
          dev, "cl_khr_byte_addressable_store "
               "cl_khr_global_int32_base_atomics "
               "cl_khr_global_int32_extended_atomics "
               "cl_khr_local_int32_base_atomics "
               "cl_khr_local_int32_extended_atomics cl_khr_3d_image_writes "
               "cl_khr_gl_sharing cl_APPLE_gl_sharing cl_khr_il_program "
               "cl_khr_spirv_queries cl_khr_extended_bit_ops "
               "cl_khr_suggested_local_work_size cl_khr_device_uuid "
               "cl_khr_integer_dot_product cl_khr_fp16 cl_khr_depth_images "
               "cl_khr_subgroups cl_khr_subgroup_extended_types "
               "cl_khr_subgroup_non_uniform_vote cl_khr_subgroup_ballot "
               "cl_khr_subgroup_non_uniform_arithmetic "
               "cl_khr_subgroup_shuffle cl_khr_subgroup_shuffle_relative "
               "cl_khr_subgroup_clustered_reduce cl_khr_subgroup_rotate");
      /* GL objects through MooGL, in PoCL's pocl_moogl.c */
      dev->has_gl_interop = CL_TRUE;
      dev->non_uniform_work_group_support = CL_TRUE;
      if (metal_msl_minor >= 2)
        {
          dev->atomic_memory_capabilities
              = CL_DEVICE_ATOMIC_ORDER_RELAXED | CL_DEVICE_ATOMIC_ORDER_ACQ_REL
                | CL_DEVICE_ATOMIC_ORDER_SEQ_CST
                | CL_DEVICE_ATOMIC_SCOPE_WORK_GROUP
                | CL_DEVICE_ATOMIC_SCOPE_DEVICE;
          dev->atomic_fence_capabilities
              = CL_DEVICE_ATOMIC_ORDER_RELAXED | CL_DEVICE_ATOMIC_ORDER_ACQ_REL
                | CL_DEVICE_ATOMIC_ORDER_SEQ_CST
                | CL_DEVICE_ATOMIC_SCOPE_WORK_ITEM
                | CL_DEVICE_ATOMIC_SCOPE_WORK_GROUP
                | CL_DEVICE_ATOMIC_SCOPE_DEVICE;
        }
      dev->wg_collective_func_support = CL_TRUE;

      dev->type = CL_DEVICE_TYPE_GPU;
      dev->vendor = "Apple";
      dev->vendor_id = 0x1027f00;
      dev->short_name = "metal";
      dev->long_name = strdup (mdev.name.UTF8String);
      dev->profile = "FULL_PROFILE";

      dev->version = "OpenCL 3.1 pocl Metal";
      dev->version_as_int = 310;
      dev->version_as_cl = CL_MAKE_VERSION (3, 1, 0);
      dev->opencl_c_version_as_opt = "CL3.0";
      dev->opencl_c_version_as_cl = CL_MAKE_VERSION (3, 0, 0);
      if (metal_msl_minor >= 2)
        metal_clspv_features = METAL_CLSPV_FEATURES METAL_ATOMIC_FEATURES;
      static char features[512];
      snprintf (features, sizeof features, "%s,__opencl_c_fp16",
                metal_clspv_features);
      for (char *c = features; *c; c++)
        if (*c == ',')
          *c = ' ';
      dev->features = features;

      /* the same memory as the host and the CPU devices */
      dev->global_mem_id = 0;
      dev->host_unified_memory = CL_TRUE;
      dev->global_mem_size = mdev.recommendedMaxWorkingSetSize;
      dev->max_mem_alloc_size
          = MIN (dev->global_mem_size / 4, (cl_ulong)mdev.maxBufferLength);
      dev->global_mem_cache_type = CL_READ_WRITE_CACHE;
      dev->global_mem_cacheline_size = 128;
      dev->global_mem_cache_size = 0;
      dev->max_constant_buffer_size = 65536;
      dev->local_mem_type = CL_LOCAL;
      dev->local_mem_size = mdev.maxThreadgroupMemoryLength;

      dev->max_compute_units = 1;
      dev->max_clock_frequency = 1000;
      dev->max_work_item_dimensions = 3;
      dev->max_work_group_size = mdev.maxThreadsPerThreadgroup.width;
      dev->max_work_item_sizes[0] = mdev.maxThreadsPerThreadgroup.width;
      dev->max_work_item_sizes[1] = mdev.maxThreadsPerThreadgroup.height;
      dev->max_work_item_sizes[2] = mdev.maxThreadsPerThreadgroup.depth;
      dev->preferred_wg_size_multiple = 32;
      /* sub-groups are SIMD groups of 32, all of a threadgroup resident at
         once, so one can wait on another */
      dev->max_num_sub_groups = dev->max_work_group_size / METAL_SIMD_WIDTH;
      dev->sub_group_independent_forward_progress = CL_TRUE;

      /* buffers reach kernels as 64-bit GPU addresses */
      dev->address_bits = 64;
      dev->image_support = CL_TRUE;
      dev->max_read_image_args = 128;
      dev->max_write_image_args = dev->max_read_write_image_args = 64;
      dev->max_samplers = METAL_MAX_SAMPLER_INDEX + 1;
      dev->image2d_max_width = dev->image2d_max_height = 16384;
      dev->image3d_max_width = dev->image3d_max_height
          = dev->image3d_max_depth = 2048;
      dev->image_max_array_size = 2048;
      dev->image_max_buffer_size = 1 << 26;
      for (size_t i = 0; i < NFORMATS; i++)
        cl_formats[i] = formats[i].cl;
      for (int i = 0; i < NUM_OPENCL_IMAGE_TYPES; i++)
        {
          int depth = i == pocl_opencl_image_type_to_index (CL_MEM_OBJECT_IMAGE2D)
                      || i == pocl_opencl_image_type_to_index (
                             CL_MEM_OBJECT_IMAGE2D_ARRAY);
          dev->image_formats[i] = cl_formats;
          dev->num_image_formats[i] = depth ? NFORMATS : NFORMATS - 2;
        }
      dev->single_fp_config = CL_FP_ROUND_TO_NEAREST | CL_FP_INF_NAN | CL_FP_FMA;
      dev->double_fp_config = 0;
      dev->half_fp_config = CL_FP_ROUND_TO_NEAREST | CL_FP_INF_NAN;
      dev->preferred_vector_width_double = dev->native_vector_width_double = 0;
      dev->preferred_vector_width_half = dev->native_vector_width_half = 1;

      dev->compiler_available = CL_TRUE;
      dev->linker_available = CL_TRUE;
      dev->device_side_printf = 0;
      dev->printf_buffer_size = 1048576;
      dev->execution_capabilities = CL_EXEC_KERNEL;
      /* out of order: a command runs as soon as what it waits on is done */
      dev->on_host_queue_props
          = CL_QUEUE_PROFILING_ENABLE | CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE;
      dev->global_var_max_size = 1 << 20;
      dev->global_var_pref_size = 1 << 16;
      /* the arena's GPU addresses aren't the host's, so pointers are moved
         between them in kernels (clspv's -svm-arena) */
      dev->svm_caps = CL_DEVICE_SVM_COARSE_GRAIN_BUFFER;
      dev->svm_allocation_priority = 2;
      dev->max_sub_devices = 0;
      dev->num_partition_properties = 0;
      dev->num_partition_types = 0;

      dev->supported_spir_v_versions = "SPIR-V_1.5 SPIR-V_1.4 SPIR-V_1.3 "
                                       "SPIR-V_1.2 SPIR-V_1.1 SPIR-V_1.0";
      dev->supported_spirv_extensions = "";

      pocl_setup_opencl_c_with_version (dev);
      pocl_setup_features_with_version (dev);
      pocl_setup_extensions_with_version (dev);
      dev->dot_product_caps
          = CL_DEVICE_INTEGER_DOT_PRODUCT_INPUT_4x8BIT_KHR
            | CL_DEVICE_INTEGER_DOT_PRODUCT_INPUT_4x8BIT_PACKED_KHR;
      memset (&dev->dot_product_accel_props_8bit, 0,
              sizeof dev->dot_product_accel_props_8bit);
      memset (&dev->dot_product_accel_props_4x8bit, 0,
              sizeof dev->dot_product_accel_props_4x8bit);
      pocl_set_device_uuid (dev->device_uuid, j, dev->ops->device_name);
      pocl_set_driver_uuid (dev->driver_uuid, POCL_VERSION_FULL);
      dev->luid_is_valid = 0;
      memset (dev->device_luid, 0, CL_LUID_SIZE_KHR);
      dev->device_node_mask = 1;

      pocl_setup_ils_with_version (dev);
      pocl_setup_spirv_queries (dev);
      /* the OpenCL-CTS release MooCL is tested with */
      dev->version_of_latest_passed_cts = "v2026-07-09-00";
      return CL_SUCCESS;
    }
}

/* MOOCL_SVM_ARENA_MB sets the arena's size; a kernel run that can see it
   keeps all of it in memory */
void *
pocl_metal_svm_alloc (cl_device_id dev, cl_svm_mem_flags flags, size_t size)
{
  metal_device_data_t *d = dev->data;
  const size_t align = 128;
  void *ptr = NULL;

  size = (size + align - 1) & ~(align - 1);
  POCL_LOCK (d->svm_lock);
  if (!d->svm_arena)
    {
      size_t mb = pocl_get_int_option ("MOOCL_SVM_ARENA_MB", 256);
      id<MTLBuffer> b = [(__bridge id<MTLDevice>)d->device
          newBufferWithLength:mb << 20
                      options:MTLResourceStorageModeShared];
      d->svm_blocks = malloc (sizeof *d->svm_blocks);
      if (b && d->svm_blocks)
        {
          d->svm_arena = (__bridge_retained void *)b;
          d->svm_host = b.contents;
          d->svm_dev = b.gpuAddress;
          d->svm_size = b.length;
          d->svm_blocks[0] = (struct svm_block){ 0, b.length, 0 };
          d->svm_nblocks = 1;
        }
    }
  for (unsigned i = 0; i < d->svm_nblocks; i++)
    {
      struct svm_block *blk = &d->svm_blocks[i];
      if (blk->used || blk->size < size)
        continue;
      if (blk->size > size)
        {
          struct svm_block *grown = realloc (
              d->svm_blocks, (d->svm_nblocks + 1) * sizeof *grown);
          if (!grown)
            break;
          d->svm_blocks = grown;
          blk = &d->svm_blocks[i];
          memmove (blk + 1, blk, (d->svm_nblocks - i) * sizeof *blk);
          d->svm_nblocks++;
          blk[1].offset = blk->offset + size;
          blk[1].size = blk->size - size;
          blk[1].used = 0;
          blk->size = size;
        }
      blk->used = 1;
      ptr = d->svm_host + blk->offset;
      break;
    }
  POCL_UNLOCK (d->svm_lock);
  return ptr;
}

/* the whole SVM arena is resident for every kernel, so a kernel can reach
   any SVM pointer; system memory it can't */
cl_int
pocl_metal_set_kernel_exec_info_ext (cl_device_id dev,
                                     unsigned program_device_i,
                                     cl_kernel kernel, cl_uint param_name,
                                     size_t param_value_size,
                                     const void *param_value)
{
  switch (param_name)
    {
    case CL_KERNEL_EXEC_INFO_SVM_PTRS:
      return CL_SUCCESS;
    case CL_KERNEL_EXEC_INFO_SVM_FINE_GRAIN_SYSTEM:
      return param_value && *(const cl_bool *)param_value
                 ? CL_INVALID_OPERATION
                 : CL_SUCCESS;
    default:
      return CL_INVALID_VALUE;
    }
}

void
pocl_metal_svm_free (cl_device_id dev, void *svm_ptr)
{
  metal_device_data_t *d = dev->data;

  POCL_LOCK (d->svm_lock);
  for (unsigned i = 0; i < d->svm_nblocks; i++)
    if (d->svm_blocks[i].used
        && d->svm_host + d->svm_blocks[i].offset == (char *)svm_ptr)
      {
        d->svm_blocks[i].used = 0;
        /* join free neighbours */
        if (i + 1 < d->svm_nblocks && !d->svm_blocks[i + 1].used)
          {
            d->svm_blocks[i].size += d->svm_blocks[i + 1].size;
            memmove (&d->svm_blocks[i + 1], &d->svm_blocks[i + 2],
                     (d->svm_nblocks - i - 2) * sizeof *d->svm_blocks);
            d->svm_nblocks--;
          }
        if (i > 0 && !d->svm_blocks[i - 1].used)
          {
            d->svm_blocks[i - 1].size += d->svm_blocks[i].size;
            memmove (&d->svm_blocks[i], &d->svm_blocks[i + 1],
                     (d->svm_nblocks - i - 1) * sizeof *d->svm_blocks);
            d->svm_nblocks--;
          }
        break;
      }
  POCL_UNLOCK (d->svm_lock);
}

cl_int
pocl_metal_uninit (unsigned j, cl_device_id dev)
{
  metal_device_data_t *d = dev->data;

  if (d)
    {
      POCL_LOCK (d->work_lock);
      d->exit_requested = 1;
      POCL_SIGNAL_COND (d->work_cond);
      POCL_UNLOCK (d->work_lock);
      pthread_join (d->thread, NULL);
      if (d->svm_arena)
        CFRelease (d->svm_arena);
      free (d->svm_blocks);
      CFRelease (d->queue);
      CFRelease (d->device);
      POCL_DESTROY_COND (d->work_cond);
      POCL_DESTROY_LOCK (d->work_lock);
      free (d);
      dev->data = NULL;
    }
  return CL_SUCCESS;
}

char *
pocl_metal_build_hash (cl_device_id device)
{
  return strdup ("metal-clspv-spirvcross");
}

/* programs */

static void
append_log (cl_program program, cl_uint device_i, const char *text)
{
  if (text && text[0])
    pocl_append_to_buildlog (program, device_i, strdup (text),
                             strlen (text) + 1);
}

/* clCompileProgram and libraries leave LLVM bitcode, after a header that
   says which */
typedef struct
{
  char magic[8];
  uint32_t type; /* CL_PROGRAM_BINARY_TYPE_* */
  uint32_t unused;
} bitcode_header_t;

static const char bitcode_magic[8] = "MooCLbc";

static int
is_bitcode (const void *binary, size_t length)
{
  return length > sizeof (bitcode_header_t)
         && !memcmp (binary, bitcode_magic, sizeof bitcode_magic);
}

static cl_program_binary_type
bitcode_type (const void *binary)
{
  bitcode_header_t h;

  memcpy (&h, binary, sizeof h);
  return h.type;
}

/* the header, then the bitcode */
static void *
with_header (const void *bc, size_t size, cl_program_binary_type type,
             size_t *out_size)
{
  bitcode_header_t h = { { 0 }, type, 0 };
  char *out = malloc (sizeof h + size);

  memcpy (h.magic, bitcode_magic, sizeof h.magic);
  if (out)
    {
      memcpy (out, &h, sizeof h);
      memcpy (out + sizeof h, bc, size);
      *out_size = sizeof h + size;
    }
  return out;
}

static MTLCompileOptions *
compile_options (void)
{
  MTLCompileOptions *opts = [MTLCompileOptions new];

  /* OpenCL wants IEEE results unless the program asks otherwise */
  opts.mathMode = MTLMathModeSafe;
  opts.languageVersion = MTLLanguageVersion3_0;
  if (@available (macOS 15.0, *))
    if (metal_msl_minor >= 2)
      opts.languageVersion = MTLLanguageVersion3_2;
  return opts;
}

static void
free_metal_program (metal_program_t *mp)
{
  for (uint32_t k = 0; k < mp->nkernels; k++)
    {
      if (mp->kernels[k].library)
        CFRelease (mp->kernels[k].library);
      if (mp->kernels[k].pipelines)
        CFRelease (mp->kernels[k].pipelines);
    }
  if (mp->vars_buffer)
    CFRelease (mp->vars_buffer);
  metal_program_free (mp);
  free (mp);
}

/* each kernel's MSL to a Metal library; the SPIR-V is what clGetProgramInfo
   hands back as the binary */
static int
finish_program (cl_program program, cl_uint device_i, metal_program_t *mp)
{
  cl_device_id dev = program->devices[device_i];
  metal_device_data_t *d = dev->data;
  MTLCompileOptions *opts = compile_options ();

  for (uint32_t k = 0; k < mp->nkernels; k++)
    {
      metal_kernel_t *mk = &mp->kernels[k];
      NSError *err = nil;

      if (pocl_get_bool_option ("MOOCL_DUMP_MSL", 0))
        fprintf (stderr, "%s\n", mk->msl);
      id<MTLLibrary> lib = [(__bridge id<MTLDevice>)d->device
          newLibraryWithSource:@(mk->msl)
                       options:opts
                         error:&err];
      if (lib == nil)
        {
          append_log (program, device_i, "Metal: ");
          append_log (program, device_i, mk->name);
          append_log (program, device_i, ": ");
          append_log (program, device_i, err.localizedDescription.UTF8String);
          free_metal_program (mp);
          return CL_BUILD_PROGRAM_FAILURE;
        }
      mk->library = (__bridge_retained void *)lib;
      mk->pipelines = (__bridge_retained void *)[NSMutableDictionary new];
    }
  append_log (program, device_i, mp->log);

  if (!program->binaries[device_i])
    {
      program->binary_sizes[device_i] = mp->spirv_words * 4;
      program->binaries[device_i] = malloc (program->binary_sizes[device_i]);
      if (program->binaries[device_i])
        memcpy (program->binaries[device_i], mp->spirv,
                program->binary_sizes[device_i]);
    }

  program->data[device_i] = mp;
  program->global_var_total_size[device_i] = mp->vars_size;
  return CL_SUCCESS;
}

int
pocl_metal_build_source (cl_program program, cl_uint device_i,
                         cl_uint num_input_headers,
                         const cl_program *input_headers,
                         const char **header_include_names, int link_program)
{
  @autoreleasepool
    {
      metal_program_t *mp;

      /* clCompileProgram: LLVM bitcode, linked later */
      if (!link_program)
        {
          const char *names[num_input_headers ? num_input_headers : 1];
          const char *sources[num_input_headers ? num_input_headers : 1];
          metal_headers_t h = { num_input_headers, names, sources };
          void *bc = NULL;
          size_t bc_size = 0;
          char *log = NULL;

          for (cl_uint i = 0; i < num_input_headers; i++)
            {
              names[i] = header_include_names[i];
              sources[i] = input_headers[i]->source;
            }
          int e = metal_compile_object (program->source,
                                        program->compiler_options, &h, &bc,
                                        &bc_size, &log);
          append_log (program, device_i, log);
          free (log);
          if (e)
            {
              free (bc);
              return CL_COMPILE_PROGRAM_FAILURE;
            }
          program->binaries[device_i] = with_header (
              bc, bc_size, CL_PROGRAM_BINARY_TYPE_COMPILED_OBJECT,
              &program->binary_sizes[device_i]);
          free (bc);
          return program->binaries[device_i] ? CL_SUCCESS
                                             : CL_OUT_OF_HOST_MEMORY;
        }
      if (!(mp = calloc (1, sizeof *mp)))
        return CL_OUT_OF_HOST_MEMORY;

      if (metal_compile (program->source, program->compiler_options, mp))
        {
          append_log (program, device_i, mp->log);
          free_metal_program (mp);
          return CL_BUILD_PROGRAM_FAILURE;
        }
      return finish_program (program, device_i, mp);
    }
}

static int
is_spirv (const void *binary, size_t length)
{
  uint32_t magic;

  if (length < 20 || length % 4)
    return 0;
  memcpy (&magic, binary, 4);
  return magic == 0x07230203;
}

/* bitcode to an executable, or to a library when library is set */
static int
link_bitcode (cl_program program, cl_uint device_i, unsigned n,
              const void *const *bcs, const size_t *sizes, int library,
              const char *options)
{
  void *out = NULL;
  size_t out_size = 0;
  char *log = NULL;
  metal_program_t *mp;
  int e = metal_link (n, bcs, sizes, options, library, &out, &out_size, &log);

  append_log (program, device_i, log);
  free (log);
  if (e)
    {
      free (out);
      return CL_LINK_PROGRAM_FAILURE;
    }
  free (program->binaries[device_i]);
  program->binaries[device_i] = NULL;
  program->binary_sizes[device_i] = 0;
  if (library)
    {
      program->binaries[device_i]
          = with_header (out, out_size, CL_PROGRAM_BINARY_TYPE_LIBRARY,
                         &program->binary_sizes[device_i]);
      free (out);
      return program->binaries[device_i] ? CL_SUCCESS : CL_OUT_OF_HOST_MEMORY;
    }
  if (!(mp = calloc (1, sizeof *mp)))
    {
      free (out);
      return CL_OUT_OF_HOST_MEMORY;
    }
  e = metal_compile_spirv (out, out_size / 4, mp);
  free (out);
  if (e)
    {
      append_log (program, device_i, mp->log);
      free_metal_program (mp);
      return CL_LINK_PROGRAM_FAILURE;
    }
  return finish_program (program, device_i, mp);
}

int
pocl_metal_link_program (cl_program program, cl_uint device_i,
                         cl_uint num_input_programs,
                         const cl_program *input_programs, int create_library)
{
  @autoreleasepool
    {
      const void *bcs[num_input_programs];
      size_t sizes[num_input_programs];

      for (cl_uint i = 0; i < num_input_programs; i++)
        {
          const char *b = (const char *)input_programs[i]->binaries[device_i];
          size_t size = input_programs[i]->binary_sizes[device_i];

          if (!is_bitcode (b, size))
            {
              append_log (program, device_i,
                          "Metal: an input was not compiled with "
                          "clCompileProgram\n");
              return CL_INVALID_OPERATION;
            }
          bcs[i] = b + sizeof (bitcode_header_t);
          sizes[i] = size - sizeof (bitcode_header_t);
        }
      return link_bitcode (program, device_i, num_input_programs, bcs, sizes,
                           create_library, program->compiler_options);
    }
}

int
pocl_metal_build_binary (cl_program program, cl_uint device_i,
                         int link_program, int spir_build)
{
  @autoreleasepool
    {
      metal_program_t *mp;

      /* SPIR-V builds again, as its spec constants may have changed */
      if (program->data[device_i] && program->program_il)
        {
          pocl_metal_free_program (program->devices[device_i], program,
                                   device_i);
          POCL_MEM_FREE (program->binaries[device_i]);
          program->binary_sizes[device_i] = 0;
        }
      if (program->data[device_i])
        return CL_SUCCESS;
      /* SPIR-V from clCreateProgramWithIL: the translator makes LLVM IR,
         which clspv takes like its own */
      if (program->program_il && program->program_il_size)
        {
          if (pocl_regen_spirv_binary (program, device_i))
            return CL_BUILD_PROGRAM_FAILURE;
          const void *bc = program->binaries[device_i];
          size_t size = program->binary_sizes[device_i];

          /* SPIR-V programs follow OpenCL C 2.0 and later rules */
          if (link_program)
            {
              const char *o = program->compiler_options;
              char opts[strlen (o ? o : "") + 16];

              snprintf (opts, sizeof opts, "-cl-std=CL3.0 %s", o ? o : "");
              return link_bitcode (program, device_i, 1, &bc, &size, 0,
                                   strstr (opts + 14, "-cl-std=") ? o : opts);
            }
          void *obj = with_header (bc, size,
                                   CL_PROGRAM_BINARY_TYPE_COMPILED_OBJECT,
                                   &program->binary_sizes[device_i]);
          free (program->binaries[device_i]);
          program->binaries[device_i] = obj;
          return obj ? CL_SUCCESS : CL_OUT_OF_HOST_MEMORY;
        }
      if (pocl_is_apple_bitcode (program->binaries[device_i],
                                 program->binary_sizes[device_i]))
        {
          char *bc = NULL, *log = NULL;
          size_t size = 0;
          int e = pocl_llvm_apple_to_clspv (program->binaries[device_i],
                                            program->binary_sizes[device_i],
                                            &bc, &size, &log);
          append_log (program, device_i, log);
          free (log);
          if (!e)
            e = link_bitcode (program, device_i, 1,
                              (const void *const *)&bc, &size, 0,
                              program->compiler_options);
          else
            e = CL_BUILD_PROGRAM_FAILURE;
          free (bc);
          return e;
        }
      if (is_bitcode (program->binaries[device_i],
                      program->binary_sizes[device_i]))
        {
          const void *bc = (const char *)program->binaries[device_i]
                           + sizeof (bitcode_header_t);
          size_t size
              = program->binary_sizes[device_i] - sizeof (bitcode_header_t);

          return link_program
                     ? link_bitcode (program, device_i, 1, &bc, &size, 0,
                                     program->compiler_options)
                     : CL_SUCCESS;
        }
      if (!is_spirv (program->binaries[device_i],
                     program->binary_sizes[device_i]))
        {
          append_log (program, device_i,
                      "Metal: the binary is not clspv's SPIR-V\n");
          return CL_BUILD_PROGRAM_FAILURE;
        }
      if (!(mp = calloc (1, sizeof *mp)))
        return CL_OUT_OF_HOST_MEMORY;
      if (metal_compile_spirv ((const uint32_t *)program->binaries[device_i],
                               program->binary_sizes[device_i] / 4, mp))
        {
          append_log (program, device_i, mp->log);
          free_metal_program (mp);
          return CL_BUILD_PROGRAM_FAILURE;
        }
      return finish_program (program, device_i, mp);
    }
}

/* a SIMD group is 32 threads, the last one of a work-group fewer */
static cl_int
metal_get_subgroup_info (cl_device_id dev, cl_kernel kernel,
                         unsigned program_device_i,
                         cl_kernel_sub_group_info param_name,
                         size_t input_value_size, const void *input_value,
                         size_t param_value_size, void *param_value,
                         size_t *param_value_size_ret)
{
  size_t local = 1;

  for (size_t i = 0; i < 3 && i < input_value_size / sizeof (size_t); i++)
    local *= ((const size_t *)input_value)[i];
  switch (param_name)
    {
    case CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE:
      POCL_RETURN_GETINFO (size_t, MIN (local, (size_t)METAL_SIMD_WIDTH));
    case CL_KERNEL_SUB_GROUP_COUNT_FOR_NDRANGE:
      POCL_RETURN_GETINFO (size_t,
                           (local + METAL_SIMD_WIDTH - 1) / METAL_SIMD_WIDTH);
    case CL_KERNEL_LOCAL_SIZE_FOR_SUB_GROUP_COUNT:
      {
        size_t n = input_value ? *(const size_t *)input_value : 0;
        size_t nd[3] = { n * METAL_SIMD_WIDTH, 1, 1 };

        if (!n || nd[0] > dev->max_work_group_size)
          nd[0] = nd[1] = nd[2] = 0;
        POCL_RETURN_GETINFO_ARRAY (size_t, param_value_size / sizeof (size_t),
                                   nd);
      }
    default:
      return CL_INVALID_VALUE;
    }
}

int
pocl_metal_supports_binary (cl_device_id device, size_t length,
                            const char *binary)
{
  return is_spirv (binary, length) || is_bitcode (binary, length)
         || pocl_is_apple_bitcode (binary, length);
}

/* MooGL draws on this same GPU, so any GL context is this device's */
static cl_int
metal_gl_context_assoc (cl_device_id device, cl_gl_context_info type,
                        const cl_context_properties *props)
{
  for (; props && props[0]; props += 2)
    if (props[0] == CL_GL_CONTEXT_KHR || props[0] == CL_CGL_SHAREGROUP_KHR
        || props[0] == 0x10000000) /* CL_CONTEXT_PROPERTY_USE_CGL_SHAREGROUP_APPLE */
      return CL_SUCCESS;
  return CL_INVALID_OPERATION;
}

static cl_program_binary_type
metal_binary_type (cl_device_id device, size_t length, const char *binary)
{
  return is_bitcode (binary, length) ? bitcode_type (binary)
                                     : CL_PROGRAM_BINARY_TYPE_EXECUTABLE;
}

/* apps get the SPIR-V itself rather than PoCL's container, which would not
   hold it */
int
pocl_metal_build_poclbinary (cl_program program, cl_uint device_i)
{
  if (program->pocl_binaries[device_i] || !program->binaries[device_i])
    return CL_SUCCESS;
  program->pocl_binaries[device_i] = malloc (program->binary_sizes[device_i]);
  if (!program->pocl_binaries[device_i])
    return CL_OUT_OF_HOST_MEMORY;
  memcpy (program->pocl_binaries[device_i], program->binaries[device_i],
          program->binary_sizes[device_i]);
  program->pocl_binary_sizes[device_i] = program->binary_sizes[device_i];
  return CL_SUCCESS;
}

int
pocl_metal_free_program (cl_device_id device, cl_program program,
                         unsigned program_device_i)
{
  metal_program_t *mp = program->data[program_device_i];

  if (mp)
    {
      free_metal_program (mp);
      program->data[program_device_i] = NULL;
    }
  return 0;
}

int
pocl_metal_count_kernels (cl_device_id device, cl_program program,
                          unsigned program_device_i, size_t *count)
{
  metal_program_t *mp = program->data[program_device_i];

  if (!mp)
    return 0;
  *count = mp->nkernels;
  return 1;
}

int
pocl_metal_setup_metadata (cl_device_id device, cl_program program,
                           unsigned program_device_i)
{
  metal_program_t *mp = program->data[program_device_i];

  for (uint32_t i = 0; i < mp->nkernels; i++)
    {
      const metal_kernel_t *k = &mp->kernels[i];
      pocl_kernel_metadata_t *km = &program->kernel_meta[i];

      km->name = strdup (k->name);
      km->num_args = k->nargs;
      km->attributes = strdup (k->attributes);
      km->num_locals = 0;
      if (km->devices)
        {
          km->devices[program_device_i].local_mem_size = mp->static_local_size;
          /* a kernel that needs many registers runs fewer threads in a group */
          id<MTLLibrary> lib = (__bridge id<MTLLibrary>)k->library;
          id<MTLFunction> fn = [lib newFunctionWithName:@(k->entry)
                                         constantValues:[MTLFunctionConstantValues new]
                                                  error:nil];
          id<MTLComputePipelineState> ps
              = fn ? [lib.device newComputePipelineStateWithFunction:fn
                                                              error:nil]
                   : nil;
          if (ps)
            km->devices[program_device_i].max_workgroup_size
                = ps.maxTotalThreadsPerThreadgroup;
        }
      km->has_arg_metadata = POCL_HAS_KERNEL_ARG_ADDRESS_QUALIFIER
                             | POCL_HAS_KERNEL_ARG_ACCESS_QUALIFIER
                             | POCL_HAS_KERNEL_ARG_TYPE_NAME
                             | POCL_HAS_KERNEL_ARG_TYPE_QUALIFIER
                             | POCL_HAS_KERNEL_ARG_NAME;
      for (int d = 0; d < 3; d++)
        km->reqd_wg_size[d] = k->reqd[d];
      km->arg_info = calloc (k->nargs ? k->nargs : 1, sizeof *km->arg_info);
      if (!km->arg_info)
        return 0;

      for (uint32_t a = 0; a < k->nargs; a++)
        {
          const metal_arg_t *arg = &k->args[a];
          struct pocl_argument_info *ai = &km->arg_info[a];

          ai->name = strdup (arg->name ? arg->name : "");
          ai->type_name = strdup (arg->type_name ? arg->type_name : "");
          ai->access_qualifier
              = arg->access ? arg->access : CL_KERNEL_ARG_ACCESS_NONE;
          ai->type_qualifier = arg->type_qualifier;

          switch (arg->kind)
            {
            case METAL_ARG_BUFFER:
              ai->type = POCL_ARG_TYPE_POINTER;
              ai->address_qualifier = arg->address ? arg->address
                                                   : CL_KERNEL_ARG_ADDRESS_GLOBAL;
              ai->type_size = sizeof (cl_mem);
              break;
            case METAL_ARG_LOCAL:
              ai->type = POCL_ARG_TYPE_POINTER;
              ai->address_qualifier = CL_KERNEL_ARG_ADDRESS_LOCAL;
              ai->type_size = sizeof (cl_mem);
              break;
            case METAL_ARG_POINTER:
              ai->type = POCL_ARG_TYPE_POINTER;
              ai->address_qualifier = arg->address ? arg->address
                                                   : CL_KERNEL_ARG_ADDRESS_GLOBAL;
              ai->type_size = sizeof (cl_mem);
              break;
            case METAL_ARG_IMAGE:
            case METAL_ARG_STORAGE_IMAGE:
              ai->type = POCL_ARG_TYPE_IMAGE;
              ai->address_qualifier = CL_KERNEL_ARG_ADDRESS_GLOBAL;
              ai->type_size = sizeof (cl_mem);
              break;
            case METAL_ARG_SAMPLER:
              ai->type = POCL_ARG_TYPE_SAMPLER;
              ai->address_qualifier = CL_KERNEL_ARG_ADDRESS_PRIVATE;
              ai->type_size = sizeof (cl_sampler);
              break;
            default:
              /* an image or sampler the kernel never reads still takes one */
              if (arg->type_name && !strncmp (arg->type_name, "image", 5))
                {
                  ai->type = POCL_ARG_TYPE_IMAGE;
                  ai->address_qualifier = CL_KERNEL_ARG_ADDRESS_GLOBAL;
                  ai->type_size = sizeof (cl_mem);
                  break;
                }
              if (arg->type_name && !strcmp (arg->type_name, "sampler_t"))
                {
                  ai->type = POCL_ARG_TYPE_SAMPLER;
                  ai->address_qualifier = CL_KERNEL_ARG_ADDRESS_PRIVATE;
                  ai->type_size = sizeof (cl_sampler);
                  break;
                }
              /* plain data, or an argument the kernel never reads */
              ai->type = POCL_ARG_TYPE_NONE;
              ai->address_qualifier = CL_KERNEL_ARG_ADDRESS_PRIVATE;
              ai->type_size = arg->size;
              {
                /* clspv gives a 3-vector its packed size; the host passes it
                   the size of a 4-vector */
                size_t n = arg->type_name ? strlen (arg->type_name) : 0;
                if (n > 1 && arg->type_name[n - 1] == '3'
                    && arg->type_name[n - 2] != '3' && arg->size % 3 == 0)
                  ai->type_size = arg->size / 3 * 4;
              }
              break;
            }
        }
    }
  return 1;
}

/* running kernels */

/* work-group size, global offset, work dimension and __local sizes are
   function constants, so each set of them has its own pipeline */
static id<MTLComputePipelineState>
pipeline_for (metal_program_t *mp, const metal_kernel_t *k,
              const struct pocl_argument *args, const size_t local[3],
              const size_t offset[3], uint32_t dim)
{
  NSMutableDictionary *cache = (__bridge NSMutableDictionary *)k->pipelines;
  NSMutableString *key = [NSMutableString
      stringWithFormat:@"%zu,%zu,%zu/%zu,%zu,%zu/%u", local[0],
                       local[1], local[2], offset[0], offset[1], offset[2],
                       dim];
  MTLFunctionConstantValues *fcv = [MTLFunctionConstantValues new];
  NSError *err = nil;

  for (int d = 0; d < 3; d++)
    {
      uint32_t l = (uint32_t)local[d], o = (uint32_t)offset[d];

      if (mp->wg_spec[d] != UINT32_MAX)
        [fcv setConstantValue:&l type:MTLDataTypeUInt atIndex:mp->wg_spec[d]];
      if (mp->off_spec[d] != UINT32_MAX)
        [fcv setConstantValue:&o type:MTLDataTypeUInt atIndex:mp->off_spec[d]];
    }
  if (mp->dim_spec != UINT32_MAX)
    [fcv setConstantValue:&dim type:MTLDataTypeUInt atIndex:mp->dim_spec];
  uint32_t simd = METAL_SIMD_WIDTH;
  if (mp->sg_spec != UINT32_MAX)
    [fcv setConstantValue:&simd type:MTLDataTypeUInt atIndex:mp->sg_spec];

  /* a __local argument is a threadgroup array, and MSL can't size an array
     with a function constant: SPIRV-Cross sizes it with a macro instead */
  NSMutableDictionary *macros = nil;
  for (uint32_t a = 0; a < k->nargs; a++)
    if (k->args[a].kind == METAL_ARG_LOCAL)
      {
        uint32_t n = k->args[a].elem
                         ? (uint32_t)(args[a].size / k->args[a].elem)
                         : 0;
        if (!macros)
          macros = [NSMutableDictionary new];
        macros[[NSString stringWithFormat:@"SPIRV_CROSS_CONSTANT_ID_%u",
                                          k->args[a].spec_id]] =
            [NSString stringWithFormat:@"%uu", n ? n : 1];
        [key appendFormat:@"/%u", n];
      }

  id<MTLComputePipelineState> ps = cache[key];
  if (ps)
    return ps;

  id<MTLLibrary> lib = (__bridge id<MTLLibrary>)k->library;
  if (macros)
    {
      MTLCompileOptions *opts = compile_options ();
      opts.preprocessorMacros = macros;
      lib = [lib.device newLibraryWithSource:@(k->msl)
                                     options:opts
                                       error:&err];
      if (lib == nil)
        {
          POCL_MSG_ERR ("Metal: %s with __local sizes failed: %s\n", k->name,
                        err.localizedDescription.UTF8String);
          return nil;
        }
    }
  id<MTLFunction> fn = [lib newFunctionWithName:@(k->entry)
                                 constantValues:fcv
                                          error:&err];
  if (fn == nil)
    {
      POCL_MSG_ERR ("Metal: no function %s: %s\n", k->entry,
                    err.localizedDescription.UTF8String);
      return nil;
    }
  ps = [lib.device newComputePipelineStateWithFunction:fn error:&err];
  if (ps == nil)
    POCL_MSG_ERR ("Metal: pipeline for %s failed: %s\n", k->name,
                  err.localizedDescription.UTF8String);
  else
    cache[key] = ps;
  return ps;
}

/* Metal can only wrap whole pages without copying, so wrap the pages around
   the buffer and point the kernel at the right offset in them */
static id<MTLBuffer>
wrap (id<MTLDevice> dev, char *ptr, size_t size, NSUInteger *offset)
{
  uintptr_t page = (uintptr_t)getpagesize ();
  uintptr_t start = (uintptr_t)ptr & ~(page - 1);
  uintptr_t end = ((uintptr_t)ptr + (size ? size : 1) + page - 1) & ~(page - 1);

  *offset = (uintptr_t)ptr - start;
  return [dev newBufferWithBytesNoCopy:(void *)start
                                length:end - start
                               options:MTLResourceStorageModeShared
                           deallocator:nil];
}

static MTLTextureType
texture_type (cl_mem_object_type t)
{
  switch (t)
    {
    case CL_MEM_OBJECT_IMAGE1D:
      return MTLTextureType1D;
    case CL_MEM_OBJECT_IMAGE1D_ARRAY:
      return MTLTextureType1DArray;
    case CL_MEM_OBJECT_IMAGE2D_ARRAY:
      return MTLTextureType2DArray;
    case CL_MEM_OBJECT_IMAGE3D:
      return MTLTextureType3D;
    case CL_MEM_OBJECT_IMAGE1D_BUFFER:
      return MTLTextureTypeTextureBuffer;
    default:
      return MTLTextureType2D;
    }
}

/* one image argument of a launch: where its pixels live in host memory, and
   the texture the kernel sees */
typedef struct
{
  cl_mem mem;
  /* kept alive by the launch's keep array */
  __unsafe_unretained id<MTLBuffer> host; /* over the image's host memory */
  NSUInteger host_offset;
  __unsafe_unretained id<MTLBuffer> linear; /* image1d_buffer only */
  __unsafe_unretained id<MTLTexture> tex;
} metal_image_t;

static int
image_slices (cl_mem m)
{
  return (m->type == CL_MEM_OBJECT_IMAGE1D_ARRAY
          || m->type == CL_MEM_OBJECT_IMAGE2D_ARRAY)
             ? (int)m->image_array_size
             : 1;
}

static MTLSize
image_size (cl_mem m)
{
  int one_row = m->type == CL_MEM_OBJECT_IMAGE1D
                || m->type == CL_MEM_OBJECT_IMAGE1D_ARRAY
                || m->type == CL_MEM_OBJECT_IMAGE1D_BUFFER;

  return MTLSizeMake (m->image_width, one_row ? 1 : m->image_height,
                      m->type == CL_MEM_OBJECT_IMAGE3D ? m->image_depth : 1);
}

/* makes the texture and copies the image into it */
static int
image_in (id<MTLDevice> mdev, id<MTLBlitCommandEncoder> blit,
          NSMutableArray *keep, cl_device_id dev, cl_mem image, BOOL writes,
          metal_image_t *im)
{
  id<MTLBuffer> host, linear;
  id<MTLTexture> tex;
  cl_mem m = image;
  MTLPixelFormat fmt = pixel_format (image->image_channel_order,
                                     image->image_channel_data_type);
  size_t px = image->image_elem_size * image->image_channels;
  MTLSize size = image_size (image);
  MTLTextureDescriptor *td = [MTLTextureDescriptor new];

  if (fmt == MTLPixelFormatInvalid)
    return -1;
  IMAGE1D_TO_BUFFER (m);
  im->mem = image;
  host = wrap (mdev, m->device_ptrs[dev->global_mem_id].mem_ptr, m->size,
               &im->host_offset);
  if (!host)
    return -1;
  [keep addObject:host];
  im->host = host;

  td.textureType = texture_type (image->type);
  td.pixelFormat = fmt;
  td.width = size.width;
  td.height = size.height;
  td.depth = size.depth;
  td.arrayLength = image_slices (image);
  td.usage = MTLTextureUsageShaderRead
             | (writes ? MTLTextureUsageShaderWrite : 0);

  if (image->type == CL_MEM_OBJECT_IMAGE1D_BUFFER)
    {
      NSUInteger align = [mdev minimumLinearTextureAlignmentForPixelFormat:fmt];
      NSUInteger row = (size.width * px + align - 1) / align * align;

      linear = [mdev newBufferWithLength:row
                                 options:MTLResourceStorageModePrivate];
      if (!linear)
        return -1;
      [keep addObject:linear];
      im->linear = linear;
      td.storageMode = MTLStorageModePrivate;
      [blit copyFromBuffer:im->host
              sourceOffset:im->host_offset
                  toBuffer:im->linear
         destinationOffset:0
                      size:size.width * px];
      tex = [linear newTextureWithDescriptor:td offset:0 bytesPerRow:row];
    }
  else
    {
      td.storageMode = MTLStorageModePrivate;
      tex = [mdev newTextureWithDescriptor:td];
    }
  if (!tex)
    return -1;
  [keep addObject:tex];
  im->tex = tex;
  if (im->linear)
    return 0;

  for (int s = 0; s < image_slices (image); s++)
    [blit copyFromBuffer:im->host
               sourceOffset:im->host_offset + s * image->image_slice_pitch
          sourceBytesPerRow:image->image_row_pitch
        sourceBytesPerImage:image->type == CL_MEM_OBJECT_IMAGE3D
                                ? image->image_slice_pitch
                                : 0
                 sourceSize:size
                  toTexture:im->tex
           destinationSlice:s
           destinationLevel:0
          destinationOrigin:MTLOriginMake (0, 0, 0)];
  return 0;
}

static void
image_out (id<MTLBlitCommandEncoder> blit, metal_image_t *im)
{
  cl_mem image = im->mem;
  size_t px = image->image_elem_size * image->image_channels;
  MTLSize size = image_size (image);

  if (im->linear)
    {
      [blit copyFromBuffer:im->linear
              sourceOffset:0
                  toBuffer:im->host
         destinationOffset:im->host_offset
                      size:size.width * px];
      return;
    }
  for (int s = 0; s < image_slices (image); s++)
    [blit copyFromTexture:im->tex
                     sourceSlice:s
                     sourceLevel:0
                    sourceOrigin:MTLOriginMake (0, 0, 0)
                      sourceSize:size
                        toBuffer:im->host
               destinationOffset:im->host_offset + s * image->image_slice_pitch
          destinationBytesPerRow:image->image_row_pitch
        destinationBytesPerImage:image->type == CL_MEM_OBJECT_IMAGE3D
                                     ? image->image_slice_pitch
                                     : 0];
}

/* the CLK_* bits clspv reads a sampler's settings from */
static uint32_t
sampler_bits (cl_sampler s)
{
  uint32_t b = s->normalized_coords ? 0x01 : 0;

  b |= s->filter_mode == CL_FILTER_LINEAR ? 0x20 : 0x10;
  switch (s->addressing_mode)
    {
    case CL_ADDRESS_CLAMP_TO_EDGE:
      return b | 0x02;
    case CL_ADDRESS_CLAMP:
      return b | 0x04;
    case CL_ADDRESS_REPEAT:
      return b | 0x06;
    case CL_ADDRESS_MIRRORED_REPEAT:
      return b | 0x08;
    default:
      return b;
    }
}

/* normalized: clspv scales the coordinates itself when it reads a sampler's
   bits, so the Metal sampler must take them normalized */
static id<MTLSamplerState>
sampler_state (id<MTLDevice> mdev, cl_sampler s, BOOL normalized)
{
  MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
  MTLSamplerAddressMode mode;

  normalized = normalized || s->normalized_coords;
  switch (s->addressing_mode)
    {
    case CL_ADDRESS_CLAMP:
      mode = MTLSamplerAddressModeClampToZero;
      break;
    case CL_ADDRESS_REPEAT:
      mode = normalized ? MTLSamplerAddressModeRepeat
                        : MTLSamplerAddressModeClampToEdge;
      break;
    case CL_ADDRESS_MIRRORED_REPEAT:
      mode = normalized ? MTLSamplerAddressModeMirrorRepeat
                        : MTLSamplerAddressModeClampToEdge;
      break;
    default:
      mode = MTLSamplerAddressModeClampToEdge;
      break;
    }
  sd.normalizedCoordinates = normalized;
  sd.sAddressMode = sd.tAddressMode = sd.rAddressMode = mode;
  sd.minFilter = sd.magFilter = s->filter_mode == CL_FILTER_LINEAR
                                    ? MTLSamplerMinMagFilterLinear
                                    : MTLSamplerMinMagFilterNearest;
  sd.mipFilter = MTLSamplerMipFilterNotMipmapped;
  return [mdev newSamplerStateWithDescriptor:sd];
}

void
pocl_metal_run (void *data, _cl_command_node *cmd)
{
  @autoreleasepool
    {
      cl_device_id dev = cmd->device;
      metal_device_data_t *d = dev->data;
      cl_kernel kernel = cmd->command.run.kernel;
      metal_program_t *mp = kernel->program->data[cmd->program_device_i];
      struct pocl_context *pc = &cmd->command.run.pc;
      struct pocl_argument *args = cmd->command.run.arguments;
      const metal_kernel_t *k = mp ? metal_find_kernel (mp, kernel->name) : NULL;
      size_t groups[3], local[3], offset[3];

      if (!k)
        {
          POCL_MSG_ERR ("Metal: no kernel %s\n", kernel->name);
          pc->execution_failed = 1;
          return;
        }
      for (int i = 0; i < 3; i++)
        {
          groups[i] = pc->num_groups[i];
          local[i] = pc->local_size[i] ? pc->local_size[i] : 1;
          offset[i] = pc->global_offset[i];
        }
      if (groups[0] == 0 || groups[1] == 0 || groups[2] == 0)
        return;

      id<MTLDevice> mdev = (__bridge id<MTLDevice>)d->device;
      size_t global[3];
      for (int i = 0; i < 3; i++)
        global[i] = cmd->command.run.global_size[i]
                        ? cmd->command.run.global_size[i]
                        : groups[i] * local[i];

      id<MTLCommandBuffer> cb =
          [(__bridge id<MTLCommandQueue>)d->queue commandBuffer];
      unsigned char push[4096];
      /* the arguments' buffer: plain data and pointers' addresses */
      unsigned char block[4096];
      uint32_t block_index = UINT32_MAX, block_size = 0;
      metal_image_t images[k->nargs ? k->nargs : 1];
      NSMutableArray *keep = [NSMutableArray new];
      NSMutableDictionary *wrapped = [NSMutableDictionary new];
      int nimages = 0;

      memset (push, 0, sizeof push);
      memset (block, 0, sizeof block);
      memset (images, 0, sizeof images);

      /* images go into textures before the kernel runs */
      for (uint32_t a = 0; a < k->nargs; a++)
        {
          const metal_arg_t *arg = &k->args[a];
          cl_mem m;
          id<MTLBlitCommandEncoder> blit = nil;

          if ((arg->kind != METAL_ARG_IMAGE
               && arg->kind != METAL_ARG_STORAGE_IMAGE)
              || arg->index == UINT32_MAX)
            continue;
          if (!args[a].value || !(m = *(cl_mem *)args[a].value))
            continue;
          if (!blit)
            blit = [cb blitCommandEncoder];
          if (image_in (mdev, blit, keep, dev, m,
                        arg->kind == METAL_ARG_STORAGE_IMAGE,
                        &images[a]))
            {
              POCL_MSG_ERR ("Metal: %s: no texture for image argument %u\n",
                            k->name, a);
              [blit endEncoding];
              pc->execution_failed = 1;
              return;
            }
          nimages++;
          [blit endEncoding];
        }

      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

      for (uint32_t a = 0; a < k->nargs; a++)
        {
          const metal_arg_t *arg = &k->args[a];
          const struct pocl_argument *al = &args[a];

          /* the kernel's code never touches it */
          if (arg->index == UINT32_MAX && arg->kind != METAL_ARG_POD_PUSH
              && arg->kind != METAL_ARG_LOCAL && arg->kind != METAL_ARG_POINTER)
            continue;

          switch (arg->kind)
            {
            case METAL_ARG_POINTER:
              {
                uint64_t addr = 0; /* a NULL buffer stays NULL */
                char *ptr = NULL;
                size_t size = 0;

                if (al->value && al->is_raw_ptr)
                  {
                    /* an SVM pointer: the kernel moves it to the arena's
                       device address itself */
                    addr = (uint64_t)*(char **)al->value;
                  }
                else if (al->value && *(cl_mem *)al->value)
                  {
                    cl_mem m = *(cl_mem *)al->value;
                    ptr = (char *)m->device_ptrs[dev->global_mem_id].mem_ptr
                          + al->offset;
                    size = m->size - al->offset;
                    /* a buffer over SVM memory is an SVM pointer too, so
                       pointers the kernel stores mean the same on the host */
                    if (d->svm_arena && ptr >= d->svm_host
                        && ptr < d->svm_host + d->svm_size
                        && mp->svm_pc_offset != UINT32_MAX)
                      {
                        addr = (uint64_t)ptr;
                        ptr = NULL;
                      }
                    /* one wrap per buffer, so a buffer passed twice, or with
                       its sub-buffers, has one address */
                    cl_mem root = m;
                    while (root->parent)
                      root = root->parent;
                    char *base
                        = root->device_ptrs[dev->global_mem_id].mem_ptr;
                    if (ptr && base && ptr >= base && ptr <= base + root->size)
                      {
                        NSValue *key = [NSValue valueWithPointer:base];
                        NSArray *w = wrapped[key];
                        if (!w)
                          {
                            NSUInteger off = 0;
                            id<MTLBuffer> b = wrap (mdev, base, root->size, &off);
                            if (b)
                              {
                                w = @[ b, @(off) ];
                                wrapped[key] = w;
                                [keep addObject:b];
                                [enc useResource:b
                                           usage:MTLResourceUsageRead
                                                 | MTLResourceUsageWrite];
                              }
                          }
                        if (w)
                          {
                            addr = ((id<MTLBuffer>)w[0]).gpuAddress
                                   + [w[1] unsignedLongLongValue]
                                   + (uint64_t)(ptr - base);
                            ptr = NULL;
                          }
                      }
                  }
                if (ptr)
                  {
                    NSUInteger off = 0;
                    id<MTLBuffer> b = wrap (mdev, ptr, size, &off);

                    if (b)
                      {
                        [keep addObject:b];
                        [enc useResource:b
                                   usage:MTLResourceUsageRead
                                         | MTLResourceUsageWrite];
                        addr = b.gpuAddress + off;
                      }
                  }
                if (arg->in_buffer && arg->offset < sizeof block - 8)
                  {
                    memcpy (block + arg->offset, &addr, 8);
                    block_index = arg->index;
                    block_size = MAX (block_size, arg->offset + 8);
                  }
                else if (!arg->in_buffer && arg->offset < sizeof push - 8)
                  memcpy (push + arg->offset, &addr, 8);
                break;
              }
            case METAL_ARG_BUFFER:
              {
                NSUInteger off = 0;
                id<MTLBuffer> b = nil;

                if (al->value)
                  {
                    char *ptr;
                    size_t size;

                    if (al->is_raw_ptr)
                      {
                        ptr = *(char **)al->value;
                        size = 1;
                      }
                    else
                      {
                        cl_mem m = *(cl_mem *)al->value;
                        ptr = (char *)m->device_ptrs[dev->global_mem_id].mem_ptr
                              + al->offset;
                        size = m->size - al->offset;
                      }
                    b = wrap (mdev, ptr, size, &off);
                  }
                [enc setBuffer:b offset:off atIndex:arg->index];
                break;
              }
            case METAL_ARG_POD_BUFFER:
              if (al->value && arg->offset + arg->size <= sizeof block)
                {
                  memcpy (block + arg->offset, al->value,
                          MIN ((size_t)arg->size, al->size));
                  block_index = arg->index;
                  block_size = MAX (block_size, arg->offset + arg->size);
                }
              break;
            case METAL_ARG_POD_PUSH:
              if (al->value && arg->offset + arg->size <= sizeof push)
                memcpy (push + arg->offset, al->value,
                        MIN ((size_t)arg->size, al->size));
              break;
            case METAL_ARG_IMAGE:
            case METAL_ARG_STORAGE_IMAGE:
              [enc setTexture:images[a].tex atIndex:arg->index];
              break;
            case METAL_ARG_SAMPLER:
              if (al->value && *(cl_sampler *)al->value)
                [enc setSamplerState:sampler_state (
                                         mdev, *(cl_sampler *)al->value,
                                         arg->sampler_offset != UINT32_MAX)
                             atIndex:arg->index];
              break;
            }

          /* metadata clspv reads at run time */
          if (al->value && arg->order_offset < sizeof push - 4
              && *(cl_mem *)al->value)
            {
              uint32_t v = (*(cl_mem *)al->value)->image_channel_order;
              memcpy (push + arg->order_offset, &v, 4);
            }
          if (al->value && arg->type_offset < sizeof push - 4
              && *(cl_mem *)al->value)
            {
              uint32_t v = (*(cl_mem *)al->value)->image_channel_data_type;
              memcpy (push + arg->type_offset, &v, 4);
            }
          if (al->value && arg->sampler_offset < sizeof push - 4
              && *(cl_sampler *)al->value)
            {
              uint32_t v = sampler_bits (*(cl_sampler *)al->value);
              memcpy (push + arg->sampler_offset, &v, 4);
            }
        }

      for (uint32_t c = 0; c < mp->nconsts; c++)
        {
          const metal_const_t *mc = &mp->consts[c];

          if (mc->pc_offset == UINT32_MAX)
            {
              [enc setBytes:mc->data length:mc->size atIndex:mc->index];
              continue;
            }
          id<MTLBuffer> b = [mdev newBufferWithBytes:mc->data
                                              length:mc->size ? mc->size : 1
                                             options:MTLResourceStorageModeShared];
          uint64_t addr = b.gpuAddress;
          [keep addObject:b];
          [enc useResource:b usage:MTLResourceUsageRead];
          if (mc->pc_offset < sizeof push - 8)
            memcpy (push + mc->pc_offset, &addr, 8);
        }

      if (mp->svm_pc_offset != UINT32_MAX && mp->svm_pc_offset + 24 <= sizeof push)
        {
          uint64_t arena[3] = { (uint64_t)d->svm_host, d->svm_dev,
                                d->svm_size };
          memcpy (push + mp->svm_pc_offset, arena, sizeof arena);
          if (d->svm_arena)
            [enc useResource:(__bridge id<MTLBuffer>)d->svm_arena
                       usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        }

      if (mp->vars_pc_offset != UINT32_MAX)
        {
          if (!mp->vars_buffer)
            {
              id<MTLBuffer> b = [mdev
                  newBufferWithLength:mp->vars_size ? mp->vars_size : 1
                              options:MTLResourceStorageModeShared];
              memcpy (b.contents, mp->vars_data, mp->vars_size);
              /* a pointer to another variable is that one's address */
              for (uint32_t r = 0; r < mp->nvars_relocs; r++)
                {
                  uint64_t addr = b.gpuAddress + mp->vars_relocs[2 * r];
                  if (mp->vars_relocs[2 * r + 1] + 8 <= mp->vars_size)
                    memcpy ((char *)b.contents + mp->vars_relocs[2 * r + 1],
                            &addr, 8);
                }
              mp->vars_buffer = (__bridge_retained void *)b;
            }
          id<MTLBuffer> vars = (__bridge id<MTLBuffer>)mp->vars_buffer;
          uint64_t addr = vars.gpuAddress;
          [enc useResource:vars
                     usage:MTLResourceUsageRead | MTLResourceUsageWrite];
          if (mp->vars_pc_offset < sizeof push - 8)
            memcpy (push + mp->vars_pc_offset, &addr, 8);
        }

      id<MTLBuffer> printf_buf = nil;
      if (mp->printf_size)
        {
          printf_buf = [mdev newBufferWithLength:mp->printf_size
                                         options:MTLResourceStorageModeShared];
          memset (printf_buf.contents, 0, 4);
          if (mp->printf_pc_offset == UINT32_MAX)
            [enc setBuffer:printf_buf offset:0 atIndex:mp->printf_index];
          else
            {
              uint64_t addr = printf_buf.gpuAddress;
              [enc useResource:printf_buf
                         usage:MTLResourceUsageRead | MTLResourceUsageWrite];
              if (mp->printf_pc_offset < sizeof push - 8)
                memcpy (push + mp->printf_pc_offset, &addr, 8);
            }
        }

      if (block_index != UINT32_MAX)
        [enc setBytes:block length:(block_size + 15) & ~15u atIndex:block_index];

      /* a range that isn't a multiple of the local size runs as up to 8
         uniform regions: the whole groups, and the smaller last group in
         each dimension, which clspv finds through the region offsets */
      for (int r = 0; r < 8; r++)
        {
          size_t rlocal[3], rgroups[3], start[3];
          int skip = 0;

          for (int i = 0; i < 3; i++)
            {
              size_t whole = global[i] / local[i], rest = global[i] % local[i];

              if ((r >> i) & 1)
                {
                  rlocal[i] = rest;
                  rgroups[i] = 1;
                  start[i] = whole * local[i];
                }
              else
                {
                  rlocal[i] = local[i];
                  rgroups[i] = whole;
                  start[i] = 0;
                }
              if (!rlocal[i] || !rgroups[i])
                skip = 1;
            }
          if (skip)
            continue;

          id<MTLComputePipelineState> ps
              = pipeline_for (mp, k, args, rlocal, offset, pc->work_dim);
          if (ps == nil)
            {
              [enc endEncoding];
              pc->execution_failed = 1;
              return;
            }
          if (rlocal[0] * rlocal[1] * rlocal[2] > ps.maxTotalThreadsPerThreadgroup)
            {
              POCL_MSG_ERR ("Metal: %s runs at most %lu threads in a group\n",
                            k->name,
                            (unsigned long)ps.maxTotalThreadsPerThreadgroup);
              [enc endEncoding];
              pc->execution_failed = 1;
              return;
            }
          [enc setComputePipelineState:ps];

          uint32_t vals[METAL_PC_COUNT][3];
          for (int i = 0; i < 3; i++)
            {
              vals[METAL_PC_GLOBAL_OFFSET][i] = (uint32_t)offset[i];
              vals[METAL_PC_ENQUEUED_LOCAL_SIZE][i] = (uint32_t)local[i];
              vals[METAL_PC_GLOBAL_SIZE][i] = (uint32_t)global[i];
              vals[METAL_PC_REGION_OFFSET][i] = (uint32_t)(offset[i] + start[i]);
              vals[METAL_PC_NUM_WORKGROUPS][i] = (uint32_t)groups[i];
              vals[METAL_PC_REGION_GROUP_OFFSET][i]
                  = (uint32_t)(start[i] / local[i]);
            }
          for (int s = 0; s < METAL_PC_COUNT; s++)
            if (mp->pc_offset[s] != UINT32_MAX
                && mp->pc_offset[s] + 12 <= sizeof push)
              memcpy (push + mp->pc_offset[s], vals[s], 12);
          /* last, once every address is in */
          if (mp->pc_size)
            [enc setBytes:push
                   length:(mp->pc_size + 15) & ~15u
                  atIndex:METAL_PUSH_BUFFER_INDEX];

          [enc dispatchThreadgroups:MTLSizeMake (rgroups[0], rgroups[1],
                                                 rgroups[2])
              threadsPerThreadgroup:MTLSizeMake (rlocal[0], rlocal[1],
                                                 rlocal[2])];
        }
      [enc endEncoding];

      /* and back out of the textures the kernel may have written */
      if (nimages)
        {
          id<MTLBlitCommandEncoder> blit = nil;

          for (uint32_t a = 0; a < k->nargs; a++)
            if (k->args[a].kind == METAL_ARG_STORAGE_IMAGE && images[a].tex)
              {
                if (!blit)
                  blit = [cb blitCommandEncoder];
                image_out (blit, &images[a]);
              }
          [blit endEncoding];
        }
      [cb commit];
      [cb waitUntilCompleted];

      if (cb.status == MTLCommandBufferStatusError)
        {
          POCL_MSG_ERR ("Metal: kernel %s failed: %s\n", k->name,
                        cb.error.localizedDescription.UTF8String);
          pc->execution_failed = 1;
        }
      if (printf_buf)
        metal_print_buffer (mp, printf_buf.contents, mp->printf_size);
    }
}

/* command queue: as PoCL's Vulkan driver, a command goes to the driver
   thread once what it waits on is done, so enqueueing never waits on the GPU */

static void
push_command (cl_device_id dev, _cl_command_node *node)
{
  metal_device_data_t *d = dev->data;

  POCL_LOCK (d->work_lock);
  DL_APPEND (d->work_list, node);
  POCL_SIGNAL_COND (d->work_cond);
  POCL_UNLOCK (d->work_lock);
}

static void *
driver_thread (void *data)
{
  cl_device_id dev = data;
  metal_device_data_t *d = dev->data;

  POCL_LOCK (d->work_lock);
  while (1)
    {
      _cl_command_node *node = d->work_list;

      if (node)
        {
          DL_DELETE (d->work_list, node);
          POCL_UNLOCK (d->work_lock);
          pocl_exec_command (node);
          POCL_LOCK (d->work_lock);
          continue;
        }
      if (d->exit_requested)
        break;
      POCL_WAIT_COND (d->work_cond, d->work_lock);
    }
  POCL_UNLOCK (d->work_lock);
  return NULL;
}

void
pocl_metal_submit (_cl_command_node *node, cl_command_queue cq)
{
  cl_event event = node->sync.event.event;

  node->state = POCL_COMMAND_READY;
  if (event->failed_dependency)
    {
      POCL_UNLOCK_OBJ (event);
      pocl_update_event_failed (CL_FAILED, NULL, 0, event, NULL);
      return;
    }
  if (pocl_command_is_ready (event))
    {
      pocl_update_event_submitted (event);
      push_command (cq->device, node);
    }
  POCL_UNLOCK_OBJ (event);
}

void
pocl_metal_notify (cl_device_id device, cl_event event, cl_event finished)
{
  _cl_command_node *node = event->command;

  if (finished->status < CL_COMPLETE || event->failed_dependency)
    {
      pocl_unlock_events_inorder (event, finished);
      pocl_update_event_failed (CL_FAILED, NULL, 0, event, NULL);
      pocl_lock_events_inorder (finished, event);
      return;
    }
  if (node->state != POCL_COMMAND_READY)
    return;
  if (pocl_command_is_ready (event))
    {
      pocl_update_event_submitted (event);
      push_command (device, node);
    }
}

void
pocl_metal_flush (cl_device_id device, cl_command_queue cq)
{
}

int
pocl_metal_init_queue (cl_device_id dev, cl_command_queue queue)
{
  pocl_cond_t *cond = malloc (sizeof *cond);

  if (!cond)
    return CL_OUT_OF_HOST_MEMORY;
  POCL_INIT_COND (*cond);
  queue->data = cond;
  return CL_SUCCESS;
}

int
pocl_metal_free_queue (cl_device_id dev, cl_command_queue queue)
{
  pocl_cond_t *cond = queue->data;

  POCL_DESTROY_COND (*cond);
  POCL_MEM_FREE (queue->data);
  return CL_SUCCESS;
}

/* called with the queue locked */
void
pocl_metal_notify_cmdq_finished (cl_command_queue cq)
{
  POCL_BROADCAST_COND (*(pocl_cond_t *)cq->data);
}

void
pocl_metal_join (cl_device_id device, cl_command_queue cq)
{
  POCL_LOCK_OBJ (cq);
  while (cq->command_count != 0)
    POCL_WAIT_COND (*(pocl_cond_t *)cq->data, cq->pocl_lock);
  POCL_UNLOCK_OBJ (cq);
}

void
pocl_metal_update_event (cl_device_id device, cl_event event)
{
  if (event->data == NULL && event->status == CL_QUEUED)
    {
      metal_event_data_t *e_d = malloc (sizeof *e_d);

      assert (e_d);
      POCL_INIT_COND (e_d->cond);
      event->data = e_d;
    }
}

void
pocl_metal_notify_event_finished (cl_event event)
{
  metal_event_data_t *e_d = event->data;

  POCL_BROADCAST_COND (e_d->cond);
}

void
pocl_metal_wait_event (cl_device_id device, cl_event event)
{
  metal_event_data_t *e_d = event->data;

  POCL_LOCK_OBJ (event);
  while (event->status > CL_COMPLETE)
    POCL_WAIT_COND (e_d->cond, event->pocl_lock);
  POCL_UNLOCK_OBJ (event);
}

void
pocl_metal_free_event_data (cl_event event)
{
  metal_event_data_t *e_d = event->data;

  POCL_DESTROY_COND (e_d->cond);
  POCL_MEM_FREE (event->data);
}
