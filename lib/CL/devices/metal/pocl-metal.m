/* pocl-metal.m - a driver for Apple GPUs through Metal.

   Kernels go OpenCL C -> clspv -> SPIR-V -> SPIRV-Cross -> MSL -> Metal.
   The device shares memory with the host and the CPU devices, so PoCL's own
   buffer commands work unchanged; a kernel sees each buffer through a
   no-copy MTLBuffer over the pages it lives in. Commands run one at a time,
   in order, the way the basic CPU driver runs them.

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
#include "pocl_util.h"
#include "utlist.h"

typedef struct
{
  cl_bool available;
  pocl_lock_t cq_lock;
  _cl_command_node *ready_list;
  _cl_command_node *command_list;
  void *device; /* id<MTLDevice> */
  void *queue;  /* id<MTLCommandQueue> */
} metal_device_data_t;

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

  ops->run = pocl_metal_run;
  ops->run_native = NULL;

  ops->build_source = pocl_metal_build_source;
  ops->link_program = NULL;
  ops->build_binary = pocl_metal_build_binary;
  ops->free_program = pocl_metal_free_program;
  ops->count_kernels = pocl_metal_count_kernels;
  ops->setup_metadata = pocl_metal_setup_metadata;
  ops->supports_binary = pocl_metal_supports_binary;
  ops->build_poclbinary = pocl_metal_build_poclbinary;
  ops->compile_kernel = NULL;

  ops->join = pocl_metal_join;
  ops->submit = pocl_metal_submit;
  ops->broadcast = pocl_broadcast;
  ops->notify = pocl_metal_notify;
  ops->flush = pocl_metal_flush;
  ops->build_hash = pocl_metal_build_hash;
  ops->compute_local_size = pocl_default_local_size_optimizer;
  ops->get_synchronized_timestamps = pocl_driver_get_synchronized_timestamps;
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
      if (!(d = calloc (1, sizeof *d)))
        return CL_OUT_OF_HOST_MEMORY;

      d->available = CL_TRUE;
      d->device = (__bridge_retained void *)mdev;
      d->queue = (__bridge_retained void *)[mdev newCommandQueue];
      POCL_INIT_LOCK (d->cq_lock);
      dev->data = d;
      dev->available = &d->available;

      pocl_init_default_device_infos (dev, "");

      dev->type = CL_DEVICE_TYPE_GPU;
      dev->vendor = "Apple";
      dev->vendor_id = 0x1027f00;
      dev->short_name = "metal";
      dev->long_name = strdup (mdev.name.UTF8String);
      dev->profile = "FULL_PROFILE";

      dev->version = "OpenCL 1.2 pocl Metal";
      dev->version_as_int = 120;
      dev->version_as_cl = CL_MAKE_VERSION (1, 2, 0);
      dev->opencl_c_version_as_opt = "CL1.2";
      dev->opencl_c_version_as_cl = CL_MAKE_VERSION (1, 2, 0);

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

      /* clspv's default target has 32-bit pointers */
      dev->address_bits = 32;
      dev->image_support = CL_FALSE;
      dev->max_read_image_args = dev->max_write_image_args = 0;
      dev->max_read_write_image_args = 0;
      dev->max_samplers = 0;
      dev->single_fp_config = CL_FP_ROUND_TO_NEAREST | CL_FP_INF_NAN | CL_FP_FMA;
      dev->double_fp_config = 0;
      dev->half_fp_config = 0;
      dev->preferred_vector_width_double = dev->native_vector_width_double = 0;
      dev->preferred_vector_width_half = dev->native_vector_width_half = 0;

      dev->compiler_available = CL_TRUE;
      dev->linker_available = CL_FALSE;
      dev->device_side_printf = 0;
      dev->execution_capabilities = CL_EXEC_KERNEL;
      dev->on_host_queue_props = CL_QUEUE_PROFILING_ENABLE;
      dev->max_sub_devices = 0;
      dev->num_partition_properties = 0;
      dev->num_partition_types = 0;

      pocl_setup_opencl_c_with_version (dev);
      pocl_setup_features_with_version (dev);
      pocl_setup_extensions_with_version (dev);
      return CL_SUCCESS;
    }
}

cl_int
pocl_metal_uninit (unsigned j, cl_device_id dev)
{
  metal_device_data_t *d = dev->data;

  if (d)
    {
      CFRelease (d->queue);
      CFRelease (d->device);
      POCL_DESTROY_LOCK (d->cq_lock);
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
    pocl_append_to_buildlog (program, device_i, strdup (text), strlen (text));
}

int
pocl_metal_build_source (cl_program program, cl_uint device_i,
                         cl_uint num_input_headers,
                         const cl_program *input_headers,
                         const char **header_include_names, int link_program)
{
  @autoreleasepool
    {
      cl_device_id dev = program->devices[device_i];
      metal_device_data_t *d = dev->data;
      metal_program_t *mp;
      NSError *err = nil;

      if (num_input_headers > 0)
        {
          append_log (program, device_i,
                      "Metal: header programs are not supported yet\n");
          return CL_BUILD_PROGRAM_FAILURE;
        }
      if (!link_program)
        {
          append_log (program, device_i,
                      "Metal: compiling without linking is not supported yet\n");
          return CL_BUILD_PROGRAM_FAILURE;
        }
      if (!(mp = calloc (1, sizeof *mp)))
        return CL_OUT_OF_HOST_MEMORY;

      if (metal_compile (program->source, program->compiler_options, mp))
        {
          append_log (program, device_i, mp->log);
          metal_program_free (mp);
          free (mp);
          return CL_BUILD_PROGRAM_FAILURE;
        }

      if (pocl_get_bool_option ("MOOCL_DUMP_MSL", 0))
        fprintf (stderr, "%s\n", mp->msl);

      MTLCompileOptions *opts = [MTLCompileOptions new];
      /* OpenCL wants IEEE results unless the program asks otherwise */
      opts.mathMode = MTLMathModeSafe;
      opts.languageVersion = MTLLanguageVersion3_0;
      id<MTLLibrary> lib =
          [(__bridge id<MTLDevice>)d->device newLibraryWithSource:@(mp->msl)
                                                          options:opts
                                                            error:&err];
      if (lib == nil)
        {
          append_log (program, device_i, "Metal: ");
          append_log (program, device_i,
                      err.localizedDescription.UTF8String);
          metal_program_free (mp);
          free (mp);
          return CL_BUILD_PROGRAM_FAILURE;
        }
      mp->library = (__bridge_retained void *)lib;
      mp->pipelines = (__bridge_retained void *)[NSMutableDictionary new];
      append_log (program, device_i, mp->log);

      /* the SPIR-V is what clGetProgramInfo hands back as the binary */
      program->binary_sizes[device_i] = mp->spirv_words * 4;
      program->binaries[device_i] = malloc (program->binary_sizes[device_i]);
      if (program->binaries[device_i])
        memcpy (program->binaries[device_i], mp->spirv,
                program->binary_sizes[device_i]);

      program->data[device_i] = mp;
      return CL_SUCCESS;
    }
}

int
pocl_metal_build_binary (cl_program program, cl_uint device_i,
                         int link_program, int spir_build)
{
  /* a program made from a binary needs the source path for now */
  if (program->data[device_i])
    return CL_SUCCESS;
  append_log (program, device_i,
              "Metal: programs from binaries are not supported yet\n");
  return CL_BUILD_PROGRAM_FAILURE;
}

int
pocl_metal_supports_binary (cl_device_id device, size_t length,
                            const char *binary)
{
  return 0;
}

int
pocl_metal_build_poclbinary (cl_program program, cl_uint device_i)
{
  return CL_SUCCESS;
}

int
pocl_metal_free_program (cl_device_id device, cl_program program,
                         unsigned program_device_i)
{
  metal_program_t *mp = program->data[program_device_i];

  if (mp)
    {
      if (mp->library)
        CFRelease (mp->library);
      if (mp->pipelines)
        CFRelease (mp->pipelines);
      metal_program_free (mp);
      free (mp);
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
      km->num_locals = 0;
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
            default:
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
  NSMutableDictionary *cache = (__bridge NSMutableDictionary *)mp->pipelines;
  NSMutableString *key = [NSMutableString
      stringWithFormat:@"%s/%zu,%zu,%zu/%zu,%zu,%zu/%u", k->name, local[0],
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

  id<MTLLibrary> lib = (__bridge id<MTLLibrary>)mp->library;
  if (macros)
    {
      MTLCompileOptions *opts = [MTLCompileOptions new];
      opts.mathMode = MTLMathModeSafe;
      opts.languageVersion = MTLLanguageVersion3_0;
      opts.preprocessorMacros = macros;
      lib = [lib.device newLibraryWithSource:@(mp->msl)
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
      id<MTLComputePipelineState> ps = pipeline_for (mp, k, args, local, offset, pc->work_dim);
      if (ps == nil)
        {
          pc->execution_failed = 1;
          return;
        }

      id<MTLCommandBuffer> cb =
          [(__bridge id<MTLCommandQueue>)d->queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      unsigned char push[4096];

      memset (push, 0, sizeof push);
      [enc setComputePipelineState:ps];

      for (uint32_t a = 0; a < k->nargs; a++)
        {
          const metal_arg_t *arg = &k->args[a];
          const struct pocl_argument *al = &args[a];

          switch (arg->kind)
            {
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
              [enc setBytes:al->value length:arg->size atIndex:arg->index];
              break;
            case METAL_ARG_POD_PUSH:
              if (al->value && arg->offset + arg->size <= sizeof push)
                memcpy (push + arg->offset, al->value,
                        MIN ((size_t)arg->size, al->size));
              break;
            }
        }

      uint32_t vals[METAL_PC_COUNT][3];
      for (int i = 0; i < 3; i++)
        {
          vals[METAL_PC_GLOBAL_OFFSET][i] = (uint32_t)offset[i];
          vals[METAL_PC_ENQUEUED_LOCAL_SIZE][i] = (uint32_t)local[i];
          vals[METAL_PC_GLOBAL_SIZE][i] = (uint32_t)(groups[i] * local[i]);
          vals[METAL_PC_REGION_OFFSET][i] = (uint32_t)offset[i];
          vals[METAL_PC_NUM_WORKGROUPS][i] = (uint32_t)groups[i];
          vals[METAL_PC_REGION_GROUP_OFFSET][i] = 0;
        }
      for (int s = 0; s < METAL_PC_COUNT; s++)
        if (mp->pc_offset[s] != UINT32_MAX
            && mp->pc_offset[s] + 12 <= sizeof push)
          memcpy (push + mp->pc_offset[s], vals[s], 12);
      if (mp->pc_size)
        [enc setBytes:push
               length:(mp->pc_size + 15) & ~15u
              atIndex:METAL_PUSH_BUFFER_INDEX];

      for (uint32_t c = 0; c < mp->nconsts; c++)
        [enc setBytes:mp->consts[c].data
               length:mp->consts[c].size
              atIndex:mp->consts[c].index];

      [enc dispatchThreadgroups:MTLSizeMake (groups[0], groups[1], groups[2])
          threadsPerThreadgroup:MTLSizeMake (local[0], local[1], local[2])];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];

      if (cb.status == MTLCommandBufferStatusError)
        {
          POCL_MSG_ERR ("Metal: kernel %s failed: %s\n", k->name,
                        cb.error.localizedDescription.UTF8String);
          pc->execution_failed = 1;
        }
    }
}

/* command queue: the basic driver's scheme, every ready command runs at once */

static void
scheduler (metal_device_data_t *d)
{
  _cl_command_node *node;

  while ((node = d->ready_list))
    {
      CDL_DELETE (d->ready_list, node);
      POCL_UNLOCK (d->cq_lock);
      pocl_exec_command (node);
      POCL_LOCK (d->cq_lock);
    }
}

void
pocl_metal_submit (_cl_command_node *node, cl_command_queue cq)
{
  metal_device_data_t *d = node->device->data;

  node->state = POCL_COMMAND_READY;
  if (node->sync.event.event->failed_dependency)
    {
      POCL_UNLOCK_OBJ (node->sync.event.event);
      pocl_update_event_failed (CL_FAILED, NULL, 0, node->sync.event.event,
                                NULL);
      return;
    }

  POCL_LOCK (d->cq_lock);
  pocl_command_push (node, &d->ready_list, &d->command_list);
  POCL_UNLOCK_OBJ (node->sync.event.event);
  scheduler (d);
  POCL_UNLOCK (d->cq_lock);
}

void
pocl_metal_flush (cl_device_id device, cl_command_queue cq)
{
  metal_device_data_t *d = device->data;

  POCL_LOCK (d->cq_lock);
  scheduler (d);
  POCL_UNLOCK (d->cq_lock);
}

void
pocl_metal_join (cl_device_id device, cl_command_queue cq)
{
  pocl_metal_flush (device, cq);
}

void
pocl_metal_notify (cl_device_id device, cl_event event, cl_event finished)
{
  metal_device_data_t *d = device->data;
  _cl_command_node *volatile node = event->command;

  if (finished->status < CL_COMPLETE || event->failed_dependency)
    {
      pocl_unlock_events_inorder (event, finished);
      pocl_update_event_failed (CL_FAILED, NULL, 0, event, NULL);
      pocl_lock_events_inorder (finished, event);
      return;
    }
  if (node->state != POCL_COMMAND_READY)
    return;

  if (pocl_command_is_ready (event) && event->status == CL_QUEUED)
    {
      pocl_update_event_submitted (event);
      POCL_LOCK (d->cq_lock);
      CDL_DELETE (d->command_list, node);
      CDL_PREPEND (d->ready_list, node);
      POCL_UNLOCK_OBJ (event);
      scheduler (d);
      POCL_LOCK_OBJ (event);
      POCL_UNLOCK (d->cq_lock);
    }
}
