/* pocl-metal-compile.h - OpenCL C to MSL for the Metal driver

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

#ifndef POCL_METAL_COMPILE_H
#define POCL_METAL_COMPILE_H

#include <stddef.h>
#include <stdint.h>

#define METAL_PUSH_BUFFER_INDEX 30
#define METAL_MAX_BUFFER_INDEX 29

enum
{
  METAL_ARG_UNUSED = 0,
  METAL_ARG_BUFFER,     /* a __global or __constant pointer */
  METAL_ARG_POD_PUSH,   /* plain data in the push constant block */
  METAL_ARG_POD_BUFFER, /* plain data in a buffer of its own */
  METAL_ARG_LOCAL,      /* a __local pointer, sized at enqueue */
};

typedef struct
{
  int kind;
  uint32_t set, binding, index; /* buffers: descriptor and Metal slot */
  uint32_t offset, size;        /* plain data */
  uint32_t spec_id, elem;       /* __local */
  uint32_t info;                /* ArgumentInfo result id, or 0 */
  char *name, *type_name;
  uint32_t address, access, type_qualifier;
} metal_arg_t;

typedef struct
{
  char *name;
  char *entry; /* its name in the MSL, which SPIRV-Cross may change */
  uint32_t id; /* the Kernel reflection result id */
  uint32_t nargs;
  metal_arg_t *args;
  uint32_t reqd[3];
} metal_kernel_t;

typedef struct
{
  uint32_t set, binding, index;
  void *data;
  size_t size;
} metal_const_t;

/* push constants clspv asks for */
enum
{
  METAL_PC_GLOBAL_OFFSET,
  METAL_PC_ENQUEUED_LOCAL_SIZE,
  METAL_PC_GLOBAL_SIZE,
  METAL_PC_REGION_OFFSET,
  METAL_PC_NUM_WORKGROUPS,
  METAL_PC_REGION_GROUP_OFFSET,
  METAL_PC_COUNT
};

typedef struct
{
  uint32_t *spirv;
  size_t spirv_words;
  char *msl;
  char *log;
  metal_kernel_t *kernels;
  uint32_t nkernels;
  uint32_t pc_offset[METAL_PC_COUNT]; /* UINT32_MAX when unused */
  uint32_t pc_size;
  uint32_t wg_spec[3];  /* spec ids of the work-group size, or UINT32_MAX */
  uint32_t off_spec[3]; /* spec ids of the global offset, or UINT32_MAX */
  uint32_t dim_spec;    /* spec id of the work dimension, or UINT32_MAX */
  metal_const_t *consts;
  uint32_t nconsts;
  void *library;   /* id<MTLLibrary> */
  void *pipelines; /* NSMutableDictionary, by kernel and constants */
} metal_program_t;

/* clspv, then the reflection, then SPIRV-Cross. Fills p, and p->log on error.
   Returns 0 on success. */
int metal_compile (const char *source, const char *options,
                   metal_program_t *p);
void metal_program_free (metal_program_t *p);
const metal_kernel_t *metal_find_kernel (const metal_program_t *p,
                                         const char *name);

#endif
