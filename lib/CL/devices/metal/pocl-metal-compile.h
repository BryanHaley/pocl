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
#define METAL_MAX_TEXTURE_INDEX 127
#define METAL_MAX_SAMPLER_INDEX 15
#define METAL_SIMD_WIDTH 32

enum
{
  METAL_ARG_UNUSED = 0,
  METAL_ARG_BUFFER,     /* a __global or __constant pointer */
  METAL_ARG_POD_PUSH,   /* plain data in the push constant block */
  METAL_ARG_POD_BUFFER, /* plain data in a buffer of its own */
  METAL_ARG_LOCAL,      /* a __local pointer, sized at enqueue */
  METAL_ARG_IMAGE,      /* a read_only image */
  METAL_ARG_STORAGE_IMAGE, /* a write_only or read_write image */
  METAL_ARG_SAMPLER,
  METAL_ARG_POINTER, /* a __global or __constant pointer, as an address in
                        the push constants */
};

typedef struct
{
  int kind;
  uint32_t set, binding, index; /* buffers: descriptor and Metal slot */
  uint32_t offset, size;        /* plain data, or a pointer's address */
  int in_buffer;                /* a pointer in the arguments' buffer, not
                                   in the push constants */
  uint32_t spec_id, elem;       /* __local */
  /* push constant offsets clspv asks for, or UINT32_MAX: an image's channel
     order and data type, a sampler's bits */
  uint32_t order_offset, type_offset, sampler_offset;
  uint32_t info;                /* ArgumentInfo result id, or 0 */
  char *name, *type_name;
  uint32_t address, access, type_qualifier;
} metal_arg_t;

typedef struct
{
  char *name;
  char *entry; /* its name in the MSL, which SPIRV-Cross may change */
  char *msl;
  void *library;   /* id<MTLLibrary> */
  void *pipelines; /* NSMutableDictionary, by constants */
  uint32_t id; /* the Kernel reflection result id */
  uint32_t nargs;
  metal_arg_t *args;
  uint32_t reqd[3];
  char *attributes; /* as written in the source, for CL_KERNEL_ATTRIBUTES */
} metal_kernel_t;

typedef struct
{
  uint32_t set, binding, index;
  uint32_t pc_offset; /* where its address goes, or UINT32_MAX for a slot */
  void *data;
  size_t size;
} metal_const_t;

/* one printf call: its format and the size of each argument it stores */
typedef struct
{
  uint32_t id;
  char *format;
  uint32_t nsizes;
  uint32_t *sizes;
} metal_printf_t;

/* a sampler declared in the source, with its CLK_* bits */
typedef struct
{
  uint32_t set, binding, mask;
} metal_literal_sampler_t;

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
  char *log;
  metal_kernel_t *kernels;
  uint32_t nkernels;
  uint32_t pc_offset[METAL_PC_COUNT]; /* UINT32_MAX when unused */
  uint32_t pc_size;
  uint32_t wg_spec[3];  /* spec ids of the work-group size, or UINT32_MAX */
  uint32_t off_spec[3]; /* spec ids of the global offset, or UINT32_MAX */
  uint32_t dim_spec;    /* spec id of the work dimension, or UINT32_MAX */
  uint32_t sg_spec;     /* spec id of the largest sub-group size, or UINT32_MAX */
  metal_const_t *consts;
  uint32_t nconsts;
  metal_literal_sampler_t *samplers;
  uint32_t nsamplers;
  metal_printf_t *printfs;
  uint32_t nprintfs;
  /* __local variables declared in the program, counted for every kernel */
  uint32_t static_local_size;
  /* the buffer printf writes into; size 0 when nothing prints. Its address
     goes at printf_pc_offset, or UINT32_MAX when it has a slot */
  uint32_t printf_set, printf_binding, printf_index, printf_size;
  uint32_t printf_pc_offset;
  /* program-scope variables: one buffer for the program's life, its address
     at vars_pc_offset (UINT32_MAX when there are none), its initial bytes,
     and (object offset, pointer offset) pairs for the pointers in it */
  uint32_t vars_pc_offset;
  uint32_t svm_pc_offset; /* the SVM arena, or UINT32_MAX */
  unsigned char *vars_data;
  size_t vars_size;
  uint32_t *vars_relocs;
  uint32_t nvars_relocs;
  void *vars_buffer; /* id<MTLBuffer>, made at first use */
} metal_program_t;

/* headers given to clCompileProgram, by include name */
typedef struct
{
  unsigned n;
  const char *const *names;
  const char *const *sources;
} metal_headers_t;

/* clspv, then the reflection, then SPIRV-Cross. Fills p, and p->log on error.
   Returns 0 on success. */
/* OpenCL C 3.0 features the GPU device takes: those clspv's
   --enable-feature-macros knows, then __opencl_c_fp16, which clang defines
   itself with cl_khr_fp16 */
#define METAL_CLSPV_FEATURES                                               \
  "__opencl_c_images,__opencl_c_3d_image_writes,__opencl_c_int64,"          \
  "__opencl_c_subgroups,__opencl_c_program_scope_global_variables,"         \
  "__opencl_c_read_write_images,"                                          \
  "__opencl_c_integer_dot_product_input_4x8bit,"                           \
  "__opencl_c_integer_dot_product_input_4x8bit_packed,"                    \
  "__opencl_c_work_group_collective_functions"
/* acquire, release and seq_cst atomics, from fences MSL 3.2 has */
#define METAL_ATOMIC_FEATURES                                              \
  ",__opencl_c_atomic_order_acq_rel,__opencl_c_atomic_order_seq_cst,"      \
  "__opencl_c_atomic_scope_device"
/* METAL_CLSPV_FEATURES, with METAL_ATOMIC_FEATURES where the OS has them */
extern const char *metal_clspv_features;

/* 3.x, the MSL version kernels are written in */
extern int metal_msl_minor;

int metal_compile (const char *source, const char *options,
                   metal_program_t *p);
/* OpenCL C to LLVM bitcode, for clCompileProgram */
int metal_compile_object (const char *source, const char *options,
                          const metal_headers_t *headers, void **bc,
                          size_t *bc_size, char **log);
/* bitcode to SPIR-V, or to one bitcode library */
int metal_link (unsigned n, const void *const *bcs, const size_t *sizes,
                const char *options, int library, void **out,
                size_t *out_size, char **log);

/* the same from clspv's SPIR-V, as a program binary holds it */
int metal_compile_spirv (const uint32_t *words, size_t nwords,
                         metal_program_t *p);
void metal_program_free (metal_program_t *p);
const metal_kernel_t *metal_find_kernel (const metal_program_t *p,
                                         const char *name);

/* clspv with headers kept in memory; out is malloc'ed, log strdup'ed */
#ifdef __cplusplus
extern "C"
#endif
    int
    metal_clspv (unsigned n, const char *const *inputs, const size_t *sizes,
                 unsigned nheaders, const char *const *header_names,
                 const char *const *header_sources, const char *options,
                 void **out, size_t *out_size, char **log);

/* prints what the kernels wrote into the printf buffer */
#ifdef __cplusplus
extern "C"
#endif
    void
    metal_print_buffer (const metal_program_t *p, const void *buffer,
                        size_t size);

#endif
