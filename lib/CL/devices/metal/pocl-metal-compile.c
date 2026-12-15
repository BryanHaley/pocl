/* pocl-metal-compile.c - OpenCL C to MSL for the Metal driver: clspv makes
   SPIR-V, its NonSemantic.ClspvReflection instructions give the kernel
   arguments, and SPIRV-Cross makes MSL with a fixed Metal slot for each.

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

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <spirv/unified1/NonSemanticClspvReflection.h>
#include <spirv/unified1/spirv.h>
#include <spirv_cross_c.h>

#include "pocl-metal-compile.h"

/* -pod-ubo puts the arguments in one block, which Metal takes with setBytes,
   and leaves push constants to clspv's own values (it can't have both in
   push constants); -std430-ubo-layout keeps char8 and char16 arguments,
   which clspv otherwise takes for padding in that block; -global-offset and
   -work-dim make those built-ins work;
   -fp64=0 as Metal has no doubles, which also keeps printf's floats float;
   -no-zero-allocas because Metal's compiler loses later stores to a private
   array of 256 bytes or more that was zeroed one element at a time;
   -physical-storage-buffers passes buffers as 64-bit addresses, so pointers
   work as in C: NULL, pointer arithmetic, any number of buffers;
   -rewrite-packed-structs makes packed structs bytes, as Metal can't store a
   word at an unaligned address; SPIR-V 1.5 for sub-group operations;
   -svm-arena moves SVM pointers to their GPU addresses */
/* MSL 3.2 where the OS has it, for atomic_thread_fence: before it a memory
   fence had to be a threadgroup barrier */
int metal_msl_minor = 0;
const char *metal_clspv_features = METAL_CLSPV_FEATURES;

static const char *base_options
    = "-inline-entry-points -global-offset -pod-ubo "
      "-std430-ubo-layout "
      "-cl-single-precision-constant "
      "-cl-kernel-arg-info -long-vector -work-dim -enable-printf "
      "-printf-buffer-size=1048576 -fp64=0 -no-zero-allocas "
      "-physical-storage-buffers -arch=spir64 -module-constants-in-storage-buffer "
      "-rewrite-packed-structs -spv-version=1.5 -svm-arena "
      /* Apple's OpenCL declares this for Core Image's kernels (cl_kernel.h) */
      "-D__ci_gamma_scalar_SPI(rgb,y)=powr(rgb,y)";

static void
add_log (metal_program_t *p, const char *a, const char *b)
{
  size_t old = p->log ? strlen (p->log) : 0;
  size_t add = strlen (a) + (b ? strlen (b) : 0) + 1;
  char *log = realloc (p->log, old + add);

  if (!log)
    return;
  snprintf (log + old, add, "%s%s", a, b ? b : "");
  p->log = log;
}

typedef struct
{
  uint32_t *val;     /* first word of each OpConstant, by id */
  const char **str;  /* each OpString, by id */
  const uint32_t **info; /* operands of each ArgumentInfo, by result id */
  uint32_t *info_n;
  uint32_t bound;
} ids_t;

static uint32_t
cval (const ids_t *ids, uint32_t id)
{
  return id < ids->bound ? ids->val[id] : 0;
}

static const char *
sval (const ids_t *ids, uint32_t id)
{
  return id < ids->bound ? ids->str[id] : NULL;
}

static uint32_t
hexval (char c)
{
  return c <= '9' ? (uint32_t)(c - '0') : (uint32_t)((c | 0x20) - 'a' + 10);
}

static metal_kernel_t *
kernel_by_id (metal_program_t *p, uint32_t id)
{
  for (uint32_t i = 0; i < p->nkernels; i++)
    if (p->kernels[i].id == id)
      return &p->kernels[i];
  return NULL;
}

static metal_arg_t *
arg_of (metal_program_t *p, const ids_t *ids, const uint32_t *ops)
{
  metal_kernel_t *k = kernel_by_id (p, ops[0]);
  uint32_t ord = cval (ids, ops[1]);

  return k && ord < k->nargs ? &k->args[ord] : NULL;
}

/* the ArgumentInfo id is the last operand of each argument instruction */
static void
set_info (metal_arg_t *arg, const uint32_t *a, uint32_t na, uint32_t at)
{
  if (arg && na > at)
    arg->info = a[at];
}

static int
reflect (metal_program_t *p)
{
  const uint32_t *w = p->spirv;
  size_t n = p->spirv_words;
  ids_t ids = { 0 };
  uint32_t refl_set = 0;
  int err = 0;

  if (n < 5)
    return -1;

  ids.bound = w[3];
  ids.val = calloc (ids.bound, sizeof *ids.val);
  ids.str = calloc (ids.bound, sizeof *ids.str);
  ids.info = calloc (ids.bound, sizeof *ids.info);
  ids.info_n = calloc (ids.bound, sizeof *ids.info_n);
  if (!ids.val || !ids.str || !ids.info || !ids.info_n)
    {
      err = -1;
      goto done;
    }

  for (int i = 0; i < METAL_PC_COUNT; i++)
    p->pc_offset[i] = UINT32_MAX;
  for (int i = 0; i < 3; i++)
    p->wg_spec[i] = p->off_spec[i] = UINT32_MAX;
  p->dim_spec = UINT32_MAX;
  p->sg_spec = UINT32_MAX;
  p->vars_pc_offset = UINT32_MAX;
  p->svm_pc_offset = UINT32_MAX;
  p->printf_pc_offset = UINT32_MAX;

  /* names and constants, then kernels, then what refers to kernels */
  for (int pass = 0; pass < 3 && !err; pass++)
    for (size_t i = 5; i < n;)
      {
        uint32_t len = w[i] >> 16, op = w[i] & 0xffff;
        const uint32_t *o = &w[i + 1];

        if (len == 0 || i + len > n)
          {
            err = -1;
            break;
          }

        if (pass == 0)
          {
            if (op == SpvOpString && o[0] < ids.bound)
              ids.str[o[0]] = (const char *)&o[1];
            else if (op == SpvOpConstant && len >= 4 && o[1] < ids.bound)
              ids.val[o[1]] = o[2];
            else if (op == SpvOpExtInstImport
                     && !strncmp ((const char *)&o[1],
                                  "NonSemantic.ClspvReflection", 27))
              refl_set = o[0];
          }
        else if (op == SpvOpExtInst && refl_set && o[2] == refl_set)
          {
            uint32_t inst = o[3];
            const uint32_t *a = &o[4];
            uint32_t na = len - 5;
            metal_arg_t *arg;

            if (pass == 1)
              {
                if (inst == NonSemanticClspvReflectionArgumentInfo
                    && o[1] < ids.bound)
                  {
                    ids.info[o[1]] = a;
                    ids.info_n[o[1]] = na;
                  }
                if (inst == NonSemanticClspvReflectionKernel && na >= 3)
                  {
                    metal_kernel_t *grown = realloc (
                        p->kernels, (p->nkernels + 1) * sizeof *grown);
                    const char *name = sval (&ids, a[1]);

                    if (!grown)
                      {
                        err = -1;
                        break;
                      }
                    p->kernels = grown;
                    metal_kernel_t *k = &p->kernels[p->nkernels++];
                    memset (k, 0, sizeof *k);
                    k->id = o[1];
                    k->name = strdup (name ? name : "");
                    k->nargs = cval (&ids, a[2]);
                    {
                      const char *attrs = na >= 5 ? sval (&ids, a[4]) : NULL;
                      k->attributes = strdup (attrs ? attrs : "");
                    }
                    k->args = calloc (k->nargs ? k->nargs : 1, sizeof *k->args);
                    for (uint32_t i = 0; k->args && i < k->nargs; i++)
                      k->args[i].order_offset = k->args[i].type_offset
                          = k->args[i].sampler_offset = UINT32_MAX;
                  }
              }
            else
              switch (inst)
                {
                case NonSemanticClspvReflectionArgumentStorageBuffer:
                case NonSemanticClspvReflectionArgumentUniform:
                  if ((arg = arg_of (p, &ids, a)))
                    {
                      arg->kind = METAL_ARG_BUFFER;
                      arg->set = cval (&ids, a[2]);
                      arg->binding = cval (&ids, a[3]);
                    }
                  set_info (arg, a, na, 4);
                  break;
                case NonSemanticClspvReflectionArgumentPodStorageBuffer:
                case NonSemanticClspvReflectionArgumentPodUniform:
                  if ((arg = arg_of (p, &ids, a)))
                    {
                      arg->kind = METAL_ARG_POD_BUFFER;
                      arg->set = cval (&ids, a[2]);
                      arg->binding = cval (&ids, a[3]);
                      arg->offset = cval (&ids, a[4]);
                      arg->size = cval (&ids, a[5]);
                    }
                  set_info (arg, a, na, 6);
                  break;
                case NonSemanticClspvReflectionArgumentPodPushConstant:
                  if ((arg = arg_of (p, &ids, a)))
                    {
                      arg->kind = METAL_ARG_POD_PUSH;
                      arg->offset = cval (&ids, a[2]);
                      arg->size = cval (&ids, a[3]);
                      if (arg->offset + arg->size > p->pc_size)
                        p->pc_size = arg->offset + arg->size;
                    }
                  set_info (arg, a, na, 4);
                  break;
                case NonSemanticClspvReflectionArgumentWorkgroup:
                  if ((arg = arg_of (p, &ids, a)))
                    {
                      arg->kind = METAL_ARG_LOCAL;
                      arg->spec_id = cval (&ids, a[2]);
                      arg->elem = cval (&ids, a[3]);
                    }
                  set_info (arg, a, na, 4);
                  break;
                case NonSemanticClspvReflectionSpecConstantWorkgroupSize:
                  for (int d = 0; d < 3; d++)
                    p->wg_spec[d] = cval (&ids, a[d]);
                  break;
                case NonSemanticClspvReflectionSpecConstantGlobalOffset:
                  for (int d = 0; d < 3; d++)
                    p->off_spec[d] = cval (&ids, a[d]);
                  break;
                case NonSemanticClspvReflectionProgramScopeVariablePointerPushConstant:
                  {
                    /* Size is the buffer's; Data stops at its last
                       non-zero byte */
                    const char *hex = sval (&ids, a[2]);
                    size_t n = hex ? strlen (hex) / 2 : 0;

                    p->vars_pc_offset = cval (&ids, a[0]);
                    if (p->vars_pc_offset + 8 > p->pc_size)
                      p->pc_size = p->vars_pc_offset + 8;
                    p->vars_size = cval (&ids, a[1]) > n ? cval (&ids, a[1]) : n;
                    p->vars_data = calloc (1, p->vars_size ? p->vars_size : 1);
                    for (size_t b = 0; p->vars_data && b < n; b++)
                      p->vars_data[b]
                          = (unsigned char)(hexval (hex[2 * b]) << 4
                                            | hexval (hex[2 * b + 1]));
                    break;
                  }
                case NonSemanticClspvReflectionProgramScopeVariablePointerRelocation:
                  {
                    uint32_t *grown = realloc (
                        p->vars_relocs, (p->nvars_relocs + 1) * 2 * sizeof *grown);

                    if (!grown)
                      {
                        err = -1;
                        break;
                      }
                    p->vars_relocs = grown;
                    grown[2 * p->nvars_relocs] = cval (&ids, a[0]);
                    grown[2 * p->nvars_relocs + 1] = cval (&ids, a[1]);
                    p->nvars_relocs++;
                    break;
                  }
                case 1000: /* clspv -svm-arena: the arena's push constant */
                  p->svm_pc_offset = cval (&ids, a[0]);
                  if (p->svm_pc_offset + 32 > p->pc_size)
                    p->pc_size = p->svm_pc_offset + 32;
                  break;
                case NonSemanticClspvReflectionSpecConstantSubgroupMaxSize:
                  p->sg_spec = cval (&ids, a[0]);
                  break;
                case NonSemanticClspvReflectionSpecConstantWorkDim:
                  p->dim_spec = cval (&ids, a[0]);
                  break;
                case NonSemanticClspvReflectionPushConstantGlobalOffset:
                case NonSemanticClspvReflectionPushConstantEnqueuedLocalSize:
                case NonSemanticClspvReflectionPushConstantGlobalSize:
                case NonSemanticClspvReflectionPushConstantRegionOffset:
                case NonSemanticClspvReflectionPushConstantNumWorkgroups:
                case NonSemanticClspvReflectionPushConstantRegionGroupOffset:
                  {
                    int slot = (int)(inst
                                     - NonSemanticClspvReflectionPushConstantGlobalOffset);
                    uint32_t off = cval (&ids, a[0]), size = cval (&ids, a[1]);

                    p->pc_offset[slot] = off;
                    if (off + size > p->pc_size)
                      p->pc_size = off + size;
                    break;
                  }
                case NonSemanticClspvReflectionConstantDataStorageBuffer:
                case NonSemanticClspvReflectionConstantDataUniform:
                  {
                    const char *hex = sval (&ids, a[2]);
                    metal_const_t *grown = realloc (
                        p->consts, (p->nconsts + 1) * sizeof *grown);

                    if (!grown || !hex)
                      {
                        err = -1;
                        break;
                      }
                    p->consts = grown;
                    metal_const_t *c = &p->consts[p->nconsts++];
                    c->set = cval (&ids, a[0]);
                    c->binding = cval (&ids, a[1]);
                    c->pc_offset = UINT32_MAX;
                    c->size = strlen (hex) / 2;
                    c->data = malloc (c->size ? c->size : 1);
                    for (size_t b = 0; c->data && b < c->size; b++)
                      ((unsigned char *)c->data)[b]
                          = (unsigned char)(hexval (hex[2 * b]) << 4
                                            | hexval (hex[2 * b + 1]));
                    break;
                  }
                case NonSemanticClspvReflectionPropertyRequiredWorkgroupSize:
                  {
                    metal_kernel_t *k = kernel_by_id (p, a[0]);

                    for (int d = 0; k && d < 3; d++)
                      k->reqd[d] = cval (&ids, a[1 + d]);
                    break;
                  }
                case NonSemanticClspvReflectionArgumentSampledImage:
                case NonSemanticClspvReflectionArgumentUniformTexelBuffer:
                case NonSemanticClspvReflectionArgumentStorageImage:
                case NonSemanticClspvReflectionArgumentStorageTexelBuffer:
                case NonSemanticClspvReflectionArgumentSampler:
                  if ((arg = arg_of (p, &ids, a)))
                    {
                      arg->kind
                          = inst == NonSemanticClspvReflectionArgumentSampler
                                ? METAL_ARG_SAMPLER
                            : inst == NonSemanticClspvReflectionArgumentStorageImage
                                    || inst == NonSemanticClspvReflectionArgumentStorageTexelBuffer
                                ? METAL_ARG_STORAGE_IMAGE
                                : METAL_ARG_IMAGE;
                      arg->set = cval (&ids, a[2]);
                      arg->binding = cval (&ids, a[3]);
                    }
                  set_info (arg, a, na, 4);
                  break;
                case NonSemanticClspvReflectionLiteralSampler:
                  {
                    metal_literal_sampler_t *grown = realloc (
                        p->samplers, (p->nsamplers + 1) * sizeof *grown);

                    if (!grown)
                      {
                        err = -1;
                        break;
                      }
                    p->samplers = grown;
                    p->samplers[p->nsamplers].set = cval (&ids, a[0]);
                    p->samplers[p->nsamplers].binding = cval (&ids, a[1]);
                    p->samplers[p->nsamplers].mask = cval (&ids, a[2]);
                    p->nsamplers++;
                    break;
                  }
                case NonSemanticClspvReflectionImageArgumentInfoChannelOrderPushConstant:
                case NonSemanticClspvReflectionImageArgumentInfoChannelDataTypePushConstant:
                case NonSemanticClspvReflectionNormalizedSamplerMaskPushConstant:
                  {
                    uint32_t off = cval (&ids, a[2]), size = cval (&ids, a[3]);

                    if ((arg = arg_of (p, &ids, a)))
                      {
                        if (inst == NonSemanticClspvReflectionImageArgumentInfoChannelOrderPushConstant)
                          arg->order_offset = off;
                        else if (inst == NonSemanticClspvReflectionImageArgumentInfoChannelDataTypePushConstant)
                          arg->type_offset = off;
                        else
                          arg->sampler_offset = off;
                      }
                    if (off + size > p->pc_size)
                      p->pc_size = off + size;
                    break;
                  }
                case NonSemanticClspvReflectionPrintfInfo:
                  {
                    metal_printf_t *grown = realloc (
                        p->printfs, (p->nprintfs + 1) * sizeof *grown);
                    const char *fmt = sval (&ids, a[1]);

                    if (!grown || na < 2)
                      {
                        err = -1;
                        break;
                      }
                    p->printfs = grown;
                    metal_printf_t *pf = &p->printfs[p->nprintfs++];
                    pf->id = cval (&ids, a[0]);
                    pf->format = strdup (fmt ? fmt : "");
                    pf->nsizes = na - 2;
                    pf->sizes = calloc (pf->nsizes ? pf->nsizes : 1, 4);
                    for (uint32_t i = 0; pf->sizes && i < pf->nsizes; i++)
                      pf->sizes[i] = cval (&ids, a[2 + i]);
                    break;
                  }
                case NonSemanticClspvReflectionArgumentPointerPushConstant:
                  if ((arg = arg_of (p, &ids, a)))
                    {
                      arg->kind = METAL_ARG_POINTER;
                      arg->offset = cval (&ids, a[2]);
                      arg->size = cval (&ids, a[3]);
                      if (arg->offset + arg->size > p->pc_size)
                        p->pc_size = arg->offset + arg->size;
                    }
                  set_info (arg, a, na, 4);
                  break;
                case NonSemanticClspvReflectionConstantDataPointerPushConstant:
                  {
                    const char *hex = sval (&ids, a[2]);
                    metal_const_t *grown = realloc (
                        p->consts, (p->nconsts + 1) * sizeof *grown);
                    uint32_t off = cval (&ids, a[0]), size = cval (&ids, a[1]);

                    if (!grown || !hex)
                      {
                        err = -1;
                        break;
                      }
                    p->consts = grown;
                    metal_const_t *c = &p->consts[p->nconsts++];
                    memset (c, 0, sizeof *c);
                    c->pc_offset = off;
                    c->size = strlen (hex) / 2;
                    c->data = malloc (c->size ? c->size : 1);
                    for (size_t b = 0; c->data && b < c->size; b++)
                      ((unsigned char *)c->data)[b]
                          = (unsigned char)(hexval (hex[2 * b]) << 4
                                            | hexval (hex[2 * b + 1]));
                    if (off + size > p->pc_size)
                      p->pc_size = off + size;
                    break;
                  }
                case NonSemanticClspvReflectionPrintfBufferPointerPushConstant:
                  p->printf_pc_offset = cval (&ids, a[0]);
                  p->printf_size = cval (&ids, a[2]);
                  if (p->printf_pc_offset + cval (&ids, a[1]) > p->pc_size)
                    p->pc_size = p->printf_pc_offset + cval (&ids, a[1]);
                  break;
                case NonSemanticClspvReflectionWorkgroupVariableSize:
                  p->static_local_size += cval (&ids, a[1]);
                  break;
                case NonSemanticClspvReflectionPrintfBufferStorageBuffer:
                  p->printf_set = cval (&ids, a[0]);
                  p->printf_binding = cval (&ids, a[1]);
                  p->printf_size = cval (&ids, a[2]);
                  break;
                case NonSemanticClspvReflectionArgumentPointerUniform:
                  if ((arg = arg_of (p, &ids, a)))
                    {
                      arg->kind = METAL_ARG_POINTER;
                      arg->in_buffer = 1;
                      arg->set = cval (&ids, a[2]);
                      arg->binding = cval (&ids, a[3]);
                      arg->offset = cval (&ids, a[4]);
                      arg->size = cval (&ids, a[5]);
                    }
                  set_info (arg, a, na, 6);
                  break;
                case NonSemanticClspvReflectionImageArgumentInfoChannelOrderUniform:
                case NonSemanticClspvReflectionImageArgumentInfoChannelDataTypeUniform:
                  add_log (p, "Metal: pointer arguments and image metadata in "
                              "uniforms are not supported yet\n", NULL);
                  err = -1;
                  break;
                }
          }
        i += len;
      }

  /* names and qualifiers, for clGetKernelArgInfo */
  for (uint32_t k = 0; !err && k < p->nkernels; k++)
    for (uint32_t i = 0; i < p->kernels[k].nargs; i++)
      {
        metal_arg_t *arg = &p->kernels[k].args[i];
        const uint32_t *a = arg->info < ids.bound ? ids.info[arg->info] : NULL;
        uint32_t na = a ? ids.info_n[arg->info] : 0;
        const char *s;

        if (na >= 1 && (s = sval (&ids, a[0])))
          arg->name = strdup (s);
        if (na >= 2 && (s = sval (&ids, a[1])))
          arg->type_name = strdup (s);
        arg->address = na >= 3 ? cval (&ids, a[2]) : 0;
        arg->access = na >= 4 ? cval (&ids, a[3]) : 0;
        arg->type_qualifier = na >= 5 ? cval (&ids, a[4]) : 0;
      }

done:
  free (ids.val);
  free (ids.str);
  free (ids.info);
  free (ids.info_n);
  return err;
}

/* program-wide buffers get the first Metal slots: constant data, then the
   printf buffer; each kernel numbers its own arguments after them */
static uint32_t
assign_slots (metal_program_t *p)
{
  uint32_t n = 0;

  for (uint32_t c = 0; c < p->nconsts; c++)
    if (p->consts[c].pc_offset == UINT32_MAX)
      p->consts[c].index = n++;
  if (p->printf_size && p->printf_pc_offset == UINT32_MAX)
    p->printf_index = n++;
  return n;
}

/* whether the kernel's code uses (set, binding), as SPIRV-Cross sees it */
static int
is_active (spvc_compiler c, spvc_resources res, uint32_t set,
           uint32_t binding)
{
  static const spvc_resource_type types[]
      = { SPVC_RESOURCE_TYPE_STORAGE_BUFFER, SPVC_RESOURCE_TYPE_UNIFORM_BUFFER,
          SPVC_RESOURCE_TYPE_SEPARATE_IMAGE, SPVC_RESOURCE_TYPE_STORAGE_IMAGE,
          SPVC_RESOURCE_TYPE_SEPARATE_SAMPLERS };

  for (size_t t = 0; t < sizeof types / sizeof types[0]; t++)
    {
      const spvc_reflected_resource *list;
      size_t count = 0;

      if (spvc_resources_get_resource_list_for_type (res, types[t], &list,
                                                     &count)
          != SPVC_SUCCESS)
        continue;
      for (size_t i = 0; i < count; i++)
        if (spvc_compiler_get_decoration (c, list[i].id,
                                          SpvDecorationDescriptorSet)
                == set
            && spvc_compiler_get_decoration (c, list[i].id,
                                             SpvDecorationBinding)
                   == binding)
          return 1;
    }
  return 0;
}

/* Metal slots for the arguments the kernel uses; the others get UINT32_MAX */
static int
assign_kernel_slots (metal_program_t *p, metal_kernel_t *k, spvc_compiler c,
                     uint32_t first_buffer)
{
  spvc_set active;
  spvc_resources res;
  uint32_t nbuf = first_buffer, ntex = 0, nsmp = 0;

  if (spvc_compiler_get_active_interface_variables (c, &active)
          != SPVC_SUCCESS
      || spvc_compiler_create_shader_resources_for_active_variables (
             c, &res, active)
             != SPVC_SUCCESS)
    return -1;

  for (uint32_t a = 0; a < k->nargs; a++)
    {
      metal_arg_t *arg = &k->args[a];
      uint32_t *n = NULL, max = 0;

      switch (arg->kind)
        {
        case METAL_ARG_POINTER:
          if (!arg->in_buffer)
            continue;
          /* fall through: it shares the plain arguments' buffer */
        case METAL_ARG_BUFFER:
        case METAL_ARG_POD_BUFFER:
          n = &nbuf;
          max = METAL_MAX_BUFFER_INDEX;
          break;
        case METAL_ARG_IMAGE:
        case METAL_ARG_STORAGE_IMAGE:
          n = &ntex;
          max = METAL_MAX_TEXTURE_INDEX;
          break;
        case METAL_ARG_SAMPLER:
          n = &nsmp;
          max = METAL_MAX_SAMPLER_INDEX;
          break;
        default:
          continue;
        }
      arg->index = UINT32_MAX;
      if (!is_active (c, res, arg->set, arg->binding))
        continue;
      /* plain arguments share one buffer, at one slot */
      uint32_t shared = UINT32_MAX;
      for (uint32_t b = 0; b < a; b++)
        if ((k->args[b].kind == METAL_ARG_POD_BUFFER
             || (k->args[b].kind == METAL_ARG_POINTER && k->args[b].in_buffer))
            && k->args[b].set == arg->set && k->args[b].binding == arg->binding
            && k->args[b].index != UINT32_MAX)
          shared = k->args[b].index;
      if (shared != UINT32_MAX)
        {
          arg->index = shared;
          continue;
        }
      if (*n > max)
        {
          add_log (p, "Metal: ", k->name);
          add_log (p, " uses more buffers, images or samplers than Metal "
                      "binds at once\n", NULL);
          return -1;
        }
      arg->index = (*n)++;
    }
  return 0;
}

/* SPIRV-Cross keeps one binding per (set, binding) */
typedef struct
{
  spvc_msl_resource_binding *b;
  size_t n;
} bindings_t;

static int
add_binding (bindings_t *list, uint32_t set, uint32_t binding, int kind,
             uint32_t index)
{
  spvc_msl_resource_binding *b = NULL;

  for (size_t i = 0; i < list->n; i++)
    if (list->b[i].desc_set == set && list->b[i].binding == binding)
      b = &list->b[i];
  if (!b)
    {
      spvc_msl_resource_binding *grown
          = realloc (list->b, (list->n + 1) * sizeof *grown);
      if (!grown)
        return -1;
      list->b = grown;
      b = &list->b[list->n++];
      spvc_msl_resource_binding_init (b);
      b->stage = SpvExecutionModelGLCompute;
      b->desc_set = set;
      b->binding = binding;
    }
  if (kind == METAL_ARG_IMAGE || kind == METAL_ARG_STORAGE_IMAGE)
    b->msl_texture = index;
  else if (kind == METAL_ARG_SAMPLER)
    b->msl_sampler = index;
  else
    b->msl_buffer = index;
  return 0;
}

/* the CLK_* sampler bits, which clspv's reflection uses too */
static spvc_msl_sampler_address
literal_address (uint32_t mask)
{
  switch (mask & 0x0e)
    {
    case 0x04:
      return SPVC_MSL_SAMPLER_ADDRESS_CLAMP_TO_ZERO;
    case 0x06:
      return SPVC_MSL_SAMPLER_ADDRESS_REPEAT;
    case 0x08:
      return SPVC_MSL_SAMPLER_ADDRESS_MIRRORED_REPEAT;
    default:
      return SPVC_MSL_SAMPLER_ADDRESS_CLAMP_TO_EDGE;
    }
}

/* SPIRV-Cross writes one entry point at a time, so each kernel gets its own
   MSL from its own compiler */
/* Metal's SIMD-group and quad-group functions take 32-bit types only: 64-bit
   values move as two halves, and reductions and scans go lane by lane over
   the active ones */
static const char simd64[] =
  "#define SPV64_MOVE(F) \\\n"
  "inline ulong F(ulong v, ushort a) { return as_type<ulong>(F(as_type<uint2>(v), a)); } \\\n"
  "inline long F(long v, ushort a) { return as_type<long>(F(as_type<uint2>(v), a)); } \\\n"
  "template<typename T, uint N, typename = enable_if_t<sizeof(T) == 8>> \\\n"
  "inline vec<T, N> F(vec<T, N> v, ushort a) { vec<T, N> r; for (uint i = 0; i < N; i++) r[i] = F(v[i], a); return r; }\n"
  "SPV64_MOVE(simd_broadcast)\n"
  "SPV64_MOVE(simd_shuffle)\n"
  "SPV64_MOVE(simd_shuffle_xor)\n"
  "SPV64_MOVE(simd_shuffle_up)\n"
  "SPV64_MOVE(simd_shuffle_down)\n"
  "SPV64_MOVE(simd_shuffle_rotate_up)\n"
  "SPV64_MOVE(simd_shuffle_rotate_down)\n"
  "inline ulong simd_broadcast_first(ulong v) { return as_type<ulong>(simd_broadcast_first(as_type<uint2>(v))); }\n"
  "inline long simd_broadcast_first(long v) { return as_type<long>(simd_broadcast_first(as_type<uint2>(v))); }\n"
  "template<typename T, uint N, typename = enable_if_t<sizeof(T) == 8>>\n"
  "inline vec<T, N> simd_broadcast_first(vec<T, N> v) { vec<T, N> r; for (uint i = 0; i < N; i++) r[i] = simd_broadcast_first(v[i]); return r; }\n"
  "#define SPV64_LANES(T, R, INIT, OP, COND) \\\n"
  "  T r = INIT; ulong m = (ulong)(simd_vote::vote_t)simd_active_threads_mask(); \\\n"
  "  ushort me = simd_prefix_exclusive_sum((ushort)1), k = 0; (void)me; \\\n"
  "  for (ushort l = 0; l < 64; l++) if ((m >> l) & 1) { T x = simd_broadcast(v, l); if (COND) r = OP; k++; } \\\n"
  "  return R;\n"
  "#define SPV64_ARITH(F, INIT, OP) \\\n"
  "inline ulong simd_##F(ulong v) { SPV64_LANES(ulong, r, INIT, OP, true) } \\\n"
  "inline long simd_##F(long v) { SPV64_LANES(long, r, INIT, OP, true) } \\\n"
  "inline ulong simd_prefix_inclusive_##F(ulong v) { SPV64_LANES(ulong, r, INIT, OP, k <= me) } \\\n"
  "inline long simd_prefix_inclusive_##F(long v) { SPV64_LANES(long, r, INIT, OP, k <= me) } \\\n"
  "inline ulong simd_prefix_exclusive_##F(ulong v) { SPV64_LANES(ulong, r, INIT, OP, k < me) } \\\n"
  "inline long simd_prefix_exclusive_##F(long v) { SPV64_LANES(long, r, INIT, OP, k < me) }\n"
  "SPV64_ARITH(sum, 0, r + x)\n"
  "SPV64_ARITH(product, 1, r * x)\n"
  "SPV64_ARITH(and, v | ~v, r & x)\n"
  "SPV64_ARITH(or, 0, r | x)\n"
  "SPV64_ARITH(xor, 0, r ^ x)\n"
  "inline ulong simd_min(ulong v) { SPV64_LANES(ulong, r, ~0ul, x < r ? x : r, true) }\n"
  "inline long simd_min(long v) { SPV64_LANES(long, r, 0x7fffffffffffffffl, x < r ? x : r, true) }\n"
  "inline ulong simd_max(ulong v) { SPV64_LANES(ulong, r, 0, x > r ? x : r, true) }\n"
  "inline long simd_max(long v) { SPV64_LANES(long, r, -0x7fffffffffffffffl - 1, x > r ? x : r, true) }\n"
  "SPV64_MOVE(quad_broadcast)\n"
  "#define SPV64_QUAD(F, INIT, OP) \\\n"
  "inline ulong quad_##F(ulong v) { ulong r = INIT; uint m = (uint)(quad_vote::vote_t)quad_active_threads_mask(); \\\n"
  "  for (ushort l = 0; l < 4; l++) if ((m >> l) & 1) { ulong x = quad_broadcast(v, l); r = OP; } return r; } \\\n"
  "inline long quad_##F(long v) { return as_type<long>(quad_##F(as_type<ulong>(v))); }\n"
  "SPV64_QUAD(sum, 0, r + x)\n"
  "SPV64_QUAD(product, 1, r * x)\n"
  "SPV64_QUAD(and, ~0ul, r & x)\n"
  "SPV64_QUAD(or, 0, r | x)\n"
  "SPV64_QUAD(xor, 0, r ^ x)\n"
  "inline ulong quad_min(ulong v) { ulong r = ~0ul; uint m = (uint)(quad_vote::vote_t)quad_active_threads_mask(); for (ushort l = 0; l < 4; l++) if ((m >> l) & 1) { ulong x = quad_broadcast(v, l); r = x < r ? x : r; } return r; }\n"
  "inline ulong quad_max(ulong v) { ulong r = 0; uint m = (uint)(quad_vote::vote_t)quad_active_threads_mask(); for (ushort l = 0; l < 4; l++) if ((m >> l) & 1) { ulong x = quad_broadcast(v, l); r = x > r ? x : r; } return r; }\n"
  "inline long quad_min(long v) { long r = 0x7fffffffffffffffl; uint m = (uint)(quad_vote::vote_t)quad_active_threads_mask(); for (ushort l = 0; l < 4; l++) if ((m >> l) & 1) { long x = quad_broadcast(v, l); r = x < r ? x : r; } return r; }\n"
  "inline long quad_max(long v) { long r = -0x7fffffffffffffffl - 1; uint m = (uint)(quad_vote::vote_t)quad_active_threads_mask(); for (ushort l = 0; l < 4; l++) if ((m >> l) & 1) { long x = quad_broadcast(v, l); r = x > r ? x : r; } return r; }\n";

/* the helpers above, after SPIRV-Cross's "using namespace metal;", when a
   kernel uses SIMD-group or quad-group functions and 64-bit integers */
static char *
with_simd64 (const char *msl)
{
  const char *at = strstr (msl, "using namespace metal;\n");
  char *out;

  if (!at || !(strstr (msl, "simd_") || strstr (msl, "quad_"))
      || !strstr (msl, "long"))
    return strdup (msl);
  at += strlen ("using namespace metal;\n");
  out = malloc (strlen (msl) + sizeof simd64 + 1);
  if (out)
    sprintf (out, "%.*s%s%s", (int)(at - msl), msl, simd64, at);
  return out;
}

static int
kernel_to_msl (metal_program_t *p, spvc_context ctx, spvc_parsed_ir ir,
               metal_kernel_t *k, uint32_t first_buffer)
{
  spvc_compiler c;
  spvc_compiler_options opts;
  const char *msl = NULL;
  bindings_t list = { 0 };
  int bad = 0;

  if (spvc_context_create_compiler (ctx, SPVC_BACKEND_MSL, ir,
                                    SPVC_CAPTURE_MODE_COPY, &c)
          != SPVC_SUCCESS
      || spvc_compiler_create_compiler_options (c, &opts) != SPVC_SUCCESS
      || spvc_compiler_set_entry_point (c, k->name, SpvExecutionModelGLCompute)
             != SPVC_SUCCESS
      || assign_kernel_slots (p, k, c, first_buffer))
    return -1;

  spvc_compiler_options_set_uint (opts, SPVC_COMPILER_OPTION_MSL_VERSION,
                                  SPVC_MAKE_MSL_VERSION (3, metal_msl_minor, 0));
  spvc_compiler_options_set_uint (opts, SPVC_COMPILER_OPTION_MSL_PLATFORM,
                                  SPVC_MSL_PLATFORM_MACOS);
  spvc_compiler_options_set_bool (opts, SPVC_COMPILER_OPTION_MSL_ARGUMENT_BUFFERS,
                                  SPVC_FALSE);
  spvc_compiler_options_set_bool (
      opts, SPVC_COMPILER_OPTION_MSL_TEXTURE_BUFFER_NATIVE, SPVC_TRUE);
  /* = {} on every local, in place of clspv's zeroing (see base_options):
     Metal miscompiles reads of a private array it can't see written */
  spvc_compiler_options_set_bool (
      opts, SPVC_COMPILER_OPTION_FORCE_ZERO_INITIALIZED_VARIABLES, SPVC_TRUE);
  spvc_compiler_install_compiler_options (c, opts);

  for (uint32_t a = 0; a < k->nargs; a++)
    {
      metal_arg_t *arg = &k->args[a];

      if (arg->kind != METAL_ARG_UNUSED && arg->kind != METAL_ARG_POD_PUSH
          && arg->kind != METAL_ARG_LOCAL && arg->index != UINT32_MAX
          && (arg->kind != METAL_ARG_POINTER || arg->in_buffer))
        bad |= add_binding (&list, arg->set, arg->binding,
                            arg->kind == METAL_ARG_POINTER ? METAL_ARG_BUFFER
                                                           : arg->kind,
                            arg->index);
    }
  for (uint32_t i = 0; i < p->nconsts; i++)
    if (p->consts[i].pc_offset == UINT32_MAX)
      bad |= add_binding (&list, p->consts[i].set, p->consts[i].binding,
                          METAL_ARG_BUFFER, p->consts[i].index);
  if (p->printf_size && p->printf_pc_offset == UINT32_MAX)
    bad |= add_binding (&list, p->printf_set, p->printf_binding,
                        METAL_ARG_BUFFER, p->printf_index);
  bad |= add_binding (&list, SPVC_MSL_PUSH_CONSTANT_DESC_SET,
                      SPVC_MSL_PUSH_CONSTANT_BINDING, METAL_ARG_BUFFER,
                      METAL_PUSH_BUFFER_INDEX);
  for (size_t i = 0; i < list.n; i++)
    spvc_compiler_msl_add_resource_binding (c, &list.b[i]);
  free (list.b);
  if (bad)
    return -1;
  for (uint32_t i = 0; i < p->nsamplers; i++)
    {
      uint32_t m = p->samplers[i].mask;
      spvc_msl_constexpr_sampler cs;

      spvc_msl_constexpr_sampler_init (&cs);
      cs.coord = (m & 0x01)
                     ? SPVC_MSL_SAMPLER_COORD_NORMALIZED
                     : SPVC_MSL_SAMPLER_COORD_PIXEL;
      cs.min_filter = cs.mag_filter
          = (m & 0x30) == 0x20
                ? SPVC_MSL_SAMPLER_FILTER_LINEAR
                : SPVC_MSL_SAMPLER_FILTER_NEAREST;
      cs.s_address = cs.t_address = cs.r_address = literal_address (m);
      /* Metal refuses repeat with pixel coordinates, which OpenCL leaves
         undefined */
      if (cs.coord == SPVC_MSL_SAMPLER_COORD_PIXEL
          && (cs.s_address == SPVC_MSL_SAMPLER_ADDRESS_REPEAT
              || cs.s_address == SPVC_MSL_SAMPLER_ADDRESS_MIRRORED_REPEAT))
        cs.s_address = cs.t_address = cs.r_address
            = SPVC_MSL_SAMPLER_ADDRESS_CLAMP_TO_EDGE;
      spvc_compiler_msl_remap_constexpr_sampler_by_binding (
          c, p->samplers[i].set, p->samplers[i].binding, &cs);
    }

  if (spvc_compiler_compile (c, &msl) != SPVC_SUCCESS)
    {
      add_log (p, "Metal: SPIRV-Cross: ",
               spvc_context_get_last_error_string (ctx));
      return -1;
    }

  const char *e = spvc_compiler_get_cleansed_entry_point_name (
      c, k->name, SpvExecutionModelGLCompute);
  k->entry = strdup (e ? e : k->name);
  k->msl = with_simd64 (msl);
  return k->entry && k->msl ? 0 : -1;
}

static int
to_msl (metal_program_t *p)
{
  spvc_context ctx = NULL;
  spvc_parsed_ir ir;
  int err = 0;

  if (spvc_context_create (&ctx) != SPVC_SUCCESS)
    return -1;
  if (spvc_context_parse_spirv (ctx, p->spirv, p->spirv_words, &ir)
      != SPVC_SUCCESS)
    err = -1;
  uint32_t first_buffer = assign_slots (p);
  for (uint32_t k = 0; !err && k < p->nkernels; k++)
    err = kernel_to_msl (p, ctx, ir, &p->kernels[k], first_buffer);
  spvc_context_destroy (ctx);
  return err;
}

void
metal_program_free (metal_program_t *p)
{
  for (uint32_t k = 0; k < p->nkernels; k++)
    {
      for (uint32_t a = 0; a < p->kernels[k].nargs; a++)
        {
          free (p->kernels[k].args[a].name);
          free (p->kernels[k].args[a].type_name);
        }
      free (p->kernels[k].name);
      free (p->kernels[k].attributes);
      free (p->kernels[k].entry);
      free (p->kernels[k].msl);
      free (p->kernels[k].args);
    }
  for (uint32_t c = 0; c < p->nconsts; c++)
    free (p->consts[c].data);
  free (p->kernels);
  free (p->consts);
  free (p->vars_data);
  free (p->vars_relocs);
  free (p->samplers);
  for (uint32_t i = 0; i < p->nprintfs; i++)
    {
      free (p->printfs[i].format);
      free (p->printfs[i].sizes);
    }
  free (p->printfs);
  free (p->spirv);
  free (p->log);
  memset (p, 0, sizeof *p);
}

/* base options, then the program's, then extra. PoCL turns
   -cl-denorms-are-zero into a clang flag, which clspv wants back.
   OpenCL C 1.2 unless the program asks for another; 3.x gets the device's
   features. */
static char *
join_options (const char *options, const char *extra)
{
  const char *clang_dz = "-fdenormal-fp-math=positive-zero";
  const char *cl_dz = "-cl-denorms-are-zero";
  const char *std = options && strstr (options, "-cl-std=") ? "" : "-cl-std=CL1.2";
  char features[512] = "";
  char *at;

  if (options && (strstr (options, "-cl-std=CL3.") || strstr (options, "-cl-std=cl3.")))
    snprintf (features, sizeof features, "--enable-feature-macros=%s",
              metal_clspv_features);
  size_t len = strlen (base_options) + (options ? strlen (options) : 0)
               + strlen (extra) + strlen (std) + strlen (features) + 5;
  char *opts = malloc (len);

  if (!opts)
    return NULL;
  snprintf (opts, len, "%s %s %s %s %s", base_options, std, features,
            options ? options : "", extra);
  while ((at = strstr (opts, clang_dz)))
    {
      memcpy (at, cl_dz, strlen (cl_dz));
      memmove (at + strlen (cl_dz), at + strlen (clang_dz),
               strlen (at + strlen (clang_dz)) + 1);
    }
  return opts;
}

/* runs clspv and keeps its log in log_out (when given) */
static int
run_clspv (unsigned n, const char *const *inputs, const size_t *sizes,
           const metal_headers_t *h, const char *options, const char *extra,
           void **out, size_t *out_size, metal_program_t *log_to,
           char **log_out)
{
  char *opts = join_options (options, extra), *log = NULL;
  int e;

  if (!opts)
    return -1;
  e = metal_clspv (n, inputs, sizes, h ? h->n : 0, h ? h->names : NULL,
                   h ? h->sources : NULL, opts, out, out_size, &log);
  free (opts);
  if (log && log[0] && log_to)
    add_log (log_to, log, NULL);
  if (log_out)
    *log_out = log;
  else
    free (log);
  return e;
}

int
metal_compile (const char *source, const char *options, metal_program_t *p)
{
  size_t size = strlen (source);
  void *bin = NULL;
  size_t bin_size = 0;

  if (run_clspv (1, &source, &size, NULL, options, "", &bin, &bin_size, p,
                 NULL))
    {
      free (bin);
      return -1;
    }
  int e = metal_compile_spirv (bin, bin_size / 4, p);
  free (bin);
  return e;
}

int
metal_compile_object (const char *source, const char *options,
                      const metal_headers_t *headers, void **bc,
                      size_t *bc_size, char **log)
{
  size_t size = strlen (source);

  return run_clspv (1, &source, &size, headers, options, "--output-format=bc",
                    bc, bc_size, NULL, log);
}

int
metal_link (unsigned n, const void *const *bcs, const size_t *sizes,
            const char *options, int library, void **out, size_t *out_size,
            char **log)
{
  return run_clspv (n, (const char *const *)bcs, sizes, NULL, options,
                    library ? "-x ir --output-format=bc" : "-x ir", out,
                    out_size, NULL, log);
}

int
metal_compile_spirv (const uint32_t *words, size_t nwords, metal_program_t *p)
{
  p->spirv = malloc (nwords * 4);
  if (!p->spirv)
    return -1;
  memcpy (p->spirv, words, nwords * 4);
  p->spirv_words = nwords;

  if (reflect (p) || to_msl (p))
    return -1;
  return 0;
}

const metal_kernel_t *
metal_find_kernel (const metal_program_t *p, const char *name)
{
  for (uint32_t k = 0; k < p->nkernels; k++)
    if (!strcmp (p->kernels[k].name, name))
      return &p->kernels[k];
  return NULL;
}
