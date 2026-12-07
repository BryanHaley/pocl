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

#include <clspv/Compiler.h>
#include <spirv/unified1/NonSemanticClspvReflection.h>
#include <spirv/unified1/spirv.h>
#include <spirv_cross_c.h>

#include "pocl-metal-compile.h"

/* -pod-pushconstant puts every plain argument in one block, which Metal takes
   with setBytes; -global-offset and -work-dim make those built-ins work;
   -images=0 leaves __IMAGE_SUPPORT__ undefined until images are */
static const char *base_options
    = "-cl-std=CL1.2 -inline-entry-points -global-offset -pod-pushconstant "
      "-max-pushconstant-size=4096 -cl-single-precision-constant "
      "-cl-kernel-arg-info -long-vector -work-dim -images=0";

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
                    k->args = calloc (k->nargs ? k->nargs : 1, sizeof *k->args);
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
                case NonSemanticClspvReflectionArgumentPointerPushConstant:
                case NonSemanticClspvReflectionArgumentPointerUniform:
                case NonSemanticClspvReflectionArgumentSampledImage:
                case NonSemanticClspvReflectionArgumentStorageImage:
                case NonSemanticClspvReflectionArgumentSampler:
                case NonSemanticClspvReflectionLiteralSampler:
                  add_log (p, "Metal: images, samplers and pointer "
                              "arguments are not supported yet\n", NULL);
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

/* each (set, binding) gets a Metal buffer slot, in order, below the push
   constant slot */
static int
assign_slots (metal_program_t *p)
{
  struct
  {
    uint32_t set, binding, index;
  } seen[METAL_MAX_BUFFER_INDEX + 1];
  uint32_t nseen = 0;

#define SLOT(S, B, OUT)                                                       \
  do                                                                          \
    {                                                                         \
      uint32_t i_;                                                            \
      for (i_ = 0; i_ < nseen; i_++)                                          \
        if (seen[i_].set == (S) && seen[i_].binding == (B))                   \
          break;                                                              \
      if (i_ == nseen)                                                        \
        {                                                                     \
          if (nseen > METAL_MAX_BUFFER_INDEX)                                 \
            return -1;                                                        \
          seen[nseen].set = (S);                                              \
          seen[nseen].binding = (B);                                          \
          seen[nseen].index = nseen;                                          \
          nseen++;                                                            \
        }                                                                     \
      (OUT) = seen[i_].index;                                                 \
    }                                                                         \
  while (0)

  for (uint32_t k = 0; k < p->nkernels; k++)
    for (uint32_t a = 0; a < p->kernels[k].nargs; a++)
      {
        metal_arg_t *arg = &p->kernels[k].args[a];

        if (arg->kind == METAL_ARG_BUFFER || arg->kind == METAL_ARG_POD_BUFFER)
          SLOT (arg->set, arg->binding, arg->index);
      }
  for (uint32_t c = 0; c < p->nconsts; c++)
    SLOT (p->consts[c].set, p->consts[c].binding, p->consts[c].index);
#undef SLOT
  return 0;
}

static void
add_binding (spvc_compiler c, uint32_t set, uint32_t binding, uint32_t index)
{
  spvc_msl_resource_binding b;

  spvc_msl_resource_binding_init (&b);
  b.stage = SpvExecutionModelGLCompute;
  b.desc_set = set;
  b.binding = binding;
  b.msl_buffer = index;
  spvc_compiler_msl_add_resource_binding (c, &b);
}

static int
to_msl (metal_program_t *p)
{
  spvc_context ctx = NULL;
  spvc_parsed_ir ir;
  spvc_compiler c;
  spvc_compiler_options opts;
  const char *msl = NULL;
  int err = -1;

  if (spvc_context_create (&ctx) != SPVC_SUCCESS)
    return -1;

  if (spvc_context_parse_spirv (ctx, p->spirv, p->spirv_words, &ir)
          != SPVC_SUCCESS
      || spvc_context_create_compiler (ctx, SPVC_BACKEND_MSL, ir,
                                       SPVC_CAPTURE_MODE_TAKE_OWNERSHIP, &c)
             != SPVC_SUCCESS
      || spvc_compiler_create_compiler_options (c, &opts) != SPVC_SUCCESS)
    goto done;

  spvc_compiler_options_set_uint (opts, SPVC_COMPILER_OPTION_MSL_VERSION,
                                  SPVC_MAKE_MSL_VERSION (3, 0, 0));
  spvc_compiler_options_set_uint (opts, SPVC_COMPILER_OPTION_MSL_PLATFORM,
                                  SPVC_MSL_PLATFORM_MACOS);
  spvc_compiler_options_set_bool (opts, SPVC_COMPILER_OPTION_MSL_ARGUMENT_BUFFERS,
                                  SPVC_FALSE);
  spvc_compiler_install_compiler_options (c, opts);

  for (uint32_t k = 0; k < p->nkernels; k++)
    for (uint32_t a = 0; a < p->kernels[k].nargs; a++)
      {
        metal_arg_t *arg = &p->kernels[k].args[a];

        if (arg->kind == METAL_ARG_BUFFER || arg->kind == METAL_ARG_POD_BUFFER)
          add_binding (c, arg->set, arg->binding, arg->index);
      }
  for (uint32_t i = 0; i < p->nconsts; i++)
    add_binding (c, p->consts[i].set, p->consts[i].binding,
                 p->consts[i].index);
  add_binding (c, SPVC_MSL_PUSH_CONSTANT_DESC_SET,
               SPVC_MSL_PUSH_CONSTANT_BINDING, METAL_PUSH_BUFFER_INDEX);

  if (spvc_compiler_compile (c, &msl) != SPVC_SUCCESS)
    {
      add_log (p, "Metal: SPIRV-Cross: ",
               spvc_context_get_last_error_string (ctx));
      goto done;
    }

  for (uint32_t k = 0; k < p->nkernels; k++)
    {
      const char *e = spvc_compiler_get_cleansed_entry_point_name (
          c, p->kernels[k].name, SpvExecutionModelGLCompute);

      p->kernels[k].entry = strdup (e ? e : p->kernels[k].name);
    }
  p->msl = strdup (msl);
  err = p->msl ? 0 : -1;

done:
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
      free (p->kernels[k].entry);
      free (p->kernels[k].args);
    }
  for (uint32_t c = 0; c < p->nconsts; c++)
    free (p->consts[c].data);
  free (p->kernels);
  free (p->consts);
  free (p->spirv);
  free (p->msl);
  free (p->log);
  memset (p, 0, sizeof *p);
}

int
metal_compile (const char *source, const char *options, metal_program_t *p)
{
  size_t size = strlen (source);
  char *bin = NULL, *log = NULL;
  size_t bin_size = 0;
  size_t olen = strlen (base_options) + (options ? strlen (options) : 0) + 2;
  char *opts = malloc (olen);

  if (!opts)
    return -1;
  snprintf (opts, olen, "%s %s", base_options, options ? options : "");

  ClspvError e = clspvCompileFromSourcesString (1, &size, &source, opts, &bin,
                                                &bin_size, &log);
  free (opts);

  if (log && log[0])
    add_log (p, log, NULL);

  if (e != CLSPV_SUCCESS || !bin || bin_size % 4)
    {
      clspvFreeOutputBuildObjs (bin, log);
      return -1;
    }

  p->spirv = malloc (bin_size);
  p->spirv_words = bin_size / 4;
  if (p->spirv)
    memcpy (p->spirv, bin, bin_size);
  clspvFreeOutputBuildObjs (bin, log);
  if (!p->spirv)
    return -1;

  if (reflect (p) || assign_slots (p) || to_msl (p))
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
