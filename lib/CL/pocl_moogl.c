/* pocl_moogl.c - OpenCL-OpenGL sharing with MooGL on macOS

   A CL object made from a GL one has memory of its own. Acquiring it copies
   GL's contents in, releasing it copies them back, both through MooGL's
   MGLcl* functions on the caller's thread, where its GL context is current.
   MooGL is found at run time, so MooCL works without it.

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

#ifdef __APPLE__

#include <dlfcn.h>
#include <stdlib.h>
#include <string.h>

#include "pocl_cl.h"
#include "pocl_util.h"

#ifndef CL_CONTEXT_PROPERTY_USE_CGL_SHAREGROUP_APPLE
#define CL_CONTEXT_PROPERTY_USE_CGL_SHAREGROUP_APPLE 0x10000000
#endif

/* the GL values used here */
#define GL_ARRAY_BUFFER 0x8892
#define GL_RENDERBUFFER 0x8D41
#define GL_TEXTURE_1D 0x0DE0
#define GL_TEXTURE_2D 0x0DE1
#define GL_TEXTURE_3D 0x806F
#define GL_TEXTURE_RECTANGLE 0x84F5
#define GL_TEXTURE_CUBE_MAP_POSITIVE_X 0x8515
#define GL_TEXTURE_CUBE_MAP_NEGATIVE_Z 0x851A
#define GL_TEXTURE_1D_ARRAY 0x8C18
#define GL_TEXTURE_2D_ARRAY 0x8C1A
#define GL_UNSIGNED_BYTE 0x1401
#define GL_BYTE 0x1400
#define GL_UNSIGNED_SHORT 0x1403
#define GL_SHORT 0x1402
#define GL_UNSIGNED_INT 0x1405
#define GL_INT 0x1404
#define GL_HALF_FLOAT 0x140B
#define GL_FLOAT 0x1406
#define GL_RED 0x1903
#define GL_RG 0x8227
#define GL_RGBA 0x1908
#define GL_RED_INTEGER 0x8D94
#define GL_RG_INTEGER 0x8228
#define GL_RGBA_INTEGER 0x8D99

typedef int (*info_fn) (void *group, cl_GLenum target, cl_GLuint name,
                        cl_GLint level, cl_GLenum *internal_format,
                        size_t size[3]);
typedef int (*copy_fn) (void *group, cl_GLenum target, cl_GLuint name,
                        cl_GLint level, cl_GLenum format, cl_GLenum type,
                        void *data, size_t size, int to_gl);
typedef void *(*share_group_fn) (void *ctx);

/* GL internal formats CL can see, and how their pixels travel */
static const struct
{
  cl_GLenum internal;
  cl_channel_order order;
  cl_channel_type type;
  cl_GLenum format, gl_type;
} formats[] = {
#define F(I, O, T, GF, GT) { I, O, T, GF, GT }
  F (0x8058, CL_RGBA, CL_UNORM_INT8, GL_RGBA, GL_UNSIGNED_BYTE),   /* RGBA8 */
  F (GL_RGBA, CL_RGBA, CL_UNORM_INT8, GL_RGBA, GL_UNSIGNED_BYTE),
  F (0x805B, CL_RGBA, CL_UNORM_INT16, GL_RGBA, GL_UNSIGNED_SHORT), /* RGBA16 */
  F (0x881A, CL_RGBA, CL_HALF_FLOAT, GL_RGBA, GL_HALF_FLOAT),     /* RGBA16F */
  F (0x8814, CL_RGBA, CL_FLOAT, GL_RGBA, GL_FLOAT),               /* RGBA32F */
  F (0x8D8E, CL_RGBA, CL_SIGNED_INT8, GL_RGBA_INTEGER, GL_BYTE),
  F (0x8D88, CL_RGBA, CL_SIGNED_INT16, GL_RGBA_INTEGER, GL_SHORT),
  F (0x8D82, CL_RGBA, CL_SIGNED_INT32, GL_RGBA_INTEGER, GL_INT),
  F (0x8D7C, CL_RGBA, CL_UNSIGNED_INT8, GL_RGBA_INTEGER, GL_UNSIGNED_BYTE),
  F (0x8D76, CL_RGBA, CL_UNSIGNED_INT16, GL_RGBA_INTEGER, GL_UNSIGNED_SHORT),
  F (0x8D70, CL_RGBA, CL_UNSIGNED_INT32, GL_RGBA_INTEGER, GL_UNSIGNED_INT),
  F (0x8229, CL_R, CL_UNORM_INT8, GL_RED, GL_UNSIGNED_BYTE),       /* R8 */
  F (0x822A, CL_R, CL_UNORM_INT16, GL_RED, GL_UNSIGNED_SHORT),
  F (0x822D, CL_R, CL_HALF_FLOAT, GL_RED, GL_HALF_FLOAT),
  F (0x822E, CL_R, CL_FLOAT, GL_RED, GL_FLOAT),
  F (0x8231, CL_R, CL_SIGNED_INT8, GL_RED_INTEGER, GL_BYTE),
  F (0x8232, CL_R, CL_UNSIGNED_INT8, GL_RED_INTEGER, GL_UNSIGNED_BYTE),
  F (0x8233, CL_R, CL_SIGNED_INT16, GL_RED_INTEGER, GL_SHORT),
  F (0x8234, CL_R, CL_UNSIGNED_INT16, GL_RED_INTEGER, GL_UNSIGNED_SHORT),
  F (0x8235, CL_R, CL_SIGNED_INT32, GL_RED_INTEGER, GL_INT),
  F (0x8236, CL_R, CL_UNSIGNED_INT32, GL_RED_INTEGER, GL_UNSIGNED_INT),
  F (0x822B, CL_RG, CL_UNORM_INT8, GL_RG, GL_UNSIGNED_BYTE),       /* RG8 */
  F (0x822C, CL_RG, CL_UNORM_INT16, GL_RG, GL_UNSIGNED_SHORT),
  F (0x822F, CL_RG, CL_HALF_FLOAT, GL_RG, GL_HALF_FLOAT),
  F (0x8230, CL_RG, CL_FLOAT, GL_RG, GL_FLOAT),
  F (0x8237, CL_RG, CL_SIGNED_INT8, GL_RG_INTEGER, GL_BYTE),
  F (0x8238, CL_RG, CL_UNSIGNED_INT8, GL_RG_INTEGER, GL_UNSIGNED_BYTE),
  F (0x8239, CL_RG, CL_SIGNED_INT16, GL_RG_INTEGER, GL_SHORT),
  F (0x823A, CL_RG, CL_UNSIGNED_INT16, GL_RG_INTEGER, GL_UNSIGNED_SHORT),
  F (0x823B, CL_RG, CL_SIGNED_INT32, GL_RG_INTEGER, GL_INT),
  F (0x823C, CL_RG, CL_UNSIGNED_INT32, GL_RG_INTEGER, GL_UNSIGNED_INT),
#undef F
};

static int
format_index (cl_GLenum internal)
{
  for (size_t i = 0; i < sizeof formats / sizeof formats[0]; i++)
    if (formats[i].internal == internal)
      return (int)i;
  return -1;
}

static int
format_of (cl_channel_order order, cl_channel_type type)
{
  for (size_t i = 0; i < sizeof formats / sizeof formats[0]; i++)
    if (formats[i].order == order && formats[i].type == type)
      return (int)i;
  return -1;
}

/* the CGL share group the context was made with */
static void *
share_group (cl_context context)
{
  share_group_fn get_group = dlsym (RTLD_DEFAULT, "CGLGetShareGroup");

  for (unsigned i = 0; context->properties && i < context->num_properties;
       i++)
    {
      cl_context_properties key = context->properties[2 * i];
      void *value = (void *)context->properties[2 * i + 1];

      if (key == CL_CGL_SHAREGROUP_KHR
          || key == CL_CONTEXT_PROPERTY_USE_CGL_SHAREGROUP_APPLE)
        return value;
      if (key == CL_GL_CONTEXT_KHR && get_group)
        return get_group (value);
    }
  return NULL;
}

static info_fn
object_info (void)
{
  return (info_fn)dlsym (RTLD_DEFAULT, "MGLclObjectInfo");
}

/* a CL object standing for a GL one */
static cl_mem
from_gl (cl_context context, cl_mem_flags flags, cl_GLenum target,
         cl_GLint level, cl_GLuint name, cl_int *errcode_ret)
{
  info_fn info = object_info ();
  void *group;
  size_t size[3];
  cl_GLenum internal = 0;
  cl_mem mem = NULL;
  int errcode = CL_SUCCESS;

  POCL_GOTO_ERROR_COND ((!IS_CL_OBJECT_VALID (context)), CL_INVALID_CONTEXT);
  group = share_group (context);
  POCL_GOTO_ERROR_ON ((!group || !info), CL_INVALID_CONTEXT,
                      "the context shares no MooGL share group\n");
  POCL_GOTO_ERROR_ON (
      (flags & ~(CL_MEM_READ_ONLY | CL_MEM_WRITE_ONLY | CL_MEM_READ_WRITE)),
      CL_INVALID_VALUE, "only read/write flags apply to GL objects\n");
  POCL_GOTO_ERROR_ON ((info (group, target, name, level, &internal, size)),
                      CL_INVALID_GL_OBJECT, "no GL object %u\n", name);

  if (target == GL_ARRAY_BUFFER)
    mem = POname (clCreateBuffer) (context, flags, size[0], NULL, &errcode);
  else
    {
      int f = format_index (internal);
      cl_image_format fmt;
      cl_image_desc desc;

      POCL_GOTO_ERROR_ON ((f < 0), CL_INVALID_IMAGE_FORMAT_DESCRIPTOR,
                          "GL format 0x%x has no CL format\n", internal);
      fmt.image_channel_order = formats[f].order;
      fmt.image_channel_data_type = formats[f].type;
      memset (&desc, 0, sizeof desc);
      desc.image_width = size[0];
      switch (target)
        {
        case GL_TEXTURE_1D:
          desc.image_type = CL_MEM_OBJECT_IMAGE1D;
          break;
        case GL_TEXTURE_1D_ARRAY:
          desc.image_type = CL_MEM_OBJECT_IMAGE1D_ARRAY;
          desc.image_array_size = size[1];
          break;
        case GL_TEXTURE_2D_ARRAY:
          desc.image_type = CL_MEM_OBJECT_IMAGE2D_ARRAY;
          desc.image_height = size[1];
          desc.image_array_size = size[2];
          break;
        case GL_TEXTURE_3D:
          desc.image_type = CL_MEM_OBJECT_IMAGE3D;
          desc.image_height = size[1];
          desc.image_depth = size[2];
          break;
        default:
          desc.image_type = CL_MEM_OBJECT_IMAGE2D;
          desc.image_height = size[1];
          break;
        }
      mem = POname (clCreateImage) (context, flags, &fmt, &desc, NULL,
                                    &errcode);
    }
  if (!mem)
    goto ERROR;
  mem->is_gl_texture = CL_TRUE;
  mem->target = target;
  mem->miplevel = level;
  mem->texture = name;
  if (errcode_ret)
    *errcode_ret = CL_SUCCESS;
  return mem;

ERROR:
  if (errcode_ret)
    *errcode_ret = errcode;
  return NULL;
}

CL_API_ENTRY cl_mem CL_API_CALL POname (clCreateFromGLBuffer) (
    cl_context context, cl_mem_flags flags, cl_GLuint bufobj,
    cl_int *errcode_ret) CL_API_SUFFIX__VERSION_1_0
{
  return from_gl (context, flags, GL_ARRAY_BUFFER, 0, bufobj, errcode_ret);
}
POsym (clCreateFromGLBuffer)

CL_API_ENTRY cl_mem CL_API_CALL POname (clCreateFromGLTexture) (
    cl_context context, cl_mem_flags flags, cl_GLenum target,
    cl_GLint miplevel, cl_GLuint texture,
    cl_int *errcode_ret) CL_API_SUFFIX__VERSION_1_2
{
  int ok = target == GL_TEXTURE_1D || target == GL_TEXTURE_2D
           || target == GL_TEXTURE_3D || target == GL_TEXTURE_RECTANGLE
           || target == GL_TEXTURE_1D_ARRAY || target == GL_TEXTURE_2D_ARRAY
           || (target >= GL_TEXTURE_CUBE_MAP_POSITIVE_X
               && target <= GL_TEXTURE_CUBE_MAP_NEGATIVE_Z);

  if (!ok)
    {
      if (errcode_ret)
        *errcode_ret = CL_INVALID_VALUE;
      return NULL;
    }
  return from_gl (context, flags, target, miplevel, texture, errcode_ret);
}
POsym (clCreateFromGLTexture)

CL_API_ENTRY cl_mem CL_API_CALL POname (clCreateFromGLTexture2D) (
    cl_context context, cl_mem_flags flags, cl_GLenum target,
    cl_GLint miplevel, cl_GLuint texture,
    cl_int *errcode_ret) CL_API_SUFFIX__VERSION_1_1_DEPRECATED
{
  return POname (clCreateFromGLTexture) (context, flags, target, miplevel,
                                         texture, errcode_ret);
}
POsym (clCreateFromGLTexture2D)

CL_API_ENTRY cl_mem CL_API_CALL POname (clCreateFromGLTexture3D) (
    cl_context context, cl_mem_flags flags, cl_GLenum target,
    cl_GLint miplevel, cl_GLuint texture,
    cl_int *errcode_ret) CL_API_SUFFIX__VERSION_1_1_DEPRECATED
{
  return POname (clCreateFromGLTexture) (context, flags, target, miplevel,
                                         texture, errcode_ret);
}
POsym (clCreateFromGLTexture3D)

CL_API_ENTRY cl_mem CL_API_CALL POname (clCreateFromGLRenderbuffer) (
    cl_context context, cl_mem_flags flags, cl_GLuint renderbuffer,
    cl_int *errcode_ret) CL_API_SUFFIX__VERSION_1_0
{
  return from_gl (context, flags, GL_RENDERBUFFER, 0, renderbuffer,
                  errcode_ret);
}
POsym (clCreateFromGLRenderbuffer)

CL_API_ENTRY cl_int CL_API_CALL POname (clGetGLObjectInfo) (
    cl_mem memobj, cl_gl_object_type *gl_object_type,
    cl_GLuint *gl_object_name) CL_API_SUFFIX__VERSION_1_0
{
  POCL_RETURN_ERROR_COND ((!IS_CL_OBJECT_VALID (memobj)),
                          CL_INVALID_MEM_OBJECT);
  POCL_RETURN_ERROR_COND ((!memobj->is_gl_texture), CL_INVALID_GL_OBJECT);
  if (gl_object_type)
    switch (memobj->target)
      {
      case GL_ARRAY_BUFFER:
        *gl_object_type = CL_GL_OBJECT_BUFFER;
        break;
      case GL_RENDERBUFFER:
        *gl_object_type = CL_GL_OBJECT_RENDERBUFFER;
        break;
      case GL_TEXTURE_1D:
        *gl_object_type = CL_GL_OBJECT_TEXTURE1D;
        break;
      case GL_TEXTURE_1D_ARRAY:
        *gl_object_type = CL_GL_OBJECT_TEXTURE1D_ARRAY;
        break;
      case GL_TEXTURE_2D_ARRAY:
        *gl_object_type = CL_GL_OBJECT_TEXTURE2D_ARRAY;
        break;
      case GL_TEXTURE_3D:
        *gl_object_type = CL_GL_OBJECT_TEXTURE3D;
        break;
      default:
        *gl_object_type = CL_GL_OBJECT_TEXTURE2D;
        break;
      }
  if (gl_object_name)
    *gl_object_name = memobj->texture;
  return CL_SUCCESS;
}
POsym (clGetGLObjectInfo)

CL_API_ENTRY cl_int CL_API_CALL POname (clGetGLTextureInfo) (
    cl_mem memobj, cl_gl_texture_info param_name, size_t param_value_size,
    void *param_value, size_t *param_value_size_ret) CL_API_SUFFIX__VERSION_1_0
{
  POCL_RETURN_ERROR_COND ((!IS_CL_OBJECT_VALID (memobj)),
                          CL_INVALID_MEM_OBJECT);
  POCL_RETURN_ERROR_COND ((!memobj->is_gl_texture || !memobj->is_image),
                          CL_INVALID_GL_OBJECT);
  switch (param_name)
    {
    case CL_GL_TEXTURE_TARGET:
      POCL_RETURN_GETINFO (cl_GLenum, memobj->target);
    case CL_GL_MIPMAP_LEVEL:
      POCL_RETURN_GETINFO (cl_GLint, memobj->miplevel);
    default:
      return CL_INVALID_VALUE;
    }
}
POsym (clGetGLTextureInfo)

/* copies one object between GL and CL, on the caller's thread */
static cl_int
copy_object (cl_command_queue queue, cl_mem mem, int to_gl)
{
  copy_fn copy = (copy_fn)dlsym (RTLD_DEFAULT, "MGLclCopyObject");
  void *group = share_group (mem->context);
  cl_GLenum format = 0, type = 0;
  size_t origin[3] = { 0, 0, 0 }, region[3];
  size_t size = mem->size;
  void *data;
  cl_int err;

  if (!copy || !group)
    return CL_INVALID_GL_OBJECT;
  if (mem->is_image)
    {
      int f = format_of (mem->image_channel_order,
                         mem->image_channel_data_type);
      size_t layers = mem->image_array_size ? mem->image_array_size : 1;

      if (f < 0)
        return CL_INVALID_GL_OBJECT;
      format = formats[f].format;
      type = formats[f].gl_type;
      region[0] = mem->image_width;
      region[1] = mem->type == CL_MEM_OBJECT_IMAGE1D_ARRAY ? layers
                  : mem->image_height ? mem->image_height
                                      : 1;
      region[2] = mem->type == CL_MEM_OBJECT_IMAGE2D_ARRAY ? layers
                  : mem->image_depth ? mem->image_depth
                                     : 1;
      size = region[0] * region[1] * region[2] * mem->image_elem_size
             * mem->image_channels;
    }
  if (!(data = malloc (size ? size : 1)))
    return CL_OUT_OF_HOST_MEMORY;

  if (to_gl)
    {
      err = mem->is_image
                ? POname (clEnqueueReadImage) (queue, mem, CL_TRUE, origin,
                                               region, 0, 0, data, 0, NULL,
                                               NULL)
                : POname (clEnqueueReadBuffer) (queue, mem, CL_TRUE, 0, size,
                                                data, 0, NULL, NULL);
      if (err == CL_SUCCESS
          && copy (group, mem->target, mem->texture, mem->miplevel, format,
                   type, data, size, 1))
        err = CL_INVALID_GL_OBJECT;
    }
  else
    {
      err = copy (group, mem->target, mem->texture, mem->miplevel, format,
                  type, data, size, 0)
                ? CL_INVALID_GL_OBJECT
                : CL_SUCCESS;
      if (err == CL_SUCCESS)
        err = mem->is_image
                  ? POname (clEnqueueWriteImage) (queue, mem, CL_TRUE, origin,
                                                  region, 0, 0, data, 0, NULL,
                                                  NULL)
                  : POname (clEnqueueWriteBuffer) (queue, mem, CL_TRUE, 0,
                                                   size, data, 0, NULL, NULL);
    }
  free (data);
  return err;
}

static cl_int
acquire_or_release (cl_command_queue queue, cl_uint n, const cl_mem *mems,
                    cl_uint nwait, const cl_event *wait, cl_event *event,
                    int release)
{
  cl_int err;

  POCL_RETURN_ERROR_COND ((!IS_CL_OBJECT_VALID (queue)),
                          CL_INVALID_COMMAND_QUEUE);
  POCL_RETURN_ERROR_COND ((n == 0 || mems == NULL), CL_INVALID_VALUE);
  for (cl_uint i = 0; i < n; i++)
    {
      POCL_RETURN_ERROR_COND ((!IS_CL_OBJECT_VALID (mems[i])),
                              CL_INVALID_MEM_OBJECT);
      POCL_RETURN_ERROR_COND ((mems[i]->context != queue->context),
                              CL_INVALID_CONTEXT);
      POCL_RETURN_ERROR_COND ((!mems[i]->is_gl_texture),
                              CL_INVALID_GL_OBJECT);
      POCL_RETURN_ERROR_ON (
          (release ? !mems[i]->is_gl_acquired : mems[i]->is_gl_acquired),
          CL_INVALID_OPERATION, "GL object %s acquired\n",
          release ? "not" : "already");
    }
  if (nwait && (err = POname (clWaitForEvents) (nwait, wait)))
    return err;
  /* what the queue already holds may use the objects */
  if (release && (err = POname (clFinish) (queue)))
    return err;

  for (cl_uint i = 0; i < n; i++)
    {
      /* the copies go through CL commands, allowed while acquired */
      if (!release)
        mems[i]->is_gl_acquired = 1;
      err = copy_object (queue, mems[i], release);
      if (release || err)
        mems[i]->is_gl_acquired = 0;
      if (err)
        return err;
    }
  if (event)
    {
      err = POname (clEnqueueMarkerWithWaitList) (queue, 0, NULL, event);
      if (err == CL_SUCCESS)
        (*event)->command_type = release ? CL_COMMAND_RELEASE_GL_OBJECTS
                                         : CL_COMMAND_ACQUIRE_GL_OBJECTS;
      return err;
    }
  return CL_SUCCESS;
}

CL_API_ENTRY cl_int CL_API_CALL POname (clEnqueueAcquireGLObjects) (
    cl_command_queue command_queue, cl_uint num_mem_objects,
    const cl_mem *mem_objects, cl_uint num_events_in_wait_list,
    const cl_event *event_wait_list, cl_event *event) CL_API_SUFFIX__VERSION_1_0
{
  return acquire_or_release (command_queue, num_mem_objects, mem_objects,
                             num_events_in_wait_list, event_wait_list, event,
                             0);
}
POsym (clEnqueueAcquireGLObjects)

CL_API_ENTRY cl_int CL_API_CALL POname (clEnqueueReleaseGLObjects) (
    cl_command_queue command_queue, cl_uint num_mem_objects,
    const cl_mem *mem_objects, cl_uint num_events_in_wait_list,
    const cl_event *event_wait_list, cl_event *event) CL_API_SUFFIX__VERSION_1_0
{
  return acquire_or_release (command_queue, num_mem_objects, mem_objects,
                             num_events_in_wait_list, event_wait_list, event,
                             1);
}
POsym (clEnqueueReleaseGLObjects)

#endif /* __APPLE__ */
