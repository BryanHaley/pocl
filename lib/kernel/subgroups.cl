/* OpenCL built-in library: subgroup basic functionality

   Copyright (c) 2022-2025 Pekka Jääskeläinen / Intel Finland Oy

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

/* The default implementation of subgroups for CPU drivers. Each work-item is
   a sub-group of its own (MooCL): sub-group sizes of 1 are allowed, every
   function is then exact, and a sub-group barrier in code that only some
   work-items reach stays a fence, which PoCL's work-group barriers can't be.
   The Intel extensions below, not advertised in conformance builds, keep the
   old model of the local X dimension.
 */

#include "templates.h"
#include "work_group_alloca.h"

/* Magic variable that is expanded in Workgroup.cc */
extern uint _pocl_sub_group_size;

size_t _CL_OVERLOADABLE get_local_id (unsigned int dimindx);
size_t _CL_OVERLOADABLE get_local_linear_id (void);
size_t _CL_OVERLOADABLE get_local_size (unsigned int dimindx);
size_t _CL_OVERLOADABLE get_enqueued_local_size (unsigned int dimindx);
void _CL_OVERLOADABLE mem_fence (cl_mem_fence_flags flags);

void _CL_OVERLOADABLE
sub_group_barrier (cl_mem_fence_flags flags)
{
  mem_fence (flags);
}

void _CL_OVERLOADABLE
sub_group_barrier (cl_mem_fence_flags flags, memory_scope scope)
{
  mem_fence (flags);
}

int _CL_OVERLOADABLE
sub_group_any (int predicate)
{
  return predicate != 0;
}

int _CL_OVERLOADABLE
sub_group_all (int predicate)
{
  return predicate != 0;
}

uint _CL_OVERLOADABLE
get_max_sub_group_size (void)
{
  return 1;
}

uint _CL_OVERLOADABLE
get_sub_group_size (void)
{
  return 1;
}

uint _CL_OVERLOADABLE
get_sub_group_id (void)
{
  return (uint)get_local_linear_id ();
}

uint _CL_OVERLOADABLE
get_sub_group_local_id (void)
{
  return 0;
}

uint _CL_OVERLOADABLE
get_num_sub_groups (void)
{
  return (uint)(get_local_size (0) * get_local_size (1) * get_local_size (2));
}

uint _CL_OVERLOADABLE
get_enqueued_num_sub_groups (void)
{
  return (uint)(get_enqueued_local_size (0) * get_enqueued_local_size (1)
                * get_enqueued_local_size (2));
}

uint4 _CL_OVERLOADABLE
sub_group_ballot (int predicate)
{
  return (uint4)(predicate != 0, 0, 0, 0);
}

/* With one work-item, moving values returns the value itself, reductions
   and inclusive scans are the value, and exclusive scans the identity. */
#define SG_SAME(TYPE)                                                         \
  TYPE _CL_OVERLOADABLE sub_group_broadcast (TYPE x, uint id) { return x; }   \
  TYPE _CL_OVERLOADABLE sub_group_shuffle (TYPE x, uint id) { return x; }     \
  TYPE _CL_OVERLOADABLE sub_group_shuffle_xor (TYPE x, uint m) { return x; }  \
  TYPE _CL_OVERLOADABLE sub_group_shuffle_up (TYPE x, uint d) { return x; }   \
  TYPE _CL_OVERLOADABLE sub_group_shuffle_down (TYPE x, uint d) { return x; } \
  TYPE _CL_OVERLOADABLE sub_group_rotate (TYPE x, int d) { return x; }        \
  TYPE _CL_OVERLOADABLE sub_group_clustered_rotate (TYPE x, int d, uint c)    \
  {                                                                           \
    return x;                                                                 \
  }

#define SG_VEC_BROADCAST(TYPE)                                                \
  TYPE _CL_OVERLOADABLE sub_group_broadcast (TYPE x, uint id) { return x; }

#define SG_ARITH(TYPE, MIN, MAX)                                              \
  TYPE _CL_OVERLOADABLE sub_group_reduce_add (TYPE x) { return x; }           \
  TYPE _CL_OVERLOADABLE sub_group_reduce_min (TYPE x) { return x; }           \
  TYPE _CL_OVERLOADABLE sub_group_reduce_max (TYPE x) { return x; }           \
  TYPE _CL_OVERLOADABLE sub_group_scan_inclusive_add (TYPE x) { return x; }   \
  TYPE _CL_OVERLOADABLE sub_group_scan_inclusive_min (TYPE x) { return x; }   \
  TYPE _CL_OVERLOADABLE sub_group_scan_inclusive_max (TYPE x) { return x; }   \
  TYPE _CL_OVERLOADABLE sub_group_scan_exclusive_add (TYPE x)                 \
  {                                                                           \
    return (TYPE)0;                                                           \
  }                                                                           \
  TYPE _CL_OVERLOADABLE sub_group_scan_exclusive_min (TYPE x) { return MAX; } \
  TYPE _CL_OVERLOADABLE sub_group_scan_exclusive_max (TYPE x) { return MIN; }

#define SG_ALL(TYPE, MIN, MAX)                                                \
  SG_SAME (TYPE)                                                              \
  SG_ARITH (TYPE, MIN, MAX)                                                   \
  SG_VEC_BROADCAST (TYPE##2)                                                  \
  SG_VEC_BROADCAST (TYPE##3)                                                  \
  SG_VEC_BROADCAST (TYPE##4)                                                  \
  SG_VEC_BROADCAST (TYPE##8)                                                  \
  SG_VEC_BROADCAST (TYPE##16)

SG_ALL (char, CHAR_MIN, CHAR_MAX)
SG_ALL (uchar, 0, UCHAR_MAX)
SG_ALL (short, SHRT_MIN, SHRT_MAX)
SG_ALL (ushort, 0, USHRT_MAX)
SG_ALL (int, INT_MIN, INT_MAX)
SG_ALL (uint, 0, UINT_MAX)
SG_ALL (long, LONG_MIN, LONG_MAX)
SG_ALL (ulong, 0, ULONG_MAX)
SG_ALL (float, -INFINITY, INFINITY)
__IF_FP16 (SG_ALL (half, (half)(-INFINITY), (half)INFINITY))
__IF_FP64 (SG_ALL (double, -INFINITY, INFINITY))

#ifdef cl_intel_subgroups
static size_t _CL_OVERLOADABLE
get_first_llid (void)
{
  return get_sub_group_id () * get_max_sub_group_size ();
}
#endif

#ifdef cl_intel_subgroups

#define INTEL_SG_SHUFFLE_DOWN_T(TYPE)                                         \
  TYPE _CL_OVERLOADABLE intel_sub_group_shuffle_down (TYPE current,           \
                                                      TYPE next, uint delta)  \
  {                                                                           \
    uint idx = get_sub_group_local_id () + delta;                             \
    uint cur_idx = (idx >= get_max_sub_group_size ()) ? 0 : idx;              \
    TYPE cur_val = intel_sub_group_shuffle (current, cur_idx);                \
    uint next_idx                                                             \
      = (idx > get_max_sub_group_size ()) ? idx - get_sub_group_size () : 0;  \
    TYPE next_val = intel_sub_group_shuffle (next, next_idx);                 \
    return idx >= get_sub_group_size () ? next_val : cur_val;                 \
  }

INTEL_SG_SHUFFLE_DOWN_T (char)
INTEL_SG_SHUFFLE_DOWN_T (uchar)
INTEL_SG_SHUFFLE_DOWN_T (short)
INTEL_SG_SHUFFLE_DOWN_T (ushort)
INTEL_SG_SHUFFLE_DOWN_T(uint)
INTEL_SG_SHUFFLE_DOWN_T(int)
INTEL_SG_SHUFFLE_DOWN_T(float)
__IF_INT64 (INTEL_SG_SHUFFLE_DOWN_T(long)
            INTEL_SG_SHUFFLE_DOWN_T(ulong))
__IF_FP16 (INTEL_SG_SHUFFLE_DOWN_T(half))
__IF_FP64 (INTEL_SG_SHUFFLE_DOWN_T(double))

#define INTEL_SG_SHUFFLE_DOWN_VEC(TYPE)                                       \
  INTEL_SG_SHUFFLE_DOWN_T (TYPE##2)                                           \
  INTEL_SG_SHUFFLE_DOWN_T (TYPE##3)                                           \
  INTEL_SG_SHUFFLE_DOWN_T (TYPE##4)                                           \
  INTEL_SG_SHUFFLE_DOWN_T (TYPE##8)                                           \
  INTEL_SG_SHUFFLE_DOWN_T (TYPE##16)

INTEL_SG_SHUFFLE_DOWN_VEC (float)
INTEL_SG_SHUFFLE_DOWN_VEC (int)
INTEL_SG_SHUFFLE_DOWN_VEC (uint)

#define INTEL_SG_SHUFFLE_UP_T(TYPE)                                           \
  TYPE _CL_OVERLOADABLE intel_sub_group_shuffle_up (TYPE previous,            \
                                                    TYPE current, uint delta) \
  {                                                                           \
    int idx = get_sub_group_local_id () - delta;                              \
    uint cur_idx = (idx < 0) ? 0 : idx;                                       \
    TYPE cur_val = intel_sub_group_shuffle (current, cur_idx);                \
    uint prev_idx = (idx < 0) ? idx + get_max_sub_group_size () : 0;          \
    TYPE prev_val = intel_sub_group_shuffle (previous, prev_idx);             \
    return (idx < 0) ? prev_val : cur_val;                                    \
  }

INTEL_SG_SHUFFLE_UP_T (char)
INTEL_SG_SHUFFLE_UP_T (uchar)
INTEL_SG_SHUFFLE_UP_T (short)
INTEL_SG_SHUFFLE_UP_T (ushort)
INTEL_SG_SHUFFLE_UP_T(uint)
INTEL_SG_SHUFFLE_UP_T(int)
INTEL_SG_SHUFFLE_UP_T(float)
__IF_INT64 (INTEL_SG_SHUFFLE_UP_T(long)
            INTEL_SG_SHUFFLE_UP_T(ulong))
__IF_FP16 (INTEL_SG_SHUFFLE_UP_T(half))
__IF_FP64 (INTEL_SG_SHUFFLE_UP_T(double))

#define INTEL_SG_SHUFFLE_UP_VEC(TYPE)                                         \
  INTEL_SG_SHUFFLE_UP_T (TYPE##2)                                             \
  INTEL_SG_SHUFFLE_UP_T (TYPE##3)                                             \
  INTEL_SG_SHUFFLE_UP_T (TYPE##4)                                             \
  INTEL_SG_SHUFFLE_UP_T (TYPE##8)                                             \
  INTEL_SG_SHUFFLE_UP_T (TYPE##16)

INTEL_SG_SHUFFLE_UP_VEC (float)
INTEL_SG_SHUFFLE_UP_VEC (int)
INTEL_SG_SHUFFLE_UP_VEC (uint)

#define INTEL_SG_BLOCK_READ_WRITE_T(TYPE, SUFFIX)                             \
  TYPE _CL_OVERLOADABLE intel_sub_group_block_read##SUFFIX (                  \
    const global TYPE *p)                                                     \
  {                                                                           \
    return p[get_sub_group_local_id ()];                                      \
  }                                                                           \
                                                                              \
  TYPE##2 _CL_OVERLOADABLE intel_sub_group_block_read##SUFFIX##2(             \
    const global TYPE *p)                                                     \
  {                                                                           \
    return (TYPE##2) (                                                        \
      p[get_sub_group_local_id ()],                                           \
      p[get_sub_group_local_id () + get_max_sub_group_size ()]);              \
  }                                                                           \
                                                                              \
  TYPE##4 _CL_OVERLOADABLE intel_sub_group_block_read##SUFFIX##4(             \
    const global TYPE *p)                                                     \
  {                                                                           \
    uint sglid = get_sub_group_local_id ();                                   \
    uint sgsize = get_max_sub_group_size ();                                  \
    return (TYPE##4) (p[sglid], p[sglid + sgsize], p[sglid + 2 * sgsize],     \
                      p[sglid + 3 * sgsize]);                                 \
  }                                                                           \
                                                                              \
  TYPE##8 _CL_OVERLOADABLE intel_sub_group_block_read##SUFFIX##8(             \
    const global TYPE *p)                                                     \
  {                                                                           \
    uint sglid = get_sub_group_local_id ();                                   \
    uint sgsize = get_max_sub_group_size ();                                  \
    return (TYPE##8) (p[sglid], p[sglid + sgsize], p[sglid + 2 * sgsize],     \
                      p[sglid + 3 * sgsize], p[sglid + 4 * sgsize],           \
                      p[sglid + 5 * sgsize], p[sglid + 6 * sgsize],           \
                      p[sglid + 7 * sgsize]);                                 \
  }                                                                           \
                                                                              \
  void _CL_OVERLOADABLE intel_sub_group_block_write##SUFFIX (global TYPE *p,  \
                                                             TYPE data)       \
  {                                                                           \
    uint sglid = get_sub_group_local_id ();                                   \
    p[sglid] = data;                                                          \
  }                                                                           \
                                                                              \
  void _CL_OVERLOADABLE intel_sub_group_block_write##SUFFIX##2(               \
    global TYPE * p, TYPE##2 data)                                            \
  {                                                                           \
    uint sglid = get_sub_group_local_id ();                                   \
    uint sgsize = get_max_sub_group_size ();                                  \
    p[sglid] = data.x;                                                        \
    p[sglid + sgsize] = data.y;                                               \
  }                                                                           \
                                                                              \
  void _CL_OVERLOADABLE intel_sub_group_block_write##SUFFIX##4(               \
    global TYPE * p, TYPE##4 data)                                            \
  {                                                                           \
    uint sglid = get_sub_group_local_id ();                                   \
    uint sgsize = get_max_sub_group_size ();                                  \
    p[sglid] = data.s0;                                                       \
    p[sglid + sgsize] = data.s1;                                              \
    p[sglid + 2 * sgsize] = data.s2;                                          \
    p[sglid + 3 * sgsize] = data.s3;                                          \
  }                                                                           \
                                                                              \
  void _CL_OVERLOADABLE intel_sub_group_block_write##SUFFIX##8(               \
    global TYPE * p, TYPE##8 data)                                            \
  {                                                                           \
    uint sglid = get_sub_group_local_id ();                                   \
    uint sgsize = get_max_sub_group_size ();                                  \
    p[sglid] = data.s0;                                                       \
    p[sglid + sgsize] = data.s1;                                              \
    p[sglid + 2 * sgsize] = data.s2;                                          \
    p[sglid + 3 * sgsize] = data.s3;                                          \
    p[sglid + 4 * sgsize] = data.s4;                                          \
    p[sglid + 5 * sgsize] = data.s5;                                          \
    p[sglid + 6 * sgsize] = data.s6;                                          \
    p[sglid + 7 * sgsize] = data.s7;                                          \
  }

#define INTEL_SG_BLOCK_READ_WRITE_T_16(TYPE, SUFFIX)                          \
  TYPE##16 _CL_OVERLOADABLE intel_sub_group_block_read##SUFFIX##16(           \
    const global TYPE *p)                                                     \
  {                                                                           \
    uint sglid = get_sub_group_local_id ();                                   \
    uint sgsize = get_max_sub_group_size ();                                  \
    return (TYPE##16) (                                                       \
      p[sglid], p[sglid + sgsize], p[sglid + 2 * sgsize],                     \
      p[sglid + 3 * sgsize], p[sglid + 4 * sgsize], p[sglid + 5 * sgsize],    \
      p[sglid + 6 * sgsize], p[sglid + 7 * sgsize], p[sglid + 8 * sgsize],    \
      p[sglid + 9 * sgsize], p[sglid + 10 * sgsize], p[sglid + 11 * sgsize],  \
      p[sglid + 12 * sgsize], p[sglid + 13 * sgsize], p[sglid + 14 * sgsize], \
      p[sglid + 15 * sgsize]);                                                \
  }                                                                           \
  void _CL_OVERLOADABLE intel_sub_group_block_write##SUFFIX##16(              \
    global TYPE * p, TYPE##16 data)                                           \
  {                                                                           \
    uint sglid = get_sub_group_local_id ();                                   \
    uint sgsize = get_max_sub_group_size ();                                  \
    p[sglid] = data.s0;                                                       \
    p[sglid + sgsize] = data.s1;                                              \
    p[sglid + 2 * sgsize] = data.s2;                                          \
    p[sglid + 3 * sgsize] = data.s3;                                          \
    p[sglid + 4 * sgsize] = data.s4;                                          \
    p[sglid + 5 * sgsize] = data.s5;                                          \
    p[sglid + 6 * sgsize] = data.s6;                                          \
    p[sglid + 7 * sgsize] = data.s7;                                          \
    p[sglid + 8 * sgsize] = data.s8;                                          \
    p[sglid + 9 * sgsize] = data.s9;                                          \
    p[sglid + 10 * sgsize] = data.sA;                                         \
    p[sglid + 11 * sgsize] = data.sB;                                         \
    p[sglid + 12 * sgsize] = data.sC;                                         \
    p[sglid + 13 * sgsize] = data.sD;                                         \
    p[sglid + 14 * sgsize] = data.sE;                                         \
    p[sglid + 15 * sgsize] = data.sF;                                         \
  }

INTEL_SG_BLOCK_READ_WRITE_T (uint, )

#ifdef cl_intel_subgroups_short
/* https://registry.khronos.org/OpenCL/extensions/intel/
 * cl_intel_subgroups_short.html
 */

INTEL_SG_BLOCK_READ_WRITE_T (ushort, _us)
#endif

#ifdef cl_intel_subgroups_char
/* https://registry.khronos.org/OpenCL/extensions/intel/
 * cl_intel_subgroups_char.html
 */

INTEL_SG_BLOCK_READ_WRITE_T (uchar, _uc)
INTEL_SG_BLOCK_READ_WRITE_T_16 (uchar, _uc)
#endif

#if defined(cl_intel_subgroups_short) || defined(cl_intel_subgroups_char)
INTEL_SG_BLOCK_READ_WRITE_T (uint, _ui)
#endif

#endif
